#!/usr/bin/env python3
import csv
import time
import math
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from crazyflie_interfaces.srv import Arm, Takeoff, Land, GoTo


class FiveCFPentagonFollow(Node):
    def __init__(self):
        super().__init__("five_cf_pentagon_follow")

        # ---------------- CONFIG ----------------
        # Put your real 5 drone namespaces here:
        self.cfs = ["cf231", "cf5", "cf6", "cf7", "cf8"]

        # Flight settings
        self.z = 0.60
        self.takeoff_height = 0.60
        self.takeoff_duration = 5

        # Pentagon settings
        self.radius = 0.70          # distance from center to each vertex (meters)
        self.cycles = 6             # how many rotations to do
        self.goto_duration = 5      # seconds per move
        self.dwell = 0.5            # extra wait after each go_to

        # Group mask (if 0 behaves weird, use 1)
        self.group_mask = 0

        # ---------------- POSE TRACKING ----------------
        self.last_pose_time: Dict[str, Optional[float]] = {name: None for name in self.cfs}
        self.last_pose: Dict[str, Optional[PoseStamped]] = {name: None for name in self.cfs}

        for name in self.cfs:
            self.create_subscription(
                PoseStamped,
                f"/{name}/pose",
                lambda msg, n=name: self._pose_cb(n, msg),
                10,
            )

        # ---------------- CSV LOGGING ----------------
        log_dir = Path.home() / "ros2_ws" / "flight_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"five_cf_pentagon_follow_{int(time.time())}.csv"
        self.csv_file = open(self.log_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(["t_wall", "drone", "x", "y", "z", "qx", "qy", "qz", "qw"])
        self.log_timer = self.create_timer(0.1, self._log_pose_timer)

        # ---------------- SERVICE CLIENTS ----------------
        self.arm_cli = {}
        self.to_cli = {}
        self.land_cli = {}
        self.goto_cli = {}

        for name in self.cfs:
            self.arm_cli[name] = self.create_client(Arm, f"/{name}/arm")
            self.to_cli[name] = self.create_client(Takeoff, f"/{name}/takeoff")
            self.land_cli[name] = self.create_client(Land, f"/{name}/land")
            self.goto_cli[name] = self.create_client(GoTo, f"/{name}/go_to")

        self.get_logger().info("Waiting for Crazyflie services...")
        for name in self.cfs:
            self.arm_cli[name].wait_for_service()
            self.to_cli[name].wait_for_service()
            self.goto_cli[name].wait_for_service()
            self.land_cli[name].wait_for_service()
        self.get_logger().info("All services ready!")

    # ---------------- Pose + logging ----------------
    def _pose_cb(self, name: str, msg: PoseStamped):
        self.last_pose[name] = msg
        self.last_pose_time[name] = time.time()

    def _log_pose_timer(self):
        t = time.time()
        for name in self.cfs:
            msg = self.last_pose.get(name)
            if msg is None:
                continue
            p = msg.pose.position
            q = msg.pose.orientation
            self.csv_writer.writerow([t, name, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
        self.csv_file.flush()

    def pose_is_fresh(self, name: str, max_age_sec: float = 0.5) -> bool:
        ts = self.last_pose_time.get(name)
        return ts is not None and (time.time() - ts) <= max_age_sec

    def wait_for_pose(self, timeout_sec: float = 6.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout_sec and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if all(self.pose_is_fresh(n) for n in self.cfs):
                return True
        return False

    def get_xy(self, name: str) -> Tuple[float, float]:
        msg = self.last_pose.get(name)
        if msg is None:
            raise RuntimeError(f"No pose yet for {name}")
        p = msg.pose.position
        return float(p.x), float(p.y)

    # ---------------- Service helpers ----------------
    def call(self, client, req):
        future = client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        return future.result()

    def arm_all(self, value: bool):
        for name in self.cfs:
            req = Arm.Request()
            req.arm = bool(value)
            self.call(self.arm_cli[name], req)

    def takeoff_all(self):
        for name in self.cfs:
            req = Takeoff.Request()
            req.height = float(self.takeoff_height)
            req.duration.sec = int(self.takeoff_duration)
            req.duration.nanosec = 0
            req.group_mask = int(self.group_mask)
            self.call(self.to_cli[name], req)

    def land_all(self):
        for name in self.cfs:
            req = Land.Request()
            req.height = 0.05
            req.duration.sec = 3
            req.duration.nanosec = 0
            req.group_mask = int(self.group_mask)
            self.call(self.land_cli[name], req)

    def goto_abs(self, name: str, x: float, y: float, z: float, yaw: float = 0.0):
        req = GoTo.Request()
        req.goal.x = float(x)
        req.goal.y = float(y)
        req.goal.z = float(z)
        req.yaw = float(yaw)
        req.duration.sec = int(self.goto_duration)
        req.duration.nanosec = 0
        req.relative = False
        req.group_mask = int(self.group_mask)
        return self.call(self.goto_cli[name], req)

    # ---------------- Pentagon helpers ----------------
    def pentagon_vertices(self, cx: float, cy: float, r: float) -> List[Tuple[float, float]]:
        """
        Returns 5 vertices around a circle (pentagon).
        Vertex 0 starts at angle 90° (top), then clockwise.
        """
        pts: List[Tuple[float, float]] = []
        for k in range(5):
            a = (math.pi / 2.0) - (2.0 * math.pi * k / 5.0)  # start at top, go clockwise
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        return pts

    @staticmethod
    def rotate_left(items: List[str], k: int = 1) -> List[str]:
        k = k % len(items)
        return items[k:] + items[:k]

    # ---------------- Mission ----------------
    def run(self):
        self.get_logger().info("Waiting for /pose from all drones (Lighthouse must be OK)...")
        if not self.wait_for_pose(timeout_sec=8.0):
            self.get_logger().error("No fresh pose from all drones. Aborting flight for safety.")
            self.get_logger().error(
                "Pose freshness: " + ", ".join([f"{n}={self.pose_is_fresh(n)}" for n in self.cfs])
            )
            return

        # ARM
        self.get_logger().info("Arming all drones...")
        self.arm_all(True)
        time.sleep(2.0)

        # TAKEOFF
        self.get_logger().info("Takeoff all drones...")
        self.takeoff_all()
        time.sleep(self.takeoff_duration + 1.0)

        # make a line
        self.goto_abs("cf231", 0.5, 0.0, 1.1)
        time.sleep(3.0)
        self.goto_abs("cf5", 0.5, 0.6, 0.8)
        time.sleep(3.0)
        self.goto_abs("cf6", 0.5, -0.6, 1.1)
        time.sleep(3.0)
        self.goto_abs("cf7", 0.5, -1.2, 0.8)
        time.sleep(3.0)
        self.goto_abs("cf8", 0.5, -1.8, 1.1)
        time.sleep(3.0)

        #cf231 fly to the center
        self.goto_abs("cf231", 0.0, 0.0, 1.0)
        time.sleep(3.0)

        # Choose pentagon center based on cf231 current position (safer than hardcoding 0,0)
        cx, cy = self.get_xy(self.cfs[0])

        # Build vertices and label them A..E
        verts = self.pentagon_vertices(cx, cy, self.radius)
        labels = ["A", "B", "C", "D", "E"]
        corners = {labels[i]: verts[i] for i in range(5)}

        # Initial assignment: drone i goes to corner label i
        drone_order = list(self.cfs)              # 5 drones
        corner_order = list(labels)               # A B C D E

        self.get_logger().info("Moving into initial pentagon vertices (A..E)...")
        for drone, corner in zip(drone_order, corner_order):
            x, y = corners[corner]
            self.goto_abs(drone, x, y, self.z)
        time.sleep(self.goto_duration + self.dwell)

        # Rotate positions: each drone goes to neighbor vertex each cycle
        self.get_logger().info(f"Starting pentagon rotation for {self.cycles} cycles...")
        for i in range(self.cycles):
            corner_order = self.rotate_left(corner_order, 1)

            self.get_logger().info(
                f"Cycle {i+1}/{self.cycles}: " +
                ", ".join([f"{d}->{c}" for d, c in zip(drone_order, corner_order)])
            )

            for drone, corner in zip(drone_order, corner_order):
                x, y = corners[corner]
                self.goto_abs(drone, x, y, self.z)

            time.sleep(self.goto_duration + self.dwell)

        # LAND + DISARM
        self.get_logger().info("Landing all drones...")
        self.land_all()
        time.sleep(3.0)

        self.get_logger().info("Disarming all drones...")
        self.arm_all(False)

        self.get_logger().info(f"Done. Log saved to: {self.log_path}")

    def destroy_node(self):
        try:
            self.csv_file.close()
        except Exception:
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = FiveCFPentagonFollow()
    node.run()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()