#!/usr/bin/env python3
import csv
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from crazyflie_interfaces.srv import Arm, Takeoff, Land, GoTo


class TwoCFSquare(Node):
    def __init__(self):
        super().__init__("two_cf_square")

        # Drones (ROS namespaces)
        self.cfs = ["cf10", "cf11", "cf12", "cf13"]

        # Safer defaults (Lighthouse)
        self.height = 0.60
        self.takeoff_duration = 4
        self.goto_duration = 5     # slower = more stable
        self.side = 0.50           # smaller = safer
        self.formation_side = 0.60   # 60 cm between corners
        d = self.formation_side


        # Formation offsets relative to a reference (cf231 start point)
        # With 2 drones this is a line formation; square requires 4 drones.
        self.start_offset = {
            "cf10": (0.0, 0.0),
            "cf11": (d, 0.0),
            "cf12":   (d, d),
            "cf13":   (0.0, d),
        }

        # --- Pose tracking ---
        self.last_pose_time: Dict[str, Optional[float]] = {name: None for name in self.cfs}
        self.last_pose: Dict[str, Optional[PoseStamped]] = {name: None for name in self.cfs}

        for name in self.cfs:
            self.create_subscription(
                PoseStamped,
                f"/{name}/pose",
                lambda msg, n=name: self._pose_cb(n, msg),
                10,
            )

        # --- CSV logging ---
        log_dir = Path.home() / "ros2_ws" / "flight_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"two_cf_square_{int(time.time())}.csv"
        self.csv_file = open(self.log_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(["t_wall", "drone", "x", "y", "z", "qx", "qy", "qz", "qw"])

        # Timer to log pose at fixed rate (10 Hz)
        self.log_timer = self.create_timer(0.1, self._log_pose_timer)

        # --- Service clients ---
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
        """Gate flight: require pose streaming for all drones."""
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
            req.height = float(self.height)
            req.duration.sec = int(self.takeoff_duration)
            req.duration.nanosec = 0
            req.group_mask = 0
            self.call(self.to_cli[name], req)

    def land_all(self):
        for name in self.cfs:
            req = Land.Request()
            req.height = 0.05
            req.duration.sec = 3
            req.duration.nanosec = 0
            req.group_mask = 0
            self.call(self.land_cli[name], req)

    def goto_abs(self, name: str, x: float, y: float, z: float, yaw: float = 0.0):
        """Absolute go_to in world frame (stable for formation)."""
        req = GoTo.Request()
        req.goal.x = float(x)
        req.goal.y = float(y)
        req.goal.z = float(z)
        req.yaw = float(yaw)
        req.duration.sec = int(self.goto_duration)
        req.duration.nanosec = 0
        req.relative = False
        req.group_mask = 0
        return self.call(self.goto_cli[name], req)

    # ---------------- Mission ----------------
    def run(self):
        self.get_logger().info("Waiting for /pose from both drones (Lighthouse must be OK)...")
        if not self.wait_for_pose(timeout_sec=6.0):
            self.get_logger().error("No fresh pose from both drones. Aborting flight for safety.")
            self.get_logger().error(
                "Pose freshness: " + ", ".join([f"{n}={self.pose_is_fresh(n)}" for n in self.cfs])
            )
            return

        # ARM
        self.get_logger().info("Arming both drones...")
        self.arm_all(True)
        time.sleep(1.0)

        # TAKEOFF
        self.get_logger().info("Takeoff both drones...")
        self.takeoff_all()
        time.sleep(self.takeoff_duration + 1.0)

        # Reference point from cf231 current world pose
        x0, y0 = self.get_xy("cf11")

        # Move into formation (absolute targets)
        self.get_logger().info("Moving into formation (ABS)...")
        for name in self.cfs:
            ox, oy = self.start_offset.get(name, (0.0, 0.0))
            self.goto_abs(name, x0 + ox, y0 + oy, self.height)
        time.sleep(self.goto_duration + 0.5)

        # Square path in world coordinates (absolute waypoints)
        s = self.side
        waypoints = [
            (x0 + s, y0 + 0.0),
            (x0 + s, y0 + s),
            (x0 + 0.0, y0 + s),
            (x0 + 0.0, y0 + 0.0),
        ]

        for (tx, ty) in waypoints:
            self.get_logger().info(f"Square waypoint x={tx:.2f}, y={ty:.2f}")
            for name in self.cfs:
                ox, oy = self.start_offset.get(name, (0.0, 0.0))
                self.goto_abs(name, tx + ox, ty + oy, self.height)
            time.sleep(self.goto_duration + 0.5)

        # LAND + DISARM
        self.get_logger().info("Landing both drones...")
        self.land_all()
        time.sleep(3.0)

        self.get_logger().info("Disarming both drones...")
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
    node = TwoCFSquare()
    node.run()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()

