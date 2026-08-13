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


class FourCFCircleFollow(Node):
    def __init__(self):
        super().__init__("four_cf_circle_follow")

        # Drones (ROS namespaces)
        self.cfs = ["cf10", "cf11", "cf12", "cf13"]

        # ---- Flight settings (tune conservatively first) ----
        self.z = 0.60                    # flight altitude (meters)
        self.takeoff_height = 0.60       # takeoff target height (meters)
        self.takeoff_duration = 5        # seconds

        # Circle motion settings
        self.circle_center = (0.35, 0.35)  # (cx, cy) in world frame
        self.circle_radius = 0.60          # meters
        self.circle_steps = 48             # higher = smoother (36-72 typical)
        self.circle_rounds = 2             # full laps
        self.step_duration = 0.35          # seconds per step (0.25-0.6 typical)
        self.step_dwell = 0.04             # extra pause per step

        # Services / masks
        # If group_mask=0 causes "some drones don't move" in your setup,
        # change this to 1 everywhere.
        self.group_mask = 0

        # ---- Pose tracking ----
        self.last_pose_time: Dict[str, Optional[float]] = {name: None for name in self.cfs}
        self.last_pose: Dict[str, Optional[PoseStamped]] = {name: None for name in self.cfs}

        for name in self.cfs:
            self.create_subscription(
                PoseStamped,
                f"/{name}/pose",
                lambda msg, n=name: self._pose_cb(n, msg),
                10,
            )

        # ---- CSV logging ----
        log_dir = Path.home() / "ros2_ws" / "flight_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"four_cf_circle_follow_{int(time.time())}.csv"
        self.csv_file = open(self.log_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(["t_wall", "drone", "x", "y", "z", "qx", "qy", "qz", "qw"])

        # Timer to log pose at fixed rate (10 Hz)
        self.log_timer = self.create_timer(0.1, self._log_pose_timer)

        # ---- Service clients ----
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

    def goto_abs_duration(self, name: str, x: float, y: float, z: float, duration_sec: float, yaw: float = 0.0):
        """Absolute go_to in world frame with custom duration (smooth steps)."""
        req = GoTo.Request()
        req.goal.x = float(x)
        req.goal.y = float(y)
        req.goal.z = float(z)
        req.yaw = float(yaw)

        # split float seconds into sec + nanosec
        sec_i = int(duration_sec)
        nsec_i = int((duration_sec - sec_i) * 1e9)
        req.duration.sec = sec_i
        req.duration.nanosec = nsec_i

        req.relative = False
        req.group_mask = int(self.group_mask)
        return self.call(self.goto_cli[name], req)

    # ---------------- Circle generation ----------------
    def circle_points(self, cx: float, cy: float, r: float, steps: int) -> List[Tuple[float, float]]:
        pts: List[Tuple[float, float]] = []
        for i in range(steps):
            a = 2.0 * math.pi * (i / steps)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        return pts

    # ---------------- Mission logic ----------------
    def run(self):
        self.get_logger().info("Waiting for /pose from all drones (Lighthouse must be OK)...")
        if not self.wait_for_pose(timeout_sec=6.0):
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
        self.goto_abs_duration("cf10", 0.5, 0.0, 1.0, 3.0)
        time.sleep(3.0)
        self.goto_abs_duration("cf11", 0.5, 0.6, 1.0, 3.0)
        time.sleep(3.0)
        self.goto_abs_duration("cf12", 0.5, -0.6, 1.0, 3.0)
        time.sleep(3.0)
        self.goto_abs_duration("cf13", 0.5, -1.2, 1.0, 3.0)
        time.sleep(3.0)

        # Build circle points
        cx, cy = self.circle_center
        circle = self.circle_points(cx, cy, self.circle_radius, self.circle_steps)

        # Start indices 90 degrees apart for 4 drones
        idx = {
            "cf10": 0,
            "cf11": self.circle_steps // 4,
            "cf12": self.circle_steps // 2,
            "cf13": (3 * self.circle_steps) // 4,
        }

        # Move everyone gently to their starting circle points
        self.get_logger().info("Moving to initial circle positions...")
        for d in self.cfs:
            x, y = circle[idx[d]]
            self.goto_abs_duration(d, x, y, self.z, duration_sec=2.0)
        time.sleep(2.2)

        # Smooth circular follow: each step advance one point
        self.get_logger().info(
            f"Starting smooth circle: radius={self.circle_radius}m, steps={self.circle_steps}, rounds={self.circle_rounds}"
        )
        total_steps = self.circle_rounds * self.circle_steps
        for step in range(total_steps):
            # advance clockwise by +1 (counterclockwise: -1)
            for d in self.cfs:
                idx[d] = (idx[d] + 1) % self.circle_steps

            # command next points
            for d in self.cfs:
                x, y = circle[idx[d]]
                self.goto_abs_duration(d, x, y, self.z, duration_sec=self.step_duration)

            time.sleep(self.step_duration + self.step_dwell)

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
    node = FourCFCircleFollow()
    node.run()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()