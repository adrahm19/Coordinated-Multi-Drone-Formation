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


class SevenCFDualCircle(Node):
    def __init__(self):
        super().__init__("seven_cf_dual_circle")

        # ---------------- CONFIG ----------------
        # 7 drones
        self.cfs = ["cf10", "cf11", "cf12", "cf13", "cf14", "cf15", "cf16"]

        # two circles, different altitudes, opposite directions
        # Big circle: 4 drones
        # Small circle: 3 drones
        self.big_circle_drones = ["cf10", "cf11", "cf12", "cf13"]
        self.small_circle_drones = ["cf14", "cf15", "cf16"]

        # NOTE: group_mask kept at 0 (per-drone services) so it won't block takeoff.
        self.z_big = 0.70   #altitude
        self.z_small = 0.50

        self.takeoff_duration = 3

        # Circle geometry (same center)
        self.center = (0.1, -0.1)
        self.r_big = 0.75
        self.r_small = 0.50

        # Motion timing (speed/smoothness)
        self.steps_per_round = 72
        self.rounds = 1
        self.step_duration = 0.12
        self.step_dwell = 0.01

        # ---------------- Pose tracking ----------------
        self.last_pose_time: Dict[str, Optional[float]] = {name: None for name in self.cfs}
        self.last_pose: Dict[str, Optional[PoseStamped]] = {name: None for name in self.cfs}

        for name in self.cfs:
            self.create_subscription(
                PoseStamped,
                f"/{name}/pose",
                lambda msg, n=name: self._pose_cb(n, msg),
                10,
            )

        # ---------------- CSV logging ----------------
        log_dir = Path.home() / "ros2_ws" / "flight_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"seven_cf_dual_circle_{int(time.time())}.csv"
        self.csv_file = open(self.log_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(["t_wall", "drone", "x", "y", "z", "qx", "qy", "qz", "qw"])

        self.log_timer = self.create_timer(0.1, self._log_pose_timer)

        # ---------------- Service clients ----------------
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

    def wait_for_pose(self, timeout_sec: float = 8.0) -> bool:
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

    def takeoff(self, name: str, height: float):
        req = Takeoff.Request()
        req.height = float(height)
        req.duration.sec = int(self.takeoff_duration)
        req.duration.nanosec = 0
        req.group_mask = 0
        self.call(self.to_cli[name], req)

    def land(self, name: str):
        req = Land.Request()
        req.height = 0.05
        req.duration.sec = 3
        req.duration.nanosec = 0
        req.group_mask = 0
        self.call(self.land_cli[name], req)

    def land_all(self):
        for name in self.cfs:
            self.land(name)

    def goto_abs_duration(self, name: str, x: float, y: float, z: float, duration_sec: float, yaw: float = 0.0):
        req = GoTo.Request()
        req.goal.x = float(x)
        req.goal.y = float(y)
        req.goal.z = float(z)
        req.yaw = float(yaw)

        sec_i = int(duration_sec)
        nsec_i = int((duration_sec - sec_i) * 1e9)
        req.duration.sec = sec_i
        req.duration.nanosec = nsec_i

        req.relative = False
        req.group_mask = 0
        return self.call(self.goto_cli[name], req)

    # ---------------- Mission logic ----------------
    def run(self):
        self.get_logger().info("Waiting for /pose from all drones...")
        if not self.wait_for_pose(timeout_sec=8.0):
            self.get_logger().error("No fresh pose from all drones. Aborting for safety.")
            self.get_logger().error(
                "Pose freshness: " + ", ".join([f"{n}={self.pose_is_fresh(n)}" for n in self.cfs])
            )
            return

        # ARM
        self.get_logger().info("Arming all drones...")
        self.arm_all(True)
        time.sleep(2.0)


        #Can possibly create a takeoff_all function and use it here!

        # TAKEOFF: big circle higher, small circle lower
        self.get_logger().info("Taking off (two altitude levels)...")
        for d in self.big_circle_drones:
            self.takeoff(d, 0.3)
        for d in self.small_circle_drones:
            self.takeoff(d, 0.3)

        time.sleep(self.takeoff_duration + 1.0)

        # make a line
        self.goto_abs_duration("cf10", 0.5, 0.0, 1.0, 3.0)
        time.sleep(3.0)
        self.goto_abs_duration("cf11", 0.5, 0.4, 1.0, 3.0)
        time.sleep(3.0)
        self.goto_abs_duration("cf12", 0.5, -0.80, 1.0, 3.0)
        time.sleep(3.0)
        self.goto_abs_duration("cf13", 0.5, -1.2, 1.0, 3.0)
        time.sleep(3.0)
        self.goto_abs_duration("cf14", 0.5, -1.6, 1.0, 3.0)
        time.sleep(3.0)
        self.goto_abs_duration("cf15", 0.5, -0.4, 1.0, 3.0)
        time.sleep(3.0)
        self.goto_abs_duration("cf16", 0.5, 0.80, 1.0, 3.0)
        time.sleep(3.0)

        # Move to initial circle positions
        cx, cy = self.center
        self.get_logger().info("Moving to initial dual-circle positions...")

        # Phase offsets: evenly spaced around each circle
        big_offsets = {d: 2.0 * math.pi * (i / len(self.big_circle_drones)) for i, d in enumerate(self.big_circle_drones)}
        small_offsets = {d: 2.0 * math.pi * (i / len(self.small_circle_drones)) for i, d in enumerate(self.small_circle_drones)}

        theta0 = 0.0

        # Place big circle (clockwise vs CCW depends on frame; we control directions below)
        for d in self.big_circle_drones:
            th = theta0 + big_offsets[d]
            x = cx + self.r_big * math.cos(th)
            y = cy + self.r_big * math.sin(th)
            self.goto_abs_duration(d, x, y, self.z_big, duration_sec=1.0)
            time.sleep(0.5)


        # Place small circle
        for d in self.small_circle_drones:
            th = theta0 + small_offsets[d]
            x = cx + self.r_small * math.cos(th)
            y = cy + self.r_small * math.sin(th)
            self.goto_abs_duration(d, x, y, self.z_small, duration_sec=1.0)
            time.sleep(0.5)

        time.sleep(1.5)

        # Dual-circle motion: big circle one direction, small circle opposite
        self.get_logger().info(
            f"Dual circle start: big({len(self.big_circle_drones)} drones, r={self.r_big}, z={self.z_big}) "
            f"small({len(self.small_circle_drones)} drones, r={self.r_small}, z={self.z_small})"
        )

        total_steps = self.rounds * self.steps_per_round
        for k in range(total_steps):
            theta = 2.0 * math.pi * (k / self.steps_per_round)

            # Big circle: +theta
            for d in self.big_circle_drones:
                th = theta + big_offsets[d]
                x = cx + self.r_big * math.cos(th)
                y = cy + self.r_big * math.sin(th)
                self.goto_abs_duration(d, x, y, self.z_big, duration_sec=self.step_duration)

            # Small circle: -theta (opposite direction)
            for d in self.small_circle_drones:
                th = -theta + small_offsets[d]
                x = cx + self.r_small * math.cos(th)
                y = cy + self.r_small * math.sin(th)
                self.goto_abs_duration(d, x, y, self.z_small, duration_sec=self.step_duration)

            time.sleep(self.step_duration + self.step_dwell)

        
        #Can add go to start position loop
        # make a line
        self.goto_abs_duration("cf14", -1.0, 0.0, 0.15, 3.0)
        time.sleep(2.0)
        self.goto_abs_duration("cf15", -1.0, -0.5, 0.15, 3.0)
        time.sleep(2.0)
        self.goto_abs_duration("cf16", -1.0, -1.0, 0.15, 3.0)
        time.sleep(2.0)
        self.goto_abs_duration("cf10", -0.5, 0.0, 0.15, 3.0)
        time.sleep(2.0)
        self.goto_abs_duration("cf11", -0.5, -0.33, 0.15, 3.0)
        time.sleep(2.0)
        self.goto_abs_duration("cf12", -0.5, -0.66, 0.15, 3.0)
        time.sleep(2.0)
        self.goto_abs_duration("cf13", -0.5, -1.0, 0.15, 3.0)
        time.sleep(2.0)
        
        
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
    node = SevenCFDualCircle()
    node.run()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()