#!/usr/bin/env python3
import time
from typing import Dict, Optional, List, Tuple

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped

from crazyflie_interfaces.srv import Arm, Takeoff, Land, GoTo


class FourCFSquareFollow(Node):
    def __init__(self):
        super().__init__("four_cf_square_follow")

        # ---------------- CONFIG ----------------
        self.cfs = ["cf10", "cf11", "cf12", "cf13"]   # <-- change to your 4 drone names
        self.leader = "cf10"

        # Followers: each one is behind the leader by this distance (meters)
        # follower0 behind leader 0.40m, follower1 behind leader 0.80m, ...
        self.follow_spacing = 0.7

        # Square parameters
        self.center = (0.0, 0.0)     # square center in world frame
        self.side = 0.80             # side length (meters)
        self.z = 0.9                # flight height
        self.corner_duration = 3.0   # seconds to move between corners
        self.dwell = 0.4             # pause at each corner

        # Safety / timing
        self.takeoff_duration = 4
        self.pose_max_age = 0.6

        # ---------------- Pose tracking ----------------
        self.last_pose_time: Dict[str, Optional[float]] = {n: None for n in self.cfs}
        self.last_pose: Dict[str, Optional[PoseStamped]] = {n: None for n in self.cfs}

        for name in self.cfs:
            self.create_subscription(
                PoseStamped,
                f"/{name}/pose",
                lambda msg, n=name: self._pose_cb(n, msg),
                10,
            )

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

    # ---------------- Pose helpers ----------------
    def _pose_cb(self, name: str, msg: PoseStamped):
        self.last_pose[name] = msg
        self.last_pose_time[name] = time.time()

    def pose_is_fresh(self, name: str) -> bool:
        ts = self.last_pose_time.get(name)
        return ts is not None and (time.time() - ts) <= self.pose_max_age

    def wait_for_pose_all(self, timeout_sec: float = 8.0) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout_sec and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            if all(self.pose_is_fresh(n) for n in self.cfs):
                return True
        return False

    # ---------------- Service helpers ----------------
    def _duration_to_ros(self, req, duration_sec: float):
        sec_i = int(duration_sec)
        nsec_i = int((duration_sec - sec_i) * 1e9)
        req.duration.sec = sec_i
        req.duration.nanosec = nsec_i

    def call_blocking(self, client, req):
        fut = client.call_async(req)
        rclpy.spin_until_future_complete(self, fut)
        return fut.result()

    def call_async_all_and_wait(self, futures: List):
        # Wait for all futures to complete
        for fut in futures:
            rclpy.spin_until_future_complete(self, fut)

    def arm_all(self, value: bool):
        for name in self.cfs:
            req = Arm.Request()
            req.arm = bool(value)
            self.call_blocking(self.arm_cli[name], req)

    def takeoff_all(self, height: float):
        for name in self.cfs:
            req = Takeoff.Request()
            req.height = float(height)
            req.duration.sec = int(self.takeoff_duration)
            req.duration.nanosec = 0
            req.group_mask = 0
            self.call_blocking(self.to_cli[name], req)

    def land_all(self):
        for name in self.cfs:
            req = Land.Request()
            req.height = 0.05
            req.duration.sec = 3
            req.duration.nanosec = 0
            req.group_mask = 0
            self.call_blocking(self.land_cli[name], req)

    def goto_async(self, name: str, x: float, y: float, z: float, duration_sec: float, yaw: float = 0.0):
        req = GoTo.Request()
        req.goal.x = float(x)
        req.goal.y = float(y)
        req.goal.z = float(z)
        req.yaw = float(yaw)
        self._duration_to_ros(req, duration_sec)
        req.relative = False
        req.group_mask = 0
        return self.goto_cli[name].call_async(req)
    
    def goto_abs(self, name: str, x: float, y: float, z: float, duration_sec: float, yaw: float = 0.0):
        """Absolute go_to in world frame."""
        req = GoTo.Request()
        req.goal.x = float(x)
        req.goal.y = float(y)
        req.goal.z = float(z)
        req.yaw = float(yaw)

        self._duration_to_ros(req, duration_sec)

        req.relative = False
        req.group_mask = 0
        return self.call_blocking(self.goto_cli[name], req)

    # ---------------- Formation math ----------------
    def square_corners(self) -> List[Tuple[float, float]]:
        cx, cy = self.center
        s = self.side / 2.0
        # Square corners (clockwise)
        return [
            (cx + s, cy + s),
            (cx + s, cy - s),
            (cx - s, cy - s),
            (cx - s, cy + s),
        ]

    def leader_heading(self, from_xy: Tuple[float, float], to_xy: Tuple[float, float]) -> Tuple[float, float]:
        # Unit vector in direction of travel (dx, dy)
        fx, fy = from_xy
        tx, ty = to_xy
        dx = tx - fx
        dy = ty - fy
        norm = (dx * dx + dy * dy) ** 0.5
        if norm < 1e-6:
            return (1.0, 0.0)
        return (dx / norm, dy / norm)

    def follower_targets(self, leader_xy, heading_uv):
        ux, uy = heading_uv
        order = [self.leader] + [n for n in self.cfs if n != self.leader]

        targets = {}
        for rank, name in enumerate(order):
            dist = rank * self.follow_spacing
            targets[name] = (
                leader_xy[0] - ux * dist,
                leader_xy[1] - uy * dist,
        )

        return targets

    # ---------------- Mission ----------------
    def run(self):
        self.get_logger().info("Waiting for fresh /pose from all drones...")
        if not self.wait_for_pose_all(timeout_sec=8.0):
            self.get_logger().error("No fresh pose from all drones. Aborting for safety.")
            self.get_logger().error("Pose freshness: " + ", ".join([f"{n}={self.pose_is_fresh(n)}" for n in self.cfs]))
            return

        self.get_logger().info("Arming...")
        self.arm_all(True)
        time.sleep(1.5)

        self.get_logger().info("Taking off...")
        self.takeoff_all(height=0.30)
        time.sleep(self.takeoff_duration + 1.0)

        line = {
            "cf10": (0.5,  1.2),
            "cf11": (0.5,  0.8),
            "cf12": (0.5,  0.4),
            "cf13": (0.5,  0.0),
        }
        for name in ["cf10", "cf11", "cf12", "cf13"]:
            self.goto_abs(name, line[name][0], line[name][1], self.z, 3.0)
            time.sleep(0.4)  # small stagger helps safety
            time.sleep(1.0)

        corners = self.square_corners()
        # Start reference for heading: first move uses corner0 -> corner1 direction
        prev_xy = corners[0]

        # Move everyone to the first corner setup (leader at corner0, followers behind heading to corner1)
        heading = self.leader_heading(corners[0], corners[1])
        targets = self.follower_targets(corners[0], heading)
        self.get_logger().info("Moving to start formation (corner 0)...")
        futures = [self.goto_async(n, targets[n][0], targets[n][1], self.z, 3.0) for n in self.cfs]
        self.call_async_all_and_wait(futures)
        time.sleep(self.dwell)

        # Now fly the square: leader goes corner->corner, followers keep offsets behind leader
        self.get_logger().info("Starting synchronized square follow...")
        for k in range(1, len(corners) + 1):
            to_xy = corners[k % len(corners)]
            heading = self.leader_heading(prev_xy, to_xy)
            targets = self.follower_targets(to_xy, heading)

            # Send ALL go_to at once (sync)
            futures = [self.goto_async(n, targets[n][0], targets[n][1], self.z, self.corner_duration) for n in self.cfs]
            self.call_async_all_and_wait(futures)

            time.sleep(self.dwell)
            prev_xy = to_xy

        self.get_logger().info("Landing...")
        self.land_all()
        time.sleep(3.0)

        self.get_logger().info("Disarming...")
        self.arm_all(False)

        self.get_logger().info("Done.")

def main():
    rclpy.init()
    node = FourCFSquareFollow()
    node.run()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()