#!/usr/bin/env python3
import json
import math
from itertools import permutations
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped

Vec3 = Tuple[float, float, float]


def cf_num(name: str) -> int:
    try:
        return int(name.replace("cf", ""))
    except Exception:
        return 9999


class SquareTargets(Node):
    """
    Publishes synchronized square targets as one JSON bundle on /formation/targets.
    """

    def __init__(self):
        super().__init__("square_targets")

        self.all_cfs = ["cf10", "cf11", "cf12", "cf13"]

        # Square settings
        self.height = 0.50
        self.side = 0.80

        # Timing
        self.move_duration = 3.5
        self.hold_duration = 1.5
        self.cycle_duration = self.move_duration + self.hold_duration

        # Runtime state
        self.mode = "idle"
        self.prev_mode = "idle"
        self.active_drones: List[str] = []
        self.last_pose: Dict[str, Optional[Vec3]] = {n: None for n in self.all_cfs}

        # Initialization state
        self.initialized = False
        self.anchor_xy: Tuple[float, float] = (0.0, 0.0)
        self.corner_slot: Dict[str, int] = {}
        self.start_time_ros = 0.0

        self.create_subscription(String, "/formation/mode", self._mode_cb, 10)
        self.create_subscription(String, "/formation/active_drones", self._active_cb, 10)

        for name in self.all_cfs:
            self.create_subscription(
                PoseStamped,
                f"/{name}/pose",
                lambda msg, n=name: self._pose_cb(n, msg),
                10,
            )

        self.targets_pub = self.create_publisher(String, "/formation/targets", 10)
        self.timer = self.create_timer(0.2, self._tick)

        self.get_logger().info("SquareTargets ready.")

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def _mode_cb(self, msg: String):
        self.mode = msg.data.strip().lower()

    def _active_cb(self, msg: String):
        try:
            data = json.loads(msg.data)
            if isinstance(data, list):
                self.active_drones = sorted([str(x) for x in data], key=cf_num)
                return
        except Exception:
            pass

        self.active_drones = sorted(
            [s.strip() for s in msg.data.split(",") if s.strip()],
            key=cf_num,
        )

    def _pose_cb(self, name: str, msg: PoseStamped):
        p = msg.pose.position
        self.last_pose[name] = (float(p.x), float(p.y), float(p.z))

    def _base_corners(self) -> List[Tuple[float, float]]:
        h = self.side / 2.0
        return [
            (-h, -h),
            ( h, -h),
            ( h,  h),
            (-h,  h),
        ]

    def _world_corner(self, idx: int) -> Tuple[float, float]:
        x0, y0 = self._base_corners()[idx % 4]
        return (self.anchor_xy[0] + x0, self.anchor_xy[1] + y0)

    def _choose_anchor_from_current_positions(self, drones: List[str]) -> Tuple[float, float]:
        xs, ys = [], []
        for d in drones:
            p = self.last_pose.get(d)
            if p is None:
                continue
            xs.append(p[0])
            ys.append(p[1])

        if not xs:
            return (0.0, 0.0)

        return (sum(xs) / len(xs), sum(ys) / len(ys))

    def _assign_nearest_corners(self, drones: List[str]) -> Dict[str, int]:
        drones = sorted(drones, key=cf_num)[:4]
        corners = self._base_corners()

        rel_pos: Dict[str, Tuple[float, float]] = {}
        for d in drones:
            p = self.last_pose.get(d)
            if p is None:
                rel_pos[d] = (0.0, 0.0)
            else:
                rel_pos[d] = (p[0] - self.anchor_xy[0], p[1] - self.anchor_xy[1])

        best_cost = float("inf")
        best_map: Dict[str, int] = {}

        for perm in permutations(range(4), len(drones)):
            cost = 0.0
            trial_map: Dict[str, int] = {}
            for d, cidx in zip(drones, perm):
                px, py = rel_pos[d]
                cx, cy = corners[cidx]
                dx = px - cx
                dy = py - cy
                cost += dx * dx + dy * dy
                trial_map[d] = cidx

            if cost < best_cost:
                best_cost = cost
                best_map = trial_map

        return best_map

    def _can_initialize(self) -> bool:
        drones = sorted(self.active_drones, key=cf_num)[:4]
        if len(drones) < 4:
            return False
        for d in drones:
            if self.last_pose.get(d) is None:
                return False
        return True

    def _enter_square_mode(self):
        drones = sorted(self.active_drones, key=cf_num)[:4]
        self.anchor_xy = self._choose_anchor_from_current_positions(drones)
        self.corner_slot = self._assign_nearest_corners(drones)
        self.start_time_ros = self._now_sec()
        self.initialized = True

        self.get_logger().info(
            f"Square initialized. anchor={self.anchor_xy}, slots={self.corner_slot}"
        )

    def _build_bundle(self, step: int) -> Optional[dict]:
        drones = sorted(self.active_drones, key=cf_num)[:4]
        if len(drones) < 4:
            return None
        if any(d not in self.corner_slot for d in drones):
            return None

        targets: Dict[str, List[float]] = {}
        for d in drones:
            slot0 = self.corner_slot[d]
            corner_idx = (slot0 + step) % 4
            x, y = self._world_corner(corner_idx)
            targets[d] = [float(x), float(y), float(self.height)]

        return {
            "mode": "square",
            "step": int(step),
            "move_duration": float(self.move_duration),
            "hold_duration": float(self.hold_duration),
            "targets": targets,
        }

    def _tick(self):
        # Leaving square mode
        if self.mode != "square":
            if self.prev_mode == "square":
                self.get_logger().info("Leaving square mode.")
            self.initialized = False
            self.corner_slot.clear()
            self.prev_mode = self.mode
            return

        # First time entering square mode
        if self.prev_mode != "square":
            self.get_logger().info("Entered square mode, waiting for active drones and poses...")
            self.initialized = False

        # Retry initialization until ready
        if not self.initialized:
            if self._can_initialize():
                self._enter_square_mode()
            else:
                self.prev_mode = self.mode
                return

        drones = sorted(self.active_drones, key=cf_num)[:4]
        if len(drones) < 4:
            self.prev_mode = self.mode
            return

        elapsed = max(0.0, self._now_sec() - self.start_time_ros)
        step = int(math.floor(elapsed / self.cycle_duration))

        bundle = self._build_bundle(step)
        if bundle is not None:
            self.targets_pub.publish(String(data=json.dumps(bundle)))

        self.prev_mode = self.mode


def main():
    rclpy.init()
    node = SquareTargets()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
