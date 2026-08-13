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


class CircleTargets(Node):
    def __init__(self):
        super().__init__("circle_targets")

        self.all_cfs = [f"cf{i}" for i in range(10, 17)]

        # Circle geometry
        self.height = 0.70
        self.radius = 0.80

        # Continuous rotation settings
        self.angular_speed_deg_s = 18.0
        self.update_period_s = 0.1
        self.move_duration = 0.25
        self.hold_duration = 0.0

        # Runtime state
        self.mode = "idle"
        self.prev_mode = "idle"
        self.phase = "IDLE"
        self.active_drones: List[str] = []
        self.last_pose: Dict[str, Optional[Vec3]] = {n: None for n in self.all_cfs}

        # Circle initialization state
        self.initialized = False
        self.anchor_xy: Tuple[float, float] = (0.0, 0.0)
        self.slot_map: Dict[str, int] = {}
        self.start_time_ros = 0.0

        self.create_subscription(String, "/formation/mode", self._mode_cb, 10)
        self.create_subscription(String, "/formation/phase", self._phase_cb, 10)
        self.create_subscription(String, "/formation/active_drones", self._active_cb, 10)

        for name in self.all_cfs:
            self.create_subscription(
                PoseStamped,
                f"/{name}/pose",
                lambda msg, n=name: self._pose_cb(n, msg),
                10,
            )

        self.targets_pub = self.create_publisher(String, "/formation/targets", 10)
        self.timer = self.create_timer(0.1, self._tick)

        self.get_logger().info("CircleTargets ready.")

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def _mode_cb(self, msg: String):
        self.mode = msg.data.strip().lower()

    def _phase_cb(self, msg: String):
        self.phase = msg.data.strip().upper()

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

    def _circle_slot_xy(self, slot_idx: int, n: int, angle_offset_rad: float = 0.0) -> Tuple[float, float]:
        if n <= 0:
            return (0.0, 0.0)

        ang = angle_offset_rad + 2.0 * math.pi * slot_idx / n
        x = self.anchor_xy[0] + self.radius * math.cos(ang)
        y = self.anchor_xy[1] + self.radius * math.sin(ang)
        return (x, y)

    def _assign_nearest_slots(self, drones: List[str]) -> Dict[str, int]:
        drones = sorted(drones, key=cf_num)
        n = len(drones)
        if n <= 0:
            return {}

        best_cost = float("inf")
        best_map: Dict[str, int] = {}

        for perm in permutations(range(n), n):
            cost = 0.0
            trial_map: Dict[str, int] = {}

            for d, slot_idx in zip(drones, perm):
                p = self.last_pose.get(d)
                if p is None:
                    px, py = 0.0, 0.0
                else:
                    px, py = p[0], p[1]

                sx, sy = self._circle_slot_xy(slot_idx, n, angle_offset_rad=0.0)
                dx = px - sx
                dy = py - sy
                cost += dx * dx + dy * dy
                trial_map[d] = slot_idx

            if cost < best_cost:
                best_cost = cost
                best_map = trial_map

        return best_map

    def _can_initialize(self) -> bool:
        drones = sorted(self.active_drones, key=cf_num)
        if len(drones) < 4:
            return False
        for d in drones:
            if self.last_pose.get(d) is None:
                return False
        return True

    def _enter_circle_mode(self):
        drones = sorted(self.active_drones, key=cf_num)
        self.anchor_xy = self._choose_anchor_from_current_positions(drones)
        self.slot_map = self._assign_nearest_slots(drones)
        self.start_time_ros = self._now_sec()
        self.initialized = True

        self.get_logger().info(
            f"Circle initialized. anchor={self.anchor_xy}, slots={self.slot_map}"
        )

    def _build_bundle(self, step: int, angle_offset_rad: float) -> Optional[dict]:
        drones = sorted(self.active_drones, key=cf_num)
        n = len(drones)
        if n < 4:
            return None
        if any(d not in self.slot_map for d in drones):
            return None

        targets: Dict[str, List[float]] = {}
        for d in drones:
            slot_idx = self.slot_map[d]
            x, y = self._circle_slot_xy(slot_idx, n, angle_offset_rad)
            targets[d] = [float(x), float(y), float(self.height)]

        return {
            "mode": "circle",
            "step": int(step),
            "move_duration": float(self.move_duration),
            "hold_duration": float(self.hold_duration),
            "targets": targets,
        }

    def _reset_circle_state(self):
        self.initialized = False
        self.slot_map.clear()

    def _tick(self):
        # Leaving circle mode
        if self.mode != "circle":
            if self.prev_mode == "circle":
                self.get_logger().info("Leaving circle mode.")
            self._reset_circle_state()
            self.prev_mode = self.mode
            return

        # Wait until manager is fully ready
        if self.phase != "RUN":
            if self.prev_mode != "circle":
                self.get_logger().info("Entered circle mode, waiting for RUN phase...")
            self._reset_circle_state()
            self.prev_mode = self.mode
            return

        # First stable entry into circle mode
        if self.prev_mode != "circle" or not self.initialized:
            if self._can_initialize():
                self._enter_circle_mode()
            else:
                self.prev_mode = self.mode
                return

        drones = sorted(self.active_drones, key=cf_num)
        if len(drones) < 4:
            self.prev_mode = self.mode
            return

        elapsed = max(0.0, self._now_sec() - self.start_time_ros)
        step = int(math.floor(elapsed / self.update_period_s))
        angle_offset_rad = math.radians(self.angular_speed_deg_s) * elapsed

        bundle = self._build_bundle(step, angle_offset_rad)
        if bundle is not None:
            self.targets_pub.publish(String(data=json.dumps(bundle)))

        self.prev_mode = self.mode


def main():
    rclpy.init()
    node = CircleTargets()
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