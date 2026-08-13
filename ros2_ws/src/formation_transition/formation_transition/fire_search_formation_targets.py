#!/usr/bin/env python3
import json
import math
from itertools import combinations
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


def dist2(a: Vec3, b: Vec3) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


class FireSearchFormationTargets(Node):
    """
    Mission
    - 4 search drones search 4 separate quadrants in a fixed 2m x 2m area
      centered at world origin (0, 0)
    - cf14 is always the center drone and flies higher
    - cf10, cf11, cf12, cf13 are dynamically assigned to nearest quadrants
    - if fire is detected:
        * center drone goes above detected quadrant center
        * 4 search drones move to a safe response circle
        * circle rotates for response_total_duration seconds
        * during response, new fire alerts are ignored
        * after response, drones return to nearest safe quadrant entry points
        * then normal fire search restarts from step 0
    """

    def __init__(self):
        super().__init__("fire_search_formation_targets")

        self.search_drones = ["cf10", "cf11", "cf12", "cf13"]
        self.center_drone = "cf14"
        self.all_cfs = self.search_drones + [self.center_drone]

        # Dynamic mapping:
        # cf10-cf13 will be assigned to nearest quadrants when fire_search starts,
        self.quadrant_by_drone: Dict[str, int] = {}

        self.mode = "idle"
        self.prev_mode = "idle"
        self.active_drones: List[str] = []

        self.last_pose: Dict[str, Optional[Vec3]] = {n: None for n in self.all_cfs}

        self.start_time_ros: Optional[float] = None
        self.move_duration = 5.0
        self.hold_duration = 0.3
        self.cycle_duration = self.move_duration + self.hold_duration

        self.response_start_time: Optional[float] = None
        self.response_rotation_delay = 0.1
        self.response_move_duration = 0.2
        self.response_total_duration = 10.0

        self.return_to_search_active = False
        self.return_start_time: Optional[float] = None
        self.return_duration = 3.0
        self.return_quadrant_by_drone: Dict[str, int] = {}

        self.search_height = 0.45
        self.center_height = 1.35
        self.response_circle_height = 0.70
        self.center_response_height = 1.35

        self.total_width = 2.0
        self.total_height = 2.0
        self.fixed_center_xy: Tuple[float, float] = (0.0, 0.0)
        self.anchor_xy: Tuple[float, float] = self.fixed_center_xy

        self.start_margin = 0.14
        self.outer_margin = 0.16
        self.shared_margin_x = 0.30
        self.shared_margin_y = 0.30
        self.num_rows = 5
        self.entry_hold_steps = 0

        self.min_distance = 0.15
        self.target_spacing_margin = 0.02
        self.safe_pair_distance = self.min_distance + self.target_spacing_margin

        self.fire_detected = False
        self.fire_point: Optional[Tuple[float, float]] = None
        self.fire_quadrant: Optional[int] = None
        self.fire_quadrant_center: Optional[Tuple[float, float]] = None
        self.fire_report_sent = False

        self.response_active = False
        self.response_slot_by_drone: Dict[str, int] = {}

        # Keep radius same as before.
        self.response_radius = 0.45

        self.response_angular_speed = math.radians(30.0)

        self.last_safe_targets: Dict[str, Vec3] = {}
        self._last_warn_time: Dict[str, float] = {}

        self.create_subscription(String, "/formation/mode", self._mode_cb, 10)
        self.create_subscription(String, "/formation/active_drones", self._active_cb, 10)
        self.create_subscription(String, "/formation/fire_alert", self._fire_alert_cb, 10)

        for name in self.all_cfs:
            self.create_subscription(
                PoseStamped,
                f"/{name}/pose",
                lambda msg, n=name: self._pose_cb(n, msg),
                10,
            )

        self.targets_pub = self.create_publisher(String, "/formation/targets", 10)
        self.fire_report_pub = self.create_publisher(String, "/formation/fire_report", 10)

        self.timer = self.create_timer(0.2, self._tick)

        self.get_logger().info(
            "FireSearchFormationTargets ready. Dynamic nearest-quadrant assignment enabled."
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def _warn_every(self, key: str, message: str, period_s: float = 3.0):
        now = self._now_sec()
        last = self._last_warn_time.get(key, 0.0)
        if (now - last) >= period_s:
            self.get_logger().warn(message)
            self._last_warn_time[key] = now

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

    def _clear_fire_response_state(self):
        self.fire_detected = False
        self.fire_point = None
        self.fire_quadrant = None
        self.fire_quadrant_center = None
        self.fire_report_sent = False

        self.response_start_time = None
        self.response_active = False
        self.response_slot_by_drone = {}

        self.return_to_search_active = False
        self.return_start_time = None
        self.return_quadrant_by_drone = {}

    def _reset_for_new_entry(self):
        self.start_time_ros = self._now_sec()
        self.anchor_xy = self.fixed_center_xy
        self._clear_fire_response_state()
        self.last_safe_targets = {}

        active_search = [
            d for d in self.search_drones
            if d in self.active_drones and self.last_pose.get(d) is not None
        ]

        if len(active_search) == 4:
            self.quadrant_by_drone = self._assign_nearest_search_quadrants(active_search)

            pretty = ", ".join(
                f"{d}->Q{self.quadrant_by_drone[d]}"
                for d in sorted(self.quadrant_by_drone, key=cf_num)
            )

            self.get_logger().info(
                f"Initial nearest search quadrant assignment: {pretty}"
            )
        else:
            self.quadrant_by_drone = {}
            self.get_logger().warn(
                "Could not assign nearest search quadrants yet. "
                "Need poses for cf10, cf11, cf12, cf13."
            )

    def _fire_alert_cb(self, msg: String):
        if self.mode != "fire_search":
            return

        if self.response_active and self.response_start_time is not None:
            response_elapsed = max(0.0, self._now_sec() - self.response_start_time)
            if response_elapsed < self.response_total_duration:
                self.get_logger().info(
                    f"Ignoring fire alert during active response "
                    f"({response_elapsed:.1f}/{self.response_total_duration:.1f}s)"
                )
                return

        if self.return_to_search_active:
            self.get_logger().info("Ignoring fire alert during return-to-search phase.")
            return

        try:
            data = json.loads(msg.data)

            fire_xy: Optional[Tuple[float, float]] = None
            source_drone: Optional[str] = None

            if "drone" in data:
                source_drone = str(data["drone"]).strip()

            x_val = data.get("x", None)
            y_val = data.get("y", None)

            if x_val is not None and y_val is not None:
                fire_xy = (float(x_val), float(y_val))
            elif source_drone in self.search_drones:
                pose = self.last_pose.get(source_drone)
                if pose is not None:
                    fire_xy = (float(pose[0]), float(pose[1]))

            if fire_xy is None:
                raise ValueError("No valid fire position could be resolved")

            self.fire_point = fire_xy
            self.fire_detected = True
            self.fire_report_sent = False

            self.response_active = True
            self.response_start_time = self._now_sec()
            self.response_slot_by_drone = {}

            self.return_to_search_active = False
            self.return_start_time = None
            self.return_quadrant_by_drone = {}

            if source_drone in self.quadrant_by_drone:
                self.fire_quadrant = self.quadrant_by_drone[source_drone]
            else:
                self.fire_quadrant = self._quadrant_for_xy(fire_xy[0], fire_xy[1])

            self.fire_quadrant_center = self._quadrant_center(self.fire_quadrant)

            self.get_logger().warn(
                f"Fire detected at ({fire_xy[0]:.2f}, {fire_xy[1]:.2f}), "
                f"quadrant={self.fire_quadrant}, quadrant_center={self.fire_quadrant_center}. "
                f"Starting {self.response_total_duration:.1f}s response."
            )

        except Exception as e:
            self.get_logger().warn(f"Invalid fire alert payload: {msg.data} ({e})")

    def _current_fire_search_drones(self) -> List[str]:
        return [d for d in sorted(self.active_drones, key=cf_num) if d in self.all_cfs]

    def _have_required_active_drones(self, drones: List[str]) -> bool:
        return set(self.all_cfs).issubset(set(drones))

    def _have_poses(self) -> bool:
        for d in self.all_cfs:
            if self.last_pose.get(d) is None:
                return False
        return True

    def _ensure_anchor(self, drones: List[str]) -> bool:
        self.anchor_xy = self.fixed_center_xy
        return True

    def _quadrant_bounds(self, quadrant_index: int) -> Tuple[float, float, float, float]:
        ax, ay = self.anchor_xy
        half_w = self.total_width / 2.0
        half_h = self.total_height / 2.0

        x_left_min = ax - half_w
        x_left_max = ax
        x_right_min = ax
        x_right_max = ax + half_w

        y_bottom_min = ay - half_h
        y_bottom_max = ay
        y_top_min = ay
        y_top_max = ay + half_h

        if quadrant_index == 0:
            return (x_left_min, x_left_max, y_top_min, y_top_max)
        elif quadrant_index == 1:
            return (x_right_min, x_right_max, y_top_min, y_top_max)
        elif quadrant_index == 2:
            return (x_left_min, x_left_max, y_bottom_min, y_bottom_max)
        else:
            return (x_right_min, x_right_max, y_bottom_min, y_bottom_max)

    def _quadrant_center(self, quadrant_index: int) -> Tuple[float, float]:
        x_min, x_max, y_min, y_max = self._quadrant_bounds(quadrant_index)
        return ((x_min + x_max) * 0.5, (y_min + y_max) * 0.5)

    def _quadrant_for_xy(self, x: float, y: float) -> int:
        ax, ay = self.anchor_xy

        if x < ax and y >= ay:
            return 0
        elif x >= ax and y >= ay:
            return 1
        elif x < ax and y < ay:
            return 2
        else:
            return 3

    def _entry_target_for_quadrant(self, quadrant_index: int) -> Vec3:
        x_min, x_max, y_min, y_max = self._quadrant_bounds(quadrant_index)

        if quadrant_index == 0:
            x_start = x_min + self.start_margin
            y_start = y_max - self.start_margin
        elif quadrant_index == 1:
            x_start = x_max - self.start_margin
            y_start = y_max - self.start_margin
        elif quadrant_index == 2:
            x_start = x_min + self.start_margin
            y_start = y_min + self.start_margin
        else:
            x_start = x_max - self.start_margin
            y_start = y_min + self.start_margin

        return (x_start, y_start, self.search_height)

    def _safe_scan_box_for_quadrant(self, quadrant_index: int) -> Tuple[float, float, float, float]:
        x_min, x_max, y_min, y_max = self._quadrant_bounds(quadrant_index)

        x_left = x_min + self.outer_margin

        if quadrant_index in (0, 2):
            x_right = x_max - self.shared_margin_x
        else:
            x_right = x_max - self.outer_margin

        y_top = y_max - self.start_margin

        if quadrant_index in (0, 1):
            y_bottom = y_min + self.shared_margin_y
        else:
            y_bottom = y_min + self.outer_margin

        return (x_left, x_right, y_bottom, y_top)

    def _build_lawnmower_path_for_quadrant(self, quadrant_index: int) -> List[Vec3]:
        x_left, x_right, y_bottom, y_top = self._safe_scan_box_for_quadrant(quadrant_index)

        rows = max(2, self.num_rows)
        ys = [y_top - (i / (rows - 1)) * (y_top - y_bottom) for i in range(rows)]

        path: List[Vec3] = []
        path.append((x_left, y_top, self.search_height))

        for i, y in enumerate(ys):
            if i % 2 == 0:
                path.append((x_right, y, self.search_height))
            else:
                path.append((x_left, y, self.search_height))

        return path
    
    def _first_search_target_for_quadrant(self, quadrant_index: int) -> Vec3:
        """
        Real first lawnmower/search waypoint for a quadrant.
        This avoids sending the drone to the outer corner/entry point first.
        """
        path = self._build_lawnmower_path_for_quadrant(quadrant_index)

        if not path:
            return self._entry_target_for_quadrant(quadrant_index)

        return path[0]

    def _search_target_for_quadrant(self, quadrant_index: int, step: int) -> Vec3:
        if step < self.entry_hold_steps:
            return self._entry_target_for_quadrant(quadrant_index)

        path = self._build_lawnmower_path_for_quadrant(quadrant_index)
        idx = (step - self.entry_hold_steps) % len(path)
        return path[idx]

    def _search_targets(self, step: int) -> Dict[str, Vec3]:
        targets: Dict[str, Vec3] = {}

        for drone_name, quadrant_index in self.quadrant_by_drone.items():
            targets[drone_name] = self._search_target_for_quadrant(quadrant_index, step)

        return targets

    def _center_hover_target(self) -> Dict[str, Vec3]:
        ax, ay = self.anchor_xy
        return {self.center_drone: (ax, ay, self.center_height)}

    def _publish_fire_report_once(self):
        if (
            not self.fire_detected
            or self.fire_point is None
            or self.fire_report_sent
            or self.fire_quadrant is None
            or self.fire_quadrant_center is None
        ):
            return

        msg = {
            "event": "fire_detected",
            "x": float(self.fire_point[0]),
            "y": float(self.fire_point[1]),
            "quadrant": int(self.fire_quadrant),
            "quadrant_center_x": float(self.fire_quadrant_center[0]),
            "quadrant_center_y": float(self.fire_quadrant_center[1]),
            "reported_by": "center_drone",
            "timestamp": float(self._now_sec()),
        }

        self.fire_report_pub.publish(String(data=json.dumps(msg)))
        self.fire_report_sent = True

        self.get_logger().warn(
            f"Fire report sent: fire=({self.fire_point[0]:.2f}, {self.fire_point[1]:.2f}), "
            f"quadrant={self.fire_quadrant}, "
            f"center=({self.fire_quadrant_center[0]:.2f}, {self.fire_quadrant_center[1]:.2f})"
        )

    def _circle_slot_positions(
        self,
        center_xy: Tuple[float, float],
        base_angle: float,
        n: int,
    ) -> List[Tuple[float, float]]:
        cx, cy = center_xy
        pts: List[Tuple[float, float]] = []

        for i in range(n):
            ang = base_angle + i * (2.0 * math.pi / n)
            x = cx + self.response_radius * math.cos(ang)
            y = cy + self.response_radius * math.sin(ang)
            pts.append((x, y))

        return pts

    def _dist2_xy(self, a: Tuple[float, float], b: Tuple[float, float]) -> float:
        dx = a[0] - b[0]
        dy = a[1] - b[1]
        return dx * dx + dy * dy

    def _assign_nearest_search_quadrants(self, active_search: List[str]) -> Dict[str, int]:
        active_search = sorted(active_search, key=cf_num)
        available_quadrants = [0, 1, 2, 3]

        # IMPORTANT:
        # Use the real first search waypoint, not the corner entry point.
        first_search_targets = {
            q: self._first_search_target_for_quadrant(q)
            for q in available_quadrants
        }

        best_cost = float("inf")
        best_map: Dict[str, int] = {}

        def backtrack(i: int, used_quads: set, cur_cost: float, cur_map: Dict[str, int]):
            nonlocal best_cost, best_map

            if i >= len(active_search):
                if cur_cost < best_cost:
                    best_cost = cur_cost
                    best_map = dict(cur_map)
                return

            drone = active_search[i]
            pose = self.last_pose.get(drone)

            if pose is None:
                return

            for q in available_quadrants:
                if q in used_quads:
                    continue

                cost = dist2(pose, first_search_targets[q])
                new_cost = cur_cost + cost

                if new_cost >= best_cost:
                    continue

                used_quads.add(q)
                cur_map[drone] = q

                backtrack(i + 1, used_quads, new_cost, cur_map)

                used_quads.remove(q)
                del cur_map[drone]

        backtrack(0, set(), 0.0, {})
        return best_map
    
    def _assign_nearest_circle_slots(
        self,
        active_search: List[str],
        center_xy: Tuple[float, float],
        base_angle: float,
    ) -> Dict[str, int]:
        active_search = sorted(active_search, key=cf_num)
        n = len(active_search)

        if n == 0:
            return {}

        slot_positions = self._circle_slot_positions(center_xy, base_angle, n)

        drone_positions: Dict[str, Tuple[float, float]] = {}

        for d in active_search:
            p = self.last_pose.get(d)

            if p is None:
                drone_positions[d] = center_xy
            else:
                drone_positions[d] = (p[0], p[1])

        best_cost = float("inf")
        best_map: Dict[str, int] = {}

        def backtrack(i: int, used_slots: set, cur_cost: float, cur_map: Dict[str, int]):
            nonlocal best_cost, best_map

            if i >= n:
                if cur_cost < best_cost:
                    best_cost = cur_cost
                    best_map = dict(cur_map)
                return

            drone = active_search[i]
            dp = drone_positions[drone]

            for slot_idx in range(n):
                if slot_idx in used_slots:
                    continue

                cost = self._dist2_xy(dp, slot_positions[slot_idx])
                new_cost = cur_cost + cost

                if new_cost >= best_cost:
                    continue

                used_slots.add(slot_idx)
                cur_map[drone] = slot_idx

                backtrack(i + 1, used_slots, new_cost, cur_map)

                used_slots.remove(slot_idx)
                del cur_map[drone]

        backtrack(0, set(), 0.0, {})
        return best_map

    def _ensure_response_slot_assignment(
        self,
        active_search: List[str],
        center_xy: Tuple[float, float],
        base_angle: float,
    ):
        if len(self.response_slot_by_drone) == len(active_search):
            return

        self.response_slot_by_drone = self._assign_nearest_circle_slots(
            active_search=active_search,
            center_xy=center_xy,
            base_angle=base_angle,
        )

        pretty = ", ".join(
            f"{d}->slot{self.response_slot_by_drone[d]}"
            for d in sorted(self.response_slot_by_drone, key=cf_num)
        )

        self.get_logger().info(f"Response slot assignment: {pretty}")

    def _response_circle_targets(
        self,
        drones: List[str],
        elapsed: float,
        rotating: bool,
    ) -> Dict[str, Vec3]:
        targets: Dict[str, Vec3] = {}

        if self.fire_quadrant_center is None:
            return targets

        center_xy = self.fire_quadrant_center
        active_search = [d for d in self.search_drones if d in drones]
        n = len(active_search)

        if n == 0:
            return targets

        if rotating:
            base_angle = max(0.0, elapsed - self.response_rotation_delay) * self.response_angular_speed
        else:
            base_angle = 0.0

        self._ensure_response_slot_assignment(
            active_search=active_search,
            center_xy=center_xy,
            base_angle=0.0,
        )

        cx, cy = center_xy

        for d in active_search:
            slot_idx = self.response_slot_by_drone.get(d)

            if slot_idx is None:
                continue

            ang = base_angle + slot_idx * (2.0 * math.pi / n)
            x = cx + self.response_radius * math.cos(ang)
            y = cy + self.response_radius * math.sin(ang)

            targets[d] = (x, y, self.response_circle_height)

        return targets

    def _center_response_target(self) -> Dict[str, Vec3]:
        if self.fire_quadrant_center is None:
            return {}

        qx, qy = self.fire_quadrant_center
        return {self.center_drone: (qx, qy, self.center_response_height)}

    def _targets_respect_spacing(self, targets: Dict[str, Vec3]) -> bool:
        min_d2 = self.safe_pair_distance * self.safe_pair_distance
        keys = sorted(targets.keys(), key=cf_num)

        for a, b in combinations(keys, 2):
            if dist2(targets[a], targets[b]) < min_d2:
                self._warn_every(
                    "tight_targets",
                    f"Generated fire_search targets too close: {a} and {b}",
                    period_s=1.0,
                )
                return False

        return True

    def _current_pose_targets(self, drones: List[str]) -> Dict[str, Vec3]:
        out: Dict[str, Vec3] = {}

        for d in drones:
            p = self.last_pose.get(d)
            if p is not None:
                out[d] = p

        return out

    def _make_bundle_safe_or_fallback(
        self,
        drones: List[str],
        proposed_targets: Dict[str, Vec3],
    ) -> Dict[str, Vec3]:
        filtered = {d: proposed_targets[d] for d in drones if d in proposed_targets}

        if len(filtered) != len(drones):
            return {}

        if self._targets_respect_spacing(filtered):
            self.last_safe_targets = dict(filtered)
            return filtered

        fallback_last = {
            d: self.last_safe_targets[d]
            for d in drones
            if d in self.last_safe_targets
        }

        if len(fallback_last) == len(drones) and self._targets_respect_spacing(fallback_last):
            self._warn_every(
                "fallback_last_safe",
                "Using last safe fire_search targets instead of unsafe new targets.",
                1.0,
            )
            return fallback_last

        fallback_pose = self._current_pose_targets(drones)

        if len(fallback_pose) == len(drones) and self._targets_respect_spacing(fallback_pose):
            self._warn_every(
                "fallback_pose",
                "Holding current positions because new fire_search targets are unsafe.",
                1.0,
            )
            return fallback_pose

        return {}

    def _start_return_to_search_phase(self, drones: List[str]):
        active_search = [d for d in self.search_drones if d in drones]

        self.return_quadrant_by_drone = self._assign_nearest_search_quadrants(active_search)

        if len(self.return_quadrant_by_drone) == 4:
            self.quadrant_by_drone = dict(self.return_quadrant_by_drone)

        self.return_to_search_active = True
        self.return_start_time = self._now_sec()

        pretty = ", ".join(
            f"{d}->Q{self.return_quadrant_by_drone[d]}"
            for d in sorted(self.return_quadrant_by_drone, key=cf_num)
        )

        self.get_logger().info(
            f"Starting safe return-to-search phase using nearest quadrants: {pretty}"
        )

    def _build_return_to_search_bundle(self, drones: List[str]) -> Optional[dict]:
        if not self._have_required_active_drones(drones):
            return None

        if len(self.return_quadrant_by_drone) != 4:
            return None

        proposed_targets: Dict[str, Vec3] = {}

        for drone, quadrant in self.return_quadrant_by_drone.items():
            if drone in drones:
                proposed_targets[drone] = self._first_search_target_for_quadrant(quadrant)

        proposed_targets.update(self._center_hover_target())

        if len(proposed_targets) != 5:
            return None

        safe_targets = self._make_bundle_safe_or_fallback(drones, proposed_targets)

        if len(safe_targets) != 5:
            return None

        targets = {
            name: [float(pos[0]), float(pos[1]), float(pos[2])]
            for name, pos in safe_targets.items()
        }

        return {
            "mode": "fire_search",
            "step": -1,
            "move_duration": float(self.return_duration),
            "hold_duration": 0.0,
            "targets": targets,
        }

    def _build_search_bundle(self, drones: List[str], step: int) -> Optional[dict]:
        if not self._have_required_active_drones(drones):
            return None

        if len(self.quadrant_by_drone) != 4:
            active_search = [d for d in self.search_drones if d in drones]

            if len(active_search) == 4:
                self.quadrant_by_drone = self._assign_nearest_search_quadrants(active_search)

                pretty = ", ".join(
                    f"{d}->Q{self.quadrant_by_drone[d]}"
                    for d in sorted(self.quadrant_by_drone, key=cf_num)
                )

                self.get_logger().info(
                    f"Nearest search quadrant assignment recovered: {pretty}"
                )
            else:
                return None

        proposed_targets: Dict[str, Vec3] = {}

        for name, pos in self._search_targets(step).items():
            if name in drones:
                proposed_targets[name] = pos

        for name, pos in self._center_hover_target().items():
            if name in drones:
                proposed_targets[name] = pos

        if len(proposed_targets) != 5:
            return None

        safe_targets = self._make_bundle_safe_or_fallback(drones, proposed_targets)

        if len(safe_targets) != 5:
            return None

        targets = {
            name: [float(pos[0]), float(pos[1]), float(pos[2])]
            for name, pos in safe_targets.items()
        }

        return {
            "mode": "fire_search",
            "step": int(step),
            "move_duration": float(self.move_duration),
            "hold_duration": float(self.hold_duration),
            "targets": targets,
        }

    def _build_response_bundle(self, drones: List[str], elapsed: float) -> Optional[dict]:
        if not self._have_required_active_drones(drones):
            return None

        if self.fire_quadrant_center is None:
            return None

        rotating = elapsed >= self.response_rotation_delay

        proposed_targets: Dict[str, Vec3] = {}
        proposed_targets.update(self._response_circle_targets(drones, elapsed, rotating=rotating))
        proposed_targets.update(self._center_response_target())

        if len(proposed_targets) != 5:
            return None

        safe_targets = self._make_bundle_safe_or_fallback(drones, proposed_targets)

        if len(safe_targets) != 5:
            return None

        targets = {
            name: [float(pos[0]), float(pos[1]), float(pos[2])]
            for name, pos in safe_targets.items()
        }

        step = int(math.floor(elapsed / 0.5))
        move_duration = self.response_move_duration if not rotating else 2.0

        return {
            "mode": "fire_search",
            "step": int(step),
            "move_duration": float(move_duration),
            "hold_duration": 0.0,
            "targets": targets,
        }

    def _tick(self):
        if self.mode != "fire_search":
            if self.prev_mode == "fire_search":
                self.get_logger().info("Leaving fire_search mode.")

            self.start_time_ros = None
            self.anchor_xy = self.fixed_center_xy
            self._clear_fire_response_state()
            self.last_safe_targets = {}
            self.quadrant_by_drone = {}
            self.prev_mode = self.mode
            return

        drones = self._current_fire_search_drones()

        if not self._have_required_active_drones(drones):
            self._warn_every(
                "need_drones",
                "fire_search waiting: need cf10, cf11, cf12, cf13, cf14 active.",
            )
            return

        if not self._have_poses():
            self._warn_every(
                "need_poses",
                "fire_search waiting: missing pose for one or more drones.",
            )
            return

        if not self._ensure_anchor(drones):
            self._warn_every(
                "need_anchor",
                "fire_search waiting: could not set fixed origin anchor.",
            )
            return

        # Important: this now runs only after active drones and poses are confirmed.
        if self.prev_mode != "fire_search":
            self.get_logger().info("Entered fire_search mode.")
            self._reset_for_new_entry()

        if self.start_time_ros is None:
            self.start_time_ros = self._now_sec()

        elapsed = max(0.0, self._now_sec() - self.start_time_ros)
        step = int(math.floor(elapsed / self.cycle_duration))

        if self.return_to_search_active and self.return_start_time is not None:
            return_elapsed = max(0.0, self._now_sec() - self.return_start_time)

            if return_elapsed >= self.return_duration:
                self.get_logger().info(
                    "Safe return-to-search phase finished. Restarting normal fire search."
                )

                self._clear_fire_response_state()

                self.start_time_ros = self._now_sec()
                step = 0

                bundle = self._build_search_bundle(drones, step)
            else:
                bundle = self._build_return_to_search_bundle(drones)

        elif self.response_active and self.response_start_time is not None:
            response_elapsed = max(0.0, self._now_sec() - self.response_start_time)

            if response_elapsed >= self.response_total_duration:
                self.get_logger().info(
                    f"Fire response finished after {self.response_total_duration:.1f}s. "
                    f"Returning directly to nearest fire-search start points."
                )

                self._start_return_to_search_phase(drones)
                bundle = self._build_return_to_search_bundle(drones)
            else:
                self._publish_fire_report_once()
                bundle = self._build_response_bundle(drones, response_elapsed)

        else:
            bundle = self._build_search_bundle(drones, step)

        if bundle is None:
            self._warn_every("bundle_none", "fire_search bundle is None.")
            self.prev_mode = self.mode
            return

        self.targets_pub.publish(String(data=json.dumps(bundle)))
        self.prev_mode = self.mode


def main():
    rclpy.init()
    node = FireSearchFormationTargets()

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