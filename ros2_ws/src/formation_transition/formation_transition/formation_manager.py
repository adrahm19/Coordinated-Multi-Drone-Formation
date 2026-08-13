#!/usr/bin/env python3
import json
import math
from dataclasses import dataclass
from itertools import permutations
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from crazyflie_interfaces.srv import Arm, Takeoff, Land, GoTo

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


def lerp3(a: Vec3, b: Vec3, t: float) -> Vec3:
    t = max(0.0, min(1.0, t))
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


@dataclass
class TargetBundle:
    mode: str
    step: int
    move_duration: float
    hold_duration: float
    targets: Dict[str, Vec3]


class FormationManager(Node):
    def __init__(self):
        super().__init__("formation_manager")

        self.all_cfs = [f"cf{i}" for i in range(10, 17)]

        # ------------------------------------------------------------------
        # Safety / control settings
        # ------------------------------------------------------------------
        self.pose_timeout_s = 5.0
        self.height = 0.70
        self.min_distance = 0.15
        self.control_hz = 5.0
        self.path_check_samples = 25

        # Transition ring
        self.transition_ring_extra = 0.60
        self.transition_wait_s = 2.0
        self.transition_alt_step = 0.12
        self.transition_max_alt_layers = 3

        # Arm / takeoff / staging
        self.arm_wait_s = 1.5
        self.takeoff_duration_s = 3.0
        self.takeoff_wait_s = 2.5
        self.stage_wait_s = 2.5
        self.stage_extra = 0.60

        # Parking
        self.parking_radius = 1.0
        self.parking_slot_offset = 0.35
        self.parking_move_duration_s = 3.0
        self.parking_land_duration_s = 3.0

        # Outside landing line
        self.landing_x = -1.15          # outside negative x side
        self.landing_y_spacing = 0.40   # between landing spots
        self.landing_z = 0.40
        self.landing_stop_duration_s = 0.4
        self.landing_move_duration_s = 5.0
        self.landing_wait_s = 1.0
        self.landing_final_duration_s = 3.0

        self.landing_active = False
        self.landing_drones: List[str] = []

        # Requirements per mode
        self.square_n = 4
        self.circle_min = 4
        self.dual_circle_min = 6
        self.spiral_min = 4
        self.fire_search_n = 5

        # ------------------------------------------------------------------
        # Coordination state
        # ------------------------------------------------------------------
        self.mode = "idle"
        self.pending_mode: Optional[str] = None
        self.transition_next_mode: Optional[str] = None

        self.active_drones: List[str] = []
        self.flying: Dict[str, bool] = {n: False for n in self.all_cfs}

        # Parking state
        self.post_parking_mode: Optional[str] = None
        self.post_parking_active: List[str] = []
        self.parking_leavers: List[str] = []

        # ------------------------------------------------------------------
        # Pose tracking
        # ------------------------------------------------------------------
        self.last_pose_time: Dict[str, Optional[float]] = {n: None for n in self.all_cfs}
        self.last_pose_xyz: Dict[str, Optional[Vec3]] = {n: None for n in self.all_cfs}

        # ------------------------------------------------------------------
        # Phase machine
        # ------------------------------------------------------------------
        self.phase = "IDLE"
        self.phase_started_at = self._now()
        self.phase_until = 0.0
        self.phase_joiners: List[str] = []

        self.latest_bundle: Optional[TargetBundle] = None
        self.last_sent_step: Optional[int] = None

        # ------------------------------------------------------------------
        # Pub / sub
        # ------------------------------------------------------------------
        self.mode_pub = self.create_publisher(String, "/formation/mode", 10)
        self.active_pub = self.create_publisher(String, "/formation/active_drones", 10)
        self.status_pub = self.create_publisher(String, "/formation/status", 10)
        self.phase_pub = self.create_publisher(String, "/formation/phase", 10)
        self.eval_pub = self.create_publisher(String, "/formation/eval_active", 10)

        self.create_subscription(String, "/formation_cmd", self._cmd_cb, 10)
        self.create_subscription(String, "/formation/targets", self._targets_cb, 10)

        for name in self.all_cfs:
            self.create_subscription(
                PoseStamped,
                f"/{name}/pose",
                lambda msg, n=name: self._pose_cb(n, msg),
                10,
            )

        # ------------------------------------------------------------------
        # Service clients
        # ------------------------------------------------------------------
        self.arm_cli = {n: self.create_client(Arm, f"/{n}/arm") for n in self.all_cfs}
        self.to_cli = {n: self.create_client(Takeoff, f"/{n}/takeoff") for n in self.all_cfs}
        self.land_cli = {n: self.create_client(Land, f"/{n}/land") for n in self.all_cfs}
        self.goto_cli = {n: self.create_client(GoTo, f"/{n}/go_to") for n in self.all_cfs}

        self.timer = self.create_timer(1.0 / self.control_hz, self._tick)

        self.get_logger().info(
            "FormationManager ready. Commands on /formation_cmd: "
            "square | circle | dual_circle | spiral | fire_search | idle | land"
        )

    # ----------------------------------------------------------------------
    # Basic helpers
    # ----------------------------------------------------------------------

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def _pose_cb(self, name: str, msg: PoseStamped):
        self.last_pose_time[name] = self._now()
        p = msg.pose.position
        self.last_pose_xyz[name] = (float(p.x), float(p.y), float(p.z))

    def _cmd_cb(self, msg: String):
        cmd = msg.data.strip().lower()

        if cmd in ("square", "circle", "dual_circle", "spiral", "fire_search", "idle"):
            self.request_mode(cmd)

        elif cmd == "land":
            drones = [
                d for d in (self.active_drones if self.active_drones else self._available())
                if self.flying.get(d, False)
            ]

            ok = self._start_direct_landing_sequence(drones)

            if not ok:
                self.get_logger().warn(
                    "Direct landing sequence could not start. Keeping drones hovering."
                )

                self.mode = "idle"
                self.pending_mode = None
                self.transition_next_mode = None
                self.latest_bundle = None
                self.last_sent_step = None
                self._start_phase("RUN", 0.0, [])

                self._publish_coordination()
                self._publish_status()
                return

            self.post_parking_mode = None
            self.post_parking_active = []
            self.parking_leavers = []

            self._publish_coordination()
            self._publish_status()

    def _targets_cb(self, msg: String):
        try:
            data = json.loads(msg.data)

            mode = str(data["mode"]).strip().lower()
            step = int(data["step"])
            move_duration = float(data["move_duration"])
            hold_duration = float(data.get("hold_duration", 0.0))

            raw_targets = data["targets"]
            targets: Dict[str, Vec3] = {}

            for name, xyz in raw_targets.items():
                if not isinstance(xyz, list) or len(xyz) != 3:
                    continue

                targets[str(name)] = (
                    float(xyz[0]),
                    float(xyz[1]),
                    float(xyz[2]),
                )

            self.latest_bundle = TargetBundle(
                mode=mode,
                step=step,
                move_duration=move_duration,
                hold_duration=hold_duration,
                targets=targets,
            )

        except Exception as e:
            self.get_logger().warn(f"Bad /formation/targets payload: {e}")

    def request_mode(self, new_mode: str):
        self.pending_mode = new_mode
        self.get_logger().info(f"Requested mode: {new_mode}")

    def _publish_coordination(self):
        self.mode_pub.publish(String(data=self.mode))
        self.active_pub.publish(String(data=json.dumps(self.active_drones)))
        self.phase_pub.publish(String(data=self.phase))

        eval_active = "true" if self.phase == "RUN" else "false"
        self.eval_pub.publish(String(data=eval_active))

    def _publish_status(self, available: Optional[List[str]] = None):
        if available is None:
            available = self._available()

        status = {
            "mode": self.mode,
            "phase": self.phase,
            "phase_started_at": self.phase_started_at,
            "pending_mode": self.pending_mode,
            "transition_next_mode": self.transition_next_mode,
            "post_parking_mode": self.post_parking_mode,
            "parking_leavers": list(self.parking_leavers),
            "active_drones": list(self.active_drones),
            "available_drones": list(available),
            "flying": {name: bool(self.flying[name]) for name in sorted(self.all_cfs, key=cf_num)},
            "latest_bundle_mode": self.latest_bundle.mode if self.latest_bundle else None,
            "latest_bundle_step": self.latest_bundle.step if self.latest_bundle else None,
            "last_sent_step": self.last_sent_step,
            "ready_for_new_mode": self.phase in ("IDLE", "RUN"),
            "target_bundle_ready": (
                self.latest_bundle is not None and
                self.latest_bundle.mode == self.mode
            ),
            "pose_timeout_s": self.pose_timeout_s,
            "min_distance": self.min_distance,
            "path_check_samples": self.path_check_samples,
            "parking_radius": self.parking_radius,
            "parking_slot_offset": self.parking_slot_offset,
        }

        self.status_pub.publish(String(data=json.dumps(status)))

    def _available(self) -> List[str]:
        now = self._now()
        out = []

        for n in self.all_cfs:
            t = self.last_pose_time[n]

            if t is not None and (now - t) <= self.pose_timeout_s and self.last_pose_xyz[n] is not None:
                out.append(n)

        return sorted(out, key=cf_num)

    def _select_drones_for_mode(self, mode: str, available: List[str]) -> List[str]:
        if mode == "idle":
            return []

        if mode == "square":
            return available[: self.square_n]

        if mode == "circle":
            return list(available)

        if mode == "dual_circle":
            return list(available)

        if mode == "spiral":
            return list(available)

        if mode == "fire_search":
            required = ["cf10", "cf11", "cf12", "cf13", "cf14"]
            return [d for d in required if d in available]

        return []

    # ----------------------------------------------------------------------
    # Service wrappers
    # ----------------------------------------------------------------------

    def _arm(self, name: str, value: bool):
        cli = self.arm_cli[name]

        if not cli.service_is_ready():
            self.get_logger().warn(f"{name}: /arm service not ready")
            return

        req = Arm.Request()
        req.arm = bool(value)
        cli.call_async(req)

    def _takeoff(self, name: str, height: float):
        cli = self.to_cli[name]

        if not cli.service_is_ready():
            self.get_logger().warn(f"{name}: /takeoff service not ready")
            return

        req = Takeoff.Request()
        req.group_mask = 0
        req.height = float(height)

        sec = int(self.takeoff_duration_s)
        ns = int((self.takeoff_duration_s - sec) * 1e9)
        req.duration.sec = sec
        req.duration.nanosec = max(0, min(999_999_999, ns))

        cli.call_async(req)

    def _land(self, name: str, height: float = 0.05, duration_s: float = 3.0):
        cli = self.land_cli[name]

        if not cli.service_is_ready():
            self.get_logger().warn(f"{name}: /land service not ready")
            return

        req = Land.Request()
        req.group_mask = 0
        req.height = float(height)

        sec = int(duration_s)
        ns = int((duration_s - sec) * 1e9)
        req.duration.sec = sec
        req.duration.nanosec = max(0, min(999_999_999, ns))

        cli.call_async(req)

    def _goto(self, name: str, pos: Vec3, duration_s: float):
        cli = self.goto_cli[name]

        if not cli.service_is_ready():
            self.get_logger().warn(f"{name}: /go_to service not ready")
            return

        req = GoTo.Request()
        req.group_mask = 0
        req.relative = False
        req.goal.x = float(pos[0])
        req.goal.y = float(pos[1])
        req.goal.z = float(pos[2])
        req.yaw = 0.0

        sec = int(duration_s)
        ns = int((duration_s - sec) * 1e9)
        req.duration.sec = sec
        req.duration.nanosec = max(0, min(999_999_999, ns))

        cli.call_async(req)

    def _goto_many(self, targets: Dict[str, Vec3], duration_s: float):
        for d in sorted(targets.keys(), key=cf_num):
            self._goto(d, targets[d], duration_s)

    def _land_many(self, drones: List[str]):
        for d in sorted(drones, key=cf_num):
            self._land(d)
            self.flying[d] = False

    # ----------------------------------------------------------------------
    # Geometry / parking / transition helpers
    # ----------------------------------------------------------------------

    def _landing_line_points(self, count: int) -> List[Vec3]:
        """
        Landing points on one straight line outside the negative x side
        of the 2m x 2m flight area.

        Flight area:
            x from -1.0 to +1.0
            y from -1.0 to +1.0

        Landing line:
            x = -1.25
        """
        if count <= 0:
            return []

        points: List[Vec3] = []

        center_index = (count - 1) / 2.0

        for i in range(count):
            y = (i - center_index) * self.landing_y_spacing
            points.append((self.landing_x, y, self.landing_z))

        return points
    
    def _outside_landing_positions(self, drones: List[str]) -> Dict[str, Vec3]:
        """
        Assign each drone to the nearest free landing point on the negative-x line.
        """
        drones = sorted(drones, key=cf_num)

        if not drones:
            return {}

        candidate_points = self._landing_line_points(len(drones))

        assigned = self._assign_nearest_points(drones, candidate_points)

        if len(assigned) != len(drones):
            self.get_logger().warn("Nearest outside landing assignment failed")
            return {}

        return assigned
    
    def _start_direct_landing_sequence(self, drones: List[str]) -> bool:
        """
        Immediate landing behavior:
        1. Stop current formation by switching to idle.
        2. Clear old formation bundle so no more circle/square targets are dispatched.
        3. Send each drone a short go_to to its current position to override old movement.
        4. After a short stop phase, compute nearest landing-line targets.
        """
        drones = sorted([d for d in drones if self.flying.get(d, False)], key=cf_num)

        if not drones:
            self.get_logger().warn("No flying drones to land.")
            return False

        current_positions = self._current_positions_for(drones)

        if current_positions is None:
            self.get_logger().warn("Cannot start landing sequence because current poses are missing.")
            return False

        # Stop all formation behavior immediately
        self.mode = "idle"
        self.pending_mode = None
        self.transition_next_mode = None
        self.active_drones = list(drones)
        self.latest_bundle = None
        self.last_sent_step = None

        self.landing_active = True
        self.landing_drones = list(drones)

        # Send a short hold command to override the last circle/square/fire_search command
        hold_targets: Dict[str, Vec3] = {}

        for d in drones:
            x, y, z = current_positions[d]
            hold_targets[d] = (x, y, max(z, self.landing_z))

        self._goto_many(hold_targets, duration_s=self.landing_stop_duration_s)

        self._start_phase(
            "LANDING_STOP",
            self.landing_stop_duration_s,
            drones,
        )

        self.get_logger().warn(
            f"Landing requested. Stopping current formation first for drones: {drones}"
        )

        return True

    def _flight_area_center(self) -> Vec3:
        return (0.0, 0.0, self.height)

    def _centroid(self, drones: List[str]) -> Vec3:
        xs, ys = [], []

        for d in drones:
            p = self.last_pose_xyz.get(d)

            if p is None:
                continue

            xs.append(p[0])
            ys.append(p[1])

        if not xs:
            return (0.0, 0.0, self.height)

        return (sum(xs) / len(xs), sum(ys) / len(ys), self.height)

    def _assign_nearest_points(self, drones: List[str], candidate_points: List[Vec3]) -> Dict[str, Vec3]:
        drones = sorted(drones, key=cf_num)
        n = len(drones)

        if n == 0 or len(candidate_points) < n:
            return {}

        best_cost = float("inf")
        best_assignment: Dict[str, Vec3] = {}

        for perm in permutations(range(len(candidate_points)), n):
            cost = 0.0
            trial: Dict[str, Vec3] = {}

            for d, point_idx in zip(drones, perm):
                p = self.last_pose_xyz.get(d)

                if p is None:
                    cost = float("inf")
                    break

                q = candidate_points[point_idx]
                cost += dist2(p, q)
                trial[d] = q

            if cost < best_cost:
                best_cost = cost
                best_assignment = trial

        return best_assignment

    def _parking_positions(
        self,
        drones: List[str],
        blocker_drones: Optional[List[str]] = None,
    ) -> Dict[str, Vec3]:
        """
        Assign each leaving drone to the nearest safe parking slot.

        Now a drone on the left side of the ring gets a nearby left-side
        parking point instead of crossing the full formation area.
        """
        drones = sorted(drones, key=cf_num)

        if not drones:
            return {}

        blocker_drones = blocker_drones or []

        blocker_positions: List[Vec3] = []

        for b in blocker_drones:
            p = self.last_pose_xyz.get(b)

            if p is not None:
                blocker_positions.append(p)

        candidate_points: List[Vec3] = []

        slot_count = max(12, len(self.all_cfs) * 2)
        effective_radius = self.parking_radius + self.parking_slot_offset

        for i in range(slot_count):
            ang = 2.0 * math.pi * i / slot_count

            pt = (
                effective_radius * math.cos(ang),
                effective_radius * math.sin(ang),
                self.height,
            )

            clear = True

            for bp in blocker_positions:
                if dist2(pt, bp) < (self.min_distance + self.parking_slot_offset) ** 2:
                    clear = False
                    break

            if clear:
                candidate_points.append(pt)

        if len(candidate_points) < len(drones):
            self.get_logger().warn(
                "Not enough clear parking slots away from blockers. "
                "Using full parking ring candidate set."
            )

            candidate_points = []

            for i in range(slot_count):
                ang = 2.0 * math.pi * i / slot_count

                candidate_points.append(
                    (
                        effective_radius * math.cos(ang),
                        effective_radius * math.sin(ang),
                        self.height,
                    )
                )

        assigned = self._assign_nearest_points(drones, candidate_points)

        if len(assigned) != len(drones):
            self.get_logger().warn("Nearest parking assignment failed")
            return {}

        return assigned

    def _stage_positions(self, drones: List[str], center: Vec3) -> Dict[str, Vec3]:
        cx, cy, _ = center
        n = len(drones)

        if n <= 0:
            return {}

        base_r = self.min_distance / (2.0 * math.sin(math.pi / max(3, n)))
        r = base_r + self.stage_extra

        out: Dict[str, Vec3] = {}

        for i, d in enumerate(sorted(drones, key=cf_num)):
            ang = 2.0 * math.pi * i / n

            out[d] = (
                cx + r * math.cos(ang),
                cy + r * math.sin(ang),
                self.height,
            )

        return out

    def _transition_ring_positions(self, drones: List[str], center: Vec3) -> Dict[str, Vec3]:
        cx, cy, _ = center
        n = len(drones)

        if n <= 0:
            return {}

        base_r = self.min_distance / (2.0 * math.sin(math.pi / max(3, n)))
        r = base_r + self.transition_ring_extra

        candidate_points: List[Vec3] = []

        for i in range(n):
            ang = 2.0 * math.pi * i / n
            z = self.height + self.transition_alt_step * (i % self.transition_max_alt_layers)

            candidate_points.append(
                (
                    cx + r * math.cos(ang),
                    cy + r * math.sin(ang),
                    z,
                )
            )

        return self._assign_nearest_points(drones, candidate_points)

    def _transition_ring_positions_avoiding_blockers(
        self,
        drones: List[str],
        center: Vec3,
        blocker_drones: List[str],
    ) -> Dict[str, Vec3]:
        cx, cy, _ = center
        n = len(drones)

        if n <= 0:
            return {}

        base_r = self.min_distance / (2.0 * math.sin(math.pi / max(3, n)))
        r = base_r + self.transition_ring_extra + 0.40

        blocker_positions = []

        for b in blocker_drones:
            p = self.last_pose_xyz.get(b)

            if p is not None:
                blocker_positions.append(p)

        safe_candidates: List[Vec3] = []
        candidate_count = max(16, n * 4)

        for i in range(candidate_count):
            ang = 2.0 * math.pi * i / candidate_count
            z = self.height + self.transition_alt_step * (i % self.transition_max_alt_layers)

            pt = (
                cx + r * math.cos(ang),
                cy + r * math.sin(ang),
                z,
            )

            too_close = False

            for bp in blocker_positions:
                if dist2(pt, bp) < (self.min_distance + 0.12) ** 2:
                    too_close = True
                    break

            if not too_close:
                safe_candidates.append(pt)

        if len(safe_candidates) < n:
            self.get_logger().warn(
                "Not enough safe staging points away from blockers; "
                "falling back to normal transition ring"
            )

            return self._transition_ring_positions(drones, center)

        return self._assign_nearest_points(drones, safe_candidates)

    # ----------------------------------------------------------------------
    # Safety checks
    # ----------------------------------------------------------------------

    def _targets_respect_min_distance(self, targets: Dict[str, Vec3], drones: List[str]) -> bool:
        md2 = self.min_distance * self.min_distance
        drones = sorted(drones, key=cf_num)

        for i in range(len(drones)):
            for j in range(i + 1, len(drones)):
                a, b = drones[i], drones[j]

                if a in targets and b in targets:
                    if dist2(targets[a], targets[b]) < md2:
                        self.get_logger().warn(
                            f"Unsafe target spacing: {a} and {b} below {self.min_distance:.2f} m"
                        )

                        return False

        return True

    def _current_positions_for(self, drones: List[str]) -> Optional[Dict[str, Vec3]]:
        out: Dict[str, Vec3] = {}

        for d in drones:
            p = self.last_pose_xyz.get(d)

            if p is None:
                self.get_logger().warn(f"Missing current pose for {d}; cannot do path safety check")
                return None

            out[d] = p

        return out

    def _path_is_safe(
        self,
        start_positions: Dict[str, Vec3],
        end_positions: Dict[str, Vec3],
        drones: List[str],
        samples: Optional[int] = None,
    ) -> bool:
        if samples is None:
            samples = self.path_check_samples

        md2 = self.min_distance * self.min_distance
        drones = sorted(drones, key=cf_num)

        for d in drones:
            if d not in start_positions or d not in end_positions:
                self.get_logger().warn(f"Path safety check missing positions for {d}")
                return False

        for k in range(samples + 1):
            t = k / float(samples)
            interp: Dict[str, Vec3] = {}

            for d in drones:
                interp[d] = lerp3(start_positions[d], end_positions[d], t)

            for i in range(len(drones)):
                for j in range(i + 1, len(drones)):
                    a, b = drones[i], drones[j]

                    if dist2(interp[a], interp[b]) < md2:
                        self.get_logger().warn(
                            f"Unsafe path detected between {a} and {b} at t={t:.2f}"
                        )

                        return False

        return True

    def _targets_clear_of_blockers(
        self,
        moving_targets: Dict[str, Vec3],
        moving_drones: List[str],
        blocker_positions: Dict[str, Vec3],
    ) -> bool:
        md2 = self.min_distance * self.min_distance

        for d in moving_drones:
            if d not in moving_targets:
                continue

            td = moving_targets[d]

            for bname, bpos in blocker_positions.items():
                if d == bname:
                    continue

                if dist2(td, bpos) < md2:
                    self.get_logger().warn(
                        f"Unsafe target spacing: moving drone {d} too close to blocker {bname}"
                    )

                    return False

        return True

    def _paths_clear_of_blockers(
        self,
        start_positions: Dict[str, Vec3],
        end_positions: Dict[str, Vec3],
        moving_drones: List[str],
        blocker_positions: Dict[str, Vec3],
        samples: Optional[int] = None,
    ) -> bool:
        if samples is None:
            samples = self.path_check_samples

        md2 = self.min_distance * self.min_distance

        for d in moving_drones:
            if d not in start_positions or d not in end_positions:
                self.get_logger().warn(f"Missing start/end position for moving drone {d}")
                return False

        for k in range(samples + 1):
            t = k / float(samples)

            for d in moving_drones:
                p = lerp3(start_positions[d], end_positions[d], t)

                for bname, bpos in blocker_positions.items():
                    if d == bname:
                        continue

                    if dist2(p, bpos) < md2:
                        self.get_logger().warn(
                            f"Unsafe path: {d} too close to blocker {bname} at t={t:.2f}"
                        )

                        return False

        return True

    def _safe_dispatch_targets(
        self,
        drones: List[str],
        targets: Dict[str, Vec3],
        duration_s: float,
        reason: str,
        blocker_drones: Optional[List[str]] = None,
    ) -> bool:
        drones = sorted([d for d in drones if d in targets], key=cf_num)

        if not drones:
            self.get_logger().warn(f"No drones to dispatch for {reason}")
            return False

        if not self._targets_respect_min_distance(targets, drones):
            self.get_logger().warn(f"Blocked unsafe command ({reason}): final spacing check failed")
            return False

        starts = self._current_positions_for(drones)

        if starts is None:
            self.get_logger().warn(f"Blocked unsafe command ({reason}): current poses unavailable")
            return False

        if not self._path_is_safe(starts, targets, drones):
            self.get_logger().warn(f"Blocked unsafe command ({reason}): path safety check failed")
            return False

        blocker_positions: Dict[str, Vec3] = {}

        if blocker_drones:
            for b in blocker_drones:
                p = self.last_pose_xyz.get(b)

                if p is None:
                    self.get_logger().warn(
                        f"Blocked unsafe command ({reason}): blocker {b} has no known pose"
                    )

                    return False

                blocker_positions[b] = p

            if not self._targets_clear_of_blockers(targets, drones, blocker_positions):
                self.get_logger().warn(
                    f"Blocked unsafe command ({reason}): moving targets conflict with blockers"
                )

                return False

            if not self._paths_clear_of_blockers(starts, targets, drones, blocker_positions):
                self.get_logger().warn(
                    f"Blocked unsafe command ({reason}): moving paths conflict with blockers"
                )

                return False

        self._goto_many({d: targets[d] for d in drones}, duration_s=duration_s)
        return True

    # ----------------------------------------------------------------------
    # Phase helpers
    # ----------------------------------------------------------------------

    def _start_phase(self, phase: str, wait_s: float, joiners: List[str]):
        self.phase = phase
        self.phase_started_at = self._now()
        self.phase_until = self.phase_started_at + wait_s
        self.phase_joiners = list(joiners)

    def _mode_requirements_ok(self, desired: str, selected: List[str]) -> bool:
        if desired == "square" and len(selected) < self.square_n:
            self.get_logger().warn(
                f"Need {self.square_n} drones for square, but only {len(selected)} available."
            )
            return False

        if desired == "circle" and len(selected) < self.circle_min:
            self.get_logger().warn(
                f"Need at least {self.circle_min} drones for circle, but only {len(selected)} available."
            )
            return False

        if desired == "dual_circle" and len(selected) < self.dual_circle_min:
            self.get_logger().warn(
                f"Need at least {self.dual_circle_min} drones for dual_circle, but only {len(selected)} available."
            )
            return False

        if desired == "spiral" and len(selected) < self.spiral_min:
            self.get_logger().warn(
                f"Need at least {self.spiral_min} drones for spiral, but only {len(selected)} available."
            )
            return False

        if desired == "fire_search" and len(selected) < self.fire_search_n:
            self.get_logger().warn(
                f"Need {self.fire_search_n} drones for fire_search, but only {len(selected)} available."
            )
            return False

        return True

    def _begin_requested_mode(self, desired: str, available: List[str]) -> bool:
        selected = self._select_drones_for_mode(desired, available)

        if desired != "idle" and not self._mode_requirements_ok(desired, selected):
            return False

        if desired == "idle":
            hovering = [d for d in self.active_drones if self.flying.get(d, False)]

            self.mode = "idle"
            self.active_drones = hovering
            self.latest_bundle = None
            self.last_sent_step = None
            self.transition_next_mode = None
            self.phase_joiners = []
            self._start_phase("RUN", 0.0, [])
            self._publish_coordination()
            self._publish_status(available)

            self.get_logger().info(f"Hovering in place with drones: {hovering}")
            return True

        old_active = list(self.active_drones)
        new_active = list(selected)

        leavers = [
            d for d in old_active
            if d not in new_active and self.flying.get(d, False)
        ]

        if leavers:
            self.get_logger().info(
                f"Parking drones not used in new mode before landing: {leavers}"
            )

            blockers = [
                d for d in old_active
                if d not in leavers and self.flying.get(d, False)
            ]

            parking_targets = self._parking_positions(
                drones=leavers,
                blocker_drones=blockers,
            )

            if len(parking_targets) != len(leavers):
                self.get_logger().warn(
                    f"Could not generate parking targets before switching to {desired}"
                )
                return False

            ok = self._safe_dispatch_targets(
                drones=leavers,
                targets=parking_targets,
                duration_s=self.parking_move_duration_s,
                reason=f"nearest_parking_before_{desired}",
                blocker_drones=blockers,
            )

            if not ok:
                self.get_logger().warn(
                    f"Could not safely move leavers to nearest parking before switching to {desired}. "
                    f"Keeping request pending."
                )
                return False

            self.post_parking_mode = desired
            self.post_parking_active = list(new_active)
            self.parking_leavers = list(leavers)

            # Keep old active until leavers have parked and landed.
            # But publish desired mode so target generator prepares the next formation.
            self.mode = desired
            self.active_drones = old_active
            self.latest_bundle = None
            self.last_sent_step = None
            self._publish_coordination()

            self._start_phase(
                "PARKING",
                self.parking_move_duration_s,
                leavers,
            )

            return True

        joiners = [
            d for d in new_active
            if (d not in old_active) or (not self.flying.get(d, False))
        ]

        self.mode = desired
        self.active_drones = new_active
        self.latest_bundle = None
        self.last_sent_step = None
        self.transition_next_mode = None
        self._publish_coordination()

        if joiners:
            for d in joiners:
                self._arm(d, True)

            self._start_phase("ARMING", self.arm_wait_s, joiners)

        else:
            self._start_phase("RUN", 0.0, [])

        return True

    def _start_transition_to_mode(self, desired: str, available: List[str]) -> bool:
        if not self.active_drones:
            return self._begin_requested_mode(desired, available)

        center = self._flight_area_center()
        ring_targets = self._transition_ring_positions(self.active_drones, center)

        if len(ring_targets) != len(self.active_drones):
            self.get_logger().warn("Transition ring generation failed; keeping current mode")
            return False

        ok = self._safe_dispatch_targets(
            drones=self.active_drones,
            targets=ring_targets,
            duration_s=self.transition_wait_s,
            reason=f"transition_ring_to_{desired}",
        )

        if not ok:
            self.get_logger().warn(
                f"Could not safely move to transition ring for mode switch to '{desired}'. "
                f"Keeping request pending."
            )
            return False

        self.transition_next_mode = desired
        self._start_phase("TRANSITION", self.transition_wait_s, list(self.active_drones))

        self.get_logger().info(f"Transition ring started. Next mode after transition: {desired}")
        return True

    def _dispatch_current_bundle_if_ready(self):
        if self.phase != "RUN":
            return

        if not self.active_drones:
            return

        if self.latest_bundle is None:
            return

        if self.latest_bundle.mode != self.mode:
            return

        if self.latest_bundle.step == self.last_sent_step:
            return

        missing = [d for d in self.active_drones if d not in self.latest_bundle.targets]

        if missing:
            self.get_logger().warn(f"Waiting for bundle targets for {missing}")
            return

        targets = {d: self.latest_bundle.targets[d] for d in self.active_drones}

        ok = self._safe_dispatch_targets(
            drones=self.active_drones,
            targets=targets,
            duration_s=self.latest_bundle.move_duration,
            reason=f"bundle_step_{self.latest_bundle.step}_{self.mode}",
        )

        if not ok:
            self.get_logger().warn(
                f"Blocked unsafe bundle step {self.latest_bundle.step} for mode {self.mode}"
            )
            return

        self.last_sent_step = self.latest_bundle.step

        self.get_logger().info(
            f"Dispatched safe step {self.latest_bundle.step} for mode {self.mode} "
            f"with move_duration={self.latest_bundle.move_duration:.2f}s"
        )

    # ----------------------------------------------------------------------
    # Main tick
    # ----------------------------------------------------------------------

    def _tick(self):
        now = self._now()
        available = self._available()

        self._publish_coordination()
        self._publish_status(available)

        # --------------------------------------------------------------
        # Remove lost drones
        #
        # IMPORTANT:
        # Do NOT remove drones during ARMING / TAKEOFF / STAGING / TRANSITION.
        # When fire_search is started as the first formation, the drones need time
        # to take off, publish stable poses, and move to staging.
        # --------------------------------------------------------------
        allow_pose_loss_check = (
            self.active_drones
            and self.phase == "RUN"
            and not self.landing_active
            and (now - self.phase_started_at) > 5.0
        )

        if allow_pose_loss_check:
            still = [d for d in self.active_drones if d in available]

            if still != self.active_drones:
                lost = [d for d in self.active_drones if d not in still]

                self.get_logger().warn(f"Drones lost (pose timeout): {lost}. Active now: {still}")
                self.active_drones = still

                if self.mode != "idle":
                    selected = self._select_drones_for_mode(self.mode, still)

                    if not self._mode_requirements_ok(self.mode, selected):
                        self.get_logger().warn(
                            f"Current mode '{self.mode}' no longer safe after drone loss. Going idle."
                        )

                        self.mode = "idle"
                        self.phase = "IDLE"
                        self.active_drones = []
                        self.latest_bundle = None
                        self.last_sent_step = None
                        self.pending_mode = None
                        self.transition_next_mode = None

                        self.post_parking_mode = None
                        self.post_parking_active = []
                        self.parking_leavers = []

                        self._publish_coordination()
                        self._publish_status(available)
                        return

        # --------------------------------------------------------------
        # Handle pending mode requests
        # --------------------------------------------------------------
        if self.pending_mode is not None and self.phase in ("IDLE", "RUN"):
            desired = self.pending_mode

            if desired == self.mode and self.phase == "RUN":
                self.pending_mode = None

            elif self.phase == "IDLE" or not self.active_drones:
                ok = self._begin_requested_mode(desired, available)

                if ok:
                    self.pending_mode = None

                return

            else:
                started = self._start_transition_to_mode(desired, available)

                if started:
                    self.pending_mode = None

                return

        # --------------------------------------------------------------
        # Phase progression
        # --------------------------------------------------------------
        if not self.active_drones and self.phase != "IDLE":
            return
        if self.phase == "LANDING_STOP":
            if now < self.phase_until:
                return

            drones = list(self.landing_drones)

            landing_targets = self._outside_landing_positions(drones)

            if len(landing_targets) != len(drones):
                self.get_logger().warn(
                    "Could not create landing targets after stop phase. Keeping drones hovering."
                )
                self.landing_active = False
                self.landing_drones = []
                self._start_phase("RUN", 0.0, [])
                return

            ok = self._safe_dispatch_targets(
                drones=drones,
                targets=landing_targets,
                duration_s=self.landing_move_duration_s,
                reason="direct_landing_after_stop",
            )

            if not ok:
                self.get_logger().warn(
                    "Could not safely move drones directly to landing line. Keeping drones hovering."
                )
                self.landing_active = False
                self.landing_drones = []
                self._start_phase("RUN", 0.0, [])
                return

            self._start_phase(
                "LANDING_LINE",
                self.landing_move_duration_s + self.landing_wait_s,
                drones,
            )

            self.get_logger().warn(
                f"Moving directly to nearest landing-line positions: {landing_targets}"
            )

            return
        
        if self.phase == "LANDING_LINE":
            if now < self.phase_until:
                return

            drones = list(self.landing_drones)

            self.get_logger().warn(
                f"Landing drones from negative-x outside landing line: {drones}"
            )

            for d in drones:
                self._land(d, duration_s=self.landing_final_duration_s)
                self.flying[d] = False

            self.landing_active = False
            self.landing_drones = []

            self.mode = "idle"
            self.pending_mode = None
            self.transition_next_mode = None
            self.active_drones = []
            self.phase = "IDLE"
            self.latest_bundle = None
            self.last_sent_step = None

            self._publish_coordination()
            self._publish_status(available)
            return

        if self.phase == "PARKING":
            if now < self.phase_until:
                return

            leavers = list(self.parking_leavers)

            if leavers:
                self.get_logger().info(f"Parking complete. Landing parked drones: {leavers}")

                for d in leavers:
                    self._land(d, duration_s=self.parking_land_duration_s)
                    self.flying[d] = False

            desired = self.post_parking_mode
            new_active = list(self.post_parking_active)

            self.parking_leavers = []
            self.post_parking_mode = None
            self.post_parking_active = []

            if desired is None:
                self.get_logger().warn("Parking phase ended but no next mode was stored")
                self._start_phase("RUN", 0.0, [])
                return

            self.mode = desired
            self.active_drones = new_active
            self.latest_bundle = None
            self.last_sent_step = None
            self.transition_next_mode = None
            self._publish_coordination()

            joiners = [
                d for d in new_active
                if not self.flying.get(d, False)
            ]

            if joiners:
                for d in joiners:
                    self._arm(d, True)

                self._start_phase("ARMING", self.arm_wait_s, joiners)

            else:
                self._start_phase("RUN", 0.0, [])

            return

        if self.phase == "ARMING":
            if now < self.phase_until:
                return

            for d in self.phase_joiners:
                self._takeoff(d, self.height)
                self.flying[d] = True

            self._start_phase("TAKEOFF", self.takeoff_wait_s, self.phase_joiners)
            return

        if self.phase == "TAKEOFF":
            if now < self.phase_until:
                return

            joiners = list(self.phase_joiners)

            if joiners:
                center = self._flight_area_center()

                blockers = [
                    d for d in self.active_drones
                    if d not in joiners and self.flying.get(d, False)
                ]

                staged = self._transition_ring_positions_avoiding_blockers(
                    joiners,
                    center,
                    blockers,
                )

                ok = self._safe_dispatch_targets(
                    drones=joiners,
                    targets=staged,
                    duration_s=2.0,
                    reason="post_takeoff_staging",
                    blocker_drones=blockers,
                )

                if not ok:
                    self.get_logger().warn("Blocked unsafe staging move after takeoff")
                    return

                self._start_phase("STAGING", self.stage_wait_s, joiners)

            else:
                self._start_phase("RUN", 0.0, [])

            return

        if self.phase == "STAGING":
            if now < self.phase_until:
                return

            self._start_phase("RUN", 0.0, [])
            return

        if self.phase == "TRANSITION":
            if now < self.phase_until:
                return

            next_mode = self.transition_next_mode
            self.transition_next_mode = None

            if next_mode is None:
                self.get_logger().warn("Transition phase ended but no next mode was set")
                self._start_phase("RUN", 0.0, [])
                return

            self.get_logger().info(f"Transition ring complete. Switching to mode: {next_mode}")

            ok = self._begin_requested_mode(next_mode, available)

            if not ok:
                self.get_logger().warn(
                    f"Could not complete switch to {next_mode} after transition. "
                    f"Keeping request pending so it will retry automatically."
                )

                self.pending_mode = next_mode
                self._start_phase("RUN", 0.0, [])

            return

        self._dispatch_current_bundle_if_ready()


def main():
    rclpy.init()
    node = FormationManager()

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