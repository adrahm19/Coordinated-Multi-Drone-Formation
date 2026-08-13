#!/usr/bin/env python3
import json
import math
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


def lerp3(a: Vec3, b: Vec3, t: float) -> Vec3:
    t = max(0.0, min(1.0, t))
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


class SpiralTargets(Node):
    """

    FLOW
    ----
    1) All drones gather in the bottom waiting line
    2) One by one they launch upward through the helix
    3) After finishing the upward helix, they join the top waiting line
    4) When all drones are in the top waiting line, direction changes
    5) One by one they launch downward through the helix
    6) After finishing the downward helix, they join the bottom waiting line
    7) Repeat forever

    Important behavior
    ------------------
    - PRE_LAUNCH keeps the drone fixed in its exact line slot
    - A drone is removed from its line only when it actually starts the helix
    - Joining the opposite line happens at the END of that line
    """

    def __init__(self):
        super().__init__("spiral_targets")

        self.all_cfs = [f"cf{i}" for i in range(10, 17)]

        # Geometry
        self.height = 0.40
        self.helix_radius = 0.40
        self.helix_top_z = 1.50
        self.helix_turns = 3.0

        # Waiting lines
        self.line_spacing = 0.40
        self.bottom_line_y_offset = -0.90
        self.top_line_y_offset = 0.90

        # Durations
        self.move_to_initial_line_duration = 2.5
        self.pre_launch_delay_s = 1.5
        self.helix_duration = 12.0
        self.join_line_duration = 2.0

        # Start next drone after previous one is halfway through helix
        self.launch_spacing_s = self.helix_duration / 2.0

        # Publish timing
        self.timer_period_s = 0.3
        self.move_duration = 1.0
        self.hold_duration = 0.0

        # Runtime state
        self.mode = "idle"
        self.prev_mode = "idle"
        self.active_drones: List[str] = []
        self.last_pose: Dict[str, Optional[Vec3]] = {n: None for n in self.all_cfs}

        self.initialized = False
        self.anchor_xy: Tuple[float, float] = (0.0, 0.0)

        # Drone ordering and states
        self.sequence: List[str] = []
        self.bottom_line_order: List[str] = []
        self.top_line_order: List[str] = []

        # States:
        # WAIT_BOTTOM, PRE_LAUNCH_BOTTOM, HELIX_UP, JOIN_TOP,
        # WAIT_TOP, PRE_LAUNCH_TOP, HELIX_DOWN, JOIN_BOTTOM
        self.drone_state: Dict[str, str] = {}
        self.drone_phase_start: Dict[str, float] = {}

        # Current cycle launch side: "bottom" or "top"
        self.launch_side = "bottom"
        self.next_launch_time = 0.0

        # System phase
        self.system_phase = "IDLE"  # MOVE_TO_INITIAL_LINE | RUN
        self.phase_start_t = 0.0

        self.publish_step = 0

        # ROS topics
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
        self.timer = self.create_timer(self.timer_period_s, self._tick)

        self.get_logger().info(
            "SpiralTargets ready (bottom line <-> helix up/down <-> top line loop)."
        )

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

    def _can_initialize(self) -> bool:
        drones = sorted(self.active_drones, key=cf_num)
        if len(drones) < 1:
            return False
        for d in drones:
            if self.last_pose.get(d) is None:
                return False
        return True

    def _line_slot_pos(self, side: str, slot_idx: int, total_slots: int) -> Vec3:
        cx, cy = self.anchor_xy

        if side == "bottom":
            y = cy + self.bottom_line_y_offset
            z = self.height
        else:
            y = cy + self.top_line_y_offset
            z = self.helix_top_z

        if total_slots <= 1:
            x = cx
        else:
            total_width = (total_slots - 1) * self.line_spacing
            x_start = cx - total_width / 2.0
            x = x_start + slot_idx * self.line_spacing

        return (x, y, z)

    def _helix_point(self, s: float) -> Vec3:
        """
        Helix from bottom edge (s=0) to top edge (s=1)
        """
        s = max(0.0, min(1.0, s))
        cx, cy = self.anchor_xy

        theta = 2.0 * math.pi * self.helix_turns * s
        x = cx + self.helix_radius * math.cos(theta)
        y = cy + self.helix_radius * math.sin(theta)
        z = self.height + (self.helix_top_z - self.height) * s
        return (x, y, z)

    def _helix_bottom_edge(self) -> Vec3:
        return self._helix_point(0.0)

    def _helix_top_edge(self) -> Vec3:
        return self._helix_point(1.0)

    def _publish_bundle(self, targets: Dict[str, Vec3]):
        msg_targets = {
            d: [float(p[0]), float(p[1]), float(p[2])]
            for d, p in targets.items()
        }

        bundle = {
            "mode": "spiral",
            "step": int(self.publish_step),
            "move_duration": float(self.move_duration),
            "hold_duration": float(self.hold_duration),
            "targets": msg_targets,
        }

        self.targets_pub.publish(String(data=json.dumps(bundle)))
        self.publish_step += 1

    def _enter_spiral_mode(self):
        drones = sorted(self.active_drones, key=cf_num)

        self.anchor_xy = self._choose_anchor_from_current_positions(drones)
        self.sequence = list(drones)

        # Start with all drones in the bottom waiting line
        self.bottom_line_order = list(drones)
        self.top_line_order = []

        self.drone_state = {d: "WAIT_BOTTOM" for d in drones}
        self.drone_phase_start = {d: 0.0 for d in drones}

        self.launch_side = "bottom"
        self.next_launch_time = 0.0

        self.initialized = True
        self.publish_step = 0

        self.system_phase = "MOVE_TO_INITIAL_LINE"
        self.phase_start_t = self._now_sec()

        self.get_logger().info(
            f"Spiral initialized. anchor={self.anchor_xy}, start side=bottom"
        )

    def _build_targets_move_to_initial_line(self) -> Dict[str, Vec3]:
        targets: Dict[str, Vec3] = {}
        total = len(self.bottom_line_order)

        for i, d in enumerate(self.bottom_line_order):
            targets[d] = self._line_slot_pos("bottom", i, total)

        return targets

    def _front_waiting_drone(self) -> Optional[str]:
        if self.launch_side == "bottom":
            for d in self.bottom_line_order:
                if self.drone_state.get(d) == "WAIT_BOTTOM":
                    return d
        else:
            for d in self.top_line_order:
                if self.drone_state.get(d) == "WAIT_TOP":
                    return d
        return None

    def _launch_ready_drones(self, now: float):
        while now >= self.next_launch_time:
            d = self._front_waiting_drone()
            if d is None:
                break

            if self.launch_side == "bottom":
                self.drone_state[d] = "PRE_LAUNCH_BOTTOM"
                self.drone_phase_start[d] = now
                self.get_logger().info(f"{d} -> PRE_LAUNCH_BOTTOM")
            else:
                self.drone_state[d] = "PRE_LAUNCH_TOP"
                self.drone_phase_start[d] = now
                self.get_logger().info(f"{d} -> PRE_LAUNCH_TOP")

            self.next_launch_time = now + self.launch_spacing_s
            break

    def _remove_from_line(self, side: str, drone: str):
        if side == "bottom":
            if drone in self.bottom_line_order:
                self.bottom_line_order.remove(drone)
        else:
            if drone in self.top_line_order:
                self.top_line_order.remove(drone)

    def _append_to_line(self, side: str, drone: str):
        if side == "bottom":
            if drone not in self.bottom_line_order:
                self.bottom_line_order.append(drone)
        else:
            if drone not in self.top_line_order:
                self.top_line_order.append(drone)

    def _all_drones_waiting_on_side(self, side: str) -> bool:
        if side == "bottom":
            if len(self.bottom_line_order) != len(self.sequence):
                return False
            return all(self.drone_state.get(d) == "WAIT_BOTTOM" for d in self.sequence)
        else:
            if len(self.top_line_order) != len(self.sequence):
                return False
            return all(self.drone_state.get(d) == "WAIT_TOP" for d in self.sequence)

    def _maybe_switch_direction(self, now: float):
        # Finished all upward launches -> all drones now waiting at top
        if self.launch_side == "bottom" and self._all_drones_waiting_on_side("top"):
            self.launch_side = "top"
            self.next_launch_time = now
            self.get_logger().info("All drones reached top line. Switching direction: DOWN")

        # Finished all downward launches -> all drones now waiting at bottom
        elif self.launch_side == "top" and self._all_drones_waiting_on_side("bottom"):
            self.launch_side = "bottom"
            self.next_launch_time = now
            self.get_logger().info("All drones reached bottom line. Switching direction: UP")

    def _update_drone_states(self, now: float):
        for d in list(self.sequence):
            state = self.drone_state.get(d, "")
            elapsed = now - self.drone_phase_start.get(d, now)

            if state == "PRE_LAUNCH_BOTTOM" and elapsed >= self.pre_launch_delay_s:
                self._remove_from_line("bottom", d)
                self.drone_state[d] = "HELIX_UP"
                self.drone_phase_start[d] = now
                self.get_logger().info(f"{d} -> HELIX_UP")

            elif state == "HELIX_UP" and elapsed >= self.helix_duration:
                self.drone_state[d] = "JOIN_TOP"
                self.drone_phase_start[d] = now
                self.get_logger().info(f"{d} -> JOIN_TOP")

            elif state == "JOIN_TOP" and elapsed >= self.join_line_duration:
                self._append_to_line("top", d)
                self.drone_state[d] = "WAIT_TOP"
                self.drone_phase_start[d] = now
                self.get_logger().info(f"{d} -> WAIT_TOP")

            elif state == "PRE_LAUNCH_TOP" and elapsed >= self.pre_launch_delay_s:
                self._remove_from_line("top", d)
                self.drone_state[d] = "HELIX_DOWN"
                self.drone_phase_start[d] = now
                self.get_logger().info(f"{d} -> HELIX_DOWN")

            elif state == "HELIX_DOWN" and elapsed >= self.helix_duration:
                self.drone_state[d] = "JOIN_BOTTOM"
                self.drone_phase_start[d] = now
                self.get_logger().info(f"{d} -> JOIN_BOTTOM")

            elif state == "JOIN_BOTTOM" and elapsed >= self.join_line_duration:
                self._append_to_line("bottom", d)
                self.drone_state[d] = "WAIT_BOTTOM"
                self.drone_phase_start[d] = now
                self.get_logger().info(f"{d} -> WAIT_BOTTOM")

    def _build_run_targets(self, now: float) -> Dict[str, Vec3]:
        targets: Dict[str, Vec3] = {}

        bottom_slot_map = {d: i for i, d in enumerate(self.bottom_line_order)}
        top_slot_map = {d: i for i, d in enumerate(self.top_line_order)}

        bottom_total = max(1, len(self.bottom_line_order))
        top_total = max(1, len(self.top_line_order))

        for d in self.sequence:
            state = self.drone_state.get(d, "")
            elapsed = now - self.drone_phase_start.get(d, now)

            if state == "WAIT_BOTTOM":
                if d in bottom_slot_map:
                    targets[d] = self._line_slot_pos("bottom", bottom_slot_map[d], bottom_total)

            elif state == "PRE_LAUNCH_BOTTOM":
                if d in bottom_slot_map:
                    targets[d] = self._line_slot_pos("bottom", bottom_slot_map[d], bottom_total)

            elif state == "HELIX_UP":
                s = elapsed / self.helix_duration
                targets[d] = self._helix_point(s)

            elif state == "JOIN_TOP":
                start_pos = self._helix_top_edge()
                end_slot_idx = len(self.top_line_order)
                end_total = len(self.top_line_order) + 1
                end_pos = self._line_slot_pos("top", end_slot_idx, end_total)
                s = elapsed / self.join_line_duration
                targets[d] = lerp3(start_pos, end_pos, s)

            elif state == "WAIT_TOP":
                if d in top_slot_map:
                    targets[d] = self._line_slot_pos("top", top_slot_map[d], top_total)

            elif state == "PRE_LAUNCH_TOP":
                if d in top_slot_map:
                    targets[d] = self._line_slot_pos("top", top_slot_map[d], top_total)

            elif state == "HELIX_DOWN":
                s = elapsed / self.helix_duration
                targets[d] = self._helix_point(1.0 - s)

            elif state == "JOIN_BOTTOM":
                start_pos = self._helix_bottom_edge()
                end_slot_idx = len(self.bottom_line_order)
                end_total = len(self.bottom_line_order) + 1
                end_pos = self._line_slot_pos("bottom", end_slot_idx, end_total)
                s = elapsed / self.join_line_duration
                targets[d] = lerp3(start_pos, end_pos, s)

            else:
                targets[d] = (self.anchor_xy[0], self.anchor_xy[1], self.height)

        return targets

    def _tick(self):
        now = self._now_sec()

        # Leave spiral mode
        if self.mode != "spiral":
            if self.prev_mode == "spiral":
                self.get_logger().info("Leaving spiral mode.")

            self.initialized = False
            self.sequence = []
            self.bottom_line_order = []
            self.top_line_order = []
            self.drone_state.clear()
            self.drone_phase_start.clear()
            self.system_phase = "IDLE"
            self.prev_mode = self.mode
            return

        # Enter spiral mode
        if self.prev_mode != "spiral":
            self.get_logger().info("Entered spiral mode, waiting for active drones and poses...")
            self.initialized = False

        # Initialize
        if not self.initialized:
            if self._can_initialize():
                self._enter_spiral_mode()
            else:
                self.prev_mode = self.mode
                return

        drones = sorted(self.active_drones, key=cf_num)
        if not drones:
            self.prev_mode = self.mode
            return

        # Reinitialize if active set changed
        if drones != self.sequence:
            self.get_logger().info(f"Active drone set changed during spiral: {drones}")
            self.initialized = False
            self.prev_mode = self.mode
            return

        if self.system_phase == "MOVE_TO_INITIAL_LINE":
            targets = self._build_targets_move_to_initial_line()
            self._publish_bundle(targets)

            if (now - self.phase_start_t) >= self.move_to_initial_line_duration:
                self.system_phase = "RUN"
                self.phase_start_t = now
                self.next_launch_time = now
                self.get_logger().info("Spiral system phase -> RUN")

        elif self.system_phase == "RUN":
            self._launch_ready_drones(now)
            self._update_drone_states(now)
            self._maybe_switch_direction(now)

            targets = self._build_run_targets(now)
            self._publish_bundle(targets)

        self.prev_mode = self.mode


def main():
    rclpy.init()
    node = SpiralTargets()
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