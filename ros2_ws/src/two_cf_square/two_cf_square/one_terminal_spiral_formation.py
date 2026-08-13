#!/usr/bin/env python3
import csv
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from crazyflie_interfaces.srv import Arm, Takeoff, Land, GoTo
from crazyflie_interfaces.msg import Status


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


class OneTerminalSpiralFormation(Node):
    def __init__(self):
        super().__init__("one_terminal_spiral_formation")

        # --------------------------------------------------
        # Drones
        # Change this list depending on how many drones you want
        # --------------------------------------------------
        self.cfs = ["cf10", "cf11"]

        # For 4 drones:
        # self.cfs = ["cf10", "cf11", "cf12", "cf13"]

        # For 5 drones:
        # self.cfs = ["cf10", "cf11", "cf12", "cf13", "cf14"]

        # For 6 drones:
        # self.cfs = ["cf10", "cf11", "cf12", "cf13", "cf14", "cf15"]

        self.cfs = sorted(self.cfs, key=cf_num)

        # --------------------------------------------------
        # Spiral geometry
        # --------------------------------------------------
        self.height = 0.40
        self.helix_radius = 0.40
        self.helix_top_z = 1.50
        self.helix_turns = 3.0

        # --------------------------------------------------
        # Waiting line geometry
        # --------------------------------------------------
        self.line_spacing = 0.40
        self.bottom_line_y_offset = -0.90
        self.top_line_y_offset = 0.90

        # --------------------------------------------------
        # Movement settings
        # --------------------------------------------------
        self.takeoff_duration = 4.0
        self.land_duration = 3.0

        self.move_to_initial_line_duration = 3.0
        self.pre_launch_delay_s = 1.5
        self.helix_duration = 12.0
        self.join_line_duration = 2.0

        # Start next drone after previous one is halfway through the helix
        self.launch_spacing_s = self.helix_duration / 2.0

        # How often new GoTo targets are sent during the spiral
        self.command_period_s = 0.3

        # Duration used inside each GoTo command during the spiral
        self.goto_duration = 1.0

        # --------------------------------------------------
        # Runtime state
        # --------------------------------------------------
        self.mission_start_time: Optional[float] = None
        self.mission_phase = "INIT"

        self.anchor_xy: Tuple[float, float] = (0.0, 0.0)

        self.sequence: List[str] = list(self.cfs)
        self.bottom_line_order: List[str] = []
        self.top_line_order: List[str] = []

        # States:
        # WAIT_BOTTOM, PRE_LAUNCH_BOTTOM, HELIX_UP, JOIN_TOP,
        # WAIT_TOP, PRE_LAUNCH_TOP, HELIX_DOWN, JOIN_BOTTOM
        self.drone_state: Dict[str, str] = {
            name: "INIT" for name in self.cfs
        }

        self.drone_phase_start: Dict[str, float] = {
            name: 0.0 for name in self.cfs
        }

        self.launch_side = "bottom"
        self.next_launch_time = 0.0

        # Counts every group of GoTo commands sent
        self.command_index = 0

        # --------------------------------------------------
        # Pose tracking
        # --------------------------------------------------
        self.last_pose_time: Dict[str, Optional[float]] = {
            name: None for name in self.cfs
        }

        self.last_pose: Dict[str, Optional[PoseStamped]] = {
            name: None for name in self.cfs
        }

        # --------------------------------------------------
        # Velocity tracking for estimated speed
        # --------------------------------------------------
        self.prev_logged_position: Dict[str, Optional[Vec3]] = {
            name: None for name in self.cfs
        }

        self.prev_logged_time: Dict[str, Optional[float]] = {
            name: None for name in self.cfs
        }

        # --------------------------------------------------
        # Target tracking for RMS calculation
        # --------------------------------------------------
        self.last_target: Dict[str, Optional[Vec3]] = {
            name: None for name in self.cfs
        }

        self.last_target_source: Dict[str, str] = {
            name: "" for name in self.cfs
        }

        self.error_samples: Dict[str, List[Tuple[float, float, float, float]]] = {
            name: [] for name in self.cfs
        }

        # Error samples grouped by drone and mission phase
        self.error_samples_by_phase: Dict[str, Dict[str, List[Tuple[float, float, float, float]]]] = {
            name: {} for name in self.cfs
        }

        # --------------------------------------------------
        # Battery/status tracking
        # --------------------------------------------------
        self.last_battery_voltage: Dict[str, Optional[float]] = {
            name: None for name in self.cfs
        }

        self.last_pm_state: Dict[str, Optional[int]] = {
            name: None for name in self.cfs
        }

        self.last_rssi: Dict[str, Optional[int]] = {
            name: None for name in self.cfs
        }

        self.last_latency_unicast: Dict[str, Optional[int]] = {
            name: None for name in self.cfs
        }

        self.last_status_time: Dict[str, Optional[float]] = {
            name: None for name in self.cfs
        }

        # --------------------------------------------------
        # Subscribers
        # --------------------------------------------------
        for name in self.cfs:
            self.create_subscription(
                PoseStamped,
                f"/{name}/pose",
                lambda msg, n=name: self._pose_cb(n, msg),
                10,
            )

            self.create_subscription(
                Status,
                f"/{name}/status",
                lambda msg, n=name: self._status_cb(n, msg),
                10,
            )

        # --------------------------------------------------
        # CSV logging
        # --------------------------------------------------
        log_dir = Path.home() / "ros2_ws" / "flight_logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = int(time.time())

        self.log_path = (
            log_dir
            / f"one_terminal_spiral_{len(self.cfs)}drones_{timestamp}.csv"
        )

        self.rms_path = (
            log_dir
            / f"one_terminal_spiral_{len(self.cfs)}drones_rms_summary_{timestamp}.csv"
        )

        self.csv_file = open(self.log_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)

        self.csv_writer.writerow(
            [
                "t_wall",
                "t_mission",

                "mission_phase",
                "drone",
                "drone_state",
                "launch_side",
                "target_source",
                "command_index",

                "x",
                "y",
                "z",

                "target_x",
                "target_y",
                "target_z",

                "error_x",
                "error_y",
                "error_z",
                "error_3d",

                "vx",
                "vy",
                "vz",
                "speed_3d",

                "nearest_drone",
                "nearest_distance",

                "spiral_s",

                "qx",
                "qy",
                "qz",
                "qw",

                "battery_voltage",
                "pm_state",
                "rssi",
                "latency_unicast",

                "pose_age_sec",
                "status_age_sec",
            ]
        )

        # Logs every 0.1 seconds = 10 Hz
        self.log_timer = self.create_timer(0.1, self._log_pose_timer)

        # --------------------------------------------------
        # Service clients
        # --------------------------------------------------
        self.arm_cli = {}
        self.takeoff_cli = {}
        self.land_cli = {}
        self.goto_cli = {}

        for name in self.cfs:
            self.arm_cli[name] = self.create_client(Arm, f"/{name}/arm")
            self.takeoff_cli[name] = self.create_client(Takeoff, f"/{name}/takeoff")
            self.land_cli[name] = self.create_client(Land, f"/{name}/land")
            self.goto_cli[name] = self.create_client(GoTo, f"/{name}/go_to")

        self.get_logger().info("Waiting for Crazyflie services...")

        for name in self.cfs:
            self.arm_cli[name].wait_for_service()
            self.takeoff_cli[name].wait_for_service()
            self.goto_cli[name].wait_for_service()
            self.land_cli[name].wait_for_service()

        self.get_logger().info(
            f"All Crazyflie services ready for {len(self.cfs)} drones."
        )

        self.get_logger().info(f"CSV log file: {self.log_path}")
        self.get_logger().info(f"RMS summary file: {self.rms_path}")

    # --------------------------------------------------
    # Pose, status, and logging
    # --------------------------------------------------
    def _pose_cb(self, name: str, msg: PoseStamped):
        self.last_pose[name] = msg
        self.last_pose_time[name] = time.time()

    def _status_cb(self, name: str, msg: Status):
        self.last_battery_voltage[name] = float(msg.battery_voltage)
        self.last_pm_state[name] = int(msg.pm_state)
        self.last_rssi[name] = int(msg.rssi)
        self.last_latency_unicast[name] = int(msg.latency_unicast)
        self.last_status_time[name] = time.time()

    def nearest_drone_distance(self, name: str) -> Tuple[str, object]:
        msg = self.last_pose.get(name)

        if msg is None:
            return "", ""

        p1 = msg.pose.position

        best_name = ""
        best_dist = float("inf")

        for other in self.cfs:
            if other == name:
                continue

            other_msg = self.last_pose.get(other)

            if other_msg is None:
                continue

            p2 = other_msg.pose.position

            dx = float(p1.x) - float(p2.x)
            dy = float(p1.y) - float(p2.y)
            dz = float(p1.z) - float(p2.z)

            dist = math.sqrt(dx * dx + dy * dy + dz * dz)

            if dist < best_dist:
                best_dist = dist
                best_name = other

        if best_dist == float("inf"):
            return "", ""

        return best_name, best_dist

    def estimated_velocity(self, name: str, t: float, pos: Vec3) -> Tuple[object, object, object, object]:
        prev_pos = self.prev_logged_position.get(name)
        prev_t = self.prev_logged_time.get(name)

        self.prev_logged_position[name] = pos
        self.prev_logged_time[name] = t

        if prev_pos is None or prev_t is None:
            return "", "", "", ""

        dt = t - prev_t

        if dt <= 0.0:
            return "", "", "", ""

        vx = (pos[0] - prev_pos[0]) / dt
        vy = (pos[1] - prev_pos[1]) / dt
        vz = (pos[2] - prev_pos[2]) / dt

        speed_3d = math.sqrt(vx * vx + vy * vy + vz * vz)

        return vx, vy, vz, speed_3d

    def spiral_progress_s(self, name: str, t: float) -> object:
        state = self.drone_state.get(name, "")
        phase_start = self.drone_phase_start.get(name, None)

        if phase_start is None:
            return ""

        elapsed = t - phase_start

        if state == "HELIX_UP":
            return max(0.0, min(1.0, elapsed / self.helix_duration))

        if state == "HELIX_DOWN":
            s = max(0.0, min(1.0, elapsed / self.helix_duration))
            return 1.0 - s

        return ""

    def _log_pose_timer(self):
        t = time.time()

        if self.mission_start_time is None:
            t_mission = ""
        else:
            t_mission = t - self.mission_start_time

        for name in self.cfs:
            msg = self.last_pose.get(name)

            if msg is None:
                continue

            p = msg.pose.position
            q = msg.pose.orientation

            x = float(p.x)
            y = float(p.y)
            z = float(p.z)

            pos = (x, y, z)

            target = self.last_target.get(name)

            if target is None:
                target_x = ""
                target_y = ""
                target_z = ""

                error_x = ""
                error_y = ""
                error_z = ""
                error_3d = ""
            else:
                target_x, target_y, target_z = target

                error_x = x - target_x
                error_y = y - target_y
                error_z = z - target_z
                error_3d = math.sqrt(
                    error_x ** 2 + error_y ** 2 + error_z ** 2
                )

                sample = (error_x, error_y, error_z, error_3d)

                self.error_samples[name].append(sample)

                if self.mission_phase not in self.error_samples_by_phase[name]:
                    self.error_samples_by_phase[name][self.mission_phase] = []

                self.error_samples_by_phase[name][self.mission_phase].append(sample)

            vx, vy, vz, speed_3d = self.estimated_velocity(name, t, pos)

            nearest_drone, nearest_distance = self.nearest_drone_distance(name)

            spiral_s = self.spiral_progress_s(name, t)

            battery_voltage = self.last_battery_voltage.get(name)
            pm_state = self.last_pm_state.get(name)
            rssi = self.last_rssi.get(name)
            latency_unicast = self.last_latency_unicast.get(name)

            pose_ts = self.last_pose_time.get(name)
            pose_age_sec = "" if pose_ts is None else t - pose_ts

            status_ts = self.last_status_time.get(name)
            status_age_sec = "" if status_ts is None else t - status_ts

            self.csv_writer.writerow(
                [
                    t,
                    t_mission,

                    self.mission_phase,
                    name,
                    self.drone_state.get(name, ""),
                    self.launch_side,
                    self.last_target_source.get(name, ""),
                    self.command_index,

                    x,
                    y,
                    z,

                    target_x,
                    target_y,
                    target_z,

                    error_x,
                    error_y,
                    error_z,
                    error_3d,

                    vx,
                    vy,
                    vz,
                    speed_3d,

                    nearest_drone,
                    nearest_distance,

                    spiral_s,

                    q.x,
                    q.y,
                    q.z,
                    q.w,

                    battery_voltage if battery_voltage is not None else "",
                    pm_state if pm_state is not None else "",
                    rssi if rssi is not None else "",
                    latency_unicast if latency_unicast is not None else "",

                    pose_age_sec,
                    status_age_sec,
                ]
            )

        self.csv_file.flush()

    def pose_is_fresh(self, name: str, max_age_sec: float = 0.5) -> bool:
        ts = self.last_pose_time.get(name)
        return ts is not None and (time.time() - ts) <= max_age_sec

    def status_is_fresh(self, name: str, max_age_sec: float = 2.0) -> bool:
        ts = self.last_status_time.get(name)
        return ts is not None and (time.time() - ts) <= max_age_sec

    def wait_for_pose(self, timeout_sec: float = 8.0) -> bool:
        self.get_logger().info("Waiting for fresh pose from all selected drones...")

        t0 = time.time()

        while time.time() - t0 < timeout_sec and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

            if all(self.pose_is_fresh(name) for name in self.cfs):
                return True

        return False

    def wait_for_status(self, timeout_sec: float = 5.0) -> bool:
        self.get_logger().info("Waiting for battery/status from all selected drones...")

        t0 = time.time()

        while time.time() - t0 < timeout_sec and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

            if all(self.status_is_fresh(name) for name in self.cfs):
                return True

        return False

    def spin_sleep(self, duration_sec: float):
        end_time = time.time() + duration_sec

        while time.time() < end_time and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)

    def get_xyz(self, name: str) -> Vec3:
        msg = self.last_pose.get(name)

        if msg is None:
            raise RuntimeError(f"No pose yet for {name}")

        p = msg.pose.position
        return float(p.x), float(p.y), float(p.z)

    def get_xy(self, name: str) -> Tuple[float, float]:
        x, y, _ = self.get_xyz(name)
        return x, y

    # --------------------------------------------------
    # Spiral geometry helpers
    # --------------------------------------------------
    def choose_anchor_from_current_positions(self) -> Tuple[float, float]:
        xs = []
        ys = []

        for name in self.cfs:
            x, y = self.get_xy(name)
            xs.append(x)
            ys.append(y)

        return sum(xs) / len(xs), sum(ys) / len(ys)

    def line_slot_pos(self, side: str, slot_idx: int, total_slots: int) -> Vec3:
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

        return x, y, z

    def helix_point(self, s: float) -> Vec3:
        s = max(0.0, min(1.0, s))
        cx, cy = self.anchor_xy

        theta = 2.0 * math.pi * self.helix_turns * s

        x = cx + self.helix_radius * math.cos(theta)
        y = cy + self.helix_radius * math.sin(theta)
        z = self.height + (self.helix_top_z - self.height) * s

        return x, y, z

    def helix_bottom_edge(self) -> Vec3:
        return self.helix_point(0.0)

    def helix_top_edge(self) -> Vec3:
        return self.helix_point(1.0)

    # --------------------------------------------------
    # Service helpers
    # --------------------------------------------------
    def call_many(self, client_req_pairs):
        futures = []

        for client, req in client_req_pairs:
            futures.append(client.call_async(req))

        for future in futures:
            rclpy.spin_until_future_complete(self, future)

        return [future.result() for future in futures]

    def arm_all(self, value: bool):
        calls = []

        for name in self.cfs:
            req = Arm.Request()
            req.arm = bool(value)
            calls.append((self.arm_cli[name], req))

        self.call_many(calls)

    def takeoff_all(self):
        self.command_index += 1

        calls = []

        for name in self.cfs:
            req = Takeoff.Request()
            req.height = float(self.height)
            req.duration.sec = int(self.takeoff_duration)
            req.duration.nanosec = int(
                (self.takeoff_duration - int(self.takeoff_duration)) * 1e9
            )
            req.group_mask = 0
            calls.append((self.takeoff_cli[name], req))

        self.call_many(calls)

        for name in self.cfs:
            try:
                x, y, _ = self.get_xyz(name)
                self.last_target[name] = (x, y, float(self.height))
                self.last_target_source[name] = "takeoff"
            except RuntimeError:
                pass

    def land_all(self):
        self.command_index += 1

        calls = []

        for name in self.cfs:
            req = Land.Request()
            req.height = 0.05
            req.duration.sec = int(self.land_duration)
            req.duration.nanosec = int(
                (self.land_duration - int(self.land_duration)) * 1e9
            )
            req.group_mask = 0
            calls.append((self.land_cli[name], req))

        self.call_many(calls)

        for name in self.cfs:
            try:
                x, y, _ = self.get_xyz(name)
                self.last_target[name] = (x, y, 0.05)
                self.last_target_source[name] = "landing"
            except RuntimeError:
                pass

    def make_goto_request(
        self,
        x: float,
        y: float,
        z: float,
        duration: Optional[float] = None,
        yaw: float = 0.0,
    ):
        if duration is None:
            duration = self.goto_duration

        req = GoTo.Request()

        req.goal.x = float(x)
        req.goal.y = float(y)
        req.goal.z = float(z)

        req.yaw = float(yaw)

        req.duration.sec = int(duration)
        req.duration.nanosec = int((duration - int(duration)) * 1e9)

        req.relative = False
        req.group_mask = 0

        return req

    def goto_all_positions(
        self,
        targets: Dict[str, Vec3],
        target_source: str,
        duration: Optional[float] = None,
    ):
        self.command_index += 1

        calls = []

        for name in self.cfs:
            if name not in targets:
                continue

            x, y, z = targets[name]

            self.last_target[name] = (float(x), float(y), float(z))
            self.last_target_source[name] = target_source

            req = self.make_goto_request(x, y, z, duration=duration)
            calls.append((self.goto_cli[name], req))

        self.call_many(calls)

    # --------------------------------------------------
    # Spiral state machine
    # --------------------------------------------------
    def initialize_spiral_state(self):
        self.sequence = list(self.cfs)

        self.bottom_line_order = list(self.cfs)
        self.top_line_order = []

        self.drone_state = {
            name: "WAIT_BOTTOM" for name in self.cfs
        }

        now = time.time()

        self.drone_phase_start = {
            name: now for name in self.cfs
        }

        self.launch_side = "bottom"
        self.next_launch_time = now

    def build_initial_bottom_line_targets(self) -> Dict[str, Vec3]:
        targets: Dict[str, Vec3] = {}
        total = len(self.bottom_line_order)

        for i, name in enumerate(self.bottom_line_order):
            targets[name] = self.line_slot_pos("bottom", i, total)

        return targets

    def front_waiting_drone(self) -> Optional[str]:
        if self.launch_side == "bottom":
            for name in self.bottom_line_order:
                if self.drone_state.get(name) == "WAIT_BOTTOM":
                    return name
        else:
            for name in self.top_line_order:
                if self.drone_state.get(name) == "WAIT_TOP":
                    return name

        return None

    def launch_ready_drone(self, now: float):
        if now < self.next_launch_time:
            return

        name = self.front_waiting_drone()

        if name is None:
            return

        if self.launch_side == "bottom":
            self.drone_state[name] = "PRE_LAUNCH_BOTTOM"
            self.drone_phase_start[name] = now
            self.get_logger().info(f"{name} -> PRE_LAUNCH_BOTTOM")
        else:
            self.drone_state[name] = "PRE_LAUNCH_TOP"
            self.drone_phase_start[name] = now
            self.get_logger().info(f"{name} -> PRE_LAUNCH_TOP")

        self.next_launch_time = now + self.launch_spacing_s

    def remove_from_line(self, side: str, drone: str):
        if side == "bottom":
            if drone in self.bottom_line_order:
                self.bottom_line_order.remove(drone)
        else:
            if drone in self.top_line_order:
                self.top_line_order.remove(drone)

    def append_to_line(self, side: str, drone: str):
        if side == "bottom":
            if drone not in self.bottom_line_order:
                self.bottom_line_order.append(drone)
        else:
            if drone not in self.top_line_order:
                self.top_line_order.append(drone)

    def update_drone_states(self, now: float):
        for name in list(self.sequence):
            state = self.drone_state.get(name, "")
            elapsed = now - self.drone_phase_start.get(name, now)

            if state == "PRE_LAUNCH_BOTTOM" and elapsed >= self.pre_launch_delay_s:
                self.remove_from_line("bottom", name)
                self.drone_state[name] = "HELIX_UP"
                self.drone_phase_start[name] = now
                self.get_logger().info(f"{name} -> HELIX_UP")

            elif state == "HELIX_UP" and elapsed >= self.helix_duration:
                self.drone_state[name] = "JOIN_TOP"
                self.drone_phase_start[name] = now
                self.get_logger().info(f"{name} -> JOIN_TOP")

            elif state == "JOIN_TOP" and elapsed >= self.join_line_duration:
                self.append_to_line("top", name)
                self.drone_state[name] = "WAIT_TOP"
                self.drone_phase_start[name] = now
                self.get_logger().info(f"{name} -> WAIT_TOP")

            elif state == "PRE_LAUNCH_TOP" and elapsed >= self.pre_launch_delay_s:
                self.remove_from_line("top", name)
                self.drone_state[name] = "HELIX_DOWN"
                self.drone_phase_start[name] = now
                self.get_logger().info(f"{name} -> HELIX_DOWN")

            elif state == "HELIX_DOWN" and elapsed >= self.helix_duration:
                self.drone_state[name] = "JOIN_BOTTOM"
                self.drone_phase_start[name] = now
                self.get_logger().info(f"{name} -> JOIN_BOTTOM")

            elif state == "JOIN_BOTTOM" and elapsed >= self.join_line_duration:
                self.append_to_line("bottom", name)
                self.drone_state[name] = "WAIT_BOTTOM"
                self.drone_phase_start[name] = now
                self.get_logger().info(f"{name} -> WAIT_BOTTOM")

    def all_waiting_top(self) -> bool:
        if len(self.top_line_order) != len(self.sequence):
            return False

        return all(
            self.drone_state.get(name) == "WAIT_TOP"
            for name in self.sequence
        )

    def all_waiting_bottom(self) -> bool:
        if len(self.bottom_line_order) != len(self.sequence):
            return False

        return all(
            self.drone_state.get(name) == "WAIT_BOTTOM"
            for name in self.sequence
        )

    def build_run_targets(self, now: float) -> Tuple[Dict[str, Vec3], Dict[str, str]]:
        targets: Dict[str, Vec3] = {}
        sources: Dict[str, str] = {}

        bottom_slot_map = {
            name: i for i, name in enumerate(self.bottom_line_order)
        }

        top_slot_map = {
            name: i for i, name in enumerate(self.top_line_order)
        }

        bottom_total = max(1, len(self.bottom_line_order))
        top_total = max(1, len(self.top_line_order))

        for name in self.sequence:
            state = self.drone_state.get(name, "")
            elapsed = now - self.drone_phase_start.get(name, now)

            if state == "WAIT_BOTTOM":
                if name in bottom_slot_map:
                    targets[name] = self.line_slot_pos(
                        "bottom",
                        bottom_slot_map[name],
                        bottom_total,
                    )
                    sources[name] = "wait_bottom"

            elif state == "PRE_LAUNCH_BOTTOM":
                if name in bottom_slot_map:
                    targets[name] = self.line_slot_pos(
                        "bottom",
                        bottom_slot_map[name],
                        bottom_total,
                    )
                    sources[name] = "pre_launch_bottom"

            elif state == "HELIX_UP":
                s = elapsed / self.helix_duration
                targets[name] = self.helix_point(s)
                sources[name] = "helix_up"

            elif state == "JOIN_TOP":
                start_pos = self.helix_top_edge()

                end_slot_idx = len(self.top_line_order)
                end_total = len(self.top_line_order) + 1
                end_pos = self.line_slot_pos("top", end_slot_idx, end_total)

                s = elapsed / self.join_line_duration
                targets[name] = lerp3(start_pos, end_pos, s)
                sources[name] = "join_top"

            elif state == "WAIT_TOP":
                if name in top_slot_map:
                    targets[name] = self.line_slot_pos(
                        "top",
                        top_slot_map[name],
                        top_total,
                    )
                    sources[name] = "wait_top"

            elif state == "PRE_LAUNCH_TOP":
                if name in top_slot_map:
                    targets[name] = self.line_slot_pos(
                        "top",
                        top_slot_map[name],
                        top_total,
                    )
                    sources[name] = "pre_launch_top"

            elif state == "HELIX_DOWN":
                s = elapsed / self.helix_duration
                targets[name] = self.helix_point(1.0 - s)
                sources[name] = "helix_down"

            elif state == "JOIN_BOTTOM":
                start_pos = self.helix_bottom_edge()

                end_slot_idx = len(self.bottom_line_order)
                end_total = len(self.bottom_line_order) + 1
                end_pos = self.line_slot_pos("bottom", end_slot_idx, end_total)

                s = elapsed / self.join_line_duration
                targets[name] = lerp3(start_pos, end_pos, s)
                sources[name] = "join_bottom"

            else:
                targets[name] = (self.anchor_xy[0], self.anchor_xy[1], self.height)
                sources[name] = "fallback"

        return targets, sources

    def send_run_targets_once(self):
        self.command_index += 1

        now = time.time()

        self.launch_ready_drone(now)
        self.update_drone_states(now)

        targets, sources = self.build_run_targets(now)

        calls = []

        for name in self.cfs:
            if name not in targets:
                continue

            x, y, z = targets[name]

            self.last_target[name] = (float(x), float(y), float(z))
            self.last_target_source[name] = sources.get(name, "spiral")

            req = self.make_goto_request(
                x,
                y,
                z,
                duration=self.goto_duration,
            )

            calls.append((self.goto_cli[name], req))

        self.call_many(calls)

    # --------------------------------------------------
    # RMS summary
    # --------------------------------------------------
    def calculate_summary_values(self, samples: List[Tuple[float, float, float, float]]):
        if len(samples) == 0:
            return None

        ex = [s[0] for s in samples]
        ey = [s[1] for s in samples]
        ez = [s[2] for s in samples]
        e3 = [s[3] for s in samples]

        rms_x = math.sqrt(sum(v ** 2 for v in ex) / len(ex))
        rms_y = math.sqrt(sum(v ** 2 for v in ey) / len(ey))
        rms_z = math.sqrt(sum(v ** 2 for v in ez) / len(ez))
        rms_3d = math.sqrt(sum(v ** 2 for v in e3) / len(e3))

        mean_abs_x = sum(abs(v) for v in ex) / len(ex)
        mean_abs_y = sum(abs(v) for v in ey) / len(ey)
        mean_abs_z = sum(abs(v) for v in ez) / len(ez)
        mean_abs_3d = sum(abs(v) for v in e3) / len(e3)

        max_error_3d = max(e3)

        return {
            "num_samples": len(samples),
            "rms_x": rms_x,
            "rms_y": rms_y,
            "rms_z": rms_z,
            "rms_3d": rms_3d,
            "mean_abs_x": mean_abs_x,
            "mean_abs_y": mean_abs_y,
            "mean_abs_z": mean_abs_z,
            "mean_abs_3d": mean_abs_3d,
            "max_error_3d": max_error_3d,
        }

    def write_summary_row(self, writer, drone: str, phase: str, samples: List[Tuple[float, float, float, float]]):
        values = self.calculate_summary_values(samples)

        if values is None:
            writer.writerow(
                [
                    drone,
                    phase,
                    0,
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )
            return

        writer.writerow(
            [
                drone,
                phase,
                values["num_samples"],
                values["rms_x"],
                values["rms_y"],
                values["rms_z"],
                values["rms_3d"],
                values["mean_abs_x"],
                values["mean_abs_y"],
                values["mean_abs_z"],
                values["mean_abs_3d"],
                values["max_error_3d"],
            ]
        )

    def write_rms_summary(self):
        with open(self.rms_path, "w", newline="") as f:
            writer = csv.writer(f)

            writer.writerow(
                [
                    "drone",
                    "phase",
                    "num_samples",
                    "rms_x",
                    "rms_y",
                    "rms_z",
                    "rms_3d",
                    "mean_abs_x",
                    "mean_abs_y",
                    "mean_abs_z",
                    "mean_abs_3d",
                    "max_error_3d",
                ]
            )

            all_samples_all_phases: List[Tuple[float, float, float, float]] = []

            # Per-drone whole mission
            for name in self.cfs:
                samples = self.error_samples.get(name, [])
                self.write_summary_row(writer, name, "ALL_PHASES", samples)
                all_samples_all_phases.extend(samples)

            # All drones whole mission
            self.write_summary_row(writer, "ALL_DRONES", "ALL_PHASES", all_samples_all_phases)

            writer.writerow([])

            # Per-drone per-phase
            all_phases = set()

            for name in self.cfs:
                for phase in self.error_samples_by_phase[name].keys():
                    all_phases.add(phase)

            ordered_phases = [
                "TAKEOFF",
                "MOVE_TO_BOTTOM_LINE",
                "SPIRAL_UP",
                "TOP_LINE_HOLD",
                "SPIRAL_DOWN",
                "BOTTOM_LINE_HOLD",
                "LAND",
                "DISARM",
                "DONE",
            ]

            for phase in sorted(all_phases):
                if phase not in ordered_phases:
                    ordered_phases.append(phase)

            for phase in ordered_phases:
                phase_has_data = any(
                    len(self.error_samples_by_phase[name].get(phase, [])) > 0
                    for name in self.cfs
                )

                if not phase_has_data:
                    continue

                all_samples_this_phase: List[Tuple[float, float, float, float]] = []

                for name in self.cfs:
                    samples = self.error_samples_by_phase[name].get(phase, [])
                    self.write_summary_row(writer, name, phase, samples)
                    all_samples_this_phase.extend(samples)

                self.write_summary_row(writer, "ALL_DRONES", phase, all_samples_this_phase)

        self.get_logger().info(f"RMS summary saved to: {self.rms_path}")

    # --------------------------------------------------
    # Mission
    # --------------------------------------------------
    def run(self):
        if len(self.cfs) < 1:
            self.get_logger().error("No drones selected.")
            return

        self.mission_start_time = time.time()

        if not self.wait_for_pose(timeout_sec=8.0):
            self.get_logger().error("No fresh pose from all selected drones. Aborting for safety.")
            self.get_logger().error(
                "Pose freshness: "
                + ", ".join(
                    [f"{name}={self.pose_is_fresh(name)}" for name in self.cfs]
                )
            )
            return

        if not self.wait_for_status(timeout_sec=5.0):
            self.get_logger().warn(
                "Battery/status was not received from all drones before start."
            )
            self.get_logger().warn(
                "Status freshness: "
                + ", ".join(
                    [f"{name}={self.status_is_fresh(name)}" for name in self.cfs]
                )
            )
            self.get_logger().warn(
                "Continuing mission, but some battery fields may be empty in the CSV."
            )

        self.get_logger().info(
            "Initial battery voltages: "
            + ", ".join(
                [
                    f"{name}={self.last_battery_voltage.get(name)}"
                    for name in self.cfs
                ]
            )
        )

        # --------------------------------------------------
        # Arm
        # --------------------------------------------------
        self.mission_phase = "ARM"
        self.get_logger().info(f"Arming {len(self.cfs)} drones...")
        self.arm_all(True)
        self.spin_sleep(1.0)

        # --------------------------------------------------
        # Takeoff
        # --------------------------------------------------
        self.mission_phase = "TAKEOFF"
        self.get_logger().info("Taking off...")
        self.takeoff_all()
        self.spin_sleep(self.takeoff_duration + 1.0)

        # --------------------------------------------------
        # Calculate spiral anchor from current positions after takeoff
        # --------------------------------------------------
        self.anchor_xy = self.choose_anchor_from_current_positions()

        self.get_logger().info(
            f"Spiral anchor: x={self.anchor_xy[0]:.2f}, y={self.anchor_xy[1]:.2f}"
        )

        # --------------------------------------------------
        # Initialize spiral state
        # --------------------------------------------------
        self.initialize_spiral_state()

        # --------------------------------------------------
        # Move all drones to bottom waiting line
        # --------------------------------------------------
        self.mission_phase = "MOVE_TO_BOTTOM_LINE"
        self.get_logger().info("Moving drones to bottom waiting line...")

        bottom_targets = self.build_initial_bottom_line_targets()

        self.goto_all_positions(
            bottom_targets,
            target_source="initial_bottom_line",
            duration=self.move_to_initial_line_duration,
        )

        self.spin_sleep(self.move_to_initial_line_duration + 1.0)

        # --------------------------------------------------
        # Spiral UP: bottom line -> helix up -> top line
        # --------------------------------------------------
        self.mission_phase = "SPIRAL_UP"
        self.launch_side = "bottom"
        self.next_launch_time = time.time()

        self.get_logger().info("Starting spiral UP cycle...")

        while rclpy.ok() and not self.all_waiting_top():
            self.send_run_targets_once()
            self.spin_sleep(self.command_period_s)

        self.get_logger().info("All drones reached top line.")

        # Hold briefly at top line
        self.mission_phase = "TOP_LINE_HOLD"
        self.spin_sleep(1.0)

        # --------------------------------------------------
        # Spiral DOWN: top line -> helix down -> bottom line
        # --------------------------------------------------
        self.mission_phase = "SPIRAL_DOWN"
        self.launch_side = "top"
        self.next_launch_time = time.time()

        self.get_logger().info("Starting spiral DOWN cycle...")

        while rclpy.ok() and not self.all_waiting_bottom():
            self.send_run_targets_once()
            self.spin_sleep(self.command_period_s)

        self.get_logger().info("All drones returned to bottom line.")

        # Hold briefly at bottom line before landing
        self.mission_phase = "BOTTOM_LINE_HOLD"
        self.spin_sleep(1.0)

        # --------------------------------------------------
        # Land all together
        # --------------------------------------------------
        self.mission_phase = "LAND"
        self.get_logger().info("Landing drones together...")
        self.land_all()
        self.spin_sleep(self.land_duration + 1.0)

        # --------------------------------------------------
        # Disarm
        # --------------------------------------------------
        self.mission_phase = "DISARM"
        self.get_logger().info("Disarming drones...")
        self.arm_all(False)

        self.get_logger().info(
            "Final battery voltages: "
            + ", ".join(
                [
                    f"{name}={self.last_battery_voltage.get(name)}"
                    for name in self.cfs
                ]
            )
        )

        self.mission_phase = "DONE"

        self.write_rms_summary()

        self.get_logger().info(f"Done. Log saved to: {self.log_path}")
        self.get_logger().info(f"Done. RMS summary saved to: {self.rms_path}")

    def destroy_node(self):
        try:
            self.csv_file.flush()
            self.csv_file.close()
        except Exception:
            pass

        super().destroy_node()


def main():
    rclpy.init()
    node = OneTerminalSpiralFormation()

    try:
        node.run()
    finally:
        try:
            node.write_rms_summary()
        except Exception:
            pass

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()