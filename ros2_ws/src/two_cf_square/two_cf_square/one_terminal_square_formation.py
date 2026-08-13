#!/usr/bin/env python3
import csv
import math
import time
from itertools import permutations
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


def dist3(a: Vec3, b: Vec3) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


class OneTerminalSquareFormation(Node):
    def __init__(self):
        super().__init__("one_terminal_square_formation")

        # --------------------------------------------------
        # Drones
        # Use either 2 drones or 4 drones
        # --------------------------------------------------
        # self.cfs = ["cf10", "cf11"]

        # For 4 drones:
        self.cfs = ["cf10", "cf11", "cf12", "cf13"]

        self.cfs = sorted(self.cfs, key=cf_num)

        # --------------------------------------------------
        # Square settings
        # --------------------------------------------------
        self.height = 0.50
        self.side = 0.80
        self.desired_diagonal = self.side * math.sqrt(2.0)

        # --------------------------------------------------
        # Movement settings
        # --------------------------------------------------
        self.takeoff_duration = 4.0
        self.move_to_initial_square_duration = 3.5
        self.square_move_duration = 3.5
        self.side_hold_duration = 1.5
        self.land_duration = 3.0

        # One full square cycle = 4 steps
        self.square_steps = 4

        # --------------------------------------------------
        # Runtime state
        # --------------------------------------------------
        self.mission_start_time: Optional[float] = None
        self.mission_phase = "INIT"

        self.anchor_xy: Tuple[float, float] = (0.0, 0.0)

        # Original assigned square corner for each drone
        self.corner_slot: Dict[str, int] = {}

        # Current target corner for each drone
        self.current_corner_index: Dict[str, int] = {}

        self.square_step = -1
        self.square_side = ""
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
        # Velocity tracking
        # --------------------------------------------------
        self.prev_logged_position: Dict[str, Optional[Vec3]] = {
            name: None for name in self.cfs
        }

        self.prev_logged_time: Dict[str, Optional[float]] = {
            name: None for name in self.cfs
        }

        # --------------------------------------------------
        # Target tracking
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

        self.error_samples_by_phase: Dict[str, Dict[str, List[Tuple[float, float, float, float]]]] = {
            name: {} for name in self.cfs
        }

        # --------------------------------------------------
        # Formation metric samples
        # --------------------------------------------------
        self.nearest_distance_samples: List[float] = []
        self.pair_distance_error_samples: List[float] = []
        self.side_error_samples: List[float] = []
        self.diagonal_error_samples: List[float] = []
        self.width_error_samples: List[float] = []
        self.height_error_samples: List[float] = []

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
            / f"one_terminal_square_{len(self.cfs)}drones_{timestamp}.csv"
        )

        self.rms_path = (
            log_dir
            / f"one_terminal_square_{len(self.cfs)}drones_rms_summary_{timestamp}.csv"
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
                "target_source",
                "command_index",

                "square_step",
                "square_side",
                "slot_index",
                "corner_index",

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

                "pair_distance",
                "pair_distance_error",

                "formation_center_x",
                "formation_center_y",
                "formation_center_z",
                "distance_to_center",

                "actual_side_length",
                "side_length_error",

                "actual_diagonal",
                "diagonal_error",

                "formation_width",
                "formation_height",
                "formation_width_error",
                "formation_height_error",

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
    # Callbacks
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

    # --------------------------------------------------
    # Basic helpers
    # --------------------------------------------------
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

    def get_all_positions(self) -> Dict[str, Vec3]:
        positions: Dict[str, Vec3] = {}

        for name in self.cfs:
            msg = self.last_pose.get(name)

            if msg is None:
                continue

            p = msg.pose.position
            positions[name] = (float(p.x), float(p.y), float(p.z))

        return positions

    # --------------------------------------------------
    # Square geometry
    # --------------------------------------------------
    def base_corners(self) -> List[Tuple[float, float]]:
        h = self.side / 2.0

        return [
            (-h, -h),  # corner 0: bottom-left
            (h, -h),   # corner 1: bottom-right
            (h, h),    # corner 2: top-right
            (-h, h),   # corner 3: top-left
        ]

    def world_corner(self, idx: int) -> Tuple[float, float]:
        x0, y0 = self.base_corners()[idx % 4]

        return (
            self.anchor_xy[0] + x0,
            self.anchor_xy[1] + y0,
        )

    def choose_anchor_from_current_positions(self) -> Tuple[float, float]:
        xs = []
        ys = []

        for name in self.cfs:
            x, y, _ = self.get_xyz(name)
            xs.append(x)
            ys.append(y)

        return sum(xs) / len(xs), sum(ys) / len(ys)

    def assign_nearest_corners(self) -> Dict[str, int]:
        drones = sorted(self.cfs, key=cf_num)
        corners = self.base_corners()

        rel_pos: Dict[str, Tuple[float, float]] = {}

        for name in drones:
            x, y, _ = self.get_xyz(name)
            rel_pos[name] = (
                x - self.anchor_xy[0],
                y - self.anchor_xy[1],
            )

        best_cost = float("inf")
        best_map: Dict[str, int] = {}

        for perm in permutations(range(4), len(drones)):
            cost = 0.0
            trial_map: Dict[str, int] = {}

            for name, cidx in zip(drones, perm):
                px, py = rel_pos[name]
                cx, cy = corners[cidx]

                dx = px - cx
                dy = py - cy

                cost += dx * dx + dy * dy
                trial_map[name] = cidx

            if cost < best_cost:
                best_cost = cost
                best_map = trial_map

        return best_map

    def build_square_targets(self, step: int) -> Dict[str, Vec3]:
        targets: Dict[str, Vec3] = {}

        for name in self.cfs:
            slot0 = self.corner_slot[name]
            corner_idx = (slot0 + step) % 4

            x, y = self.world_corner(corner_idx)

            targets[name] = (
                float(x),
                float(y),
                float(self.height),
            )

            self.current_corner_index[name] = corner_idx

        return targets

    # --------------------------------------------------
    # Metric helpers
    # --------------------------------------------------
    def estimated_velocity(
        self,
        name: str,
        t: float,
        pos: Vec3,
    ) -> Tuple[object, object, object, object]:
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

    def nearest_drone_distance(self, name: str) -> Tuple[str, object]:
        positions = self.get_all_positions()

        if name not in positions:
            return "", ""

        p1 = positions[name]

        best_name = ""
        best_dist = float("inf")

        for other, p2 in positions.items():
            if other == name:
                continue

            d = dist3(p1, p2)

            if d < best_dist:
                best_dist = d
                best_name = other

        if best_dist == float("inf"):
            return "", ""

        return best_name, best_dist

    def pair_distance_metrics(self) -> Tuple[object, object]:
        """
        Used mainly for 2-drone square-path experiments.

        pair_distance:
          actual distance between the two drones

        pair_distance_error:
          actual distance minus expected target-corner distance
        """
        if len(self.cfs) != 2:
            return "", ""

        positions = self.get_all_positions()

        if len(positions) < 2:
            return "", ""

        d1 = self.cfs[0]
        d2 = self.cfs[1]

        if d1 not in positions or d2 not in positions:
            return "", ""

        c1 = self.current_corner_index.get(d1)
        c2 = self.current_corner_index.get(d2)

        if c1 is None or c2 is None:
            return "", ""

        p1 = positions[d1]
        p2 = positions[d2]

        actual_distance = dist3(p1, p2)

        tx1, ty1 = self.world_corner(c1)
        tx2, ty2 = self.world_corner(c2)

        expected_distance = math.sqrt(
            (tx1 - tx2) * (tx1 - tx2)
            + (ty1 - ty2) * (ty1 - ty2)
        )

        pair_distance_error = actual_distance - expected_distance

        return actual_distance, pair_distance_error

    def formation_center(self) -> Tuple[object, object, object]:
        positions = self.get_all_positions()

        if len(positions) == 0:
            return "", "", ""

        xs = [p[0] for p in positions.values()]
        ys = [p[1] for p in positions.values()]
        zs = [p[2] for p in positions.values()]

        return (
            sum(xs) / len(xs),
            sum(ys) / len(ys),
            sum(zs) / len(zs),
        )

    def distance_to_center(
        self,
        pos: Vec3,
        center: Tuple[object, object, object],
    ) -> object:
        if center[0] == "" or center[1] == "" or center[2] == "":
            return ""

        c = (float(center[0]), float(center[1]), float(center[2]))
        return dist3(pos, c)

    def formation_shape_metrics(self, name: str) -> Dict[str, object]:
        """
        Full square-shape metrics.

        These require 4 drones. With 2 drones, these fields are left empty
        and pair_distance / pair_distance_error should be used instead.
        """
        positions = self.get_all_positions()

        result = {
            "actual_side_length": "",
            "side_length_error": "",
            "actual_diagonal": "",
            "diagonal_error": "",
            "formation_width": "",
            "formation_height": "",
            "formation_width_error": "",
            "formation_height_error": "",
        }

        if len(self.cfs) != 4:
            return result

        if len(positions) < 4:
            return result

        # Map current corner index -> drone name
        corner_to_drone: Dict[int, str] = {}

        for d in self.cfs:
            cidx = self.current_corner_index.get(d)

            if cidx is not None:
                corner_to_drone[cidx] = d

        if len(corner_to_drone) < 4:
            return result

        my_corner = self.current_corner_index.get(name)

        if my_corner is None:
            return result

        left_corner = (my_corner - 1) % 4
        right_corner = (my_corner + 1) % 4
        opposite_corner = (my_corner + 2) % 4

        if (
            left_corner not in corner_to_drone
            or right_corner not in corner_to_drone
            or opposite_corner not in corner_to_drone
        ):
            return result

        p_self = positions[name]
        p_left = positions[corner_to_drone[left_corner]]
        p_right = positions[corner_to_drone[right_corner]]
        p_opp = positions[corner_to_drone[opposite_corner]]

        side_1 = dist3(p_self, p_left)
        side_2 = dist3(p_self, p_right)

        actual_side_length = (side_1 + side_2) / 2.0
        side_length_error = actual_side_length - self.side

        actual_diagonal = dist3(p_self, p_opp)
        diagonal_error = actual_diagonal - self.desired_diagonal

        xs = [p[0] for p in positions.values()]
        ys = [p[1] for p in positions.values()]

        formation_width = max(xs) - min(xs)
        formation_height = max(ys) - min(ys)

        formation_width_error = formation_width - self.side
        formation_height_error = formation_height - self.side

        result["actual_side_length"] = actual_side_length
        result["side_length_error"] = side_length_error
        result["actual_diagonal"] = actual_diagonal
        result["diagonal_error"] = diagonal_error
        result["formation_width"] = formation_width
        result["formation_height"] = formation_height
        result["formation_width_error"] = formation_width_error
        result["formation_height_error"] = formation_height_error

        return result

    # --------------------------------------------------
    # Logging
    # --------------------------------------------------
    def _log_pose_timer(self):
        t = time.time()

        if self.mission_start_time is None:
            t_mission = ""
        else:
            t_mission = t - self.mission_start_time

        center = self.formation_center()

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
                    error_x * error_x
                    + error_y * error_y
                    + error_z * error_z
                )

                sample = (error_x, error_y, error_z, error_3d)

                self.error_samples[name].append(sample)

                if self.mission_phase not in self.error_samples_by_phase[name]:
                    self.error_samples_by_phase[name][self.mission_phase] = []

                self.error_samples_by_phase[name][self.mission_phase].append(sample)

            vx, vy, vz, speed_3d = self.estimated_velocity(name, t, pos)

            nearest_drone, nearest_distance = self.nearest_drone_distance(name)

            if nearest_distance != "":
                self.nearest_distance_samples.append(float(nearest_distance))

            pair_distance, pair_distance_error = self.pair_distance_metrics()

            if pair_distance_error != "":
                self.pair_distance_error_samples.append(abs(float(pair_distance_error)))

            distance_to_center = self.distance_to_center(pos, center)

            shape = self.formation_shape_metrics(name)

            if shape["side_length_error"] != "":
                self.side_error_samples.append(abs(float(shape["side_length_error"])))

            if shape["diagonal_error"] != "":
                self.diagonal_error_samples.append(abs(float(shape["diagonal_error"])))

            if shape["formation_width_error"] != "":
                self.width_error_samples.append(abs(float(shape["formation_width_error"])))

            if shape["formation_height_error"] != "":
                self.height_error_samples.append(abs(float(shape["formation_height_error"])))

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
                    self.current_drone_state(name),
                    self.last_target_source.get(name, ""),
                    self.command_index,

                    self.square_step,
                    self.square_side,
                    self.corner_slot.get(name, ""),
                    self.current_corner_index.get(name, ""),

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

                    pair_distance,
                    pair_distance_error,

                    center[0],
                    center[1],
                    center[2],
                    distance_to_center,

                    shape["actual_side_length"],
                    shape["side_length_error"],

                    shape["actual_diagonal"],
                    shape["diagonal_error"],

                    shape["formation_width"],
                    shape["formation_height"],
                    shape["formation_width_error"],
                    shape["formation_height_error"],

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

    def current_drone_state(self, name: str) -> str:
        if self.mission_phase == "TAKEOFF":
            return "TAKEOFF"

        if self.mission_phase == "MOVE_TO_INITIAL_SQUARE":
            return "MOVING_TO_CORNER"

        if self.mission_phase.startswith("SQUARE_SIDE"):
            return "MOVING_SQUARE"

        if self.mission_phase.startswith("HOLD_SIDE"):
            return "HOLDING_CORNER"

        if self.mission_phase == "LAND":
            return "LANDING"

        return self.mission_phase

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
            duration = self.square_move_duration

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

            self.last_target[name] = (
                float(x),
                float(y),
                float(z),
            )

            self.last_target_source[name] = target_source

            req = self.make_goto_request(
                x,
                y,
                z,
                duration=duration,
            )

            calls.append((self.goto_cli[name], req))

        self.call_many(calls)

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------
    def calculate_error_summary(self, samples: List[Tuple[float, float, float, float]]):
        if len(samples) == 0:
            return None

        ex = [s[0] for s in samples]
        ey = [s[1] for s in samples]
        ez = [s[2] for s in samples]
        e3 = [s[3] for s in samples]

        return {
            "num_samples": len(samples),
            "rms_x": math.sqrt(sum(v * v for v in ex) / len(ex)),
            "rms_y": math.sqrt(sum(v * v for v in ey) / len(ey)),
            "rms_z": math.sqrt(sum(v * v for v in ez) / len(ez)),
            "rms_3d": math.sqrt(sum(v * v for v in e3) / len(e3)),
            "mean_abs_x": sum(abs(v) for v in ex) / len(ex),
            "mean_abs_y": sum(abs(v) for v in ey) / len(ey),
            "mean_abs_z": sum(abs(v) for v in ez) / len(ez),
            "mean_abs_3d": sum(abs(v) for v in e3) / len(e3),
            "max_error_3d": max(e3),
        }

    def write_error_summary_row(self, writer, drone: str, phase: str, samples):
        values = self.calculate_error_summary(samples)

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

    def write_metric_summary_row(self, writer, metric_name: str, values: List[float]):
        if len(values) == 0:
            writer.writerow([metric_name, 0, "", "", ""])
            return

        writer.writerow(
            [
                metric_name,
                len(values),
                sum(abs(v) for v in values) / len(values),
                max(abs(v) for v in values),
                min(values),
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

            all_samples: List[Tuple[float, float, float, float]] = []

            for name in self.cfs:
                samples = self.error_samples.get(name, [])
                self.write_error_summary_row(writer, name, "ALL_PHASES", samples)
                all_samples.extend(samples)

            self.write_error_summary_row(writer, "ALL_DRONES", "ALL_PHASES", all_samples)

            writer.writerow([])

            all_phases = set()

            for name in self.cfs:
                for phase in self.error_samples_by_phase[name].keys():
                    all_phases.add(phase)

            ordered_phases = [
                "TAKEOFF",
                "MOVE_TO_INITIAL_SQUARE",
                "SQUARE_SIDE_1",
                "HOLD_SIDE_1",
                "SQUARE_SIDE_2",
                "HOLD_SIDE_2",
                "SQUARE_SIDE_3",
                "HOLD_SIDE_3",
                "SQUARE_SIDE_4",
                "HOLD_SIDE_4",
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

                phase_samples_all: List[Tuple[float, float, float, float]] = []

                for name in self.cfs:
                    samples = self.error_samples_by_phase[name].get(phase, [])
                    self.write_error_summary_row(writer, name, phase, samples)
                    phase_samples_all.extend(samples)

                self.write_error_summary_row(writer, "ALL_DRONES", phase, phase_samples_all)

            writer.writerow([])
            writer.writerow(["FORMATION_SHAPE_SUMMARY"])
            writer.writerow(["metric", "num_samples", "mean_abs", "max_abs", "min"])

            self.write_metric_summary_row(writer, "nearest_distance", self.nearest_distance_samples)
            self.write_metric_summary_row(writer, "abs_pair_distance_error", self.pair_distance_error_samples)
            self.write_metric_summary_row(writer, "abs_side_length_error", self.side_error_samples)
            self.write_metric_summary_row(writer, "abs_diagonal_error", self.diagonal_error_samples)
            self.write_metric_summary_row(writer, "abs_formation_width_error", self.width_error_samples)
            self.write_metric_summary_row(writer, "abs_formation_height_error", self.height_error_samples)

        self.get_logger().info(f"RMS summary saved to: {self.rms_path}")

    # --------------------------------------------------
    # Mission
    # --------------------------------------------------
    def run(self):
        if len(self.cfs) not in [2, 4]:
            self.get_logger().error("This script supports either 2 drones or 4 drones.")
            return

        if len(self.cfs) == 2:
            self.get_logger().warn(
                "Running square path with 2 drones. Full square-shape metrics "
                "such as side_length_error and diagonal_error will be empty. "
                "Use pair_distance and pair_distance_error instead."
            )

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
        # Calculate square anchor and assign nearest corners
        # --------------------------------------------------
        self.anchor_xy = self.choose_anchor_from_current_positions()
        self.corner_slot = self.assign_nearest_corners()

        self.get_logger().info(
            f"Square anchor: x={self.anchor_xy[0]:.2f}, y={self.anchor_xy[1]:.2f}"
        )

        self.get_logger().info(f"Corner assignment: {self.corner_slot}")

        # --------------------------------------------------
        # Move to initial square corners
        # --------------------------------------------------
        self.mission_phase = "MOVE_TO_INITIAL_SQUARE"
        self.square_step = 0
        self.square_side = "initial"

        self.get_logger().info("Moving drones to initial square corners...")

        initial_targets = self.build_square_targets(step=0)

        self.goto_all_positions(
            initial_targets,
            target_source="initial_square",
            duration=self.move_to_initial_square_duration,
        )

        self.spin_sleep(self.move_to_initial_square_duration + 1.0)

        # --------------------------------------------------
        # One full square cycle
        # --------------------------------------------------
        for step in range(1, self.square_steps + 1):
            self.square_step = step
            self.square_side = step

            self.mission_phase = f"SQUARE_SIDE_{step}"

            self.get_logger().info(f"Moving square path side/step {step}...")

            targets = self.build_square_targets(step=step)

            self.goto_all_positions(
                targets,
                target_source=f"square_step_{step}",
                duration=self.square_move_duration,
            )

            self.spin_sleep(self.square_move_duration)

            self.mission_phase = f"HOLD_SIDE_{step}"
            self.get_logger().info(f"Holding square side/step {step}...")
            self.spin_sleep(self.side_hold_duration)

        self.get_logger().info("One full square cycle finished.")

        # --------------------------------------------------
        # Land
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
    node = OneTerminalSquareFormation()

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