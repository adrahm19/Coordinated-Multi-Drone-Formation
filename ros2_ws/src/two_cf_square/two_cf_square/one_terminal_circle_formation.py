#!/usr/bin/env python3
import csv
import math
import time
from itertools import permutations
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from crazyflie_interfaces.srv import Arm, Takeoff, Land, GoTo
from crazyflie_interfaces.msg import Status


class OneTerminalCircleFormation(Node):
    def __init__(self):
        super().__init__("one_terminal_circle_formation")

        # --------------------------------------------------
        # Drones
        # Change this list depending on how many drones you want
        # --------------------------------------------------
        self.cfs = ["cf10", "cf11"]

        # For 5 drones:
        # self.cfs = ["cf10", "cf11", "cf12", "cf13", "cf14"]

        # For 6 drones:
        # self.cfs = ["cf10", "cf11", "cf12", "cf13", "cf14", "cf15"]

        # --------------------------------------------------
        # Circle size
        # --------------------------------------------------
        self.height = 0.60
        self.radius = 0.60

        # --------------------------------------------------
        # Movement settings
        # --------------------------------------------------
        self.takeoff_duration = 4
        self.goto_duration = 1.0
        self.land_duration = 3

        # One rotation settings
        self.circle_steps = 36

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
        # Target tracking for RMS calculation
        # --------------------------------------------------
        self.last_target: Dict[str, Optional[Tuple[float, float, float]]] = {
            name: None for name in self.cfs
        }

        self.error_samples: Dict[str, List[Tuple[float, float, float, float]]] = {
            name: [] for name in self.cfs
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
            / f"one_terminal_circle_{len(self.cfs)}drones_{timestamp}.csv"
        )

        self.rms_path = (
            log_dir
            / f"one_terminal_circle_{len(self.cfs)}drones_rms_summary_{timestamp}.csv"
        )

        self.csv_file = open(self.log_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)

        self.csv_writer.writerow(
            [
                "t_wall",
                "drone",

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

                "qx",
                "qy",
                "qz",
                "qw",

                "battery_voltage",
                "pm_state",
                "rssi",
                "latency_unicast",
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

    def _log_pose_timer(self):
        t = time.time()

        for name in self.cfs:
            msg = self.last_pose.get(name)

            if msg is None:
                continue

            p = msg.pose.position
            q = msg.pose.orientation

            # Actual position
            x = float(p.x)
            y = float(p.y)
            z = float(p.z)

            # Target position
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

                # Store sample for automatic RMS summary
                self.error_samples[name].append(
                    (error_x, error_y, error_z, error_3d)
                )

            battery_voltage = self.last_battery_voltage.get(name)
            pm_state = self.last_pm_state.get(name)
            rssi = self.last_rssi.get(name)
            latency_unicast = self.last_latency_unicast.get(name)

            status_ts = self.last_status_time.get(name)
            status_age_sec = "" if status_ts is None else t - status_ts

            self.csv_writer.writerow(
                [
                    t,
                    name,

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

                    q.x,
                    q.y,
                    q.z,
                    q.w,

                    battery_voltage if battery_voltage is not None else "",
                    pm_state if pm_state is not None else "",
                    rssi if rssi is not None else "",
                    latency_unicast if latency_unicast is not None else "",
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
        """
        Replacement for time.sleep().
        This keeps ROS callbacks/timers active while waiting.
        Important for logging pose and battery during the mission.
        """
        end_time = time.time() + duration_sec

        while time.time() < end_time and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)

    def get_xyz(self, name: str) -> Tuple[float, float, float]:
        msg = self.last_pose.get(name)

        if msg is None:
            raise RuntimeError(f"No pose yet for {name}")

        p = msg.pose.position
        return float(p.x), float(p.y), float(p.z)

    def get_xy(self, name: str) -> Tuple[float, float]:
        x, y, _ = self.get_xyz(name)
        return x, y

    # --------------------------------------------------
    # Circle helper functions
    # --------------------------------------------------
    def calculate_center_from_current_positions(self) -> Tuple[float, float]:
        xs = []
        ys = []

        for name in self.cfs:
            x, y = self.get_xy(name)
            xs.append(x)
            ys.append(y)

        center_x = sum(xs) / len(xs)
        center_y = sum(ys) / len(ys)

        return center_x, center_y

    def circle_position(
        self,
        center_x: float,
        center_y: float,
        slot_index: int,
        angle_offset: float,
    ) -> Tuple[float, float]:
        n = len(self.cfs)

        angle = angle_offset + 2.0 * math.pi * slot_index / n

        x = center_x + self.radius * math.cos(angle)
        y = center_y + self.radius * math.sin(angle)

        return x, y

    def assign_nearest_circle_slots(
        self, center_x: float, center_y: float
    ) -> Dict[str, int]:
        n = len(self.cfs)

        best_cost = float("inf")
        best_assignment: Dict[str, int] = {}

        for perm in permutations(range(n), n):
            cost = 0.0
            trial_assignment: Dict[str, int] = {}

            for drone, slot_index in zip(self.cfs, perm):
                px, py = self.get_xy(drone)
                sx, sy = self.circle_position(center_x, center_y, slot_index, 0.0)

                dx = px - sx
                dy = py - sy

                cost += dx * dx + dy * dy
                trial_assignment[drone] = slot_index

            if cost < best_cost:
                best_cost = cost
                best_assignment = trial_assignment

        return best_assignment

    # --------------------------------------------------
    # Service helpers
    # --------------------------------------------------
    def call(self, client, req):
        future = client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        return future.result()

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
        calls = []

        for name in self.cfs:
            req = Takeoff.Request()
            req.height = float(self.height)
            req.duration.sec = int(self.takeoff_duration)
            req.duration.nanosec = 0
            req.group_mask = 0
            calls.append((self.takeoff_cli[name], req))

        self.call_many(calls)

        # During takeoff, the target is mainly the current x/y with target z = height.
        # This gives useful RMS information for the vertical takeoff part too.
        for name in self.cfs:
            try:
                x, y, _ = self.get_xyz(name)
                self.last_target[name] = (x, y, float(self.height))
            except RuntimeError:
                pass

    def land_all(self):
        calls = []

        for name in self.cfs:
            req = Land.Request()
            req.height = 0.05
            req.duration.sec = int(self.land_duration)
            req.duration.nanosec = 0
            req.group_mask = 0
            calls.append((self.land_cli[name], req))

        self.call_many(calls)

        # During landing, target is approximately current x/y and z = 0.05.
        for name in self.cfs:
            try:
                x, y, _ = self.get_xyz(name)
                self.last_target[name] = (x, y, 0.05)
            except RuntimeError:
                pass

    def make_goto_request(self, x: float, y: float, z: float, yaw: float = 0.0):
        req = GoTo.Request()

        req.goal.x = float(x)
        req.goal.y = float(y)
        req.goal.z = float(z)

        req.yaw = float(yaw)

        req.duration.sec = int(self.goto_duration)
        req.duration.nanosec = int(
            (self.goto_duration - int(self.goto_duration)) * 1e9
        )

        req.relative = False
        req.group_mask = 0

        return req

    def goto_all_positions(self, targets: Dict[str, Tuple[float, float, float]]):
        calls = []

        for name in self.cfs:
            x, y, z = targets[name]

            # Store the commanded target before sending GoTo.
            # This is the important part for RMS calculation.
            self.last_target[name] = (float(x), float(y), float(z))

            req = self.make_goto_request(x, y, z)
            calls.append((self.goto_cli[name], req))

        self.call_many(calls)

    # --------------------------------------------------
    # RMS summary
    # --------------------------------------------------
    def write_rms_summary(self):
        with open(self.rms_path, "w", newline="") as f:
            writer = csv.writer(f)

            writer.writerow(
                [
                    "drone",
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

            all_ex = []
            all_ey = []
            all_ez = []
            all_e3 = []

            for name in self.cfs:
                samples = self.error_samples.get(name, [])

                if len(samples) == 0:
                    writer.writerow(
                        [
                            name,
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
                    continue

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

                writer.writerow(
                    [
                        name,
                        len(samples),
                        rms_x,
                        rms_y,
                        rms_z,
                        rms_3d,
                        mean_abs_x,
                        mean_abs_y,
                        mean_abs_z,
                        mean_abs_3d,
                        max_error_3d,
                    ]
                )

                all_ex.extend(ex)
                all_ey.extend(ey)
                all_ez.extend(ez)
                all_e3.extend(e3)

            if len(all_e3) > 0:
                total_rms_x = math.sqrt(sum(v ** 2 for v in all_ex) / len(all_ex))
                total_rms_y = math.sqrt(sum(v ** 2 for v in all_ey) / len(all_ey))
                total_rms_z = math.sqrt(sum(v ** 2 for v in all_ez) / len(all_ez))
                total_rms_3d = math.sqrt(sum(v ** 2 for v in all_e3) / len(all_e3))

                total_mean_abs_x = sum(abs(v) for v in all_ex) / len(all_ex)
                total_mean_abs_y = sum(abs(v) for v in all_ey) / len(all_ey)
                total_mean_abs_z = sum(abs(v) for v in all_ez) / len(all_ez)
                total_mean_abs_3d = sum(abs(v) for v in all_e3) / len(all_e3)

                total_max_error_3d = max(all_e3)

                writer.writerow(
                    [
                        "ALL",
                        len(all_e3),
                        total_rms_x,
                        total_rms_y,
                        total_rms_z,
                        total_rms_3d,
                        total_mean_abs_x,
                        total_mean_abs_y,
                        total_mean_abs_z,
                        total_mean_abs_3d,
                        total_max_error_3d,
                    ]
                )

        self.get_logger().info(f"RMS summary saved to: {self.rms_path}")

    # --------------------------------------------------
    # Mission
    # --------------------------------------------------
    def run(self):
        if len(self.cfs) < 2:
            self.get_logger().error("You need at least 2 drones for a circle formation.")
            return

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
        self.get_logger().info(f"Arming {len(self.cfs)} drones...")
        self.arm_all(True)
        self.spin_sleep(1.0)

        # --------------------------------------------------
        # Takeoff
        # --------------------------------------------------
        self.get_logger().info("Taking off...")
        self.takeoff_all()
        self.spin_sleep(self.takeoff_duration + 1.0)

        # --------------------------------------------------
        # Center is calculated from current drone positions
        # --------------------------------------------------
        center_x, center_y = self.calculate_center_from_current_positions()

        self.get_logger().info(
            f"Circle center: x={center_x:.2f}, y={center_y:.2f}"
        )

        # --------------------------------------------------
        # Assign each drone to nearest circle slot
        # --------------------------------------------------
        slot_assignment = self.assign_nearest_circle_slots(center_x, center_y)

        self.get_logger().info(f"Circle slot assignment: {slot_assignment}")

        # --------------------------------------------------
        # Move to first circle positions
        # --------------------------------------------------
        self.get_logger().info("Moving drones to circle start positions...")

        start_targets: Dict[str, Tuple[float, float, float]] = {}

        for name in self.cfs:
            slot_index = slot_assignment[name]
            x, y = self.circle_position(center_x, center_y, slot_index, 0.0)
            start_targets[name] = (x, y, self.height)

        self.goto_all_positions(start_targets)
        self.spin_sleep(self.goto_duration + 1.0)

        # --------------------------------------------------
        # One full circle rotation
        # --------------------------------------------------
        self.get_logger().info("Starting one full circle rotation...")

        for step in range(1, self.circle_steps + 1):
            angle_offset = 2.0 * math.pi * step / self.circle_steps

            targets: Dict[str, Tuple[float, float, float]] = {}

            for name in self.cfs:
                slot_index = slot_assignment[name]
                x, y = self.circle_position(center_x, center_y, slot_index, angle_offset)
                targets[name] = (x, y, self.height)

            self.goto_all_positions(targets)
            self.spin_sleep(self.goto_duration)

        self.get_logger().info("One full circle rotation finished.")

        # --------------------------------------------------
        # Land
        # --------------------------------------------------
        self.get_logger().info("Landing drones...")
        self.land_all()
        self.spin_sleep(self.land_duration + 1.0)

        # --------------------------------------------------
        # Disarm
        # --------------------------------------------------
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
    node = OneTerminalCircleFormation()

    try:
        node.run()
    finally:
        try:
            node.write_rms_summary()
        except Exception:
            pass

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()