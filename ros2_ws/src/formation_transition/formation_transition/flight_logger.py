#!/usr/bin/env python3
import csv
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String


Vec3 = Tuple[float, float, float]


class FlightLogger(Node):
    def __init__(self):
        super().__init__("flight_logger")

        # ---- Drones used in the experiment ----
        # Change this list if you use more drones later
        self.drones: List[str] = ["cf10", "cf11", "cf12", "cf13"]

        # ---- Latest target bundle info ----
        self.latest_targets: Dict[str, Optional[Vec3]] = {
            drone: None for drone in self.drones
        }
        self.latest_target_mode: str = "unknown"
        self.latest_step: int = -1
        self.latest_move_duration: float = 0.0
        self.latest_hold_duration: float = 0.0
        self.latest_target_time_sec: Optional[float] = None

        # ---- Latest manager state ----
        self.latest_phase: str = "UNKNOWN"
        self.latest_eval_active: str = "false"

        # ---- Folder and filename for CSV log ----
        log_dir = Path.home() / "ros2_ws" / "flight_logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = log_dir / f"flight_log_{timestamp_str}.csv"

        # ---- Open CSV file ----
        self.csv_file = open(self.csv_path, mode="w", newline="", encoding="utf-8")
        self.csv_writer = csv.writer(self.csv_file)

        # ---- CSV header ----
        self.csv_writer.writerow([
            "timestamp_sec",
            "timestamp_nanosec",
            "log_time_sec",
            "drone",
            "target_mode",
            "target_step",
            "phase",
            "eval_active",
            "move_duration",
            "hold_duration",
            "target_age_sec",
            "actual_x",
            "actual_y",
            "actual_z",
            "target_x",
            "target_y",
            "target_z",
        ])
        self.csv_file.flush()

        self.get_logger().info(f"Logging flight data to: {self.csv_path}")

        # ---- Keep subscriptions alive ----
        self.pose_subscribers = []

        # ---- Subscribe to each drone pose ----
        for drone in self.drones:
            topic_name = f"/{drone}/pose"
            sub = self.create_subscription(
                PoseStamped,
                topic_name,
                lambda msg, drone_name=drone: self.pose_callback(msg, drone_name),
                20
            )
            self.pose_subscribers.append(sub)
            self.get_logger().info(f"Subscribed to {topic_name}")

        # ---- Subscribe to formation targets ----
        self.targets_subscriber = self.create_subscription(
            String,
            "/formation/targets",
            self.targets_callback,
            20
        )
        self.get_logger().info("Subscribed to /formation/targets")

        # ---- Subscribe to formation phase ----
        self.phase_subscriber = self.create_subscription(
            String,
            "/formation/phase",
            self.phase_callback,
            10
        )
        self.get_logger().info("Subscribed to /formation/phase")

        # ---- Subscribe to evaluation-active flag ----
        self.eval_subscriber = self.create_subscription(
            String,
            "/formation/eval_active",
            self.eval_callback,
            10
        )
        self.get_logger().info("Subscribed to /formation/eval_active")

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def phase_callback(self, msg: String):
        self.latest_phase = msg.data.strip()

    def eval_callback(self, msg: String):
        self.latest_eval_active = msg.data.strip().lower()

    def targets_callback(self, msg: String):
        try:
            data = json.loads(msg.data)

            self.latest_target_mode = str(data.get("mode", "unknown")).strip().lower()
            self.latest_step = int(data.get("step", -1))
            self.latest_move_duration = float(data.get("move_duration", 0.0))
            self.latest_hold_duration = float(data.get("hold_duration", 0.0))
            self.latest_target_time_sec = self.now_sec()

            targets = data.get("targets", {})
            for drone, coords in targets.items():
                if drone in self.latest_targets and isinstance(coords, list) and len(coords) == 3:
                    self.latest_targets[drone] = (
                        float(coords[0]),
                        float(coords[1]),
                        float(coords[2]),
                    )

        except Exception as e:
            self.get_logger().warning(f"Failed to parse /formation/targets JSON: {e}")

    def pose_callback(self, msg: PoseStamped, drone_name: str):
        sec = int(msg.header.stamp.sec)
        nanosec = int(msg.header.stamp.nanosec)
        log_time_sec = self.now_sec()

        actual_x = float(msg.pose.position.x)
        actual_y = float(msg.pose.position.y)
        actual_z = float(msg.pose.position.z)

        target = self.latest_targets.get(drone_name)
        if target is None:
            target_x, target_y, target_z = "", "", ""
        else:
            target_x, target_y, target_z = target

        if self.latest_target_time_sec is None:
            target_age_sec = ""
        else:
            target_age_sec = log_time_sec - self.latest_target_time_sec

        self.csv_writer.writerow([
            sec,
            nanosec,
            log_time_sec,
            drone_name,
            self.latest_target_mode,
            self.latest_step,
            self.latest_phase,
            self.latest_eval_active,
            self.latest_move_duration,
            self.latest_hold_duration,
            target_age_sec,
            actual_x,
            actual_y,
            actual_z,
            target_x,
            target_y,
            target_z,
        ])
        self.csv_file.flush()

    def destroy_node(self):
        try:
            if hasattr(self, "csv_file") and self.csv_file:
                self.csv_file.flush()
                self.csv_file.close()
        except Exception as e:
            self.get_logger().error(f"Error closing CSV file: {e}")

        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = FlightLogger()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Flight logger stopped by user.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()