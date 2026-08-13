#!/usr/bin/env python3

import json
import time
from pathlib import Path
from typing import Optional, Tuple, List

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped
from ultralytics import YOLO


class FireDetector(Node):
    def __init__(self) -> None:
        super().__init__("fire_detector")

        # --------------------------------------------------
        # Parameters
        # --------------------------------------------------
        self.declare_parameter("drone_name", "cf10")
        self.declare_parameter("image_topic", "")
        self.declare_parameter("pose_topic", "")
        self.declare_parameter("event_topic", "/mission/fire_event")
        self.declare_parameter("formation_alert_topic", "/formation/fire_alert")
        self.declare_parameter("debug_image_topic", "")
        self.declare_parameter("publish_debug_image", True)
        self.declare_parameter("show_preview", True)
        self.declare_parameter("preview_window_name", "Fire Detector Debug")

        # YOLO
        self.declare_parameter(
            "model_path",
            str(Path.home() / "ros2_ws" / "models" / "best.pt"),
        )
        self.declare_parameter("yolo_confidence", 0.15)
        self.declare_parameter("fire_class_id", 0)
        self.declare_parameter("yolo_device", "cuda")

        # Confirmation / tracking
        self.declare_parameter("confirm_frames", 1)
        self.declare_parameter("lost_frames_reset", 2)

        # Preprocessing
        self.declare_parameter("blur_kernel", 1)
        self.declare_parameter("clahe_clip", 2.5)
        self.declare_parameter("clahe_grid", 8)
        self.declare_parameter("gamma", 0.80)

        # Bright support mask
        self.declare_parameter("bright_threshold", 210)
        self.declare_parameter("bright_blur_kernel", 3)
        self.declare_parameter("morph_kernel", 3)
        self.declare_parameter("min_bright_blob_area", 1.0)
        self.declare_parameter("confirm_ratio", 0.00015)

        # Local ROI support
        self.declare_parameter("local_roi_std_gain", 0.60)
        self.declare_parameter("local_roi_offset", 8.0)
        self.declare_parameter("local_confirm_ratio", 0.00010)
        self.declare_parameter("local_min_blob_area", 1.0)

        # Acceptance logic
        self.declare_parameter("strong_yolo_extra_margin", 0.08)
        self.declare_parameter("very_strong_yolo_confidence", 0.15)
        self.declare_parameter("min_bbox_area", 6)

        # Optional resize for YOLO speed/stability
        self.declare_parameter("resize_for_yolo", True)
        self.declare_parameter("yolo_input_width", 320)

        self.drone_name = str(self.get_parameter("drone_name").value)

        image_topic = str(self.get_parameter("image_topic").value).strip()
        if not image_topic:
            image_topic = f"/{self.drone_name}/camera/image_raw"

        pose_topic = str(self.get_parameter("pose_topic").value).strip()
        if not pose_topic:
            pose_topic = f"/{self.drone_name}/pose"

        event_topic = str(self.get_parameter("event_topic").value).strip()
        formation_alert_topic = str(self.get_parameter("formation_alert_topic").value).strip()

        debug_image_topic = str(self.get_parameter("debug_image_topic").value).strip()
        if not debug_image_topic:
            debug_image_topic = f"/{self.drone_name}/camera/fire_debug"

        self.publish_debug_image = bool(self.get_parameter("publish_debug_image").value)
        self.show_preview = bool(self.get_parameter("show_preview").value)
        preview_name = str(self.get_parameter("preview_window_name").value).strip()

        if preview_name == "Fire Detector Debug":
            self.preview_window_name = f"Fire Detector Debug {self.drone_name}"
        else:
            self.preview_window_name = preview_name

        self.model_path = str(self.get_parameter("model_path").value)
        self.yolo_confidence = float(self.get_parameter("yolo_confidence").value)
        self.fire_class_id = int(self.get_parameter("fire_class_id").value)
        self.yolo_device = str(self.get_parameter("yolo_device").value).strip() or "cpu"

        self.confirm_frames = max(1, int(self.get_parameter("confirm_frames").value))
        self.lost_frames_reset = max(1, int(self.get_parameter("lost_frames_reset").value))

        self.blur_kernel = int(self.get_parameter("blur_kernel").value)
        self.clahe_clip = float(self.get_parameter("clahe_clip").value)
        self.clahe_grid = int(self.get_parameter("clahe_grid").value)
        self.gamma = float(self.get_parameter("gamma").value)

        self.bright_threshold = int(self.get_parameter("bright_threshold").value)
        self.bright_blur_kernel = int(self.get_parameter("bright_blur_kernel").value)
        self.morph_kernel = int(self.get_parameter("morph_kernel").value)
        self.min_bright_blob_area = float(self.get_parameter("min_bright_blob_area").value)
        self.confirm_ratio = float(self.get_parameter("confirm_ratio").value)

        self.local_roi_std_gain = float(self.get_parameter("local_roi_std_gain").value)
        self.local_roi_offset = float(self.get_parameter("local_roi_offset").value)
        self.local_confirm_ratio = float(self.get_parameter("local_confirm_ratio").value)
        self.local_min_blob_area = float(self.get_parameter("local_min_blob_area").value)

        self.strong_yolo_extra_margin = float(
            self.get_parameter("strong_yolo_extra_margin").value
        )
        self.very_strong_yolo_confidence = float(
            self.get_parameter("very_strong_yolo_confidence").value
        )
        self.min_bbox_area = max(1, int(self.get_parameter("min_bbox_area").value))

        self.resize_for_yolo = bool(self.get_parameter("resize_for_yolo").value)
        self.yolo_input_width = max(32, int(self.get_parameter("yolo_input_width").value))

        # Save resolved topics for logs
        self.image_topic = image_topic
        self.pose_topic = pose_topic
        self.event_topic = event_topic
        self.formation_alert_topic = formation_alert_topic
        self.debug_image_topic = debug_image_topic

        # Latest Crazyflie pose used in /formation/fire_alert
        self.last_pose: Optional[dict] = None

        # --------------------------------------------------
        # Load YOLO model
        # --------------------------------------------------
        try:
            self.model = YOLO(self.model_path)
            self.get_logger().info(f"Loaded YOLO model: {self.model_path}")
        except Exception as e:
            self.get_logger().error(f"Failed to load YOLO model from {self.model_path}: {e}")
            raise

        # --------------------------------------------------
        # ROS interfaces
        # --------------------------------------------------
        self.bridge = CvBridge()

        self.image_sub = self.create_subscription(
            Image,
            self.image_topic,
            self._image_callback,
            10,
        )

        self.pose_sub = self.create_subscription(
            PoseStamped,
            self.pose_topic,
            self._pose_callback,
            10,
        )

        self.event_pub = self.create_publisher(String, self.event_topic, 10)
        self.formation_alert_pub = self.create_publisher(String, self.formation_alert_topic, 10)

        self.debug_pub = None
        if self.publish_debug_image:
            self.debug_pub = self.create_publisher(Image, self.debug_image_topic, 10)

        # --------------------------------------------------
        # Runtime state
        # --------------------------------------------------
        self.frame_index = 0
        self.detect_streak = 0
        self.lost_streak = 0
        self.last_detection: Optional[dict] = None
        self.last_frame_time: Optional[float] = None

        # Prevent repeated alerts during one continuous detection
        self.alert_sent_for_current_detection = False

        self.get_logger().info("Fire detector started")
        self.get_logger().info(f"Subscribing to image topic: {self.image_topic}")
        self.get_logger().info(f"Subscribing to pose topic: {self.pose_topic}")
        self.get_logger().info(f"Publishing events on: {self.event_topic}")
        self.get_logger().info(f"Publishing formation alerts on: {self.formation_alert_topic}")
        if self.publish_debug_image:
            self.get_logger().info(f"Publishing debug images on: {self.debug_image_topic}")
        else:
            self.get_logger().info("Debug image publishing disabled")
        self.get_logger().info(f"Preview enabled: {self.show_preview}")
        self.get_logger().info(f"YOLO device: {self.yolo_device}")
        self.get_logger().info(f"YOLO confidence threshold: {self.yolo_confidence}")
        self.get_logger().info(f"Confirmation frames required: {self.confirm_frames}")

    # --------------------------------------------------
    # Pose callback
    # --------------------------------------------------
    def _pose_callback(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        self.last_pose = {
            "x": float(p.x),
            "y": float(p.y),
            "z": float(p.z),
        }

    # --------------------------------------------------
    # Image callback
    # --------------------------------------------------
    def _image_callback(self, msg: Image) -> None:
        self.frame_index += 1
        now = time.time()

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        except Exception as e:
            self.get_logger().warn(f"Failed to convert ROS image: {e}")
            return

        frame_bgr = self._ensure_bgr(frame)
        detection, debug_frame = self._detect_fire(frame_bgr)

        if detection is not None:
            self.detect_streak += 1
            self.lost_streak = 0
            confirmed = self.detect_streak >= self.confirm_frames
            detection["confirmed"] = confirmed
            self.last_detection = detection
        else:
            self.lost_streak += 1
            confirmed = False
            if self.lost_streak >= self.lost_frames_reset:
                self.detect_streak = 0
                self.last_detection = None
                self.alert_sent_for_current_detection = False

        self._annotate_runtime_status(debug_frame, detection)

        event_payload = self._build_event_payload(
            detection=detection,
            frame_shape=frame_bgr.shape,
            now=now,
        )
        self.event_pub.publish(String(data=json.dumps(event_payload)))

        if confirmed and detection is not None:
            self._publish_formation_alert(detection, now)

        if self.publish_debug_image and self.debug_pub is not None:
            try:
                debug_msg = self.bridge.cv2_to_imgmsg(debug_frame, encoding="bgr8")
                debug_msg.header = msg.header
                self.debug_pub.publish(debug_msg)
            except Exception as e:
                self.get_logger().warn(f"Failed to publish debug image: {e}")

        if self.show_preview:
            try:
                preview = cv2.resize(debug_frame, (640, 480))
                cv2.imshow(self.preview_window_name, preview)
                cv2.waitKey(1)
            except Exception:
                pass

        self.last_frame_time = now

    # --------------------------------------------------
    # Helpers
    # --------------------------------------------------
    def _publish_formation_alert(self, detection: dict, now: float) -> None:
        if self.alert_sent_for_current_detection:
            return

        alert_payload = {
            "drone": self.drone_name,
            "confidence": round(float(detection.get("confidence", 0.0)), 3),
            "timestamp": now,
        }

        # Send detecting Crazyflie's current world position.
        # FireSearchFormationTargets can use x/y to choose the correct quadrant.
        if self.last_pose is not None:
            alert_payload["x"] = float(self.last_pose["x"])
            alert_payload["y"] = float(self.last_pose["y"])
            alert_payload["z"] = float(self.last_pose["z"])
        else:
            self.get_logger().warn(
                f"No pose available for {self.drone_name}; "
                "publishing formation alert without x/y/z."
            )

        try:
            self.formation_alert_pub.publish(String(data=json.dumps(alert_payload)))
            self.alert_sent_for_current_detection = True
            self.get_logger().warn(
                f"Published formation fire alert from {self.drone_name}: "
                f"{json.dumps(alert_payload)}"
            )
        except Exception as e:
            self.get_logger().warn(f"Failed to publish formation fire alert: {e}")

    def _ensure_bgr(self, frame: np.ndarray) -> np.ndarray:
        if frame is None:
            return np.zeros((240, 320, 3), dtype=np.uint8)

        if len(frame.shape) == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        if len(frame.shape) == 3 and frame.shape[2] == 3:
            return frame

        if len(frame.shape) == 3 and frame.shape[2] == 1:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        if len(frame.shape) == 3 and frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        return frame

    def _odd(self, k: int, minimum: int = 1) -> int:
        k = max(minimum, int(k))
        return k if k % 2 == 1 else k + 1

    def _clamp_bbox_xyxy(
        self,
        bbox_xyxy: Tuple[int, int, int, int],
        img_w: int,
        img_h: int,
    ) -> Optional[Tuple[int, int, int, int]]:
        x1, y1, x2, y2 = bbox_xyxy

        x1 = max(0, min(int(x1), img_w - 1))
        y1 = max(0, min(int(y1), img_h - 1))
        x2 = max(0, min(int(x2), img_w))
        y2 = max(0, min(int(y2), img_h))

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    def _preprocess_for_yolo(self, frame_bgr: np.ndarray) -> np.ndarray:
        out = frame_bgr.copy()

        if self.blur_kernel > 1:
            k = self._odd(self.blur_kernel, 1)
            out = cv2.GaussianBlur(out, (k, k), 0)

        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=max(0.1, self.clahe_clip),
            tileGridSize=(max(1, self.clahe_grid), max(1, self.clahe_grid)),
        )
        l2 = clahe.apply(l)

        lab2 = cv2.merge((l2, a, b))
        out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

        gamma = max(0.1, float(self.gamma))
        inv_gamma = 1.0 / gamma
        lut = np.array(
            [np.clip(((i / 255.0) ** inv_gamma) * 255.0, 0, 255) for i in range(256)],
            dtype=np.uint8,
        )
        out = cv2.LUT(out, lut)

        return out

    def _make_bright_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.bright_blur_kernel > 1:
            k = self._odd(self.bright_blur_kernel, 1)
            gray = cv2.GaussianBlur(gray, (k, k), 0)

        _, mask = cv2.threshold(gray, self.bright_threshold, 255, cv2.THRESH_BINARY)

        kernel_size = max(1, self.morph_kernel)
        kernel = np.ones((kernel_size, kernel_size), np.uint8)

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.dilate(mask, kernel, iterations=1)

        return mask

    def _make_local_roi_mask(self, roi_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        if gray.size == 0:
            return np.zeros((1, 1), dtype=np.uint8)

        mean_val = float(np.mean(gray))
        std_val = float(np.std(gray))

        adaptive_thresh = mean_val + (self.local_roi_std_gain * std_val) + self.local_roi_offset
        adaptive_thresh = max(0.0, min(255.0, adaptive_thresh))

        _, local_mask = cv2.threshold(gray, adaptive_thresh, 255, cv2.THRESH_BINARY)

        kernel_size = max(1, self.morph_kernel)
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        local_mask = cv2.morphologyEx(local_mask, cv2.MORPH_CLOSE, kernel)
        local_mask = cv2.dilate(local_mask, kernel, iterations=1)

        return local_mask

    def _resize_for_yolo_if_needed(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float, float]:
        if not self.resize_for_yolo:
            return frame_bgr, 1.0, 1.0

        h, w = frame_bgr.shape[:2]
        if w <= 0 or h <= 0:
            return frame_bgr, 1.0, 1.0

        target_w = max(32, self.yolo_input_width)
        scale = target_w / float(w)
        target_h = max(32, int(round(h * scale)))

        resized = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        sx = w / float(target_w)
        sy = h / float(target_h)
        return resized, sx, sy

    def _run_yolo(
        self,
        yolo_frame: np.ndarray,
        sx: float,
        sy: float,
        original_shape: Tuple[int, int, int],
    ) -> List[dict]:
        detections = []
        orig_h, orig_w = original_shape[:2]
        imgsz = max(yolo_frame.shape[:2])

        try:
            results = self.model.predict(
                yolo_frame,
                conf=self.yolo_confidence,
                imgsz=imgsz,
                device=self.yolo_device,
                verbose=False,
            )
        except Exception as e:
            self.get_logger().warn(f"YOLO prediction failed: {e}")
            return detections

        for result in results:
            if not hasattr(result, "boxes") or result.boxes is None:
                continue

            for box in result.boxes:
                try:
                    xyxy = box.xyxy[0].cpu().numpy().astype(float)
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())
                except Exception:
                    continue

                if self.fire_class_id >= 0 and cls != self.fire_class_id:
                    continue

                x1, y1, x2, y2 = xyxy.tolist()

                x1 = int(round(x1 * sx))
                y1 = int(round(y1 * sy))
                x2 = int(round(x2 * sx))
                y2 = int(round(y2 * sy))

                clamped = self._clamp_bbox_xyxy((x1, y1, x2, y2), orig_w, orig_h)
                if clamped is None:
                    continue

                x1, y1, x2, y2 = clamped
                w = x2 - x1
                h = y2 - y1
                bbox_area = w * h

                if w <= 0 or h <= 0 or bbox_area < self.min_bbox_area:
                    continue

                detections.append(
                    {
                        "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                        "bbox": [int(x1), int(y1), int(w), int(h)],
                        "bbox_area": int(bbox_area),
                        "confidence": float(conf),
                        "class_id": int(cls),
                    }
                )

        return detections

    def _confirm_with_mask(
        self,
        mask: np.ndarray,
        bbox_xyxy: List[int],
        ratio_threshold: float,
        min_blob_area: float,
    ) -> Tuple[bool, float, float]:
        x1, y1, x2, y2 = bbox_xyxy
        h, w = mask.shape[:2]

        x1 = max(0, min(int(x1), w - 1))
        x2 = max(0, min(int(x2), w))
        y1 = max(0, min(int(y1), h - 1))
        y2 = max(0, min(int(y2), h))

        if x2 <= x1 or y2 <= y1:
            return False, 0.0, 0.0

        roi = mask[y1:y2, x1:x2]
        if roi.size == 0:
            return False, 0.0, 0.0

        bright_pixels = cv2.countNonZero(roi)
        total_pixels = int(roi.shape[0] * roi.shape[1])
        bright_ratio = bright_pixels / max(total_pixels, 1)

        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_blob_area = 0.0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > max_blob_area:
                max_blob_area = area

        confirmed = (
            bright_ratio >= ratio_threshold
            and max_blob_area >= min_blob_area
        )

        return confirmed, float(bright_ratio), float(max_blob_area)

    def _confirm_with_local_roi(
        self,
        frame_bgr: np.ndarray,
        bbox_xyxy: List[int],
    ) -> Tuple[bool, float, float]:
        x1, y1, x2, y2 = bbox_xyxy
        h, w = frame_bgr.shape[:2]

        x1 = max(0, min(int(x1), w - 1))
        x2 = max(0, min(int(x2), w))
        y1 = max(0, min(int(y1), h - 1))
        y2 = max(0, min(int(y2), h))

        if x2 <= x1 or y2 <= y1:
            return False, 0.0, 0.0

        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return False, 0.0, 0.0

        local_mask = self._make_local_roi_mask(roi)

        bright_pixels = cv2.countNonZero(local_mask)
        total_pixels = int(local_mask.shape[0] * local_mask.shape[1])
        bright_ratio = bright_pixels / max(total_pixels, 1)

        contours, _ = cv2.findContours(local_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_blob_area = 0.0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > max_blob_area:
                max_blob_area = area

        confirmed = (
            bright_ratio >= self.local_confirm_ratio
            and max_blob_area >= self.local_min_blob_area
        )

        return confirmed, float(bright_ratio), float(max_blob_area)

    def _draw_mask_preview(self, debug_frame: np.ndarray, bright_mask: np.ndarray) -> None:
        try:
            mask_bgr = cv2.cvtColor(bright_mask, cv2.COLOR_GRAY2BGR)
            mh, mw = mask_bgr.shape[:2]
            scale = 0.35
            small_w = max(1, int(mw * scale))
            small_h = max(1, int(mh * scale))
            small = cv2.resize(mask_bgr, (small_w, small_h))
            sh, sw = small.shape[:2]

            x0 = max(0, debug_frame.shape[1] - sw)
            y0 = 0
            debug_frame[y0:y0 + sh, x0:x0 + sw] = small

            cv2.putText(
                debug_frame,
                "bright mask",
                (x0, min(sh + 18, debug_frame.shape[0] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        except Exception:
            pass

    def _annotate_runtime_status(self, debug_frame: np.ndarray, detection: Optional[dict]) -> None:
        if detection is not None:
            x, y, w, h = detection["bbox"]
            confirmed = bool(detection.get("confirmed", False))

            box_color = (0, 255, 0) if confirmed else (0, 255, 255)

            cv2.rectangle(debug_frame, (x, y), (x + w, y + h), box_color, 2)
            cv2.circle(debug_frame, (detection["cx"], detection["cy"]), 4, (255, 0, 255), -1)

            label = (
                f"fire yolo={detection['confidence']:.2f} "
                f"g={detection['bright_ratio']:.4f} "
                f"l={detection['local_ratio']:.4f} "
                f"via={detection['accepted_by']} "
                f"streak={self.detect_streak}/{self.confirm_frames}"
            )
            if confirmed:
                label = "CONFIRMED " + label

            cv2.putText(
                debug_frame,
                label,
                (max(10, x), min(debug_frame.shape[0] - 10, y + h + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                box_color,
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                debug_frame,
                f"No confirmed fire  lost={self.lost_streak}/{self.lost_frames_reset}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            debug_frame,
            f"drone={self.drone_name} frame={self.frame_index}",
            (10, debug_frame.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    def _detect_fire(self, frame_bgr: np.ndarray) -> Tuple[Optional[dict], np.ndarray]:
        yolo_input_full = self._preprocess_for_yolo(frame_bgr)
        bright_mask = self._make_bright_mask(yolo_input_full)

        yolo_input, sx, sy = self._resize_for_yolo_if_needed(yolo_input_full)
        raw_detections = self._run_yolo(yolo_input, sx, sy, yolo_input_full.shape)

        debug_frame = yolo_input_full.copy()
        self._draw_mask_preview(debug_frame, bright_mask)

        best = None
        best_score = -1.0

        strong_yolo_conf = max(
            self.very_strong_yolo_confidence,
            self.yolo_confidence + self.strong_yolo_extra_margin,
        )

        for det in raw_detections:
            bbox_xyxy = det["bbox_xyxy"]
            x1, y1, x2, y2 = bbox_xyxy
            x, y, w, h = det["bbox"]

            bright_ok, bright_ratio, global_blob_area = self._confirm_with_mask(
                bright_mask,
                bbox_xyxy,
                self.confirm_ratio,
                self.min_bright_blob_area,
            )

            local_ok, local_ratio, local_blob_area = self._confirm_with_local_roi(
                yolo_input_full,
                bbox_xyxy,
            )

            yolo_conf = float(det["confidence"])
            very_strong_yolo = yolo_conf >= strong_yolo_conf

            accepted = very_strong_yolo or bright_ok or local_ok
            color = (0, 255, 0) if accepted else (0, 165, 255)

            label = (
                f"cls={det['class_id']} "
                f"y={yolo_conf:.2f} "
                f"g={bright_ratio:.4f} "
                f"l={local_ratio:.4f}"
            )
            if bright_ok:
                label += " G_OK"
            if local_ok:
                label += " L_OK"
            if very_strong_yolo:
                label += " Y_OK"

            cv2.rectangle(debug_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                debug_frame,
                label,
                (max(10, x1), max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

            if not accepted:
                continue

            cx = x + w // 2
            cy = y + h // 2

            score = (
                yolo_conf
                + (0.35 * local_ratio)
                + (0.20 * bright_ratio)
                + (0.01 * max(global_blob_area, local_blob_area))
            )

            accepted_by = "strong_yolo"
            if local_ok and not very_strong_yolo:
                accepted_by = "local_roi"
            elif bright_ok and not very_strong_yolo:
                accepted_by = "bright_mask"
            elif bright_ok and local_ok:
                accepted_by = "bright+local"

            if score > best_score:
                best_score = score
                best = {
                    "bbox": [int(x), int(y), int(w), int(h)],
                    "bbox_xyxy": [int(x1), int(y1), int(x2), int(y2)],
                    "cx": int(cx),
                    "cy": int(cy),
                    "confidence": yolo_conf,
                    "class_id": int(det["class_id"]),
                    "bright_ratio": float(bright_ratio),
                    "bright_blob_area": float(global_blob_area),
                    "local_ratio": float(local_ratio),
                    "local_blob_area": float(local_blob_area),
                    "bright_confirmed": bool(bright_ok),
                    "local_confirmed": bool(local_ok),
                    "accepted_by": accepted_by,
                }

        return best, debug_frame

    def _build_event_payload(
        self,
        detection: Optional[dict],
        frame_shape: Tuple[int, int, int],
        now: float,
    ) -> dict:
        frame_h, frame_w = frame_shape[:2]
        confirmed = bool(detection is not None and detection.get("confirmed", False))

        payload = {
            "event": "fire_detection_update",
            "source_drone": self.drone_name,
            "detected": detection is not None,
            "confirmed": confirmed,
            "confidence": 0.0,
            "cx": None,
            "cy": None,
            "nx": None,
            "ny": None,
            "bbox": None,
            "class_id": None,
            "bright_ratio": 0.0,
            "bright_blob_area": 0.0,
            "local_ratio": 0.0,
            "local_blob_area": 0.0,
            "accepted_by": None,
            "frame_width": int(frame_w),
            "frame_height": int(frame_h),
            "detect_streak": int(self.detect_streak),
            "lost_streak": int(self.lost_streak),
            "timestamp": now,
        }

        if detection is not None:
            cx = int(detection["cx"])
            cy = int(detection["cy"])
            nx = (cx / frame_w) - 0.5
            ny = (cy / frame_h) - 0.5

            payload.update(
                {
                    "confidence": round(float(detection["confidence"]), 3),
                    "cx": cx,
                    "cy": cy,
                    "nx": round(float(nx), 4),
                    "ny": round(float(ny), 4),
                    "bbox": detection["bbox"],
                    "class_id": int(detection["class_id"]),
                    "bright_ratio": round(float(detection["bright_ratio"]), 5),
                    "bright_blob_area": round(float(detection["bright_blob_area"]), 2),
                    "local_ratio": round(float(detection["local_ratio"]), 5),
                    "local_blob_area": round(float(detection["local_blob_area"]), 2),
                    "accepted_by": detection["accepted_by"],
                }
            )

        return payload

    def destroy_node(self):
        try:
            if self.show_preview:
                cv2.destroyAllWindows()
        except Exception:
            pass
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FireDetector()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()