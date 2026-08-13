#!/usr/bin/env python3

import json
import os
import socket
import struct
import threading
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String


class AICameraBridge(Node):
    def __init__(self) -> None:
        super().__init__("ai_camera_bridge")

        # --------------------------------------------------
        # Parameters
        # --------------------------------------------------
        self.declare_parameter("drone_name", "cf10")
        self.declare_parameter("udp_bind_ip", "0.0.0.0")
        self.declare_parameter("udp_bind_port", 5001)
        self.declare_parameter("deck_ip", "192.168.1.163")
        self.declare_parameter("deck_port", 5000)
        self.declare_parameter("start_magic", "FER")
        self.declare_parameter("show_preview", True)
        self.declare_parameter("publish_status", True)
        self.declare_parameter("image_topic", "")
        self.declare_parameter("status_topic", "")
        self.declare_parameter("preview_window_name", "AI-deck Camera")
        self.declare_parameter("save_frames", False)
        self.declare_parameter("save_dir", "stream_out")
        self.declare_parameter("max_streams", 3)
        self.declare_parameter("debug_packets", False)
        self.declare_parameter("enhance_color", False)
        self.declare_parameter("bayer_pattern", "BG")
        self.declare_parameter("saturation_gain", 2.0)
        self.declare_parameter("value_gain", 1.2)

        self.drone_name = str(self.get_parameter("drone_name").value)
        self.udp_bind_ip = str(self.get_parameter("udp_bind_ip").value)
        self.udp_bind_port = int(self.get_parameter("udp_bind_port").value)
        self.deck_ip = str(self.get_parameter("deck_ip").value)
        self.deck_port = int(self.get_parameter("deck_port").value)
        self.start_magic = str(self.get_parameter("start_magic").value).encode("utf-8")
        self.show_preview = bool(self.get_parameter("show_preview").value)
        self.publish_status_enabled = bool(self.get_parameter("publish_status").value)
        self.preview_window_name = str(self.get_parameter("preview_window_name").value)
        self.save_frames = bool(self.get_parameter("save_frames").value)
        self.save_dir = str(self.get_parameter("save_dir").value)
        self.max_streams = int(self.get_parameter("max_streams").value)
        self.debug_packets = bool(self.get_parameter("debug_packets").value)
        self.enhance_color = bool(self.get_parameter("enhance_color").value)
        self.bayer_pattern = str(self.get_parameter("bayer_pattern").value).upper()
        self.saturation_gain = float(self.get_parameter("saturation_gain").value)
        self.value_gain = float(self.get_parameter("value_gain").value)

        image_topic = str(self.get_parameter("image_topic").value).strip()
        if not image_topic:
            image_topic = f"/{self.drone_name}/camera/image_raw"

        status_topic = str(self.get_parameter("status_topic").value).strip()
        if not status_topic:
            status_topic = f"/{self.drone_name}/camera/status"

        # --------------------------------------------------
        # ROS publishers
        # --------------------------------------------------
        self.bridge = CvBridge()
        self.image_pub = self.create_publisher(Image, image_topic, 10)
        self.status_pub = self.create_publisher(String, status_topic, 10)

        # --------------------------------------------------
        # UDP protocol constants
        # --------------------------------------------------
        self.CPX_HEADER_SIZE = 4
        self.IMG_HEADER_MAGIC = 0xBC
        self.IMG_HEADER_SIZE = 11  # magic + width + height + depth + fmt + size

        # --------------------------------------------------
        # Runtime state
        # --------------------------------------------------
        self.sock: Optional[socket.socket] = None
        self.stop_event = threading.Event()
        self.rx_thread: Optional[threading.Thread] = None

        self.streams: Dict[Tuple[str, int], dict] = {}
        self.last_source_addr: Optional[Tuple[str, int]] = None

        self.frame_count = 0
        self.fps_sum = 0.0

        if self.save_frames:
            os.makedirs(self.save_dir, exist_ok=True)

        self._setup_socket()
        self._send_start_magic()

        self.rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self.rx_thread.start()

        self.create_timer(1.0, self._heartbeat)

        self.get_logger().info(
            f"UDP AI-camera bridge started. Listening on "
            f"{self.udp_bind_ip}:{self.udp_bind_port}, publishing images on {image_topic}"
        )

    # --------------------------------------------------
    # Socket
    # --------------------------------------------------
    def _setup_socket(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.udp_bind_ip, self.udp_bind_port))
        self.sock.settimeout(1.0)

    def _send_start_magic(self) -> None:
        if self.sock is None:
            return

        for i in range(5):
            try:
                self.sock.sendto(self.start_magic, (self.deck_ip, self.deck_port))
                self.get_logger().info(
                    f"Sent start magic {i + 1}/5 to AI-deck at {self.deck_ip}:{self.deck_port}"
                )
                time.sleep(0.2)
            except Exception as e:
                self.get_logger().error(f"Failed to send start magic: {e}")

    def _demosaic_raw_image(self, raw_img: np.ndarray) -> np.ndarray:
        pattern_map = {
            "BG": cv2.COLOR_BayerBG2BGR,
            "RG": cv2.COLOR_BayerRG2BGR,
            "GB": cv2.COLOR_BayerGB2BGR,
            "GR": cv2.COLOR_BayerGR2BGR,
        }
        code = pattern_map.get(self.bayer_pattern, cv2.COLOR_BayerBG2BGR)
        return cv2.cvtColor(raw_img, code)

    def _enhance_color_image(self, frame_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        hsv[:, :, 1] = np.clip(
            hsv[:, :, 1].astype(np.float32) * self.saturation_gain,
            0,
            255,
        ).astype(np.uint8)

        hsv[:, :, 2] = np.clip(
            hsv[:, :, 2].astype(np.float32) * self.value_gain,
            0,
            255,
        ).astype(np.uint8)

        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # --------------------------------------------------
    # Status
    # --------------------------------------------------
    def _publish_status(self, payload: dict) -> None:
        if not self.publish_status_enabled:
            return
        msg = String()
        msg.data = json.dumps(payload)
        self.status_pub.publish(msg)

    def _heartbeat(self) -> None:
        avg_fps = (self.fps_sum / self.frame_count) if self.frame_count > 0 else 0.0
        source_addr = (
            f"{self.last_source_addr[0]}:{self.last_source_addr[1]}"
            if self.last_source_addr is not None
            else None
        )

        self._publish_status(
            {
                "connected": self.last_source_addr is not None,
                "drone": self.drone_name,
                "configured_deck_ip": self.deck_ip,
                "configured_deck_port": self.deck_port,
                "source_addr": source_addr,
                "udp_bind_ip": self.udp_bind_ip,
                "udp_bind_port": self.udp_bind_port,
                "frame_count": self.frame_count,
                "avg_fps": round(avg_fps, 2),
                "active_streams": len(self.streams),
                "timestamp": time.time(),
            }
        )

    # --------------------------------------------------
    # RX loop
    # --------------------------------------------------
    def _rx_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                data, addr = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            except Exception as e:
                self.get_logger().warn(f"UDP receive error: {e}")
                continue
            # IMPORTANT:
            # Only accept packets from the AI-deck configured for this bridge.
            # This prevents cf10 from appearing on /cf12/camera/image_raw.
            if addr[0] != self.deck_ip:
                if self.debug_packets:
                    self.get_logger().warn(
                        f"Ignoring packet from {addr[0]}:{addr[1]} "
                        f"because this bridge is configured for {self.deck_ip}"
                    )
                continue

            self.last_source_addr = addr

            if addr not in self.streams:
                if len(self.streams) >= self.max_streams:
                    self.get_logger().warn(
                        f"Ignoring {addr} — max {self.max_streams} streams reached"
                    )
                    continue

                self.streams[addr] = {
                    "buffer": bytearray(),
                    "expected_size": None,
                    "receiving": False,
                    "packet_count": 0,
                    "window_name": f"Stream from {addr[0]}:{addr[1]}",
                    "last_frame_time": None,
                    "width": None,
                    "height": None,
                    "depth": None,
                    "fmt": None,
                }
                self.get_logger().info(f"New stream: {self.streams[addr]['window_name']}")

            stream = self.streams[addr]

            if self.debug_packets:
                self.get_logger().info(
                    f"Packet from {addr}: len={len(data)} first8={list(data[:8])}"
                )

            if (
                len(data) >= self.CPX_HEADER_SIZE + self.IMG_HEADER_SIZE
                and data[self.CPX_HEADER_SIZE] == self.IMG_HEADER_MAGIC
            ):
                try:
                    img_header_start = self.CPX_HEADER_SIZE
                    magic = data[img_header_start]
                    if magic != self.IMG_HEADER_MAGIC:
                        continue

                    header_data = data[img_header_start + 1: img_header_start + 1 + 10]
                    width, height, depth, fmt, size = struct.unpack("<HHBBI", header_data)

                    img_start = img_header_start + 1 + 10

                    stream["buffer"] = bytearray(data[img_start:])
                    stream["expected_size"] = size
                    stream["receiving"] = True
                    stream["packet_count"] = 1
                    stream["width"] = width
                    stream["height"] = height
                    stream["depth"] = depth
                    stream["fmt"] = fmt
                    continue

                except Exception as e:
                    self.get_logger().warn(f"Header parse error from {addr}: {e}")
                    stream["receiving"] = False
                    stream["expected_size"] = None
                    continue

            elif stream["receiving"]:
                if len(data) <= self.CPX_HEADER_SIZE:
                    continue

                stream["buffer"].extend(data[self.CPX_HEADER_SIZE:])
                stream["packet_count"] += 1

                if (
                    stream["expected_size"] is not None
                    and len(stream["buffer"]) >= stream["expected_size"]
                ):
                    self._finalize_frame(addr, stream)

    # --------------------------------------------------
    # Frame decode
    # --------------------------------------------------
    def _finalize_frame(self, addr: Tuple[str, int], stream: dict) -> None:
        width = stream["width"]
        height = stream["height"]
        depth = stream["depth"]
        fmt = stream["fmt"]

        now = time.time()

        try:
            if fmt == 0:
                expected_raw_size = width * height * depth

                if len(stream["buffer"]) < expected_raw_size:
                    self.get_logger().debug(
                        f"[{addr}] Buffer too small: got {len(stream['buffer'])}, "
                        f"expected at least {expected_raw_size}. Tossing frame."
                    )
                    self._reset_stream(stream)
                    return

                raw_bytes = bytes(stream["buffer"][:expected_raw_size])
                raw_img = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width))
                frame_bgr = self._demosaic_raw_image(raw_img)

                if self.enhance_color:
                    frame_bgr = self._enhance_color_image(frame_bgr)

            elif fmt == 1:
                nparr = np.frombuffer(stream["buffer"], np.uint8)
                frame_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame_bgr is None:
                    self.get_logger().warn(f"[{addr}] JPEG decode failed")
                    self._reset_stream(stream)
                    return

            else:
                self.get_logger().warn(f"[{addr}] Unsupported fmt={fmt}")
                self._reset_stream(stream)
                return

            if stream["last_frame_time"] is not None:
                delta = now - stream["last_frame_time"]
                fps = 1.0 / delta if delta > 0 else 0.0
                self.fps_sum += fps

            stream["last_frame_time"] = now
            self.frame_count += 1

            msg = self.bridge.cv2_to_imgmsg(frame_bgr, encoding="bgr8")
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = f"{self.drone_name}_camera"
            self.image_pub.publish(msg)

            if self.show_preview:
                cv2.imshow(self.preview_window_name, frame_bgr)
                cv2.waitKey(1)

            if self.save_frames:
                filename = os.path.join(self.save_dir, f"img_{self.frame_count:06d}.png")
                cv2.imwrite(filename, frame_bgr)

            avg_fps = (self.fps_sum / self.frame_count) if self.frame_count > 0 else 0.0

            self._publish_status(
                {
                    "connected": True,
                    "drone": self.drone_name,
                    "configured_deck_ip": self.deck_ip,
                    "configured_deck_port": self.deck_port,
                    "source_addr": f"{addr[0]}:{addr[1]}",
                    "width": width,
                    "height": height,
                    "depth": depth,
                    "fmt": fmt,
                    "packet_count": stream["packet_count"],
                    "frame_count": self.frame_count,
                    "avg_fps": round(avg_fps, 2),
                    "timestamp": now,
                }
            )

        except Exception as e:
            self.get_logger().warn(f"[{addr}] Decode error: {e}")

        self._reset_stream(stream)

    def _reset_stream(self, stream: dict) -> None:
        stream["buffer"] = bytearray()
        stream["expected_size"] = None
        stream["receiving"] = False
        stream["packet_count"] = 0
        stream["width"] = None
        stream["height"] = None
        stream["depth"] = None
        stream["fmt"] = None

    # --------------------------------------------------
    # Shutdown
    # --------------------------------------------------
    def destroy_node(self):
        self.stop_event.set()

        try:
            if self.rx_thread is not None and self.rx_thread.is_alive():
                self.rx_thread.join(timeout=1.0)
        except Exception:
            pass

        try:
            if self.sock is not None:
                self.sock.close()
        except Exception:
            pass

        try:
            if self.show_preview:
                cv2.destroyAllWindows()
        except Exception:
            pass

        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AICameraBridge()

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