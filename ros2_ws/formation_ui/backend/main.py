from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

import threading
import json
from typing import Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CommandRequest(BaseModel):
    command: str


class RosBridgeNode(Node):
    def __init__(self):
        super().__init__("formation_ui_backend")

        self.cmd_pub = self.create_publisher(String, "/formation_cmd", 10)
        self.status_sub = self.create_subscription(
            String, "/formation/status", self._status_cb, 10
        )

        self.latest_status = {
            "mode": "unknown",
            "phase": "unknown",
            "pending_mode": None,
            "active_drones": [],
            "available_drones": [],
            "ready_for_new_mode": False,
            "target_bundle_ready": False,
        }

    def _status_cb(self, msg: String):
        try:
            self.latest_status = json.loads(msg.data)
        except Exception:
            self.get_logger().warn("Failed to parse /formation/status JSON")

    def send_command(self, command: str):
        self.cmd_pub.publish(String(data=command))


ros_node: Optional[RosBridgeNode] = None


@app.on_event("startup")
def startup_event():
    global ros_node
    rclpy.init()
    ros_node = RosBridgeNode()

    def spin_ros():
        rclpy.spin(ros_node)

    thread = threading.Thread(target=spin_ros, daemon=True)
    thread.start()


@app.on_event("shutdown")
def shutdown_event():
    global ros_node
    if ros_node is not None:
        ros_node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


@app.get("/status")
def get_status():
    return ros_node.latest_status


@app.get("/formations")
def get_formations():
    return {
        "formations": ["square", "circle", "spiral","fire_search", "idle", "land"]
    }


@app.post("/command")
def post_command(request: CommandRequest):
    allowed = {"square", "circle", "spiral","fire_search", "idle", "land"}

    if request.command not in allowed:
        return {"ok": False, "error": f"Invalid command: {request.command}"}

    ros_node.send_command(request.command)
    return {"ok": True, "sent": request.command}
