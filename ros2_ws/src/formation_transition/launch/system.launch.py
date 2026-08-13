from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node
import os


def generate_launch_description():
    home = os.path.expanduser("~")

    backend_dir = os.path.join(home, "ros2_ws", "formation_ui")
    frontend_dir = os.path.join(home, "ros2_ws", "formation_ui", "frontend")
    ui_venv_python = os.path.join(home, "ros2_ws", "formation_ui", "venv", "bin", "python")

    yolo_python = os.path.join(home, "yolo-env", "bin", "python")
    fire_detector_script = os.path.join(
        home,
        "ros2_ws",
        "src",
        "formation_transition",
        "formation_transition",
        "fire_detector.py",
    )

    model_path = os.path.join(home, "ros2_ws", "models", "best.pt")

    formation_manager = Node(
        package="formation_transition",
        executable="formation_manager",
        name="formation_manager",
        output="screen",
    )

    square_targets = Node(
        package="formation_transition",
        executable="square_targets",
        name="square_targets",
        output="screen",
    )

    circle_targets = Node(
        package="formation_transition",
        executable="circle_targets",
        name="circle_targets",
        output="screen",
    )

    spiral_targets = Node(
        package="formation_transition",
        executable="spiral_targets",
        name="spiral_targets",
        output="screen",
    )

    fire_search_formation_targets = Node(
        package="formation_transition",
        executable="fire_search_formation_targets",
        name="fire_search_formation_targets",
        output="screen",
    )

    flight_logger = Node(
        package="formation_transition",
        executable="flight_logger",
        name="flight_logger",
        output="screen",
    )

    cf10_ai_camera_bridge = Node(
        package="formation_transition",
        executable="ai_camera_bridge",
        name="cf10_ai_camera_bridge",
        output="screen",
        parameters=[{
            "drone_name": "cf10",
            "udp_bind_ip": "0.0.0.0",
            "udp_bind_port": 5001,
            "deck_ip": "192.168.1.163",
            "deck_port": 5000,
            "image_topic": "/cf10/camera/image_raw",
            "status_topic": "/cf10/camera/status",
            "preview_window_name": "cf10 AI-deck Camera",
            "show_preview": False,
            "publish_status": True,
        }],
    )

    cf11_ai_camera_bridge = Node(
        package="formation_transition",
        executable="ai_camera_bridge",
        name="cf11_ai_camera_bridge",
        output="screen",
        parameters=[{
            "drone_name": "cf11",
            "udp_bind_ip": "0.0.0.0",
            "udp_bind_port": 5002,
            "deck_ip": "192.168.1.148",
            "deck_port": 5000,
            "image_topic": "/cf11/camera/image_raw",
            "status_topic": "/cf11/camera/status",
            "preview_window_name": "cf11 AI-deck Camera",
            "show_preview": False,
            "publish_status": True,
        }],
    )

    cf12_ai_camera_bridge = Node(
        package="formation_transition",
        executable="ai_camera_bridge",
        name="cf12_ai_camera_bridge",
        output="screen",
        parameters=[{
            "drone_name": "cf12",
            "udp_bind_ip": "0.0.0.0",
            "udp_bind_port": 5003,
            "deck_ip": "192.168.1.183",
            "deck_port": 5000,
            "image_topic": "/cf12/camera/image_raw",
            "status_topic": "/cf12/camera/status",
            "preview_window_name": "cf12 AI-deck Camera",
            "show_preview": False,
            "publish_status": True,
        }],
    )

    cf13_ai_camera_bridge = Node(
        package="formation_transition",
        executable="ai_camera_bridge",
        name="cf13_ai_camera_bridge",
        output="screen",
        parameters=[{
            "drone_name": "cf13",
            "udp_bind_ip": "0.0.0.0",
            "udp_bind_port": 5004,
            "deck_ip": "192.168.1.114",
            "deck_port": 5000,
            "image_topic": "/cf13/camera/image_raw",
            "status_topic": "/cf13/camera/status",
            "preview_window_name": "cf13 AI-deck Camera",
            "show_preview": False,
            "publish_status": True,
        }],
    )

    cf10_fire_detector = ExecuteProcess(
        cmd=[
            yolo_python,
            fire_detector_script,
            "--ros-args",
            "-r", "__node:=cf10_fire_detector",
            "-p", "drone_name:=cf10",
            "-p", "image_topic:=/cf10/camera/image_raw",
            "-p", "debug_image_topic:=/cf10/fire_detector/debug_image",
            "-p", "publish_debug_image:=true",
            "-p", "show_preview:=true",
            "-p", f"model_path:={model_path}",
            "-p", "yolo_confidence:=0.20",
            "-p", "fire_class_id:=0",
            "-p", "confirm_frames:=2",
            "-p", "lost_frames_reset:=2",
            "-p", "preview_window_name:=Fire Detector Debug cf10",
        ],
        output="screen",
    )

    cf11_fire_detector = ExecuteProcess(
        cmd=[
            yolo_python,
            fire_detector_script,
            "--ros-args",
            "-r", "__node:=cf11_fire_detector",
            "-p", "drone_name:=cf11",
            "-p", "image_topic:=/cf11/camera/image_raw",
            "-p", "debug_image_topic:=/cf11/fire_detector/debug_image",
            "-p", "publish_debug_image:=true",
            "-p", "show_preview:=true",
            "-p", f"model_path:={model_path}",
            "-p", "yolo_confidence:=0.20",
            "-p", "fire_class_id:=0",
            "-p", "confirm_frames:=2",
            "-p", "lost_frames_reset:=2",
            "-p", "preview_window_name:=Fire Detector Debug cf11",
        ],
        output="screen",
    )

    cf12_fire_detector = ExecuteProcess(
        cmd=[
            yolo_python,
            fire_detector_script,
            "--ros-args",
            "-r", "__node:=cf12_fire_detector",
            "-p", "drone_name:=cf12",
            "-p", "image_topic:=/cf12/camera/image_raw",
            "-p", "debug_image_topic:=/cf12/fire_detector/debug_image",
            "-p", "publish_debug_image:=true",
            "-p", "show_preview:=true",
            "-p", f"model_path:={model_path}",
            "-p", "yolo_confidence:=0.20",
            "-p", "fire_class_id:=0",
            "-p", "confirm_frames:=2",
            "-p", "lost_frames_reset:=2",
            "-p", "preview_window_name:=Fire Detector Debug cf12",
        ],
        output="screen",
    )

    cf13_fire_detector = ExecuteProcess(
        cmd=[
            yolo_python,
            fire_detector_script,
            "--ros-args",
            "-r", "__node:=cf13_fire_detector",
            "-p", "drone_name:=cf13",
            "-p", "image_topic:=/cf13/camera/image_raw",
            "-p", "debug_image_topic:=/cf13/fire_detector/debug_image",
            "-p", "publish_debug_image:=true",
            "-p", "show_preview:=true",
            "-p", f"model_path:={model_path}",
            "-p", "yolo_confidence:=0.20",
            "-p", "fire_class_id:=0",
            "-p", "confirm_frames:=2",
            "-p", "lost_frames_reset:=2",
            "-p", "preview_window_name:=Fire Detector Debug cf13",
        ],
        output="screen",
    )

    ui_backend = ExecuteProcess(
        cmd=[
            "bash", "-c",
            f"source /opt/ros/humble/setup.bash && "
            f"source {home}/ros2_ws/install/setup.bash && "
            f"{ui_venv_python} -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
        ],
        cwd=backend_dir,
        output="screen",
    )

    ui_frontend = ExecuteProcess(
        cmd=[
            "python3",
            "-m",
            "http.server",
            "8080",
        ],
        cwd=frontend_dir,
        output="screen",
    )

    return LaunchDescription([
        formation_manager,
        square_targets,
        circle_targets,
        spiral_targets,
        fire_search_formation_targets,
        flight_logger,
        cf10_ai_camera_bridge,
        cf11_ai_camera_bridge,
        cf12_ai_camera_bridge,
        cf13_ai_camera_bridge,
        cf10_fire_detector,
        cf11_fire_detector,
        cf12_fire_detector,
        cf13_fire_detector,
        ui_backend,
        ui_frontend,
    ])