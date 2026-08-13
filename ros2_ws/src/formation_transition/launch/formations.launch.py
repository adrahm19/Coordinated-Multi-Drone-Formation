from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node
import os


def generate_launch_description():
    home = os.path.expanduser("~")
    yolo_python = os.path.join(home, "yolo-env", "bin", "python")
    fire_detector_script = os.path.join(
        home,
        "ros2_ws",
        "src",
        "formation_transition",
        "formation_transition",
        "fire_detector.py",
    )

    return LaunchDescription([
        Node(
            package='formation_transition',
            executable='formation_manager',
            name='formation_manager',
            output='screen'
        ),
        Node(
            package='formation_transition',
            executable='square_targets',
            name='square_targets',
            output='screen'
        ),
        Node(
            package='formation_transition',
            executable='circle_targets',
            name='circle_targets',
            output='screen'
        ),
        Node(
            package='formation_transition',
            executable='spiral_targets',
            name='spiral_targets',
            output='screen'
        ),
        Node(
            package='formation_transition',
            executable='fire_search_formation_targets',
            name='fire_search_formation_targets',
            output='screen'
        ),
        # Node(
        #     package='formation_transition',
        #     executable='ai_camera_bridge',
        #     name='ai_camera_bridge',
        #     output='screen',
        #     parameters=[
        #         {"drone_name": "cf12"},
        #         {"show_preview": True},
        #         {"save_frames": False},
        #     ]
        # ),
        # ExecuteProcess(
        #     cmd=[
        #         yolo_python,
        #         fire_detector_script,
        #         "--ros-args",
        #         "-p", "drone_name:=cf12",
        #         "-p", "fire_class_id:=-1",
        #         "-p", "show_preview:=true",
        #     ],
        #     output='screen'
        # ),
        Node(
            package='formation_transition',
            executable='flight_logger',
            name='flight_logger',
            output='screen'
        ),
    ])
