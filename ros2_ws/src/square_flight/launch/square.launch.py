from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package="square_flight",
            executable="square_node",
            name="square_flight_node",
            output="screen",
            parameters=[
                {"cf_name": "cf231"},
                {"height": 0.5},
                {"side": 0.5},
                {"goto_duration_sec": 3},
                {"takeoff_duration_sec": 2},
                {"land_duration_sec": 2},
            ],
        )
    ])
