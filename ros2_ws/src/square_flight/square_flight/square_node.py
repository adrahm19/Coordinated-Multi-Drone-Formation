#!/usr/bin/env python3
import time
import rclpy
from rclpy.node import Node
from crazyflie_interfaces.srv import Arm, Takeoff, Land, GoTo

class SquareFlight(Node):
    def __init__(self):
        super().__init__("square_flight_node")

        self.declare_parameter("cf_name", "cf231")
        self.declare_parameter("height", 0.5)
        self.declare_parameter("side", 0.5)
        self.declare_parameter("goto_duration_sec", 3)
        self.declare_parameter("takeoff_duration_sec", 2)
        self.declare_parameter("land_duration_sec", 2)

        self.cf = self.get_parameter("cf_name").value
        self.height = float(self.get_parameter("height").value)
        self.side = float(self.get_parameter("side").value)

        self.goto_dur = int(self.get_parameter("goto_duration_sec").value)
        self.to_dur = int(self.get_parameter("takeoff_duration_sec").value)
        self.land_dur = int(self.get_parameter("land_duration_sec").value)

        self.arm_cli = self.create_client(Arm, f"/{self.cf}/arm")
        self.to_cli = self.create_client(Takeoff, f"/{self.cf}/takeoff")
        self.land_cli = self.create_client(Land, f"/{self.cf}/land")
        self.goto_cli = self.create_client(GoTo, f"/{self.cf}/go_to")

        self.get_logger().info("Waiting for Crazyflie services...")
        self.arm_cli.wait_for_service()
        self.to_cli.wait_for_service()
        self.land_cli.wait_for_service()
        self.goto_cli.wait_for_service()
        self.get_logger().info("All services ready!")

    def call(self, client, req):
        future = client.call_async(req)
        rclpy.spin_until_future_complete(self, future)

    def run(self):
        # ARM
        arm_req = Arm.Request()
        arm_req.arm = True
        self.call(self.arm_cli, arm_req)
        time.sleep(0.5)

        # TAKEOFF
        to_req = Takeoff.Request()
        to_req.height = self.height
        to_req.duration.sec = self.to_dur
        to_req.duration.nanosec = 0
        self.call(self.to_cli, to_req)
        time.sleep(3)

        # Square corners (relative to origin frame used by your system)
        s = self.side
        corners = [(s, 0.0), (s, s), (0.0, s), (0.0, 0.0)]

        for x, y in corners:
            g = GoTo.Request()
            g.goal.x = float(x)
            g.goal.y = float(y)
            g.goal.z = float(self.height)
            g.duration.sec = self.goto_dur
            g.duration.nanosec = 0
            self.call(self.goto_cli, g)
            time.sleep(self.goto_dur)

        # LAND
        land_req = Land.Request()
        land_req.height = 0.0
        land_req.duration.sec = self.land_dur
        land_req.duration.nanosec = 0
        self.call(self.land_cli, land_req)
        time.sleep(3)

        # DISARM
        disarm_req = Arm.Request()
        disarm_req.arm = False
        self.call(self.arm_cli, disarm_req)

        self.get_logger().info("Square flight completed!")

def main():
    rclpy.init()
    node = SquareFlight()
    node.run()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
