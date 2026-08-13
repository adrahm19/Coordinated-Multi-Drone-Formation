#!/usr/bin/env python3
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String

from crazyflie_interfaces.srv import Arm, Takeoff, Land, GoTo


Vec3 = Tuple[float, float, float]


def cf_sort_key(name: str) -> int:
    # "cf10" -> 10
    try:
        return int(name.replace("cf", ""))
    except Exception:
        return 9999


def lerp(a: float, b: float, alpha: float) -> float:
    return a + (b - a) * alpha


def lerp3(p: Vec3, q: Vec3, alpha: float) -> Vec3:
    return (lerp(p[0], q[0], alpha), lerp(p[1], q[1], alpha), lerp(p[2], q[2], alpha))


@dataclass
class Transition:
    start_time: float
    duration: float
    start_pos: Dict[str, Vec3]
    target_pos: Dict[str, Vec3]
    # drones that are being controlled during transition
    drones: List[str]


class Formation:
    name: str = "base"
    min_drones: int = 1

    def compute_targets(self, drones: List[str], anchor: Vec3, z: float, t: float) -> Dict[str, Vec3]:
        raise NotImplementedError


class SquareFormation(Formation):
    name = "square"
    min_drones = 4

    def __init__(self, side: float):
        self.side = side  # must satisfy spacing requirement

    def compute_targets(self, drones: List[str], anchor: Vec3, z: float, t: float) -> Dict[str, Vec3]:
        # Uses first 4 drones only for square corners.
        # Extra drones (if any) will be placed on an outer ring for safety.
        ax, ay, _ = anchor
        half = self.side / 2.0
        corners = [
            (ax - half, ay - half, z),
            (ax + half, ay - half, z),
            (ax + half, ay + half, z),
            (ax - half, ay + half, z),
        ]

        targets: Dict[str, Vec3] = {}

        use4 = drones[:4]
        for i, name in enumerate(use4):
            targets[name] = corners[i]

        # Put extras on a circle outside the square (staging-ish)
        extras = drones[4:]
        if extras:
            # radius larger than half-diagonal of square
            r = (math.sqrt(2) * half) + 0.5
            for k, name in enumerate(extras):
                ang = 2 * math.pi * k / len(extras)
                targets[name] = (ax + r * math.cos(ang), ay + r * math.sin(ang), z)

        return targets


class CircleFormation(Formation):
    name = "circle"
    min_drones = 3

    def __init__(self, min_distance: float, radius: Optional[float] = None):
        self.min_distance = min_distance
        self.radius = radius  # if None, auto-compute per N

    def _radius_for_n(self, n: int) -> float:
        # chord length = 2R sin(pi/n) >= min_distance
        # => R >= min_distance / (2 sin(pi/n))
        if n < 3:
            return 0.5
        return self.min_distance / (2.0 * math.sin(math.pi / n))

    def compute_targets(self, drones: List[str], anchor: Vec3, z: float, t: float) -> Dict[str, Vec3]:
        ax, ay, _ = anchor
        n = len(drones)
        R = self.radius if self.radius is not None else self._radius_for_n(n)

        # small extra margin for safety
        R += 0.10

        targets: Dict[str, Vec3] = {}
        for i, name in enumerate(drones):
            ang = 2 * math.pi * i / n
            targets[name] = (ax + R * math.cos(ang), ay + R * math.sin(ang), z)
        return targets


class DualCircleFormation(Formation):
    name = "dual_circle"
    min_drones = 6

    def __init__(self, min_distance: float):
        self.min_distance = min_distance

    def compute_targets(self, drones: List[str], anchor: Vec3, z: float, t: float) -> Dict[str, Vec3]:
        ax, ay, _ = anchor

        # Split into two rings: inner + outer
        # If 7 drones -> 3 inner, 4 outer (or 4/3). We'll do inner=floor(n/2)
        n = len(drones)
        n_inner = max(3, n // 2)
        n_outer = n - n_inner
        inner = drones[:n_inner]
        outer = drones[n_inner:]

        def radius_for_n(nr: int) -> float:
            if nr < 3:
                return 0.6
            return self.min_distance / (2.0 * math.sin(math.pi / nr)) + 0.10

        R1 = radius_for_n(len(inner))
        R2 = radius_for_n(len(outer)) + 0.35  # keep rings separated

        targets: Dict[str, Vec3] = {}
        for i, name in enumerate(inner):
            ang = 2 * math.pi * i / len(inner)
            targets[name] = (ax + R1 * math.cos(ang), ay + R1 * math.sin(ang), z)

        for i, name in enumerate(outer):
            ang = 2 * math.pi * i / len(outer)
            # offset phase so they don't line up with inner
            ang += math.pi / len(outer)
            targets[name] = (ax + R2 * math.cos(ang), ay + R2 * math.sin(ang), z)

        return targets


class FormationManager(Node):
    def __init__(self):
        super().__init__("formation_manager")

        # ---- your drones ----
        self.all_cfs = ["cf10", "cf11", "cf12", "cf13", "cf14", "cf15", "cf16"]

        # ---- safety / behavior ----
        self.min_distance = 0.35
        self.height = 0.40
        self.pose_timeout_s = 0.8
        self.control_hz = 10.0

        # transition + joining
        self.transition_duration = 4.0
        self.join_staging_radius_extra = 0.6  # beyond circle radius
        self.join_takeoff_duration = 3

        # ---- pose tracking ----
        self.last_pose_time: Dict[str, Optional[float]] = {n: None for n in self.all_cfs}
        self.last_pose: Dict[str, Optional[Vec3]] = {n: None for n in self.all_cfs}

        for name in self.all_cfs:
            self.create_subscription(PoseStamped, f"/{name}/pose",
                                     lambda msg, n=name: self._on_pose(n, msg), 10)

        # ---- command interface ----
        self.cmd_sub = self.create_subscription(String, "/formation_cmd", self._on_cmd, 10)

        # ---- crazyflie service clients ----
        self.arm_cli = {n: self.create_client(Arm, f"/{n}/arm") for n in self.all_cfs}
        self.to_cli = {n: self.create_client(Takeoff, f"/{n}/takeoff") for n in self.all_cfs}
        self.land_cli = {n: self.create_client(Land, f"/{n}/land") for n in self.all_cfs}
        self.goto_cli = {n: self.create_client(GoTo, f"/{n}/go_to") for n in self.all_cfs}

        # ---- formations ----
        # Square side must keep neighbors >= 0.35, so side >= 0.35 is OK; use bigger for safety.
        self.square = SquareFormation(side=0.70)
        self.circle = CircleFormation(min_distance=self.min_distance)
        self.dual_circle = DualCircleFormation(min_distance=self.min_distance)

        self.active_formation: Formation = self.square
        self.active_drones: List[str] = []
        self.flying: Dict[str, bool] = {n: False for n in self.all_cfs}

        self.transition: Optional[Transition] = None

        self.timer = self.create_timer(1.0 / self.control_hz, self._tick)

        self.get_logger().info("FormationManager running. Publish to /formation_cmd: square | circle | dual_circle")

    def _on_pose(self, name: str, msg: PoseStamped):
        now = self.get_clock().now().nanoseconds / 1e9
        self.last_pose_time[name] = now
        p = msg.pose.position
        self.last_pose[name] = (float(p.x), float(p.y), float(p.z))

    def _available(self) -> List[str]:
        now = self.get_clock().now().nanoseconds / 1e9
        avail = []
        for n in self.all_cfs:
            t = self.last_pose_time[n]
            if t is not None and (now - t) <= self.pose_timeout_s and self.last_pose[n] is not None:
                avail.append(n)
        return sorted(avail, key=cf_sort_key)

    def _anchor_from(self, drones: List[str]) -> Vec3:
        # Use centroid of current positions as anchor
        xs, ys = [], []
        for n in drones:
            p = self.last_pose[n]
            if p is None:
                continue
            xs.append(p[0])
            ys.append(p[1])
        if not xs:
            return (0.0, 0.0, self.height)
        return (sum(xs) / len(xs), sum(ys) / len(ys), self.height)

    def _on_cmd(self, msg: String):
        cmd = msg.data.strip().lower()
        if cmd in ("square", "circle", "dual_circle"):
            self._switch_formation(cmd)
        else:
            self.get_logger().warn(f"Unknown cmd '{cmd}'. Use square|circle|dual_circle")

    def _switch_formation(self, name: str):
        if name == "square":
            new_form = self.square
        elif name == "circle":
            new_form = self.circle
        else:
            new_form = self.dual_circle

        # Decide which drones to use for the NEW formation:
        avail = self._available()
        if len(avail) < new_form.min_drones:
            self.get_logger().warn(f"Not enough drones available for {new_form.name}: "
                                   f"{len(avail)} available, need {new_form.min_drones}")
            return

        # For square: use exactly 4 unless you want extras; here we allow extras but they go outside.
        # For dual_circle: allow up to 7.
        new_active = avail[:]  # use all available for circle/dual_circle
        if new_form.name == "square":
            new_active = avail[:4]  # keep square strict for nicer behavior

        # Start takeoff/staging for drones that are newly joining (available but not flying)
        joining = [d for d in new_active if not self.flying[d]]
        for d in joining:
            self._arm_and_takeoff(d, self.height)

        # Build transition: map current->target for drones that will be controlled
        # If a drone is joining and not yet at height, it will still be guided gradually (safe due to staging)
        start_pos = {}
        for d in new_active:
            p = self.last_pose[d]
            if p is None:
                # fallback
                start_pos[d] = (0.0, 0.0, self.height)
            else:
                start_pos[d] = (p[0], p[1], self.height)

        anchor = self._anchor_from(new_active)
        target_pos = new_form.compute_targets(new_active, anchor, self.height, t=0.0)

        self.active_formation = new_form
        self.active_drones = new_active
        self.transition = Transition(
            start_time=self.get_clock().now().nanoseconds / 1e9,
            duration=self.transition_duration,
            start_pos=start_pos,
            target_pos=target_pos,
            drones=new_active
        )

        self.get_logger().info(f"Switching to {new_form.name} with drones: {new_active} (joining: {joining})")

    def _arm_and_takeoff(self, name: str, height: float):
        self.flying[name] = True

        # Arm (field is "arm" on your system)
        if self.arm_cli[name].service_is_ready():
            req = Arm.Request()
            req.arm = True
            self.arm_cli[name].call_async(req)

        # Takeoff
        if self.to_cli[name].service_is_ready():
            req = Takeoff.Request()
            req.height = float(height)
            req.duration.sec = int(self.join_takeoff_duration)
            req.duration.nanosec = 0
            req.group_mask = 0
            self.to_cli[name].call_async(req)

    def _send_goto(self, name: str, pos: Vec3, duration_s: float):
        if not self.goto_cli[name].service_is_ready():
            return
        req = GoTo.Request()
        req.goal.x = float(pos[0])
        req.goal.y = float(pos[1])
        req.goal.z = float(pos[2])
        req.yaw = 0.0
        req.duration.sec = int(duration_s)
        req.duration.nanosec = int((duration_s - int(duration_s)) * 1e9)
        req.relative = False
        req.group_mask = 0
        self.goto_cli[name].call_async(req)

    def _tick(self):
        avail = self._available()

        # If we haven't selected drones yet, auto-start square once at least 4 are available
        if not self.active_drones:
            if len(avail) >= self.square.min_drones:
                # autostart square
                self._switch_formation("square")
            return

        # Remove drones that disappeared (pose timeout)
        still_here = [d for d in self.active_drones if d in avail]
        if len(still_here) < self.active_formation.min_drones:
            self.get_logger().warn("Too few drones alive for current formation. Holding position / not updating.")
            self.active_drones = still_here
            return
        self.active_drones = still_here

        now = self.get_clock().now().nanoseconds / 1e9
        anchor = self._anchor_from(self.active_drones)

        # During transition: interpolate start->target
        if self.transition is not None:
            tr = self.transition
            alpha = (now - tr.start_time) / tr.duration
            if alpha >= 1.0:
                self.transition = None
            else:
                alpha = max(0.0, min(1.0, alpha))
                for d in tr.drones:
                    p0 = tr.start_pos[d]
                    p1 = tr.target_pos[d]
                    p = lerp3(p0, p1, alpha)
                    self._send_goto(d, p, duration_s=0.2)
                return

        # Hold formation: compute targets each tick
        targets = self.active_formation.compute_targets(self.active_drones, anchor, self.height, t=now)

        for d in self.active_drones:
            self._send_goto(d, targets[d], duration_s=0.2)


def main():
    rclpy.init()
    node = FormationManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()