"""Navigation that takes doors straight on (the ROS side of rd_nav/door_pass.py).

    navigate(goal)   plan the route; while a narrow opening lies on it: Nav2 to a metre before the door, the door
                     pass through it on what the lidars see, plan again from the far side; then Nav2 to the goal

It lives inside the landmark server's node (one process, one TF listener) and is what a landmark Go and a goal
clicked on the map both use. Whatever goes wrong at a door (its jambs are not seen, something stands in it, it will
not line up) hands the door back to Nav2, which then does what it did before there was a door pass.

Velocities go out on the navigation's own topic, through the velocity mux, the arm guard and the collision monitor.
The scans are listened to only while a door is being taken.
"""
from __future__ import annotations

import math
import time

import numpy as np
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import TransformException

from .door_pass import Door, DoorPass, PassParams, blend, find_doors, jambs_in_view, measure_door, run_up_for, side_room


def _mat(t) -> np.ndarray:
    """3x3 planar transform of a TransformStamped (the robot and the lidars stand on a flat floor)."""
    q, p = t.transform.rotation, t.transform.translation
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    # a lidar mounted upside down has its scan turned over before it is published (rd_perception), so yaw is all there is
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, p.x], [s, c, p.y], [0.0, 0.0, 1.0]])


def _xy_yaw(m: np.ndarray) -> tuple:
    return float(m[0, 2]), float(m[1, 2]), math.atan2(m[1, 0], m[0, 0])


class DoorNavigator:
    def __init__(self, node, tf_buffer, nav_client: ActionClient, cmd_pub, cb_group, map_frame: str, base_frame: str):
        self.node, self.tf, self.nav, self.map_frame, self.base_frame = node, tf_buffer, nav_client, map_frame, base_frame
        self.cmd_pub = cmd_pub                     # the navigation's own velocity topic
        dp = node.declare_parameter
        dp("door_pass", True)                      # false: every goal goes to Nav2 as it is
        dp("door_max_opening", 0.85)               # m, as the MAP has it (a map's walls are fat: a real door is 10 to 20 cm
                                                   # wider). A metre-wide opening is Nav2's: it has room there.
        dp("door_run_up", 1.9)                     # m before the door where the robot starts lining up
        dp("door_speed", 0.12)                     # m/s through it
        dp("door_timeout_sec", 180.0)              # three line-ups at a tenth of a metre a second take their time
        dp("door_blind_ahead", 0.63)               # m ahead of the robot's centre: nearer than this a jamb is cut off by the
                                                   # scan filters' box around the robot (0.55 m) and is not measured
        dp("odom_frame", "odom")
        dp("door_scans", ["/rp_s1_lidar/scan_filtered", "/rp_s2e_lidar/scan_filtered"])
        dp("footprint", "")                        # "[[x, y], ...]" in the base frame; empty = robot.yaml base.footprint
        self.odom_frame = str(node.get_parameter("odom_frame").value)
        self.params = PassParams(run_up=float(node.get_parameter("door_run_up").value), v=float(node.get_parameter("door_speed").value))
        try:
            import json
            text = str(node.get_parameter("footprint").value)
            if text:
                fp = np.array(json.loads(text), dtype=float)
            else:
                from rd_bringup import config
                fp = np.array(config.get("base.footprint"), dtype=float)
            self.params.half_width, self.params.front, self.params.tail = float(np.abs(fp[:, 1]).max()), float(fp[:, 0].max()), float(-fp[:, 0].min())
        except Exception as e:  # noqa: BLE001  (the defaults are this robot's)
            node.get_logger().warn(f"door pass: footprint not read ({e}); using {self.params.half_width} / {self.params.front} / {self.params.tail}")
        self.planner = ActionClient(node, ComputePathToPose, "compute_path_to_pose", callback_group=cb_group)
        self.walls = np.zeros((0, 2))
        self.cell = 0.05
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(OccupancyGrid, "/map", self._on_map, latched, callback_group=cb_group)
        self._want, self._raw = False, {}
        for topic in node.get_parameter("door_scans").value:
            node.create_subscription(LaserScan, topic, (lambda t: lambda raw: self._on_scan(t, raw))(topic), qos_profile_sensor_data,
                                     callback_group=cb_group, raw=True)
        self.last = ""                             # what the last door pass did, for the log and the console

    # ---- inputs
    def _on_map(self, m: OccupancyGrid):
        a = np.asarray(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        r, c = np.nonzero(a >= 65)
        self.cell = float(m.info.resolution)
        self.walls = np.c_[m.info.origin.position.x + (c + 0.5) * self.cell, m.info.origin.position.y + (r + 0.5) * self.cell]

    def _on_scan(self, topic, raw):
        if self._want:
            self._raw[topic] = bytes(raw)

    def enabled(self) -> bool:
        return bool(self.node.get_parameter("door_pass").value)

    def _tf(self, target: str, source: str, stamp=None):
        for when in ((stamp, Time()) if stamp is not None else (Time(),)):
            try:
                return _mat(self.tf.lookup_transform(target, source, when))
            except TransformException:
                continue
        return None

    def _points(self) -> np.ndarray | None:
        """What the lidars see now, as points in the odometry frame."""
        out = []
        for raw in list(self._raw.values()):
            m = deserialize_message(raw, LaserScan)
            t = self._tf(self.odom_frame, m.header.frame_id, Time.from_msg(m.header.stamp))
            if t is None:
                continue
            r = np.asarray(m.ranges, dtype=float)
            a = m.angle_min + np.arange(len(r)) * m.angle_increment
            ok = np.isfinite(r) & (r > max(0.05, m.range_min)) & (r < 6.0)
            p = np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok]), np.ones(int(ok.sum()))]
            out.append((p @ t.T)[:, :2])
        return np.vstack(out) if out else None

    def _drive(self, v: float, w: float):
        m = TwistStamped()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.header.frame_id = self.base_frame
        m.twist.linear.x, m.twist.angular.z = float(v), float(w)
        self.cmd_pub.publish(m)

    # ---- Nav2
    def _pose_msg(self, x: float, y: float, yaw: float) -> PoseStamped:
        p = PoseStamped()
        p.header.frame_id = self.map_frame
        p.header.stamp = self.node.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        return p

    def nav_to(self, pose: PoseStamped, cancelled, feedback=None) -> tuple:
        """One Nav2 goal, waited for. (status, error code): status is a GoalStatus value, or None when Nav2 refused it."""
        send = self.nav.send_goal_async(NavigateToPose.Goal(pose=pose), feedback_callback=(lambda fb: feedback(fb.feedback)) if feedback else None)
        while not send.done():
            time.sleep(0.05)
        handle = send.result()
        if not handle.accepted:
            return None, 0
        done = handle.get_result_async()
        while not done.done():
            if cancelled():
                cancel = handle.cancel_goal_async()
                while not cancel.done():
                    time.sleep(0.05)
                while not done.done():
                    time.sleep(0.05)
                return GoalStatus.STATUS_CANCELED, 0
            time.sleep(0.1)
        return done.result().status, int(getattr(done.result().result, "error_code", 0))

    def plan(self, goal: PoseStamped) -> np.ndarray | None:
        """The route Nav2's planner would take from where the robot is, as (N, 2) map points; None when it has none."""
        if not self.planner.wait_for_server(timeout_sec=1.0):
            return None
        send = self.planner.send_goal_async(ComputePathToPose.Goal(goal=goal, planner_id="GridBased", use_start=False))
        end = time.monotonic() + 8.0
        while not send.done() and time.monotonic() < end:
            time.sleep(0.02)
        if not send.done() or not send.result().accepted:
            return None
        done = send.result().get_result_async()
        while not done.done() and time.monotonic() < end:
            time.sleep(0.02)
        if not done.done() or done.result().status != GoalStatus.STATUS_SUCCEEDED:
            return None
        poses = done.result().result.path.poses
        return np.array([[p.pose.position.x, p.pose.position.y] for p in poses]) if len(poses) >= 2 else None

    # ---- the door
    def door_ahead(self, path: np.ndarray) -> Door | None:
        """The first narrow opening the route goes through that is worth a pass: ahead of the robot, and with the route
        going on beyond it for at least the robot's own length (a goal just inside a door is Nav2's)."""
        if path is None or not len(self.walls):
            return None
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        for door in find_doors(path, self.walls, max_opening=float(self.node.get_parameter("door_max_opening").value), cell=self.cell):
            if door.along - door.enter >= 0.5 and length - door.along >= DoorPass(self.params).end(door):
                return door
        return None

    def take(self, door_map: Door, cancelled, run_up: float | None = None) -> tuple:
        """Through one door (given in the map frame), lining up `run_up` before it. (went through, what happened)."""
        t = self._tf(self.odom_frame, self.map_frame)
        if t is None:
            return False, "no transform from the map to the odometry frame"
        mid = t @ np.array([door_map.mid[0], door_map.mid[1], 1.0])
        door = Door(mid=mid[:2], axis=t[:2, :2] @ door_map.axis, width=door_map.width, enter=door_map.enter, leave=door_map.leave)
        self._raw, self._want = {}, True
        try:
            log = self.node.get_logger()
            blind = float(self.node.get_parameter("door_blind_ahead").value)
            end = time.monotonic() + 3.0                     # the first look, standing: the door as the lidars have it
            first, b = None, None
            while first is None and time.monotonic() < end and not cancelled():
                time.sleep(0.15)
                b = self._tf(self.odom_frame, self.base_frame)
                pts = self._points()
                if b is not None and pts is not None and jambs_in_view(door, _xy_yaw(b), blind):
                    first = measure_door(pts, door)
            if first is None:
                return False, "the door's jambs are not seen from here"
            log.info(f"door pass: the lidars see an opening {first.width * 100:.0f} cm wide, its middle {np.linalg.norm(first.mid - door.mid) * 100:.0f} cm "
                     f"from the map's ({first.seen[0]}+{first.seen[1]} returns, " + ("squared on the wall" if first.squared else "direction from the jamb corners or the route")
                     + (", SOMETHING IN IT" if first.blocked else "") + ")")
            door = first
            dp = DoorPass(PassParams(**{**self.params.__dict__, "run_up": float(run_up or self.params.run_up)}))
            stop_at = time.monotonic() + float(self.node.get_parameter("door_timeout_sec").value)
            tick, moved_at, at, room, phase, looks = 0, time.monotonic(), None, (1.0, 1.0), "", 0
            while dp.phase not in ("done", "failed"):
                if cancelled():
                    return False, "cancelled"
                b = self._tf(self.odom_frame, self.base_frame)
                if b is None:
                    return False, "the robot's pose was lost"
                pose = _xy_yaw(b)
                s, e = door.coords(pose[:2])
                th = math.atan2(math.sin(pose[2] - math.atan2(door.axis[1], door.axis[0])), math.cos(pose[2] - math.atan2(door.axis[1], door.axis[0])))
                if time.monotonic() > stop_at:
                    return False, (f"timed out while in '{dp.phase}' (try {dp.tries + 1}): {-s:.2f} m before the door line, {e * 100:+.0f} cm and "
                                   f"{math.degrees(th):+.1f} deg off its axis, room beside {room[0] * 100:.0f} / {room[1] * 100:.0f} cm")
                if tick % 2 == 0:
                    pts = self._points()
                    if pts is not None:                      # the room beside the robot, in its own frame
                        c, sn = math.cos(pose[2]), math.sin(pose[2])
                        rel = pts - pose[:2]
                        room = side_room(np.c_[rel @ np.array([c, sn]), rel @ np.array([-sn, c])], self.params.half_width, self.params.front, self.params.tail)
                        if jambs_in_view(door, pose, blind):  # while the lidars see all of both jambs: the door as it is now
                            seen = measure_door(pts, door)
                            if seen is not None:
                                door, looks = blend(door, seen), looks + 1
                v, w = dp.step(pose, door, room)
                if dp.phase != phase:                        # each step of the pass, for whoever reads the log afterwards
                    phase = dp.phase
                    log.info(f"door pass: {phase}" + (f" (try {dp.tries + 1})" if phase in ("line", "back") else "") + f": {-s:.2f} m before the door line, "
                             f"{e * 100:+.0f} cm and {math.degrees(th):+.1f} deg off its axis; door {door.width * 100:.0f} cm, seen {looks} times; "
                             f"room beside {room[0] * 100:.0f} / {room[1] * 100:.0f} cm" + (f"; {dp.note}" if dp.note else ""))
                self._drive(v, w)
                if at is None or math.hypot(pose[0] - at[0], pose[1] - at[1]) > 0.01 or abs(pose[2] - at[2]) > 0.02 or (v == 0.0 and w == 0.0):
                    at, moved_at = pose, time.monotonic()
                elif time.monotonic() - moved_at > 6.0:      # told to move and standing: the stop zone, the arm guard, a hand on the pad
                    return False, f"the base would not move while in '{dp.phase}', {-s:.2f} m before the door line (something in the stop zone?)"
                tick += 1
                time.sleep(0.05)
            return dp.phase == "done", f"door {door.width * 100:.0f} cm wide: {dp.note}"
        finally:
            self._want = False
            for _ in range(3):
                self._drive(0.0, 0.0)
                time.sleep(0.03)

    # ---- a goal
    def navigate(self, goal: PoseStamped, cancelled, feedback=None, say=None) -> tuple:
        """Nav2 to `goal`, the doors on the way taken by the door pass. (GoalStatus or None, Nav2's error code).
        `say(text)` is told what is going on ("to the door", "through the door")."""
        log = self.node.get_logger()
        # the run-up and the speed as they are set now (the Backdoor page changes them on the running node)
        self.params.run_up = float(self.node.get_parameter("door_run_up").value)
        self.params.v = float(self.node.get_parameter("door_speed").value)
        for _ in range(6):                                   # more doors than that on one route is a route gone wrong
            if not self.enabled() or cancelled():
                break
            door = self.door_ahead(self.plan(goal))
            if door is None:
                break
            run_up = run_up_for(door, self.walls, self.params)
            yaw = math.atan2(door.axis[1], door.axis[0])
            here = self._tf(self.map_frame, self.base_frame)
            start = door.mid - door.axis * run_up
            near = here is not None and math.hypot(here[0, 2] - start[0], here[1, 2] - start[1]) < 0.35 \
                and abs(math.atan2(math.sin(_xy_yaw(here)[2] - yaw), math.cos(_xy_yaw(here)[2] - yaw))) < 0.6
            log.info(f"a door {door.width * 100:.0f} cm wide in the map, {door.along:.1f} m down the route"
                     + (f" (narrow for {door.enter:.1f} m before it)" if door.enter > 0.3 else "") + f": lining up {run_up:.2f} m before it")
            if not near:
                if say:
                    say("to the door")
                status, code = self.nav_to(self._pose_msg(start[0], start[1], yaw), cancelled, feedback)
                if status == GoalStatus.STATUS_CANCELED:
                    return status, code
                if status != GoalStatus.STATUS_SUCCEEDED:
                    self.last = "Nav2 did not reach the run-up before the door"
                    log.info(f"door pass: {self.last}; the door is left to Nav2")
                    break
            if say:
                say("through the door")
            went, note = self.take(door, cancelled, run_up)
            self.last = note
            log.info(f"door pass: {note}" + ("" if went else "; the door is left to Nav2"))
            if cancelled():
                return GoalStatus.STATUS_CANCELED, 0
            if not went:
                break
        if cancelled():
            return GoalStatus.STATUS_CANCELED, 0
        if say:
            say("following")
        return self.nav_to(goal, cancelled, feedback)

