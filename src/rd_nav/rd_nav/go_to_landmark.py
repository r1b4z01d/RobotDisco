"""GoToLandmark action server: a landmark name -> Nav2 NavigateToPose -> result.
The same node serves `navigate_with_doors` (nav2_msgs/NavigateToPose): a plain pose goal, as the console's map sends.
Both go through rd_nav/door_navigator.py, which takes the narrow openings on the route straight on.

    ros2 run rd_nav go_to_landmark
    ros2 action send_goal /go_to_landmark rd_interfaces/action/GoToLandmark "{landmark: dining-room}" --feedback

One goal at a time (a second goal while one runs is rejected, as the interfaces README says). `map` in the
goal must be the active map or empty. `relocalize_first` calls the tag corrector's relocalize_now service
and waits for AMCL to settle before planning. Cancel cancels the Nav2 goal.
"""
from __future__ import annotations
from rd_bringup.process import exit_with_parent

import collections
import json
import math
import threading
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from rd_interfaces.action import GoToLandmark
from rd_nav import taught_view
from rd_nav.door_navigator import DoorNavigator
from rd_nav.landmarks import LandmarkStore
from rd_nav.maps_store import MapsStore


def _quat_z(yaw: float):
    return math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class GoToLandmarkServer(Node):
    def __init__(self):
        super().__init__("go_to_landmark")
        self.declare_parameter("landmarks_dir", "")
        self.declare_parameter("maps_dir", "")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_footprint")
        self.declare_parameter("relocalize_service", "/tag_corrector/relocalize_now")
        self.declare_parameter("relocalize_settle_sec", 2.0)
        self.declare_parameter("require_localized", True)   # refuse when map->base is not available
        # The last few centimetres (rd_nav/final_approach.py): Nav2 stops inside its tolerance (0.25 m, 0.5 rad); the
        # final approach then turns, drives and aligns onto the landmark itself, to 3 cm. Off since 2026-11-30 at Bryan's
        # word: it was added (2026-11-15) while navigation was struggling, and a Go now ends where Nav2 says "arrived".
        # `final_approach: true` on this node brings it back.
        self.declare_parameter("final_approach", False)
        # The heading alone: Nav2 calls a goal reached with the robot up to 0.5 rad (29 degrees) off the landmark's
        # heading (its goal checker's tolerance, wide so that waypoints on the way are not fussed over), and that is how
        # it stood at the Left Bookshelf, "way too angled" (2026-12-02). So at a landmark the robot turns on the spot to
        # the heading the landmark was saved with, to final_yaw_tol. It does not move from where Nav2 left it.
        self.declare_parameter("final_align", True)
        # ... and then the creep: Nav2 calls the landmark reached anywhere within 0.25 m of it, so where the robot stops
        # depends on the side it came from (11, 17, 24, 31 cm off at Right of Couch on 2026-12-02; coming from the Left
        # Bookshelf it stopped short, "not far enough from the wall"). Once squared up it drives straight ahead until
        # the landmark is abeam. Forwards only, at Bryan's word (2026-12-02): past the line it stays where it is. It
        # is the heading-only finish's second half, so it needs final_align.
        self.declare_parameter("final_creep", True)
        self.declare_parameter("final_creep_max", 0.35)      # m
        # The taught view (rd_nav/taught_view.py): the map pose all of the above goes by is AMCL's, good to several
        # centimetres, and the bookshelf picks ended "too close" with it (2026-12-02). A landmark that has a view (the
        # back lidar's scan from the right spot, saved when the landmark is captured or recaptured) is finished by the
        # view: the scan now, laid over the view, says how far ahead of the taught spot the robot stands, and that is
        # what the squaring up and the creep go by. Odometry carries it between two looks.
        self.declare_parameter("final_view", True)
        # Past the line the creep backs onto it, as far as the back lidar shows free behind the robot (the collision
        # monitor does not watch there). Without a fresh scan from the back lidar it does not back up at all.
        self.declare_parameter("final_reverse", True)
        self.declare_parameter("final_reverse_max", 0.30)    # m
        self.declare_parameter("final_reverse_clear", 0.15)  # m to stay free behind the rear edge
        self.declare_parameter("view_cloud_topic", "/rp_s2e_lidar/points_filtered")   # the back lidar, as the costmaps read it
        self.declare_parameter("final_pos_tol", 0.03)        # m
        self.declare_parameter("final_yaw_tol", 0.025)       # rad
        self.declare_parameter("final_max_start", 0.6)       # m: further off than this, Nav2 did not really arrive: left alone
        self.declare_parameter("final_timeout_sec", 40.0)
        self.declare_parameter("cmd_vel_topic", "/cmd_vel_nav")   # the navigation's input of the twist mux (TwistStamped)
        self.cmd_pub = self.create_publisher(TwistStamped, self.get_parameter("cmd_vel_topic").value, 10)
        self.landmarks = LandmarkStore(self.get_parameter("landmarks_dir").value or None)
        self.maps = MapsStore(self.get_parameter("maps_dir").value or None)
        self.map_frame = self.get_parameter("map_frame").value
        self.base_frame = self.get_parameter("base_frame").value
        self.cb = ReentrantCallbackGroup()
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self._scans = collections.deque(maxlen=16)    # (monotonic time, (N, 2) points in the base frame): the back lidar's last scans
        self._lidar_tf = None                         # (frame, rotation, translation) of the lidar on the base
        self.create_subscription(PointCloud2, self.get_parameter("view_cloud_topic").value, self._on_cloud,
                                 qos_profile_sensor_data, callback_group=self.cb)
        # a landmark's view is taught on request (the manager asks when a landmark is captured or recaptured)
        self.view_pub = self.create_publisher(String, "/landmarks/view_taught", 5)
        self.create_subscription(String, "/landmarks/teach_view", self._on_teach, 5, callback_group=self.cb)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose", callback_group=self.cb)
        self.doors = DoorNavigator(self, self.tf, self.nav, self.cmd_pub, self.cb, self.map_frame, self.base_frame)
        self.odom_frame = self.get_parameter("odom_frame").value     # the door navigator's parameter: the moves between two looks run on odometry
        self.reloc = self.create_client(Trigger, self.get_parameter("relocalize_service").value, callback_group=self.cb)
        # the arm rides over the base: before a drive it goes to its travel pose (rd_base/arm_guard.py locks the base
        # while it is outside the footprint; without a guard, as in the rig, there is nothing to stow)
        self.stow = self.create_client(Trigger, "/arm/go_travel", callback_group=self.cb)
        self._arm = (None, 0.0)
        self.create_subscription(String, "/arm/footprint_state", self._on_arm, 5, callback_group=self.cb)
        self._lock = threading.Lock()
        self._active = None          # the running goal handle
        self._nav_handle = None
        self.server = ActionServer(
            self, GoToLandmark, "go_to_landmark", execute_callback=self.execute,
            goal_callback=self.on_goal, cancel_callback=self.on_cancel, callback_group=self.cb)
        self.pose_server = ActionServer(
            self, NavigateToPose, "navigate_with_doors", execute_callback=self.execute_pose,
            goal_callback=self.on_goal, cancel_callback=self.on_cancel, callback_group=self.cb)
        self.get_logger().info(f"{len(self.landmarks.load())} landmarks from {self.landmarks.file}; "
                               f"active map {self.maps.active()}; door pass {'on' if self.doors.enabled() else 'off'}")

    # ---- the arm over the footprint
    def _on_arm(self, m: String):
        try:
            self._arm = (json.loads(m.data), time.monotonic())
        except ValueError:
            pass

    def _arm_state(self):
        state, t = self._arm
        return state if state is not None and time.monotonic() - t < 2.0 else None

    def stow_arm(self, handle, feedback) -> tuple[bool, str]:
        """The arm to its travel pose when it is outside the footprint. (True, "") when there is nothing to do."""
        st = self._arm_state()
        if st is None or not st.get("locked", st.get("outside")):
            return True, ""
        if not st.get("known", True):
            return False, st.get("note") or "the arm's position is not known"
        if feedback is not None:
            feedback.nav_state = "stowing the arm"
            handle.publish_feedback(feedback)
        self.get_logger().info(f"the {st.get('part', 'arm')} is {100 * float(st.get('by_m', 0.0)):.0f} cm outside the footprint: to the travel pose first")
        if not self.stow.wait_for_service(timeout_sec=3.0):
            return False, "no /arm/go_travel service (is the arm unit running?)"
        res = self.stow.call(Trigger.Request())
        if not res.success:
            return False, res.message
        end = time.monotonic() + 4.0
        while time.monotonic() < end:
            st = self._arm_state()
            if st is not None and not st.get("locked", st.get("outside")):
                return True, "stowed"
            time.sleep(0.1)
        return False, "the travel pose did not bring the arm inside the footprint"

    # ---- goal gating
    def on_goal(self, goal: GoToLandmark.Goal):
        with self._lock:
            if self._active is not None:
                self.get_logger().warn(f"rejecting '{getattr(goal, 'landmark', 'a pose goal')}': a goal is already running")
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def on_cancel(self, _handle):
        return CancelResponse.ACCEPT

    def localized(self) -> bool:
        try:
            self.tf.lookup_transform(self.map_frame, self.base_frame, rclpy.time.Time())
            return True
        except TransformException:
            return False

    def current_pose(self):
        t = self.tf.lookup_transform(self.map_frame, self.base_frame, rclpy.time.Time())
        p = PoseStamped()
        p.header.frame_id = self.map_frame
        p.header.stamp = self.get_clock().now().to_msg()
        p.pose.position.x = t.transform.translation.x
        p.pose.position.y = t.transform.translation.y
        p.pose.orientation = t.transform.rotation
        return p

    def _xy_yaw(self, frame: str | None = None):
        """(x, y, yaw) of the base in the map (or in `frame`), None when the transform is not there."""
        try:
            t = self.tf.lookup_transform(frame or self.map_frame, self.base_frame, rclpy.time.Time())
        except TransformException:
            return None
        q = t.transform.rotation
        return (t.transform.translation.x, t.transform.translation.y,
                math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))

    def _drive(self, v: float, w: float) -> None:
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.base_frame
        m.twist.linear.x, m.twist.angular.z = float(v), float(w)
        self.cmd_pub.publish(m)

    # ---- the back lidar: the taught view, and the room behind
    def _on_cloud(self, m: PointCloud2):
        if self._lidar_tf is None or self._lidar_tf[0] != m.header.frame_id:
            try:
                t = self.tf.lookup_transform(self.base_frame, m.header.frame_id, rclpy.time.Time()).transform
            except TransformException:
                return
            x, y, z, w = t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w
            rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            self._lidar_tf = (m.header.frame_id, rot, np.array([t.translation.x, t.translation.y, t.translation.z]))
        _, rot, at = self._lidar_tf
        if m.point_step < 12 or not m.data:
            return
        pts = np.frombuffer(bytes(m.data), dtype=np.float32).reshape(-1, m.point_step // 4)[:, :3].astype(np.float64)
        pts = pts[np.isfinite(pts).all(axis=1)]
        self._scans.append((time.monotonic(), (pts @ rot.T + at)[:, :2]))

    def _fresh_scans(self, n: int = 3, timeout: float = 2.0, settle: float = 0.3) -> list:
        """The next `n` scans of the back lidar taken from now on (after `settle`, for the base to stand)."""
        t0 = time.monotonic() + settle
        end = t0 + timeout
        while time.monotonic() < end:
            got = [pts for t, pts in list(self._scans) if t >= t0]
            if len(got) >= n:
                return got[:n]
            time.sleep(0.03)
        return [pts for t, pts in list(self._scans) if t >= t0]

    def _clear_behind(self) -> float:
        """Metres free behind the rear edge by the back lidar's newest scan; 0 when that is older than half a second."""
        scans = list(self._scans)
        if not scans or time.monotonic() - scans[-1][0] > 0.5:
            return 0.0
        return taught_view.clear_behind(scans[-1][1])

    def _view_fix(self, view: dict):
        """Standing still: ((x, y, yaw) on the map by the taught view, the match), or (None, why not)."""
        scans = self._fresh_scans(3)
        if len(scans) < 2:
            return None, "the back lidar is not sending"
        amcl = self._xy_yaw()
        guess = taught_view.between(view["pose"], amcl) if amcl is not None else (0.0, 0.0, 0.0)
        m = taught_view.match(view["points"], np.concatenate(scans), guess)
        if not m.good:
            return None, f"the scan does not fit the view (fit {m.fit:.2f}, {m.rms * 1000:.0f} mm)"
        if math.hypot(m.x - guess[0], m.y - guess[1]) > 0.3 or abs(math.atan2(math.sin(m.yaw - guess[2]), math.cos(m.yaw - guess[2]))) > 0.35:
            return None, f"the view puts the robot {math.hypot(m.x - guess[0], m.y - guess[1]) * 100:.0f} cm from where the map has it"
        return taught_view.compose(view["pose"], (m.x, m.y, m.yaw)), m

    def teach_view(self, landmark_id: str) -> tuple[bool, str]:
        """Save what the back lidar sees now as the landmark's view. The robot must be standing at the landmark."""
        lm = self.landmarks.get(landmark_id)
        if lm is None:
            return False, "no such landmark"
        o0 = self._xy_yaw(self.odom_frame)
        scans = self._fresh_scans(10, timeout=3.0)
        o1, pose = self._xy_yaw(self.odom_frame), self._xy_yaw()
        if len(scans) < 5:
            return False, "the back lidar is not sending"
        if o0 is None or o1 is None or pose is None:
            return False, "no pose"
        if math.hypot(o1[0] - o0[0], o1[1] - o0[1]) > 0.005 or abs(o1[2] - o0[2]) > 0.005:
            return False, "the robot was moving"
        rel = taught_view.between((float(lm["x"]), float(lm["y"]), float(lm.get("yaw", 0.0))), pose)
        if math.hypot(rel[0], rel[1]) > 0.1 or abs(rel[2]) > 0.1:
            return False, f"the robot is not at the landmark ({math.hypot(rel[0], rel[1]) * 100:.0f} cm, {abs(math.degrees(rel[2])):.0f} deg from its saved pose)"
        points = taught_view.reference(scans)
        if len(points) < 100:
            return False, f"too little around the robot to go by ({len(points)} points)"
        taught_view.save(self.landmarks.dir, landmark_id, points, pose, source=self.get_parameter("view_cloud_topic").value)
        return True, f"taught: {len(points)} points from {len(scans)} scans, {taught_view.clear_behind(scans[-1]) * 100:.0f} cm free behind"

    def _on_teach(self, m: String):
        lid = m.data.strip()
        ok, why = self.teach_view(lid)
        self.get_logger().info(f"view of '{lid}': {why}")
        self.view_pub.publish(String(data=json.dumps({"id": lid, "ok": ok, "message": why})))

    # ---- the last few centimetres
    def _finish_moves(self, handle, st, p, goal: tuple, pose_fn, end: float, feedback) -> str:
        """Run the finish's controller (rd_nav/final_approach.py) to its end. Returns why it stopped early, "" if it did not."""
        from .final_approach import step
        why = ""
        try:
            while st.phase != "done":
                if handle.is_cancel_requested:
                    why = "cancelled"
                    break
                if time.monotonic() > end:
                    why = "timed out"
                    break
                pose = pose_fn()
                if pose is None:
                    why = "pose lost"
                    break
                self._drive(*step(st, pose, goal, p, self._clear_behind()))
                state = ("creeping back" if st.back else "creeping forward") if st.phase == "creep" else ""
                if state and feedback.nav_state != state:
                    feedback.nav_state = state
                    handle.publish_feedback(feedback)
                time.sleep(0.05)
        finally:
            for _ in range(3):                    # stopped, and said more than once: the mux holds the last word briefly
                self._drive(0.0, 0.0)
                time.sleep(0.03)
        return why

    @staticmethod
    def _where(rel: tuple) -> str:
        """A pose relative to the landmark, in words."""
        return (f"{abs(rel[0]) * 100:.0f} cm {'ahead' if rel[0] >= 0 else 'behind'}, {abs(rel[1]) * 100:.0f} cm {'left' if rel[1] >= 0 else 'right'}, "
                f"{abs(math.degrees(rel[2])):.1f} deg")

    def final_approach(self, handle, lm: dict, feedback, heading_only: bool = False) -> str:
        """Finish on the landmark itself (heading_only: turn to its heading where the robot stands, then, with
        final_creep, straight onto the landmark's line; by the landmark's taught view when it has one). Returns what
        happened, for the log; the goal has succeeded either way."""
        from .final_approach import Params, State
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        p = Params(pos_tol=float(g("final_pos_tol")), yaw_tol=float(g("final_yaw_tol")), max_start=float(g("final_max_start")),
                   creep_max=float(g("final_creep_max")), back_clear=float(g("final_reverse_clear")),
                   back_max=float(g("final_reverse_max")) if heading_only and g("final_reverse") else 0.0)
        goal = (float(lm["x"]), float(lm["y"]), float(lm.get("yaw", 0.0)))
        pose = self._xy_yaw()
        if pose is None:
            return "no pose for the final approach"
        off = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
        if off > p.max_start:
            return f"{off:.2f} m from the landmark: too far for a final approach"
        start = f"{off * 100:.0f} cm, {abs(math.degrees(math.atan2(math.sin(goal[2] - pose[2]), math.cos(goal[2] - pose[2])))):.0f} deg off"
        feedback.nav_state = "squaring up" if heading_only else "final approach"
        handle.publish_feedback(feedback)
        end = time.monotonic() + float(g("final_timeout_sec"))
        new_state = lambda: State(phase="align", creep=bool(g("final_creep"))) if heading_only else State(phase="turn")  # noqa: E731
        view = taught_view.load(self.landmarks.dir, str(lm.get("id", ""))) if heading_only and g("final_view") else None
        note = ""
        if view is not None and math.hypot(view["pose"][0] - goal[0], view["pose"][1] - goal[1]) > 0.5:
            note, view = "its view was taught somewhere else (recapture the landmark to teach it here); ", None
        fix = None
        if view is not None:
            fix, m = self._view_fix(view)
            if fix is None:
                note = f"the view was not used ({m}); "
        if fix is None:                               # by the map pose
            st = new_state()
            why = self._finish_moves(handle, st, p, goal, self._xy_yaw, end, feedback)
            return ("squared up to the landmark's heading" if heading_only else "final approach") + f" from {start}: {note}" + (why or st.note)
        # by the taught view: a look standing still, the moves on odometry from there, another look
        began, did, fit = self._where(taught_view.between(goal, fix)), [], m.fit
        for again in (False, True):
            rel = taught_view.between(goal, fix)
            if again and abs(rel[0]) <= p.pos_tol and abs(rel[2]) <= 2.0 * p.yaw_tol:
                break                                 # the second look agrees: there
            seen, odom0 = fix, self._xy_yaw(self.odom_frame)
            if odom0 is None:
                did.append("no odometry")
                break

            def by_odometry(seen=seen, odom0=odom0):
                now = self._xy_yaw(self.odom_frame)
                return None if now is None else taught_view.compose(seen, taught_view.between(odom0, now))
            st = new_state()
            why = self._finish_moves(handle, st, p, goal, by_odometry, end, feedback)
            did.append(why or st.crept or "squared up")
            if why:
                break
            look, m = self._view_fix(view)
            if look is None:
                did.append(f"no second look ({m})")
                break
            fix, fit = look, m.fit
        return (f"by the back lidar's view, from {began} of the landmark: " + "; ".join(did)
                + f"; ends {self._where(taught_view.between(goal, fix))} of it (fit {fit:.2f})")

    # ---- execution
    def execute(self, handle):
        goal: GoToLandmark.Goal = handle.request
        result = GoToLandmark.Result()
        with self._lock:
            self._active = handle
        try:
            return self._run(handle, goal, result)
        finally:
            with self._lock:
                self._active = None
                self._nav_handle = None

    def execute_pose(self, handle):
        """navigate_with_doors: a pose goal, the doors on the way taken straight on."""
        with self._lock:
            self._active = handle
        result = NavigateToPose.Result()
        try:
            fb = NavigateToPose.Feedback()

            def forward(f):
                fb.distance_remaining, fb.number_of_recoveries = f.distance_remaining, f.number_of_recoveries
                fb.current_pose, fb.estimated_time_remaining, fb.navigation_time = f.current_pose, f.estimated_time_remaining, f.navigation_time
                handle.publish_feedback(fb)
            ok, why = self.stow_arm(handle, None)
            if not ok:
                self.get_logger().info(f"pose goal: arm_not_stowed: {why}")
                handle.abort()
                return result
            status, code = self.doors.navigate(handle.request.pose, lambda: handle.is_cancel_requested, forward)
            result.error_code = int(code)
            if handle.is_cancel_requested or status == GoalStatus.STATUS_CANCELED:
                handle.canceled()
            elif status == GoalStatus.STATUS_SUCCEEDED:
                handle.succeed()
            else:
                handle.abort()
            return result
        finally:
            with self._lock:
                self._active = None
                self._nav_handle = None

    def _finish(self, handle, result, ok: bool, message: str):
        result.success = ok
        result.message = message
        try:
            result.final_pose = self.current_pose()
        except TransformException:
            pass
        if handle.is_cancel_requested:
            handle.canceled()
        elif ok:
            handle.succeed()
        else:
            handle.abort()
        self.get_logger().info(f"'{handle.request.landmark}': {message}")
        return result

    def _run(self, handle, goal, result):
        active_map = self.maps.active()
        if goal.map and goal.map != active_map:
            return self._finish(handle, result, False, f"wrong_map: active map is {active_map}, goal says {goal.map}")
        lm = self.landmarks.find(goal.landmark, active_map)
        if lm is None:
            return self._finish(handle, result, False, "unknown_landmark")
        if self.get_parameter("require_localized").value and not self.localized():
            return self._finish(handle, result, False, "not_localized")

        if goal.relocalize_first and self.reloc.wait_for_service(timeout_sec=1.0):
            res = self.reloc.call(Trigger.Request())
            self.get_logger().info(f"relocalize_now: {res.message}")
            if res.success:
                time.sleep(float(self.get_parameter("relocalize_settle_sec").value))

        if not self.nav.wait_for_server(timeout_sec=5.0):
            return self._finish(handle, result, False, "nav2_unavailable")

        feedback = GoToLandmark.Feedback()
        ok, why = self.stow_arm(handle, feedback)
        if not ok:
            return self._finish(handle, result, False, f"arm_not_stowed: {why}")

        target = NavigateToPose.Goal()
        target.pose.header.frame_id = self.map_frame
        target.pose.header.stamp = self.get_clock().now().to_msg()
        target.pose.pose.position.x = float(lm["x"])
        target.pose.pose.position.y = float(lm["y"])
        z, w = _quat_z(float(lm.get("yaw", 0.0)))
        target.pose.pose.orientation.z = z
        target.pose.pose.orientation.w = w

        def on_feedback_msg(fb):                 # Nav2's own feedback, passed on
            feedback.distance_remaining_m = float(fb.distance_remaining)
            eta = fb.estimated_time_remaining
            feedback.eta_seconds = float(eta.sec + eta.nanosec * 1e-9)
            if fb.number_of_recoveries:
                feedback.nav_state = "recovering"
            handle.publish_feedback(feedback)

        feedback.nav_state = "planning"
        handle.publish_feedback(feedback)

        def say(text):
            feedback.nav_state = text
            handle.publish_feedback(feedback)
        status, code = self.doors.navigate(target.pose, lambda: handle.is_cancel_requested, lambda fb: on_feedback_msg(fb), say)
        if status is None:
            return self._finish(handle, result, False, "nav2_rejected")
        if status == GoalStatus.STATUS_SUCCEEDED:
            if self.get_parameter("final_approach").value:
                note = self.final_approach(handle, lm, feedback)
                self.get_logger().info(f"'{goal.landmark}': {note}")
                if handle.is_cancel_requested:
                    return self._finish(handle, result, False, "cancelled")
            elif self.get_parameter("final_align").value:
                note = self.final_approach(handle, lm, feedback, heading_only=True)
                self.get_logger().info(f"'{goal.landmark}': {note}")
                if handle.is_cancel_requested:
                    return self._finish(handle, result, False, "cancelled")
            return self._finish(handle, result, True, "arrived")
        if status == GoalStatus.STATUS_CANCELED:
            return self._finish(handle, result, False, "cancelled")
        return self._finish(handle, result, False, f"aborted (nav2 error code {code})")


def main():
    rclpy.init()
    exit_with_parent()   # end with the launch that started us (rd_bringup.process)
    node = GoToLandmarkServer()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
