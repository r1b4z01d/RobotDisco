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

import json
import math
import threading
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from rd_interfaces.action import GoToLandmark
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
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose", callback_group=self.cb)
        self.doors = DoorNavigator(self, self.tf, self.nav, self.cmd_pub, self.cb, self.map_frame, self.base_frame)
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

    def _xy_yaw(self):
        try:
            t = self.tf.lookup_transform(self.map_frame, self.base_frame, rclpy.time.Time())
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

    def final_approach(self, handle, lm: dict, feedback, heading_only: bool = False) -> str:
        """Finish on the landmark itself (heading_only: turn to its heading where the robot stands, then, with
        final_creep, straight ahead onto the landmark's line). Returns what happened, for the log; the goal has
        succeeded either way."""
        from .final_approach import Params, State, step
        p = Params(pos_tol=float(self.get_parameter("final_pos_tol").value), yaw_tol=float(self.get_parameter("final_yaw_tol").value),
                   max_start=float(self.get_parameter("final_max_start").value), creep_max=float(self.get_parameter("final_creep_max").value))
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
        st = State(phase="align", creep=bool(self.get_parameter("final_creep").value)) if heading_only else State(phase="turn")
        end, why = time.monotonic() + float(self.get_parameter("final_timeout_sec").value), ""
        try:
            while st.phase != "done":
                if handle.is_cancel_requested:
                    why = "cancelled"
                    break
                if time.monotonic() > end:
                    why = "timed out"
                    break
                pose = self._xy_yaw()
                if pose is None:
                    why = "pose lost"
                    break
                self._drive(*step(st, pose, goal, p))
                if st.phase == "creep" and feedback.nav_state != "creeping forward":
                    feedback.nav_state = "creeping forward"
                    handle.publish_feedback(feedback)
                time.sleep(0.05)
        finally:
            for _ in range(3):                    # stopped, and said more than once: the mux holds the last word briefly
                self._drive(0.0, 0.0)
                time.sleep(0.03)
        return ("squared up to the landmark's heading" if heading_only else "final approach") + f" from {start}: " + (why or st.note)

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
