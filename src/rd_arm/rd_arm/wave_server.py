"""Wave action server: play a recorded gesture collision-aware.

  1. planning   MoveIt plans from where the arm is to the recording's first sample (the chassis keepout box
                and the robot's own links are obstacles), executed on the trajectory controller
  2. moving     the recorded samples go to the controller as one trajectory at speed_scale, finger wiggle on
  3. returning  MoveIt plans back to `return_to` (vla_home | start | none)

Preconditions: joint states, the arm RUNNING (ArmPower STATUS; auto_power_up calls POWER_ON), move_group
and the controller up. Cancel stops the running trajectory. v1's ur_motion.py did the same over servoJ with
hand-tuned staged ramps; the planner replaces the staging.
"""
from __future__ import annotations
from rd_bringup.process import exit_with_parent

import threading
import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool
from std_srvs.srv import SetBool, Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from rd_interfaces.action import Wave
from rd_interfaces.srv import ArmPower

from . import motions
from .moveit_client import JOINT_NAMES, MoveItClient, trajectory_msg
from .retrace import Trail, hand_at, path_length, way_home


class WaveServer(Node):
    def __init__(self):
        super().__init__("wave_server")
        self.declare_parameter("controller", "/ur5e/scaled_joint_trajectory_controller")
        self.declare_parameter("auto_power_up", True)
        self.declare_parameter("require_running", True)
        self.declare_parameter("approach_velocity_scale", 0.3)
        self.declare_parameter("max_dq", 0.05)              # per-sample joint step cap (rad)
        self.declare_parameter("start_tolerance", 0.01)     # rad: skip the approach plan when already there
        self.declare_parameter("keepout_file", "")
        # going home: back along the path the arm came by (rd_arm/retrace.py) when there is one, else a planned move, the
        # most direct of a few plans (a planner's first idea is often to swing the arm out wide)
        self.declare_parameter("retrace_home", True)
        self.declare_parameter("retrace_speed", 0.5)        # rad/s, the fastest joint
        self.declare_parameter("retrace_accel", 1.0)        # rad/s^2
        self.declare_parameter("retrace_tube", 0.03)        # rad: how far the way back may leave the way out, to cut its dithering
        self.declare_parameter("retrace_skip_seconds", 1.0)  # the end of the recording that is not gone through again
        self.declare_parameter("retrace_points", 4)          # waypoints between where the arm is and home, at most
        self.declare_parameter("retrace_nearer_only", True)  # no waypoint with the hand further from home than the one before
        self.declare_parameter("plan_tries", 4)             # plans to choose from when it has to plan
        self.declare_parameter("poses_file", "")
        self.cb = ReentrantCallbackGroup()
        self.moveit = MoveItClient(self, self.get_parameter("controller").value, self.cb)
        self.power = self.create_client(ArmPower, "/arm/power", callback_group=self.cb)
        self.wiggle = self.create_client(SetBool, "/hand/wiggle", callback_group=self.cb)
        self.scene = self.create_client(ApplyPlanningScene, "/apply_planning_scene", callback_group=self.cb)
        self._q = None
        self.create_subscription(JointState, "/joint_states", self.on_joints, 10, callback_group=self.cb)
        self._lock = threading.Lock()
        self._active = None
        self.server = ActionServer(self, Wave, "wave", execute_callback=self.execute, goal_callback=self.on_goal,
                                   cancel_callback=lambda h: CancelResponse.ACCEPT, callback_group=self.cb)
        self.poses = motions.load_poses(self.get_parameter("poses_file").value or None)
        self.trail = Trail(self.poses["vla_home"]) if "vla_home" in self.poses else None
        self._scene_done = False
        self.create_timer(2.0, self.publish_keepout, callback_group=self.cb)
        # Freedrive (rd_arm/freedrive.py) takes the trajectory controller out: a move asked for meanwhile was "rejected by
        # the controller" three times over and nobody could tell why the arm would not stow (2026-12-02, 35 minutes).
        self._freedrive = False
        self.create_subscription(Bool, "/arm/freedrive_state", lambda m: setattr(self, "_freedrive", bool(m.data)), 5, callback_group=self.cb)
        self.create_service(Trigger, "/arm/go_home", self.on_go_home, callback_group=self.cb)
        self.create_service(Trigger, "/arm/go_travel", self.on_go_travel, callback_group=self.cb)
        # a gesture swings the arm out past the footprint: never while the base is under way
        self._base_moved = 0.0
        self.create_subscription(Odometry, "/diff_cont/odom", self.on_odom, 5, callback_group=self.cb)
        self.get_logger().info(f"motions: {sorted(motions.list_motions())}; poses: {sorted(self.poses)}")

    # ---- state
    def on_joints(self, m: JointState):
        pos = dict(zip(m.name, m.position))
        if all(n in pos for n in JOINT_NAMES):
            self._q = [float(pos[n]) for n in JOINT_NAMES]
            if self.trail is not None:
                self.trail.add(self._q)

    def on_odom(self, m: Odometry):
        if abs(m.twist.twist.linear.x) > 0.02 or abs(m.twist.twist.angular.z) > 0.05:
            self._base_moved = time.monotonic()

    def current_q(self, timeout=3.0):
        t0 = time.monotonic()
        while self._q is None and time.monotonic() - t0 < timeout:
            time.sleep(0.05)
        return list(self._q) if self._q is not None else None

    def publish_keepout(self):
        """The chassis keepout box (config/keepout.yaml) into the planning scene, once move_group answers."""
        if self._scene_done or not self.scene.wait_for_service(timeout_sec=0.1):
            return
        path = self.get_parameter("keepout_file").value or str(motions._share("config", "keepout.yaml"))
        try:
            objects = (yaml.safe_load(open(path)) or {}).get("objects") or []
        except OSError as e:
            self.get_logger().warn(f"no keepout file: {e}")
            self._scene_done = True
            return
        scene = PlanningScene(is_diff=True)
        for o in objects:
            co = CollisionObject()
            co.id = str(o["id"])
            co.header.frame_id = str(o.get("frame", "base_link"))
            box = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in o["box"]])
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in o["center"])
            pose.orientation.w = 1.0
            co.primitives.append(box)
            co.primitive_poses.append(pose)
            co.operation = CollisionObject.ADD
            scene.world.collision_objects.append(co)
        res = self.scene.call(ApplyPlanningScene.Request(scene=scene))
        self._scene_done = bool(res.success)
        self.get_logger().info(f"planning scene: {[o['id'] for o in objects]} {'added' if res.success else 'NOT added'}")

    # ---- /arm/go_home, /arm/go_travel: a MoveIt-planned move to a named pose. vla_home is where policies start (the
    # runner calls it); travel is where the arm rides while the base drives, all of it over the footprint.
    def on_go_home(self, req, res):
        res.success, res.message = self.go_named("vla_home", "home")
        return res

    def on_go_travel(self, req, res):
        res.success, res.message = self.go_named("travel", "travel pose")
        return res

    def go_named(self, name: str, said: str) -> tuple[bool, str]:
        with self._lock:
            if self._active is not None:
                return False, "a wave is running"
        if name not in self.poses:
            return False, f"no pose named {name!r} in poses.yaml"
        q = self.current_q()
        if q is None:
            return False, "no joint states"
        ok, note = self.arm_ready()
        if not ok:
            return False, note
        if not self.moveit.ready(timeout=5.0):
            return False, "move_group or the trajectory controller is not up"
        target = self.poses[name]
        tol = float(self.get_parameter("start_tolerance").value)
        if motions.joint_distance(q, target) < tol:
            return True, f"already at the {said}" if said != "home" else "already home"
        retrace = self.trail is not None and bool(self.get_parameter("retrace_home").value)
        home = self.poses.get("vla_home")
        if name != "vla_home" and retrace and home is not None and motions.joint_distance(q, home) > tol and self.trail.usable_from(q):
            # Out at a job and asked for somewhere else (the travel pose, before a drive): home first, the way it came, and
            # on from there. A planned move from where a job ended goes straight through whatever the job was at.
            ok, note = self.go_named("vla_home", "home")
            if not ok:
                return False, f"could not back out to home first: {note}"
            q = self.current_q() or q
        if name == "vla_home" and retrace:
            way, note = self._way_home(q, target)
            if way is None:
                self.get_logger().info(f"home: planned ({note})")
            else:
                ok, msg = self._execute(lambda: self._trajectory(self._way_home(self.current_q() or q, target)[0] or way))
                self.get_logger().info(f"home: {note}: {'done' if ok else msg}")
                # A way home that was refused or stopped is NOT followed by a planned move: the arm is out at a job, and
                # a planner knows nothing of what the job was at (2026-12-01: after a protective stop in the bed, the
                # planned move that followed stopped the arm again within a second).
                return (True, "home, " + note.split(" (")[0]) if ok else (False, f"the way home was stopped: {msg}")
        vel = float(self.get_parameter("approach_velocity_scale").value)
        traj = self.plan_direct(target, q, vel)
        if traj is None:
            return False, self.moveit.message
        ok, msg = self._execute(lambda: traj.joint_trajectory)
        return ok, (said if ok else msg)

    def _way_home(self, q, target):
        g = lambda n: self.get_parameter(n).value      # noqa: E731
        return way_home(self.trail, q, target, tube=float(g("retrace_tube")), v_max=float(g("retrace_speed")), a_max=float(g("retrace_accel")),
                        skip_seconds=float(g("retrace_skip_seconds")), most=int(g("retrace_points")), nearer_only=bool(g("retrace_nearer_only")))

    def _execute(self, trajectory, tries: int = 3, wait: float = 1.5) -> tuple[bool, str]:
        """Run `trajectory()` on the controller. A controller that is not taking goals yet (it is being switched back
        in after a stream, or the arm's program has just been restarted after a stop) is asked again a few times."""
        ok, msg = False, ""
        for attempt in range(tries):
            ok, msg = self.moveit.execute(trajectory())
            if ok or msg != "controller rejected the trajectory":
                break
            time.sleep(wait)
        return ok, msg

    def plan_direct(self, target, q, vel):
        """The best of a few plans to `target`. A sampling planner's paths differ from call to call: the one that swings
        the arm out wide has far more joint travel than the one that folds it across, and one that starts by taking the
        hand lower or further out than it is goes through whatever the hand was over. So a plan is judged first by how
        far it takes the hand down or out from where it starts, then by its joint travel; one that does neither and is
        within a quarter of the straight joint move is taken at once."""
        start = hand_at(q)
        reach0 = float(np.hypot(start[0], start[1]))
        best, best_cost, direct = None, (float("inf"), float("inf")), motions.joint_distance(q, target)
        for i in range(max(1, int(self.get_parameter("plan_tries").value))):
            traj = self.moveit.plan_to_joints(target, q_start=q, velocity_scale=vel, accel_scale=vel)
            if traj is None:
                continue
            pts = [list(p.positions) for p in traj.joint_trajectory.points]
            hands = np.array([hand_at(p) for p in pts[::max(1, len(pts) // 40)]])
            down = max(0.0, float(start[2] - hands[:, 2].min()) - 0.03)
            out = max(0.0, float(np.hypot(hands[:, 0], hands[:, 1]).max()) - reach0 - 0.03)
            cost = (round(down + out, 2), path_length(pts))
            if cost < best_cost:
                best, best_cost = traj, cost
            if cost[0] == 0.0 and cost[1] <= 1.25 * direct + 0.05:
                break
        if best is not None:
            self.get_logger().info(f"planned move: {best_cost[1]:.2f} rad of joint travel for a {direct:.2f} rad move"
                                   + (f"; it takes the hand {best_cost[0] * 100:.0f} cm down or out on the way" if best_cost[0] else ""))
        return best

    def _trajectory(self, way) -> JointTrajectory:
        jt = JointTrajectory()
        jt.joint_names = list(JOINT_NAMES)
        for t, q, qd in way:
            p = JointTrajectoryPoint(positions=[float(v) for v in q], velocities=[float(v) for v in qd])
            p.time_from_start.sec, p.time_from_start.nanosec = int(t), int(round((t - int(t)) * 1e9))
            jt.points.append(p)
        return jt

    # ---- goal gating
    def on_goal(self, goal):
        with self._lock:
            if self._active is not None:
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def arm_ready(self) -> tuple[bool, str]:
        if self._freedrive:
            return False, "the arm is in freedrive (it can be moved by hand): switch freedrive off first"
        if not self.get_parameter("require_running").value:
            return True, ""
        if not self.power.wait_for_service(timeout_sec=2.0):
            return False, "arm_not_ready: no /arm/power service"
        st = self.power.call(ArmPower.Request(command=ArmPower.Request.STATUS))
        if st.robot_mode == "RUNNING" and st.safety_status == "NORMAL":
            return True, ""
        if not self.get_parameter("auto_power_up").value:
            return False, f"arm_not_ready: {st.robot_mode} / {st.safety_status}"
        up = self.power.call(ArmPower.Request(command=ArmPower.Request.POWER_ON, timeout_s=60.0))
        if not up.success or up.robot_mode != "RUNNING":
            return False, f"arm_not_ready: {up.message}"
        return True, up.message

    # ---- execution
    def execute(self, handle):
        with self._lock:
            self._active = handle
        t0 = time.monotonic()
        result = Wave.Result()
        try:
            ok, msg = self._run(handle, handle.request)
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f"error: {type(e).__name__}: {e}"
        finally:
            self._set_wiggle(False)
            with self._lock:
                self._active = None
        result.success = ok
        result.message = msg
        result.seconds = time.monotonic() - t0
        if handle.is_cancel_requested:
            handle.canceled()
        elif ok:
            handle.succeed()
        else:
            handle.abort()
        self.get_logger().info(f"wave '{handle.request.motion}': {msg} ({result.seconds:.1f}s)")
        return result

    def _set_wiggle(self, on: bool):
        if self.wiggle.wait_for_service(timeout_sec=0.5):
            self.wiggle.call_async(SetBool.Request(data=on))

    def _feedback(self, handle, phase, progress):
        fb = Wave.Feedback(phase=phase, progress=float(progress))
        handle.publish_feedback(fb)

    def _run(self, handle, goal) -> tuple[bool, str]:
        cancelled = lambda: handle.is_cancel_requested  # noqa: E731 - a property on the goal handle
        try:
            m = motions.load_motion(goal.motion or "wave")
        except (FileNotFoundError, ValueError) as e:
            return False, f"motion: {e}"
        if time.monotonic() - self._base_moved < 1.5:
            return False, "base_moving: no gesture while the robot drives"
        q0 = self.current_q()
        if q0 is None:
            return False, "arm_not_ready: no joint states"
        ok, note = self.arm_ready()
        if not ok:
            return False, note
        if not self.moveit.ready(timeout=5.0):
            return False, "arm_not_ready: move_group or the trajectory controller is not up"
        vel = float(self.get_parameter("approach_velocity_scale").value)
        tol = float(self.get_parameter("start_tolerance").value)

        def plan_and_go(q_target, phase, frac):
            self._feedback(handle, phase, frac)
            here = self.current_q() or q0
            if motions.joint_distance(here, q_target) < tol:
                return True, "already there"
            traj = self.moveit.plan_to_joints(q_target, q_start=here, velocity_scale=vel, accel_scale=vel, cancelled=cancelled)
            if traj is None:
                return False, f"collision: {self.moveit.message}" if "failed" in self.moveit.message else self.moveit.message
            return self.moveit.execute(traj.joint_trajectory, cancelled=cancelled)

        # 1. approach
        ok, msg = plan_and_go(m["q"][0], "planning", 0.0)
        if not ok:
            return False, "cancelled" if cancelled() else msg
        # 2. the recording
        self._feedback(handle, "moving", 0.1)
        q, capped = motions.cap_steps(m["q"], float(self.get_parameter("max_dq").value))
        points = motions.resample(q, m["rate"], goal.speed_scale or 1.0)
        total = points[-1][0] if points else 0.0
        if goal.wiggle_fingers:
            self._set_wiggle(True)
        def on_progress(fb):
            t = fb.feedback.actual.time_from_start
            self._feedback(handle, "moving", 0.1 + 0.8 * min(1.0, (t.sec + t.nanosec * 1e-9) / max(total, 1e-3)))
        ok, msg = self.moveit.execute(trajectory_msg(points), cancelled=cancelled, progress=on_progress)
        self._set_wiggle(False)
        if not ok:
            return False, "cancelled" if cancelled() else msg
        # 3. return
        where = (goal.return_to or "home").lower()
        travel = self.poses.get("travel")
        if where == "home" and travel is not None and motions.joint_distance(q0, travel) < 0.05:
            where = "start"            # it was stowed for driving: back there, not out to home behind the robot
        if where == "none":
            return True, f"done ({len(q)} samples{', ' + str(capped) + ' capped' if capped else ''}; no return)"
        target = q0 if where == "start" else self.poses.get("vla_home" if where == "home" else where)
        if target is None:
            return False, f"unknown return pose {where!r}"
        ok, msg = plan_and_go(target, "returning", 0.9)
        if not ok:
            return False, "cancelled" if cancelled() else msg
        self._feedback(handle, "returning", 1.0)
        return True, f"done ({len(q)} samples at {goal.speed_scale or 1.0:g}x{', ' + str(capped) + ' capped' if capped else ''}; returned to {where}{'; ' + note if note else ''})"


def main():
    rclpy.init()
    exit_with_parent()   # end with the launch that started us (rd_bringup.process)
    node = WaveServer()
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
