"""Wave action server: play a recorded gesture collision-aware.

  1. planning   MoveIt plans from where the arm is to the recording's first sample (the chassis keepout box
                and the robot's own links are obstacles), executed on the trajectory controller
  2. moving     the recorded samples go to the controller as one trajectory at speed_scale, finger wiggle on
  3. returning  MoveIt plans back to `return_to` (vla_home | start | none)

A motion is a recording (rd_arm/motions.py) or one of the tail's gestures (rd_arm/gestures.py: "thumbs_up",
"point:-45", ...). A gesture is played the same way, with three things more: every tenth of its samples is put to
MoveIt's collision check before the arm leaves, the fingers are set as it goes, and it may wait for a touch on the
hand (phase "waiting"), which it reads from the arm's force sensor.

Preconditions: joint states, the arm RUNNING (ArmPower STATUS; auto_power_up calls POWER_ON), move_group
and the controller up. Cancel stops the running trajectory. v1's ur_motion.py did the same over servoJ with
hand-tuned staged ramps; the planner replaces the staging.
"""
from __future__ import annotations
from rd_bringup.process import exit_with_parent

import math
import json
import threading
import time

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import WrenchStamped
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetStateValidity
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Bool, Float32MultiArray, Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from rd_interfaces.action import Say, Wave
from rd_interfaces.srv import ArmPower

from . import gestures, motions
from .hand_protocol import shape_to_offsets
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
        # a touch on the hand (fist bump, high five): the force at the flange leaving what it was at rest by this much
        self.declare_parameter("wrench_topic", "/ur5e/force_torque_sensor_broadcaster/wrench")
        # At rest on the robot the force's 30 ms mean wanders 0.4 N and a single sample 1.5 N (measured 2026-12-04, 500 Hz)
        self.declare_parameter("touch_force", 4.0)          # N
        self.declare_parameter("touch_settle", 0.6)         # s after the arm stops before the force at rest is taken
        self.cb = ReentrantCallbackGroup()
        self.moveit = MoveItClient(self, self.get_parameter("controller").value, self.cb)
        self.power = self.create_client(ArmPower, "/arm/power", callback_group=self.cb)
        self.wiggle = self.create_client(SetBool, "/hand/wiggle", callback_group=self.cb)
        self.scene = self.create_client(ApplyPlanningScene, "/apply_planning_scene", callback_group=self.cb)
        self.validity = self.create_client(GetStateValidity, "/check_state_validity", callback_group=self.cb)
        self.mirror = self.create_client(SetBool, "/mirror/enable", callback_group=self.cb)       # rd_arm/mirror.py
        self._mirror_on = False
        self.curls_pub = self.create_publisher(Float32MultiArray, "/hand/curls", 5)
        # A gesture said aloud (Count, 2026-12-13): the words go to the Say server in its timed form, which announces
        # each on /say/mark as it sounds; the counting starts at the first, so finger and word fall together whatever
        # the voice takes to get going (it makes the clip first, then plays a second and a half of lead-in).
        # /arm/gesture_cue tells the rest of the robot of each count (the console shows it on the LED panels).
        self.say = ActionClient(self, Say, "say", callback_group=self.cb)
        self._marks = []                                     # (time heard, {"text", "n", "of"}) of the sentence being said
        self.create_subscription(String, "/say/mark", self._on_mark, 10, callback_group=self.cb)
        self.cue_pub = self.create_publisher(String, "/arm/gesture_cue", 10)
        self.offsets_pub = self.create_publisher(Float32MultiArray, "/hand/offsets", 5)
        # the music's tempo (rd_audio/tempo.py, once a second; 0 = no steady beat): the swaying gestures keep time with it
        # and where its beats fall: (bpm, the time of a beat in unix seconds, when heard of). A timed sway is started
        # so that the hand is at the end of a swing on a beat; for that the two delays on the way are learnt from
        # every such sway (the controller's own account of it): how long after a trajectory is sent it begins, and
        # how far the arm runs behind it
        self._tempo = (0.0, 0.0, 0.0)
        self.create_subscription(Float64MultiArray, "/audio/beat", self._on_beat, 5, callback_group=self.cb)
        self.declare_parameter("say_aloud", True)          # a gesture with words says them (Count: one, two, three)
        self.declare_parameter("say_wait", 8.0)            # s to wait for the voice to start before going on without it
        self.declare_parameter("beat_start_lag", 0.03)      # s, until learnt
        self.declare_parameter("beat_arm_lag", 0.05)        # s, until learnt
        self.declare_parameter("beat_trim", 0.0)            # s by eye: positive = the swings come later (ros2 param set /wave_server beat_trim 0.05)
        self._lags = [float(self.get_parameter("beat_start_lag").value), float(self.get_parameter("beat_arm_lag").value)]
        self._hand_keep = False                              # ... unless it closed on something it was given (receive)
        self._hand_set = False                               # a gesture has set the fingers: opened again when it ends
        self._wiggling = False                               # this server switched the fingers' wiggle on
        # While the arm is streamed to (teleop, a policy run) the trajectory controller is out and the fingers are the
        # stream's: no gesture, and above all no finger command into somebody's grasp. Only gestures and waves ask this
        # (_run): the planned moves home and to the travel pose are asked for straight after a stream ends, when this
        # state may be a moment old, and they wait for the controller themselves (_execute).
        self._stream_on = False
        self.create_subscription(String, "/arm/stream_state", lambda m: setattr(self, "_stream_on", m.data.startswith("on")), 5, callback_group=self.cb)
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
        self.get_logger().info(f"motions: {sorted(motions.list_motions())}; gestures: {gestures.names()}; poses: {sorted(self.poses)}")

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

    def plan_direct(self, target, q, vel, hand: bool = False):
        """The best of a few plans to `target`. A sampling planner's paths differ from call to call: the one that swings
        the arm out wide has far more joint travel than the one that folds it across, and one that starts by taking the
        hand lower or further out than it is goes through whatever the hand was over. So a plan is judged first by how
        far it takes the hand down or out from where it starts, then by its joint travel; one that does neither and is
        within a quarter of the straight joint move is taken at once.

        hand: also look where the path takes the hand, which the planner does not see (the URDF has it as a picture
        only). A plan that brings it within 8 cm of the body is thrown away; one that takes it through the keep-out box
        is the last choice."""
        start = hand_at(q)
        reach0 = float(np.hypot(start[0], start[1]))
        best, best_cost, direct = None, (float("inf"), float("inf"), float("inf")), motions.joint_distance(q, target)
        refused = 0
        for i in range(max(1, int(self.get_parameter("plan_tries").value))):
            traj = self.moveit.plan_to_joints(target, q_start=q, velocity_scale=vel, accel_scale=vel)
            if traj is None:
                continue
            pts = [list(p.positions) for p in traj.joint_trajectory.points]
            nick = 0
            if hand:
                seen = [gestures.check(p) for p in pts[::max(1, len(pts) // 60)] + [pts[-1]]]
                if any(c["near_body"] for c in seen[:-1]):
                    refused += 1
                    continue
                nick = sum(c["in_keepout"] > 0 for c in seen)
            hands = np.array([hand_at(p) for p in pts[::max(1, len(pts) // 40)]])
            down = max(0.0, float(start[2] - hands[:, 2].min()) - 0.03)
            out = max(0.0, float(np.hypot(hands[:, 0], hands[:, 1]).max()) - reach0 - 0.03)
            cost = (nick, round(down + out, 2), path_length(pts))
            if cost < best_cost:
                best, best_cost = traj, cost
            if cost[0] == 0 and cost[1] == 0.0 and cost[2] <= 1.25 * direct + 0.05:
                break
        if best is not None:
            self.get_logger().info(f"planned move: {best_cost[2]:.2f} rad of joint travel for a {direct:.2f} rad move"
                                   + (f"; it takes the hand {best_cost[1] * 100:.0f} cm down or out on the way" if best_cost[1] else "")
                                   + ("; the hand passes through the keep-out box, clear of the body" if best_cost[0] else ""))
        elif refused:
            self.moveit.message = "collision: every plan took the hand too near the body"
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
            if self._mirror_on:
                self._mirror(False)
            if self._hand_set and not self._hand_keep:
                self._curls(gestures.OPEN)
            self._hand_set = self._hand_keep = False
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
        """The fingers' wiggle on or off. Off is asked only of a wiggle this server switched on: the hand node's "off"
        opens the fingers, and a gesture that ends with the hand closed on something (receive) must keep it so."""
        if not on and not self._wiggling:
            return
        if self.wiggle.wait_for_service(timeout_sec=0.5):
            self.wiggle.call_async(SetBool.Request(data=on))
            self._wiggling = bool(on)

    def _feedback(self, handle, phase, progress):
        fb = Wave.Feedback(phase=phase, progress=float(progress))
        handle.publish_feedback(fb)

    # ---- the tail's gestures (rd_arm/gestures.py)
    # ---- a gesture said aloud
    def _on_mark(self, m):
        try:
            self._marks.append((time.monotonic(), json.loads(m.data)))
        except ValueError:
            pass

    def _cue(self, name: str, cue: dict) -> None:
        self.cue_pub.publish(String(data=json.dumps({"gesture": name, **cue})))

    def _say_start(self, words: str, cancelled):
        """Have `words` said and wait for the first of them to sound: (the goal's handle or None, said). Not said: no
        Say server, it stayed busy with another sentence, or the voice did not start in `say_wait` seconds. The gesture
        then goes on without the voice."""
        if not bool(self.get_parameter("say_aloud").value) or not self.say.wait_for_server(timeout_sec=0.5):
            return None, False
        end = time.monotonic() + float(self.get_parameter("say_wait").value)
        handle = None
        while handle is None and time.monotonic() < end and not cancelled():
            self._marks.clear()
            got = threading.Event()
            fut = self.say.send_goal_async(Say.Goal(text=words))
            fut.add_done_callback(lambda _f: got.set())
            if not got.wait(2.0):
                break
            h = fut.result()
            if h is not None and h.accepted:
                handle = h
            else:
                time.sleep(0.3)                             # it is saying something else (the reply that asked for this): after that
        while handle is not None and not self._marks and time.monotonic() < end and not cancelled():
            time.sleep(0.01)
        return handle, bool(self._marks)

    def _curls(self, shape):
        """A hand shape of a gesture: four curls go out as curls; with the fingers' sideways swings as well (eight
        numbers, or twelve) it goes out as servo angles, which is the only way the hand node takes a swing."""
        self._hand_set = True
        shape = [float(v) for v in shape]
        if len(shape) != 4:
            self.offsets_pub.publish(Float32MultiArray(data=shape_to_offsets(shape)))
        else:
            self.curls_pub.publish(Float32MultiArray(data=shape))

    def _hand_answers(self, wait: float = 1.5) -> bool:
        """Is the hand there to move its fingers? (the hand node's state says "disconnected" when it is not)"""
        seen, got = [], threading.Event()

        def on_state(m: Float32MultiArray):
            seen.append(m.layout.dim[0].label if m.layout.dim else "ok")
            got.set()
        sub = self.create_subscription(Float32MultiArray, "/hand/state", on_state, 10, callback_group=self.cb)
        try:
            got.wait(wait)
        finally:
            self.destroy_subscription(sub)
        return bool(seen) and not seen[-1].startswith("disconnected")

    def _mirror(self, on: bool) -> tuple[bool, str]:
        """Switch the camera's hand tracker on or off (rd_arm/mirror.py): (ok, what it said)."""
        if not self.mirror.wait_for_service(timeout_sec=2.0):
            self._mirror_on = False
            return False, "no hand mirror node (/mirror/enable)"
        done = threading.Event()
        fut = self.mirror.call_async(SetBool.Request(data=on))
        fut.add_done_callback(lambda f: done.set())
        if not done.wait(30.0 if on else 6.0) or fut.result() is None:
            self._mirror_on = False
            return False, "the hand mirror did not answer"
        self._mirror_on = on and bool(fut.result().success)
        return bool(fut.result().success), fut.result().message

    def _gesture_blocked(self, g) -> str:
        """'' when MoveIt finds nothing in the gesture's way (every tenth sample and each segment's last), else what."""
        if not self.validity.wait_for_service(timeout_sec=3.0):
            return "no /check_state_validity service (move_group)"
        for n, seg in enumerate(g["segments"]):
            for q in seg["q"][::10] + [seg["q"][-1]]:
                req = GetStateValidity.Request(group_name="ur_manipulator")
                req.robot_state = RobotState(joint_state=JointState(name=list(JOINT_NAMES), position=[float(v) for v in q]))
                res = self.validity.call(req)
                if not res.valid:
                    hit = ", ".join(sorted({f"{c.contact_body_1} and {c.contact_body_2}" for c in res.contacts})) or "a joint limit"
                    return f"{g['name']} would hit: {hit}"
        return ""

    def _wait_touch(self, seconds: float, cancelled, handle, frac: float, force=None) -> tuple[bool, str]:
        """Wait until the force at the flange leaves what it is at rest by touch_force (or `force`): (touched, note)."""
        g = lambda n: self.get_parameter(n).value      # noqa: E731
        seen = []

        def on_wrench(m: WrenchStamped):
            f = m.wrench.force
            if not (math.isfinite(f.x) and math.isfinite(f.y) and math.isfinite(f.z)):
                return                 # the simulator's sensor says NaN: one of those in a mean and nothing is ever felt
            seen.append((time.monotonic(), (f.x, f.y, f.z)))
            del seen[:-400]
        sub = self.create_subscription(WrenchStamped, str(g("wrench_topic")), on_wrench,
                                       QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT), callback_group=self.cb)
        try:
            t0 = time.monotonic()
            settle = float(g("touch_settle"))
            rest, most, need = None, 0.0, float(force or g("touch_force"))
            while time.monotonic() - t0 < seconds:
                if cancelled():
                    return False, "cancelled"
                now = time.monotonic()
                self._feedback(handle, "waiting", frac)
                if rest is None and now - t0 >= settle + 0.4:
                    at_rest = [f for t, f in list(seen) if t >= t0 + settle]
                    if not at_rest and now - t0 > 3.0:
                        break                                             # no force sensor: the hand is just held out
                    if len(at_rest) >= 5:
                        rest = np.mean(np.array(at_rest), axis=0)
                elif rest is not None:
                    last = [f for t, f in list(seen) if t >= now - 0.03]         # a 30 ms mean: one noisy sample is not a touch
                    felt = float(np.linalg.norm(np.mean(np.array(last), axis=0) - rest)) if len(last) >= 2 else 0.0
                    most = max(most, felt)
                    if felt > need:
                        self.get_logger().info(f"touch: felt {felt:.1f} N ({need:g} N counts)")
                        return True, "touched"
                time.sleep(0.01)
            if rest is None:
                while time.monotonic() - t0 < seconds and not cancelled():
                    time.sleep(0.05)
                return False, "no force sensor to feel a touch with"
            self.get_logger().info(f"touch: none; the most felt was {most:.1f} N ({need:g} N counts), {len(seen)} readings kept")
            return False, "nobody touched it"
        finally:
            self.destroy_subscription(sub)

    def _on_beat(self, m: Float64MultiArray):
        if len(m.data) >= 2:
            self._tempo = (float(m.data[0]), float(m.data[1]), time.monotonic())

    def _wait_for_beat(self, lead_in: float, cancelled) -> bool:
        """Wait (less than a beat) so that a trajectory sent now has its moment `lead_in` seconds in fall on a beat
        of the music. False when there is no beat to go by."""
        bpm, beat, heard = self._tempo
        if bpm <= 0.0 or time.monotonic() - heard > 3.0:
            return False
        period = 60.0 / bpm
        end = time.monotonic() + (beat + float(self.get_parameter("beat_trim").value) - (time.time() + sum(self._lags) + lead_in)) % period
        while time.monotonic() < end and not cancelled():
            time.sleep(0.002)
        return True

    def _learn_lags(self, seen: list, sent: float, period: float) -> None:
        """From the controller's account of a timed sway [(wall time, time into the trajectory, wanted, actual)]:
        how long after it was sent the trajectory began, and how far the arm ran behind it. Both are kept (half
        the old, half the new) for the next wait for the beat."""
        if len(seen) < 20 or not period:
            return
        start = min(w - t for w, t, _, _ in seen) - sent
        t = np.array([s[1] for s in seen])
        want, got = np.array([s[2] for s in seen]), np.array([s[3] for s in seen])
        if want.shape != got.shape or want.ndim != 2:
            return
        j = int(np.argmax(want.max(axis=0) - want.min(axis=0)))
        full = (t >= period / 2) & (t <= t.max() - period / 2 - 0.3)        # the swings at full size
        if full.sum() < 15:
            return
        w = 2 * math.pi / period
        basis = np.stack([np.sin(w * t[full]), np.cos(w * t[full]), np.ones(int(full.sum()))], axis=1)
        phase, size = [], []
        for x in (want[full, j], got[full, j]):
            a, b, _ = np.linalg.lstsq(basis, x, rcond=None)[0]
            phase.append(math.atan2(b, a))
            size.append(math.hypot(a, b))
        behind = ((phase[0] - phase[1] + math.pi) % (2 * math.pi) - math.pi) / w
        if not (0.0 <= start <= 0.5 and -0.05 <= behind <= 0.4):
            self.get_logger().info(f"timed sway: its delays could not be read (began {start * 1000:.0f} ms after it was sent, arm {behind * 1000:.0f} ms behind)")
            return
        self._lags = [0.5 * self._lags[0] + 0.5 * start, 0.5 * self._lags[1] + 0.5 * max(0.0, behind)]
        self.get_logger().info(f"timed sway: it began {start * 1000:.0f} ms after it was sent and the arm ran {behind * 1000:.0f} ms behind it, "
                               f"swinging {100 * size[1] / max(size[0], 1e-9):.0f} % of the {2 * size[0]:.3f} rad asked every {period:.2f} s; "
                               f"the next one allows {sum(self._lags) * 1000:.0f} ms")

    def _play_gesture(self, handle, g, cancelled) -> tuple[bool, str, str]:
        """The gesture's segments, the arm already at its first pose: (ok, message, note for the result)."""
        total = max(gestures.seconds(g), 1e-3)
        done, note, touched = 0.0, "", True
        max_dq = float(self.get_parameter("max_dq").value)
        for seg in g["segments"]:
            if seg["needs_touch"] and not touched:
                break
            q, _ = motions.cap_steps(seg["q"], max_dq)
            length = (len(q) - 1) / gestures.RATE
            if len(q) > 1:
                on_beat = bool(seg.get("on_beat")) and self._wait_for_beat(seg["on_beat"], cancelled)
                saying = None
                if seg.get("say"):                          # the arm holds still here until the first word sounds
                    saying, said = self._say_start(seg["say"], cancelled)
                    if cancelled():
                        if saying is not None:
                            saying.cancel_goal_async()
                        return False, "cancelled", note
                    if not said:
                        self.get_logger().warn(f"{g['name']}: the voice did not start, going on without it")
                        note = note or "not said aloud"
                        if saying is not None:                 # accepted but silent so far: words that came now would be out of step
                            saying.cancel_goal_async()
                            saying = None
                timers = [threading.Timer(t, self._curls, args=(c,)) for t, c in seg["hand"]]
                timers += [threading.Timer(t, self._cue, args=(g["name"], c)) for t, c in seg.get("cues", [])]
                for t in timers:
                    t.start()
                seen, sent = [], time.time()

                def on_progress(fb, done=done, seen=seen, on_beat=on_beat):
                    t = fb.feedback.actual.time_from_start
                    t = t.sec + t.nanosec * 1e-9
                    if on_beat:
                        seen.append((time.time(), t, list(fb.feedback.desired.positions), list(fb.feedback.actual.positions)))
                    self._feedback(handle, "moving", 0.1 + 0.8 * min(1.0, (done + t) / total))
                ok, msg = self.moveit.execute(trajectory_msg([(i / gestures.RATE, s) for i, s in enumerate(q)]), cancelled=cancelled, progress=on_progress)
                if ok and on_beat:
                    self._learn_lags(seen, sent, g["beat"])
                    note = note or "on the beat"
                if not ok:
                    for t in timers:
                        t.cancel()
                    if saying is not None:
                        saying.cancel_goal_async()             # the count stops with the fingers
                    return False, msg, note
            else:
                for _, c in seg["hand"]:
                    self._curls(c)
            done += length
            if seg["touch"]:
                touched, note = self._wait_touch(seg["touch"], cancelled, handle, 0.1 + 0.8 * done / total, seg.get("touch_force"))
                if note == "cancelled":
                    return False, "cancelled", note
                done += seg["touch"]
        return True, "done", note

    def _run(self, handle, goal) -> tuple[bool, str]:
        cancelled = lambda: handle.is_cancel_requested  # noqa: E731 - a property on the goal handle
        g = m = None
        try:
            if gestures.known(goal.motion):
                bpm, _, heard = self._tempo
                g = gestures.compile(goal.motion, bpm if time.monotonic() - heard < 3.0 else None)
            else:
                m = motions.load_motion(goal.motion or "wave")
        except (FileNotFoundError, ValueError) as e:
            return False, f"motion: {e}"
        if time.monotonic() - self._base_moved < 1.5:
            return False, "base_moving: no gesture while the robot drives"
        q0 = self.current_q()
        if q0 is None:
            return False, "arm_not_ready: no joint states"
        if self._stream_on:
            return False, "arm_busy: the arm is being driven by teleop or a policy"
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
            # a gesture's poses stand over the robot's own deck: the most direct of a few plans (plan_direct), not the
            # first, which in the rig swung the arm half a metre out past the footprint on its way there
            traj = self.plan_direct(q_target, here, vel, hand=True) if g is not None else \
                self.moveit.plan_to_joints(q_target, q_start=here, velocity_scale=vel, accel_scale=vel, cancelled=cancelled)
            if traj is None:
                return False, f"collision: {self.moveit.message}" if "failed" in self.moveit.message else self.moveit.message
            return self.moveit.execute(traj.joint_trajectory, cancelled=cancelled)

        if g is not None:
            blocked = self._gesture_blocked(g)
            if blocked:
                return False, f"collision: {blocked}"
            if g["mirror"]:
                # the fingers are the camera's for this one: no hand or no tracker, and the arm stays where it is
                if not self._hand_answers():
                    return False, "mirror: the hand is not answering, so there is nothing to copy with"
                ok, msg = self._mirror(True)
                if not ok:
                    return False, f"mirror: {msg}"
            if g["pre_hand"] is not None:
                self._curls(g["pre_hand"])
        # 1. approach
        ok, msg = plan_and_go(g["start"] if g is not None else m["q"][0], "planning", 0.0)
        if not ok:
            return False, "cancelled" if cancelled() else msg
        # 2. the gesture, or the recording
        self._feedback(handle, "moving", 0.1)
        if g is not None:
            ok, msg, touch = self._play_gesture(handle, g, cancelled)
            if self._mirror_on:
                self._mirror(False)
            if not ok:
                return False, "cancelled" if cancelled() else msg
            if g["keep_hand"] and touch == "touched":
                self._hand_keep, touch = True, "something was put in the hand, which stays closed on it"
            elif g["hold_hand"] and touch != "touched":      # deliver, not tapped: it goes back still holding what it has
                self._hand_keep, touch = True, "nobody tapped the hand, which still holds what it has"
            else:
                self._curls(gestures.OPEN)
                touch = "nothing was put in the hand" if g["keep_hand"] and touch == "nobody touched it" else touch
                touch = "tapped, and the hand opened" if g["hold_hand"] else touch
            q, capped, said = [], 0, g["name"] + (f", {touch}" if touch else "") + (f", a sway every {g['beat']:.2f} s to the music's {bpm:.0f} BPM" if g["beat"] else "")
        else:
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
            said = f"{len(q)} samples at {goal.speed_scale or 1.0:g}x{', ' + str(capped) + ' capped' if capped else ''}"
        # 3. return
        where = (goal.return_to or "home").lower()
        travel = self.poses.get("travel")
        if where == "home" and travel is not None and motions.joint_distance(q0, travel) < 0.05:
            where = "start"            # it was stowed for driving: back there, not out to home behind the robot
        if where == "none":
            return True, f"done ({said}; no return)"
        target = q0 if where == "start" else self.poses.get("vla_home" if where == "home" else where)
        if target is None:
            return False, f"unknown return pose {where!r}"
        ok, msg = plan_and_go(target, "returning", 0.9)
        if not ok:
            return False, "cancelled" if cancelled() else msg
        self._feedback(handle, "returning", 1.0)
        return True, f"done ({said}; returned to {where}{'; ' + note if note else ''})"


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
