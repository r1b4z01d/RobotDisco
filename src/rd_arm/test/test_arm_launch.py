"""Launch test on the mock arm: controllers up, ArmPower through the fake dashboard, the hand through the
fake hand, a collision-aware Wave, and 50 Hz streaming with IK."""
import math
import os
import sys
import time
import unittest

import launch
import launch_testing
import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from controller_manager_msgs.srv import ListControllers
from geometry_msgs.msg import PoseStamped
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray, Float64MultiArray
from std_srvs.srv import SetBool, Trigger
from tf2_ros import Buffer, TransformListener

from rd_interfaces.action import Wave
from rd_interfaces.srv import ArmPower

UR = ['ur_shoulder_pan_joint', 'ur_shoulder_lift_joint', 'ur_elbow_joint', 'ur_wrist_1_joint', 'ur_wrist_2_joint', 'ur_wrist_3_joint']


# the mirror's hand tracker: a stand-in with the same pipes (test/fake_hand_tracker.py), set before the launch reads it
os.environ['RD_HANDTRACK_PYTHON'] = sys.executable
os.environ['RD_HANDTRACK_WORKER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fake_hand_tracker.py')
os.environ['RD_HANDTRACK_MODEL'] = os.path.abspath(__file__)


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    arm = IncludeLaunchDescription(PythonLaunchDescriptionSource(get_package_share_directory('rd_arm') + '/launch/arm.launch.py'),
                                   launch_arguments=[('sim_mode', 'true')])
    rsp = IncludeLaunchDescription(PythonLaunchDescriptionSource(get_package_share_directory('rd_description') + '/launch/rsp.launch.py'),
                                   launch_arguments=[('sim_mode', 'true')])
    # the robot's voice with the rig's stand-in engine and no speaker: Count says its numbers through it
    say = Node(package='rd_audio', executable='say_server', name='say_server', output='screen',
               parameters=[{'engine': 'fake', 'player': 'none', 'sink_watchdog': False, 'sink': ''}])
    return launch.LaunchDescription([rsp, arm, say, launch_testing.actions.ReadyToTest()]), {}


class TestArm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node('arm_test')
        cls.q = {}
        cls.cmds = []
        cls.hand_state = []
        cls.node.create_subscription(JointState, '/joint_states', lambda m: cls.q.update(zip(m.name, m.position)), 10)
        cls.node.create_subscription(Float64MultiArray, '/ur5e/forward_position_controller/commands', lambda m: cls.cmds.append(time.monotonic()), 10)
        cls.node.create_subscription(Float32MultiArray, '/hand/state', cls.hand_state.append, 10)
        cls.list_ctl = cls.node.create_client(ListControllers, '/ur5e/controller_manager/list_controllers')
        cls.power = cls.node.create_client(ArmPower, '/arm/power')
        cls.hand_close = cls.node.create_client(Trigger, '/hand/close')
        cls.hand_open = cls.node.create_client(Trigger, '/hand/open')
        cls.stream = cls.node.create_client(SetBool, '/arm/stream')
        cls.wave = ActionClient(cls.node, Wave, '/wave')
        cls.joint_target = cls.node.create_publisher(Float64MultiArray, '/arm/target_joints', 10)
        cls.pose_target = cls.node.create_publisher(PoseStamped, '/arm/target_pose', 10)
        cls.tf = Buffer()
        cls.tfl = TransformListener(cls.tf, cls.node)

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def call(self, client, req, timeout=30.0):
        self.assertTrue(client.wait_for_service(timeout_sec=30), f'service {client.srv_name}')
        fut = client.call_async(req)
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout)
        self.assertTrue(fut.done(), f'{client.srv_name} timed out')
        return fut.result()

    def wait_for(self, pred, seconds, what):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            try:
                if pred():
                    return
            except Exception:  # noqa: BLE001
                pass
        self.fail('timed out waiting for ' + what)

    def joints(self):
        return [self.q[n] for n in UR]

    def active_controllers(self):
        r = self.call(self.list_ctl, ListControllers.Request())
        return {c.name for c in r.controller if c.state == 'active'}

    def test_1_controllers_and_joint_states(self):
        self.wait_for(lambda: all(n in self.q for n in UR), 60, 'UR joint states')
        self.wait_for(lambda: {'joint_state_broadcaster', 'joint_trajectory_controller'} <= self.active_controllers(), 60, 'controllers active')
        self.assertNotIn('forward_position_controller', self.active_controllers())
        self.assertAlmostEqual(self.q['ur_shoulder_pan_joint'], 4.010228, places=3)    # the mock starts at vla_home

    def test_2_arm_power(self):
        st = self.call(self.power, ArmPower.Request(command=ArmPower.Request.STATUS))
        self.assertTrue(st.success and st.remote_control)
        self.assertEqual(st.robot_mode, 'POWER_OFF')
        on = self.call(self.power, ArmPower.Request(command=ArmPower.Request.POWER_ON, timeout_s=20.0), timeout=60)
        self.assertTrue(on.success, on.message)
        self.assertEqual(on.robot_mode, 'RUNNING')
        self.assertIn('powered up', on.message)

    def test_3_hand(self):
        r = self.call(self.hand_close, Trigger.Request())
        self.assertTrue(r.success, r.message)
        self.wait_for(lambda: self.hand_state and list(self.hand_state[-1].data[:4]) == [1.0] * 4
                      and max(self.hand_state[-1].data[4:]) > 0.99, 5, 'closed hand reported back by the fake')
        r = self.call(self.hand_open, Trigger.Request())
        self.assertTrue(r.success)
        self.wait_for(lambda: self.hand_state and max(self.hand_state[-1].data) < 0.01, 5, 'open hand')

    def _wave(self, return_to, before):
        phases = []
        goal = Wave.Goal(motion='wave', return_to=return_to, speed_scale=2.0, wiggle_fingers=True)
        fut = self.wave.send_goal_async(goal, feedback_callback=lambda fb: phases.append(fb.feedback.phase))
        self.wait_for(fut.done, 20, 'wave goal response')
        handle = fut.result()
        self.assertTrue(handle.accepted)
        moved = [False]

        def track():
            if max(abs(a - b) for a, b in zip(self.joints(), before)) > 0.3:
                moved[0] = True
            return res.done()
        res = handle.get_result_async()
        self.wait_for(track, 120, 'the wave to finish')
        r = res.result()
        self.assertEqual(r.status, GoalStatus.STATUS_SUCCEEDED, r.result.message)
        self.assertIn('moving', phases)
        self.assertTrue(moved[0], 'the arm never left the start pose during the wave')
        return r.result.message

    def test_4_wave(self):
        self.assertTrue(self.wave.wait_for_server(timeout_sec=60))
        import yaml
        poses = yaml.safe_load(open(get_package_share_directory('rd_arm') + '/config/poses.yaml'))['poses']
        home = self.joints()
        # 1. the wave, then MoveIt plans the return to the travel pose (a real plan through the keepout scene)
        msg = self._wave('travel', home)
        self.assertIn('returned to travel', msg)
        self.assertLess(max(abs(a - b) for a, b in zip(self.joints(), poses['travel'])), 0.05, 'not at the travel pose')
        # 2. from the travel pose a wave that asks for home goes back to where it started: the arm was stowed for
        #    driving, and home is behind the robot, outside its footprint
        msg = self._wave('home', self.joints())
        self.assertIn('returned to start', msg)
        self.assertLess(max(abs(a - b) for a, b in zip(self.joints(), poses['travel'])), 0.05, 'the stowed arm did not go back to the travel pose')
        # 3. the two planned moves by name: home, and back to the travel pose
        go_home = self.node.create_client(Trigger, '/arm/go_home')
        go_travel = self.node.create_client(Trigger, '/arm/go_travel')
        self.assertTrue(go_travel.wait_for_service(timeout_sec=10))
        r = self.call(go_home, Trigger.Request(), timeout=60)
        self.assertTrue(r.success, r.message)
        self.assertLess(max(abs(a - b) for a, b in zip(self.joints(), home)), 0.05, 'did not go home')
        r = self.call(go_travel, Trigger.Request(), timeout=60)
        self.assertTrue(r.success, r.message)
        self.assertLess(max(abs(a - b) for a, b in zip(self.joints(), poses['travel'])), 0.05, 'did not reach the travel pose')
        r = self.call(go_home, Trigger.Request(), timeout=60)
        self.assertTrue(r.success, r.message)

    def test_5_stream(self):
        r = self.call(self.stream, SetBool.Request(data=True))
        self.assertTrue(r.success, r.message)
        self.wait_for(lambda: 'forward_position_controller' in self.active_controllers(), 10, 'forward position controller')
        q0 = self.joints()
        target = list(q0)
        target[5] += 0.3
        self.cmds.clear()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0:
            self.joint_target.publish(Float64MultiArray(data=target))
            self.spin(0.1)
        self.assertAlmostEqual(self.q['ur_wrist_3_joint'], target[5], delta=0.02)
        rate = len(self.cmds) / 2.0
        self.assertGreater(rate, 40.0, f'command rate {rate:.0f} Hz')
        # a Cartesian target: 5 cm lower than where the tool is now, through IK
        t = self.tf.lookup_transform('ur_base_link', 'ur_tool0', rclpy.time.Time())
        p = PoseStamped()
        p.header.frame_id = 'ur_base_link'
        p.pose.position.x, p.pose.position.y, p.pose.position.z = t.transform.translation.x, t.transform.translation.y, t.transform.translation.z - 0.05
        p.pose.orientation = t.transform.rotation
        z0 = t.transform.translation.z
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3.0:
            p.header.stamp = self.node.get_clock().now().to_msg()
            self.pose_target.publish(p)
            self.spin(0.2)
        z1 = self.tf.lookup_transform('ur_base_link', 'ur_tool0', rclpy.time.Time()).transform.translation.z
        self.assertAlmostEqual(z1, z0 - 0.05, delta=0.015, msg=f'tool z {z0:.3f} -> {z1:.3f}')
        r = self.call(self.stream, SetBool.Request(data=False))
        self.assertTrue(r.success)
        self.wait_for(lambda: 'joint_trajectory_controller' in self.active_controllers(), 10, 'trajectory controller back')
        # home again from where the stream left the arm: back along the path it came by (rd_arm/retrace.py), not along
        # whatever a planner thinks of (which swung the real arm out wide after every place, 2026-12-01)
        import yaml
        vla_home = yaml.safe_load(open(get_package_share_directory('rd_arm') + '/config/poses.yaml'))['poses']['vla_home']
        self.assertGreater(max(abs(a - b) for a, b in zip(self.joints(), vla_home)), 0.2, 'the stream did not take the arm anywhere')
        go_home = self.node.create_client(Trigger, '/arm/go_home')
        self.assertTrue(go_home.wait_for_service(timeout_sec=10))
        seen = []
        watch = self.node.create_timer(0.05, lambda: seen.append(self.joints()))
        r = self.call(go_home, Trigger.Request(), timeout=60)
        watch.cancel()
        self.assertTrue(r.success, r.message)
        self.assertIn('back the way it came', r.message)
        self.assertLess(max(abs(a - b) for a, b in zip(self.joints(), vla_home)), 0.03, 'did not get home')
        # and on the way no joint went further from home than it was when it set off (no swinging out)
        start = seen[0]
        for q in seen:
            for i in range(6):
                self.assertLessEqual(abs(q[i] - vla_home[i]), abs(start[i] - vla_home[i]) + 0.05, f'joint {i} swung out on the way home')
        # out at a job again, and asked to stow for a drive: it backs out to home the way it came first, then stows
        r = self.call(self.stream, SetBool.Request(data=True))
        self.assertTrue(r.success, r.message)
        self.wait_for(lambda: 'forward_position_controller' in self.active_controllers(), 10, 'forward position controller')
        target = list(self.joints())
        target[0] += 0.4
        target[2] -= 0.3
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3.0:
            self.joint_target.publish(Float64MultiArray(data=target))
            self.spin(0.1)
        r = self.call(self.stream, SetBool.Request(data=False))
        self.assertTrue(r.success)
        travel = yaml.safe_load(open(get_package_share_directory('rd_arm') + '/config/poses.yaml'))['poses']['travel']
        seen = []
        watch = self.node.create_timer(0.05, lambda: seen.append(self.joints()))
        go_travel = self.node.create_client(Trigger, '/arm/go_travel')
        r = self.call(go_travel, Trigger.Request(), timeout=90)       # straight after the stream: the controller is asked again if it is not ready
        watch.cancel()
        self.assertTrue(r.success, r.message)
        self.assertLess(max(abs(a - b) for a, b in zip(self.joints(), travel)), 0.05, 'did not reach the travel pose')
        self.assertLess(min(max(abs(a - b) for a, b in zip(q, vla_home)) for q in seen), 0.05, 'it did not pass through home on the way to the travel pose')

    def test_6_a_move_asked_of_an_arm_in_freedrive_says_so(self):
        """In freedrive the trajectory controller is out, and a move was "rejected by the controller" with nothing to
        say why: the arm would not stow for 35 minutes (2026-12-02). It is refused in words, and goes once freedrive
        is off."""
        from std_msgs.msg import Bool
        free = []
        self.node.create_subscription(Bool, '/arm/freedrive_state', lambda m: free.append(m.data), 10)
        freedrive = self.node.create_client(SetBool, '/arm/freedrive')
        go_home = self.node.create_client(Trigger, '/arm/go_home')
        r = self.call(freedrive, SetBool.Request(data=True))
        self.assertTrue(r.success, r.message)
        self.wait_for(lambda: free and free[-1], 5, 'freedrive on')
        self.assertIn('freedrive_mode_controller', self.active_controllers())
        q0 = self.joints()
        t0 = time.monotonic()
        r = self.call(go_home, Trigger.Request(), timeout=60)
        self.assertFalse(r.success, r.message)
        self.assertIn('freedrive', r.message)
        self.assertLess(time.monotonic() - t0, 5.0, 'the refusal took as long as three tries at the controller')
        self.assertLess(max(abs(a - b) for a, b in zip(self.joints(), q0)), 0.01)
        r = self.call(freedrive, SetBool.Request(data=False))
        self.assertTrue(r.success, r.message)
        self.wait_for(lambda: not free[-1], 5, 'freedrive off')
        r = self.call(go_home, Trigger.Request(), timeout=90)          # asked at once: the state is out before the service answers
        self.assertTrue(r.success, r.message)

    def _gesture(self, motion, on_waiting=None, timeout=120):
        """Play one of the tail's gestures; returns (result message, phases, the fingers it set, the hand's lowest point,
        samples the hand spent inside the keep-out box or near the body)."""
        from rd_arm import gestures
        phases, curls, low, bad = [], [], [9.9], [0]
        self.servo_angles = []          # shapes with a sideways swing go to the hand as servo angles
        sub = self.node.create_subscription(Float32MultiArray, '/hand/curls', lambda m: curls.append(tuple(round(float(v), 2) for v in m.data)), 10)
        sub2 = self.node.create_subscription(Float32MultiArray, '/hand/offsets', lambda m: self.servo_angles.append([round(float(v), 1) for v in m.data]), 10)
        fut = self.wave.send_goal_async(Wave.Goal(motion=motion, return_to='start', speed_scale=1.0, wiggle_fingers=True),
                                        feedback_callback=lambda fb: phases.append(fb.feedback.phase))
        self.wait_for(fut.done, 20, 'gesture goal response')
        handle = fut.result()
        self.assertTrue(handle.accepted)
        res = handle.get_result_async()
        told = [False]

        def track():
            c = gestures.check(self.joints())
            low[0] = min(low[0], c['hand_low'])
            bad[0] += c['near_body'] > 0
            if on_waiting and not told[0] and 'waiting' in phases:
                told[0] = True
                on_waiting()
            return res.done()
        self.wait_for(track, timeout, f'{motion} to finish')
        self.node.destroy_subscription(sub)
        self.node.destroy_subscription(sub2)
        r = res.result()
        self.assertEqual(r.status, GoalStatus.STATUS_SUCCEEDED, r.result.message)
        return r.result.message, phases, curls, low[0], bad[0]

    def test_7_gestures(self):
        """The tail's gestures (rd_arm/gestures.py) through the Wave action: MoveIt plans there and back, the fingers
        are set on the way, the hand never comes near the body, and a touch is felt on the force sensor."""
        from geometry_msgs.msg import WrenchStamped
        self.assertTrue(self.wave.wait_for_server(timeout_sec=60))
        go_travel = self.node.create_client(Trigger, '/arm/go_travel')
        r = self.call(go_travel, Trigger.Request(), timeout=90)
        self.assertTrue(r.success, r.message)
        start = self.joints()
        # 1. thumbs up: a fist with the thumb out before the arm leaves, open again at the end, and back where it was
        msg, phases, curls, low, bad = self._gesture('thumbs_up')
        self.assertIn('thumbs_up', msg)
        self.assertIn('returned to start', msg)
        from rd_arm import gestures
        from rd_arm.hand_protocol import flex_abduct_to_offsets
        # the fist with the thumb straight and swung out to the side: servo angles, the thumb's two both turned the same way
        self.assertEqual(self.servo_angles[0], [round(v, 1) for v in flex_abduct_to_offsets((1, 1, 1, 0), (0, 0, 0, gestures.THUMB_SIDE))])
        self.assertEqual(self.servo_angles[0][6] + self.servo_angles[0][7], 40.0 * gestures.THUMB_SIDE)
        self.assertEqual(curls[-1], (0.0, 0.0, 0.0, 0.0))
        self.assertEqual([p for i, p in enumerate(phases) if i == 0 or phases[i - 1] != p], ['planning', 'moving', 'returning'])
        self.assertGreater(low, 0.9, 'the hand came down towards the body')
        self.assertEqual(bad, 0)
        self.assertLess(max(abs(a - b) for a, b in zip(self.joints(), start)), 0.05, 'not back at the travel pose')
        # 2. counting to two: the fingers one after the other
        # ... said aloud, and told to the rest of the robot for the LED panels (Bryan, 2026-12-13): "one" and "two" from
        # the voice (/say/mark, as each sounds), a cue on /arm/gesture_cue and a finger at each, all three together
        import json
        from std_msgs.msg import String
        said, cues, fingers = [], [], []
        subs = [self.node.create_subscription(String, '/say/mark', lambda m: said.append((time.monotonic(), json.loads(m.data)['text'])), 10),
                self.node.create_subscription(String, '/arm/gesture_cue', lambda m: cues.append((time.monotonic(), json.loads(m.data))), 10),
                self.node.create_subscription(Float32MultiArray, '/hand/curls', lambda m: fingers.append((time.monotonic(), tuple(round(float(v), 2) for v in m.data))), 10)]
        self.spin(1.0)
        msg, phases, curls, low, bad = self._gesture('count:2')
        for sub in subs:
            self.node.destroy_subscription(sub)
        seen = [c for i, c in enumerate(curls) if i == 0 or curls[i - 1] != c]
        self.assertEqual(seen, [(1.0, 1.0, 1.0, 1.0), (0.0, 1.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0)])
        self.assertNotIn('not said aloud', msg)
        self.assertEqual([w for _, w in said], ['one', 'two'])
        self.assertEqual([c for _, c in cues], [{'gesture': 'count', 'n': 1, 'of': 2, 'seconds': gestures.COUNT_EVERY},
                                                {'gesture': 'count', 'n': 2, 'of': 2, 'seconds': gestures.COUNT_EVERY + gestures.COUNT_END}])
        up = [next(t for t, c in fingers if c == shape) for shape in ((0.0, 1.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0))]
        for (word_at, word), (cue_at, _), finger_at in zip(said, cues, up):
            self.assertLess(abs(cue_at - word_at), 0.25, f'the panels\' "{word}" is not with the voice\'s')
            self.assertLess(abs(finger_at - word_at), 0.25, f'the finger for "{word}" is not with the word')
        self.assertAlmostEqual(said[1][0] - said[0][0], gestures.COUNT_EVERY, delta=0.15)
        # 3. a fist bump: it waits; a push on the force sensor and the fingers burst open
        wrench = self.node.create_publisher(WrenchStamped, '/ur5e/force_torque_sensor_broadcaster/wrench', 10)
        pushed = []

        def push():
            pushed.append(time.monotonic() + 1.6)             # after the sensor's reading at rest has been taken

        def burst():
            # the force sensor, which the simulator's does not stand in for (it says NaN, and the wave server passes
            # those over): nothing on it, and for 0.6 s a push, as long as a hand's
            for _ in range(5):
                m = WrenchStamped()
                m.wrench.force.x = 25.0 if pushed and pushed[0] < time.monotonic() < pushed[0] + 0.6 else 0.0
                wrench.publish(m)
            return False
        timer = self.node.create_timer(0.02, burst)
        t0 = time.monotonic()
        msg, phases, curls, low, bad = self._gesture('fist_bump', on_waiting=push)
        self.assertIn('waiting', phases)
        self.assertIn('fist_bump, touched', msg)             # not "nobody touched it"
        self.assertLess(time.monotonic() - t0, 12.0, 'it waited the whole ten seconds: the touch was not felt')
        self.assertEqual(curls[0], (1.0, 1.0, 1.0, 1.0))
        self.assertEqual(bad, 0)
        # 3b. receive: the palm held out; something laid in it and the hand closes on it and stays closed (that it is
        # felt at less force than a slap is test_gestures': the simulator's own zero samples thin a small force out)
        t0 = time.monotonic()
        del pushed[:]
        msg, phases, curls, low, bad = self._gesture('receive', on_waiting=push)
        self.node.destroy_timer(timer)
        self.assertIn('something was put in the hand', msg)
        self.assertLess(time.monotonic() - t0, 12.0, 'it waited the whole ten seconds: what was put in the hand was not felt')
        self.assertEqual(curls[0], (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(curls[-1], tuple(round(v, 2) for v in gestures.GRIP), 'the hand did not stay closed on it')
        self.assertEqual(bad, 0)
        # ... and the hand itself is still closed a second after the arm is back: every gesture ends by switching the
        # fingers' wiggle off, and the hand node's "off" used to open three fingers (Bryan, 2026-12-07)
        t1 = time.monotonic()
        self.wait_for(lambda: time.monotonic() - t1 > 1.5, 5, 'a moment after the gesture')
        self.assertEqual([round(float(v), 2) for v in self.hand_state[-1].data[:4]], [round(v, 2) for v in gestures.GRIP],
                         'the hand opened after Receive came back')
        # 3b'. deliver (Bryan, 2026-12-07): palm down with what it holds. Nobody taps: the fingers are asked nothing
        # and it comes back still holding. Tapped: the hand opens.
        grip = [round(v, 2) for v in gestures.GRIP]
        del pushed[:]
        msg, phases, curls, low, bad = self._gesture('deliver')
        self.assertIn('still holds what it has', msg)
        self.assertEqual((curls, bad), ([], 0))
        t1 = time.monotonic()
        self.wait_for(lambda: time.monotonic() - t1 > 1.5, 5, 'a moment after the gesture')
        self.assertEqual([round(float(v), 2) for v in self.hand_state[-1].data[:4]], grip, 'the hand let go with nobody tapping it')
        timer = self.node.create_timer(0.02, burst)
        t0 = time.monotonic()
        msg, phases, curls, low, bad = self._gesture('deliver', on_waiting=push)
        self.node.destroy_timer(timer)
        self.assertIn('tapped, and the hand opened', msg)
        self.assertLess(time.monotonic() - t0, 12.0, 'it waited the whole ten seconds: the tap was not felt')
        self.assertEqual((curls[0], curls[-1], bad), ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 0))
        self.wait_for(lambda: max(self.hand_state[-1].data[:4]) < 0.01, 5, 'the hand open after the tap')
        # 3c. MoveIt finds nothing in the way of any gesture, as the wave server asks it before the arm leaves (the
        # high five's first lower pose passed this file's point model and was refused on the robot: the forearm)
        from moveit_msgs.msg import RobotState
        from moveit_msgs.srv import GetStateValidity
        from sensor_msgs.msg import JointState as Joints
        validity = self.node.create_client(GetStateValidity, '/check_state_validity')
        for name in gestures.names():
            for seg in gestures.compile(name)['segments']:
                for q in seg['q'][::10] + [seg['q'][-1]]:
                    req = GetStateValidity.Request(group_name='ur_manipulator')
                    req.robot_state = RobotState(joint_state=Joints(name=UR, position=[float(v) for v in q]))
                    r = self.call(validity, req)
                    self.assertTrue(r.valid, f'{name} would hit: ' + ', '.join(sorted({c.contact_body_1 + ' and ' + c.contact_body_2 for c in r.contacts})))
        # 3d. a high five: slapped, the hand goes up and comes back
        timer = self.node.create_timer(0.02, burst)
        del pushed[:]
        msg, phases, curls, low, bad = self._gesture('high_five', on_waiting=push)
        self.node.destroy_timer(timer)
        self.assertIn('high_five, touched', msg)
        self.assertEqual(bad, 0)
        # 4. nobody there: an unknown gesture and a bad argument are refused in words, and nothing moves
        q0 = self.joints()
        for motion in ('count:9', 'point:left'):
            fut = self.wave.send_goal_async(Wave.Goal(motion=motion, return_to='start', speed_scale=1.0))
            self.wait_for(fut.done, 20, 'goal response')
            res = fut.result().get_result_async()
            self.wait_for(res.done, 20, 'the refusal')
            self.assertFalse(res.result().result.success)
            self.assertIn('motion:', res.result().result.message)
        self.assertLess(max(abs(a - b) for a, b in zip(self.joints(), q0)), 0.01)
        # 5. music: with a beat on /audio/beat (rd_audio's listener) the groove's sways take two beats each, and
        # the hand is at an end of its swing on the beats
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64MultiArray
        beat_pub = self.node.create_publisher(Float64MultiArray, '/audio/beat', 5)
        first_beat = time.time()
        timer = self.node.create_timer(0.2, lambda: beat_pub.publish(Float64MultiArray(data=[120.0, first_beat, 1.0])))
        wrist = []

        def on_joints(m):
            if 'ur_wrist_2_joint' in m.name:
                wrist.append((time.time(), m.position[list(m.name).index('ur_wrist_2_joint')]))
        sub = self.node.create_subscription(JointState, '/joint_states', on_joints, 50)
        self.spin(1.0)
        msg, phases, curls, low, bad = self._gesture('groove')
        self.node.destroy_timer(timer)
        self.node.destroy_subscription(sub)
        self.assertIn("on the beat, a sway every 1.00 s to the music's 120 BPM", msg)
        self.assertEqual(bad, 0)
        mid = gestures.POSES['hand_up'][4]
        ends = [wrist[i][0] for i in range(1, len(wrist) - 1)
                if abs(wrist[i][1] - mid) > 0.18 and abs(wrist[i][1] - mid) >= abs(wrist[i - 1][1] - mid) and abs(wrist[i][1] - mid) > abs(wrist[i + 1][1] - mid)]
        self.assertGreaterEqual(len(ends), 12, 'the swings of a ten second groove')
        off = [(t - first_beat + 0.25) % 0.5 - 0.25 for t in ends]
        self.assertLess(max(abs(o) for o in off), 0.08, f'the ends of the swings are not on the beats: {[round(o, 3) for o in off]}')
        self.assertLess(max(abs(a - b) for a, b in zip(self.joints(), q0)), 0.05, 'not back where it started')

    def test_8_mirror(self):
        """The mirror: the arm holds the hand up, and the fingers follow the hand the camera's tracker sees (a stand-in
        tracker here: the picture's first byte names the hand). No hand in view for a while, and the hand opens."""
        import json
        from sensor_msgs.msg import Image
        from std_msgs.msg import String
        self.assertTrue(self.wave.wait_for_server(timeout_sec=60))
        states = []
        self.node.create_subscription(String, '/mirror/state', lambda m: states.append(json.loads(m.data)), 10)
        cam = self.node.create_publisher(Image, '/camera/camera/color/image_raw', 10)
        t0 = [None]

        def show():
            # once the arm is up: a fist for 2.5 s, a thumbs up for 2.5 s, an open hand spread wide for 2.5 s, then nobody
            if t0[0] is None and 'moving' in phases_now:
                t0[0] = time.monotonic()
            t = time.monotonic() - t0[0] if t0[0] else -1.0
            code = 0 if t < 0 else 2 if t < 2.5 else 3 if t < 5.0 else 100 if t < 7.5 else 0
            m = Image(height=48, width=64, encoding='bgr8', step=64 * 3)
            m.data = bytes([code]) * (64 * 48 * 3)
            cam.publish(m)
        phases_now = []
        timer = self.node.create_timer(0.1, show)
        curls = []
        sub = self.node.create_subscription(Float32MultiArray, '/hand/curls', lambda m: curls.append(tuple(round(float(v), 2) for v in m.data)), 10)
        angles = []
        sub2 = self.node.create_subscription(Float32MultiArray, '/hand/offsets', lambda m: angles.append([round(float(v), 1) for v in m.data]), 10)
        fut = self.wave.send_goal_async(Wave.Goal(motion='mirror:12', return_to='start', speed_scale=1.0), feedback_callback=lambda fb: phases_now.append(fb.feedback.phase))
        self.wait_for(fut.done, 30, 'mirror goal response')
        self.assertTrue(fut.result().accepted)
        res = fut.result().get_result_async()
        self.wait_for(res.done, 90, 'the mirror to finish')
        self.node.destroy_timer(timer)
        self.node.destroy_subscription(sub)
        self.node.destroy_subscription(sub2)
        r = res.result()
        self.assertEqual(r.status, GoalStatus.STATUS_SUCCEEDED, r.result.message)
        self.assertIn('mirror', r.result.message)
        # the spread hand: the fingers open and swung apart, as servo angles (curls cannot say sideways)
        from rd_arm.hand_protocol import SPREAD_POSE
        self.assertIn(list(SPREAD_POSE), angles, angles[-3:])
        self.assertTrue(any(s['on'] and s.get('spread') == [1.0, 0.0, 1.0, 1.0] for s in states), states)
        seen = [c for i, c in enumerate(curls) if i == 0 or curls[i - 1] != c]
        whole = [c for c in seen if all(v in (0.0, 1.0) for v in c)]              # the smoothed steps between them left out
        self.assertEqual([c for i, c in enumerate(whole) if i == 0 or whole[i - 1] != c],
                         [(0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 0.0), (0.0, 0.0, 0.0, 0.0)], seen)
        self.assertTrue(any(s['on'] and s['hand'] for s in states), states)
        self.assertTrue(any(s['on'] and not s['hand'] and 'no hand' in s['note'] for s in states), states)
        self.wait_for(lambda: states and not states[-1]['on'], 5, 'the mirror to switch off')
        self.assertEqual(self.node.count_subscribers('/camera/camera/color/image_raw'), 0, 'the camera is still being read')


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        # -11: move_group's known segfault on shutdown (MoveIt 2.x); the tests above prove it was alive
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -6, -11, -15])
