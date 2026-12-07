"""Launch test: the fake inference server + the runner + the mock arm + fake cameras. RunPolicy with
done_when=closed runs end to end: the arm streams toward the policy's drifting target, the hand closes
after the fake backend's N steps, the run ends 'done', the eval.json and the recorded episode exist."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import launch
import launch_testing
import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from std_msgs.msg import Float32MultiArray, String

from rd_interfaces.action import RunPolicy

TMP = Path(tempfile.mkdtemp())
os.environ['RD_EVALS_DIR'] = str(TMP / 'evals')       # the launched nodes inherit the test's environment
os.environ['RD_RECORD_ROOT'] = str(TMP / 'datasets')
os.environ['RD_MODELS_DIR'] = str(TMP / 'train')


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    rsp = IncludeLaunchDescription(PythonLaunchDescriptionSource(get_package_share_directory('rd_description') + '/launch/rsp.launch.py'),
                                   launch_arguments=[('sim_mode', 'true')])
    arm = IncludeLaunchDescription(PythonLaunchDescriptionSource(get_package_share_directory('rd_arm') + '/launch/arm.launch.py'),
                                   launch_arguments=[('sim_mode', 'true')])
    vla = IncludeLaunchDescription(PythonLaunchDescriptionSource(get_package_share_directory('rd_vla') + '/launch/vla.launch.py'),
                                   launch_arguments=[('backend', 'fake'), ('python', 'python3'), ('device', 'cpu'),
                                                     ('teleop', 'true'), ('teleop_debug_input', 'true'), ('fake_close_after', '8')])
    cams = Node(package='rd_perception', executable='fake_cameras', name='fake_cameras')
    return launch.LaunchDescription([rsp, arm, vla, cams, launch_testing.actions.ReadyToTest()]), {}


class TestVla(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node('vla_test')
        cls.q = {}
        cls.hand = []
        cls.node.create_subscription(JointState, '/joint_states', lambda m: cls.q.update(zip(m.name, m.position)), 10)
        cls.node.create_subscription(Float32MultiArray, '/hand/state', cls.hand.append, 10)
        cls.client = ActionClient(cls.node, RunPolicy, '/run_policy')

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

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

    def test_1_run_policy_until_the_grasp(self):
        self.assertTrue(self.client.wait_for_server(timeout_sec=90), 'run_policy server')
        self.wait_for(lambda: 'ur_wrist_3_joint' in self.q, 60, 'joint states')
        time.sleep(3.0)      # the arm's spawners, move_group and the fake server settle
        goal = RunPolicy.Goal(task='pick up tigger', checkpoint='demo_run', backend='fake', max_seconds=60.0,
                              home_first=True, record=True, landmark='dining-room', done_when='closed', still_seconds=1.0)
        feedback = []
        fut = self.client.send_goal_async(goal, feedback_callback=lambda fb: feedback.append(fb.feedback))
        self.wait_for(fut.done, 20, 'goal response')
        handle = fut.result()
        self.assertTrue(handle.accepted)
        res = handle.get_result_async()
        self.wait_for(res.done, 90, 'the run to end')
        r = res.result()
        self.assertEqual(r.status, GoalStatus.STATUS_SUCCEEDED, r.result.message)
        self.assertEqual(r.result.message, 'done')
        self.assertGreaterEqual(r.result.steps, 8 + 12)            # closed after 8 steps, held 1 s at 12 Hz
        self.assertIn('running', {f.phase for f in feedback})
        # the hand ended closed, the run has its eval.json and the recorded episode
        self.wait_for(lambda: self.hand and min(self.hand[-1].data[:4]) > 0.99, 5, 'closed hand')
        run_dir = Path(r.result.run_dir)
        self.assertEqual(run_dir.parent, TMP / 'evals')
        meta = json.loads((run_dir / 'eval.json').read_text())
        self.assertEqual(meta['ended'], 'done')
        self.assertEqual(meta['landmark'], 'dining-room')
        self.assertEqual(meta['successes'], 1)
        self.assertTrue((run_dir / 'steps.csv').is_file())
        episodes = list((TMP / 'datasets').glob('**/episode_000000.npz')) + list((TMP / 'datasets').glob('**/meta/info.json'))
        self.assertTrue(episodes, f'no recorded episode under {TMP / "datasets"}')

    def test_2_second_goal_times_out_cleanly(self):
        goal = RunPolicy.Goal(task='hold', checkpoint='', backend='fake', max_seconds=2.0, home_first=False, record=False)
        fut = self.client.send_goal_async(goal)
        self.wait_for(fut.done, 20, 'goal response')
        res = fut.result().get_result_async()
        self.wait_for(res.done, 30, 'the run to time out')
        self.assertEqual(res.result().result.message, 'timeout')

    def test_3_teleop_moves_the_arm_and_records_an_episode(self):
        """The SpaceMouse teleop with the rig's topic for a puck: enabled, a deflection moves the tool and a held
        button closes the hand; an episode recorded meanwhile holds the frames with the commanded pose as the action."""
        import numpy as np
        from geometry_msgs.msg import PoseStamped
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters
        from std_srvs.srv import SetBool, Trigger
        node = self.node
        targets = []
        node.create_subscription(PoseStamped, '/arm/target_pose', targets.append, 10)
        puck = node.create_publisher(Float32MultiArray, '/teleop/debug_input', 10)
        cmd = node.create_publisher(String, '/teleop/cmd', 20)
        states = []
        node.create_subscription(String, '/teleop/state', lambda m: states.append(json.loads(m.data)), 10)

        def call(srv_type, name, req):
            cl = node.create_client(srv_type, name)
            self.assertTrue(cl.wait_for_service(timeout_sec=30), name)
            f = cl.call_async(req)
            rclpy.spin_until_future_complete(node, f, timeout_sec=30)
            self.assertIsNotNone(f.result(), name)
            return f.result()

        def push(seconds, x=0.0, close=0.0):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                puck.publish(Float32MultiArray(data=[x, 0.0, 0.0, 0.0, 0.0, 0.0, close, 0.0]))
                rclpy.spin_once(node, timeout_sec=0.05)

        strings = lambda **kw: [Parameter(name=k, value=ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=v)) for k, v in kw.items()]  # noqa: E731
        call(SetParameters, '/vla_teleop/set_parameters', SetParameters.Request(parameters=strings(dataset='teleop_test', task='pick up tigger')))
        r = call(Trigger, '/teleop/episode/start', Trigger.Request())
        self.assertFalse(r.success, 'recording must not start while teleop is off')
        push(1.0, x=1.0)
        self.assertEqual(targets, [], 'the puck moved the arm while teleop was off')
        r = call(SetBool, '/teleop/enable', SetBool.Request(data=True))
        self.assertTrue(r.success, r.message)
        push(1.0)
        self.assertTrue(targets, 'no target pose while enabled')
        x0, q0 = targets[-1].pose.position.x, dict(self.q)
        r = call(Trigger, '/teleop/episode/start', Trigger.Request())
        self.assertTrue(r.success, r.message)
        self.hand.clear()
        push(3.0, x=1.0, close=1.0)
        # robot x = -puck x (the axis map); the target leads the tool by at most a step, so it moved with the arm
        self.assertLess(targets[-1].pose.position.x, x0 - 0.05, 'the target did not move along -x')
        self.assertGreater(max(abs(self.q[j] - q0[j]) for j in q0 if j.startswith('ur_')), 0.02, 'the arm did not follow')
        self.assertTrue(self.hand and max(self.hand[-1].data) > 0.5, 'the held button did not close the hand')
        r = call(Trigger, '/teleop/episode/save', Trigger.Request())
        self.assertTrue(r.success, r.message)
        # how the take went, said to the robot when it asks (rd_manager/after_run.py): the stars and the notes are for
        # this take, and reach its annotation whether it is on disk yet or still being written
        cmd.publish(String(data=json.dumps({'name': 'rating', 'args': {'stars': 4}})))
        cmd.publish(String(data=json.dumps({'name': 'notes', 'args': {'text': 'the grip  slipped once'}})))
        ep = TMP / 'datasets' / 'teleop_test' / 'episodes' / 'episode_000000.npz'
        self.wait_for(ep.exists, 30, 'the saved episode')
        notes = TMP / 'datasets' / 'teleop_test' / 'meta' / 'annotations.json'
        self.wait_for(lambda: notes.exists() and 'notes' in json.loads(notes.read_text()).get('0', {}), 15, "the take's notes in its annotation")
        a = json.loads(notes.read_text())['0']
        self.assertEqual((a['rating'], a['notes']), (4, 'the grip slipped once'))
        self.wait_for(lambda: states and states[-1].get('takes') == 1, 5, 'the count of saved takes in the teleop state')
        time.sleep(0.5)
        d = np.load(ep)
        n = d['action'].shape[0]
        self.assertGreaterEqual(n, 20)
        self.assertEqual(d['action'].shape, (n, 10)); self.assertEqual(d['observation.state'].shape, (n, 16))
        self.assertLess(d['action'][-1, 0], d['action'][0, 0] - 0.05)             # the commanded x, as recorded
        self.assertGreater(d['action'][-1, 6], d['action'][0, 6] + 0.5)           # the curls closing
        self.assertEqual({k for k in d.files if k.startswith('observation.images.')},
                         {'observation.images.scene', 'observation.images.wrist', 'observation.images.side'})
        self.assertTrue(call(SetBool, '/teleop/enable', SetBool.Request(data=False)).success)
        push(0.5, x=1.0)                       # what was already on its way arrives
        n_targets = len(targets)
        push(1.0, x=1.0)
        self.assertEqual(len(targets), n_targets, 'targets kept coming after teleop was switched off')

    def test_4_freedrive_records_where_the_arm_is(self):
        """Freedrive through the page's command channel: rd_arm switches the driver's freedrive controller in, the
        teleop stops streaming targets, and an episode recorded meanwhile stores the arm's actual pose as its action."""
        import json as _json
        import numpy as np
        from geometry_msgs.msg import PoseStamped
        from std_msgs.msg import Bool, String
        node = self.node
        states, free, targets = [], [], []
        node.create_subscription(String, '/teleop/state', lambda m: states.append(_json.loads(m.data)), 10)
        node.create_subscription(Bool, '/arm/freedrive_state', lambda m: free.append(m.data), 10)
        node.create_subscription(PoseStamped, '/arm/target_pose', targets.append, 10)
        cmd = node.create_publisher(String, '/teleop/cmd', 10)
        send = lambda _n, **a: cmd.publish(String(data=_json.dumps({'name': _n, 'args': a})))  # noqa: E731
        self.wait_for(lambda: bool(states), 20, 'the teleop state')
        self.wait_for(lambda: cmd.get_subscription_count() > 0, 10, 'the teleop to listen')
        send('dataset', name='freedrive_test'); send('task', text='hold')
        send('freedrive')
        self.wait_for(lambda: states[-1].get('freedrive') and free and free[-1], 20, 'freedrive on')
        targets.clear()
        send('rec')
        self.wait_for(lambda: states[-1]['recording'] and states[-1]['frames'] >= 12, 20, 'frames recorded in freedrive')
        self.assertEqual(targets, [], 'targets were streamed while the arm was in freedrive')
        send('save')
        ep = TMP / 'datasets' / 'freedrive_test' / 'episodes' / 'episode_000000.npz'
        self.wait_for(ep.exists, 30, 'the saved episode')
        time.sleep(0.5)
        d = np.load(ep)
        self.assertLess(float(np.abs(d['action'][:, :3] - d['observation.state'][:, :3]).max()), 0.01)   # the action is the pose it was at
        capture = _json.loads((TMP / 'datasets' / 'freedrive_test' / 'meta' / 'capture.json').read_text())
        self.assertEqual(capture['squares'], {'scene': 0.4, 'wrist': None, 'side': 0.3})
        send('freedrive')
        self.wait_for(lambda: not states[-1].get('freedrive') and not free[-1], 20, 'freedrive off')
        # Freedrive is what the arm says it is, and the off key ends it. The arm put in freedrive behind the teleop's
        # back (as after the teleop restarts with the arm in it: the deck showed nothing, 2026-12-02) shows as freedrive,
        # and "quit", the deck's off key, takes the arm out of it (it used to leave it limp).
        from std_srvs.srv import SetBool
        direct = node.create_client(SetBool, '/arm/freedrive')
        self.assertTrue(direct.wait_for_service(timeout_sec=10))
        fut = direct.call_async(SetBool.Request(data=True))
        self.wait_for(fut.done, 15, 'freedrive switched on at the arm itself')
        self.assertTrue(fut.result().success, fut.result().message)
        self.wait_for(lambda: states[-1].get('freedrive') and free[-1], 10, 'the teleop to show the freedrive it did not start')
        send('quit')
        self.wait_for(lambda: not states[-1].get('freedrive') and not free[-1], 20, 'the off key to end freedrive')


    def test_5_a_task_setting_off_has_its_model_loaded_before_the_run(self):
        """The server comes up with whichever model it served last; pickup and place use two, and each was loaded only
        when its run began, with the robot already at the landmark (2026-12-02). Named on /vla/prepare as the task
        sets off, it is loaded then."""
        from std_msgs.msg import String
        from rd_vla import wire
        pub = self.node.create_publisher(String, '/vla/prepare', 5)
        self.wait_for(lambda: pub.get_subscription_count() > 0, 10, 'the policy runner on /vla/prepare')

        def serving():
            c = wire.PolicyClient('127.0.0.1', 8777, timeout=3.0).connect()
            try:
                return c.info().get('checkpoint')
            finally:
                c.close()
        self.assertNotEqual(serving(), 'the_place_model')
        pub.publish(String(data='the_place_model'))
        self.wait_for(lambda: serving() == 'the_place_model', 15, 'the named model to be loaded without a run')
        # and the run that follows finds it there
        self.assertTrue(self.client.wait_for_server(timeout_sec=10))
        fut = self.client.send_goal_async(RunPolicy.Goal(task='place', checkpoint='the_place_model', max_seconds=20.0, home_first=False))
        self.wait_for(fut.done, 10, 'goal response')
        res = fut.result().get_result_async()
        self.wait_for(res.done, 60, 'the run')
        self.assertEqual(serving(), 'the_place_model')

    def test_6_a_run_ends_when_the_arm_is_put_in_freedrive(self):
        """Freedrive takes the arm from whatever is sending it targets. A run it was switched in under went on for its
        whole 75 s to an arm that followed nothing, and was reported as a timeout (2026-12-02)."""
        from std_srvs.srv import SetBool
        freedrive = self.node.create_client(SetBool, '/arm/freedrive')
        self.assertTrue(freedrive.wait_for_service(timeout_sec=10))
        self.assertTrue(self.client.wait_for_server(timeout_sec=10))
        fut = self.client.send_goal_async(RunPolicy.Goal(task='hold', checkpoint='', backend='fake', max_seconds=40.0, home_first=False, record=False))
        self.wait_for(fut.done, 10, 'goal response')
        res = fut.result().get_result_async()
        end = time.monotonic() + 4.0
        while time.monotonic() < end:                      # the run under way
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.assertFalse(res.done(), 'the run ended by itself before freedrive was switched on')
        t0 = time.monotonic()
        on = freedrive.call_async(SetBool.Request(data=True))
        self.wait_for(on.done, 15, 'freedrive on')
        self.assertTrue(on.result().success, on.result().message)
        self.wait_for(res.done, 15, 'the run to end')
        r = res.result().result
        self.assertLess(time.monotonic() - t0, 10.0)
        self.assertFalse(r.success)
        self.assertIn('freedrive', r.message)
        off = freedrive.call_async(SetBool.Request(data=False))
        self.wait_for(off.done, 15, 'freedrive off')
        self.assertTrue(off.result().success, off.result().message)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -6, -11, -15])
