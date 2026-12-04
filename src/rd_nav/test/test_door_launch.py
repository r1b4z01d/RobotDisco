"""Launch test in the loopback simulator: a goal on the far side of a doorway is reached through the door pass.

The world is two rooms with an 85 cm door between them (a map made here). A pose goal sent to `navigate_with_doors`
has to bring the robot to the door, line it up on the door's axis from what the lidar scan shows, take it through
square and centred, and go on to the goal with Nav2.
"""
import math
import os
import tempfile
import time
import unittest

import numpy as np

MAPS = tempfile.mkdtemp(prefix='rd_door_maps_')
RES, W, H = 0.05, 160, 120                         # 8 m x 6 m
WALL_X, DOOR_Y, OPENING = 4.0, 3.0, 0.85
_img = np.full((H, W), 254, dtype=np.uint8)
_img[:3, :] = _img[-3:, :] = 0
_img[:, :3] = _img[:, -3:] = 0
_c = int(round(WALL_X / RES))
_img[:, _c - 1:_c + 2] = 0                         # the wall between the rooms, three cells thick
_lo, _hi = int(round((DOOR_Y - OPENING / 2) / RES)), int(round((DOOR_Y + OPENING / 2) / RES))
_img[_lo:_hi, _c - 1:_c + 2] = 254                 # the door
with open(os.path.join(MAPS, 'door.pgm'), 'wb') as _f:
    _f.write(f'P5\n{W} {H}\n255\n'.encode() + _img[::-1].tobytes())
with open(os.path.join(MAPS, 'door.yaml'), 'w') as _f:
    _f.write(f'image: door.pgm\nmode: trinary\nresolution: {RES}\norigin: [0.0, 0.0, 0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
with open(os.path.join(MAPS, 'active_map'), 'w') as _f:
    _f.write('door')
# the door pass's settings file (rd_nav/door_config.py): the switch on (robot.yaml has it off) and a speed of its own
DOOR_FILE = os.path.join(MAPS, 'door_pass.yaml')
with open(DOOR_FILE, 'w') as _f:
    _f.write('door_pass: true\ndoor_speed: 0.13\n')

import launch  # noqa: E402
import launch_testing  # noqa: E402
import launch_testing.actions  # noqa: E402
import launch_testing.markers  # noqa: E402
import pytest  # noqa: E402
import rclpy  # noqa: E402
from action_msgs.msg import GoalStatus  # noqa: E402
from ament_index_python.packages import get_package_share_directory  # noqa: E402
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped  # noqa: E402
from launch.actions import IncludeLaunchDescription  # noqa: E402
from launch.launch_description_sources import PythonLaunchDescriptionSource  # noqa: E402
from nav2_msgs.action import NavigateToPose  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from tf2_ros import Buffer, TransformListener  # noqa: E402


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    os.environ['RD_DOOR_CONFIG'] = DOOR_FILE       # the navigation launch takes the door pass's settings from this file
    os.environ['RD_MAPS_DIR'] = MAPS               # the launch files and every node they start read the maps from here;
    share = get_package_share_directory('rd_nav')  # taken away again when the test is over (other tests share this process)
    sim = IncludeLaunchDescription(PythonLaunchDescriptionSource(share + '/launch/loopback_sim.launch.py'))
    nav = IncludeLaunchDescription(PythonLaunchDescriptionSource(share + '/launch/navigation.launch.py'),
                                   launch_arguments=[('use_sim_time', 'true'), ('tag_corrector', 'false')])
    return launch.LaunchDescription([sim, nav, launch_testing.actions.ReadyToTest()]), {}


def _pose(node, cls, x, y, yaw):
    m = cls()
    m.header.frame_id = 'map'
    m.header.stamp = node.get_clock().now().to_msg()
    p = m.pose.pose if cls is PoseWithCovarianceStamped else m.pose
    p.position.x, p.position.y = float(x), float(y)
    p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    if cls is PoseWithCovarianceStamped:
        m.pose.covariance[0] = m.pose.covariance[7] = m.pose.covariance[35] = 0.01
    return m


class TestDoor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node('door_test', parameter_overrides=[rclpy.Parameter('use_sim_time', value=True)])
        cls.tf = Buffer()
        cls.tfl = TransformListener(cls.tf, cls.node)
        cls.initialpose = cls.node.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        cls.client = ActionClient(cls.node, NavigateToPose, '/navigate_with_doors')
        cls.is_active = cls.node.create_client(Trigger, '/lifecycle_manager_navigation/is_active')

    @classmethod
    def tearDownClass(cls):
        os.environ.pop('RD_MAPS_DIR', None)
        os.environ.pop('RD_DOOR_CONFIG', None)
        cls.node.destroy_node()
        rclpy.shutdown()

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def pose(self):
        t = self.tf.lookup_transform('map', 'base_footprint', rclpy.time.Time()).transform
        q = t.rotation
        return t.translation.x, t.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))

    def wait_for(self, pred, seconds, what):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.2)
            try:
                if pred():
                    return
            except Exception:  # noqa: BLE001 - TF not there yet
                pass
        self.fail('timed out waiting for ' + what)

    def test_1_comes_up(self):
        self.assertTrue(self.client.wait_for_server(timeout_sec=90), 'the navigate_with_doors server')
        self.assertTrue(self.is_active.wait_for_service(timeout_sec=60), 'nav2 lifecycle manager')
        self.spin(2.0)

        def placed():
            self.initialpose.publish(_pose(self.node, PoseWithCovarianceStamped, 1.6, 1.2, 0.3))
            self.spin(0.5)
            return abs(self.pose()[0] - 1.6) < 0.1
        self.wait_for(placed, 30, 'the simulator to take the initial pose')

        def nav2_active():
            fut = self.is_active.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(self.node, fut, timeout_sec=2.0)
            return fut.done() and fut.result().success
        self.wait_for(nav2_active, 120, 'Nav2 to be active')
        self.spin(1.0)

    def test_1b_settings_file_reaches_the_node(self):
        """The file's values are the landmark server's parameters: what it has, and the node's own for the rest."""
        from rcl_interfaces.srv import GetParameters
        get = self.node.create_client(GetParameters, '/go_to_landmark/get_parameters')
        self.assertTrue(get.wait_for_service(timeout_sec=10))
        fut = get.call_async(GetParameters.Request(names=['door_pass', 'door_speed', 'door_run_up']))
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=5.0)
        v = fut.result().values
        self.assertEqual((v[0].bool_value, round(v[1].double_value, 3), round(v[2].double_value, 3)), (True, 0.13, 1.9))

    def test_2_through_the_door_straight_on(self):
        goal = (6.6, 4.6, 0.5)                    # the other room, up and to the side: the route crosses the door at a slant
        fut = self.client.send_goal_async(NavigateToPose.Goal(pose=_pose(self.node, PoseStamped, *goal)))
        self.wait_for(fut.done, 10, 'the goal to be taken')
        handle = fut.result()
        self.assertTrue(handle.accepted)
        res = handle.get_result_async()
        track, end = [], time.monotonic() + 240
        while not res.done() and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            try:
                track.append(self.pose())
            except Exception:  # noqa: BLE001
                pass
        self.assertTrue(res.done(), 'the goal did not end')
        self.assertEqual(res.result().status, GoalStatus.STATUS_SUCCEEDED)
        x, y, _yaw = self.pose()
        self.assertLess(math.hypot(x - goal[0], y - goal[1]), 0.35, f'ended at ({x:.2f}, {y:.2f})')
        # while any of the robot was in the doorway (its nose reaches the wall with its centre 0.45 m before it, its tail
        # leaves with the centre 0.6 m beyond): centred in the door and square to it
        inside = [(px, py, pyaw) for px, py, pyaw in track if WALL_X - 0.45 <= px <= WALL_X + 0.6]
        self.assertGreater(len(inside), 20, 'the robot was never seen in the doorway')
        off = max(abs(py - DOOR_Y) for _px, py, _pyaw in inside)
        skew = max(abs(math.degrees(pyaw)) for _px, _py, pyaw in inside)
        print(f'in the doorway: at most {off * 100:.1f} cm off the middle and {skew:.1f} deg off square ({len(inside)} samples)')
        self.assertLess(off, 0.05)
        self.assertLess(skew, 3.5)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        os.environ.pop('RD_MAPS_DIR', None)
        os.environ.pop('RD_DOOR_CONFIG', None)
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -6, -15])
