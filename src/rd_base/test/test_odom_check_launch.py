"""Launch test: the odometry check on the rig's mock base, with wheels that are not the size the controller believes.

The test plays the world. The mock base's odometry is what the wheels report; the test turns it into where the robot
really is with a left wheel 1 % and a right wheel 3 % larger than believed, 4 % further apart, and gives both lidars the
scans they would see from there in a room (test/room.py). The check has to drive its two moves through the real
velocity path, find the three errors, write them to the calibration file, and want a restart before it goes on.
"""
import json
import math
import os
import sys
import tempfile
import time
import unittest

import launch
import launch_testing
import launch_testing.actions
import launch_testing.markers
import numpy as np
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from nav_msgs.msg import Odometry
from rcl_interfaces.srv import GetParameters
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

sys.path.insert(0, os.path.dirname(__file__))
from room import lidar_ranges  # noqa: E402

from rd_base.odom_check import MULTIPLIERS, chain_to, load_multipliers, save_multipliers, transform_matrix  # noqa: E402

LEFT, RIGHT, SEP = MULTIPLIERS
K_LEFT, K_RIGHT, K_SEP, WHEELS_APART = 1.01, 1.03, 1.04, 0.563       # the truth, and controllers.yaml's wheel_separation
STARTED_WITH = {LEFT: 1.0, RIGHT: 1.0, SEP: 0.99}                     # an earlier calibration the controller must be given
CAL_FILE = os.path.join(tempfile.mkdtemp(prefix='rd_odom_test_'), 'odom_calibration.yaml')


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    save_multipliers(CAL_FILE, STARTED_WITH, 'the test')
    os.environ['RD_ODOM_CALIBRATION'] = CAL_FILE              # read by base.launch.py, in this process, when it is included
    base = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(get_package_share_directory('rd_base') + '/launch/base.launch.py'),
        launch_arguments=[('sim_mode', 'true'), ('joystick', 'false'), ('collision_monitor', 'true'), ('battery', 'false')])
    return launch.LaunchDescription([base, launch_testing.actions.ReadyToTest()]), {}


class TestOdomCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = n = rclpy.create_node('odom_check_test')
        cls.state, cls.frames = [{}], {}
        cls.last, cls.truth, cls.odom_now = None, [0.0, 0.0, 0.0], None
        n.create_subscription(Odometry, '/diff_cont/odom', cls._on_odom, 50)
        n.create_subscription(String, '/odom_check/state', lambda m: cls.state.__setitem__(0, json.loads(m.data)), 10)
        static = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        n.create_subscription(TFMessage, '/tf_static', cls._on_static, static)
        cls.cmd = n.create_publisher(String, '/odom_check/cmd', 10)
        scan_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        cls.scans = {f: n.create_publisher(LaserScan, f'/{f}/scan_filtered', scan_qos) for f in ('rp_s1_lidar', 'rp_s2e_lidar')}
        cls.rng = np.random.default_rng(1)
        n.create_timer(0.1, cls._publish_scans)

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    @classmethod
    def _on_static(cls, m):
        for t in m.transforms:
            tr, q = t.transform.translation, t.transform.rotation
            cls.frames[t.child_frame_id] = (t.header.frame_id, transform_matrix((tr.x, tr.y, tr.z), (q.x, q.y, q.z, q.w)))

    @classmethod
    def _on_odom(cls, m):
        """Where the robot really is: each step of the odometry, taken back to wheel travel and redone with the real wheels."""
        q, p = m.pose.pose.orientation, m.pose.pose.position
        now = (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        cls.odom_now = now
        if cls.last is not None:
            dyaw = (now[2] - cls.last[2] + math.pi) % (2 * math.pi) - math.pi
            mid = cls.last[2] + dyaw / 2
            ds = (now[0] - cls.last[0]) * math.cos(mid) + (now[1] - cls.last[1]) * math.sin(mid)
            # what the controller believes its wheels are (the multipliers it was started with), against the truth
            dl = (ds - dyaw * WHEELS_APART * STARTED_WITH[SEP] / 2) * K_LEFT / STARTED_WITH[LEFT]
            dr = (ds + dyaw * WHEELS_APART * STARTED_WITH[SEP] / 2) * K_RIGHT / STARTED_WITH[RIGHT]
            ds, dyaw = (dl + dr) / 2, (dr - dl) / (WHEELS_APART * K_SEP)
            cls.truth[0] += ds * math.cos(cls.truth[2] + dyaw / 2)
            cls.truth[1] += ds * math.sin(cls.truth[2] + dyaw / 2)
            cls.truth[2] += dyaw
        cls.last = now

    @classmethod
    def _publish_scans(cls):
        stamp = cls.node.get_clock().now().to_msg()
        for frame, pub in cls.scans.items():
            mount = chain_to(cls.frames, frame)
            if mount is None:
                continue
            r, a0, inc = lidar_ranges(tuple(cls.truth), mount, noise=0.004, rng=cls.rng)
            m = LaserScan()
            m.header.frame_id, m.header.stamp = frame, stamp
            m.angle_min, m.angle_increment, m.angle_max = a0, inc, a0 + inc * (len(r) - 1)
            m.range_min, m.range_max = 0.1, 30.0
            m.ranges = [float(v) for v in r]
            pub.publish(m)

    def _wait(self, pred, seconds, what):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if pred():
                return
        self.fail(f'timed out waiting for {what}; the check says {self.state[0]}')

    def _send(self, **cmd):
        self.cmd.publish(String(data=json.dumps(cmd)))

    def _run(self, seconds, **cmd):
        """One move of the check, start to finish; its state at the end."""
        self._send(**cmd)
        self._wait(lambda: self.state[0].get('busy'), 10, f'the {cmd["cmd"]} to start')
        self._wait(lambda: not self.state[0].get('busy'), seconds, f'the {cmd["cmd"]} to finish')
        self.assertEqual(self.state[0]['phase'], 'done', self.state[0]['lines'])
        return self.state[0]

    def test_1_the_controller_is_given_the_calibration_file(self):
        self._wait(lambda: self.state[0].get('phase') and self.odom_now is not None and len(self.frames) > 3, 90, 'the base and the check')
        self.assertEqual(self.state[0]['live'], STARTED_WITH)
        self.assertFalse(self.state[0]['restart_needed'])
        get = self.node.create_client(GetParameters, '/diff_cont/get_parameters')
        self.assertTrue(get.wait_for_service(timeout_sec=20.0))
        fut = get.call_async(GetParameters.Request(names=list(MULTIPLIERS)))
        self._wait(fut.done, 10, "the wheel controller's parameters")
        self.assertEqual([round(v.double_value, 5) for v in fut.result().values], [STARTED_WITH[k] for k in MULTIPLIERS])

    def test_2_stop_ends_a_move(self):
        self._wait(lambda: self.cmd.get_subscription_count() > 0, 20, 'the check to listen')
        for _ in range(30):                                   # the collision monitor wants to have seen both lidars
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self._send(cmd='spin', turns=3, speed=0.5)
        self._wait(lambda: self.state[0].get('phase') == 'moving' and self.state[0]['progress'] > 0.03, 30, 'the spin to be under way')
        self._send(cmd='spin', turns=-3)                      # a second move is not heard while one runs
        self._send(cmd='stop')
        self._wait(lambda: self.state[0]['phase'] == 'aborted' and not self.state[0]['busy'], 5, 'the stop')
        self.assertEqual(self.state[0]['lines'][0], 'Stopped.')
        for _ in range(20):
            rclpy.spin_once(self.node, timeout_sec=0.1)
        at = self.odom_now
        for _ in range(10):
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.assertAlmostEqual(self.odom_now[2], at[2], delta=0.005)           # and the base stands
        self.assertEqual(self.state[0]['proposal'], {})

    def test_3_a_straight_run_and_a_spin_find_the_wheels(self):
        start = list(self.truth)
        s = self._run(60, cmd='straight', distance=1.0, speed=0.3)
        really = math.hypot(self.truth[0] - start[0], self.truth[1] - start[1])
        self.assertAlmostEqual(really, 1.02, delta=0.03)                       # it drove, about as far as asked
        self.assertAlmostEqual(abs(s['lidar_m']), really, delta=0.012, msg=s['lines'])
        self.assertEqual(s['proposal'], {})                                    # nothing is proposed before the tape is read
        self._send(cmd='taped', value=round(really, 3))
        self._wait(lambda: LEFT in self.state[0].get('proposal', {}), 5, 'a proposal from the taped distance')
        p = self.state[0]['proposal']
        self.assertAlmostEqual(p[LEFT], K_LEFT, delta=0.004, msg=self.state[0]['lines'])
        self.assertAlmostEqual(p[RIGHT], K_RIGHT, delta=0.004, msg=self.state[0]['lines'])

        s = self._run(120, cmd='spin', turns=1, speed=0.5)
        p = s['proposal']
        self.assertAlmostEqual(p[SEP], K_SEP, delta=0.004, msg=s['lines'])     # with the radius change counted in
        self.assertAlmostEqual(p[LEFT], K_LEFT, delta=0.003, msg=s['lines'])   # and the split redone over the real separation
        self.assertAlmostEqual(p[RIGHT], K_RIGHT, delta=0.003, msg=s['lines'])

        self._send(cmd='apply')
        self._wait(lambda: self.state[0].get('restart_needed'), 5, 'the file to be written')
        self.assertEqual(load_multipliers(CAL_FILE), p)
        self.assertEqual(self.state[0]['live'], STARTED_WITH)                  # the wheels still use what they started with
        before = self.odom_now
        self._send(cmd='straight', distance=0.5)                               # so nothing more is measured until a restart
        self._wait(lambda: 'restart the base' in ' '.join(self.state[0].get('lines', [])) and self.state[0]['phase'] == 'aborted', 5, 'the refusal')
        self.assertAlmostEqual(self.odom_now[0], before[0], delta=0.01)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -6, -15])
