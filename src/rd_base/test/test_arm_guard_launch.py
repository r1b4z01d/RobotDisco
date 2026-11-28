"""Launch test: the arm guard and the velocity mux's lock, together.

Nothing reaches cmd_vel_raw while the arm is outside the footprint, while its position is unknown, or while the guard
is silent; commands pass when the arm is over the base, and under the override. The arm is a set of transforms the
test broadcasts (the guard reads the arm's link frames from TF).
"""
import json
import os
import time
import unittest

import launch
import launch_testing
import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped, TwistStamped
from launch_ros.actions import Node as LaunchNode
from std_msgs.msg import String
from std_srvs.srv import SetBool
from tf2_ros import TransformBroadcaster

from rd_base.arm_guard import ARM_FRAMES


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    share = get_package_share_directory('rd_base')
    mux = LaunchNode(package='twist_mux', executable='twist_mux',
                     parameters=[os.path.join(share, 'config', 'twist_mux.yaml'),
                                 {'locks.arm_out.topic': '/arm/outside_footprint', 'locks.arm_out.timeout': 1.0, 'locks.arm_out.priority': 255}],
                     remappings=[('/cmd_vel_out', '/cmd_vel_raw')])
    guard = LaunchNode(package='rd_base', executable='arm_guard', name='arm_guard', output='screen',
                       parameters=[{'override_seconds': 3.0}])
    return launch.LaunchDescription([mux, guard, launch_testing.actions.ReadyToTest()]), {}


class TestArmGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node('arm_guard_test')
        cls.out, cls.state = [], [None]
        cls.node.create_subscription(TwistStamped, '/cmd_vel_raw', cls.out.append, 10)
        cls.node.create_subscription(String, '/arm/footprint_state', lambda m: cls.state.__setitem__(0, json.loads(m.data)), 10)
        cls.cmd = cls.node.create_publisher(TwistStamped, '/cmd_vel_nav', 10)
        cls.tf = TransformBroadcaster(cls.node)
        cls.override = cls.node.create_client(SetBool, '/arm/drive_override')

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def _run(self, seconds, hand_x=None):
        """Command the base for `seconds`; with hand_x the arm's frames are broadcast, the hand at that x (it points up)."""
        self.out.clear()
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            now = self.node.get_clock().now().to_msg()
            if hand_x is not None:
                tfs = []
                for f in ARM_FRAMES:
                    t = TransformStamped()
                    t.header.stamp, t.header.frame_id, t.child_frame_id = now, 'base_link', f
                    # the link frames' tubes run along -x: start them forward of the centre so they stay over the base
                    t.transform.translation.x = 0.3 if f in ('ur_upper_arm_link', 'ur_forearm_link') else (hand_x if f == 'ur_tool0' else 0.0)
                    t.transform.translation.z = 1.0
                    t.transform.rotation.w = 1.0
                    tfs.append(t)
                self.tf.sendTransform(tfs)
            c = TwistStamped()
            c.header.stamp = now
            c.twist.linear.x = 0.2
            self.cmd.publish(c)
            rclpy.spin_once(self.node, timeout_sec=0.05)
        return len(self.out)

    def test_1_unknown_arm_locks_the_base(self):
        self.assertEqual(self._run(4.0), 0, 'commands passed with no arm transforms at all')
        self.assertIsNotNone(self.state[0], 'the guard publishes no state')
        self.assertTrue(self.state[0]['locked'] and not self.state[0]['known'])

    def test_2_arm_over_the_base_drives(self):
        self._run(1.5, hand_x=0.0)
        self.assertGreater(self._run(2.0, hand_x=0.0), 10, 'the base stays locked with the arm over the footprint')
        self.assertTrue(self.state[0]['known'] and not self.state[0]['locked'])

    def test_3_hand_outside_locks_it(self):
        self._run(1.0, hand_x=-0.9)                        # 30 cm behind the tail
        self.assertEqual(self._run(2.0, hand_x=-0.9), 0, 'the base drove with the hand outside the footprint')
        st = self.state[0]
        self.assertTrue(st['locked'] and st['part'] == 'hand' and st['by_m'] > 0.2, st)

    def test_4_override_then_back(self):
        self.assertTrue(self.override.wait_for_service(timeout_sec=10))
        fut = self.override.call_async(SetBool.Request(data=True))
        while not fut.done():
            self._run(0.1, hand_x=-0.9)
        self.assertTrue(fut.result().success)
        self.assertGreater(self._run(1.5, hand_x=-0.9), 5, 'the override did not free the base')
        self._run(3.0, hand_x=-0.9)                        # the override (3 s in this test) runs out
        self.assertEqual(self._run(1.5, hand_x=-0.9), 0, 'the base stayed free after the override ended')

    def test_5_silent_arm_locks_again(self):
        self._run(1.5, hand_x=0.0)
        self.assertGreater(self._run(1.0, hand_x=0.0), 3)
        self._run(2.5)                                     # the transforms stop: stale after a second
        self.assertEqual(self._run(1.5), 0, 'the base drove on transforms that had stopped')
