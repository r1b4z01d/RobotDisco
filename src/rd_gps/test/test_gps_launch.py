"""rd_gps's launch in the simulator's mode (no receiver, no driver): /gps/state says there is no receiver, and follows
a GPSFix when one is published as the driver would."""
import json
import time
import unittest

import launch
import launch_testing
import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from gps_msgs.msg import GPSFix, GPSStatus
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from std_msgs.msg import String


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    gps = IncludeLaunchDescription(PythonLaunchDescriptionSource(get_package_share_directory('rd_gps') + '/launch/gps.launch.py'),
                                   launch_arguments=[('sim_mode', 'true')])
    return launch.LaunchDescription([gps, launch_testing.actions.ReadyToTest()]), {}


class TestGps(unittest.TestCase):
    def test_state(self):
        rclpy.init()
        node = rclpy.create_node('gps_test')
        try:
            states = []
            node.create_subscription(String, '/gps/state', lambda m: states.append(json.loads(m.data)), 5)
            pub = node.create_publisher(GPSFix, '/gps/gpsfix', 5)

            def wait(pred, seconds, what):
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    rclpy.spin_once(node, timeout_sec=0.1)
                    if pred():
                        return
                self.fail('timed out waiting for ' + what + f': {states[-2:]}')
            wait(lambda: states and states[-1]['label'] == 'no receiver', 20, 'the state without a receiver')
            m = GPSFix(latitude=10.5, longitude=20.25, altitude=30.0, err_horz=0.02, err_vert=0.03, hdop=0.8, speed=0.1)
            m.status.status, m.status.satellites_used, m.status.satellites_visible = GPSStatus.STATUS_RTK_FIX, 21, 25
            timer = node.create_timer(0.2, lambda: pub.publish(m))
            wait(lambda: states[-1]['fix'] == 'rtk_fixed', 10, 'the fix')
            s = states[-1]
            self.assertEqual((s['receiver'], s['satellites'], s['lat'], s['lon'], s['h_err']), (True, 21, 10.5, 20.25, 0.02))
            node.destroy_timer(timer)
            wait(lambda: states[-1]['label'] == 'no receiver', 10, 'the receiver to count as gone when its messages stop')
        finally:
            node.destroy_node()
            rclpy.shutdown()
