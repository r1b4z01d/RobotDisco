"""Launch test: the Say server with the fake voice and no player speaks a sentence: /speaking goes true then
false, /mouth/audio chunks arrive at 25 Hz for the sentence's duration, the result reports the seconds,
and an interrupting goal cuts the first one short."""
import json
import time
import unittest

import launch
import launch_testing
import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from action_msgs.msg import GoalStatus
from launch_ros.actions import Node
from rclpy.action import ActionClient
from std_msgs.msg import Bool, Float32MultiArray, String

from rd_interfaces.action import Say


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    return launch.LaunchDescription([
        Node(package='rd_audio', executable='say_server', name='say_server', output='screen',
             parameters=[{'engine': 'fake', 'player': 'none', 'sink_watchdog': False, 'sink': ''}]),
        Node(package='rd_audio', executable='tempo', name='tempo', output='screen', parameters=[{'capture': 'none'}]),
        launch_testing.actions.ReadyToTest()]), {}


class TestSay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node('say_test')
        cls.speaking = []
        cls.chunks = []
        cls.node.create_subscription(Bool, '/speaking', lambda m: cls.speaking.append((time.monotonic(), m.data)), 10)
        cls.node.create_subscription(Float32MultiArray, '/mouth/audio', lambda m: cls.chunks.append(time.monotonic()), 50)
        cls.marks = []
        cls.node.create_subscription(String, '/say/mark', lambda m: cls.marks.append((time.monotonic(), json.loads(m.data))), 10)
        cls.text = cls.node.create_publisher(String, '/say_text', 10)
        cls.client = ActionClient(cls.node, Say, '/say')

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def say(self, text, interrupt=False, wait=True):
        fut = self.client.send_goal_async(Say.Goal(text=text, interrupt=interrupt))
        while not fut.done():
            rclpy.spin_once(self.node, timeout_sec=0.1)
        h = fut.result()
        self.assertTrue(h.accepted)
        res = h.get_result_async()
        if not wait:
            return res
        end = time.monotonic() + 30
        while not res.done() and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        return res.result()

    def test_1_speaks_with_mouth_feed(self):
        self.assertTrue(self.client.wait_for_server(timeout_sec=30))
        self.spin(1.0)
        text = 'hello there, I am robot disco'      # 29 chars -> ~1.7 s of fake speech
        r = self.say(text)
        self.assertEqual(r.status, GoalStatus.STATUS_SUCCEEDED, r.result.message)
        self.assertAlmostEqual(r.result.seconds, 29 * 0.06, delta=0.4)
        states = [s for _, s in self.speaking]
        self.assertEqual(states[:2], [True, False])
        self.assertGreater(len(self.chunks), 30)                 # 25 chunks a second
        span = self.chunks[-1] - self.chunks[0]
        self.assertAlmostEqual(span, 29 * 0.06, delta=0.4)

    def test_2_interrupt(self):
        self.speaking.clear()
        first = self.say('a very long sentence that keeps going on and on and on and on and on', wait=False)
        self.spin(0.5)
        r2 = self.say('stop', interrupt=True)
        self.assertEqual(r2.status, GoalStatus.STATUS_SUCCEEDED)
        end = time.monotonic() + 10
        while not first.done() and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        r1 = first.result()
        self.assertEqual(r1.status, GoalStatus.STATUS_ABORTED)
        self.assertEqual(r1.result.message, 'interrupted')
        self.assertLess(r1.result.seconds, 2.0)

    def test_2b_words_at_set_moments(self):
        """A timed sentence: each word is announced on /say/mark as it sounds, at the spacing asked for (the arm's
        Count moves a finger at each), and an ordinary sentence announces nothing."""
        self.marks.clear()
        self.speaking.clear()
        r = self.say('[[at 0]] one [[at 0.9]] two [[at 1.8]] three')
        self.assertEqual(r.status, GoalStatus.STATUS_SUCCEEDED, r.result.message)
        self.spin(0.3)
        self.assertEqual([m for _, m in self.marks], [{'text': w, 'n': i + 1, 'of': 3} for i, w in enumerate(('one', 'two', 'three'))])
        t = [at for at, _ in self.marks]
        self.assertAlmostEqual(t[1] - t[0], 0.9, delta=0.12)
        self.assertAlmostEqual(t[2] - t[1], 0.9, delta=0.12)
        started = next(at for at, on in self.speaking if on)
        self.assertLess(abs(t[0] - started), 0.25)                # the rig has no lead-in: "one" sounds as the clip starts
        self.assertAlmostEqual(r.result.seconds, 1.8 + 0.3, delta=0.5)
        self.marks.clear()
        self.say('hello there')
        self.spin(0.3)
        self.assertEqual(self.marks, [])

    def test_3_text_topic(self):
        self.speaking.clear()
        self.text.publish(String(data='hi'))
        end = time.monotonic() + 5
        while time.monotonic() < end and not any(s for _, s in self.speaking):
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.assertTrue(any(s for _, s in self.speaking))

    def test_4_tempo(self):
        """The tempo listener runs beside the Say server; with nothing to listen to (the rig) it says "no beat": 0."""
        from std_msgs.msg import Float32
        got = []
        sub = self.node.create_subscription(Float32, '/audio/bpm', lambda m: got.append(m.data), 10)
        end = time.monotonic() + 15
        while time.monotonic() < end and len(got) < 2:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.node.destroy_subscription(sub)
        self.assertEqual(got[:2], [0.0, 0.0])
        # its switch (the console's checkbox, latched): off, it says so on /audio/beat
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Bool, Float64MultiArray
        beats = []
        sub = self.node.create_subscription(Float64MultiArray, '/audio/beat', lambda m: beats.append(list(m.data)), 10)
        switch = self.node.create_publisher(Bool, '/audio/beat_enabled', QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE))
        for on, hears in ((False, -2.0), (True, -1.0)):
            switch.publish(Bool(data=on))
            end = time.monotonic() + 10
            while time.monotonic() < end and not (beats and beats[-1][2] == hears):
                rclpy.spin_once(self.node, timeout_sec=0.1)
            self.assertEqual(beats[-1], [0.0, 0.0, hears])
        self.node.destroy_subscription(sub)


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -6, -15])
