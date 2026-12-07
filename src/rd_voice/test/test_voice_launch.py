"""Launch test: the voice node with no ears and no LLM (rules only) against rd_audio's Say server (fake
voice) and stub GoToLandmark / RunPolicy action servers in the test. "robot disco, pick up tigger" must
drive to the dining room, run the tigger policy with the landmark's task string, and say so. And Home Assistant
settings saved while it runs (the Backdoor page) are taken at /voice/reload_home, with no restart."""
import http.server
import json
import os
import tempfile
import threading
import time
import unittest

import launch
import launch_testing
import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from launch_ros.actions import Node
from rclpy.action import ActionServer
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger

from rd_interfaces.action import GoToLandmark, RunPolicy


VOICE_ENV = os.path.join(tempfile.mkdtemp(prefix="rd_voice_test_"), "voice.env")      # the node's settings file


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    return launch.LaunchDescription([
        Node(package='rd_audio', executable='say_server', name='say_server', output='screen',
             parameters=[{'engine': 'fake', 'player': 'none', 'sink_watchdog': False, 'sink': ''}]),
        Node(package='rd_voice', executable='voice', name='voice', output='screen',
             parameters=[{'ears_enabled': False, 'llm_enabled': False, 'llm_backend': 'none', 'volume_sink': ''}],
             additional_env={'RD_VOICE_ENV': VOICE_ENV, 'HASS_URL': '', 'HASS_TOKEN': '', 'HASS_ALIASES': ''}),
        launch_testing.actions.ReadyToTest()]), {}


class TestVoice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node('voice_test')
        cls.replies, cls.states, cls.nav_goals, cls.policy_goals, cls.speaking = [], [], [], [], []
        cls.node.create_subscription(String, '/voice/reply', lambda m: cls.replies.append(m.data), 10)
        cls.node.create_subscription(String, '/voice/state', lambda m: cls.states.append(m.data), 10)
        cls.node.create_subscription(Bool, '/speaking', lambda m: cls.speaking.append(m.data), 10)
        cls.text = cls.node.create_publisher(String, '/voice/text_in', 10)
        cls.prepared = []
        cls.node.create_subscription(String, '/vla/prepare', lambda m: cls.prepared.append(m.data), 10)

        def nav_cb(handle):
            cls.nav_goals.append(handle.request.landmark)
            time.sleep(0.5)
            handle.succeed()
            return GoToLandmark.Result(success=True, message='arrived')

        def policy_cb(handle):
            cls.policy_goals.append(handle.request)
            time.sleep(0.5)
            handle.succeed()
            return RunPolicy.Result(success=True, message='done', steps=30, seconds=2.5)
        cls.nav_srv = ActionServer(cls.node, GoToLandmark, 'go_to_landmark', nav_cb)
        cls.policy_srv = ActionServer(cls.node, RunPolicy, 'run_policy', policy_cb)

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def wait_for(self, pred, seconds, what):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if pred():
                return
        self.fail('timed out waiting for ' + what)

    def test_1_time_question(self):
        self.wait_for(lambda: self.states, 30, 'the voice node')
        self.text.publish(String(data='robot disco what time is it'))
        self.wait_for(lambda: self.replies, 15, 'a reply')
        self.assertRegex(self.replies[-1], r'\d')
        self.wait_for(lambda: True in self.speaking, 10, 'speech')

    def test_2_landmark_task(self):
        self.replies.clear()
        self.text.publish(String(data='robot disco, could you pick up tigger please'))
        self.wait_for(lambda: self.replies, 15, 'the task reply')
        self.assertEqual(self.replies[-1], 'Heading to the Dining Room to pick up tigger.')
        self.wait_for(lambda: self.nav_goals, 15, 'the navigation goal')
        self.assertEqual(self.nav_goals[-1], 'dining-room')
        # as the task sets off the policy runner is told which model it will want, so that it is loaded during the
        # drive and not with the robot standing at the landmark
        self.wait_for(lambda: self.prepared, 5, 'the model named to the policy runner as the task sets off')
        self.assertEqual(self.prepared[-1], 'tigger_1_merged_smolvla_1')
        self.assertFalse(self.policy_goals, 'the model is named before the run is asked for')
        self.wait_for(lambda: self.policy_goals, 15, 'the policy goal')
        g = self.policy_goals[-1]
        self.assertEqual(g.task, 'Grab and hold tigger')
        self.assertEqual(g.checkpoint, 'tigger_1_merged_smolvla_1')
        self.assertEqual(g.done_when, 'closed')
        self.assertEqual(g.landmark, 'dining-room')

    def test_3_ignores_talk_without_the_wake_phrase(self):
        self.replies.clear()
        self.text.publish(String(data='what time is it'))
        end = time.monotonic() + 3
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.assertEqual(self.replies, [])

    def test_4_home_assistant_settings_are_taken_without_a_restart(self):
        calls = []

        class House(http.server.BaseHTTPRequestHandler):
            def _send(self, body):
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def do_GET(self):
                self._send([{"entity_id": "light.den_lamp", "state": "off", "attributes": {"friendly_name": "Den Lamp"}}])

            def do_POST(self):
                calls.append((self.path, self.headers.get("Authorization"), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                self._send([])

            def log_message(self, *a):
                pass

        house = http.server.ThreadingHTTPServer(("127.0.0.1", 0), House)
        threading.Thread(target=house.serve_forever, daemon=True).start()
        try:
            self.replies.clear()
            self.text.publish(String(data='robot disco turn on the reading lamp'))
            self.wait_for(lambda: self.replies, 10, 'the answer with no Home Assistant set')
            self.assertIn("isn't connected", self.replies[-1])

            from rd_voice import home_config
            home_config.save(f"http://127.0.0.1:{house.server_port}", "tok-123", {"reading lamp": "light.den_lamp"}, file=home_config.Path(VOICE_ENV))
            reload = self.node.create_client(Trigger, '/voice/reload_home')
            self.assertTrue(reload.wait_for_service(timeout_sec=10))
            fut = reload.call_async(Trigger.Request())
            self.wait_for(fut.done, 10, 'the reload')
            self.assertTrue(fut.result().success, fut.result().message)
            self.assertIn('1 custom names', fut.result().message)
            self.assertNotIn('tok-123', fut.result().message)

            self.wait_for(lambda: self.speaking and not self.speaking[-1], 10, 'the first answer to be said')
            self.replies.clear()
            self.text.publish(String(data='robot disco turn on the reading lamp'))
            self.wait_for(lambda: self.replies, 10, 'the answer with Home Assistant set')
            self.assertEqual(self.replies[-1], 'Okay, Den Lamp on.')
            self.assertEqual(calls, [('/api/services/light/turn_on', 'Bearer tok-123', {'entity_id': 'light.den_lamp'})])
        finally:
            house.shutdown()

    def test_5_asks_how_a_run_went_and_takes_the_answer_without_the_wake_phrase(self):
        """The manager asks on /voice/debrief; the rating and the notes come back on /voice/debrief_result as they are
        given, said with no wake phrase. An order with the wake phrase ends the question and is carried out."""
        got = []
        self.node.create_subscription(String, '/voice/debrief_result', lambda m: got.append(json.loads(m.data)), 10)
        ask = self.node.create_publisher(String, '/voice/debrief', 10)
        self.wait_for(lambda: ask.get_subscription_count() > 0, 10, 'the voice node on /voice/debrief')
        self.wait_for(lambda: self.speaking and not self.speaking[-1], 15, 'the earlier answer to be said')

        def answer(text, what):
            self.states.clear()
            self.wait_for(lambda: 'listening' in self.states, 20, what)
            self.text.publish(String(data=text))

        self.states.clear()
        ask.publish(String(data=json.dumps({'id': 'run-1', 'about': 'run'})))
        self.wait_for(lambda: 'listening' in self.states, 20, 'the question to be asked and the answer waited for')
        self.replies.clear()
        self.text.publish(String(data='Four.'))
        self.wait_for(lambda: got, 10, 'the rating')
        self.assertEqual(got[0], {'id': 'run-1', 'rating': 4})
        answer('The grip slipped once.', 'the notes to be asked for')
        self.wait_for(lambda: any(g.get('done') for g in got), 15, 'the end of the exchange')
        self.assertEqual(got[1], {'id': 'run-1', 'notes': 'The grip slipped once.'})
        self.assertEqual(got[-1], {'id': 'run-1', 'done': True, 'ended': 'rated', 'rating': 4, 'notes': 'The grip slipped once.'})
        self.assertEqual(self.replies, [], 'an answer is not a command: the brain is not asked')

        got.clear()
        self.states.clear()
        ask.publish(String(data=json.dumps({'id': 'take-2', 'about': 'episode'})))
        self.wait_for(lambda: 'listening' in self.states, 30, 'the second question')
        self.text.publish(String(data='robot disco what time is it'))
        self.wait_for(lambda: any(g.get('done') for g in got), 10, 'the question to end')
        self.assertEqual(got[-1]['ended'], 'cancelled')
        self.assertIsNone(got[-1]['rating'])
        self.wait_for(lambda: self.replies, 15, 'the order to be answered')
        self.assertRegex(self.replies[-1], r'\d')


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -6, -15])
