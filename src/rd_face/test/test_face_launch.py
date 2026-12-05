"""Launch test: the face headless. Frames come out on /face/image at the render rate; a mouth feed changes the
mouth; a recognised person (the debug topic) is greeted by name through the Say action and gets a wave; the
same person back within the cooldown gets a wink and no hello; a stranger, and a face with no name, get no hello.
Say and Wave are stub action servers inside the test that record their goals. A fake WLED on loopback (its
JSON layout over HTTP, a UDP socket) records the heart the panels get for a recognised person."""
import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import launch
import launch_testing
import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from launch_ros.actions import Node
from rclpy.action import ActionServer
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String

from rd_interfaces.action import Say, Wave


def _free_port(kind):
    s = socket.socket(socket.AF_INET, kind)
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


WLED_HTTP, WLED_UDP = _free_port(socket.SOCK_STREAM), _free_port(socket.SOCK_DGRAM)     # the fake WLED's ports, picked at import
WLED_JSON = {'info': {'leds': {'matrix': {'w': 32, 'h': 16}}},
             'state': {'seg': [{'id': 0, 'start': 0, 'stop': 16, 'startY': 0, 'stopY': 16},
                               {'id': 1, 'start': 16, 'stop': 32, 'startY': 0, 'stopY': 16}]}}


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    return launch.LaunchDescription([
        Node(package='rd_perception', executable='fake_cameras', name='fake_cameras', parameters=[{'cameras': ['scene']}]),
        Node(package='rd_face', executable='face', name='face', output='screen',
             parameters=[{'renderer': 'headless', 'image_topic': '/cameras/scene/image', 'face_id_enabled': False,
                          'greeting_wait': 1.0, 'greeting_cooldown': 3600.0, 'wave_cooldown': 0.0, 'wave_known_only': True,
                          'mouth_gestures': False, 'face_stick_seconds': 0.8, 'width': 540, 'height': 950,
                          'wled_host': '127.0.0.1', 'wled_http_port': WLED_HTTP, 'wled_udp_port': WLED_UDP, 'wled_heart_seconds': 0.6}]),
        launch_testing.actions.ReadyToTest()]), {}


class TestFace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node('face_test')
        cls.frames = []
        cls.said = []
        cls.waves = []
        cls.node.create_subscription(Image, '/face/image', lambda m: cls.frames.append((time.monotonic(), m)),
                                     QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT))
        cls.person = cls.node.create_publisher(String, '/face/debug_person', 10)
        cls.mouth = cls.node.create_publisher(Float32MultiArray, '/mouth/audio', 10)

        def say_cb(handle):
            cls.said.append(handle.request.text)
            handle.succeed()
            return Say.Result(success=True, message='done', seconds=0.1)

        def wave_cb(handle):
            cls.waves.append(handle.request.motion)
            handle.succeed()
            return Wave.Result(success=True, message='done', seconds=0.1)
        cls.say_srv = ActionServer(cls.node, Say, 'say', say_cb)
        cls.wave_srv = ActionServer(cls.node, Wave, 'wave', wave_cb)
        # the fake WLED: /json answers with a 32x16 matrix of two panels, the UDP socket keeps what the face sends
        cls.heart = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                data = json.dumps(WLED_JSON).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass
        cls.wled_http = HTTPServer(('127.0.0.1', WLED_HTTP), Handler)
        cls.wled_udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        cls.wled_udp.bind(('127.0.0.1', WLED_UDP))
        cls.wled_udp.settimeout(0.2)

        def recv():
            while True:
                try:
                    cls.heart.append(cls.wled_udp.recv(4096))
                except socket.timeout:
                    continue
                except OSError:
                    return
        threading.Thread(target=cls.wled_http.serve_forever, daemon=True).start()
        threading.Thread(target=recv, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.wled_http.shutdown()
        cls.wled_udp.close()
        cls.node.destroy_node()
        rclpy.shutdown()

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def wait_for(self, pred, seconds, what):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if pred():
                return
        self.fail('timed out waiting for ' + what)

    def test_1_renders(self):
        self.wait_for(lambda: len(self.frames) > 30, 30, 'face frames')
        t0, t1 = self.frames[-31][0], self.frames[-1][0]
        self.assertAlmostEqual(30 / (t1 - t0), 30.0, delta=12.0)
        m = self.frames[-1][1]
        self.assertEqual((m.height, m.width, m.encoding), (475, 270, 'bgr8'))

    def test_2_mouth_moves_with_audio(self):
        import numpy as np
        quiet = np.frombuffer(bytes(self.frames[-1][1].data), np.uint8).reshape(475, 270, 3)
        for _ in range(15):
            self.mouth.publish(Float32MultiArray(data=[0.9 * ((-1) ** i) for i in range(640)]))
            self.spin(0.04)
        loud = np.frombuffer(bytes(self.frames[-1][1].data), np.uint8).reshape(475, 270, 3)
        # the mouth line on this 270x475 canvas: eye centres at (280 + 77) / 4 = 89, the mouth (77 + 550) / 4 below, 246
        band_q = quiet[200:300].astype(int)
        band_l = loud[200:300].astype(int)
        self.assertGreater(np.abs(band_q - band_l).mean(), 1.0, 'the mouth region did not change with audio')

    def test_2b_a_gesture_asked_for_is_made(self):
        """/face/gesture: the mouth makes the gesture asked for (the idle gestures are off in this test), and goes back.
        A grin, which is a curl of the mouth's ends: the headless renderer draws no shape gestures, the GL one does."""
        import numpy as np
        gesture = self.node.create_publisher(String, '/face/gesture', 10)
        self.spin(1.5)                                       # the mouth is quiet again after the audio

        def band():
            return np.frombuffer(bytes(self.frames[-1][1].data), np.uint8).reshape(475, 270, 3)[200:300].astype(int)
        rest = band()

        def moved():                                         # pixels of the mouth band that are clearly not as at rest
            return int((np.abs(band() - rest).max(axis=2) > 40).sum())
        gesture.publish(String(data='moustache'))            # not a gesture: nothing happens
        self.spin(0.6)
        still = moved()
        gesture.publish(String(data='grin'))                 # 1.8 s: in, widest at 0.9 s, out
        self.spin(0.9)
        shaped = moved()
        self.spin(1.6)
        after = moved()
        print(f'mouth band pixels changed: unknown gesture {still}, grin {shaped}, afterwards {after}')
        self.assertLess(still, 150, 'the mouth moved for a gesture that does not exist')     # the last of the audio settling
        self.assertGreater(shaped, 1000, 'the mouth did not make the gesture asked for')
        self.assertLess(after, 150, 'the mouth did not go back to rest after the gesture')

    def test_3_greets_by_name_and_waves(self):
        self.said.clear()
        self.waves.clear()
        self.heart.clear()
        for _ in range(10):
            self.person.publish(String(data=json.dumps({'id': 'person_1', 'name': 'Bryan', 'score': 0.9})))
            self.spin(0.1)
        self.wait_for(lambda: self.said, 10, 'a hello')
        self.assertEqual(self.said[0], 'hello Bryan')
        self.wait_for(lambda: self.waves, 5, 'a wave')
        self.assertEqual(self.waves[0], 'wave')
        # the heart on the panels: DNRGB realtime frames (two packets per 512-LED frame), then the zero-timeout packet
        self.wait_for(lambda: self.heart and self.heart[-1] == bytes([4, 0, 0, 0, 0, 0, 0]), 5, 'the heart on the WLED panels')
        frames = [p for p in self.heart[:-1] if p[2:4] == bytes([0, 0])]
        self.assertGreaterEqual(len(frames), 2)     # a steady heart, sent again every quarter second for 0.6 s (it beat, and
                                                    # was sent far more often, until 2026-11-13: this wanted 5 and failed since)
        self.assertTrue(all(p[0] == 4 and p[1] == 2 for p in self.heart[:-1]))
        self.assertEqual(len(frames[0]), 4 + 480 * 3)
        self.assertTrue(any(frames[0][4:]), 'the frame is dark: no heart in it')
        self.spin(1.5)                      # the face loses the person (face_stick_seconds)

    def test_4_back_within_the_hour_gets_a_wink(self):
        self.said.clear()
        self.waves.clear()
        self.heart.clear()
        for _ in range(15):
            self.person.publish(String(data=json.dumps({'id': 'person_1', 'name': 'Bryan', 'score': 0.9})))
            self.spin(0.1)
        self.spin(1.0)
        self.assertEqual(self.said, [])
        self.assertEqual(self.waves, [])
        self.assertTrue(self.heart, 'someone the robot knows gets the heart with the wink too')
        self.spin(1.5)

    def test_5_no_hello_without_a_name(self):
        # hello is for someone the robot recognises and knows by a name a person gave them. A stranger gets none ...
        self.said.clear()
        self.waves.clear()
        self.heart.clear()
        for _ in range(40):
            self.person.publish(String(data=json.dumps({'box': [100, 100, 120, 160]})))     # seen, not identified
            self.spin(0.1)
        self.assertEqual(self.said, [], 'a stranger was greeted')
        self.assertEqual(self.waves, [])
        self.assertEqual(self.heart, [])
        self.spin(8.0)                            # the face is gone long enough to count as a new arrival
        # ... and neither does a face it has seen before and only numbered itself
        for _ in range(40):
            self.person.publish(String(data=json.dumps({'id': 'person_9', 'name': None, 'score': 0.8, 'box': [100, 100, 120, 160]})))
            self.spin(0.1)
        self.assertEqual(self.said, [], 'a face without a name was greeted')
        self.assertEqual(self.waves, [])

    def test_6_hello_switched_off(self):
        """greeting_enabled set on the running face (the Backdoor page's hello switch): someone it knows by name,
        seen for the first time, gets no hello, no wave and no heart; switched on again, the next one does."""
        from rcl_interfaces.msg import Parameter, ParameterValue
        from rcl_interfaces.srv import SetParameters
        put = self.node.create_client(SetParameters, '/face/set_parameters')
        self.assertTrue(put.wait_for_service(timeout_sec=10))

        def switch(on):
            fut = put.call_async(SetParameters.Request(parameters=[Parameter(name='greeting_enabled', value=ParameterValue(type=1, bool_value=on))]))
            rclpy.spin_until_future_complete(self.node, fut, timeout_sec=5.0)
            self.assertTrue(fut.result().results[0].successful)
        self.spin(8.0)                            # the last face is gone long enough to count as a new arrival
        switch(False)
        self.said.clear(); self.waves.clear(); self.heart.clear()
        for _ in range(40):
            self.person.publish(String(data=json.dumps({'id': 'person_2', 'name': 'Ada', 'score': 0.9})))
            self.spin(0.1)
        self.assertEqual((self.said, self.waves, self.heart), ([], [], []), 'greeted with the hello switched off')
        self.spin(8.0)
        switch(True)
        for _ in range(10):
            self.person.publish(String(data=json.dumps({'id': 'person_3', 'name': 'Grace', 'score': 0.9})))
            self.spin(0.1)
        self.wait_for(lambda: self.said, 10, 'a hello once it is switched on again')
        self.assertEqual(self.said[0], 'hello Grace')


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(proc_info, allowable_exit_codes=[0, -2, -6, -15])
