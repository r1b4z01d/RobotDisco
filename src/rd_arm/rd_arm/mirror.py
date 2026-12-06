"""Mirror: the camera watches a person's hand and the robot's hand copies its fingers.

    /mirror/enable  std_srvs/SetBool   on: start the hand tracker and copy; off: stop, and open the hand
    /mirror/state   std_msgs/String    JSON {on, hand, curls, spread, fps, note} once a second while it is on
    /hand/curls     out                the four curls, when a finger has moved
    /hand/offsets   out                the servo angles instead, while a finger is spread sideways (curls cannot say that)

Nothing runs while it is off: no camera subscription, no tracker. Switched on, the tracker (hand_tracker_worker.py,
MediaPipe's hand landmarker in its own venv) is started and fed the camera's colour picture, the newest one each time
it is ready for another. The hand nearest the camera is the one copied (rd_arm/hand_pose.py); when there is none for
`lost_sec` the robot's hand opens. It switches itself off `max_sec` after it was last switched on, so a caller that
dies does not leave the camera and the tracker running.

Only fingers move here. The arm is somebody else's: the wave server holds it up for the "mirror" gesture.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import SetBool

from . import hand_pose
from .hand_protocol import curls_spread_to_offsets

OPEN = [0.0, 0.0, 0.0, 0.0]


def rgb_of(m: Image):
    """The picture as contiguous RGB bytes (height, width, 3), or None for an encoding this does not read."""
    if m.encoding not in ("rgb8", "bgr8"):
        return None
    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
    return np.ascontiguousarray(a[:, :, ::-1] if m.encoding == "bgr8" else a)


class HandMirror(Node):
    def __init__(self):
        super().__init__("hand_mirror")
        home = Path(os.path.expanduser("~/.robot_face"))
        self.declare_parameter("image_topic", "/camera/camera/color/image_raw")
        # $RD_HANDTRACK_PYTHON / _WORKER / _MODEL: another tracker (the tests' stand-in)
        env = os.environ.get
        self.declare_parameter("python", env("RD_HANDTRACK_PYTHON") or str(home / "handtrack-venv/bin/python"))
        self.declare_parameter("worker", env("RD_HANDTRACK_WORKER") or str(Path(__file__).with_name("hand_tracker_worker.py")))
        self.declare_parameter("model", env("RD_HANDTRACK_MODEL") or str(home / "hand_landmarker.task"))
        self.declare_parameter("rate_hz", 15.0)          # pictures a second given to the tracker, at most
        self.declare_parameter("lost_sec", 1.5)          # no hand for this long: the robot's hand opens
        self.declare_parameter("max_sec", 180.0)         # switched on and not asked again for this long: off
        self.declare_parameter("start_timeout", 20.0)    # the tracker's first start loads its model
        self.cb = ReentrantCallbackGroup()
        self.curls_pub = self.create_publisher(Float32MultiArray, "/hand/curls", 10)
        self.offsets_pub = self.create_publisher(Float32MultiArray, "/hand/offsets", 10)
        self.state_pub = self.create_publisher(String, "/mirror/state", 10)
        self.create_service(SetBool, "/mirror/enable", self.on_enable, callback_group=self.cb)
        self._lock = threading.Lock()
        self._switch = threading.Lock()                  # one switch on or off at a time
        self.proc = None
        self.sub = None
        self.thread = None
        self.timer = None
        self.on = False
        self._frame = None
        self._have = threading.Event()
        self._until = 0.0
        self._widest = [0.0] * 4
        self._state = {"on": False, "hand": False, "curls": OPEN, "fps": 0.0, "note": ""}
        self.get_logger().info("hand mirror ready (off)")

    # ---- on and off
    def on_enable(self, req, res):
        with self._switch:
            if req.data:
                res.success, res.message = self.start()
            else:
                self.stop("switched off")
                res.success, res.message = True, "mirror off"
        return res

    def start(self) -> tuple[bool, str]:
        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self._until = time.monotonic() + float(g("max_sec"))
        if self.on:
            return True, "mirror on"
        for what, path in (("the hand tracker's Python", g("python")), ("the hand tracker", g("worker")), ("the hand tracker's model", g("model"))):
            if not os.path.exists(path):
                return False, f"{what} is not on this machine ({path}): run provision/setup_handtrack.sh"
        try:
            proc = subprocess.Popen([g("python"), g("worker"), "--model", g("model")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError as e:
            return False, f"the hand tracker did not start: {e}"
        first = []
        reader = threading.Thread(target=lambda: first.append(proc.stdout.readline()), daemon=True)
        reader.start()
        reader.join(float(g("start_timeout")))
        try:
            hello = json.loads(first[0]) if first and first[0] else {}
        except ValueError:
            hello = {}
        if not hello.get("ready"):
            proc.kill()
            return False, "the hand tracker did not start: " + str(hello.get("error") or ("no answer" if not first else "it stopped at once"))
        with self._lock:
            self.proc, self.on, self._frame = proc, True, None
            self._state = {"on": True, "hand": False, "curls": OPEN, "fps": 0.0, "note": "waiting for the camera"}
        self._have.clear()
        self._widest = [0.0] * 4
        self.sub = self.create_subscription(Image, g("image_topic"), self.on_image, qos_profile_sensor_data, callback_group=self.cb)
        self.thread = threading.Thread(target=self.run, args=(proc,), daemon=True)
        self.thread.start()
        self.timer = self.create_timer(1.0, self.tick, callback_group=self.cb)
        self.get_logger().info(f"mirror on (MediaPipe {hello.get('mediapipe', '?')})")
        return True, "mirror on"

    def stop(self, why: str):
        with self._lock:
            was, proc = self.on, self.proc
            self.on, self.proc = False, None
        if not was:
            return
        self._have.set()
        if self.sub is not None:
            self.destroy_subscription(self.sub)
            self.sub = None
        if self.timer is not None:
            self.destroy_timer(self.timer)
            self.timer = None
        if proc is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=3.0)
        self.thread = None
        self.curls_pub.publish(Float32MultiArray(data=OPEN))
        self._state = {"on": False, "hand": False, "curls": OPEN, "spread": OPEN, "fps": 0.0, "note": why}
        self.state_pub.publish(String(data=json.dumps(self._state)))
        # how far it read the fingers spread at most, to set hand_pose's angles for "wide" by
        self.get_logger().info(f"mirror off: {why}; the widest spread it read [index, middle, third, thumb]: {self._widest}")

    def tick(self):
        if self.on and time.monotonic() > self._until:
            with self._switch:
                self.stop("nobody asked for it any more")
            return
        self.state_pub.publish(String(data=json.dumps(self._state)))

    # ---- pictures in, fingers out
    def on_image(self, m: Image):
        with self._lock:
            self._frame = m                      # only the newest: the tracker takes one when it is ready for it
        self._have.set()

    def run(self, proc):
        steady, steady_spread = hand_pose.Steady(), hand_pose.Steady()
        period = 1.0 / max(1.0, float(self.get_parameter("rate_hz").value))
        lost_sec = float(self.get_parameter("lost_sec").value)
        last_hand = last_frame = time.monotonic()
        opened, times = True, []
        while self.on:
            t0 = time.monotonic()
            if not self._have.wait(0.5):
                if t0 - last_frame > 3.0:
                    self._state = {**self._state, "hand": False, "fps": 0.0, "note": "no pictures from the camera"}
                continue
            self._have.clear()
            with self._lock:
                m, self._frame = self._frame, None
            if m is None or not self.on:
                continue
            last_frame = t0
            rgb = rgb_of(m)
            if rgb is None:
                self._state = {**self._state, "note": f"the camera's picture is {m.encoding}, not rgb8 or bgr8"}
                continue
            try:
                proc.stdin.write(struct.pack("<III", m.width, m.height, int(t0 * 1000.0) & 0x7FFFFFFF) + rgb.tobytes())
                proc.stdin.flush()
                line = proc.stdout.readline()
                answer = json.loads(line) if line else None
            except (OSError, ValueError):
                answer = None
            if answer is None:
                if self.on:
                    threading.Thread(target=self._died, daemon=True).start()
                return
            hand = hand_pose.pick_hand(answer.get("hands"), m.width)
            now = time.monotonic()
            if hand is not None:
                try:
                    curls = hand_pose.finger_curls(hand["points"])
                    moved = [steady.update(curls), steady_spread.update(hand_pose.finger_spread(hand["points"], curls))]
                except ValueError:
                    moved = [None, None]
                last_hand, opened = now, False
                if moved[0] is not None or moved[1] is not None:
                    if any(steady_spread.sent or OPEN):      # a finger out sideways: only servo angles can say that
                        self.offsets_pub.publish(Float32MultiArray(data=curls_spread_to_offsets(steady.sent, steady_spread.sent)))
                        self._widest = [max(a, b) for a, b in zip(self._widest, steady_spread.sent)]
                    else:
                        self.curls_pub.publish(Float32MultiArray(data=steady.sent))
            elif not opened and now - last_hand > lost_sec:
                opened = True
                steady.reset()
                steady_spread.reset()
                self.curls_pub.publish(Float32MultiArray(data=OPEN))
            times = [t for t in times if t > now - 2.0] + [now]
            self._state = {"on": True, "hand": hand is not None, "curls": steady.sent or OPEN, "spread": steady_spread.sent or OPEN, "fps": round(len(times) / 2.0, 1),
                           "note": "" if hand is not None else "no hand in view (hold one up within about 1.3 m of the camera)"}
            spare = period - (time.monotonic() - t0)
            if spare > 0:
                time.sleep(spare)

    def _died(self):
        with self._switch:
            self.stop("the hand tracker stopped")


def main():
    rclpy.init()
    node = HandMirror()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        with node._switch:
            node.stop("shutting down")
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
