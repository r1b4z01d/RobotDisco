"""The AmazingHand as ROS 2 topics and services (the only client of the hand on the robot).

  sub  /hand/curls    std_msgs/Float32MultiArray [index, middle, pinky, thumb] in 0..1   (policies, teleop)
  sub  /hand/offsets  std_msgs/Float32MultiArray 8 per-servo degrees                   (the manager's Hand tab)
  pub  /hand/state    std_msgs/Float32MultiArray [commanded curls x4, reported flex x4 (or the commanded again)]
  srv  /hand/open, /hand/close   std_srvs/Trigger
  srv  /hand/wiggle              std_srvs/SetBool   the greeting's finger wiggle (v1 hand_wiggle.py) on/off
  srv  /hand/reconnect           std_srvs/Trigger   re-probe the firmware

The link is UDP with a liveness probe; a dead hand is an error at connect and counted send errors afterwards
(diagnostic in /hand/state's layout label). While the hand does not answer it is asked again every few seconds: it is
on the arm's tool supply, which is switched and cycled, and this node may well start before it (2026-12-01: the arm unit
was restarted with the hand off, the one probe failed, and every command was dropped until someone called
/hand/reconnect). Address and port from robot.yaml (RD__hand__ip in the rig).

A hand that still has not answered a minute after a start, with its 12 V on, has its supply cycled by this node itself
(Bryan, 2026-12-07; the rules are in hand_recovery.py): it asks /hand/power_cycle, the one place that sets the tool
voltage. A start is this node's own or the arm seen coming up; `auto_recover: false` switches it off.
"""
from __future__ import annotations
from rd_bringup.process import exit_with_parent

import math
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, MultiArrayDimension, String
from std_srvs.srv import SetBool, Trigger

from rd_bringup import config

from .hand_link import HandLink
from .hand_recovery import CYCLE, GAVE_UP, Recovery
from .hand_protocol import DEFAULT_SPEED, curls_to_offsets, offsets_to_curls

HAND_VOLTAGE = 12            # the hand's supply as the arm reports it (freedrive.py sets it, and nothing else ever)


class HandNode(Node):
    def __init__(self):
        super().__init__("hand")
        self.declare_parameter("host", str(config.get("hand.ip")))
        self.declare_parameter("port", int(config.get("hand.ports.udp", 8766)))
        self.declare_parameter("speed", DEFAULT_SPEED)
        self.declare_parameter("state_rate_hz", 10.0)
        self.declare_parameter("probe_timeout", 12.0)
        self.declare_parameter("retry_sec", 4.0)               # while the hand does not answer: ask again this often
        self.declare_parameter("retry_probe_timeout", 1.5)     # and wait this long for its answer each time
        self.declare_parameter("wiggle_hz", 1.5)
        self.declare_parameter("wiggle_curl", 0.6)
        self.declare_parameter("wiggle_phase", 0.25)
        self.declare_parameter("auto_recover", True)           # cycle the hand's supply by itself after a start it does not answer
        self.declare_parameter("recover_after_s", 60.0)        # the supply on and no answer for this long: the first cycle
        self.declare_parameter("recover_between_s", 60.0)      # and this long after each cycle before the next
        self.declare_parameter("recover_tries", 3)             # cycles after one start; then the hand is left alone
        self.declare_parameter("supply_look_s", 5.0)           # while the hand does not answer: read the supply this often
        self.declare_parameter("supply_stale_s", 12.0)         # a reading of the supply older than this is no reading
        self.declare_parameter("supply_topic", "/ur5e/io_and_status_controller/tool_data")
        self.declare_parameter("mode_topic", "/ur5e/io_and_status_controller/robot_mode")
        self.declare_parameter("power_cycle_service", "/hand/power_cycle")
        self.speed = int(self.get_parameter("speed").value)
        self.link: HandLink | None = None
        self.curls = [0.0, 0.0, 0.0, 0.0]
        self.reported = None
        self.wiggle_t0 = None
        self.create_subscription(Float32MultiArray, "/hand/curls", self.on_curls, 10)
        self.create_subscription(Float32MultiArray, "/hand/offsets", self.on_offsets, 10)
        self.create_subscription(String, "/hand/raw", self.on_raw, 10)
        self.state_pub = self.create_publisher(Float32MultiArray, "/hand/state", 10)
        self.create_service(Trigger, "/hand/open", lambda req, res: self._set_all(0.0, res))
        self.create_service(Trigger, "/hand/close", lambda req, res: self._set_all(1.0, res))
        self.create_service(SetBool, "/hand/wiggle", self.on_wiggle)
        self.create_service(Trigger, "/hand/reconnect", self.on_reconnect)
        self.create_timer(1.0 / float(self.get_parameter("state_rate_hz").value), self.tick_state)
        self.create_timer(1.0 / 20.0, self.tick_wiggle)
        self._retrying = False
        if not self.connect():
            self.get_logger().warn(f"the hand will be asked again every {float(self.get_parameter('retry_sec').value):.0f} s")
        self.create_timer(float(self.get_parameter("retry_sec").value), self.tick_reconnect)
        self.recovery = Recovery()
        self.supply = (None, 0.0)            # (volts, when read)
        self.supply_sub, self._sub_t, self._look_at = None, 0.0, 0.0
        self.arm_mode = None
        self._cycling = False
        self.power_cycle = self.create_client(Trigger, str(self.get_parameter("power_cycle_service").value))
        try:
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            from ur_dashboard_msgs.msg import RobotMode
            self.arm_on = int(RobotMode.POWER_ON)
            self.create_subscription(RobotMode, str(self.get_parameter("mode_topic").value), self.on_arm_mode,
                                     QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        except ImportError:                  # no UR messages here: the arm is never seen coming up, the node's own start still counts
            self.arm_on = None
        self.create_timer(1.0, self.tick_recover)

    # ---- link
    def connect(self, probe_timeout: float | None = None, quiet: bool = False) -> bool:
        host, port = self.get_parameter("host").value, int(self.get_parameter("port").value)
        try:
            link = HandLink(host, port, speed=self.speed,
                            probe_timeout=float(self.get_parameter("probe_timeout").value if probe_timeout is None else probe_timeout)).connect()
            self.link = link
            self.get_logger().info(f"hand at {host}:{port}/udp answered (firmware up {link.firmware_uptime_ms} ms)")
            return True
        except RuntimeError as e:
            self.link = None
            if not quiet:
                self.get_logger().error(str(e))
            return False

    def tick_reconnect(self):
        """No hand yet: ask again, off the node's own thread (a probe waits for its answer). Nothing is sent to a hand
        that comes back: it moves on the next command, not on one from before it went away."""
        if self.link is not None or self._retrying:
            return
        self._retrying = True

        def ask():
            try:
                self.connect(probe_timeout=float(self.get_parameter("retry_probe_timeout").value), quiet=True)
            finally:
                self._retrying = False
        threading.Thread(target=ask, daemon=True, name="hand-reconnect").start()

    # ---- recovering a hand that did not come up (hand_recovery.py)
    def on_arm_mode(self, m):
        """The arm coming up (from off to powered) switches the tool supply on and the hand boots: a start. The hand is
        asked afresh, since a link from before says nothing about a hand that has just booted."""
        was, self.arm_mode = self.arm_mode, int(m.mode)
        if was is None or was >= self.arm_on or self.arm_mode < self.arm_on:
            return
        self.get_logger().info("the arm came up: asking the hand again")
        self.recovery.start()
        link, self.link = self.link, None
        if link is not None:
            link.close()
        self._look_at = 0.0
        self.tick_reconnect()

    def watch_supply(self, on: bool) -> None:
        """The tool supply's reading comes 500 times a second (the arm's own rate), and an arm left powered down may
        report 0 V for hours. So it is read only while it is needed, and then one reading every few seconds: the
        subscription is opened, closed at the first reading and opened again `supply_look_s` later."""
        now = time.monotonic()
        if self.supply_sub is not None:
            if not on or self.supply[1] >= self._sub_t:
                self.destroy_subscription(self.supply_sub)
                self.supply_sub = None
                self._look_at = now + float(self.get_parameter("supply_look_s").value)
            return
        if not on or now < self._look_at:
            return
        try:
            from rclpy.qos import QoSProfile, ReliabilityPolicy
            from ur_msgs.msg import ToolDataMsg
        except ImportError:
            return
        self._sub_t = now
        self.supply_sub = self.create_subscription(
            ToolDataMsg, str(self.get_parameter("supply_topic").value),
            lambda m: setattr(self, "supply", (int(m.tool_output_voltage), time.monotonic())),
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))

    def supply_on(self):
        """True at the hand's 12 V, False at 0 V, None when there is no fresh reading (or one that is neither)."""
        volts, t = self.supply
        if volts is None or time.monotonic() - t > float(self.get_parameter("supply_stale_s").value):
            return None
        return True if volts == HAND_VOLTAGE else False if volts == 0 else None

    def tick_recover(self):
        r = self.recovery
        r.wait_s = float(self.get_parameter("recover_after_s").value)
        r.between_s = float(self.get_parameter("recover_between_s").value)
        r.tries = int(self.get_parameter("recover_tries").value)
        enabled = bool(self.get_parameter("auto_recover").value)
        answering = self.link is not None
        self.watch_supply(enabled and not answering and r.watching)
        if self._cycling:
            return
        act = r.step(answering, self.supply_on(), enabled)
        if act == GAVE_UP:
            self.get_logger().error(f"the hand still does not answer after {r.done} cycles of its supply: left alone until the next start "
                                    f"(Recover Hand on the Robot page; is the Wi-Fi up?)")
        elif act == CYCLE:
            if not self.power_cycle.service_is_ready():
                r.cycled(False)
                self.get_logger().warn("the hand does not answer and its supply cannot be cycled: /hand/power_cycle is not there", throttle_duration_sec=60.0)
                return
            self.get_logger().warn(f"the hand has not answered with its supply on: cycling the supply (try {r.done} of {r.tries})")
            self._cycling = True
            self.power_cycle.call_async(Trigger.Request()).add_done_callback(self.on_cycled)

    def on_cycled(self, fut):
        self._cycling = False
        try:
            res = fut.result()
            ok, said = bool(res.success), res.message
        except Exception as e:  # noqa: BLE001
            ok, said = False, f"{type(e).__name__}: {e}"
        self.recovery.cycled(ok)
        (self.get_logger().info if ok else self.get_logger().warn)(f"hand supply cycle: {said}")

    def send(self, offsets) -> bool:
        if self.link is None:
            return False
        self.link.send_offsets(offsets, self.speed)
        return True

    # ---- callbacks
    def on_curls(self, m: Float32MultiArray):
        if len(m.data) != 4:
            self.get_logger().warn(f"/hand/curls wants 4 values, got {len(m.data)}", throttle_duration_sec=5.0)
            return
        self.wiggle_t0 = None
        self.curls = [max(0.0, min(1.0, float(v))) for v in m.data]
        self.send(curls_to_offsets(self.curls))

    def on_offsets(self, m: Float32MultiArray):
        if len(m.data) not in (8, 9):
            self.get_logger().warn(f"/hand/offsets wants 8 servo offsets (and optionally the speed), got {len(m.data)}", throttle_duration_sec=5.0)
            return
        self.wiggle_t0 = None
        offsets = [float(v) for v in m.data[:8]]
        self.curls = offsets_to_curls(offsets)
        if self.link is not None:      # as given: the two servos of a finger may differ (abduction), a curl cannot say that
            self.link.send_offsets(offsets, int(m.data[8]) if len(m.data) == 9 else self.speed)

    def on_raw(self, m: String):
        """One line exactly as the firmware reads it: a gesture character, a J: line, Q (the manager's Hand tab)."""
        line = m.data.strip()
        if not line or len(line) > 150 or not line.isascii() or not line.isprintable():
            self.get_logger().warn("/hand/raw wants one printable ASCII line of at most 150 characters", throttle_duration_sec=5.0)
            return
        self.wiggle_t0 = None
        if self.link is not None:
            self.link.send_line(line + "\n")

    def _set_all(self, curl: float, res):
        self.wiggle_t0 = None
        self.curls = [curl] * 4
        ok = self.send(curls_to_offsets(self.curls))
        if ok:
            self.send(curls_to_offsets(self.curls))      # twice: UDP
        res.success = ok
        res.message = ("hand " + ("closed" if curl else "open")) if ok else "hand not connected"
        return res

    def on_wiggle(self, req, res):
        if req.data:
            if self.link is None and not self.connect():
                res.success, res.message = False, "hand not connected"
                return res
            self.wiggle_t0 = time.monotonic()
            res.message = "wiggling"
        elif self.wiggle_t0 is None:
            # not wiggling: the fingers stay as they are. Every gesture ends by asking for "off", and this used to
            # open three fingers each time, so Receive let go of what it had closed on (Bryan, 2026-12-07)
            res.message = "wiggle off (it was not on)"
        else:
            self.wiggle_t0 = None
            self.curls = [0.0, 0.0, 0.0, self.curls[3]]
            for _ in range(2):
                self.send(curls_to_offsets(self.curls))
            res.message = "wiggle off"
        res.success = True
        return res

    def on_reconnect(self, req, res):
        if self.link is not None:
            self.link.close()
        res.success = self.connect()
        res.message = "connected" if res.success else "no answer from the hand"
        return res

    def tick_wiggle(self):
        if self.wiggle_t0 is None:
            return
        hz = float(self.get_parameter("wiggle_hz").value)
        curl = float(self.get_parameter("wiggle_curl").value)
        lag = float(self.get_parameter("wiggle_phase").value) / max(0.05, hz)
        t = time.monotonic() - self.wiggle_t0

        def c(delay):
            x = max(0.0, t - delay)
            return curl * (0.5 - 0.5 * math.cos(2.0 * math.pi * hz * x))
        self.curls = [c(0.0), c(lag), c(2 * lag), self.curls[3]]
        self.send(curls_to_offsets(self.curls))

    def tick_state(self):
        if self.link is not None:
            st = self.link.read_state()
            if st is not None:
                self.reported = st[0]
        m = Float32MultiArray()
        m.layout.dim = [MultiArrayDimension(label=("ok" if self.link is not None else "disconnected")
                                                  + f" sent={self.link.sent if self.link else 0} errors={self.link.send_errors if self.link else 0}",
                                            size=8, stride=8)]
        m.data = [float(v) for v in self.curls] + [float(v) for v in (self.reported or self.curls)]
        self.state_pub.publish(m)


def main():
    rclpy.init()
    exit_with_parent()   # end with the launch that started us (rd_bringup.process)
    node = HandNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.link is not None:
            node.link.close()
        node.destroy_node()
        rclpy.try_shutdown()
