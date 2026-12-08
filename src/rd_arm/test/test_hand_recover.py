"""The hand node with a hand that never answers: it cycles the supply by itself after a start, only with the supply seen
at 12 V, a few times and no more, and again after the arm comes up (hand_recovery.py has the rules; Bryan, 2026-12-07).
Real node, stand-ins for the arm's two topics and for /hand/power_cycle, under names of this test's own."""
import socket
import time

import pytest
import rclpy
import rclpy.node
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_srvs.srv import Trigger


@pytest.fixture()
def ros():
    rclpy.init()
    yield
    rclpy.try_shutdown()


def hand_node(monkeypatch, over):
    """The real node with its parameters given the way a launch file gives them."""
    from rd_arm.hand_node import HandNode
    real = rclpy.node.Node.__init__
    monkeypatch.setattr(rclpy.node.Node, "__init__", lambda self, name, **kw: real(
        self, name, parameter_overrides=[Parameter(k, value=v) for k, v in over.items()] if name == "hand" else None, **kw))
    try:
        return HandNode()
    finally:
        monkeypatch.setattr(rclpy.node.Node, "__init__", real)


def spin(ex, seconds, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        ex.spin_once(timeout_sec=0.05)
        if until is not None and until():
            return True
    return until is None


def test_a_hand_that_never_answers_has_its_supply_cycled_a_few_times(ros, monkeypatch):
    from ur_dashboard_msgs.msg import RobotMode
    from ur_msgs.msg import ToolDataMsg

    dead = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)       # a port nothing answers on
    dead.bind(("127.0.0.1", 0))
    over = {"host": "127.0.0.1", "port": dead.getsockname()[1], "probe_timeout": 0.3, "retry_sec": 0.5, "retry_probe_timeout": 0.2,
            "recover_after_s": 1.5, "recover_between_s": 1.5, "recover_tries": 2, "supply_look_s": 0.2, "supply_stale_s": 1.5,
            "supply_topic": "/t_hand/tool_data", "mode_topic": "/t_hand/robot_mode", "power_cycle_service": "/t_hand/power_cycle"}
    node = None
    helper = rclpy.create_node("t_hand_helper")
    calls, refuse = [], [False]

    def on_cycle(_req, res):
        calls.append(time.monotonic())
        res.success, res.message = not refuse[0], "cycled" if not refuse[0] else "refused"
        return res
    helper.create_service(Trigger, "/t_hand/power_cycle", on_cycle)
    volts = [None]
    tool = helper.create_publisher(ToolDataMsg, "/t_hand/tool_data", 10)
    helper.create_timer(0.05, lambda: volts[0] is not None and tool.publish(ToolDataMsg(tool_output_voltage=volts[0])))
    mode = helper.create_publisher(RobotMode, "/t_hand/robot_mode",
                                   QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    ex = SingleThreadedExecutor()
    try:
        node = hand_node(monkeypatch, over)
        ex.add_node(node)
        ex.add_node(helper)
        assert node.link is None, "something answered on the dead port"

        # no reading of the supply, then 0 V: nothing is cycled
        spin(ex, 3.0)
        assert calls == []
        volts[0] = 0
        spin(ex, 3.0)
        assert calls == [] and node.supply_on() is False

        # 12 V and still no answer: two cycles (recover_tries), no third
        volts[0] = 12
        assert spin(ex, 12.0, lambda: len(calls) == 2), f"{len(calls)} cycles asked for"
        assert calls[1] - calls[0] > 1.2
        spin(ex, 5.0)
        assert len(calls) == 2 and node.recovery.gave_up and node.supply_sub is None

        # the arm goes off and comes up again: a start of its own
        mode.publish(RobotMode(mode=RobotMode.POWER_OFF))
        spin(ex, 0.6)
        mode.publish(RobotMode(mode=RobotMode.RUNNING))
        assert spin(ex, 8.0, lambda: len(calls) == 3), "the arm coming up did not count as a start"

        # switched off (Backdoor, Settings): no more
        node.set_parameters([Parameter("auto_recover", value=False)])
        spin(ex, 5.0)
        assert len(calls) == 3
    finally:
        if node is not None:
            node.destroy_node()
        helper.destroy_node()
        dead.close()


def test_a_hand_that_answers_is_left_alone(ros, monkeypatch):
    """The fake hand answers the first probe: the supply is not even read, and nothing is asked of the cycle service."""
    from ur_msgs.msg import ToolDataMsg

    from rd_arm.fake_hand import FakeHand

    hand = FakeHand().start()
    over = {"host": "127.0.0.1", "port": hand.port, "probe_timeout": 3.0, "recover_after_s": 0.5, "recover_between_s": 0.5, "supply_look_s": 0.2,
            "supply_topic": "/t_hand2/tool_data", "mode_topic": "/t_hand2/robot_mode", "power_cycle_service": "/t_hand2/power_cycle"}
    helper = rclpy.create_node("t_hand2_helper")
    calls = []
    helper.create_service(Trigger, "/t_hand2/power_cycle", lambda _q, r: (calls.append(1), setattr(r, "success", True), r)[2])
    tool = helper.create_publisher(ToolDataMsg, "/t_hand2/tool_data", 10)
    helper.create_timer(0.05, lambda: tool.publish(ToolDataMsg(tool_output_voltage=12)))
    node = hand_node(monkeypatch, over)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    ex.add_node(helper)
    try:
        assert node.link is not None
        spin(ex, 4.0)
        assert calls == [] and node.supply_sub is None and node.supply == (None, 0.0) and not node.recovery.armed

        # "wiggle off" with no wiggle on leaves the fingers as they are (a gesture's end must not open a closed hand);
        # after a wiggle it opens them as before
        from std_msgs.msg import Float32MultiArray
        from std_srvs.srv import SetBool
        node.on_curls(Float32MultiArray(data=[0.85, 0.85, 0.85, 0.7]))
        res = node.on_wiggle(SetBool.Request(data=False), SetBool.Response())
        assert res.success and "not on" in res.message and node.curls == pytest.approx([0.85, 0.85, 0.85, 0.7])
        assert node.on_wiggle(SetBool.Request(data=True), SetBool.Response()).success
        node.on_wiggle(SetBool.Request(data=False), SetBool.Response())
        assert node.curls[:3] == [0.0, 0.0, 0.0]
    finally:
        node.destroy_node()
        helper.destroy_node()
        hand.stop()
