"""ROS-free tests: the hand protocol, the hand link against the fake hand, the dashboard client against the
fake dashboard (incl. protective-stop recovery), the motion library."""
import math
import time
from pathlib import Path

import pytest

from rd_arm import motions
from rd_arm.dashboard import UrDashboard
from rd_arm.fake_dashboard import FakeDashboard
from rd_arm.fake_hand import FakeHand
from rd_arm.hand_link import HandLink
from rd_arm.hand_protocol import (JOINT_CLOSE_OFFSETS, JOINT_OPEN_OFFSETS, curls_to_offsets, format_joint_command,
                                  offsets_to_curls, parse_joint_command, parse_state_line)

PKG = Path(__file__).resolve().parents[1]


def test_protocol_roundtrip():
    assert curls_to_offsets([0, 0, 0, 0]) == list(JOINT_OPEN_OFFSETS)
    assert curls_to_offsets({"index": 1, "middle": 1, "pinky": 1, "thumb": 1}) == list(JOINT_CLOSE_OFFSETS)
    half = curls_to_offsets([0.5, 0, 0, 0])
    assert half[0] == pytest.approx(27.5) and half[1] == pytest.approx(-27.5) and half[2:] == list(JOINT_OPEN_OFFSETS[2:])
    assert offsets_to_curls(half) == pytest.approx([0.5, 0, 0, 0])
    line = format_joint_command(half, 9999)
    assert line.startswith("J:27.5,-27.5,") and line.endswith(",2000\n")      # speed clamped to the firmware range
    assert parse_joint_command(line) == ([27.5, -27.5, -35.0, 35.0, -35.0, 35.0, -35.0, 35.0], 2000)
    assert parse_joint_command("K:123") is None and parse_joint_command("J:1,2") is None
    assert parse_state_line("S:0.1,0.2,0.3,0.4,0,0,0,0") == ([0.1, 0.2, 0.3, 0.4], [0, 0, 0, 0])
    with pytest.raises(ValueError):
        curls_to_offsets([1, 2, 3])


def test_hand_link_against_fake_hand():
    hand = FakeHand(stream_state=True).start()
    try:
        link = HandLink("127.0.0.1", hand.port, probe_timeout=3.0).connect()
        assert link.firmware_uptime_ms is not None
        link.send_curls([1, 1, 1, 1])
        link.send_curls([0, 0.5, 0, 0], speed=500)
        time.sleep(0.2)
        assert hand.commands == 2 and hand.speed == 500
        assert hand.curls == pytest.approx([0, 0.5, 0, 0])
        state = link.read_state()
        assert state is not None and state[0] == pytest.approx([0, 0.5, 0, 0], abs=1e-3)
        assert link.send_errors == 0 and link.sent == 2
        link.close()
    finally:
        hand.stop()


def test_hand_link_probe_survives_loss():
    hand = FakeHand(loss=0.5).start()
    try:
        link = HandLink("127.0.0.1", hand.port, timeout=0.1, probe_timeout=8.0).connect()
        assert link.connected
        link.close()
    finally:
        hand.stop()


def test_hand_link_refuses_a_closed_port():
    with pytest.raises(RuntimeError, match="refused|did not answer"):
        HandLink("127.0.0.1", 1, timeout=0.1, probe_timeout=1.0).connect()


def test_the_hand_node_finds_a_hand_that_comes_up_after_it():
    """The hand is on the arm's switched tool supply and may be off when the node starts. The node asks again by
    itself: once the hand answers, commands reach it (they were dropped for good until 2026-12-01)."""
    import socket

    import rclpy
    from std_msgs.msg import Float32MultiArray

    from rd_arm.hand_node import HandNode
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()                                   # a port with no hand on it yet
    rclpy.init(args=["--ros-args", "-p", "host:=127.0.0.1", "-p", f"port:={port}", "-p", "probe_timeout:=0.3",
                     "-p", "retry_sec:=0.3", "-p", "retry_probe_timeout:=0.5"])
    node, hand = None, None
    try:
        node = HandNode()
        assert node.link is None                    # nothing answered at start
        states = []
        node.create_subscription(Float32MultiArray, "/hand/state", states.append, 10)
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        assert states and states[-1].layout.dim[0].label.startswith("disconnected")
        node.on_curls(Float32MultiArray(data=[1.0, 1.0, 1.0, 1.0]))      # dropped: there is no hand
        hand = FakeHand(port=port).start()          # the tool supply comes on
        end = time.monotonic() + 12.0
        while time.monotonic() < end and node.link is None:
            rclpy.spin_once(node, timeout_sec=0.05)
        assert node.link is not None, "the node never asked the hand again"
        assert max(hand.curls) < 0.05               # nothing from before it came up was sent to it
        node.on_curls(Float32MultiArray(data=[1.0, 1.0, 1.0, 1.0]))
        end = time.monotonic() + 3.0
        while time.monotonic() < end and min(hand.curls) < 0.95:
            rclpy.spin_once(node, timeout_sec=0.05)
        assert min(hand.curls) > 0.95               # and now it is told
        assert states[-1].layout.dim[0].label.startswith("ok")
    finally:
        if hand is not None:
            hand.stop()
        if node is not None:
            if node.link is not None:
                node.link.close()
            node.destroy_node()
        rclpy.try_shutdown()


def test_dashboard_power_up_from_off():
    d = FakeDashboard(brake_delay=0.05).start()
    try:
        dash = UrDashboard("127.0.0.1", d.port)
        st = dash.status()
        assert st["remote"] and st["robotmode"] == "POWER_OFF" and st["safety"] == "NORMAL" and not st["running"]
        assert "powered up" in dash.power_up(timeout=5)
        assert dash.status()["robotmode"] == "RUNNING"
        assert dash.power_up() == "UR already RUNNING"
        assert dash.power_off() == "powered off"
        assert "power on" in d.commands and "brake release" in d.commands and "power off" in d.commands
    finally:
        d.stop()


def test_dashboard_clears_a_protective_stop_and_a_fault():
    d = FakeDashboard(safety="PROTECTIVE_STOP", robotmode="IDLE", brake_delay=0.05).start()
    try:
        dash = UrDashboard("127.0.0.1", d.port)
        msg = dash.power_up(timeout=5)
        assert "cleared protective stop" in msg and dash.status()["robotmode"] == "RUNNING"
        d.safety, d.robotmode = "FAULT", "POWER_OFF"
        msg = dash.power_up(timeout=5)
        assert "restarted the safety" in msg and dash.status()["robotmode"] == "RUNNING"
    finally:
        d.stop()


def test_dashboard_needs_remote_control():
    d = FakeDashboard(remote=False).start()
    try:
        with pytest.raises(RuntimeError, match="Remote Control"):
            UrDashboard("127.0.0.1", d.port).power_up()
    finally:
        d.stop()


def test_dashboard_unreachable():
    with pytest.raises(OSError):
        UrDashboard("127.0.0.1", 1, timeout=0.2).status()


def test_motion_library(monkeypatch):
    monkeypatch.delenv("RD_MOTIONS_DIR", raising=False)
    assert "wave" in motions.list_motions()
    m = motions.load_motion("wave")
    assert m["rate"] == 50.0 and len(m["q"]) > 100 and motions.duration(m) > 2.0
    assert motions.max_joint_step(m) < 0.05                       # a 50 Hz recording never jumps
    capped, n = motions.cap_steps([[0] * 6, [1] * 6, [1.1] * 6], 0.5)
    assert n == 2 and capped[1] == [0.5] * 6 and capped[2] == [1.0] * 6     # each step bounded by 0.5 from the previous OUTPUT
    rs = motions.resample(m["q"], m["rate"], 2.0)
    assert rs[1][0] == pytest.approx(0.01) and rs[-1][0] == pytest.approx((len(m["q"]) - 1) * 0.01)
    poses = motions.load_poses()
    assert set(poses) >= {"vla_home", "travel"} and len(poses["vla_home"]) == 6
    assert poses["vla_home"] == pytest.approx([4.010228, -1.322734, -0.822906, -1.143980, 2.198752, -0.787094], abs=1e-6)  # the robot's recorded home
    assert motions.joint_distance(poses["vla_home"], m["q"][0]) > 1.0      # the wave starts elsewhere: a Wave from home begins with a MoveIt approach
    with pytest.raises(FileNotFoundError):
        motions.load_motion("nope")


def test_stream_follower_starts_from_rest_and_respects_its_limits():
    """What tripped the UR's collision check on the first real run: the sent joints went from rest to 1.5 rad/s in one
    tick. The follower's first step is bounded by the acceleration, its speed by the limit, and it settles on the goal."""
    from rd_arm.stream import smooth_step
    dt, omega, vmax, amax = 1 / 125, 12.0, 1.0, 5.0
    x, v, goal = [0.0] * 6, [0.0] * 6, [0.5, -0.5, 0.02, 0.0, 0.3, -0.01]
    x1, v1 = smooth_step(x, v, goal, dt, omega, vmax, amax)
    assert max(abs(a) for a in x1) <= amax * dt * dt + 1e-12            # 0.32 mrad, not the old 30 mrad
    peak_v = peak_a = 0.0
    for _ in range(int(3.0 / dt)):
        xn, vn = smooth_step(x, v, goal, dt, omega, vmax, amax)
        peak_a = max(peak_a, max(abs(b - a) / dt for a, b in zip(v, vn)))
        peak_v = max(peak_v, max(abs(b) for b in vn))
        x, v = xn, vn
    assert peak_v <= vmax + 1e-9 and peak_a <= amax + 1e-6
    assert all(abs(a - g) < 2e-3 for a, g in zip(x, goal)) and max(abs(b) for b in v) < 1e-2    # there, and at rest
    # a small step, the policy's usual one, does not overshoot
    x, v, top = [0.0], [0.0], 0.0
    for _ in range(int(2.0 / dt)):
        x, v = smooth_step(x, v, [0.03], dt, omega, vmax, amax)
        top = max(top, x[0])
    assert top <= 0.03 + 1e-4


def test_robot_urdf_sets_the_servo_parameters():
    from rd_arm.robot_urdf import main, with_servoj
    urdf = '<hardware><param name="servoj_gain">2000</param>\n<param name="servoj_lookahead_time">0.03</param></hardware>'
    out, n = with_servoj(urdf, 300, 0.1)
    assert n == 2 and '<param name="servoj_gain">300</param>' in out and '<param name="servoj_lookahead_time">0.1</param>' in out
    assert with_servoj("<robot/>", 300, 0.1) == ("<robot/>", 0)
    assert main(["--servoj-gain", "5000", "x.xacro"]) == 2 and main(["--servoj-lookahead", "0.5", "x.xacro"]) == 2     # outside the UR's limits


def test_the_hand_node_cycles_the_supply_only_after_a_start_and_only_a_few_times():
    """hand_recovery.py's rules, on a clock of its own (Bryan, 2026-12-07: the hand node recovers the hand by itself)."""
    from rd_arm.hand_recovery import CYCLE, GAVE_UP, Recovery
    t = [0.0]
    r = Recovery(wait_s=60, tries=3, between_s=45, now=lambda: t[0])

    def run(seconds, answering=False, supply=True, enabled=True):
        out = []
        for _ in range(int(seconds)):
            t[0] += 1.0
            a = r.step(answering, supply, enabled)
            if a:
                out.append((a, t[0]))
        return out

    # the supply not known, or off: nothing, however long, and no try used up
    assert run(600, supply=None) == [] and run(600, supply=False) == [] and r.done == 0
    # seen on: the first cycle a minute later, then one every 45 s, three in all, then it gives up once and stays quiet
    t0 = t[0]
    got = run(400)
    assert [a for a, _ in got] == [CYCLE, CYCLE, CYCLE, GAVE_UP]
    assert [round(at - t0) for _, at in got] == [61, 106, 151, 196]
    assert run(3600) == [] and not r.watching
    # the arm comes up again: a start of its own, with its own tries
    r.start()
    assert r.watching and [a for a, _ in run(70)] == [CYCLE]
    # the hand answers: nothing more, and going quiet later is never a reason (it may be holding something)
    assert run(5, answering=True) == [] and not r.armed
    assert run(3600) == [] and r.done == 0
    # a start, a reading lost for a moment: the wait begins again when the supply is seen on
    r.start()
    assert run(50) == [] and run(1, supply=None) == [] and run(59) == [] and [a for a, _ in run(3)] == [CYCLE]
    # switched off between tries: the count starts again when it is back
    assert r.done == 1 and run(5, supply=False) == [] and r.done == 0
    # switched off in Settings: nothing, and the wait starts when it is switched on
    r.start()
    assert run(300, enabled=False) == [] and run(59) == [] and [a for a, _ in run(3)] == [CYCLE]
    # a cycle that did not happen (the service away, the arm's refusal) is not a try, and is not asked again at once
    r.start()
    assert [a for a, _ in run(62)] == [CYCLE] and r.done == 1
    r.cycled(False)
    assert r.done == 0 and run(55) == [] and [a for a, _ in run(10)] == [CYCLE] and r.done == 1
    r.cycled(True)
    assert r.done == 1 and run(35) == [] and [a for a, _ in run(10)] == [CYCLE] and r.done == 2     # 45 s after the one before
