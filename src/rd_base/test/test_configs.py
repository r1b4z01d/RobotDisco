"""The YAML files parse and carry the parameters the launch relies on."""
from pathlib import Path

import pytest
import yaml

CFG = Path(__file__).resolve().parents[1] / 'config'


def load(name):
    return yaml.safe_load((CFG / name).read_text())


def test_controllers():
    c = load('controllers.yaml')
    cm = c['controller_manager']['ros__parameters']
    assert cm['diff_cont']['type'] == 'diff_drive_controller/DiffDriveController'
    d = c['diff_cont']['ros__parameters']
    assert d['use_stamped_vel'] is True
    assert abs(d['wheel_separation'] - 0.563) < 1e-6 and abs(d['wheel_radius'] - 0.1592) < 1e-6


def test_twist_mux_priorities():
    t = load('twist_mux.yaml')['twist_mux']['ros__parameters']['topics']
    # both hands beat the odometry check's measured move, which beats navigation
    assert t['joystick']['priority'] > t['web']['priority'] > t['calibration']['priority'] > t['navigation']['priority']
    assert {t[k]['topic'] for k in t} == {'cmd_vel_nav', 'cmd_vel_web', 'cmd_vel_joy', 'cmd_vel_cal'}


def test_collision_monitor_jazzy_names():
    m = load('collision_monitor.yaml')['collision_monitor']['ros__parameters']
    assert m['cmd_vel_in_topic'] == 'cmd_vel_raw'
    assert m['cmd_vel_out_topic'] == '/diff_cont/cmd_vel'
    assert m['enable_stamped_cmd_vel'] is True
    for p in m['polygons']:
        assert 'min_points' in m[p] and 'max_points' not in m[p], p
        pts = yaml.safe_load(m[p]['points'])
        assert len(pts) >= 3 and all(len(v) == 2 for v in pts)
    # both polygons are exactly as wide as the robot (robot.yaml base.footprint), no wider and no narrower
    from rd_bringup import config
    half_width = max(abs(float(y)) for _x, y in config.get('base.footprint'))
    for p in m['polygons']:
        ys = [float(y) for _x, y in yaml.safe_load(m[p]['points'])]
        assert max(ys) == pytest.approx(half_width) and min(ys) == pytest.approx(-half_width), p


def test_joystick_deadman():
    j = load('joystick.yaml')['teleop_node']['ros__parameters']
    assert j['require_enable_button'] is True and j['enable_button'] >= 0
    assert j['publish_stamped_twist'] is True


def test_gamepad_buttons_in_robot_yaml_belong_to_its_link():
    """The deadman's number depends on the link (Bluetooth 7, receiver 5): robot.yaml must name both or neither."""
    g = yaml.safe_load((CFG.parents[2] / 'config' / 'robot.yaml').read_text())['gamepad']
    known = {'8BitDo Ultimate 2C Wireless': (7, 6), '8BitDo Ultimate 2C Wireless Controller': (5, 4)}
    assert g['device_name'] in known
    if 'enable_button' in g or 'enable_turbo_button' in g:
        assert (g['enable_button'], g['enable_turbo_button']) == known[g['device_name']]
    else:
        assert g['device_name'] == '8BitDo Ultimate 2C Wireless Controller'    # joystick.yaml's defaults are the receiver's


def test_hardware_watchdog_gives_up_only_when_the_hardware_stays_down():
    from rd_base.hardware_watchdog import Watch
    w = Watch(grace_s=45.0, down_s=5.0)
    assert not w.update(0.0, None) and not w.update(30.0, "unconfigured")     # coming up: inside the grace period
    assert not w.update(31.0, "active")
    assert not w.update(40.0, "unconfigured") and not w.update(44.0, None)    # down, but not yet for 5 s
    assert not w.update(44.5, "active")                                        # came back: the clock starts again
    assert not w.update(50.0, "unconfigured") and not w.update(54.9, "unconfigured")
    assert w.update(55.0, "unconfigured")                                      # down for 5 s: give up
    never = Watch(grace_s=45.0, down_s=5.0)
    assert not never.update(0.0, None) and not never.update(44.0, None)
    assert not never.update(46.0, None) and never.update(51.0, None)           # never came up: grace, then the same 5 s


def test_joy_guard_lets_no_stale_pad_state_through():
    from rd_base.joy_guard import Guard, device_present
    g = Guard(rest=0.1)
    rest = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    assert g.update(True, rest, [0] * 8) == ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0] * 8)      # triggers came up at 1.0: zero until they move
    assert g.update(True, [0.0, 0.5, 0, 0, 1.0, 1.0], [0] * 7 + [1])[0][1] == 0.5           # a centred stick is live at once
    # the pad drops with the stick forward and the deadman held: joy goes on publishing exactly that
    stale_axes, stale_buttons = [0.0, 0.8, 0, 0, 1.0, 1.0], [0] * 7 + [1]
    assert g.update(False, stale_axes, stale_buttons) == ([0.0] * 6, [0] * 8)                # gone: neutral
    # it is back, joy still holds the old state: nothing of it passes
    assert g.update(True, stale_axes, stale_buttons) == ([0.0] * 6, [0] * 8)
    # the deadman is released and pressed again, the stick has not moved: still no drive
    assert g.update(True, stale_axes, [0] * 8) == ([0.0] * 6, [0] * 8)
    assert g.update(True, stale_axes, stale_buttons) == ([0.0] * 6, [0] * 7 + [1])
    # the stick moves: from now on it is the real stick
    assert g.update(True, [0.0, 0.3, 0, 0, 1.0, 1.0], stale_buttons)[0][1] == 0.3
    listing = 'I: Bus=0005\nN: Name="8BitDo Ultimate 2C Wireless"\nH: Handlers=js1 event13\n'
    assert device_present("8BitDo Ultimate 2C Wireless", listing) and not device_present("8BitDo Ultimate 2C Wireless Controller", listing)


def test_battery_monitor_parses_the_boards_line():
    from rd_base.battery_monitor import parse, percentage
    s = parse(b'{"Voltage":25.31,"Current":-3120.5,"Temperature":31.2}')
    assert abs(s["voltage"] - 25.31) < 1e-6 and abs(s["current_a"] + 3.1205) < 1e-6 and abs(s["temperature"] - 31.2) < 1e-6
    assert parse(b'{"Voltage":25.3}') == {"voltage": 25.3, "current_a": 0.0, "temperature": None}
    for junk in (b"", b"hello", b'{"Current":1}', b'{"Voltage":"x"}', b'{"Voltage":-5}', b'{"Voltage":NaN}', b"\xff\xfe"):
        assert parse(junk) is None
    assert percentage(25.0, 20.0, 30.0) == 0.5 and percentage(35.0, 20.0, 30.0) == 1.0 and percentage(10.0, 20.0, 30.0) == 0.0
    assert percentage(25.0, None, None) is None and percentage(25.0, 0.0, 0.0) is None


def test_battery_alerts_hold_then_speak_once_and_repeat_only_when_critical():
    from rd_base.battery_monitor import Alerts, sentence
    a = Alerts(low_v=23.0, critical_v=21.0, hold_s=10.0, hysteresis_v=0.3, repeat_s=300.0)
    assert a.update(25.0, 0) is None
    assert a.update(22.5, 1) is None and a.update(25.0, 5) is None          # a sag of four seconds: nothing
    assert a.update(22.5, 20) is None and a.update(22.6, 29) is None
    assert a.update(22.5, 30) == "low"                                       # held ten seconds: said once
    assert all(a.update(22.5, t) is None for t in range(31, 400, 10))        # and not again
    assert a.update(23.2, 400) is None and a.update(23.2, 420) is None and a.level == "low"     # inside the hysteresis
    assert a.update(20.5, 430) is None and a.update(20.5, 440) == "critical"
    assert a.update(20.5, 500) is None and a.update(20.5, 740) == "critical"  # every five minutes while it lasts
    assert a.update(25.0, 750) is None and a.update(25.0, 760) is None and a.level == "ok"      # charged: quiet
    assert a.update(22.0, 800) is None and a.update(22.0, 810) == "low"      # and it warns again next time
    quiet = Alerts(None, None)
    assert all(quiet.update(1.0, t) is None for t in range(0, 100, 5))       # no levels configured: never
    assert sentence("low", 22.5, None) == "My battery is low, 22.5 volts."
    assert "20 percent" in sentence("critical", 21.0, 0.2) and "charge me" in sentence("critical", 21.0, 0.2)


def test_battery_levels_in_robot_yaml_are_in_order():
    from rd_bringup import config
    b = config.get("battery")
    assert b["empty_v"] < b["critical_v"] < b["low_v"] < b["full_v"]
    cells = round(b["full_v"] / 4.2)                         # lithium-ion: 4.2 V a cell when full
    assert abs(b["full_v"] - cells * 4.2) < 0.05 and 3.0 <= b["empty_v"] / cells <= 3.5


def test_the_footprint_is_one_list_in_three_places():
    """robot.yaml base.footprint (the arm guard's) is the footprint both Nav2 costmaps use."""
    import json
    import re
    from pathlib import Path

    from rd_bringup import config
    mine = [[float(v) for v in p] for p in config.get("base.footprint")]
    nav2 = (Path(__file__).resolve().parents[2] / "rd_nav" / "config" / "nav2.yaml").read_text()
    found = re.findall(r'^\s*footprint:\s*"(\[\[.*\]\])"', nav2, flags=re.M)
    assert len(found) == 2
    for f in found:
        assert [[float(v) for v in p] for p in json.loads(f)] == mine
    # the route planner (global costmap, the first of the two) is given a cell of slack for doorways; the controller
    # (local costmap) checks the robot at its full size or more
    pads = [float(v) for v in re.findall(r'^\s*footprint_padding:\s*(-?[0-9.]+)', nav2, flags=re.M)]
    assert len(pads) == 2 and -0.06 <= pads[0] < 0.0 <= pads[1]


def test_arm_guard_geometry():
    """Inside / outside distances, the hull of the notched footprint, and a hand that sticks out is found."""
    from rd_base.arm_guard import arm_volume, convex_hull, inside_by, worst_margin
    from rd_bringup import config
    fp = [tuple(p) for p in config.get("base.footprint")]
    assert abs(inside_by((0.0, 0.0), fp) - 0.32) < 1e-6 and abs(inside_by((1.0, 0.0), fp) + 0.55) < 1e-6
    hull = convex_hull(fp)
    assert len(hull) == 8 and inside_by((-0.52, 0.15), fp) < 0 < inside_by((-0.52, 0.15), hull)      # the notch beside the tail
    eye = lambda x, y, z: [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]]
    frames = {f: eye(0.0, 0.0, 1.0) for f in ("ur_upper_arm_link", "ur_forearm_link", "ur_wrist_1_link", "ur_wrist_2_link", "ur_wrist_3_link")}
    frames["ur_tool0"] = eye(0.0, 0.0, 1.0)                  # the hand points up (the tool's z): over the base
    frames["ur_upper_arm_link"] = eye(0.3, 0.0, 0.5)         # link frames far enough forward that the tubes (-x) stay inside
    frames["ur_forearm_link"] = eye(0.3, 0.0, 0.9)
    margin, part = worst_margin(arm_volume(frames), hull)
    assert margin > 0.0
    frames["ur_tool0"] = [[0.0, 0.0, -1.0, -0.5], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]   # the hand points backwards from x = -0.5
    margin, part = worst_margin(arm_volume(frames), hull)
    assert part == "hand" and margin < -0.1


def test_the_travel_pose_keeps_the_arm_over_the_footprint_and_home_does_not():
    """rd_arm/config/poses.yaml `travel` through the arm's kinematics: every part inside the footprint's outline, the hand
    well inside; vla_home leaves the hand far outside (why the guard exists). The arm's mount is the URDF's
    (ur_base at x -0.52, z 0.03 in base_link, turned -90 degrees), the link lengths the UR5e's."""
    import math
    from pathlib import Path

    import yaml

    from rd_base.arm_guard import arm_volume, convex_hull, worst_margin
    from rd_bringup import config
    poses = yaml.safe_load((Path(__file__).resolve().parents[2] / "rd_arm" / "config" / "poses.yaml").read_text())["poses"]
    hull = convex_hull([tuple(p) for p in config.get("base.footprint")])

    def mul(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

    def dh(th, d, a, al):
        c, s, ca, sa = math.cos(th), math.sin(th), math.cos(al), math.sin(al)
        return [[c, -s * ca, s * sa, a * c], [s, c * ca, -c * sa, a * s], [0.0, sa, ca, d], [0.0, 0.0, 0.0, 1.0]]

    def rz(t):
        return [[math.cos(t), -math.sin(t), 0.0, 0.0], [math.sin(t), math.cos(t), 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    def frames(q):
        base = [[0.0, 1.0, 0.0, -0.52], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.03], [0.0, 0.0, 0.0, 1.0]]
        t1 = mul(base, dh(q[0], 0.1625, 0.0, math.pi / 2))
        t2 = mul(t1, dh(q[1], 0.0, -0.425, 0.0))
        t3 = mul(t2, dh(q[2], 0.0, -0.3922, 0.0))
        t4 = mul(t3, dh(q[3], 0.1333, 0.0, math.pi / 2))
        t5 = mul(t4, dh(q[4], 0.0997, 0.0, -math.pi / 2))
        t6 = mul(t5, dh(q[5], 0.0996, 0.0, 0.0))
        return {"ur_upper_arm_link": mul(t1, rz(q[1])), "ur_forearm_link": mul(t2, rz(q[2])), "ur_wrist_1_link": t4,
                "ur_wrist_2_link": t5, "ur_wrist_3_link": t6, "ur_tool0": t6}

    travel = arm_volume(frames(poses["travel"]))
    margin, part = worst_margin(travel, hull)
    assert margin > 0.0, f"the {part} is {-margin:.3f} m outside the footprint at the travel pose"
    hand_margin, _ = worst_margin([v for v in travel if v[0] == "hand"], hull)
    assert hand_margin > 0.08
    assert max(v[1][2] for v in travel) < 1.45            # below the top of the body
    home_margin, home_part = worst_margin(arm_volume(frames(poses["vla_home"])), hull)
    assert home_part == "hand" and home_margin < -0.25
