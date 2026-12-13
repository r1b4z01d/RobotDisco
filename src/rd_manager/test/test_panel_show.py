"""The player of the panel expressions (rd_manager/panel_show.py), against a stand-in WLED on loopback. No ROS."""
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rd_manager.panel_show import ActionWatch, PanelShow, arrow_ways, choose, count_inside, scan_points, stop_polygon

ALL_ON = {n: True for n in ("tick", "cross", "question", "listening", "thinking", "battery", "arrows", "zzz", "stop", "disco", "number")}
END = bytes([4, 0, 0, 0, 0, 0, 0])


def test_choose_takes_the_most_pressing():
    assert choose({}, ALL_ON, 100.0) is None
    busy = {"blocked": True, "voice": "thinking", "wheels": (0.2, 0.2), "battery": 0.05, "music": True, "idle_for": 9999}
    order = []
    sig = dict(busy)
    for drop in ("blocked", "voice", "wheels", "battery", "music", "idle_for", None):
        got = choose(sig, ALL_ON, 60.0 * 7 + 1.0)
        order.append(got[0] if got else None)
        if drop:
            sig.pop(drop)
    assert order == ["stop", "thinking", "arrows", "battery", "disco", "zzz", None]
    assert choose({"voice": "listening"}, ALL_ON, 0.0) == ("listening", {})
    assert choose({"wheels": (0.1, -0.1)}, ALL_ON, 0.0) == ("arrows", {"wheels": (0.1, -0.1)})
    assert choose({"wheels": (0.01, 0.0)}, ALL_ON, 0.0) is None                       # creeping: not a move
    assert choose({"wheels": (0.0, 0.0), "moving": True}, ALL_ON, 0.0)[0] == "arrows"      # a pause in the command: they stay
    assert choose({"wheels": (0.2, 0.2), "moving": False}, ALL_ON, 0.0) is None
    # the low battery shows five seconds of every minute, and only when low
    assert choose({"battery": 0.1}, ALL_ON, 123.0) == ("battery", {"level": 0.1}) and choose({"battery": 0.1}, ALL_ON, 130.0) is None
    assert choose({"battery": 0.5}, ALL_ON, 123.0) is None
    assert choose({"idle_for": 599}, ALL_ON, 0.0) is None and choose({"idle_for": 601}, ALL_ON, 0.0) == ("zzz", {})
    # a switch that is off takes its expression out, and the next one down shows
    assert choose(busy, {**ALL_ON, "stop": False, "thinking": False}, 0.0)[0] == "arrows"
    assert choose(busy, {}, 0.0) is None


def test_what_it_says_picks_the_expression():
    from rd_manager.panel_show import reply_expression
    assert reply_expression("Sorry, I didn't catch that.") == ("question", {}) and reply_expression("I don't know that one.") == ("question", {})
    assert reply_expression('I\'m sorry, I don\'t know what "flibber" means.') == ("question", {}) and reply_expression("I'm not sure about that.") == ("question", {})
    assert reply_expression("My battery is at 28 percent, 35.5 volts, drawing 4.5 amps.") == ("battery", {"level": 0.28})
    assert reply_expression("My battery is at 35.5 volts.") == ("battery", {})          # no percentage known: the picture as it is
    assert reply_expression("It's 8:45 PM.") is None and reply_expression("") is None and reply_expression(None) is None


def test_arrows_follow_each_side_of_the_robot():
    # the panels are named as seen facing the robot: "Left" is on the robot's right side, where the robot's front is
    # to the picture's right; "Right" is on its left side, front to the picture's left
    names = ["Right", "Left"]
    fwd, back = arrow_ways(names, (0.3, 0.3)), arrow_ways(names, (-0.3, -0.3))
    assert fwd == [-1.0, 1.0] and back == [1.0, -1.0]
    spin_left = arrow_ways(names, (-0.1, 0.1))        # turning left on the spot: the left side goes back, the right forward
    assert spin_left == [1.0, 1.0]
    assert arrow_ways(names, (0.03, 0.0)) == [pytest.approx(-0.5), 0.0]         # a slow side is dim, a still one dark


def test_arrows_glide_whatever_the_wheels_do():
    """The command of a real drive wanders and reverses; the chevrons run on at one speed and a side fades through a
    reversal instead of flipping."""
    from rd_face import panel_art
    from rd_manager.panel_show import ArrowMotion
    m, t, shifts, lefts = ArrowMotion(), 100.0, [], []
    for n in range(120):                               # 8 s at 15 frames a second
        cmd = (0.2 + 0.1 * ((n * 7) % 5 - 2) / 2, 0.25) if n < 60 else (-0.2, 0.25)       # jittery, then the left side reverses
        (left, right), shift = m.step(cmd, t)
        shifts.append(shift)
        lefts.append(left)
        t += 1 / 15
    steps = [b - a for a, b in zip(shifts, shifts[1:])]
    assert max(steps) - min(steps) < 1e-6 and steps[0] == pytest.approx(panel_art.ARROW_SPEED / 15)
    assert 0.1 < lefts[59] < 0.3 and lefts[-1] == pytest.approx(-0.2, abs=0.01)
    assert max(abs(b - a) for a, b in zip(lefts[1:], lefts[2:])) < 0.12, "no jump from one frame to the next"
    assert any(abs(v) < 0.03 for v in lefts[60:75]), "it passes through nothing on the way round"
    assert ArrowMotion().step((0.3, 0.3), 5.0) == ((0.0, 0.0), 0.0)             # it fades in from dark


def test_action_watch_reports_ends_once_and_not_a_drives_own_legs():
    w = ActionWatch()
    assert w.feed("run_policy", [(b"old", 4)], 0.0) is None                    # over before it was first seen
    assert w.feed("run_policy", [(b"a", 2)], 1.0) is None
    assert w.feed("run_policy", [(b"a", 4), (b"old", 4)], 2.0) == "tick"
    assert w.feed("run_policy", [(b"a", 4)], 3.0) is None                      # told once
    assert w.feed("run_policy", [(b"b", 1)], 4.0) is None and w.feed("run_policy", [(b"b", 6)], 5.0) == "cross"
    assert w.feed("run_policy", [(b"c", 2)], 6.0) is None and w.feed("run_policy", [(b"c", 5)], 7.0) is None      # cancelled: neither
    # a drive to a landmark through a door: its legs are Nav2 goals of their own and say nothing
    assert w.feed("go_to_landmark", [(b"g", 2)], 10.0) is None
    assert w.feed("navigate_to_pose", [(b"l1", 2)], 10.5) is None and w.feed("navigate_to_pose", [(b"l1", 4)], 20.0) is None
    assert w.feed("navigate_to_pose", [(b"l2", 2)], 21.0) is None and w.feed("navigate_to_pose", [(b"l2", 4)], 30.0) is None
    assert w.feed("go_to_landmark", [(b"g", 4)], 30.2) == "tick"
    # whichever of the two ends is heard first
    assert w.feed("go_to_landmark", [(b"h", 2)], 40.0) is None and w.feed("navigate_to_pose", [(b"l3", 2)], 40.5) is None
    assert w.feed("go_to_landmark", [(b"h", 6)], 50.0) == "cross" and w.feed("navigate_to_pose", [(b"l3", 6)], 50.3) is None
    # a goal straight to Nav2 (a click on the map) is its own drive
    assert w.feed("navigate_to_pose", [(b"m", 2)], 60.0) is None and w.feed("navigate_to_pose", [(b"m", 4)], 70.0) == "tick"


class FakeWled:
    """Answers /json with a 64 x 48 matrix in two segments and collects the realtime UDP packets."""

    def __init__(self):
        self.packets = []
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.bind(("127.0.0.1", 0))
        self.udp.settimeout(0.1)
        body = json.dumps({"info": {"leds": {"matrix": {"w": 64, "h": 48}}},
                           "state": {"seg": [{"id": 0, "start": 0, "stop": 32, "startY": 0, "stopY": 48, "n": "Right"},
                                             {"id": 1, "start": 32, "stop": 64, "startY": 0, "stopY": 48, "n": "Left"}]}}).encode()

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        self.http = HTTPServer(("127.0.0.1", 0), H)
        self.alive = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        while self.alive:
            try:
                self.packets.append(self.udp.recv(2048))
            except socket.timeout:
                pass

    @property
    def url(self):
        return f"http://127.0.0.1:{self.http.server_address[1]}"

    def frames(self):
        """The pictures received, each put together from its DDP packets up to the one that says "show it": bytes
        per frame (None for a frame with a gap in it)."""
        out, cur = [], {}
        for p in list(self.packets):
            if p == END:
                continue
            assert p[0] in (0x40, 0x41) and p[2] == 1 and int.from_bytes(p[8:10], "big") == len(p) - 10
            cur[int.from_bytes(p[4:8], "big")] = p[10:]
            if p[0] == 0x41:                                       # the push flag: the WLED redraws here, and only here
                data, ok = b"", True
                for off in sorted(cur):
                    ok = ok and off == len(data)
                    data += cur[off]
                out.append(data if ok else None)
                cur = {}
        return out

    def close(self):
        self.alive = False
        self.http.shutdown()
        self.udp.close()


@pytest.fixture
def wled():
    w = FakeWled()
    yield w
    w.close()


def wait(cond, seconds=4.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_a_trigger_shows_the_picture_and_gives_the_panels_back(wled, tmp_path):
    show = PanelShow(wled.url, tmp_path / "p.json", udp_port=wled.udp.getsockname()[1], ddp_port=wled.udp.getsockname()[1], fps=30)
    try:
        assert show.trigger("tick", seconds=0.5) and not show.trigger("nope")
        assert wait(lambda: show.showing == "tick" and len(wled.packets) >= 7)
        assert wait(lambda: show.showing is None and wled.packets[-1] == END)
        pk = [p for p in wled.packets if p != END]
        # whole frames: seven packets each, six that only fill in and a seventh that says "show it" (a frame sent as
        # packets that each redraw tears on the panels)
        assert [p[0] for p in pk[:7]] == [0x40] * 6 + [0x41] and len(pk) % 7 == 0 and all(len(p) <= 1450 for p in pk)
        frames = wled.frames()
        assert len(frames) >= 2 and all(f is not None and len(f) == 64 * 48 * 3 for f in frames)
        assert any(frames[-1]), "the picture is dark"
        # the same picture on both panels
        full = frames[-1]
        rows = [full[y * 64 * 3:(y + 1) * 64 * 3] for y in range(48)]
        assert all(r[:96] == r[96:] for r in rows)
        n = len(wled.packets)
        time.sleep(0.4)
        assert len(wled.packets) == n, "nothing is sent once the panels are given back"
    finally:
        show.stop()


def test_the_arms_count_puts_each_number_on_the_panels(wled, tmp_path):
    """Count's cues (rd_arm, /arm/gesture_cue) as the bridge hands them on: 1, 2, 3 one after the other with no dark
    frame between, the last held, then the panels given back. Switched off, nothing is shown."""
    from types import SimpleNamespace

    from rd_face import panel_art
    from rd_manager.ros_bridge import RosBridge
    show = PanelShow(wled.url, tmp_path / "p.json", udp_port=wled.udp.getsockname()[1], ddp_port=wled.udp.getsockname()[1], fps=30)
    bridge = RosBridge.__new__(RosBridge)
    bridge.panel_event = show.event
    cue = lambda **c: RosBridge._on_gesture_cue(bridge, SimpleNamespace(data=json.dumps(c)))      # noqa: E731
    still = {n: panel_art.frame("number", 64, 48, [(0, 0, 32, 48), (32, 0, 64, 48)], 1.0, n=n) for n in (1, 2, 3)}
    try:
        for n, seconds in ((1, 0.4), (2, 0.4), (3, 0.7)):
            cue(gesture="count", n=n, of=3, seconds=seconds)
            assert wait(lambda: still[n] in wled.frames()), f"the {n} never stood on the panels"
            time.sleep(max(0.0, seconds - 0.3))
        assert wait(lambda: show.showing is None and wled.packets[-1] == END)
        frames = wled.frames()
        assert all(f is not None and any(f) for f in frames), "a dark or torn frame in the middle of the count"
        seen = [n for f in frames for n in (1, 2, 3) if f == still[n]]
        assert [n for i, n in enumerate(seen) if i == 0 or seen[i - 1] != n] == [1, 2, 3]
        assert frames[-1] == still[3]
        # not a count, not a number it has, or not a cue at all: nothing
        before = len(wled.packets)
        cue(gesture="wave", n=1, seconds=1.0)
        cue(gesture="count", n=7, seconds=1.0)
        RosBridge._on_gesture_cue(bridge, SimpleNamespace(data="not json"))
        show.enable("number", False)
        cue(gesture="count", n=1, of=3, seconds=0.4)
        time.sleep(0.4)
        assert len(wled.packets) == before
    finally:
        show.stop()


def test_switches_are_kept_and_govern_the_expressions_own_moments(wled, tmp_path):
    f = tmp_path / "d" / "p.json"
    show = PanelShow(wled.url, f, udp_port=wled.udp.getsockname()[1], ddp_port=wled.udp.getsockname()[1], fps=30)
    try:
        assert show.enabled["tick"] is True and show.enabled["disco"] is False             # the ball starts off
        show.enable("tick", False)
        show.enable("disco", True)
        with pytest.raises(KeyError):
            show.enable("heart", False)                                                    # the face's, not this file's
        assert json.loads(f.read_text())["tick"] is False
        again = PanelShow(wled.url, f, udp_port=wled.udp.getsockname()[1], ddp_port=wled.udp.getsockname()[1])
        assert again.enabled["tick"] is False and again.enabled["disco"] is True and again.enabled["cross"] is True
        # what goes with music is one of three: the panels' own effect, the tree, the ball
        assert show.music == "disco" and again.music == "disco" and json.loads(f.read_text())["music"] == "disco"
        show.pick_music("tree")
        assert show.music == "tree" and show.enabled["disco"] is False and json.loads(f.read_text())["music"] == "tree"
        show.enable("disco", True)
        show.enable("disco", False)                                                        # the ball off: back to the panels' own
        assert show.music == "sound" and show.enabled["disco"] is False
        with pytest.raises(KeyError):
            show.pick_music("heart")
        old = tmp_path / "old.json"
        old.write_text(json.dumps({"disco": True}))                                        # a file from before the choice
        assert PanelShow(wled.url, old).music == "disco" and PanelShow(wled.url, tmp_path / "none.json").music == "sound"
        assert show.event("tick") is False                                                 # switched off: its moment passes
        time.sleep(0.3)
        assert wled.packets == []
        assert show.trigger("tick", seconds=0.3)                                           # the button still shows it
        assert wait(lambda: len(wled.packets) >= 7)
        assert show.event("cross", seconds=0.3) is True
        assert wait(lambda: show.showing is None and wled.packets[-1] == END)
    finally:
        show.stop()


def test_the_robots_state_brings_them_up_and_someone_elses_drawing_holds_them_back(wled, tmp_path):
    sig = {}
    show = PanelShow(wled.url, tmp_path / "p.json", signals=lambda: sig, udp_port=wled.udp.getsockname()[1], ddp_port=wled.udp.getsockname()[1], fps=30)
    try:
        show.start()
        time.sleep(0.3)
        assert wled.packets == [] and show.showing is None
        sig["voice"] = "thinking"
        assert wait(lambda: show.showing == "thinking")
        sig["wheels"] = (0.2, -0.2)                     # listening and thinking come before the arrows
        time.sleep(0.2)
        assert show.showing == "thinking"
        sig["voice"] = "idle"
        assert wait(lambda: show.showing == "arrows")
        show.yield_to("the face's heart", 0.5)          # the face draws its heart: these stop at once, and come back after
        assert wait(lambda: show.showing is None and wled.packets[-1] == END, 1.0)
        n = len(wled.packets)
        time.sleep(0.25)
        assert len(wled.packets) == n
        assert wait(lambda: show.showing == "arrows", 2.0)
        show.yield_to("the tree", True)
        assert wait(lambda: show.showing is None)
        assert show.trigger("tick", seconds=0.2)        # not even a trigger draws over the tree
        time.sleep(0.4)
        assert show.showing is None
        show.yield_to("the tree", False)
        assert wait(lambda: show.showing == "arrows")
        sig.clear()
        assert wait(lambda: show.showing is None and wled.packets[-1] == END)
    finally:
        show.stop()


def test_no_panels_is_no_error(tmp_path):
    show = PanelShow("", tmp_path / "p.json")
    show.start()
    assert show.trigger("tick") is False and show.event("tick") is False and show.state()["showing"] is None


def test_the_stop_polygon_is_the_collision_monitors_own():
    """The robot's own parameter file: the polygon, its frame, how many points stop it, and the scans it reads."""
    from pathlib import Path
    cfg = Path(__file__).resolve().parents[2] / "rd_base" / "config" / "collision_monitor.yaml"
    p = stop_polygon(cfg)
    assert p["frame"] == "base_footprint" and p["min_points"] == 4 and len(p["points"]) >= 3
    assert p["scans"] == ["/rp_s1_lidar/scan_filtered", "/rp_s2e_lidar/scan_filtered"]
    xs = [x for x, _ in p["points"]]
    assert 0.4 < max(xs) < 0.7 and min(xs) < 0, "it reaches past the nose and covers the tail"
    assert stop_polygon("/nonexistent.yaml") is None


def test_lidar_points_are_counted_in_the_robots_frame():
    import math

    import numpy as np
    poly = [[0.3, 0.32], [0.5, 0.0], [0.3, -0.32], [-0.35, -0.32], [-0.35, 0.32]]
    # a lidar 0.2 m ahead of the robot's middle, looking forward: five returns 0.25 m dead ahead (0.45 m from the middle:
    # inside the nose), the rest far away; one return is no return at all
    n = 90
    ranges = [5.0] * n
    for i in range(43, 48):
        ranges[i] = 0.25
    ranges[10] = float("inf")
    amin, inc = -math.pi / 2, math.pi / (n - 1)
    pts = scan_points(ranges, amin, inc, 0.05, 12.0, (0.2, 0.0, 0.1), (0.0, 0.0, 0.0, 1.0))
    assert len(pts) == n - 1 and count_inside(pts, poly) == 5
    # the same lidar turned to look backwards sees them behind the robot: outside (the tail ends at -0.35)... at 0.25 m
    back = scan_points(ranges, amin, inc, 0.05, 12.0, (0.2, 0.0, 0.1), (0.0, 0.0, 1.0, 0.0))
    near = back[np.hypot(back[:, 0], back[:, 1]) < 1.0]
    assert count_inside(back, poly) == 5 and len(near) == 5 and np.allclose(near[:, 0], -0.05, atol=0.01)
    # mounted upside down (a half turn about its own x axis): left and right change places, ahead stays ahead
    left = [5.0] * n
    left[n - 1] = 0.3                                  # a return at +90 degrees: 0.3 m to the lidar's left
    up = scan_points(left, amin, inc, 0.05, 12.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    down = scan_points(left, amin, inc, 0.05, 12.0, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    assert up[-1][1] == pytest.approx(0.3) and down[-1][1] == pytest.approx(-0.3) and down[-1][0] == pytest.approx(up[-1][0], abs=1e-6)
    assert count_inside(np.zeros((0, 2)), poly) == 0 and count_inside(pts, []) == 0


def test_the_bridge_keeps_the_hooks_the_server_hands_it():
    """The server sets the bridge's panel hooks as soon as it has made it; the bridge's own set-up runs seconds later
    on its thread. That set-up once reset them to None, and nothing came up on the panels by itself."""
    import inspect
    from rd_manager.ros_bridge import RosBridge
    b = RosBridge(log=lambda *a: None)
    assert b.panel_event is None and b.panel_yield is None and b.panel_wants is None       # there from the start
    later = inspect.getsource(RosBridge._subscribe)
    assert not any(f"self.{hook} =" in later for hook in ("panel_event", "panel_yield", "panel_wants"))
    # the same for everything the server hands the bridge, whatever it is (the GPS's path and ground map were wiped
    # the same way until 2026-12-06: on the robot the outdoor path never began)
    import re
    from rd_manager import server
    handed = set(re.findall(r"^ {8}B\.(\w+) = ", inspect.getsource(server), re.M))      # set while the app is built, not in a request
    assert {"gps_track", "gps_map", "panel_wants"} <= handed
    assert b.gps_track is None and b.gps_map is None
    assert [h for h in sorted(handed) if re.search(rf"self\.{h} = ", later)] == []
