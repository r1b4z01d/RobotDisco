"""The player of the panel expressions (rd_manager/panel_show.py), against a stand-in WLED on loopback. No ROS."""
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from rd_manager.panel_show import ActionWatch, PanelShow, arrow_ways, choose

ALL_ON = {n: True for n in ("tick", "cross", "question", "listening", "thinking", "battery", "arrows", "zzz", "stop", "disco")}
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
    # the low battery shows five seconds of every minute, and only when low
    assert choose({"battery": 0.1}, ALL_ON, 123.0) == ("battery", {"level": 0.1}) and choose({"battery": 0.1}, ALL_ON, 130.0) is None
    assert choose({"battery": 0.5}, ALL_ON, 123.0) is None
    assert choose({"idle_for": 599}, ALL_ON, 0.0) is None and choose({"idle_for": 601}, ALL_ON, 0.0) == ("zzz", {})
    # a switch that is off takes its expression out, and the next one down shows
    assert choose(busy, {**ALL_ON, "stop": False, "thinking": False}, 0.0)[0] == "arrows"
    assert choose(busy, {}, 0.0) is None


def test_arrows_follow_each_side_of_the_robot():
    names = ["Right", "Left"]                         # the robot's front is to the picture's right on the right panel
    fwd, back = arrow_ways(names, (0.3, 0.3)), arrow_ways(names, (-0.3, -0.3))
    assert fwd[0] > 0 > fwd[1] and back[0] < 0 < back[1]
    spin_left = arrow_ways(names, (-0.1, 0.1))        # turning left on the spot: the left side goes back, the right forward
    assert spin_left[0] > 0 and spin_left[1] > 0
    assert arrow_ways(names, (0.0, 0.2)) == [pytest.approx(0.2 / 0.3), 0.0]
    assert abs(arrow_ways(names, (0.03, 0.03))[0]) == 0.25 and abs(arrow_ways(names, (2.0, 2.0))[0]) == 1.0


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
        """The pictures received, each put together from its packets: {start LED: bytes} per frame."""
        out, cur = [], {}
        for p in list(self.packets):
            if p == END:
                continue
            start = (p[2] << 8) | p[3]
            if start == 0 and cur:
                out.append(cur)
                cur = {}
            cur[start] = p[4:]
        return out + ([cur] if cur else [])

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
    show = PanelShow(wled.url, tmp_path / "p.json", udp_port=wled.udp.getsockname()[1], fps=30)
    try:
        assert show.trigger("tick", seconds=0.5) and not show.trigger("nope")
        assert wait(lambda: show.showing == "tick" and len(wled.packets) >= 7)
        assert wait(lambda: show.showing is None and wled.packets[-1] == END)
        pk = [p for p in wled.packets if p != END]
        assert all(p[0] == 4 and p[1] == 2 for p in pk) and {(p[2] << 8) | p[3] for p in pk} == {n * 480 for n in range(7)}
        frames = [f for f in wled.frames() if len(f) == 7]
        assert len(frames) >= 2 and all(sum(len(v) for v in f.values()) == 64 * 48 * 3 for f in frames)
        assert any(frames[-1][480 * 2]), "the picture is dark"
        # the same picture on both panels
        full = b"".join(frames[-1][n * 480] for n in range(7))
        rows = [full[y * 64 * 3:(y + 1) * 64 * 3] for y in range(48)]
        assert all(r[:96] == r[96:] for r in rows)
        n = len(wled.packets)
        time.sleep(0.4)
        assert len(wled.packets) == n, "nothing is sent once the panels are given back"
    finally:
        show.stop()


def test_switches_are_kept_and_govern_the_expressions_own_moments(wled, tmp_path):
    f = tmp_path / "d" / "p.json"
    show = PanelShow(wled.url, f, udp_port=wled.udp.getsockname()[1], fps=30)
    try:
        assert show.enabled["tick"] is True and show.enabled["disco"] is False             # the ball starts off
        show.enable("tick", False)
        show.enable("disco", True)
        with pytest.raises(KeyError):
            show.enable("heart", False)                                                    # the face's, not this file's
        assert json.loads(f.read_text())["tick"] is False
        again = PanelShow(wled.url, f, udp_port=wled.udp.getsockname()[1])
        assert again.enabled["tick"] is False and again.enabled["disco"] is True and again.enabled["cross"] is True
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
    show = PanelShow(wled.url, tmp_path / "p.json", signals=lambda: sig, udp_port=wled.udp.getsockname()[1], fps=30)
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
