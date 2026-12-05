"""The HTTP API without ROS (the GPU box's mode): pages, maps, landmarks, routes, evals, services, datasets, and
the Panels tab against a fake WLED (its JSON API and its live pixel WebSocket on one loopback port)."""
import asyncio
import http
import json
import shutil
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rd_manager.server import build_app
from rd_manager.supervisor import FakeSupervisor

PKG = Path(__file__).resolve().parents[1]


def _app(tmp_path, monkeypatch, supervisor_url, **kw):
    shutil.copytree(PKG.parent / "rd_nav" / "maps", tmp_path / "maps")
    shutil.copytree(PKG.parent / "rd_nav" / "landmarks", tmp_path / "landmarks")
    (tmp_path / "routes").mkdir()
    (tmp_path / "outputs" / "datasets").mkdir(parents=True)
    monkeypatch.delenv("RD_EVALS_DIR", raising=False)
    monkeypatch.setenv("RD_DOOR_CONFIG", str(tmp_path / "door_pass.yaml"))       # the door pass's settings file, not the robot's
    monkeypatch.setenv("RD_FACE_SETTINGS", str(tmp_path / "face_settings.yaml"))  # the face's switches, likewise
    return build_app(ros=False, sim=False, data_dir=str(tmp_path), robot_url="http://robot:8092", supervisor_url=supervisor_url,
                     maps_dir=tmp_path / "maps", landmarks_dir=tmp_path / "landmarks", routes_dir=tmp_path / "routes", **kw)


@pytest.fixture
def client(tmp_path, monkeypatch):
    fake = FakeSupervisor(["rd_base", "rd_nav", "rd_slam"]).start()
    try:
        yield TestClient(_app(tmp_path, monkeypatch, fake.url))
    finally:
        fake.stop()


class FakeWled:
    """A WLED on loopback: /json/si and /json/eff over HTTP, and on /ws the live pixel stream once asked ({"lv":true}):
    binary "L", 2, width, height, RGB per pixel. The frames count up in their first pixel."""
    W, H = 32, 16
    SI = {"info": {"name": "Disco Panels", "ver": "0.15.0", "live": False, "leds": {"fps": 30, "matrix": {"w": W, "h": H}}},
          "state": {"on": True, "bri": 128, "seg": [{"id": 0, "n": "Right", "start": 0, "stop": 16, "startY": 0, "stopY": 16, "on": True, "fx": 1},
                                                     {"id": 1, "start": 16, "stop": 32, "startY": 0, "stopY": 16, "on": True, "fx": 7},
                                                     {"id": 2, "start": 0, "stop": 0}]}}
    EFF = ["Solid", "Blink", "Breathe"]

    def start(self):
        self.asked, self.released, self.ready = [], threading.Event(), threading.Event()
        threading.Thread(target=lambda: asyncio.run(self._main()), daemon=True).start()
        assert self.ready.wait(5.0)
        return self

    def stop(self):
        self.loop.call_soon_threadsafe(self.done.set)

    async def _main(self):
        from websockets.legacy.server import serve
        self.loop, self.done = asyncio.get_running_loop(), asyncio.Event()
        async with serve(self._ws, "127.0.0.1", 0, process_request=self._http) as server:
            self.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            self.ready.set()
            await self.done.wait()

    async def _http(self, path, headers):
        body = {"/json/si": self.SI, "/json/eff": self.EFF}.get(path)
        if body is not None:
            return http.HTTPStatus.OK, [("Content-Type", "application/json")], json.dumps(body).encode()
        return None                                         # /ws: go on with the WebSocket handshake

    async def _ws(self, ws, path=None):
        stream = None

        async def frames():
            n = 0
            while True:
                await ws.send(b"L" + bytes([2, self.W, self.H]) + bytes([n % 256, 0, 40]) * (self.W * self.H))
                n += 1
                await asyncio.sleep(0.03)
        try:
            async for msg in ws:
                lv = json.loads(msg).get("lv")
                self.asked.append(lv)
                if lv and stream is None:
                    stream = asyncio.ensure_future(frames())
                elif lv is False:
                    self.released.set()
        finally:
            if stream:
                stream.cancel()


def test_pages_and_static(client):
    for path in ("/", "/live/", "/live/3d", "/backdoor/", "/arm/", "/folks/"):
        r = client.get(path)
        assert r.status_code == 200 and "<html" in r.text.lower(), path
    assert client.get("/app.js").status_code == 200
    assert client.get("/static/drivepad.js").status_code == 200
    assert client.get("/static/vendor/three.module.min.js").status_code == 200
    assert client.get("/healthz").json()["ros"] is False


def test_odometry_check_without_ros(client):
    """The Backdoor page carries the odometry check; with no ROS it says so and takes no command."""
    assert client.get("/api/odom_check").json()["running"] is False
    assert client.post("/api/odom_check", json={"cmd": "straight", "distance": 2.0}).status_code == 503
    page = client.get("/static/pages/backdoor.html").text
    assert "<b>Odometry</b>" in page and "/api/odom_check" in page
    # the door pass switch: off and not running without ROS, and it cannot be set
    assert client.get("/api/nav/door_pass").json() == {"running": False, "on": False}
    assert client.post("/api/nav/door_pass", json={"on": True}).status_code == 503
    assert "/api/nav/door" in page and "/api/nav/restart" in page and 'id="sec-doors"' in page
    # the menu down the left: every entry has its section, every section its entry, and HALT is in the menu itself
    import re
    entries = re.findall(r'<a href="#([a-z]+)">', page[page.index('<nav id="menu">'):page.index("</nav>")])
    assert sorted(entries) == sorted(re.findall(r'<div class="card" id="sec-([a-z]+)">', page)) and len(entries) == 8
    names = re.findall(r'<a href="#[a-z]+">([^<]+)</a>', page)
    assert names == sorted(names, key=str.lower)                               # the menu is in alphabetical order
    assert "/api/halt" in page[page.index('<nav id="menu">'):page.index("</nav>")]


def test_map_and_pose_without_ros(client):
    m = client.get("/api/map").json()
    assert m["name"] == "demo.yaml" and m["resolution"] == 0.05
    assert client.get("/map.png").content[:4] == b"\x89PNG"
    p = client.get("/api/pose").json()
    assert p["pose"] is None and p["ros_up"] is False
    assert client.get("/api/scans").json()["scans"] == {}
    assert client.post("/api/drive", json={"vx": 0.1, "wz": 0}).status_code == 503
    assert client.post("/api/voice/text", json={"text": "robot disco hello"}).status_code == 503
    assert client.post("/api/voice/text", json={"text": "   "}).status_code == 400
    assert client.get("/api/voice").json() == {}
    assert client.get("/api/cameras").json()["cameras"][0]["alive"] is False


def test_maps_tab(client):
    d = client.get("/api/maps").json()
    assert d["active"] == "demo" and d["units"]["rd_nav"] == "STOPPED" and d["source"] == "live"
    assert client.get("/api/maps/demo.png").status_code == 200
    r = client.post("/api/maps/slam/start", json={"mode": "new", "name": "kitchen"}).json()
    assert r["ok"] and client.get("/api/maps").json()["mapping"] is True
    assert client.post("/api/maps/slam/stop", json={}).json()["active"] == "demo"
    assert client.post("/api/maps/demo/activate", json={"restart": False}).json()["active"] == "demo"
    assert client.delete("/api/maps/demo").status_code == 400          # the active map
    png = client.get("/api/maps/demo.png").content
    import base64
    r = client.post("/api/maps/demo/draw", json={"png": "data:image/png;base64," + base64.b64encode(png).decode(), "save_as": "zone_copy"}).json()
    assert r["map"]["name"] == "zone_copy"
    assert client.delete("/api/maps/zone_copy").json()["ok"]
    assert client.post("/api/maps/demo/keepout").json()["cells"]["top_box"] > 0


def test_landmarks_and_tasks(client):
    d = client.get("/api/landmarks").json()
    assert {lm["id"] for lm in d["landmarks"]} >= {"charger", "dining-room"} and d["map"] == "demo"
    assert client.post("/api/landmarks", json={}).status_code == 503                        # no ROS: no capture
    r = client.post("/api/landmarks", json={"name": "Kitchen", "x": 1.0, "y": 2.0, "yaw": 0.5}).json()
    assert r["landmark"]["id"] == "kitchen" and r["landmark"]["map"] == "demo"
    t = client.post("/api/landmarks/kitchen/tasks", json={"name": "Make coffee", "model": "coffee_v1", "task": "make coffee", "seconds": 45}).json()["task"]
    assert t["id"] == "make-coffee" and t["seconds"] == 45.0
    t2 = client.post("/api/landmarks/kitchen/tasks/make-coffee", json={"done_when": "closed"}).json()["task"]
    assert t2["done_when"] == "closed"
    assert client.post("/api/landmarks/kitchen/tasks/make-coffee/run").status_code == 503     # no ROS
    assert client.delete("/api/landmarks/kitchen/tasks/make-coffee").json()["ok"]
    assert client.post("/api/landmarks/kitchen", json={"name": "Kitchen 2"}).json()["landmark"]["name"] == "Kitchen 2"
    assert client.delete("/api/landmarks/kitchen").json()["ok"]
    assert client.delete("/api/landmarks/kitchen").status_code == 404


def test_routes(client):
    assert client.get("/api/routes").json()["routes"] == []
    wps = [{"name": "a", "position": {"x": 1, "y": 2, "z": 0}, "orientation": {"w": 1}, "post_actions": [{"say": "hi"}]},
           {"name": "b", "position": {"x": 3, "y": 4, "z": 0}, "orientation": {"w": 1}}]
    r = client.post("/api/route?name=test route", json={"waypoints": wps}).json()
    assert r["ok"] and "2 segment" in r["check"]
    d = client.get("/api/route?name=test route").json()
    assert [w["name"] for w in d["waypoints"]] == ["a", "b"] and d["map"] == "demo"
    assert client.get("/api/routes").json()["routes"] == ["test route"]
    assert client.post("/api/route/run", json={"name": "test route"}).status_code == 503       # no ROS
    assert client.delete("/api/route?name=test route").json()["ok"]


def test_evals_models_datasets(client):
    assert client.get("/api/evals").json()["evals"] == []
    r = client.post("/api/evals", json={"name": "20261107_x", "task": "pick", "model": "m1", "episodes": 2, "successes": 1}).json()
    assert r["success_rate"] == 0.5
    client.post("/api/evals/20261107_x/annotate", json={"rating": 3, "notes": "ok"})
    assert client.get("/api/evals/groups").json()["groups"][0]["rating"] == 3.0
    assert client.get("/api/evals/20261107_x/video").status_code == 404
    m = client.get("/api/models").json()
    assert m["models"] == [] and m["runs"] == []
    assert client.get("/api/datasets").json()["datasets"] == []


def test_services_and_robot_tabs(client):
    s = client.get("/api/services").json()
    assert s["reachable"] and {x["name"] for x in s["services"]} == {"rd_base", "rd_nav", "rd_slam"}
    assert client.post("/api/services/rd_nav", json={"action": "start"}).json()["ok"]
    assert client.get("/api/services/rd_nav/log").json()["lines"]
    assert client.post("/api/services/rd_nav", json={"action": "dance"}).status_code == 400
    assert client.get("/api/activity").json()["reachable"]
    r = client.get("/api/robot").json()
    assert r["reachable"] is False and r["url"] == "http://robot:8092/teleop/"
    assert client.get("/api/route_editor").json()["url"] == "http://robot:8092/live/"
    assert client.get("/api/folks").json()["reachable"] is False
    assert client.get("/api/volume").json()["volume"] is None
    assert client.get("/api/panels").json() == {"url": "", "reachable": False, "info": None}       # no panels configured
    # no Panels tab any more: the panels are drawn on the robot in the 3D view, from the same two endpoints
    assert 'data-view="panels"' not in client.get("/").text and "l-panels" in client.get("/3d").text


def test_panels_tab(tmp_path, monkeypatch):
    wled = FakeWled().start()
    try:
        with TestClient(_app(tmp_path, monkeypatch, "", panels_url=wled.url)) as c:
            r = c.get("/api/panels").json()
            assert r["reachable"] and r["url"] == wled.url + "/"
            i = r["info"]
            assert (i["name"], i["w"], i["h"], i["on"], i["bri"], i["live"]) == ("Disco Panels", 32, 16, True, 128, False)
            assert [(g["name"], g["x0"], g["x1"], g["y0"], g["y1"], g["effect"]) for g in i["segments"]] == \
                [("Right", 0, 16, 0, 16, "Blink"), ("segment 1", 16, 32, 0, 16, "7")]       # unnamed -> "segment n"; unknown effect -> its number
            # two tabs share the one stream the WLED gives out
            with c.websocket_connect("/ws/panels") as a, c.websocket_connect("/ws/panels") as b:
                fa, fb = a.receive_bytes(), b.receive_bytes()
                for f in (fa, fb):
                    assert f[:4] == b"L\x02\x20\x10" and len(f) == 4 + 32 * 16 * 3 and f[5:7] == bytes([0, 40])
                assert a.receive_bytes()[4] != fa[4]                                        # it keeps coming
            assert wled.asked.count(True) == 1                                              # one upstream connection for both
            assert wled.released.wait(8.0), "the relay did not hand the stream back after the last tab left"
    finally:
        wled.stop()


def test_panels_unreachable(tmp_path, monkeypatch):
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{s.getsockname()[1]}"
    s.close()                                                                               # nothing listens here
    c = TestClient(_app(tmp_path, monkeypatch, "", panels_url=url))
    assert c.get("/api/panels").json() == {"url": url + "/", "reachable": False, "info": None}


def test_teleop_page_and_its_config(client):
    r = client.get("/teleop/")
    assert r.status_code == 200 and "btn-teleop" in r.text and "/static/pages/robot/robot.js" in r.text
    assert client.get("/static/pages/robot/robot.js").status_code == 200 and client.get("/static/pages/robot/robot.css").status_code == 200
    c = client.get("/api/teleop/config").json()
    assert c["mode"] == "teleop" and c["api"] >= 2 and set(c["cams"]) == {"scene", "side", "wrist"}
    assert client.get("/api/teleop").json()["running"] is False                   # no ROS in this test
    assert client.post("/api/teleop/cmd", json={"name": "rec"}).status_code == 503
    assert client.get("/api/robot").json()["url"].endswith("/teleop/")


def test_dataset_import_passes_the_pages_fields(client, tmp_path):
    src = tmp_path / "elsewhere" / "ds_a"
    (src / "meta").mkdir(parents=True)
    (src / "meta" / "info.json").write_text("{}")
    r = client.post("/api/datasets/add", json={"remote": None, "source": str(src), "as_name": "ds_copy"})
    assert r.status_code == 200 and r.json()["name"] == "ds_copy"       # was a TypeError: the server passed name=
    assert client.post("/api/datasets/add", json={"remote": None, "source": None, "as_name": None}).status_code == 400


def test_home_assistant_card(client, tmp_path, monkeypatch):
    """The Backdoor page's Home Assistant card: its settings go to the robot's own voice.env, the token goes in and
    never comes back out, and a bad address or name is refused with the reason."""
    env = tmp_path / "voice.env"
    env.write_text("ANTHROPIC_API_KEY=keep\n")
    monkeypatch.setenv("RD_VOICE_ENV", str(env))
    assert "Home Assistant" in client.get("/backdoor/").text
    assert client.get("/api/homeassistant").json() == {"url": "", "token_set": False, "aliases": ""}
    assert client.get("/api/homeassistant?check=1").json()["check"] == {"ok": False, "message": "no address set"}

    r = client.post("/api/homeassistant", json={"url": "http://127.0.0.1:9/", "token": "sekrit-token", "aliases": "Reading Lamp = light.den_lamp\n\nthe tree=switch.outlet_3"})
    d = r.json()
    assert r.status_code == 200 and d["url"] == "http://127.0.0.1:9" and d["token_set"] is True
    assert d["aliases"] == "reading lamp = light.den_lamp\nthe tree = switch.outlet_3"
    assert d["check"]["ok"] is False and "no answer from http://127.0.0.1:9" in d["check"]["message"] and "takes it when it starts" in d["voice"]
    assert "sekrit-token" not in r.text and "sekrit-token" not in client.get("/api/homeassistant?check=1").text
    text = env.read_text()
    assert "ANTHROPIC_API_KEY=keep\n" in text and "HASS_TOKEN=sekrit-token\n" in text and (env.stat().st_mode & 0o777) == 0o600

    # an empty token keeps the saved one; forget_token removes it
    assert client.post("/api/homeassistant", json={"url": "http://127.0.0.1:9", "token": ""}).json()["token_set"] is True
    assert "HASS_TOKEN=sekrit-token\n" in env.read_text() and "HASS_ALIASES='reading lamp=light.den_lamp; the tree=switch.outlet_3'" in env.read_text()
    assert client.post("/api/homeassistant", json={"forget_token": True}).json()["token_set"] is False

    # refused, and nothing written
    before = env.read_text()
    bad = client.post("/api/homeassistant", json={"url": "ha.local:8123"})
    assert bad.status_code == 400 and "http://" in bad.json()["detail"]
    bad = client.post("/api/homeassistant", json={"url": "http://ha.local:8123", "aliases": "lamp = light.x\njust words"})
    assert bad.status_code == 400 and "line 2" in bad.json()["detail"] and env.read_text() == before
    t = client.post("/api/homeassistant/test", json={"url": "http://127.0.0.1:9", "token": "x"})
    assert t.status_code == 200 and t.json()["ok"] is False and env.read_text() == before


def test_home_assistant_token_stays_with_its_address(client, tmp_path, monkeypatch):
    """The saved token is only ever sent to the address it was saved with: trying or saving another address without
    typing a token is refused, so nobody on the network can have the robot hand the token to a machine of theirs."""
    import http.server

    got = []

    class Other(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            got.append(self.headers.get("Authorization"))
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(b'{"version": "1", "location_name": "x"}' if self.path == "/api/config" else b"[]")

        def log_message(self, *a):
            pass

    other = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Other)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    try:
        there = f"http://127.0.0.1:{other.server_port}"
        env = tmp_path / "voice.env"
        monkeypatch.setenv("RD_VOICE_ENV", str(env))
        assert client.post("/api/homeassistant", json={"url": "http://127.0.0.1:9", "token": "sekrit-token"}).status_code == 200
        before = env.read_text()
        for path in ("/api/homeassistant/test", "/api/homeassistant"):
            r = client.post(path, json={"url": there, "token": ""})
            assert r.status_code == 400 and "typed again" in r.json()["detail"], path
        assert got == [] and env.read_text() == before
        # the saved address with the saved token, and another address with a typed one, both go through
        assert client.post("/api/homeassistant/test", json={"url": "http://127.0.0.1:9/"}).status_code == 200
        r = client.post("/api/homeassistant", json={"url": there, "token": "new-token"})
        assert r.status_code == 200 and r.json()["check"]["ok"] is True and set(got) == {"Bearer new-token"}
    finally:
        other.shutdown()


def test_door_settings(client, tmp_path):
    """The Backdoor page's Doors section: the door pass's settings are checked and kept in a file; with no ROS there
    is no running navigation to set them on, and none to restart."""
    d = client.get("/api/nav/door").json()
    keys = [s["key"] for s in d["settings"]]
    assert keys == ["door_pass", "door_max_opening", "door_run_up", "door_speed", "door_timeout_sec"]
    assert d["live"] is None and d["saved"]["door_run_up"] == 1.9 and d["restart"] == {"running": False, "log": [], "t": 0.0, "ok": None}
    assert not (tmp_path / "door_pass.yaml").exists()
    r = client.post("/api/nav/door", json={"values": {"door_pass": True, "door_run_up": "1.5", "door_speed": 0.1}})
    assert r.status_code == 200 and r.json()["message"] == "saved; the navigation is not running: in use when it starts"
    assert r.json()["saved"] == {"door_pass": True, "door_max_opening": 0.85, "door_run_up": 1.5, "door_speed": 0.1, "door_timeout_sec": 180.0}
    assert client.get("/api/nav/door").json()["saved"] == r.json()["saved"]
    before = (tmp_path / "door_pass.yaml").read_text()
    assert "door_pass: true" in before and "door_run_up: 1.5" in before
    for values, part in (({"door_speed": 2}, "speed through: 2 m/s is outside"), ({"door_run_up": ""}, "run-up"), ({"nope": 1}, "not a door setting")):
        bad = client.post("/api/nav/door", json={"values": values})
        assert bad.status_code == 400 and part in bad.json()["detail"], bad.text
    assert client.post("/api/nav/door", json={}).status_code == 400
    assert (tmp_path / "door_pass.yaml").read_text() == before
    assert client.post("/api/nav/restart").status_code == 503                    # no ROS: nothing to put back on the map


def test_face_gestures(client):
    """The Backdoor page's Expressions section: the mouth gestures come from rd_face; without ROS none can be made."""
    d = client.get("/api/face/gestures").json()
    assert d["listeners"] == 0 and len(d["gestures"]) == 15 and {"grin", "shocked", "slack_jawed"} <= set(d["gestures"])
    bad = client.post("/api/face/gesture", json={"name": "moustache"})
    assert bad.status_code == 400 and "no gesture 'moustache'" in bad.json()["detail"]
    assert client.post("/api/face/gesture", json={"name": "Slack Jawed"}).status_code == 503       # a real one: no ROS to send it
    page = client.get("/static/pages/backdoor.html").text
    assert 'id="sec-expressions"' in page and "/api/face/gesture" in page and "/api/panels/heart" in page


def test_hello_switch(client, tmp_path):
    """The Backdoor page's hello switch: kept in the face's settings file; with no ROS there is no face to set it on."""
    assert client.get("/api/face/greeting").json() == {"on": None, "saved": None}
    r = client.post("/api/face/greeting", json={"on": False})
    assert r.status_code == 200 and r.json() == {"ok": True, "on": None, "saved": False, "message": "saved; the face is not running: in use when it starts"}
    assert "greeting_enabled: false" in (tmp_path / "face_settings.yaml").read_text()
    assert client.get("/api/face/greeting").json() == {"on": None, "saved": False}
    assert client.post("/api/face/greeting", json={"on": True}).json()["saved"] is True
    assert client.post("/api/face/greeting", json={"on": "yes"}).status_code == 400
    page = client.get("/static/pages/backdoor.html").text
    assert 'id="hello"' in page and "/api/face/greeting" in page
