"""The HTTP API without ROS (the GPU box's mode): pages, maps, landmarks, routes, evals, services, datasets, and
the Panels tab against a fake WLED (its JSON API and its live pixel WebSocket on one loopback port)."""
import asyncio
import http
import json
import re
import shutil
import threading
import time
import urllib.request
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
    monkeypatch.setenv("RD_KEPT_PARAMS", str(tmp_path / "settings" / "params.yaml"))   # the Settings section's kept values, likewise
    monkeypatch.setenv("RD_ROBOT_OVERLAY", str(tmp_path / "settings" / "robot.yaml"))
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
    assert sorted(entries) == sorted(re.findall(r'<div class="card" id="sec-([a-z]+)">', page)) and len(entries) == 12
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


def test_the_backdoor_has_a_settings_section_for_every_nodes_parameters(client):
    """Bryan, 2026-12-06: "Include all configurable stuff. nav2 collision etc". With no ROS in this test there are no
    nodes to list; the launch test sets a Nav2 value through the same routes."""
    page = client.get("/backdoor/").text
    for mark in ('<a href="#settings">Settings</a>', '<div class="card" id="sec-settings">', 'id="set-find"', 'id="set-changed"',
                 "fetch('/api/settings')", "'/api/settings/node?node='", "fetch('/api/settings/set'", "fetch('/api/settings/reset'",
                 "if (name === 'settings') setLoad();"):
        assert mark in page, mark
    o = client.get("/api/settings").json()
    assert o["groups"] == [{"name": "Robot File", "nodes": [{"node": "robot.yaml", "unit": "", "running": True, "kept": 0}]}]
    assert o["kept"] == 0 and o["file"].endswith("settings/params.yaml") and o["file_ok"] is True and o["ros"] is False
    assert "restart rd_manager" in page                    # a console started before the section was added says so, not nonsense
    assert client.get("/api/settings/changed").json() == {"changed": []}
    # robot.yaml is one more entry: its values kept beside the data and laid over the file, never written into the repository
    from rd_bringup import config
    rows = {p["name"]: p for p in client.get("/api/settings/node", params={"node": "robot.yaml"}).json()["params"]}
    assert rows["battery.low_v"]["value"] == config.base()["battery"]["low_v"] and rows["battery.low_v"]["type"] == "number"
    assert rows["site.weather.latitude"] == {**rows["site.weather.latitude"], "secret": True, "value": None}       # where the house is: not shown
    assert rows["gps.rtk.mountpoint"]["value"] is None and rows["base.footprint"]["read_only"] and rows["arm.tool_voltage"]["read_only"]
    r = client.post("/api/settings/set", json={"node": "robot.yaml", "name": "battery.low_v", "value": "35.5"}).json()
    assert r["kept"] and r["live"] is False and config.load()["battery"]["low_v"] == 35.5 and config.base()["battery"]["low_v"] != 35.5
    assert client.get("/api/settings").json()["kept"] == 1
    assert client.get("/api/settings/changed").json()["changed"] == [{"node": "robot.yaml", "group": "Robot File", "unit": "", "name": "battery.low_v", "value": 35.5}]
    for name, value, code in (("battery.low_v", "low", 400), ("arm.tool_voltage", 24, 400), ("robot.data", "/tmp", 400), ("base.footprint", "[]", 400),
                              ("site.weather.latitude", 1.0, 403), ("gps.rtk.caster", "x", 403), ("no.such", 1, 404)):
        assert client.post("/api/settings/set", json={"node": "robot.yaml", "name": name, "value": value}).status_code == code, name
    assert client.post("/api/settings/reset", json={"node": "robot.yaml", "name": "battery.low_v"}).json()["was_kept"] is True
    assert config.load()["battery"]["low_v"] == config.base()["battery"]["low_v"] and client.get("/api/settings").json()["kept"] == 0
    assert client.get("/api/settings/node", params={"node": "/controller_server"}).status_code == 404
    assert client.post("/api/settings/set", json={"node": "/controller_server", "name": "a"}).status_code == 400
    assert client.post("/api/settings/set", json={"node": "/controller_server", "name": "a", "value": 1}).status_code == 404
    assert client.post("/api/settings/set", json={"node": "/voice", "name": "hass_token", "value": "x"}).status_code == 403
    assert client.post("/api/settings/reset", json={"node": "/voice", "name": "a"}).json()["was_kept"] is False


def test_the_teleop_page_has_a_chip_for_asking_how_it_went(client, tmp_path):
    """Bryan, 2026-12-06: "Add a chip in the vla teleop to enable it." Off until switched on; kept in the data folder."""
    page, script = client.get("/teleop/").text, client.get("/static/pages/robot/robot.js").text
    assert '<label class="cb"' in page and '<input type="checkbox" id="ask-after"> Ask How It Went</label>' in page
    assert 'fetch("/api/after_run", { method: "POST"' in script and "st.ask_after" in script
    assert client.get("/api/after_run").json() == {"enabled": False, "asking": None, "last": None}
    assert client.post("/api/after_run", json={"enabled": "yes"}).status_code == 400
    assert client.post("/api/after_run", json={"enabled": True}).json()["enabled"] is True
    assert json.loads((tmp_path / "ask_after_run.json").read_text()) == {"enabled": True}
    assert client.get("/api/after_run").json()["enabled"] is True
    assert client.post("/api/after_run", json={"enabled": False}).json()["enabled"] is False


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
    assert 'id="sec-expressions"' in page and "/api/expressions" in page and all(f'id="expr-{g}"' in page for g in ("face", "panels", "tail"))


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


def test_expressions(client, tmp_path):
    """The Backdoor page's Expressions: three lists, a switch and a trigger per row, the switches kept in files."""
    d = client.get("/api/expressions").json()
    face, panels, tail = d["face"]["rows"], d["panels"]["rows"], d["tail"]["rows"]
    assert d["face"]["running"] is False and d["panels"]["configured"] is False and d["panels"]["showing"] is None and d["panels"]["signals"] is None
    assert [r["name"] for r in face][:3] == ["wink", "hum", "grin"] and len(face) == 16
    assert all(r["enabled"] is True for r in face) and all(len(r["points"]) >= 2 for r in face[1:])
    names = [r["name"] for r in panels]
    assert names == ["heart", "sound", "tree", "tick", "cross", "question", "listening", "thinking", "battery", "arrows", "zzz", "stop", "disco", "number"]
    on = {r["name"]: r["enabled"] for r in panels}
    # the three that go with music are one choice, the panels' own effect to start with; everything else is on
    assert on["sound"] is True and on["tree"] is False and on["disco"] is False and all(on[n] for n in names if n not in ("sound", "tree", "disco"))
    assert {r["name"] for r in panels if r.get("radio") == "music"} == {"sound", "tree", "disco"}
    assert all(r["auto"] for r in panels if r["enabled"] is not None)
    # the tail: the wave (with its switch) and the arm's gestures, which only go on a click
    assert [r["name"] for r in tail] == ["wave", "receive", "deliver", "raise_roof", "thumbs_up", "point", "fist_bump", "high_five", "groove", "count", "mirror"]
    assert tail[0]["enabled"] is True and all(r["enabled"] is None and r["glyph"] and r["what"] for r in tail[1:]) and d["tail"]["last"] is None
    # the beat tracker: on to start with, nothing heard of it here; its switch is kept
    assert d["beat"] == {"enabled": True, "running": False, "bpm": None, "listening": ""}
    assert client.post("/api/expressions/beat", json={"on": "no"}).status_code == 400
    assert client.post("/api/expressions/beat", json={"on": False}).json()["enabled"] is False
    assert client.get("/api/expressions").json()["beat"]["enabled"] is False
    assert client.post("/api/expressions/beat", json={"on": True}).json()["enabled"] is True
    page = client.get("/static/pages/backdoor.html").text
    assert 'id="expr-beat-on"' in page and "/api/expressions/beat" in page
    # the run length of the swaying gestures: their own to start with; kept beside the switch, neither losing the other
    assert d["run_length"] is None and 'id="expr-run"' in page and "/api/expressions/run_length" in page
    for bad in (2, 500, "long", True):
        assert client.post("/api/expressions/run_length", json={"seconds": bad}).status_code == 400
    assert client.post("/api/expressions/run_length", json={"seconds": 30}).json()["run_length"] == 30
    assert client.post("/api/expressions/beat", json={"on": False}).json()["enabled"] is False
    d2 = client.get("/api/expressions").json()
    assert d2["run_length"] == 30 and d2["beat"]["enabled"] is False
    assert client.post("/api/expressions/run_length", json={"seconds": None}).json()["run_length"] is None
    assert client.post("/api/expressions/beat", json={"on": True}).json()["enabled"] is True
    # a thumbnail for every picture: a PNG of one panel, 32 x 48 LEDs (Sound's is a drawing of equaliser bars: the
    # effect itself is the WLED's own)
    for n in names:
        r = client.get(f"/api/panels/expressions/{n}.png")
        assert r.status_code == 200 and r.content[:8] == b"\x89PNG\r\n\x1a\n" and r.content[16:24] == (64).to_bytes(4, "big") + (96).to_bytes(4, "big")
    # the switches: a panel's in the manager's own file, the face's and the tail's in the face's file
    post = lambda **b: client.post("/api/expressions/enable", json=b)       # noqa: E731
    assert post(group="panels", name="zzz", on=False).json() == {"ok": True, "enabled": False, "live": False}
    assert post(group="panels", name="disco", on=True).status_code == 200
    saved = json.loads((tmp_path / "panel_expressions.json").read_text())
    assert saved["zzz"] is False and saved["disco"] is True and saved["tick"] is True
    assert post(group="face", name="shocked", on=False).status_code == 200 and post(group="face", name="hum", on=False).status_code == 200
    assert post(group="face", name="shocked", on=True).status_code == 200
    assert post(group="face", name="wink", on=False).status_code == 200 and post(group="tail", name="wave", on=False).status_code == 200
    assert post(group="panels", name="heart", on=False).status_code == 200
    text = (tmp_path / "face_settings.yaml").read_text()
    assert 'mouth_gestures_off: "hum"' in text and "wink_enabled: false" in text and "wave_enabled: false" in text and "wled_enabled: false" in text
    d = client.get("/api/expressions").json()
    assert {r["name"]: r["enabled"] for r in d["face"]["rows"]} == {**{r["name"]: True for r in face}, "wink": False, "hum": False}
    assert d["tail"]["rows"][0]["enabled"] is False and {r["name"]: r["enabled"] for r in d["panels"]["rows"]}["heart"] is False
    assert post(group="face", name="nope", on=True).status_code == 404
    music = lambda: {r["name"]: r["enabled"] for r in client.get("/api/expressions").json()["panels"]["rows"] if r.get("radio")}     # noqa: E731
    assert post(group="panels", name="tree", on=True).json()["music"] == "tree" and music() == {"sound": False, "tree": True, "disco": False}
    assert post(group="panels", name="tree", on=False).status_code == 400 and music()["tree"] is True       # a radio button is not switched off
    assert post(group="panels", name="disco", on=True).status_code == 200 and music() == {"sound": False, "tree": False, "disco": True}
    assert post(group="panels", name="sound", on=True).status_code == 200 and music() == {"sound": True, "tree": False, "disco": False}
    assert post(group="panels", name="tick", on="yes").status_code == 400
    # triggers: nothing to show them on here, and each says so
    trig = lambda **b: client.post("/api/expressions/trigger", json=b)       # noqa: E731
    assert trig(group="panels", name="tick").status_code == 503 and trig(group="face", name="grin").status_code == 503
    assert trig(group="tail", name="wave").status_code == 503 and trig(group="panels", name="nope").status_code == 404


def test_debug_threads(client):
    """Which thread is busy: every thread with its processor time and where it is."""
    d = client.get("/api/debug/threads").json()
    assert d["uptime_s"] >= 0 and len(d["threads"]) >= 1
    assert all({"name", "cpu_s", "stack"} <= set(t) for t in d["threads"]) and any(t["stack"] for t in d["threads"])
    cpu = [t["cpu_s"] for t in d["threads"] if t["cpu_s"] is not None]
    assert cpu == sorted(cpu, reverse=True)


def test_inside_the_background_is_the_colour_of_the_maps_edge(client):
    """Bryan, 2026-12-06: "the background of the indoor map should match the same color as the map. white, or black
    when inverted." The colour is read off the map picture's own edge as drawn; Outside keeps the dark grey."""
    page = client.get("/live/3d").text
    for mark in ("function applyBackground() { scene.background = !outside && mapEdge ? mapEdge : DARK; }", "mapEdge = edgeColour(g, c.width, c.height)",
                 'placeChanged = () => { setTool("orbit"); applyBackground();'):
        assert mark in page, mark
    draw = page[page.index("function setMapTexture()"):page.index("const costmaps = {}")]
    assert draw.index('g.filter = "invert(1)"') < draw.index("g.drawImage(im, 0, 0)") < draw.index("mapEdge = edgeColour")     # read after the inverting


def test_anchors_are_squares_with_the_tags_own_picture(client):
    """Bryan, 2026-12-06: "Anchors should be a square instead of a log line. Show an example of the April tag." Each
    tag is a square card with the picture of that tag36h11 tag, drawn by the console itself."""
    css, script = client.get("/style.css").text, client.get("/app.js").text
    rule = css[css.index(".tag-card {"):].split("}")[0]
    assert "aspect-ratio: 1" in rule and "flex-direction: column" in rule and "grid-template-columns: repeat(auto-fill, 230px)" in css
    assert 'class: "tag-pic", src: `/api/apriltags/picture/${encodeURIComponent(id)}.svg`' in script and "`Tag ${id}`" in script
    r = client.get("/api/apriltags/picture/3.svg")
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg+xml") and 'viewBox="0 0 10 10"' in r.text
    assert client.get("/api/apriltags/picture/587.svg").status_code == 404 and client.get("/api/apriltags/picture/x.svg").status_code == 422
    from rd_manager import tag_art
    assert len(tag_art.CODES) == 587 == len(set(tag_art.CODES)) and all(0 <= c < 2 ** 36 for c in tag_art.CODES)
    for tag in (0, 3, 586):
        grid = tag_art.cells(tag)
        assert len(grid) == 8 and all(len(row) == 8 for row in grid)
        assert not any(grid[0]) and not any(grid[7]) and not any(row[0] or row[7] for row in grid)        # the black border
        assert client.get(f"/api/apriltags/picture/{tag}.svg").text.count("h1v1h-1z") == sum(1 for row in grid for c in row if not c)
    try:                                                              # where OpenCV has the family: cell for cell its picture
        import cv2
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    except (ImportError, AttributeError):
        return
    for tag in (0, 1, 3, 7, 100, 586):
        assert (draw(d, tag, 8) > 127).astype(int).tolist() == tag_art.cells(tag), tag


def test_the_header_tells_the_area_that_is_up_from_the_view_picked_in_it(client):
    """Bryan, 2026-12-06: Live, Places, Skills (and Folks, Services) change colour when selected, and not to white,
    which is the colour of the view picked inside an area."""
    css = client.get("/style.css").text
    assert ".nav-area.open .area-btn { color: var(--accent);" in css and ".views > .nav-btn.active { color: var(--accent);" in css
    assert ".nav-btn.active { color: var(--fg);" in css                                # the view inside an area stays white


def test_outside_lays_a_street_map_or_an_aerial_picture_on_the_ground(client):
    """Live's Outside (Bryan, 2026-12-06: "in outside mode the map should load street / satellite view"). The tiles
    come through the console, asked for by offset, so the page still holds no coordinates; the map's credit is on
    the picture; and with no GPS (this test has no ROS) there is no anchor and no tile."""
    page = client.get("/live/3d").text
    for mark in ('data-geo="street"', 'data-geo="satellite"', 'id="geo-credit" class="outside-only"', "/api/gps/map/tile/${key}/${mesh.userData.dx}/${mesh.userData.dy}"):
        assert mark in page, mark
    part = page[page.index("const geo = {"):page.index("const gpsPoll")]
    for word in (".lat", ".lon", "latitude", "longitude", "openstreetmap.org", "nationalmap", "{z}"):      # no place and no map server in the page
        assert word not in part, word
    assert "grid.visible = on(\"#l-grid\") || (outside && !geoShown());" in page
    m = client.get("/api/gps/map").json()
    assert m["available"] is False and m["anchor"] is None and set(m["layers"]) == {"street", "satellite"}
    for mark in ("const geoView = () =>", "geo.before", "geoRibbon(pts, w)"):       # the view pulls back for a map and comes back after; the path is a ribbon
        assert mark in page, mark
    # a slow map must never hold up the console: two tiles at a time, the map a backdrop that touches no depth, and
    # the page's own first view (at the robot's first pose) does not undo the map's
    for mark in ("const GEO_AT_ONCE = 2", "mesh.renderOrder = GEO_BACK; mesh.visible = false;", "viewInit = true; geoRefit(); }"):
        assert mark in page, mark
    assert all("tile_m" not in L and L["credit"] for L in m["layers"].values())
    assert client.get("/api/gps/map/tile/street/0/0/0").status_code == 410            # no anchor: nothing is asked of any server
    assert client.get("/api/gps/map/tile/roads/0/0/0").status_code == 404
    import inspect
    from rd_manager import geo_tiles
    src = inspect.getsource(geo_tiles.GeoTiles)
    assert "self.log(" in src and "url" not in "".join(line for line in src.splitlines() if "self.log(" in line)


def test_stream_deck_section_is_a_switch_and_a_picture(client):
    """The Backdoor's Stream Deck section (Bryan, 2026-12-06): one switch for the whole deck and a picture of its keys.
    The picture cannot press a key: a click on it must never switch teleop on or send the robot to a landmark."""
    page = client.get("/static/pages/backdoor.html").text
    menu = page.split('<nav id="menu">')[1].split("</nav>")[0]
    names = re.findall(r'<a href="#\w+">([^<]+)</a>', menu)
    assert "Stream Deck" in names and names == sorted(names, key=str.lower)                # the menu stays alphabetical
    sec = page.split('id="sec-deck"')[1].split('<div class="card"')[0]
    assert 'id="deck-on"' in sec and 'id="deck-keys"' in sec and "onclick" not in sec       # no key of the picture does anything
    script = page.split("// ---- Stream Deck")[1].split("// The menu")[0]
    assert '"/api/deck"' in script and "onclick" not in script and "addEventListener" not in script
    assert [m for m in re.findall(r'post\("([^"]+)"', script)] == ["/api/deck"]              # the one thing it sends: the switch
    d = client.get("/api/deck").json()
    assert d == {"running": False, "known": False, "configured": False, "connected": False, "on": None, "layout": "", "keys": [], "policy_running": False}
    assert client.post("/api/deck", json={"on": False}).status_code == 503                 # no ROS in this test


def test_a_tail_gesture_asks_before_the_arm_moves(client):
    """A click on a Tail picture moved the arm with nothing in between: it asks first (Bryan, 2026-12-06). The face's
    and the panels' pictures play at once as before, and the gestures the robot makes by itself are not asked about."""
    page = client.get("/static/pages/backdoor.html").text
    fn = page.split("async function exprTrigger(")[1].split("\n}")[0]
    assert fn.index('group === "tail" && !confirm(') < fn.index('post("/api/expressions/trigger"')
    assert "return;" in fn.split("confirm(")[1].split("\n")[0]
    assert fn.count("confirm(") == 1


def test_recover_hand_is_on_the_hand_page(client):
    """The hand's power-cycle (for a hand that has dropped off the network) was only on the teleop page: the Backdoor's
    Hand section has it too, behind the same question, and asks the arm's /hand/power_cycle through the manager."""
    page = client.get("/static/pages/backdoor.html").text
    script = client.get("/static/hand.js").text
    assert 'id="btn-hand-recover"' in page and page.index('id="btn-hand-recover"') > page.index('id="sec-hand"')
    assert '"/api/hand/recover"' in script and "confirm(" in script.split("btn-hand-recover")[1][:300]
    assert 'data-cmd="recover_hand"' in client.get("/static/pages/robot/index.html").text          # and still on the teleop page
    assert client.post("/api/hand/recover").status_code == 503                               # no ROS in this test: nothing to ask
    from rd_manager import ros_bridge
    import inspect
    assert '"/hand/power_cycle"' in inspect.getsource(ros_bridge.RosBridge._subscribe)


def test_gps_without_ros(client):
    """No ROS, no GPS unit: /api/gps says so (the header then shows no chip), and never a made-up position."""
    r = client.get("/api/gps").json()
    assert r["receiver"] is False and r["fix"] == "none" and r["error"] == "no ROS" and "lat" not in r
    page = client.get("/").text
    assert 'id="hdr-gps"' in page
    assert "GPS_USEFUL_M" in client.get("/app.js").text          # the chip: only with a fix good enough to mean something


def test_touch_sizes_on_every_page(client):
    """On a touch screen every button is at least 44 px (rename and del were 20); with a mouse nothing changes. One
    stylesheet, loaded by the console and by each page it embeds."""
    css = client.get("/static/touch.css").text
    assert "@media (pointer: coarse)" in css and "min-height: 44px" in css and ".btn.tiny" in css
    assert css.count("@media") == 1 and css.index("@media") < css.index("min-height")          # nothing outside the touch rule
    for path in ("/", "/live/3d", "/live/", "/backdoor/", "/teleop/", "/folks/"):
        assert "/static/touch.css" in client.get(path).text, path


def test_wled_section(client):
    """The Backdoor page's WLED section: power, the global brightness, effect, palette, colour, presets and a link to
    the WLED's own page. This rig has no panels: the API says so and takes no settings."""
    page = client.get("/static/pages/backdoor.html").text
    assert '<a href="#wled"' in page and 'id="sec-wled"' in page
    for part in ('id="wled-open"', 'id="wled-on"', 'id="wled-bri"', 'id="wled-fx"', 'id="wled-pal"', 'id="wled-col"', 'id="wled-presets"'):
        assert part in page, part
    assert client.get("/api/wled").json() == {"configured": False, "reachable": False}
    assert client.post("/api/wled", json={"brightness": 40}).status_code == 503


def test_hidden_views_close_their_streams(client):
    """A view left open behind another keeps its page alive. Its camera streams (and the teleop page's event stream)
    are closed then: left open, the Live and Teleop views together hold more than the six connections a browser
    gives one robot and every other request of the console waits, a HALT among them. Chromium leaves a hidden frame
    its last size, so each of these pages asks its own frame's box in the console."""
    for path in ("/static/cams.js", "/static/pages/map3d.html", "/static/pages/live.html", "/static/pages/robot/robot.js"):
        text = client.get(path).text
        assert "window.frameElement.getClientRects().length > 0" in text and "onScreen" in text, path
    teleop = client.get("/static/pages/robot/robot.js").text
    assert "feeds.forEach(f => f.drop())" in teleop and "es.close()" in teleop


def test_one_halt_in_the_header(client):
    """HALT has one home: the top right corner of the console's header (Bryan, 2026-12-06: "move halt to the right
    corner"; it was top left), on every view, with Escape twice as its key. The
    pages the console embeds load the same script, which hides their own HALT inside the console (opened in their
    own tab they keep it) and hands Escape to the console. The stop takes no body, so the second send to the
    manager's other port (a bare beacon) is a stop too."""
    index = client.get("/").text
    header = index[index.index("<header"):index.index("</header>")]
    assert header.count('id="hdr-halt"') == 1 and 'id="hdr-halt"' not in index[index.index('<nav class="views"'):index.index("</nav>")]
    right = header[header.index('class="hdr-right"'):]
    assert right.rindex("<button") == right.index('<button id="hdr-halt"')           # the last control in the header: the corner
    assert right.index('id="vol-mute"') < right.index('id="hdr-halt"') and ".halt-btn { position: relative; z-index: 90; flex: none; margin-left: 4px;" in client.get("/style.css").text
    assert "/static/halt.js" in index and index.index("/static/halt.js") < index.index("/app.js")
    script = client.get("/static/halt.js").text
    assert "sendBeacon" in script and '"/api/halt"' in script and "Escape" in script and "in-console" in script
    assert "resume" not in script                                                # it only ever stops
    for path, own in (("/live/3d", ".in-console #t-halt"), ("/live/", ".in-console #halt"), ("/backdoor/", ".in-console .own-halt"), ("/teleop/", None), ("/folks/", None)):
        page = client.get(path).text
        assert "/static/halt.js" in page, path
        assert own is None or own in page, path
    assert client.get("/backdoor/").text.count("own-halt") == 3                  # the rule, the menu's button and Evaluation's
    assert "z-index: 90" in client.get("/style.css").text.split(".halt-btn {")[1][:200]      # above the map editor and dialogs
    # no body is the beacon's form. This rig has no ROS and its robot does not answer: the stop says it stopped nothing
    for r in (client.post("/api/halt"), client.post("/api/halt", json={})):
        assert r.status_code == 200 and r.json()["ok"] is False and "did not answer" in r.json()["error"]
    assert "nothing was stopped" in script


def test_health_indicator(client):
    """The header's health indicator and its list take the place of the banner with the raw error. The bar that is
    left is the arm guard's override."""
    h = client.get("/api/health").json()
    assert h["ros"] is False and h["guard"] == {"running": False, "locked": False}
    # this console has no ROS and stands for a robot elsewhere (the GPU box's): the health is the robot's to say, and
    # a robot that does not answer is a fault, never "all good" from this machine's own services
    assert h["via"] == "robot" and [i["key"] for i in h["items"]] == ["robot"] and h["level"] == "bad" and h["headline"] == "Robot not answering"
    index, script = client.get("/").text, client.get("/app.js").text
    assert 'id="hdr-health"' in index and 'id="health-pop"' in index and 'id="arm-guard-stow"' not in index
    assert 'class="guard-bar override"' in index                                  # the bar: only the override, in red
    assert '"/api/health"' in script and "pollArmGuard" not in script
    for do in ("stow", "override", "end_override"):
        assert f"  {do}: async" in script, do


def test_empty_and_error_states(client):
    """A card with nothing to list does not say so on every card, and a picture that does not load is a box that says
    why: never the browser's broken-image icon with the alt text over the labels."""
    script, cams, folks = client.get("/app.js").text, client.get("/static/cams.js").text, client.get("/folks/").text
    assert "No tasks here yet" not in script and "if (!rows.length) return null;" in script     # six of eight landmark cards said it
    assert "(lm.tasks || []).length ? null" in script                                   # "+ Task" with the card's buttons when there are none
    assert "const imgOr" in script and script.count("imgOr(") == 2                      # landmark photos and map thumbnails
    assert "img:not([src]) { visibility: hidden; }" in cams and 'img.alt = ""' in cams and "img.onerror" in cams
    for why in ("No frames from the", "The stream stopped", "Waiting for the first frame"):
        assert why in cams, why
    assert "naturalWidth" in cams and "getImageData" not in cams                        # judged by frames, not by dark pixels
    assert "No photo" in folks and "Nobody known yet" in folks and "opacity=.2" not in folks


def test_datasets_and_evals_share_the_height(client):
    """The list and the player on Datasets and Evals: a grip between them to drag, columns that say one thing folded
    into a line above the table (only columns that are read), and the Evals rating column says how many runs are
    rated and brings them to the top: they were the oldest two of eleven, under a screen of empty stars."""
    index, script, css = client.get("/").text, client.get("/app.js").text, client.get("/style.css").text
    assert index.count('class="split-grip"') == 2 and 'data-split="datasets"' in index and 'data-split="evals"' in index
    for view, grip in (("view-datasets", "datasets"), ("view-evals", "evals")):
        part = index[index.index(f'id="{view}"'):]
        assert part.index("episodes-wrap") < part.index(f'data-split="{grip}"') < part.index('class="player"')     # between the list and the player
    assert "function foldSameColumns" in script and script.count("foldSameColumns(") == 3
    assert '[{ i: 2, label: "task" }, { i: 7, label: "exposure" }]' in script and '[{ i: 2, label: "task" }, { i: 3, label: "at" }]' in script
    assert 'id="evals-rate-th"' in index and "state.evalRatedFirst" in script
    assert ".split-grip" in css and ".same-cols" in css


def test_destructive_actions_are_quiet(client):
    """Delete and Forget are not red buttons beside Rename on every card: they are in the card's "⋯" menu, each with
    its confirm. A table row keeps its delete in reach, grey until the pointer is on it. Deleting episodes offers
    Undo (the version before is the .bak); the other deletes cannot be taken back and their confirms say so."""
    script, css, folks = client.get("/app.js").text, client.get("/style.css").text, client.get("/folks/").text
    assert "function moreMenu" in script and script.count("moreMenu([") == 5           # dataset, landmark, tag, model, map
    for label in ("Delete dataset…", "Delete landmark…", "Forget tag…", "Delete model…", "Delete map…"):
        assert f'label: "{label}", danger: true' in script, label
    assert 'class: "btn danger"' not in script.replace('class: "btn danger", onclick: mapSlamStop', "")      # no red button on a card (Stop mapping is not a delete)
    assert script.count('"btn tiny danger quiet"') == 4 and '"btn tiny danger"' not in script
    assert ".btn.danger.quiet:not(:hover)" in css and ".more-menu" in css
    assert 'label: "Undo"' in script and "/restore`" in script
    assert script.count("confirm(`Delete") >= 6
    for what in ("Delete landmark", "Delete map", "Delete eval", "Delete the ENTIRE dataset", "Delete model", "Forget tag", "Remove task"):      # each confirm says it is for good
        line = next(ln for ln in script.splitlines() if "confirm(`" + what in ln)
        assert "annot be undone" in line, what
    index = client.get("/").text
    for f in ("halt.js", "touch.css"):                                          # stamped: an old stop script must not stay in a browser
        assert f"/static/{f}?v=1\"" not in index and f"/static/{f}?v=" in index, f
    assert '<summary title="more: forget this person">⋯</summary>' in folks and "This cannot be undone." in folks and 'b("Forget"' not in folks


def test_live_operator_view_and_presets(client):
    """Live's 3D view: the picture carries what is the matter, and the numbers (pose, point counts, links, TF and
    frame rates) only with "nerd stats" on. Three presets press the layer switches for driving, mapping and
    debugging; the switches themselves are chips, as every switch of the console is (Bryan, 2026-12-06)."""
    page = client.get("/live/3d").text
    assert 'id="l-debug"' in page and "map3d.debug" in page
    assert page.count("data-preset=") == 3 and all(f'data-preset="{p}"' in page for p in ("driving", "mapping", "debug"))
    import re
    ids = set(re.findall(r'id="l-([a-z0-9]+)"', page))
    block = page[page.index("const PRESETS = {"):page.index("function presetMark")]
    named = set(re.findall(r'"([a-z0-9]+)"', block))
    assert named and named <= ids, named - ids                                     # every switch a preset names is on the page
    assert "cb.click()" in page and '"map3d.preset"' in page                       # pressed as a finger would; the last one comes back
    status = page[page.index('const dbg = on("#l-debug")'):page.index('const st = $("#status")')]
    assert "not on the map yet" in status and "polyAlert" in status and "navStatus" in status   # what is the matter: always, in plain words
    for number in ("tf ${stats.tfHz", "${stats.fps} fps", "robot (${pose.x"):
        assert "dbg ? `" + number in status or "(dbg ? `" + number in status, number          # numbers: only in debug
    assert "border-bottom-color: var(--ok)" not in page                          # the switches: chips now, from system.css


def test_one_visual_system(client):
    """One file says what a colour means and which two fonts there are (static/system.css): green healthy, amber
    attention, red fault, grey off. The console and every page it embeds load it; state pills take their colours
    from it. On Maps "navigation: running" was amber like "SLAM: stopped": a unit's pill is now its state's colour."""
    css, style, script = client.get("/static/system.css").text, client.get("/style.css").text, client.get("/app.js").text
    for var in ("--sans:", "--mono:", "--st-ok:", "--st-warn:", "--st-bad:", "--st-off:", "--st-ok-bg:", "--st-bad-fg:"):
        assert var in css, var
    assert "tabular-nums" in css
    for path in ("/", "/live/3d", "/live/", "/backdoor/", "/teleop/", "/folks/"):
        page = client.get(path).text
        assert "/static/system.css" in page, path
        assert "ui-monospace" not in page and "system-ui, sans-serif" not in page, path          # fonts: from the one file
    assert "ui-monospace" not in style and "font: 14px/1.45 var(--sans)" in style
    for rule in (".tag.ok { background: var(--st-ok-bg)", ".tag.warn { background: var(--st-warn-bg)", ".tag.bad { background: var(--st-bad-bg)",
                 ".badge-status.running { background: var(--st-ok-bg)", ".badge-status.fatal, .badge-status.exited { background: var(--st-bad-bg)"):
        assert rule in style, rule
    for raw in ("#ffb347", "#9fe3a6", "#ff6b6b", "#c89a2b"):                        # no state colour written out a second time
        assert raw not in style, raw
    assert 'RUNNING: " ok", STOPPED: ""' in script and '(running === runningIsGood ? " ok" : " warn")' not in script


def test_skills_view(client):
    """Skills: one card per thing the robot can be asked to do, between the people who use it and the three views
    that hold the detail (Datasets, Models, Evals, all still there)."""
    d = client.get("/api/skills").json()
    assert "skills" in d and isinstance(d["skills"], list) and "evals_without_task" in d
    index, script = client.get("/").text, client.get("/app.js").text
    for view in ("skills", "datasets", "models", "evals"):
        assert f'data-view="{view}"' in index and f'id="view-{view}"' in index, view
    assert index.index('data-view="skills"') < index.index('data-view="datasets"')
    assert '"/api/skills"' in script and 'const VIEWS = ["skills",' in script
    for said in ("judged by you", "scored by the run", "success with the deployed model", "no landmark task asks for it yet", "attempts passed, over"):
        assert said in script, said


def test_navigation_by_areas(client):
    """The header groups the views by what a person is doing. Every view keeps its button, its data-view and its
    #hash (links, the health list's buttons and the screenshots depend on them); Routes stays hidden and Backdoor
    stays off the tabs, opened by the title (Bryan, 2026-11-20 and 2026-12-04)."""
    index, script = client.get("/").text, client.get("/app.js").text
    nav = index[index.index('<nav class="views"'):index.index("</nav>")]
    import re
    areas = {m.group(1): re.findall(r'data-view="(\w+)"', m.group(2)) for m in re.finditer(r'<span class="nav-area[^"]*" data-area="(\w+)">(.*?)</span>\s*</span>', nav, re.S)}
    # VLA Teleop is under Skills, and Live has two places, Inside and Outside (Bryan, 2026-12-06)
    assert areas == {"live": ["map", "outside"], "places": ["maps", "landmarks", "anchors", "routes"], "skills": ["skills", "robot", "datasets", "models", "evals"]}
    assert re.findall(r'data-view="(\w+)"', nav) == ["map", "outside", "maps", "landmarks", "anchors", "routes", "folks", "skills", "robot", "datasets", "models", "evals", "services"]
    assert 'data-view="routes" hidden' in nav and 'data-view="backdoor"' not in index
    for label in (">Live<", ">Inside<", ">Outside<", ">Anchors<", ">VLA Teleop<", ">Maps<", ">Landmarks<", ">Folks<", ">Datasets<", ">Models<", ">Evals<", ">Services<"):      # the names are as they were
        assert label in nav, label
    assert "function navAreas" in script and "navAreas(tab);" in script and '"nav.last"' in script
    assert script.index("const AREA_OF = {}") < script.index("function showView(v) {")          # before the first showView


def test_live_picture_is_clear_until_a_tool_is_armed(client):
    """No help line over the 3D picture while nothing is armed (Bryan, 2026-12-06); an armed tool still says what a
    click will do. The presets sit at the bottom of the side panel, under Follow Robot."""
    page = client.get("/live/3d").text
    assert '<div id="hint" hidden></div>' in page and "tools top-right" not in page
    assert '$("#hint").hidden = t === "orbit"' in page and "the robot will drive there" in page
    assert page.index('id="follow"') < page.index('id="presets"') < page.index('id="out"')
    # the presets are drawn as the switches are: chips, filled while their set is showing (Bryan, 2026-12-06)
    assert page.count('<button class="chip" data-preset=') == 3


def test_header_volume_sits_beside_the_music_buttons(client):
    """The percentage is as wide as its digits: a fixed width left a hole after the next-song button."""
    css = client.get("/static/style.css").text
    rule = css[css.index("#vol-pct { text-align"):].split("}")[0]
    assert "width" not in rule
    assert "margin-right" not in css[css.index(".music-box {"):].split("}")[0]
    # squeezed, the music box gives up the song's name and never its buttons (they used to slide over the volume)
    assert "grid-template-columns: minmax(0, auto) repeat(3, auto)" in css[css.index(".music-box {"):].split("}")[0]
    assert "batt-more" not in css
    # nothing playing: no "no music" in the header, only the buttons, closed up (Bryan, 2026-12-06)
    index, script = client.get("/").text, client.get("/app.js").text
    assert "no music" not in index and '"no music"' not in script and '<span id="music-now" class="mono muted" hidden></span>' in index
    assert "box.hidden = !text;" in script and ".music-box:has(#music-now[hidden]) { grid-template-columns: repeat(3, auto); }" in css


def test_switches_are_chips_from_one_rule(client):
    """Every on/off switch of the console is a chip: a pill, outlined while off, filled while on, no tick (Bryan,
    2026-12-06). The look is one rule in system.css; no page draws its own underlined or boxed switch."""
    css = client.get("/static/system.css").text
    rule = css[css.index("html body .chip, html body label.cb:has(> input[type=checkbox]), html body label.tog {"):]
    assert "border-radius: 999px" in rule.split("}")[0]
    assert "html body .chip.on, html body label.cb:has(> input[type=checkbox]:checked), html body label.tog:has(> input:checked)" in css
    assert "::before" not in css and "✓" not in css                                 # no tick: the fill says it
    for path in ("/live/3d", "/live/", "/backdoor/"):
        page = client.get(path).text
        assert "/static/system.css" in page, path
        assert "border-bottom-color: var(--ok)" not in page and "text-decoration: underline; text-decoration-thickness" not in page, path
    index = client.get("/").text
    for box in ('id="maps-seed"', 'id="actlog-wait"', 'id="actlog-follow"'):          # the main page's own switches
        label = index[index.rindex("<label", 0, index.index(box)):index.index(box)]
        assert 'class="cb' in label, box


def test_battery_is_a_picture_with_the_rest_on_hover(client):
    """The header's battery: a cell and the percentage; volts, amps and temperature on a card while the pointer is on
    it, the current as a signed number with no word after it (Bryan, 2026-12-06)."""
    index, script, css = client.get("/").text, client.get("/app.js").text, client.get("/static/style.css").text
    assert '<span id="hdr-batt" class="batt" tabindex="0" hidden></span>' in index
    part = script[script.index("async function battRefresh()"):script.index("battRefresh(); setInterval")]
    for word in ('"batt-cell"', '"batt-pop"', 'row("Voltage"', 'row("Current"', 'row("Temperature"'):
        assert word in part, word
    assert "drawing" not in part and "🔋" not in part
    assert ".batt:hover .batt-pop, .batt:focus .batt-pop { display: block; }" in css


def test_live_outside_is_a_view_of_the_same_page_and_holds_no_coordinates(client):
    """Live has two places. Outside is the Live view with the 3D page told to put the house's map away and show the
    GPS: it has no view of its own, and it changes nothing on the robot (no map is activated, nothing restarts). The
    GPS answers the pages get never hold the position (it is where the robot lives)."""
    index, script, page = client.get("/").text, client.get("/app.js").text, client.get("/live/3d").text
    assert 'id="view-outside"' not in index and 'data-view="outside"' in index
    assert 'const isView = (v) => VIEWS.includes(v) || v === "outside";' in script and "rdPlace: state.place" in script
    assert '<h2>3D</h2>' not in page
    for mark in ("body.outside .inside-only { display: none !important; }", 'id="gps-panel" class="outside-only"', "/api/gps/track", 'id="toolbar" class="inside-only"'):
        assert mark in page, mark
    for cid in ("l-map", "l-global", "l-plan", "l-goal", "l-particles", "l-apriltags"):      # the house map's switches are put away outside
        assert f'<label class="cb inside-only"' in page[page.rindex("<label", 0, page.index(f'id="{cid}"')):page.index(f'id="{cid}"')], cid
    for cid in ("l-local", "l-velodyne", "l-s1", "l-robot", "l-footprint", "follow"):         # what is around the robot stays
        assert "inside-only" not in page[page.rindex("<label", 0, page.index(f'id="{cid}"')):page.index(f'id="{cid}"')], cid
    part = page[page.index("const gpsDraw"):page.index("placeChanged();")]
    assert "activate" not in part.lower() and "/api/maps" not in part and ".lat" not in part and ".lon" not in part
    track = client.get("/api/gps/track").json()                     # no ROS in the test: an empty path, and no receiver
    assert track["points"] == [] and track["started"] is False and track["gps"]["receiver"] is False
    assert client.post("/api/gps/track/reset").json() == {"ok": True}
    import inspect
    from rd_manager import server
    src = inspect.getsource(server)
    assert 'if k not in ("t", "lat", "lon", "alt")' in src          # /api/gps: the state, never the position


def test_anchors_have_a_tab_of_their_own(client):
    """The taught AprilTags are a tab under Places, no longer the second list of the Landmarks page (Bryan, 2026-12-06)."""
    index, script = client.get("/").text, client.get("/app.js").text
    lm = index[index.index('id="view-landmarks"'):index.index("<!-- /view-landmarks -->")]
    an = index[index.index('id="view-anchors"'):index.index("<!-- /view-anchors -->")]
    assert 'id="tag-list"' not in lm and 'id="btn-tag-teach"' not in lm
    assert 'id="tag-list"' in an and 'id="btn-tag-teach"' in an and 'id="tag-status"' in an and index.count('id="tag-list"') == 1
    assert '"anchors"' in script[script.index("const VIEWS"):script.index("];", script.index("const VIEWS"))]
    assert 'if (v === "anchors") loadAnchorsView();' in script
    assert "tagRefresh" not in script[script.index("function loadLandmarksView()"):script.index("async function lmAdd()")]


def test_low_data_switch(tmp_path, monkeypatch):
    """The Backdoor's Low Data section (Bryan, 2026-12-13: "add the toggle to the backdoor"): one switch, kept across a
    restart; /api/tf tells the Live page, which then asks less often."""
    with TestClient(_app(tmp_path, monkeypatch, "")) as c:
        d = c.get("/api/low_data").json()
        assert d["on"] is False and d["camera"] == {"fps": 3.0, "width": 400, "quality": 50} and d["cloud_points"] == 1500
        assert all(v["low"] > v["usual"] for v in d["page_ms"].values()) and set(d["page_ms"]) == {"tf", "clouds", "nav", "costmaps", "tags"}
        assert c.get("/api/tf").json()["low_data"] is False
        assert c.post("/api/low_data", json={"on": "yes"}).status_code == 400 and c.post("/api/low_data", json={}).status_code == 400
        assert c.post("/api/low_data", json={"on": True}).json()["on"] is True
        assert c.get("/api/tf").json()["low_data"] is True
        page = c.get("/static/pages/backdoor.html").text
        menu = page.split('<nav id="menu">')[1].split("</nav>")[0]
        names = re.findall(r'<a href="#\w+">([^<]+)</a>', menu)
        assert "Low Data" in names and names == sorted(names, key=str.lower)
        sec = page.split('id="sec-lowdata"')[1].split('<div class="card"')[0]
        assert 'id="low-on"' in sec and 'id="low-rows"' in sec
        script = page.split("// ---- Low Data")[1].split("// ---- Stream Deck")[0]
        assert re.findall(r'post\("([^"]+)"', script) == ["/api/low_data"]
        live = c.get("/static/pages/map3d.html").text
        assert '"/api/low_data"' in live and "lowData.on = !!d.low_data" in live
        for poll in d["page_ms"]:                                            # every poll of the Live page waits longer
            assert f'every("{poll}"' in live
    with TestClient(_app(tmp_path / "again", monkeypatch, "")) as c:         # another console's data: off
        assert c.get("/api/low_data").json()["on"] is False
    again = build_app(ros=False, sim=False, data_dir=str(tmp_path), robot_url="http://robot:8092", supervisor_url="",
                      maps_dir=tmp_path / "maps", landmarks_dir=tmp_path / "landmarks", routes_dir=tmp_path / "routes")
    with TestClient(again) as c:                                             # the same data after a restart: still on
        assert c.get("/api/low_data").json()["on"] is True


class StandInBridge:
    """Just enough robot for a camera stream: a new full-size scene picture twenty times a second."""

    def __init__(self):
        import cv2
        import numpy as np
        rng = np.random.default_rng(5)
        img = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (0, 0), 3)
        self.full = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        self.jpeg = {"scene": {"data": self.full, "t": time.time()}}
        self.wanted = []
        self.scans, self.nav, self.nav_goal, self.policy_feedback, self.voice, self.hand_state = {}, {}, {}, {}, {}, []
        self.speaking, self.stream_state = False, ""
        self._stop = threading.Event()
        threading.Thread(target=self._tick, daemon=True).start()

    def _tick(self):
        while not self._stop.wait(0.05):
            self.jpeg["scene"] = {"data": self.full, "t": time.time()}

    def want_cam(self, name):
        self.wanted.append(name)

    def __getattr__(self, name):                          # whatever else the console asks of a robot: nothing
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


def test_a_camera_stream_is_smaller_and_slower_in_low_data_mode(tmp_path, monkeypatch):
    import socket
    import cv2
    import numpy as np
    import uvicorn
    bridge = StandInBridge()
    app = _app(tmp_path, monkeypatch, "", bridge=bridge)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    def frames(seconds):
        """The pictures of the scene stream that arrive in that time."""
        r = urllib.request.urlopen(base + "/cam/scene.mjpg?fps=10", timeout=5)
        buf, out, end = b"", [], time.time() + seconds
        try:
            while time.time() < end:
                buf += r.read1(65536)
                while True:
                    head = buf.find(b"\r\n\r\n")
                    if head < 0:
                        break
                    size = int(re.search(rb"Content-Length: (\d+)", buf[:head]).group(1))
                    if len(buf) < head + 4 + size + 2:
                        break
                    out.append(buf[head + 4:head + 4 + size])
                    buf = buf[head + 4 + size + 2:]
        finally:
            r.close()
        return out

    def post(on):
        req = urllib.request.Request(base + "/api/low_data", data=json.dumps({"on": on}).encode(), headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=5).read())

    try:
        end = time.time() + 10
        while time.time() < end:
            try:
                urllib.request.urlopen(base + "/api/low_data", timeout=1).read()
                break
            except OSError:
                time.sleep(0.1)
        usual = frames(2.0)
        assert len(usual) >= 14 and all(f == bridge.full for f in usual)                    # about ten a second, as they are
        assert post(True)["on"] is True
        low = frames(2.0)
        assert 3 <= len(low) <= 8                                                           # three a second
        assert all(cv2.imdecode(np.frombuffer(f, np.uint8), cv2.IMREAD_COLOR).shape == (300, 400, 3) for f in low)
        assert sum(map(len, low)) / 2.0 < 0.2 * sum(map(len, usual)) / 2.0                  # under a fifth of the bytes a second
        assert bridge.jpeg["scene"]["data"] == bridge.full                                  # what the robot itself uses is untouched
        assert urllib.request.urlopen(base + "/cam/scene.jpg", timeout=5).read() == bridge.full   # and so is a snapshot
    finally:
        bridge._stop.set()
        server.should_exit = True
        thread.join(timeout=8)
