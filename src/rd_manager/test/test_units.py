"""ROS-free: route files and the runner with fakes, the supervisor client against the fake supervisord,
the map / costmap renderer on a synthetic grid."""
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import yaml

from rd_manager.grids import MapView
from rd_manager.routes import RouteRunner, check_route, load_route, route_map, save_route, segments, valid_route_name
from rd_manager.supervisor import FakeSupervisor, Supervisor

PKG = Path(__file__).resolve().parents[1]


def test_route_roundtrip(tmp_path):
    wps = [{"name": "a", "position": {"x": 1, "y": 2, "z": 0}, "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}},
           {"name": "b", "position": {"x": 3, "y": 4, "z": 0}, "orientation": {"x": 0, "y": 0, "z": 0.7071, "w": 0.7071},
            "post_actions": [{"vla": "m1", "task": "grab", "seconds": 30, "done": "closed"}, {"say": "done"}]},
           {"name": "c", "position": {"x": 5, "y": 6, "z": 0}, "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}, "pause": 2}]
    p = tmp_path / "r.yaml"
    save_route(p, wps, map_name="demo")
    assert route_map(p) == "demo"
    loaded, init = load_route(p)
    assert [w.name for w in loaded] == ["a", "b", "c"] and init is None
    assert abs(loaded[1].yaw - 1.5708) < 1e-3 and loaded[1].actions[0].kind == "vla" and loaded[2].pause == 2
    assert segments(loaded) == [(0, 1), (2, 2)]
    assert "2 segment" in check_route(p)
    assert loaded[1].as_dict()["post_actions"][0]["vla"] == "m1"
    (tmp_path / "old.yaml").write_text(yaml.safe_dump({"waypoints": [{"name": "x", "position": {}, "orientation": {}, "post_actions": ["ls", {"run": "echo", "wait": True}]}]}))
    assert "shell action" in check_route(tmp_path / "old.yaml") and not load_route(tmp_path / "old.yaml")[0][0].blocking
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump({"waypoints": [{"name": "x", "position": {}, "orientation": {}, "post_actions": [{"fly": 1}]}]}))
    assert check_route(tmp_path / "bad.yaml").startswith("ERROR")
    assert valid_route_name("tigger route") and not valid_route_name("../x")


def test_v1_route_files_load():
    for p in (PKG / "routes").glob("*.yaml"):
        wps, _ = load_route(p)
        assert wps, p


def test_route_runner_runs_segments_and_actions():
    log = []
    r = RouteRunner(follow=lambda poses: (log.append(("follow", len(poses))), (True, "arrived"))[1],
                    run_action=lambda a: (log.append(("action", a.kind)), (True, "ok"))[1],
                    cancel=lambda: log.append(("cancel",)), set_initial_pose=lambda x, y, yaw: log.append(("init", x)))
    import tempfile
    p = Path(tempfile.mkdtemp()) / "r.yaml"
    save_route(p, [{"name": "a", "position": {"x": 1, "y": 2, "z": 0}, "orientation": {"w": 1}, "post_actions": [{"say": "hi"}]},
                   {"name": "b", "position": {"x": 3, "y": 4, "z": 0}, "orientation": {"w": 1}}],
               initial_pose={"position": {"x": 0.5, "y": 0.5, "z": 0}, "orientation": {"w": 1}})
    r.start(p)
    for _ in range(50):
        if not r.busy:
            break
        time.sleep(0.05)
    assert not r.busy and r.state["phase"] == "done" and r.state["segments"] == 2
    assert log == [("init", 0.5), ("follow", 1), ("action", "say"), ("follow", 1)]


def test_a_route_names_the_arm_job_as_it_sets_off_for_the_waypoint():
    """The policy server loads the job's model during the drive, not with the robot standing at the waypoint."""
    log = []
    r = RouteRunner(follow=lambda poses: (log.append("drive"), (True, "arrived"))[1],
                    run_action=lambda a: (log.append("run " + a.kind), (True, "ok"))[1], cancel=lambda: None,
                    set_initial_pose=lambda *a: None, prepare=lambda a: log.append("prepare " + str(a.spec.get("vla"))))
    import tempfile
    p = Path(tempfile.mkdtemp()) / "r.yaml"
    save_route(p, [{"name": "a", "position": {"x": 1, "y": 2, "z": 0}, "orientation": {"w": 1}, "post_actions": [{"say": "hi"}]},
                   {"name": "b", "position": {"x": 3, "y": 4, "z": 0}, "orientation": {"w": 1},
                    "post_actions": [{"say": "here goes"}, {"vla": "the_place_model", "task": "place tigger"}]}])
    r.start(p)
    for _ in range(50):
        if not r.busy:
            break
        time.sleep(0.05)
    assert log == ["drive", "run say", "prepare the_place_model", "drive", "run say", "run vla"]


def test_route_runner_stop():
    gate = threading.Event()
    r = RouteRunner(follow=lambda poses: (gate.wait(5), (False, "cancelled"))[1], run_action=lambda a: (True, ""), cancel=gate.set,
                    set_initial_pose=lambda *a: None)
    import tempfile
    p = Path(tempfile.mkdtemp()) / "r.yaml"
    save_route(p, [{"name": "a", "position": {"x": 1, "y": 2, "z": 0}, "orientation": {"w": 1}}])
    r.start(p)
    time.sleep(0.2)
    assert r.stop() == "stopping"
    time.sleep(0.3)
    assert not r.busy and r.state["phase"] == "failed"


def test_supervisor_against_the_fake():
    fake = FakeSupervisor(["rd_base", "rd_nav", "rd_perception"]).start()
    try:
        sv = Supervisor(fake.url)
        sv.settle_scale = 0.0
        d = sv.services()
        assert d["reachable"] and {s["name"] for s in d["services"]} == {"rd_base", "rd_nav", "rd_perception"}
        assert sv.action("rd_nav", "start")["ok"] and sv.states()["rd_nav"] == "RUNNING"
        assert sv.action("rd_nav", "restart")["ok"] and ("stop", "rd_nav") in fake.calls
        log = sv.log("rd_nav")
        assert log["lines"] and "started" in log["lines"][0]
        act = sv.activity()
        assert act["reachable"] and any(u["unit"] == "nav" for u in act["units"])
        sv.restart_base()
        for _ in range(100):
            if not sv.job["running"]:
                break
            time.sleep(0.1)
        assert any("done" in line for line in sv.job["log"])
        assert not Supervisor("http://127.0.0.1:1/RPC2", timeout=0.3).services()["reachable"]
    finally:
        fake.stop()


def test_mapview_file_and_grid(tmp_path):
    shutil.copytree(PKG.parent / "rd_nav" / "maps", tmp_path / "maps")
    mv = MapView()
    meta = mv.load_file(tmp_path / "maps" / "demo.yaml")
    assert meta["resolution"] == 0.05 and meta["width"] > 100 and mv.png[:4] == b"\x89PNG" and meta["rev"] == 1
    grid = NS(data=[0] * 40 + [100] * 10 + [-1] * 50, info=NS(width=10, height=10, resolution=0.1, origin=NS(position=NS(x=1.0, y=2.0), orientation=NS(x=0, y=0, z=0, w=1))),
              header=NS(frame_id="map", stamp=NS(sec=5, nanosec=0)))
    meta = mv.load_grid(grid, "slam:test")
    assert meta["live"] and meta["origin"] == [1.0, 2.0] and meta["rev"] == 2
    cm = NS(data=[0] * 20 + [50] * 30 + [99] * 25 + [100] * 25, info=grid.info, header=NS(frame_id="odom", stamp=NS(sec=7, nanosec=1)))
    png, cmeta = mv.costmap_png("local", {"msg": cm, "t": time.time()}, {}, "/local_costmap/costmap")
    assert png[:4] == b"\x89PNG" and "error" in cmeta
    png2, cmeta2 = mv.costmap_png("local", {"msg": cm, "t": time.time()}, {"odom": (1.0, 0.0, 0.0)}, "/local_costmap/costmap")
    assert png2 == png and cmeta2["origin"] == [2.0, 2.0]


def test_typed_text_gets_the_wake_phrase_once():
    from rd_manager.ros_bridge import with_wake_phrase
    assert with_wake_phrase("what time is it") == "robot disco, what time is it"
    assert with_wake_phrase("  Robot Disco what time is it ") == "Robot Disco what time is it"


def test_exposure_lock_freezes_each_camera_where_auto_left_it():
    from rd_manager import exposure
    cfg = {"by_path": "/dev/fake-{port}", "scene": {"port": "4.2"}, "wrist": {"port": "1.1"}, "side": {"port": "2.4"}}
    ctrls = {d: {"auto_exposure": 3, "exposure_time_absolute": 150 + i, "white_balance_automatic": 1, "white_balance_temperature": 4600}
             for i, d in enumerate(exposure.devices(cfg).values())}
    calls = []

    def run(args):
        dev = args[2]
        if "--list-ctrls" in args:
            return "\n".join(f"   {k} 0x009a0901 (int)    : min=0 max=5000 step=1 default=3 value={v} flags=inactive" for k, v in ctrls[dev].items())
        calls.append(args)
        for kv in args[4].split(","):
            k, v = kv.split("=")
            ctrls[dev][k] = int(v)
        return ""
    assert exposure.state(cfg, run)["locked"] is False
    s = exposure.set_locked(cfg, True, run)
    assert s["locked"] and [c["exposure"] for c in s["cameras"].values()] == [150, 151, 152]     # what auto had chosen
    assert all(c["auto_exposure"] == 1 and c["white_balance_automatic"] == 1 for c in ctrls.values())
    s = exposure.set_locked(cfg, False, run)
    assert not s["locked"] and all(c["auto_exposure"] == 3 and c["white_balance_automatic"] == 1 for c in ctrls.values())
    assert exposure.state({"by_path": "/dev/x-{port}", "scene": {"port": "1"}}, lambda a: "")["cameras"]["scene"]["found"] is False


def test_exposure_keys_of_the_teleop_page():
    from rd_manager import exposure
    cfg = {"by_path": "/dev/fake-{port}", "scene": {"port": "4.2"}, "wrist": {"port": "1.1"}, "side": {"port": "2.4"}}
    ctrls = {d: {"auto_exposure": 3, "exposure_time_absolute": 156} for d in exposure.devices(cfg).values()}

    def run(args):
        if "--list-ctrls" in args:
            return "\n".join(f"  {k} 0x1 (int) : min=1 max=5000 value={v}" for k, v in ctrls[args[2]].items())
        for kv in args[4].split(","):
            k, v = kv.split("=")
            ctrls[args[2]][k] = int(v)
        return ""
    s = exposure.adjust(cfg, "plus", "scene", run)                 # one camera brighter: manual, the others untouched
    assert s["cameras"]["scene"]["exposure"] > 156 and s["cameras"]["scene"]["locked"]
    assert s["cameras"]["side"]["exposure"] == 156 and not s["cameras"]["side"]["locked"] and not s["locked"]
    s = exposure.adjust(cfg, "minus", None, run)                   # all darker
    assert s["cameras"]["side"]["exposure"] < 156 and s["locked"]
    up = exposure.adjust(cfg, "plus", "side", run)["cameras"]["side"]["exposure"]
    assert up > s["cameras"]["side"]["exposure"]
    assert exposure.adjust(cfg, "set", "wrist", run, value=77)["cameras"]["wrist"]["exposure"] == 77      # the page's slider
    assert exposure.adjust(cfg, "set", "wrist", run, value=99999)["cameras"]["wrist"]["exposure"] == 5000
    assert exposure.adjust(cfg, "auto", None, run)["locked"] is False
    assert exposure.adjust(cfg, "lock", None, run)["locked"] is True


def test_training_runs_under_the_lerobot_python_and_its_own_script(tmp_path, monkeypatch):
    import json as _json
    from rd_manager import models
    ds = tmp_path / "outputs" / "datasets" / "demo"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_text(_json.dumps({"total_episodes": 2, "total_frames": 100, "features": {
        "observation.images.scene": {}, "observation.images.wrist": {}, "observation.images.side": {}}}))
    monkeypatch.setenv("RD_VLA_PYTHON", "/somewhere/vla/bin/python")
    monkeypatch.setattr(models, "_running_runs", lambda: set())
    r = models.start_training(str(tmp_path), str(tmp_path / "outputs" / "datasets"), "demo", "smolvla", 30, 4, 15, dry_run=True)
    # GR00T: only what fits the 24 GB card (the action head's diffusion model frozen, batch 16, fewer checkpoints)
    g = models.start_training(str(tmp_path), str(tmp_path / "outputs" / "datasets"), "demo", "groot", 20000, 64, 2500, dry_run=True)
    assert g["batch_size"] == 16 and g["save_freq"] == 5000 and len(g["notes"]) == 2 and g["run"] == "demo_groot"
    assert "--policy.type=groot" in g["command"] and "--policy.tune_diffusion_model=false" in g["command"]
    cmd = r["command"].split()
    assert cmd[0] == "/somewhere/vla/bin/python"                      # not the manager's own interpreter, which has no lerobot
    script = Path(cmd[1])
    assert script.name == "train_regrasp.py" and script.is_file() and script.is_absolute()
    # the script's folder is first on sys.path when it runs: nothing in it may shadow a library lerobot imports
    assert {p.name for p in script.parent.glob("*.py")} == {"__init__.py", "train_regrasp.py", "hf_cache.py"}
    assert "--policy.path=lerobot/smolvla_base" in cmd and "--steps=30" in cmd and r["run"] == "demo_smolvla"


def test_push_checkpoint_copies_only_the_served_part(tmp_path):
    from rd_manager import models
    run = tmp_path / "outputs" / "train" / "run_a"
    for step in ("000010", "000020"):
        pm = run / "checkpoints" / step / "pretrained_model"
        pm.mkdir(parents=True)
        (pm / "config.json").write_text('{"type": "smolvla"}')
        (pm / "model.safetensors").write_bytes(step.encode())
        (run / "checkpoints" / step / "training_state").mkdir()
        (run / "checkpoints" / step / "training_state" / "optimizer.bin").write_bytes(b"x" * 10)
    (run / "capture.json").write_text("{}")
    dest = tmp_path / "robot" / "outputs" / "train"
    r = models.push_checkpoint(str(tmp_path), "run_a", None, str(dest))
    assert r["step"] == "000020" and r["spec"] == "run_a@000020"
    got = dest / "run_a" / "checkpoints" / "000020" / "pretrained_model"
    assert (got / "model.safetensors").read_bytes() == b"000020" and (dest / "run_a" / "capture.json").is_file()
    assert not (dest / "run_a" / "checkpoints" / "000020" / "training_state").exists()
    assert not (dest / "run_a" / "checkpoints" / "000010").exists()
    assert models.push_checkpoint(str(tmp_path), "run_a", "000010", str(dest))["step"] == "000010"
    from rd_vla import checkpoints
    assert checkpoints.resolve("run_a", dest).parent.name == "000020"       # what the robot's server would load


def test_uncropped_view_draws_the_square_on_the_upright_frame():
    from rd_manager.ros_bridge import upright_with_square
    frame = np.full((720, 1280, 3), 100, np.uint8)                       # as the camera gives it: landscape
    out = upright_with_square(frame, "scene", squares={"scene": 0.4}, rotate=270)
    assert out.shape == (640, 360, 3)                                    # turned upright, half size
    off = int(round((640 - 360) * 0.4))
    assert tuple(out[off + 180, 180]) == (100, 100, 100)                 # inside the square: as it is
    assert tuple(out[off + 1, 180]) == (255, 200, 0)                     # its edge
    assert tuple(out[5, 180]) == (50, 50, 50) and tuple(out[635, 180]) == (50, 50, 50)     # outside it: dimmed
    whole = upright_with_square(frame, "wrist", squares={"wrist": None}, rotate=0)
    assert whole.shape == (360, 640, 3) and (whole == 100).all()         # an uncropped camera: nothing drawn


def test_navigation_restart_puts_the_robot_back_on_the_map():
    """rd_manager/nav_restart.py: the map against the odometry before the restart, joined to the odometry afterwards,
    is the pose given back: also when the robot was pushed meanwhile."""
    import math
    from rd_manager.nav_restart import compose, restart_navigation
    x, y, yaw = compose((1.0, 2.0, math.pi / 2), (0.5, 0.0, 0.1))
    assert (round(x, 6), round(y, 6), round(yaw, 6)) == (1.0, 2.5, round(math.pi / 2 + 0.1, 6))

    class Sv:
        def __init__(self):
            self.did = []

        def action(self, name, action):
            self.did.append((name, action))

    class Bridge:
        """Localised before the restart; afterwards AMCL listens after a moment and takes the second pose sent."""
        def __init__(self, localised=True, listens=True, takes=2):
            self.pose, self.pose_t, self.sent, self.asked = ({"x": 3.0, "y": 1.0, "yaw": 0.0} if localised else None), 0.0, [], 0
            self.listens, self.takes, self.odom = listens, takes, (2.0, 0.0, 0.0)

        def pose_fresh(self):
            return self.pose

        def frame(self, parent, child):
            return (1.0, 1.0, 0.0) if parent == "map" else self.odom

        def initialpose_listeners(self):
            self.asked += 1
            return 1 if self.listens and self.asked > 2 else 0

        def publish_initialpose(self, x, y, yaw, std_xy, std_yaw):
            self.sent.append((round(x, 3), round(y, 3), round(yaw, 3), std_xy, std_yaw))
            if len(self.sent) >= self.takes:
                import time
                self.pose, self.pose_t = {"x": x + 0.01, "y": y, "yaw": yaw}, time.time() + 1.0

    def run(b, **kw):
        log, sv = [], Sv()
        if b.pose:                                   # the stand-in forgets its pose when the unit restarts
            sv.action = lambda n, a, _sv=sv: (_sv.did.append((n, a)), setattr(b, "pose", None), setattr(b, "odom", (2.3, 0.0, 0.0)))
        ok = restart_navigation(sv, b, log.append, wait_amcl=0.2, wait_pose=0.05, sleep=lambda s: __import__("time").sleep(0.01), **kw)
        return ok, log, sv

    b = Bridge()
    ok, log, sv = run(b)
    assert ok and sv.did == [("rd_nav", "restart")]
    # pushed 30 cm forward during the restart: the pose given back is 30 cm on from where the robot was, and tight
    assert b.sent == [(3.3, 1.0, 0.0, 0.05, 0.03)] * 2 and log[-1] == "the robot is back on the map, 1 cm from the place given"
    b = Bridge(localised=False)
    ok, log, sv = run(b)
    assert ok and b.sent == [] and "none to put back" in log[0]
    b = Bridge(listens=False)
    ok, log, _ = run(b)
    assert not ok and b.sent == [] and "by hand" in log[-1]
    b = Bridge(takes=99)
    ok, log, _ = run(b, tries=2)
    assert not ok and len(b.sent) == 2 and "did not take the pose" in log[-1]


# ---- the WLED's own settings (rd_manager/wled_control.py): the Backdoor page's WLED section
class _FakeWled:
    """A WLED's JSON API, as far as wled_control asks it: two panels, a brightness, an uptime."""
    def __init__(self):
        self.state = {"on": True, "bri": 11, "ps": 1, "seg": [
            {"id": 0, "n": "Right", "start": 0, "stop": 32, "fx": 183, "pal": 11, "sx": 128, "ix": 128, "col": [[217, 255, 0], [0, 0, 0], [0, 0, 0]]},
            {"id": 1, "n": "Left", "start": 32, "stop": 64, "fx": 183, "pal": 11, "sx": 128, "ix": 128, "col": [[217, 255, 0], [0, 0, 0], [0, 0, 0]]},
            {"id": 2, "start": 0, "stop": 0}]}
        self.uptime, self.posts, self.down = 500, [], False

    def __call__(self, url, body=None, timeout=3.0):
        if self.down:
            raise OSError("no route to host")
        path = url.split("//", 1)[1].split("/", 1)[1]
        info = {"name": "WLED", "ver": "0.15.1", "uptime": self.uptime, "live": True, "lm": "DDP", "lip": "10.0.0.2",
                "leds": {"count": 3072, "fps": 15, "pwr": 120, "matrix": {"w": 64, "h": 48}}}
        if body is not None:
            assert path == "json/state"
            self.posts.append(body)
            for s in body.get("seg", []):
                self.state["seg"][s["id"]].update({k: v for k, v in s.items() if k != "id"})
            self.state.update({k: v for k, v in body.items() if k != "seg"})
            return {"success": True}
        return {"json/si": {"state": self.state, "info": info}, "json/state": self.state, "json/info": info,
                "json/eff": ["Solid", "Blink", "RSVD", "Akemi"], "json/pal": ["Default", "* Color 1", "Party"],
                "presets.json": {"0": {}, "1": {"n": "Solid", "bri": 11}}}[path]


def test_wled_status_and_settings(tmp_path):
    import pytest
    from rd_manager.wled_control import WledControl
    fake = _FakeWled()
    w = WledControl("http://wled/", tmp_path / "wled.json", http=fake, now=lambda: 10_000.0)
    d = w.status()
    assert d["reachable"] and d["url"] == "http://wled/" and d["on"] and d["brightness"] == 11 and d["matrix"] == [64, 48]
    assert d["effect"] == 183 and d["palette"] == 11 and d["color"] == "#d9ff00" and d["live"] and d["live_from"] == "DDP 10.0.0.2"
    assert d["effects"] == [[3, "Akemi"], [1, "Blink"], [0, "Solid"]]          # by name, without the reserved slot
    assert d["presets"] == [{"id": 1, "name": "Solid"}] and [s["name"] for s in d["segments"]] == ["Right", "Left"]
    # an effect and a colour go to every panel, and to nothing else
    assert w.set({"effect": 1, "color": "#102030"}) == {"seg": [{"id": 0, "fx": 1, "col": [[16, 32, 48]]}, {"id": 1, "fx": 1, "col": [[16, 32, 48]]}]}
    assert w.status()["effect"] == 1 and w.status()["color"] == "#102030"
    fake.state["seg"][1]["fx"] = 3
    assert w.status()["effect"] is None                                         # the panels differ: no one value
    assert w.set({"on": False, "preset": 1}) == {"on": False, "ps": 1}
    for bad in ({"brightness": 0}, {"brightness": 300}, {"effect": "x"}, {"color": "red"}, {}):
        with pytest.raises(ValueError):
            w.set(bad)
    fake.down = True
    assert w.status()["reachable"] is False and "no route" in w.status()["error"]
    assert WledControl("").status() == {"configured": False, "reachable": False}


def test_wled_brightness_is_kept_across_its_restarts(tmp_path):
    """The WLED comes up in its boot preset: the brightness set in the console is put back, once per restart, and a
    value changed on the WLED's own page meanwhile is left alone until then."""
    import json
    from rd_manager.wled_control import WledControl
    fake, clock = _FakeWled(), [10_000.0]
    w = WledControl("http://wled", tmp_path / "wled.json", http=fake, now=lambda: clock[0])
    assert w.keep_brightness() is None and fake.posts == []                      # nothing was ever set here
    w.set({"brightness": 40})
    assert fake.state["bri"] == 40 and json.loads((tmp_path / "wled.json").read_text())["brightness"] == 40
    clock[0] += 300; fake.uptime += 300
    fake.state["bri"] = 90                                                       # changed on the WLED's own page
    assert w.keep_brightness() is None and fake.state["bri"] == 90               # the same run of the WLED: left alone
    clock[0] += 600; fake.uptime = 12; fake.state["bri"] = 11                    # it restarted: its boot preset
    assert w.keep_brightness() == 40 and fake.state["bri"] == 40
    assert w.keep_brightness() is None                                           # once per restart
    # a manager started later knows both the value and the run that has it
    again = WledControl("http://wled", tmp_path / "wled.json", http=fake, now=lambda: clock[0])
    assert again.kept == 40 and again.keep_brightness() is None
    clock[0] += 900; fake.uptime = 5; fake.state["bri"] = 11
    fake.down = True
    assert again.keep_brightness() is None                                       # not answering yet: tried again later
    fake.down = False
    assert again.keep_brightness() == 40


# ---- the header's health indicator (rd_manager/health.py)
def test_health_summary_in_plain_words():
    from rd_manager.health import summarize
    units = [{"name": n, "state": s} for n, s in (("rd_arm", "RUNNING"), ("rd_nav", "RUNNING"), ("rd_slam", "STOPPED"), ("plexamp", "STOPPED"))]
    good = dict(arm_status={"robot_mode": "RUNNING", "safety_status": "NORMAL", "program_running": True, "message": "ok"}, joints=True,
                guard={"running": True, "known": True, "locked": False, "override_s": 0, "note": ""}, hand={"alive": True},
                battery={"present": True, "percentage": 0.62, "voltage": 38.1, "current": -2.0, "temperature": 30.0},
                cameras=[{"name": "scene", "label": "Scene", "alive": True}], has_pose=True, services={"reachable": True, "services": units},
                gps={"receiver": True, "fix": "none", "visible": 3})
    h = summarize(**good)
    assert h["level"] == "ok" and h["headline"] == "All good" and h["problems"] == 0
    by = {i["key"]: i for i in h["items"]}
    assert list(by) == ["drive", "arm", "hand", "battery", "cameras", "map", "services", "gps"]
    assert by["gps"]["level"] == "off" and "normal indoors" in by["gps"]["text"]           # no fix indoors is not a problem
    # a lidar the collision monitor waits for has gone quiet: the Driving row says the base is held and by which one
    # (2026-12-07: the back lidar dropped off the network and the list still said "Free to drive")
    both = [{"key": "s2e", "name": "back lidar", "topic": "/rp_s2e_lidar/scan_filtered", "age": 0.1, "listening_s": 500.0},
            {"key": "s1", "name": "front lidar", "topic": "/rp_s1_lidar/scan_filtered", "age": 0.2, "listening_s": 500.0}]
    assert {i["key"]: i for i in summarize(**good, lidars=both)["items"]}["drive"]["text"].startswith("Free to drive")
    h = summarize(**good, lidars=[{**both[0], "age": 42.0}, both[1]])
    d = {i["key"]: i for i in h["items"]}["drive"]
    assert h["level"] == "bad" and h["headline"] == "Lidar silent" and d["level"] == "bad"
    assert "no scans from the back lidar" in d["text"] and "front" not in d["text"] and "rd_perception" in d["text"]
    assert "/rp_s2e_lidar/scan_filtered for 42 s" in d["detail"] and d["actions"] == [{"label": "Services", "do": "open:services"}]
    # the back lidar's driver comes back by itself (it leaves when it gets no scan, and is started again); the front
    # lidar's is not known to, and two silent lidars are more than one dropped link
    assert "reconnects by itself" in d["text"]
    front = {i["key"]: i for i in summarize(**good, lidars=[both[0], {**both[1], "age": 42.0}])["items"]}["drive"]["text"]
    assert "front lidar" in front and "reconnects" not in front and front.endswith("Then restart rd_perception.")
    d = {i["key"]: i for i in summarize(**good, lidars=[{**both[0], "age": None}, {**both[1], "age": 9.0}])["items"]}["drive"]
    assert "the back lidar and the front lidar" in d["text"] and "since the console started" in d["detail"] and "reconnects" not in d["text"]
    # not heard yet just after the console's start is not silence; and it comes before what the arm guard says
    assert {i["key"]: i for i in summarize(**good, lidars=[{**both[0], "age": None, "listening_s": 4.0}, both[1]])["items"]}["drive"]["level"] == "ok"
    locked = {**good, "guard": {"running": True, "known": True, "locked": True, "part": "hand", "by_m": 0.1}}
    assert "no scans" in {i["key"]: i for i in summarize(**locked, lidars=[{**both[0], "age": 30.0}])["items"]}["drive"]["text"]
    assert "no scans" in summarize(guard=None, lidars=[{**both[0], "age": 30.0}])["items"][0]["text"]       # no arm guard: still said
    assert by["services"]["level"] == "ok" and "plexamp, rd_slam" in by["services"]["text"]    # stopped until wanted: not a fault
    assert by["battery"]["text"] == "62%."
    # the arm's control box off (2026-12-05): the raw exception is the detail, the text is plain, the way out is beside it
    raw = 'arm position unknown ("ur_upper_arm_link" passed to lookupTransform argument source_frame does not exi)'
    h = summarize(**{**good, "arm_status": {"success": False, "message": "timed out", "robot_mode": "", "safety_status": ""}, "joints": False,
                     "guard": {"running": True, "known": False, "locked": True, "override_s": 0, "note": raw}, "hand": {"alive": False, "error": "no answer to the liveness probe"}})
    by = {i["key"]: i for i in h["items"]}
    assert h["level"] == "bad" and h["headline"] == "Base locked +2" and h["problems"] == 3
    assert by["drive"]["text"].startswith("Locked: the arm's position is not known") and by["drive"]["detail"] == raw and "lookupTransform" not in by["drive"]["text"]
    assert by["drive"]["actions"] == [{"label": "Drive anyway (10 min)", "do": "override"}]
    assert by["arm"]["level"] == "bad" and "does not answer" in by["arm"]["text"] and by["arm"]["actions"][0]["do"] == "open:backdoor#arm"
    assert by["hand"]["level"] == "bad" and by["hand"]["actions"][0]["do"] == "open:backdoor#hand"
    # the arm out over the side: amber, with Stow beside it
    by = {i["key"]: i for i in summarize(**{**good, "guard": {"running": True, "known": True, "locked": True, "part": "hand", "by_m": 0.12, "override_s": 0}})["items"]}
    assert by["drive"]["level"] == "warn" and "the hand is 12 cm outside the base" in by["drive"]["text"] and by["drive"]["actions"][0] == {"label": "Stow arm", "do": "stow"}
    # the override is a fault, whatever else is fine
    h = summarize(**{**good, "guard": {"running": True, "known": True, "locked": False, "override_s": 425}})
    assert h["level"] == "bad" and h["headline"] == "Arm guard overridden" and "7:05" in h["items"][0]["text"] and h["items"][0]["actions"] == [{"label": "End override", "do": "end_override"}]
    # others: a protective stop, a low battery, a dead camera, a failed unit, mapping
    by = {i["key"]: i for i in summarize(**{**good, "arm_status": {"robot_mode": "RUNNING", "safety_status": "PROTECTIVE_STOP"},
                                             "battery": {"present": True, "percentage": 7.0, "current": 1.5}, "mapping": True,
                                             "cameras": [{"name": "scene", "label": "Scene", "alive": True}, {"name": "side", "label": "Side", "alive": False, "topic": "/cameras/side/image"}],
                                             "services": {"reachable": True, "services": units + [{"name": "rd_voice", "state": "FATAL"}]}})["items"]}
    assert by["arm"]["level"] == "bad" and by["arm"]["text"].startswith("Protective stop")
    assert by["battery"]["level"] == "bad" and "7%" in by["battery"]["text"] and "Charging" in by["battery"]["text"]
    assert by["cameras"]["level"] == "warn" and by["cameras"]["text"] == "No pictures from: Side."
    assert by["services"]["level"] == "bad" and by["services"]["text"] == "Failed: rd_voice."
    assert by["map"]["level"] == "warn" and "Mapping" in by["map"]["text"]
    # nothing to ask (the rig without ROS): no list of faults
    assert summarize() == {"level": "off", "headline": "No robot", "problems": 0, "items": []}
    assert summarize(arm_status={}, has_pose=None)["items"] == []                    # nothing heard from the arm yet: not "offline"


def test_activity_folds_a_repeating_problem_into_one_incident():
    """The arm's control box off (2026-12-05): a retry every few seconds, other lines between them. One row says
    since when and how often and has the way to the arm's controls; ordinary lines stay as they are."""
    from rd_manager.supervisor import incidents
    rows = []
    for i in range(23):
        rows.append({"t": 1000.0 + 10 * i, "unit": "arm", "node": "UR_Client_Library", "level": "ERROR", "wait": True,
                     "msg": f"Failed to connect to robot on IP 10.0.0.2:30003. Retrying in {10 + i % 2} seconds"})
        rows.append({"t": 1001.0 + 10 * i, "unit": "arm", "node": "arm_power", "level": "INFO", "wait": True, "msg": f"command {i % 3}: timed out"})
        rows.append({"t": 1002.0 + 10 * i, "unit": "say", "node": "tempo", "level": "INFO", "wait": False, "msg": f"tempo: {100 + i} BPM from the speaker"})
    rows.append({"t": 1300.0, "unit": "nav", "node": "planner", "level": "WARN", "wait": False, "msg": "no path to goal 3"})
    out = incidents([dict(r) for r in rows])
    arm = [r for r in out if r["unit"] == "arm"]
    assert len(arm) == 1 and arm[0]["incident"] and arm[0]["title"] == "Arm unreachable" and arm[0]["count"] == 46
    assert arm[0]["since"] == 1000.0 and arm[0]["t"] == 1221.0 and arm[0]["level"] == "ERROR" and arm[0]["msg"] == "command 1: timed out"
    assert arm[0]["actions"] == [{"label": "UR5e controls", "do": "open:backdoor#arm"}]
    assert sum(1 for r in out if r["unit"] == "say") == 23 and not any("incident" in r for r in out if r["unit"] == "say")     # ordinary lines: untouched
    assert [r["t"] for r in out] == sorted(r["t"] for r in out) and out[-1]["msg"] == "no path to goal 3"
    assert "incident" not in out[-1] and "since" not in out[-1] and "count" not in out[-1]         # said once: an ordinary line
    # a problem with no name of its own: the same words with other numbers, folded; after a long quiet it is a new incident
    rows = [{"t": t, "unit": "nav", "node": "controller", "level": "WARN", "wait": False, "msg": f"control loop missed its rate of {20 + k} Hz"}
            for k, t in enumerate((10.0, 20.0, 30.0, 5000.0, 5010.0))]
    out = incidents(rows)
    assert [(r["since"], r["t"], r["count"]) for r in out] == [(10.0, 30.0, 3), (5000.0, 5010.0, 2)] and "title" not in out[0]
    assert out[0]["msg"].endswith("22 Hz")


def test_health_never_green_on_an_old_answer():
    """The arm's status and the battery's reading are last answers: one that is old says nothing about now."""
    from rd_manager.health import arm_item, battery_item, summarize
    fine = {"robot_mode": "RUNNING", "safety_status": "NORMAL", "program_running": True}
    assert arm_item({**fine, "age": 4.0}, True)["level"] == "ok"
    old = arm_item({**fine, "age": 95.0}, True)
    assert old["level"] == "bad" and "not responding" in old["text"] and "95 s ago" in old["detail"] and old["actions"][0]["do"] == "open:services"
    assert arm_item({"pending": True, "age": 3.0}, False) is None                    # asked a moment ago: not yet a fault
    assert arm_item({"pending": True, "age": 40.0}, False)["level"] == "bad"          # never answered
    batt = {"present": True, "percentage": 0.62, "voltage": 38.0, "current": -2.0}
    assert battery_item({**batt, "age": 0.4})["level"] == "ok"
    gone = battery_item({**batt, "age": 300.0})
    assert gone["level"] == "warn" and gone["text"] == "No reading from the battery monitor for 5 min." and "62%" in gone["detail"]
    assert summarize(arm_status={**fine, "age": 95.0}, joints=True, battery={**batt, "age": 300.0})["level"] == "bad"


def test_skills_tie_data_models_runs_and_the_spoken_task():
    """One record per instruction. The deployed model is the one a landmark's task names, never a guess; the big
    number is that model's runs, with how many a person judged; spellings of one instruction are one skill."""
    from rd_manager.skills import build, key_of
    assert key_of("  Pickup   Tigger ") == key_of("pickup tigger")
    datasets = [{"name": "picks", "episodes": 40, "tasks": ["pickup tigger"]}, {"name": "beds", "episodes": 12, "tasks": ["place tigger in the banana bed"]}]
    models = [{"name": "picks_smolvla", "dataset": "local/picks", "status": "done", "policy": "smolvla"},
              {"name": "picks_groot", "dataset": "local/picks", "status": "training", "policy": "groot"}]
    run = lambda i, model, ok, judged=False, task="Pickup tigger": {"name": f"run{i}", "created": 100.0 + i, "task": task, "model": model, "model_key": model + "@020000",
                                                                    "episodes": 1, "successes": 1 if ok else 0, "judged": judged or None}
    evals = [run(1, "picks_smolvla", True), run(2, "picks_smolvla", False, True), run(3, "picks_smolvla", True, True), run(4, "picks_groot", False),
             run(5, "old_model", True, task="pickup tigger"), {"name": "r6", "created": 200.0, "task": None, "model": "x", "episodes": 1, "successes": 1}]
    landmarks = [{"id": "shelf", "name": "Shelf", "tasks": [{"name": "pickup tigger", "model": "picks_smolvla", "task": "Pickup tigger"}]}, {"id": "door", "name": "Door"}]
    out = build(datasets, models, evals, landmarks, served="/mnt/data/outputs/train/picks_smolvla/checkpoints/020000/pretrained_model")
    assert out["evals_without_task"] == 1 and [s["key"] for s in out["skills"]] == ["pickup tigger", "place tigger in the banana bed"]       # in use first
    s = out["skills"][0]
    assert s["name"] == "pickup tigger" and s["stage"] == "in use" and s["episodes"] == 40 and s["runs"] == 5
    assert s["deployed"] == {"model": "picks_smolvla", "landmark": "Shelf", "serving_now": True}
    assert s["rate"] == {"successes": 2, "episodes": 3, "pct": 67, "runs": 3, "judged": 2, "self_scored": 1, "of": "deployed"}       # the deployed model's runs only
    assert [h["name"] for h in s["history"]] == ["run1", "run2", "run3"] and s["history"][1]["judged"] is True
    by = {m["name"]: m for m in s["models"]}
    assert list(by)[0] == "picks_smolvla" and by["picks_smolvla"]["deployed"] and by["picks_groot"]["rate"]["pct"] == 0 and by["picks_groot"]["status"] == "training"
    assert by["old_model"]["dataset"] == "" and by["old_model"]["rate"]["pct"] == 100              # run on it, trained on other data
    bed = out["skills"][1]
    assert bed["deployed"] is None and bed["rate"] is None and bed["stage"] == "data only" and bed["history"] == []      # nothing guessed
    # no landmark task: the number is every run of the skill, and says so
    out = build(datasets, models, evals, [], served="")
    assert out["skills"][0]["deployed"] is None and out["skills"][0]["rate"]["of"] == "all" and out["skills"][0]["rate"]["episodes"] == 5
    assert out["skills"][0]["stage"] == "trained"
    assert build([], [], [], [])["skills"] == []


def test_gps_track_is_metres_from_the_start_and_holds_no_coordinates():
    """The outdoor path: east / north metres from the first usable fix. A rough fix is left out, standing still adds
    nothing, and nothing in the answer is a latitude or a longitude."""
    import json
    from rd_manager.gps_track import GpsTrack
    clock = [1000.0]
    tr = GpsTrack(now=lambda: clock[0])
    fix = lambda lat, lon, err=0.02, **kw: {"receiver": True, "fix": "rtk_fixed", "lat": lat, "lon": lon, "h_err": err, **kw}
    lat0, lon0 = 12.3456789, 98.7654321                            # invented, nowhere near anything
    assert tr.state() == {"started": False, "points": [], "here": None, "travelled_m": 0.0, "from_start_m": None, "for_s": None}
    assert not tr.add(None) and not tr.add({"receiver": False}) and not tr.add(fix(lat0, lon0, fix="none"))
    assert not tr.add(fix(lat0, lon0, err=40.0)) and not tr.state()["started"]      # indoors: tens of metres off
    assert tr.add(fix(lat0, lon0))
    north_10m = lat0 + 10.0 / 111195.0
    clock[0] += 30
    for _ in range(5):                                             # standing still, a few centimetres of noise
        tr.add(fix(lat0 + 1e-7, lon0 - 1e-7))
    assert tr.state()["points"] == [[0.0, 0.0]] and tr.state()["travelled_m"] == 0.0
    tr.add(fix(north_10m, lon0))
    s = tr.state()
    assert s["points"][-1][0] == 0.0 and abs(s["points"][-1][1] - 10.0) < 0.05 and abs(s["travelled_m"] - 10.0) < 0.1
    assert abs(s["from_start_m"] - 10.0) < 0.1 and s["for_s"] == 30 and s["started"]
    tr.add(fix(north_10m + 2.0 / 111195.0, lon0, err=1.5))         # a rougher fix: 2 m is inside its own error, not a step
    assert len(tr.state()["points"]) == 2 and abs(tr.state()["here"][1] - 12.0) < 0.05
    text = json.dumps(tr.state())
    assert set(tr.state()) == {"started", "points", "here", "travelled_m", "from_start_m", "for_s"}
    assert "12.34" not in text and "98.76" not in text             # neither coordinate, nor a piece of one
    tr.reset()
    assert tr.state()["points"] == [] and not tr.state()["started"]


def test_map_tiles_are_asked_for_by_offset_and_nothing_a_page_gets_says_where(tmp_path):
    """Live's Outside ground (geo_tiles.py): the page names a tile by its offset from an anchor it does not know. The
    anchor's tile numbers appear only in what is asked of the map's server and in the cache's file names; `meta`
    holds no coordinate and no tile number, and a failing server is never logged with its address."""
    import json as _json
    from rd_manager.geo_tiles import GeoTiles, tile_of
    lat, lon = 12.3456789, 98.7654321                                # invented, nowhere near anything
    png = b"\x89PNG\r\n\x1a\n" + b"x" * 20
    import time as _time
    asked, logs, now = [], [], [_time.time()]                        # the kept tiles' age is read off the files' own times

    def fetch(url, agent, timeout=8.0):
        asked.append((url, agent))
        if "down" in url:
            raise OSError(f"no route to {url}")
        return png
    g = GeoTiles(tmp_path / "tiles", layers={"street": {"url": "https://tiles.example/{z}/{x}/{y}.png", "zoom": 18, "span": 2},
                                             "satellite": {"url": "https://down.example/{z}/{y}/{x}", "zoom": 16, "span": 1}},
                 fetch=fetch, now=lambda: now[0], log=logs.append, first_rev=0)
    assert GeoTiles(tmp_path / "t0").rev >= 1000                      # the count starts from the clock: not the same after a restart
    assert g.meta() == {"available": False, "rev": 0, "anchor": None, "accuracy_m": None, "layers": {
        "street": {"zoom": 18, "span": 2, "credit": "© OpenStreetMap contributors", "link": "https://www.openstreetmap.org/copyright"},
        "satellite": {"zoom": 16, "span": 1, "credit": "USDA, USGS The National Map: Orthoimagery", "link": "https://www.usgs.gov/programs/national-geospatial-program/national-map"}}}
    try:
        g.tile("street", 0, 0, 0)
        raise AssertionError("a tile without an anchor")
    except LookupError:
        pass
    # indoors: a rough fix anchors the map, a slightly better one does not move it, one twice as good does
    g.note({"receiver": True, "fix": "gps", "lat": lat + 0.0004, "lon": lon, "h_err": 43.0}, None)
    g.note({"receiver": True, "fix": "gps", "lat": lat + 0.0003, "lon": lon, "h_err": 30.0}, None)
    assert g.rev == 1 and g.meta()["anchor"] == "rough" and g.meta()["accuracy_m"] == 43
    g.note({"receiver": True, "fix": "gps", "lat": lat + 0.0001, "lon": lon, "h_err": 20.0}, None)
    g.note({"receiver": True, "fix": "none", "lat": lat, "lon": lon, "h_err": 1.0}, None)        # no fix: not an anchor
    g.note({"receiver": True, "fix": "gps", "lat": lat, "lon": lon, "h_err": 400.0}, None)       # too rough to be one
    assert g.rev == 2 and g.meta()["accuracy_m"] == 20
    g.note({"receiver": True, "fix": "rtk_fixed", "lat": lat, "lon": lon, "h_err": 0.02}, (lat, lon))    # the path began
    g.note({"receiver": True, "fix": "rtk_fixed", "lat": lat + 0.001, "lon": lon, "h_err": 0.02}, (lat, lon))
    m = g.meta()
    assert g.rev == 3 and m["anchor"] == "path" and m["accuracy_m"] is None
    x0, y0, fx, fy = tile_of(lat, lon, 18)
    assert m["layers"]["street"]["fx"] == round(fx, 4) and m["layers"]["street"]["fy"] == round(fy, 4)
    assert abs(m["layers"]["street"]["tile_m"] - 149.3) < 0.3                       # 152.87 m at the equator, times cos(latitude)
    text = _json.dumps(m)
    for secret in ("12.3", "98.7", str(x0), str(y0)):
        assert secret not in text, secret
    # the width of a tile is worked out from the latitude rounded to a twentieth of a degree: the same for a place 2 km on
    g2 = GeoTiles(tmp_path / "t2", fetch=fetch)
    g2.note(None, (lat + 0.017, lon + 0.3))
    assert g2.meta()["layers"]["street"]["tile_m"] == m["layers"]["street"]["tile_m"]
    # a tile: the anchor's own numbers plus the offset, asked once and then kept
    data, kind = g.tile("street", 3, 1, -2)
    assert (data, kind) == (png, "image/png") and asked == [(f"https://tiles.example/18/{x0 + 1}/{y0 - 2}.png", "robot-console-map/1.0")]
    assert g.tile("street", 3, 1, -2) == (png, "image/png") and len(asked) == 1
    kept_in = g.layers["street"]["dir"]                              # filed under the source: another source's tiles are never served as this one's
    assert kept_in.startswith("street-") and kept_in != GeoTiles(tmp_path / "t3").layers["street"]["dir"] and "dir" not in g.meta()["layers"]["street"]
    assert (tmp_path / "tiles" / kept_in / "18" / str(x0 + 1) / str(y0 - 2)).read_bytes() == png
    now[0] += 31 * 86400.0                                                        # a month on: asked again
    g.tile("street", 3, 1, -2)
    assert len(asked) == 2
    for bad, err in ((("street", 2, 0, 0), LookupError), (("street", 3, 3, 0), ValueError), (("street", 3, 0, -3), ValueError), (("roads", 3, 0, 0), KeyError)):
        try:
            g.tile(*bad)
            raise AssertionError(bad)
        except err:
            pass
    assert len(asked) == 2                                                        # none of those reached the map's server
    # a server that does not answer: said once, without its address or the tile's numbers
    for _ in range(2):
        try:
            g.tile("satellite", 3, 0, 1)
            raise AssertionError("a tile from a dead server")
        except RuntimeError as e:
            assert "example" not in str(e) and e.__cause__ is None
    assert logs == ["map tiles: the satellite map's server did not answer (OSError)"]
    assert len(asked) == 3                                                        # asked once: then left alone for 45 s, and tiles answered at once
    now[0] += 46.0
    try:
        g.tile("satellite", 3, 0, 1)
        raise AssertionError("a tile from a dead server")
    except RuntimeError:
        pass
    assert len(asked) == 4
    # a server that hangs (no network: the name lookup alone can take a minute) holds a page 5 s at most, then is left alone
    import threading as _threading
    from rd_manager import geo_tiles as _gt
    stuck, real_wait = _threading.Event(), _gt.WAIT_S
    slow = GeoTiles(tmp_path / "slow", fetch=lambda url, agent: stuck.wait(20) and png, log=logs.append, first_rev=0)
    slow.note(None, (lat, lon))
    _gt.WAIT_S = 0.2
    try:
        t0 = _time.time()
        for dx in (0, 1, 2):
            try:
                slow.tile("street", 1, dx, 0)
                raise AssertionError("a tile from a server that hangs")
            except RuntimeError:
                pass
        assert _time.time() - t0 < 1.0                                            # one wait, then two answers at once
    finally:
        _gt.WAIT_S = real_wait
        stuck.set()
    for _ in range(50):                                                           # the late answer is still kept, for the next time
        if (tmp_path / "slow" / slow.layers["street"]["dir"] / "18" / str(x0) / str(y0)).is_file():
            break
        _time.sleep(0.05)
    assert (tmp_path / "slow" / slow.layers["street"]["dir"] / "18" / str(x0) / str(y0)).read_bytes() == png
    # the path is reset indoors: back to a rough anchor, and the old rev's tiles are refused
    g.note({"receiver": True, "fix": "gps", "lat": lat, "lon": lon, "h_err": 43.0}, None)
    assert g.rev == 4 and g.meta()["anchor"] == "rough"


def test_after_a_run_or_a_take_the_robot_is_asked_to_ask_how_it_went(tmp_path):
    """Bryan, 2026-12-06: "RD asks by voice how it went: a rating, and any notes." after_run.py decides when and keeps
    the answer: a run's in its eval record, a take's through the teleop node. Off until its switch is on."""
    import json
    from rd_manager.after_run import AfterRun
    from rd_vla.evals import EvalRegistry
    evals = EvalRegistry(tmp_path / "evals")
    clock = [1000.0]
    sent, to_take, notes = [], [], []
    a = AfterRun(tmp_path / "ask.json", evals, sent.append, lambda n, args: to_take.append((n, args)), notes.append, now=lambda: clock[0])

    def run(name, steps=40, ended="done", start_only=False):
        evals.path(name).mkdir(parents=True)                      # the policy runner makes the folder as the run starts
        if not start_only:
            evals.create(name, {"task": "pick", "steps": steps, "ended": ended, "episodes": 1, "successes": 1})
            rec = json.loads((evals.path(name) / "eval.json").read_text()); rec["created"] = clock[0]
            (evals.path(name) / "eval.json").write_text(json.dumps(rec))

    def tick(seconds=1.0, **teleop):
        clock[0] += seconds
        a.tick({"running": True, "takes": 0, **teleop})

    run("old_run")                                                  # there before the console started: never asked about
    assert a.enabled is False and a.state() == {"enabled": False, "asking": None, "last": None}
    tick()
    run("run_while_off"); tick(); tick(takes=1)                     # the switch is off: nothing is asked
    assert sent == []
    a.set_enabled(True)
    assert json.loads((tmp_path / "ask.json").read_text()) == {"enabled": True}
    assert AfterRun(tmp_path / "ask.json", evals, sent.append, None).enabled is True      # kept across a restart
    tick(takes=1)
    assert sent == []                                               # what ended while it was off stays unasked

    # a policy run: asked when its record is written, not while it is under way
    run("run_a", start_only=True); tick(policy_running=True, takes=1); tick(policy_running=True, takes=1)
    assert sent == []
    evals.annotate("run_a", {"successes": 1, "judged": True})       # the deck's pass key during the run is not its ending
    tick(policy_running=True, takes=1)
    assert sent == []
    evals.create("run_a", {"task": "pick", "steps": 40, "ended": "done"})
    rec = json.loads((evals.path("run_a") / "eval.json").read_text()); rec["created"] = clock[0]
    (evals.path("run_a") / "eval.json").write_text(json.dumps(rec))
    tick(takes=1)
    assert len(sent) == 1 and sent[0]["about"] == "run" and a.state()["asking"] == {"about": "run", "label": "run run_a"}
    ident = sent[0]["id"]
    a.result({"id": "somebody-else", "rating": 1})                   # not this question's answer
    a.result({"id": ident, "rating": 4})
    assert evals.list()[0]["name"] == "run_a" and evals.list()[0]["rating"] == 4
    evals.annotate("run_a", {"notes": "typed on the page"})
    a.result({"id": ident, "notes": "the grip slipped once"})
    assert evals.list()[0]["notes"] == "typed on the page; the grip slipped once"      # beside it, not over it
    a.result({"id": ident, "done": True, "ended": "rated", "rating": 4, "notes": "the grip slipped once"})
    assert a.asking is None and a.state()["last"]["rating"] == 4 and a.state()["last"]["notes"] is True
    tick(takes=1); tick(takes=1)
    assert len(sent) == 1                                           # asked once

    # a run that never took a step, and a run renamed on the Evals page, are not asked about
    run("run_no_step", steps=0, ended="streaming: refused"); tick(takes=1)
    evals.rename("run_a", "run_a_renamed"); tick(takes=1)           # the run just asked about, under a new name
    rec = json.loads((evals.path("old_run") / "eval.json").read_text()); rec["created"] = clock[0] - 3600
    (evals.path("old_run") / "eval.json").write_text(json.dumps(rec))
    evals.rename("old_run", "old_run_renamed"); tick(takes=1)       # and an old one
    assert len(sent) == 1

    # a recorded take: asked when SAVE is pressed; the answer goes to the teleop node, which knows the take's episode
    tick(takes=2)
    assert len(sent) == 2 and sent[1]["about"] == "episode"
    a.result({"id": sent[1]["id"], "rating": 5}, {"running": True, "takes": 2})
    a.result({"id": sent[1]["id"], "notes": "clean"}, {"running": True, "takes": 2})
    assert to_take == [("rating", {"stars": 5}), ("notes", {"text": "clean"})]
    a.result({"id": sent[1]["id"], "done": True, "ended": "rated"})

    # the next take starting ends a question still open; so does an answer for a take that is no longer the newest
    tick(takes=3)
    assert sent[-1]["about"] == "episode"
    open_id = sent[-1]["id"]
    tick(takes=3, recording=True)
    assert sent[-1] == {"id": open_id, "cancel": True} and a.asking is None
    a.result({"id": open_id, "rating": 2}, {"running": True, "takes": 3})
    assert len(to_take) == 2                                        # a late answer to a dropped question is not kept
    tick(takes=4)
    late = sent[-1]["id"]
    a.result({"id": late, "rating": 3}, {"running": True, "takes": 5})
    assert len(to_take) == 2 and any("another take was saved" in n for n in notes)
    a.result({"id": late, "done": True, "ended": "rated"})

    # the microphone muted: not asked, and the page's log says why; the teleop node restarting does not look like a SAVE
    clock[0] += 1; a.tick({"running": True, "takes": 5}, mic_muted=True)
    n = len(sent)
    clock[0] += 1; a.tick({"running": True, "takes": 6}, mic_muted=True)
    assert len(sent) == n and "the microphone is muted" in notes[-1]
    clock[0] += 1; a.tick({"running": False})
    tick(takes=0); tick(takes=0)
    assert len(sent) == n
    tick(takes=1)
    assert len(sent) == n + 1

    # no answer ever comes back (the voice node is away): the question is let go; switching off drops an open one
    clock[0] += 200; a.tick({"running": True, "takes": 1})
    assert a.asking is None and sent[-1].get("cancel") is True
    tick(takes=2)
    assert a.asking is not None
    a.set_enabled(False)
    assert a.asking is None and sent[-1].get("cancel") is True and a.enabled is False


def test_every_nodes_settings_are_listed_set_and_kept(tmp_path):
    """Bryan, 2026-12-06: "Include all configurable stuff. nav2 collision etc". param_settings.py asks the nodes for
    their own parameters, sets a change on the running node and keeps it in the file every node is handed at its start."""
    import pytest
    from rd_bringup import kept_params
    from rd_manager import param_settings as ps
    from rd_manager.param_settings import BOOL, DOUBLE, DOUBLE_ARRAY, INTEGER, STRING, STRING_ARRAY, Settings
    f = tmp_path / "settings" / "params.yaml"
    nodes = {
        "/controller_server": [{"name": "FollowPath.max_vel_x", "kind": DOUBLE, "value": 0.26, "description": "top speed", "range": {"from": 0.0, "to": 1.0}},
                               {"name": "controller_frequency", "kind": DOUBLE, "value": 20.0, "read_only": True},
                               {"name": "use_sim_time", "kind": BOOL, "value": False}, {"name": "qos_overrides./tf.publisher.depth", "kind": INTEGER, "value": 100}],
        "/collision_monitor": [{"name": "polygons", "kind": STRING_ARRAY, "value": ["PolygonStop", "PolygonSlow"]},
                               {"name": "PolygonStop.points", "kind": STRING, "value": "[[0.5, 0.3], [0.5, -0.3]]"}],
        "/voice": [{"name": "follow_up_seconds", "kind": DOUBLE, "value": 6.0}, {"name": "asr_threads", "kind": INTEGER, "value": 4},
                   {"name": "llm_enabled", "kind": BOOL, "value": True}, {"name": "hass_token", "kind": STRING, "value": "s3cret"},
                   {"name": "wake_phrases", "kind": STRING_ARRAY, "value": ["robot disco"]}, {"name": "persona", "kind": STRING, "value": "Robot Disco"}],
        "/gps/gps_driver": [{"name": "rtk_settings.ntrip_1.username", "kind": STRING, "value": "who"}, {"name": "frame_id", "kind": STRING, "value": "gps"}],
        "/arm_guard": [{"name": "footprint", "kind": DOUBLE_ARRAY, "value": [0.3, 0.3]}],
        "/transform_listener_impl_aaaab4734f60": [], "/launch_ros_4976": [], "/bt_navigator_navigate_to_pose_rclcpp_node": [], "/somebodys_new_node": [],
    }
    written = []

    def read(node):
        if node not in nodes:
            raise LookupError(node)
        return [dict(p) for p in nodes[node]]

    def write(node, name, kind, value):
        written.append((node, name, kind, value))
        if name == "asr_threads" and value > 8:
            return False, "the node said no"
        next(p for p in nodes[node] if p["name"] == name)["value"] = value
        return True, ""
    s = Settings(lambda: list(nodes), read, write, file=lambda: f)

    # where each node is shown, and which service starts it; a library's helpers are not shown; a new node is not lost
    assert ps.place("/controller_server") == ("Driving: Navigation", "rd_nav") and ps.place("/collision_monitor") == ("Driving: Base & Collision", "rd_base")
    assert ps.place("/local_costmap/local_costmap")[1] == "rd_nav" and ps.place("/ur5e/controller_manager") == ("Arm & Hand", "rd_arm")
    assert ps.place("/controller_manager")[1] == "rd_base" and ps.place("/cameras/scene/scene_rotate")[0] == "Sensors" and ps.place("/x") == ("Other", "")
    o = s.overview()
    assert [g["name"] for g in o["groups"]] == ["Voice & Sound", "Driving: Base & Collision", "Driving: Navigation", "Outside", "Other"] and o["kept"] == 0
    assert ps.place("/slam_toolbox") == ("Driving: Navigation", "rd_slam") and o["file_ok"] is True
    shown = [n["node"] for g in o["groups"] for n in g["nodes"]]
    assert "/somebodys_new_node" in shown and not any("transform_listener" in n or "launch_ros" in n or "rclcpp_node" in n for n in shown)

    # a node's settings as the node gives them: every node's plumbing left out, a secret named but never shown
    v = s.node("/voice")
    rows = {p["name"]: p for p in v["params"]}
    assert v["unit"] == "rd_voice" and rows["follow_up_seconds"]["value"] == 6.0 and rows["follow_up_seconds"]["type"] == "number"
    assert rows["hass_token"] == {**rows["hass_token"], "secret": True, "value": None} and "s3cret" not in str(v)
    assert "who" not in str(s.node("/gps/gps_driver")) and [p["name"] for p in s.node("/controller_server")["params"]] == ["FollowPath.max_vel_x", "controller_frequency"]
    with pytest.raises(LookupError):
        s.node("/not_running")
    with pytest.raises(LookupError):
        s.node("/launch_ros_4976")

    # a change: set on the running node, and kept with its type
    r = s.set("/controller_server", "FollowPath.max_vel_x", "0.3")
    assert r["live"] and r["value"] == 0.3 and r["unit"] == "rd_nav" and "after rd_nav restarts" in r["message"]
    assert written[-1] == ("/controller_server", "FollowPath.max_vel_x", DOUBLE, 0.3)
    assert s.set("/voice", "follow_up_seconds", 8)["value"] == 8.0 and isinstance(kept_params.load(f)["/voice"]["follow_up_seconds"], float)
    assert s.set("/voice", "llm_enabled", "false")["value"] is False and s.set("/voice", "wake_phrases", '["robot disco", "hey disco"]')["live"]
    assert s.set("/arm_guard", "footprint", [1, 2])["value"] == [1.0, 2.0]
    assert s.set("/voice", "asr_threads", 6.0)["value"] == 6 and kept_params.load(f)["/voice"]["asr_threads"] == 6
    with pytest.raises(ValueError, match="the node said no"):       # the running node refuses a value: it is not kept either
        s.set("/voice", "asr_threads", 64)
    assert kept_params.load(f)["/voice"]["asr_threads"] == 6
    # the hand's tool voltage as a node has it: shown, never changed from the page (12 V, never 24)
    nodes["/arm_power"] = [{"name": "tool_voltage", "kind": INTEGER, "value": 12}]
    with pytest.raises(ValueError, match="never 24"):
        s.set("/arm_power", "tool_voltage", 24)
    assert s.node("/arm_power")["params"][0]["fixed"] is True and "/arm_power" not in kept_params.load(f) and not [w for w in written if w[1] == "tool_voltage"]
    del nodes["/arm_power"]
    assert not ps.shown("/isaac_container") and ps.shown("/apriltag")
    assert ps.place("/visual_slam") == ("Sensors", "rd_perception") and ps.place("/cumotion_planner") == ("Arm & Hand", "rd_arm")
    # the console itself is not started by a launch file: set live, said so, and not kept
    nodes["/rd_manager"] = [{"name": "rate", "kind": DOUBLE, "value": 1.0}, {"name": "fixed", "kind": DOUBLE, "value": 1.0, "read_only": True}]
    r = s.set("/rd_manager", "rate", 2)
    assert r["live"] and r["kept"] is False and "lasts until it restarts" in r["message"] and "/rd_manager" not in kept_params.load(f)
    with pytest.raises(ValueError, match="not handed kept values"):
        s.set("/rd_manager", "fixed", 2)
    assert s.node("/rd_manager")["kept_at_start"] is False and s.node("/voice")["kept_at_start"] is True
    del nodes["/rd_manager"]
    n = len(written)
    r = s.set("/controller_server", "controller_frequency", 30)       # read only while it runs: not sent, kept for the next start
    assert not r["live"] and r["kept"] and len(written) == n and "read only" in r["message"] and kept_params.load(f)["/controller_server"]["controller_frequency"] == 30.0
    text = f.read_text()
    assert "/controller_server:" in text and "ros__parameters:" in text and "FollowPath.max_vel_x: 0.3" in text and "follow_up_seconds: 8.0" in text

    # what is refused, and nothing of it is kept
    before = kept_params.load(f)
    for node, name, value, err in (("/voice", "follow_up_seconds", "soon", ValueError), ("/voice", "asr_threads", 2.5, ValueError),
                                   ("/voice", "llm_enabled", "maybe", ValueError), ("/voice", "wake_phrases", "robot disco", ValueError),
                                   ("/voice", "wake_phrases", [], ValueError), ("/voice", "persona", 7, ValueError),
                                   ("/controller_server", "FollowPath.max_vel_x", 3.0, ValueError),           # outside the node's own limits
                                   ("/voice", "hass_token", "x", PermissionError), ("/gps/gps_driver", "rtk_settings.ntrip_1.username", "x", PermissionError),
                                   ("/voice", "no_such", 1, LookupError), ("/not_running", "a", 1, LookupError)):
        with pytest.raises(err):
            s.set(node, name, value)
    assert kept_params.load(f) == before

    # what was changed, the kept marks on the node's rows, and Reset
    assert {(c["node"], c["name"]) for c in s.changed()} >= {("/controller_server", "FollowPath.max_vel_x"), ("/voice", "asr_threads")}
    rows = {p["name"]: p for p in s.node("/voice")["params"]}
    assert rows["asr_threads"]["kept"] == 6 and rows["asr_threads"]["value"] == 6 and "kept" not in rows["persona"]
    assert s.overview()["kept"] == 7 and next(n for g in s.overview()["groups"] for n in g["nodes"] if n["node"] == "/voice")["kept"] == 4
    r = s.reset("/voice", "asr_threads")
    assert r["was_kept"] and "after rd_voice restarts" in r["message"] and "asr_threads" not in kept_params.load(f)["/voice"]
    assert s.reset("/voice", "asr_threads")["was_kept"] is False

    # a node with kept values that is not running is still listed, with what waits for it
    del nodes["/arm_guard"]
    waiting = next(n for g in s.overview()["groups"] for n in g["nodes"] if n["node"] == "/arm_guard")
    assert waiting == {"node": "/arm_guard", "unit": "rd_base", "running": False, "kept": 1}
    a = s.node("/arm_guard")
    assert a["running"] is False and a["params"][0]["kept"] == [1.0, 2.0] and a["params"][0]["absent"]
    for node, params in list(kept_params.load(f).items()):
        for name in list(params):
            s.reset(node, name)
    assert not f.exists() and s.overview()["kept"] == 0              # nothing kept: no file for the nodes to be handed

    # a hand edit that left something the nodes cannot be handed: said so, and what is good in it is still listed
    f.write_text("/voice:\n  ros__parameters:\n    asr_threads: 6\n    nested: {a: 1}\n")
    o = s.overview()
    assert o["file_ok"] is False and o["kept"] == 1 and kept_params.usable(f) is None

    # a value JSON has no number for (ros2_control's NaN for "no limit") goes to the page as a word, not as an error
    import json
    nodes["/diff_cont"] = [{"name": "linear.x.max_velocity", "kind": DOUBLE, "value": float("nan")}, {"name": "limits", "kind": DOUBLE_ARRAY, "value": [float("inf"), 1.0]},
                           {"name": "ranged", "kind": DOUBLE, "value": 1.0, "range": {"from": float("-inf"), "to": float("inf")}}]
    rows = {p["name"]: p for p in s.node("/diff_cont")["params"]}
    assert rows["linear.x.max_velocity"]["value"] == "nan" and rows["limits"]["value"] == ["inf", 1.0] and rows["ranged"]["range"] == {"from": "-inf", "to": "inf"}
    json.dumps(s.node("/diff_cont"), allow_nan=False)
    assert s.set("/diff_cont", "ranged", 2.0)["live"] and s.set("/diff_cont", "linear.x.max_velocity", 0.3)["value"] == 0.3
    with pytest.raises(ValueError):
        s.set("/diff_cont", "linear.x.max_velocity", "nan")          # and is not a value that can be kept
    f.unlink()
    del nodes["/diff_cont"]

    # what hides a value: logins and keys, where the house is, the GPS's corrections, the household's other services
    for name in ("hass_token", "login.password", "login.user", "ntrip_settings.caster", "rtk_settings.ip_server_1.port", "weather_latitude", "weather_longitude",
                 "weather_place", "location_name", "hass_url", "plex_server", "plexamp_url", "site.weather.place", "gps.rtk.mountpoint", "api_key", "hass_aliases", "serial_no", "ant_serial_nr", "gps.rtk.caster"):
        assert ps.UNSEEN.search(name), name
    for name in ("volume_max", "FollowPath.max_vel_x", "plan_tries", "latency_compensation", "PolygonStop.points", "wake_phrases", "long_press_s", "arm.ip",
                 "force_torque_sensor_broadcaster.type", "joint_state_broadcaster.fallback_controllers", "serial_port", "sensors.rplidar_s1.serial_port"):
        assert not ps.UNSEEN.search(name), name


def test_the_console_restarts_itself_and_comes_back():
    """Restart of rd_manager from its own Services tab (the robot, 2026-12-07): the stop ended the console before it
    could ask for the start, and it stayed down. Its own unit is restarted by a helper that outlives the stop; any
    other unit as before."""
    import os
    import time
    from rd_manager.supervisor import FakeSupervisor, Supervisor
    fake = FakeSupervisor(["rd_manager", "rd_nav"]).start()
    try:
        sv = Supervisor(fake.url)
        fake.units["rd_manager"].update(statename="RUNNING", pid=os.getpid())
        fake.units["rd_nav"].update(statename="RUNNING", pid=4242)
        assert sv.is_me(sv.proxy(), "rd_manager") and not sv.is_me(sv.proxy(), "rd_nav") and not sv.is_me(sv.proxy(), "no_such")
        r = sv.action("rd_nav", "restart")
        assert "message" not in r and fake.calls == [("stop", "rd_nav"), ("start", "rd_nav")]
        fake.calls.clear()
        r = sv.action("rd_manager", "restart")
        assert r["ok"] and "restarts itself" in r["message"] and fake.calls == []          # nothing asked from this process
        end = time.time() + 15
        while time.time() < end and fake.calls != [("stop", "rd_manager"), ("start", "rd_manager")]:
            time.sleep(0.1)
        assert fake.calls == [("stop", "rd_manager"), ("start", "rd_manager")] and fake.units["rd_manager"]["statename"] == "RUNNING"
    finally:
        fake.stop()


def test_low_data_mode_changes_what_is_sent_and_is_kept(tmp_path, monkeypatch):
    """Low-data mode (Bryan, 2026-12-09, for a phone's hotspot outdoors): one switch, kept in a file; a camera stream
    gets a small copy at a few frames a second while the bridge's own picture stays as it is."""
    import cv2
    import pytest
    from rd_manager import low_data
    from rd_manager.low_data import CAM_FPS, CAM_WIDTH, CLOUD_POINTS, LowData, shrink_jpeg, thin_scans
    rng = np.random.default_rng(3)
    img = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (0, 0), 3)       # a picture with detail in it
    full = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    small = shrink_jpeg(full)
    assert cv2.imdecode(np.frombuffer(small, np.uint8), cv2.IMREAD_COLOR).shape == (300, CAM_WIDTH, 3) and len(small) < len(full) / 2
    narrow = cv2.imencode(".jpg", img[:, :320], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    assert cv2.imdecode(np.frombuffer(shrink_jpeg(narrow), np.uint8), cv2.IMREAD_COLOR).shape[1] == 320      # never made larger
    assert shrink_jpeg(b"not a picture") == b"not a picture"

    file = tmp_path / "data" / "low_data.json"
    low = LowData(file)
    entry = {"data": full, "t": 10.0}
    assert low.on is False and low.frame("scene", entry) is full and low.period(10) == pytest.approx(0.1)
    assert low.cloud_points(5000) == 5000 and low.panels_gap() == 0.0 and low.describe()["on"] is False
    assert low.set(True) is True and LowData(file).on is True                      # a restart comes up with it still on
    made = []
    monkeypatch.setattr(low_data, "shrink_jpeg", lambda data: made.append(1) or small)
    assert low.frame("scene", entry) == small and low.frame("scene", entry) == small and len(made) == 1     # once for all who watch
    assert low.frame("scene", {"data": full, "t": 10.1}) == small and len(made) == 2
    assert entry["data"] is full                                                   # the robot's own picture is not touched
    assert low.period(10) == pytest.approx(1 / CAM_FPS) and low.period(2) == pytest.approx(0.5)             # a cap, not a rate
    assert low.cloud_points(5000) == CLOUD_POINTS and low.cloud_points(800) == 800 and low.panels_gap() > 0
    assert low.set(False) is False and LowData(file).on is False and low.frame("scene", entry) is full
    file.write_text("not json")
    assert LowData(file).on is False                                               # a spoilt file is "off", not a crash
    pts = [[i, i] for i in range(10)]
    assert thin_scans({"s2e": {"points": pts, "frame": "f"}})["s2e"] == {"points": pts[::3], "frame": "f"} and len(pts) == 10


def test_a_lidar_scan_sent_to_live_is_no_more_points_than_asked():
    """Low-data mode asks for 1,500 points at most; the back lidar's scan (about 2,200) used to come whole whatever
    was asked (seen on the robot's link, 2026-12-13). The usual 5,000 leaves it as it is."""
    import json
    from types import SimpleNamespace
    from rd_manager.ros_bridge import RosBridge
    n = 2200
    scan = SimpleNamespace(ranges=[1.0 + 0.001 * i for i in range(n)], intensities=[], angle_min=-3.14, angle_increment=6.28 / n,
                           range_min=0.05, range_max=30.0, header=SimpleNamespace(frame_id="rp_s2e_lidar", stamp=SimpleNamespace(sec=5, nanosec=7)))
    b = RosBridge.__new__(RosBridge)
    b.latest, b.frames = {"s2e": scan}, {}

    def points(asked):
        raw = b.cloud_bin("s2e", asked)
        head = int.from_bytes(raw[:4], "little")
        return json.loads(raw[4:4 + head])["n"], (len(raw) - 4 - head) // 16

    assert points(5000) == (n, n) and points(60000) == (n, n)
    assert points(1500) == (n // 2, n // 2)                       # every second point: under the cap, still all the way round
    assert b.cloud_bin("velodyne", 1500) is None                  # nothing heard from that one


def test_the_stack_watch_names_the_busy_thread_and_where_it_is():
    """GET /api/debug/stacks (rd_manager/stacks.py): the thread that burns a core comes first, with the function it is in."""
    import threading
    import time
    from rd_manager import stacks
    stop = threading.Event()

    def burning_a_core():
        while not stop.is_set():
            sum(i * i for i in range(2000))

    def waiting_quietly():
        stop.wait(30)

    for f in (burning_a_core, waiting_quietly):
        threading.Thread(target=f, daemon=True, name=f.__name__).start()
    try:
        time.sleep(0.1)
        out = stacks.sample(seconds=1.0)
    finally:
        stop.set()
    by_name = {t["name"]: t for t in out["threads"]}
    busy, quiet = by_name["burning_a_core"], by_name["waiting_quietly"]
    assert out["samples"] > 20 and out["threads"][0]["name"] == "burning_a_core"
    assert busy["cpu_pct"] > 30 and quiet["cpu_pct"] < 5
    assert any("burning_a_core" in w["stack"] for w in busy["where"]) and "waiting_quietly" in quiet["where"][0]["stack"]
    assert abs(sum(w["share"] for w in quiet["where"]) - 1.0) < 0.05
