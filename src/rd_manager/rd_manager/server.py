"""The manager's HTTP side: FastAPI routes over the ROS bridge, the stores (maps, landmarks, routes, evals,
checkpoints, datasets) and supervisor. v1 webui/server.py + Scripts/route_editor.py in one process.

Pages:  /            the manager (tabs)        /live/        the route editor               /live/3d   the 3D view
        /backdoor/   dev tools: arm, hand, policy       /folks/       the people the robot knows
The LED matrix panels (WLED) are drawn on the robot in the 3D view: /api/panels and the /ws/panels pixel relay.
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from rd_nav.keepout import build_mask
from rd_nav import taught_view
from rd_nav.landmarks import LandmarkStore, slug, task_from_body
from rd_nav.maps_store import MapsStore, valid_name as valid_map_name
from rd_vla import checkpoints
from rd_vla.evals import EvalRegistry

from rd_bringup import config as rd_config

from . import annotations as ann_mod, datasets as ds_mod, exposure as exposure_mod, hand_api, models as models_mod, ops as ops_mod
from .capture import LANDMARK_CAMS, capture_landmark
from .grids import MapView
from .panels import PanelsRelay, panels_info, slash
from .routes import RouteRunner, check_route, load_route, route_map, save_route, valid_route_name
from .supervisor import Supervisor

STATIC = Path(__file__).resolve().parents[1] / "static"
if not STATIC.is_dir():
    try:
        from ament_index_python.packages import get_package_share_directory
        STATIC = Path(get_package_share_directory("rd_manager")) / "static"
    except Exception:  # noqa: BLE001
        pass
MIME = {".js": "application/javascript", ".css": "text/css", ".html": "text/html; charset=utf-8", ".png": "image/png",
        ".jpg": "image/jpeg", ".svg": "image/svg+xml", ".stl": "model/stl", ".dae": "model/vnd.collada+xml", ".json": "application/json",
        ".obj": "text/plain", ".mtl": "text/plain", ".glb": "model/gltf-binary", ".wasm": "application/wasm"}
MAPS_UNITS = {"slam": "rd_slam", "localization": "rd_nav", "navigation": "rd_nav"}


def _guard(name: str) -> str:
    if not name or "/" in name or "\\" in name or name.startswith(".") or name == "..":
        raise HTTPException(400, f"bad name {name!r}")
    return name


def _run(fn, *a, **k):
    try:
        return fn(*a, **k)
    except (ValueError, FileNotFoundError, FileExistsError, PermissionError, LookupError, RuntimeError) as e:
        raise HTTPException(400 if not isinstance(e, FileNotFoundError) else 404, str(e))


def build_app(ros: bool = True, sim: bool = False, data_dir: str = "/mnt/data", robot_url: str = "", supervisor_url: str = "",
              maps_dir=None, landmarks_dir=None, routes_dir=None, bridge=None, panels_url: str = "") -> FastAPI:
    app = FastAPI(title="Robot Disco")
    outputs = Path(data_dir) / "outputs"
    datasets_dir = outputs / "datasets"
    maps = MapsStore(maps_dir)
    landmarks = LandmarkStore(landmarks_dir)
    evals = EvalRegistry(outputs / "evals" if not os.environ.get("RD_EVALS_DIR") else None)
    routes_path = Path(routes_dir) if routes_dir else None
    if routes_path is None:
        try:
            from ament_index_python.packages import get_package_share_directory
            share_routes = Path(get_package_share_directory("rd_manager")) / "routes"
            probe = next(iter(share_routes.glob("*.yaml")), None)
            routes_path = probe.resolve().parent if probe and probe.is_symlink() else share_routes
        except Exception:  # noqa: BLE001
            routes_path = Path(__file__).resolve().parents[1] / "routes"
    routes_path.mkdir(parents=True, exist_ok=True)
    sv = Supervisor(supervisor_url) if supervisor_url else None
    mapview = MapView()
    state = {"mapping": False, "slam": {}, "map_source": "sim" if sim else "live", "maps_job": {"running": False, "log": [], "t": 0.0}, "sim": sim}
    active = maps.active_yaml()
    if active:
        mapview.load_file(active)
    if bridge is None and ros:
        from .ros_bridge import RosBridge
        bridge = RosBridge(log=print)
        bridge.start()
    B = bridge
    from .low_data import LowData, TELEMETRY_S, thin_scans
    low = LowData(Path(data_dir) / "low_data.json")      # the Backdoor's Low Data switch: less is sent (low_data.py)
    halt_hooks: list = []
    started_at = time.time()
    runner = RouteRunner(follow=lambda poses: B.follow_waypoints(poses) if B else (False, "no ROS"),
                         run_action=lambda act: _route_action(B, act), cancel=lambda: B and B.halt(),
                         prepare=lambda act: B and B.prepare_policy(str(act.spec.get("vla", ""))),
                         set_initial_pose=lambda x, y, yaw: B and B.publish_initialpose(x, y, yaw), log=print)
    app.state.bridge, app.state.maps, app.state.landmarks, app.state.runner, app.state.state = B, maps, landmarks, runner, state

    def resume_mapping():
        """A mapping session outlives a restart of the manager: slam_toolbox runs in its own unit. Whether one is on
        was only in this process's memory, so after a restart the live map stopped being shown and Save had no
        session to save. The unit's state and the request file say it."""
        try:
            if sv and sv.states({MAPS_UNITS["slam"]}).get(MAPS_UNITS["slam"]) == "RUNNING":
                req = maps.slam_request()
                if req:
                    state["mapping"] = True
                    state["slam"] = {"request": req, "started": time.time(), "seed": None, "resumed": True}
                    print(f"mapping session {req.get('name')!r} ({req.get('mode')}) is running: resumed")
        except Exception as e:  # noqa: BLE001  no supervisor: nothing to resume
            print(f"resume_mapping: {type(e).__name__}: {e}")
    threading.Thread(target=resume_mapping, daemon=True, name="resume-mapping").start()

    def ros_up() -> bool:
        return bool(B and B.up)

    def pose():
        return B.pose_fresh() if B else None

    def ros_status() -> str:
        return B.status if B else "no ROS bridge"

    def live_map_tick():
        if state["mapping"] and B and B.live_map.get("t", 0) > state["slam"].get("served_t", 0) and time.time() - state["slam"].get("served_t", 0) > 1.0:
            try:
                mapview.load_grid(B.live_map["msg"], f"slam:{(state['slam'].get('request') or {}).get('name') or 'new'} (live)")
                state["slam"]["served_t"] = time.time()
            except Exception as e:  # noqa: BLE001
                state["slam"]["live_error"] = f"{type(e).__name__}: {e}"

    # ------------------------------------------------------------------ pages and static
    @app.get("/", response_class=HTMLResponse)
    def index():
        # the script and the stylesheet carry their modification time: a browser holding last week's app.js against
        # today's page showed tabs that did nothing (2026-11-15)
        html = (STATIC / "index.html").read_text()
        for name in ("app.js", "style.css"):
            html = html.replace(f'"/{name}"', f'"/{name}?v={int((STATIC / name).stat().st_mtime)}"')
        return _stamp_static(html)                    # halt.js and touch.css: a stale stop script must not stay in a browser

    def _stamp_static(html: str) -> str:
        """Every script and stylesheet the page loads from /static, stamped with that file's modification time."""
        def stamp(m):
            f = STATIC / m.group(2)
            return f'{m.group(1)}/static/{m.group(2)}?v={int(f.stat().st_mtime)}"' if f.is_file() else m.group(0)
        return re.sub(r'((?:src|href)=")/static/([^"?]+\.(?:js|css))(?:\?v=[^"]*)?"', stamp, html)

    def _page(*parts: str) -> str:
        """A page from static/pages with every script and stylesheet it loads from /static stamped with that file's
        modification time, as the index is: with the fixed ?v=1 the arm page kept an old hand.js in the browser after
        the fingers were remapped (2026-11-20)."""
        return _stamp_static((STATIC / "pages").joinpath(*parts).read_text())

    @app.get("/live/", response_class=HTMLResponse)
    @app.get("/live", response_class=HTMLResponse)
    def live_page():
        return _page("live.html")

    @app.get("/live/3d", response_class=HTMLResponse)
    @app.get("/3d", response_class=HTMLResponse)
    def map3d_page():
        return _page("map3d.html")

    @app.get("/backdoor/", response_class=HTMLResponse)
    @app.get("/backdoor", response_class=HTMLResponse)
    @app.get("/arm/", response_class=HTMLResponse)          # its old address: bookmarks keep working
    def backdoor_page():
        return _page("backdoor.html")

    @app.get("/teleop/", response_class=HTMLResponse)
    def teleop_page_html():
        return _page("robot", "index.html")

    @app.get("/folks/", response_class=HTMLResponse)
    def folks_page():
        return (STATIC / "pages" / "folks.html").read_text()

    for name in ("app.js", "style.css", "favicon.svg"):
        app.add_api_route(f"/{name}", (lambda n: (lambda: FileResponse(STATIC / n, media_type=MIME[Path(n).suffix])))(name), methods=["GET"])
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

    @app.get("/mesh/{pkg}/{rel:path}")
    def mesh(pkg: str, rel: str):
        try:
            from ament_index_python.packages import get_package_share_directory
            base = Path(get_package_share_directory(pkg)).resolve()
        except Exception:  # noqa: BLE001
            raise HTTPException(404, "no such package")
        p = Path(os.path.normpath(str(base / rel)))
        if not str(p).startswith(str(base) + os.sep) or not p.is_file():
            raise HTTPException(404, "no such mesh")
        return FileResponse(p, media_type=MIME.get(p.suffix.lower(), "application/octet-stream"), headers={"Cache-Control": "max-age=86400"})

    @app.get("/healthz")
    def healthz():
        return {"ok": True, "ros": ros_up(), "sim": sim, "pose": pose() is not None, "nav2": bool(B and B.nav2_active)}

    # ------------------------------------------------------------------ the map and the live state (the pages)
    @app.get("/map.png")
    def map_png():
        live_map_tick()
        return Response(mapview.png, media_type="image/png")

    @app.get("/api/map")
    def api_map():
        live_map_tick()
        return mapview.meta or {"error": "no map"}

    @app.get("/api/pose")
    def api_pose():
        live_map_tick()      # a page that only polls the state still gets the map slam is drawing (its map_rev moves)
        return {"pose": pose(), "ros": ros_status(), "sim": sim, "halted": False, "ros_up": ros_up(), "map_rev": mapview.rev, "mapping": state["mapping"]}

    @app.get("/api/scans")
    def api_scans(layers: str = ""):
        if not B:
            return {"scans": {}, "topics": {}, "ros": ros_status(), "obstacles": []}
        from .ros_bridge import CLOUD_TOPICS, SCAN_TOPICS
        now = time.time()
        names = [n for n in layers.split(",") if n]
        B.want = {"names": names or list(SCAN_TOPICS) + list(CLOUD_TOPICS), "t": now}
        B.touch(*B.want["names"])
        return {"scans": {k: v for k, v in B.scans.items() if now - v["t"] < 3.0 and (not names or k in names)},
                "topics": {**SCAN_TOPICS, **CLOUD_TOPICS}, "ros": ros_status(), "obstacles": []}

    @app.get("/api/costmap")
    def api_costmap(name: str = "global", color: Optional[str] = None):
        if B:
            B.touch("costmap:" + name)         # subscribed on the first ask; the latched grid arrives for the next
        if not B or name not in B.costmaps:
            return {"error": "no costmap received yet (is navigation running?)"}
        from .ros_bridge import COSTMAP_TOPICS
        return mapview.costmap_png(name, B.costmaps[name], B.frame_tf, COSTMAP_TOPICS.get(name, ""), color)[1]

    @app.get("/costmap/{name}.png")
    def costmap_png(name: str, color: Optional[str] = None):
        if B:
            B.touch("costmap:" + name)
        if not B or name not in B.costmaps:
            raise HTTPException(404, "no costmap")
        from .ros_bridge import COSTMAP_TOPICS
        return Response(mapview.costmap_png(name, B.costmaps[name], B.frame_tf, COSTMAP_TOPICS.get(name, ""), color)[0], media_type="image/png")

    @app.get("/api/urdf")
    def api_urdf():
        if not B or not B.urdf:
            return JSONResponse({"error": "no /robot_description received yet (is the base launch running?)"}, 503)
        return Response(B.urdf, media_type="application/xml", headers={"Cache-Control": "max-age=60"})

    @app.get("/api/tf")
    def api_tf():
        if not B:
            return {"frames": {}, "joints": {}, "t": time.time(), "ros": ros_status(), "ros_up": False, "low_data": low.on}
        B.touch("joints")
        live_map_tick()
        return {"frames": B.frames, "joints": B.joints, "t": time.time(), "ros": ros_status(), "published": B.published, "sim": sim,
                "halted": False, "tf_debug": B.tf_debug, "map_rev": mapview.rev, "mapping": state["mapping"], "low_data": low.on}

    @app.get("/api/nav")
    def api_nav(particles: str = ""):
        if not B:
            return {}
        nav = dict(B.nav)
        nav["nav2_active"] = B.nav2_active
        nav["goal_active"] = B._nav_handle is not None
        nav["goal_state"] = B.nav_goal
        nav["route"] = runner.state
        nav["policy"] = B.policy_feedback
        nav["arm_guard"] = B.arm_guard_state()
        if particles:
            B.want3d["particles"] = time.time()
            B.touch("particles")
            nav["particles"] = B.particles
        return nav

    @app.get("/api/cloud.bin")
    def api_cloud(name: str = "velodyne", max: int = 60000):
        if B:
            B.touch(name)
        b = B.cloud_bin(name, low.cloud_points(max)) if B else None
        if not b:
            raise HTTPException(404, f"no {name} data yet")
        return Response(b, media_type="application/octet-stream")

    def tag_file() -> Path:
        """The taught tags' file: the one the tag corrector reads (RD_TAG_POSES_FILE on the robot; rd_nav's own in the rig)."""
        env = os.environ.get("RD_TAG_POSES_FILE")
        if env:
            return Path(env)
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("rd_nav")) / "config" / "tag_poses.yaml"

    @app.get("/api/apriltags")
    def api_apriltags():
        """The AprilTag anchors: each taught tag's place in the map, which way its face points, and whether a camera
        sees it now. `in_view` also lists tags in view that are not taught, each with the `share` of the last seconds'
        frames it was found in (a tag found only now and then is one Teach refuses)."""
        from rd_nav.tag_corrector import face_square, load_tag_poses, mat_to_quat, mat_to_xy_yaw
        try:
            path = tag_file()
        except Exception:  # noqa: BLE001
            return {"tags": {}, "taught": {}, "in_view": {}}
        now = time.time()
        seen = {str(k): {"age_s": round(now - v["t"], 1), "range_m": v["range_m"], "share": v.get("share")} for k, v in (getattr(B, "tags_seen", {}) if B else {}).items() if now - v["t"] < 3.0}
        tags, taught = {}, {}
        for tid, M in load_tag_poses(str(path)).items():
            x, y, yaw = mat_to_xy_yaw(M)
            # the 3D page's form: [x, y, z, qx, qy, qz, qw] in the map. (It asked for `taught` from the start and this
            # endpoint only ever gave `tags`: no tag was ever drawn on the map.)
            taught[str(tid)] = [round(float(M[i, 3]), 4) for i in range(3)] + [round(float(q), 5) for q in mat_to_quat(M[:3, :3])]
            on, off = face_square(M)        # square on a wall whichever edge is up; flat on a ceiling or the floor
            tags[str(tid)] = {"x": round(x, 3), "y": round(y, 3), "z": round(float(M[2, 3]), 3), "yaw": round(yaw, 3),
                              "on": on, "off_square_deg": round(off, 1), "seen": str(tid) in seen}
        return {"tags": tags, "taught": taught, "in_view": seen, "file": str(path)}

    @app.post("/api/apriltags/teach")
    def api_apriltags_teach():
        """Teach every tag in view from where the robot is now (the tag corrector's ~/teach_landmarks)."""
        if not B:
            raise HTTPException(503, "no ROS")
        from std_srvs.srv import Trigger
        cl = B.node.create_client(Trigger, "/tag_corrector/teach_landmarks", callback_group=B.cb)
        try:
            if not cl.wait_for_service(timeout_sec=2.0):
                raise HTTPException(503, "the tag corrector is not running (navigation)")
            r = cl.call(Trigger.Request())
        finally:
            B.node.destroy_client(cl)
        if not r.success:
            raise HTTPException(409, r.message)
        return {"ok": True, "message": r.message, **api_apriltags()}

    @app.delete("/api/apriltags/{tid}")
    def api_apriltags_delete(tid: int):
        """Forget a taught tag (it is being moved). The corrector takes the file up again by itself."""
        from rd_nav.tag_corrector import load_tag_poses, save_tag_poses
        path = tag_file()
        poses = load_tag_poses(str(path))
        if int(tid) not in poses:
            raise HTTPException(404, f"tag {tid} is not taught")
        import shutil
        shutil.copy2(path, str(path) + ".bak")
        del poses[int(tid)]
        save_tag_poses(str(path), poses)
        return {"ok": True, "deleted": int(tid), **api_apriltags()}

    @app.get("/api/obstacles")
    def api_obstacles():
        return {"obstacles": [], "sim": sim}

    # ------------------------------------------------------------------ low-data mode (low_data.py)
    @app.get("/api/debug/stacks")
    def api_debug_stacks(seconds: float = 5.0):
        """What every thread of the console is doing, watched for a few seconds (rd_manager/stacks.py): each one's share
        of a core and the lines it was on most. For finding what the console spends the Orin's time on."""
        from rd_manager import stacks
        before = dict(getattr(B, "heard", None) or {})
        out = stacks.sample(seconds)
        after = dict(getattr(B, "heard", None) or {})
        rates = {t: round((n - before.get(t, 0)) / out["seconds"], 1) for t, n in after.items()}
        out["messages_per_s"] = dict(sorted(((t, r) for t, r in rates.items() if r > 0), key=lambda kv: -kv[1]))   # ROS topics the console hears
        return out

    @app.get("/api/low_data")
    def api_low_data():
        """The Backdoor's Low Data switch and what it changes: {on, camera: {fps, width, quality}, cloud_points,
        panels_fps, page_ms: {poll: {usual, low}}}. The Live page reads page_ms for how often to ask."""
        return low.describe()

    @app.post("/api/low_data")
    def api_low_data_set(body: dict = Body(...)):
        """{on}: less is sent from now on, open camera streams included. Kept across restarts."""
        if not isinstance(body.get("on"), bool):
            raise HTTPException(400, "on: true or false")
        low.set(body["on"])
        return low.describe()

    # ------------------------------------------------------------------ cameras
    @app.get("/api/cameras")
    def api_cameras():
        from .ros_bridge import CAMERA_LABELS, CAMERA_TOPICS
        out = []
        for n, t in CAMERA_TOPICS.items():
            out.append({"name": n, "label": CAMERA_LABELS[n], "topic": t, "url": f"/cam/{n}.mjpg", "snapshot": f"/cam/{n}.jpg",
                        "alive": B.cam_alive(n) if B else False})
        return {"cameras": out}

    @app.get("/cam/{name}.jpg")
    def cam_jpg(name: str):
        if not B:
            raise HTTPException(404, "no ROS")
        B.want_cam(name)
        e = B.jpeg.get(name)
        if not e or not e["data"]:
            raise HTTPException(404, "no frame yet")
        return Response(e["data"], media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/cam/{name}.mjpg")
    def cam_mjpg(name: str, fps: float = 10.0):
        if not B:
            raise HTTPException(404, "no ROS")

        def gen():
            last = 0.0
            deadline = time.time() + 3600
            while time.time() < deadline:
                B.want_cam(name)
                e = B.jpeg.get(name)
                if e and e["data"] and e["t"] != last:
                    last = e["t"]
                    data = low.frame(name, e)          # low-data mode: a small copy; the bridge's own picture stays
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
                time.sleep(low.period(fps))            # read every time round: the switch takes on an open stream
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/face.jpg")
    def face_jpg():
        return cam_jpg("face")

    # ------------------------------------------------------------------ doing things
    @app.get("/api/debug/threads")
    def api_debug_threads(frames: int = 6):
        """Which of the manager's threads is using the processor: [{name, cpu_s (since it started), stack (innermost
        last)}], the busiest first. Ask twice a few seconds apart and compare cpu_s."""
        import sys
        import traceback
        ticks = os.sysconf("SC_CLK_TCK")
        stacks = sys._current_frames()
        out = []
        for th in threading.enumerate():
            try:
                f = open(f"/proc/self/task/{th.native_id}/stat").read().rsplit(")", 1)[1].split()
                cpu = (int(f[11]) + int(f[12])) / ticks
            except (OSError, IndexError, ValueError):
                cpu = None
            fr = stacks.get(th.ident)
            stack = [f"{Path(s.filename).name}:{s.lineno} {s.name}" for s in traceback.extract_stack(fr)[-max(1, min(30, frames)):]] if fr else []
            out.append({"name": th.name, "native_id": th.native_id, "cpu_s": cpu, "stack": stack})
        return {"threads": sorted(out, key=lambda t: -(t["cpu_s"] or 0.0)), "uptime_s": round(time.time() - started_at, 1)}

    @app.post("/api/halt")
    def api_halt(body: dict = Body(default={})):
        did = B.halt() if B else ["no ROS bridge"]
        if not B and robot_url:                       # the GPU box's console: its HALT is the robot's
            try:
                import urllib.request
                req = urllib.request.Request(robot_url.rstrip("/") + "/api/halt", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=2.0) as r:
                    did = ["on the robot: " + " · ".join(json.loads(r.read()).get("did") or ["sent"])]
            except Exception as e:  # noqa: BLE001
                return {"ok": False, "did": [], "error": f"no ROS bridge here and the robot's console did not answer: {str(e)[:100]}", "sim": sim}
        if runner.busy:
            did.append(runner.stop())
        for hook in halt_hooks:                       # the panels' stop sign
            hook()
        return {"ok": True, "did": did, "sim": sim}

    @app.post("/api/drive")
    def api_drive(body: dict = Body(...)):
        if not ros_up():
            raise HTTPException(503, "the ROS bridge is not up")
        try:
            vx, wz = float(body.get("vx", 0.0)), float(body.get("wz", 0.0))
        except (TypeError, ValueError):
            raise HTTPException(400, "vx and wz must be numbers")
        return _run(B.set_drive, vx, wz, bool(body.get("turbo")), bool(body.get("stop")))

    @app.post("/api/publish")
    def api_publish(body: dict = Body(...)):
        kind = body.get("type")
        if kind not in ("goal", "initialpose"):
            raise HTTPException(400, "type must be goal|initialpose")
        if not ros_up():
            raise HTTPException(503, "the ROS bridge is not up")
        x, y, yaw = float(body["x"]), float(body["y"]), float(body.get("yaw", 0.0))
        if kind == "goal":
            try:
                return {"ok": True, "queued": B.publish_goal(x, y, yaw)}
            except RuntimeError as e:      # the arm is outside the footprint and could not be stowed
                raise HTTPException(409, str(e))
        return {"ok": True, "queued": B.publish_initialpose(x, y, yaw)}

    @app.post("/api/say")
    def api_say(body: dict = Body(...)):
        text = str(body.get("text", "")).strip()
        if not text:
            raise HTTPException(400, "text")
        return B.say(text, wait=bool(body.get("wait"))) if B else {"ok": False, "message": "no ROS"}

    @app.post("/api/voice/text")
    def api_voice_text(body: dict = Body(...)):
        """The Live tab's text box: typed text goes to the voice assistant as if Whisper had heard it."""
        text = str(body.get("text", "")).strip()
        if not text:
            raise HTTPException(400, "text")
        if not ros_up():
            raise HTTPException(503, "the ROS bridge is not up")
        return B.voice_text(text)

    @app.get("/api/voice")
    def api_voice():
        """What the voice assistant last heard / took as the command / answered (each with a server timestamp
        <key>_t), its state, and listeners = whether it is subscribed to the text box's topic."""
        return {**B.voice, "listeners": B.voice_text_pub.get_subscription_count(), "mic_muted": bool(getattr(B, "mic_muted", False))} if B else {}

    @app.post("/api/voice/mic")
    def api_voice_mic(body: dict = Body(...)):
        """Mute or unmute the voice assistant's microphone ({muted: bool}; rd_voice's /voice/mute)."""
        if not B:
            raise HTTPException(503, "no ROS")
        from std_srvs.srv import SetBool
        cl = B.node.create_client(SetBool, "/voice/mute", callback_group=B.cb)
        try:
            if not cl.wait_for_service(timeout_sec=2.0):
                raise HTTPException(503, "the voice assistant is not running")
            cl.call(SetBool.Request(data=bool(body.get("muted"))))
            B.mic_muted = bool(body.get("muted"))
        finally:
            B.node.destroy_client(cl)
        return {"ok": True, "mic_muted": B.mic_muted}

    # ------------------------------------------------------------------ the arm, the hand, policies
    @app.get("/api/arm")
    def api_arm():
        out = {"ros": ros_up(), "stream": B.stream_state if B else "", "hand": B.hand_state if B else [], "joints": {}, "policy": B.policy_feedback if B else {},
               "status": B.arm_status if B else {}, "speaking": B.speaking if B else False}
        if B:
            B.touch("joints")
            for _ in range(8):                 # the first ask subscribes: give the 100 Hz states a moment
                if any(k.startswith("ur_") for k in B.joints):
                    break
                time.sleep(0.05)
            out["joints"] = {k: v for k, v in B.joints.items() if k.startswith("ur_")}
        return out

    @app.post("/api/arm/power")
    def api_arm_power(body: dict = Body(...)):
        if not B:
            raise HTTPException(503, "no ROS")
        return B.arm_power(int(body.get("command", 0)), float(body.get("timeout_s", 60.0)))

    @app.post("/api/arm/home")
    def api_arm_home():
        if not B:
            return {"success": False, "message": "no ROS"}
        note = B.end_freedrive()           # the button is a word to move the arm
        r = B.call_trigger(B.home_client, timeout=3.0)
        return {**r, "message": f"{note}; {r.get('message', '')}" if note else r.get("message", "")}

    @app.get("/api/arm/guard")
    def api_arm_guard():
        """Whether the arm is over the footprint and the base may drive (rd_base/arm_guard.py)."""
        return B.arm_guard_state() if B else {"running": False, "locked": False}

    # ---- the header's health indicator and its checklist (rd_manager/health.py): one poll for the page, built from
    # what the manager already knows. The two parts that cost a call (supervisor, the hand's probe) are asked at
    # most every few seconds, however many consoles are open.
    health_cache = {"sv": (0.0, None), "hand": (0.0, None), "robot": (0.0, None), "asked": 0.0}

    def _health_part(fn):
        try:
            return fn()
        except Exception:  # noqa: BLE001  a part that cannot be asked is left out of the list
            return None

    def _health_cached(key: str, fn, every: float):
        t, val = health_cache[key]
        if time.time() - t > every:
            val = _health_part(fn)
            health_cache[key] = (time.time(), val)
        return val

    @app.get("/api/health")
    def api_health():
        """{level: ok | warn | bad | off, headline, problems, items: [{key, name, level, text, detail, actions}], guard}:
        the robot's state in plain words, for the header's indicator. `guard` is the arm guard as /api/arm/guard gives it."""
        from .health import summarize
        if not B and robot_url:                        # the GPU box's console: the robot's health is the robot's to say
            def ask():
                import urllib.request
                with urllib.request.urlopen(robot_url.rstrip("/") + "/api/health", timeout=2.5) as r:
                    return json.loads(r.read())
            got = _health_cached("robot", ask, 3.0)
            if got and "items" in got:
                return {**got, "via": "robot"}
            from .health import _item
            return {"level": "bad", "headline": "Robot not answering", "problems": 1, "ros": False, "guard": {"running": False, "locked": False}, "via": "robot",
                    "items": [_item("robot", "Robot", "bad", "The robot's console does not answer: the robot is off, or off this network.", robot_url)]}
        guard = _health_part(B.arm_guard_state) if B else None
        arm_status = None
        if B:
            health_cache["asked"] = health_cache["asked"] or time.time()
            arm_status_refresh(8.0)
            # nothing heard yet: a stand-in dated from the first ask, so "no answer" is said once it has gone on too long
            st = B.arm_status or {"pending": True, "message": "no answer from /arm/power", "t": health_cache["asked"]}
            arm_status = {**st, "age": time.time() - float(st.get("t") or 0.0)}
        out = summarize(
            arm_status=arm_status, joints=bool(B and any(k.startswith("ur_") for k in B.joints)), guard=guard,
            hand=_health_cached("hand", api_hand, 8.0) if B else None,
            battery=_health_part(api_battery) if B else None,
            cameras=_health_part(lambda: api_cameras()["cameras"]) if B else None,
            has_pose=(pose() is not None) if B else None, mapping=bool(state["mapping"]),
            services=_health_cached("sv", sv.services, 5.0) if sv else None,
            gps=_health_part(api_gps) if B else None,
            lidars=_health_part(B.lidar_state) if B else None)
        return {**out, "guard": guard or {"running": False, "locked": False}, "ros": ros_up()}

    @app.post("/api/arm/stow")
    def api_arm_stow():
        """The arm to its travel pose, over the footprint: what a drive needs."""
        if not B:
            raise HTTPException(503, "no ROS")
        note = B.end_freedrive()           # the button is a word to move the arm
        r = _run(B.stow_arm)
        return {**r, "message": f"{note}; {r.get('message', '')}" if note else r.get("message", "")}

    @app.post("/api/arm/drive_override")
    def api_arm_drive_override(body: dict = Body(default={})):
        """{on: bool}: let the base drive with the arm outside the footprint for ten minutes, or end that."""
        if not B:
            raise HTTPException(503, "no ROS")
        return _run(B.drive_override, bool(body.get("on", True)))

    @app.get("/api/nav/door_pass")
    def api_door_pass():
        """Whether doorways on a route are taken by the door pass (rd_nav/door_pass.py)."""
        return _run(B.door_pass) if B else {"running": False, "on": False}

    @app.post("/api/nav/door_pass")
    def api_door_pass_set(body: dict = Body(...)):
        """{on: bool}: switch the door pass for this session (robot.yaml base.door_pass is what a restart comes up with)."""
        if not B:
            raise HTTPException(503, "no ROS")
        return _run(B.door_pass, bool(body.get("on")))

    # ---- the door pass's settings (rd_nav/door_config.py): kept in a file on the robot's data disk, which the
    #      navigation reads when it starts, and set on the running landmark server too, so a save is in use at the
    #      next door without a restart.
    def _door_live():
        try:
            return B.door_settings() if B else None
        except Exception:  # noqa: BLE001 - the landmark server is going down or coming up
            return None

    @app.get("/api/nav/door")
    def api_door():
        """{settings: what there is to set, saved: the file's values, live: the running navigation's (null = not
        running), restart: the navigation restart's progress}."""
        from rd_nav import door_config
        return {"settings": door_config.describe(), "saved": door_config.load(), "live": _door_live(), "restart": nav_restart}

    @app.post("/api/nav/door")
    def api_door_save(body: dict = Body(...)):
        """{values: {door_pass, door_max_opening, door_run_up, door_speed, door_timeout_sec}} (any of them): checked,
        saved, and set on the running navigation."""
        from rd_nav import door_config
        values = body.get("values")
        if not isinstance(values, dict) or not values:
            raise HTTPException(400, "values: the settings to save")
        try:
            saved = door_config.save(values)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except OSError as e:
            raise HTTPException(500, f"the settings file could not be written: {e}")
        live, note = None, "saved; the navigation is not running: in use when it starts"
        if B:
            try:
                live = B.door_settings(saved)
                if live is not None:
                    note = "saved, and in use from the next door"
            except Exception as e:  # noqa: BLE001
                note = f"saved, but not set on the running navigation ({e}): in use after a restart of the service"
        return {"ok": True, "saved": saved, "live": live, "message": note}

    nav_restart = {"running": False, "log": [], "t": 0.0, "ok": None}

    @app.post("/api/nav/restart")
    def api_nav_restart():
        """Restart the navigation unit and put the robot back on the map (rd_manager/nav_restart.py). Runs on its
        own: GET /api/nav/door shows how far it is."""
        from .nav_restart import restart_navigation
        if not sv or not B:
            raise HTTPException(503, "no supervisor" if not sv else "no ROS")
        if nav_restart["running"] or sv.job["running"]:
            raise HTTPException(409, "a restart is already running")

        def job():
            try:
                nav_restart["ok"] = restart_navigation(sv, B, nav_restart["log"].append)
            except Exception as e:  # noqa: BLE001
                nav_restart["log"].append(f"failed: {type(e).__name__}: {e}")
                nav_restart["ok"] = False
            finally:
                nav_restart["running"] = False

        nav_restart.update(running=True, log=[], t=time.time(), ok=None)
        threading.Thread(target=job, daemon=True).start()
        return {"ok": True, "started": True}

    @app.get("/api/odom_check")
    def api_odom_check():
        """The odometry check (rd_base/odom_check.py): its phase, what it measured, what it proposes, what the wheels use."""
        return B.odom_check_state() if B else {"running": False, "lines": ["no ROS"]}

    @app.post("/api/odom_check")
    def api_odom_check_cmd(body: dict = Body(...)):
        """{cmd: straight | spin | taped | apply | reset | stop, ...}: a measured move of the base, or what to do with its result."""
        if not B:
            raise HTTPException(503, "no ROS")
        return _run(B.odom_check_cmd, body)

    @app.post("/api/arm/stream")
    def api_arm_stream(body: dict = Body(...)):
        return B.set_stream(bool(body.get("on"))) if B else {"success": False, "message": "no ROS"}

    @app.get("/api/teleop")
    def api_teleop():
        """The SpaceMouse teleop and its recorder: device, enabled, recording, frames, dataset, task, the last message."""
        return B.teleop_state() if B else {"running": False, "error": "no ROS"}

    @app.get("/api/deck")
    def api_deck():
        """The Stream Deck, for the Backdoor's section: plugged in or not, its switch, which set of keys is up (off |
        remote | rating | teleop) and what each of the 15 keys shows now, row by row from the top left: {text, bg, fg}.
        The teleop node draws the keys (rd_vla/deck.py) and works them out with no deck plugged in too."""
        t = B.teleop_state() if B else {"running": False}
        return {"running": bool(t.get("running")), "known": "deck_on" in t, "configured": t.get("deck_on") is not None,
                "connected": bool(t.get("deck")), "on": t.get("deck_on"), "layout": t.get("deck_layout") or "",
                "keys": t.get("deck_keys") or [], "policy_running": bool(t.get("policy_running"))}

    @app.post("/api/deck")
    def api_deck_set(body: dict = Body(...)):
        """{on}: the whole deck on or off. Off, every key is dark and does nothing (HALT too). Kept across restarts."""
        if not B:
            raise HTTPException(503, "no ROS")
        t = B.teleop_state()
        if not t.get("running"):
            raise HTTPException(409, "the teleop is not running, and it is what drives the deck (Services tab: rd_vla)")
        if t.get("deck_on") is None:
            raise HTTPException(409, "the teleop has to be restarted once before this switch works (Services tab: rd_vla)" if "deck_on" not in t
                                else "this teleop runs without a Stream Deck")
        if "on" not in body:
            raise HTTPException(400, "on: true or false")
        B.teleop_cmd("deck", {"on": bool(body["on"])})
        return {"ok": True, "on": bool(body["on"])}

    @app.get("/api/teleop/config")
    def api_teleop_config():
        """What v1's robot page asks first: the mode, its API level, where the camera streams are."""
        return {"mode": "teleop", "api": 2, "title": rd_config.get("robot.host", "robot"), "cams": {n: f"/cam/{n}.mjpg" for n in ("scene", "side", "wrist")}}

    teleop_page = {"exposure": {}, "exposure_t": 0.0, "status_t": 0.0, "status_busy": False}

    def arm_status_refresh(every: float) -> None:
        """Ask the arm's dashboard for its state (B.arm_status), off this thread, at most every `every` seconds. The
        teleop page asks while it is open and the header's health indicator asks otherwise: with neither the last
        answer would stand for ever."""
        now = time.time()
        if not B or now - teleop_page["status_t"] <= every or teleop_page["status_busy"]:
            return
        teleop_page["status_t"], teleop_page["status_busy"] = now, True

        def poll():
            try:
                B.arm_power(0, 5.0)
            except Exception:  # noqa: BLE001
                pass
            teleop_page["status_busy"] = False
        threading.Thread(target=poll, daemon=True).start()

    def _teleop_last(t: dict) -> dict:
        """The last saved episode with its rating and notes from the dataset's annotations sidecar."""
        last = dict(t.get("last") or {})
        if last.get("ep") is not None and last.get("dataset"):
            a = ann_mod.load(str(datasets_dir / last["dataset"])).get(str(last["ep"]), {})
            last.update({k: a[k] for k in ("rating", "notes") if k in a})
        return last

    def teleop_page_state() -> dict:
        """The state v1's robot page renders, composed from the teleop node, the arm, the hand and the cameras."""
        t = B.teleop_state() if B else {"running": False}
        now = time.time()
        arm_status_refresh(3.0)
        if now - teleop_page["exposure_t"] > 2.0:
            teleop_page["exposure_t"] = now
            try:
                teleop_page["exposure"] = exposure_mod.state(rd_config.get("sensors.usb_cameras", {}) or {})
            except Exception:  # noqa: BLE001  no v4l2-ctl, no cameras: the card stays empty
                teleop_page["exposure"] = {}
        arm = (B.arm_status if B else {}) or {}
        fresh = bool(arm) and now - arm.get("t", 0) < 15.0
        safety, mode = str(arm.get("safety_status", "")), str(arm.get("robot_mode", ""))
        fault = None if not fresh or safety in ("", "NORMAL", "REDUCED") else f"{safety} ({mode}): {arm.get('message', '')}".strip()
        pose = t.get("pose") or []
        ex = teleop_page["exposure"].get("cameras", {})
        cams = rd_config.get("sensors.usb_cameras", {}) or {}
        hand = (B.hand_state if B else []) or []
        stream = (B.stream_state if B else "") or ""
        return {
            "mode": "teleop", "running": bool(t.get("running")), "device": bool(t.get("device")), "enabled": bool(t.get("enabled")),
            "input": "freedrive" if t.get("freedrive") else "spacemouse" if t.get("device") else "no spacemouse", "task": t.get("task", ""),
            "recording": bool(t.get("recording")), "frames": t.get("frames", 0), "episodes": t.get("episodes", 0),
            "grasps": t.get("grasps", 1), "regrasp_open": bool(t.get("regrasp_open")), "rec_s": t.get("rec_s", 0.0),
            "save_in_flight": bool(t.get("saving")),
            "dataset": {"name": t.get("dataset", ""), "root": str(datasets_dir / t.get("dataset", "")), "storage": t.get("backend") or ""},
            "ur": {"connected": fresh and mode == "RUNNING", "ready": fresh and bool(arm.get("program_running")), "pose": pose,
                   "reach": round(math.hypot(pose[0], pose[1]), 3) if len(pose) >= 2 else None, "base_deg": None,
                   "fault": fault, "freedrive": bool(t.get("freedrive")), "homing": False, "mode": mode or None},
            "hand": {"ok": bool(hand) or None, "grasp": t.get("grasp")},
            "tick": {"hz": t.get("tick_hz", 0.0), "ms": 0.0},
            "servo": {"short": "stream " + (stream.split() or ["off"])[0], "on": stream.startswith("on"), "slow": False, "detail": stream},
            "exposure": {"values": {n: c["exposure"] for n, c in ex.items() if c.get("exposure") is not None},
                         "locked": bool(teleop_page["exposure"].get("locked")), "phase": False,
                         "medians": {n: m[0] for n, m in (B.cam_median if B else {}).items() if now - m[1] < 5.0}},
            "crop": {n: v for n, v in rd_config.camera_squares().items() if v is not None},
            "crop_locked": bool(t.get("recording") or t.get("saving") or t.get("episodes", 0) > 0),
            "deck": bool(t.get("deck")), "last": _teleop_last(t), "status": t.get("message", ""), "calib": t.get("calib", ""), "after_save": t.get("after_save", "stay_same"), "operator": t.get("operator", ""),
            "ask_after": after_run.enabled,
        }

    def meter_exposure(cams_cfg: dict, cam: str | None = None) -> dict:
        import cv2
        import numpy as np
        from rd_vla import exposure as meter
        names = [c for c in ("scene", "wrist", "side") if cam in (None, c)]
        devs = meter.devices(cams_cfg, names)

        def frame(c):
            B.want_cam(c)
            e = B.jpeg.get(c)
            if not e or not e.get("data"):
                return None
            img = cv2.imdecode(np.frombuffer(e["data"], np.uint8), cv2.IMREAD_COLOR)
            return (time.monotonic() - (time.time() - e["t"]), img) if img is not None else None
        for c in devs:
            B.want_cam(c)
        time.sleep(0.5)
        return meter.auto_expose(list(devs), frame, meter.v4l2_setter(devs))

    # Every node's own settings, for the Backdoor's Settings section (param_settings.py): asked of the nodes, set on
    # them, and kept in <data>/settings/params.yaml, which every node is handed at its start (rd_bringup/kept_params.py)
    from .param_settings import RobotFile, Settings
    settings = Settings(node_names=lambda: B.param_node_names() if B else [],
                        read=lambda node: B.param_read(node) if B else (_ for _ in ()).throw(LookupError("no ROS")),
                        write=lambda node, name, kind, value: B.param_write(node, name, kind, value) if B else (False, "no ROS"),
                        robot=RobotFile())          # the kept files are where rd_bringup says: the one place the nodes look too

    def _settings(fn, *a):
        try:
            return fn(*a)
        except LookupError as e:
            raise HTTPException(404, str(e) or "not found")
        except PermissionError as e:
            raise HTTPException(403, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except OSError as e:
            raise HTTPException(500, f"it could not be kept: {e}")

    @app.get("/api/settings")
    def api_settings():
        """The nodes with settings, under their headings, and how many values are kept: param_settings.Settings.overview."""
        return {**settings.overview(), "ros": bool(B)}       # no ROS (the GPU box): only this machine's robot.yaml is there

    @app.get("/api/settings/node")
    def api_settings_node(node: str):
        """One node's settings as the node itself gives them (?node=/controller_server)."""
        return _settings(settings.node, node)

    @app.get("/api/settings/changed")
    def api_settings_changed():
        """Every kept value: what differs from the repository's own."""
        return {"changed": settings.changed()}

    @app.post("/api/settings/set")
    def api_settings_set(body: dict = Body(...)):
        """{node, name, value}: set it on the running node and keep it for every start after."""
        if not isinstance(body.get("node"), str) or not isinstance(body.get("name"), str) or "value" not in body:
            raise HTTPException(400, "node, name, value")
        return _settings(settings.set, body["node"], body["name"], body["value"])

    @app.post("/api/settings/reset")
    def api_settings_reset(body: dict = Body(...)):
        """{node, name}: no longer kept; the repository's own value is back at the service's next start."""
        if not isinstance(body.get("node"), str) or not isinstance(body.get("name"), str):
            raise HTTPException(400, "node, name")
        return _settings(settings.reset, body["node"], body["name"])

    # "How did that go?" after a policy run or a recorded take (after_run.py): the switch is the VLA Teleop page's chip
    from .after_run import AfterRun
    after_run = AfterRun(Path(data_dir) / "ask_after_run.json", evals,
                         send=lambda m: B.debrief_send(m) if B else None,
                         to_take=lambda name, args: B.teleop_cmd(name, args) if B else None,
                         note=lambda line: B.teleop_note(time.strftime("%H:%M:%S ") + line) if B else None)
    if B:
        B.after_run = after_run

        def after_run_loop():
            while True:
                time.sleep(1.0)
                try:
                    after_run.tick(B.teleop_state(), bool(getattr(B, "mic_muted", False)))
                except Exception as e:  # noqa: BLE001  never this thread's last turn
                    print(f"after_run: {type(e).__name__}: {e}", flush=True)
        threading.Thread(target=after_run_loop, daemon=True, name="after-run").start()

    @app.get("/api/after_run")
    def api_after_run():
        """{enabled, asking: {about, label} while a question is open, last: how the last one ended}."""
        return after_run.state()

    @app.post("/api/after_run")
    def api_after_run_set(body: dict = Body(...)):
        """{enabled}: ask by voice how each policy run and each recorded take went. Kept across restarts."""
        on = body.get("enabled")
        if not isinstance(on, bool):
            raise HTTPException(400, "enabled: true or false")
        try:
            after_run.set_enabled(on)
        except OSError as e:
            raise HTTPException(500, f"it could not be kept: {e}")
        if B:
            B.teleop_note(time.strftime("%H:%M:%S ") + ("after a run or a take the robot asks how it went" if on else "the robot no longer asks how a run or a take went"))
        return after_run.state()

    @app.post("/api/teleop/cmd")
    def api_teleop_cmd(body: dict = Body(...)):
        """A command from the teleop page: most go to the teleop node's own loop (/teleop/cmd); the cameras' exposure,
        the last episode's rating and notes, and the arm's recovery are done here."""
        if not B:
            raise HTTPException(503, "no ROS")
        name, a = str(body.get("name", "")), body.get("args") or {}
        if name == "expo":
            try:
                cams_cfg = rd_config.get("sensors.usb_cameras", {}) or {}
                if str(a.get("action", "")) == "auto":
                    # Auto = meter and lock (v1's launch-time exposure, rd_vla.exposure): the search for the exposure
                    # whose frame median is nearest 120. The driver's own auto cannot be locked: its value does not read back.
                    metered = meter_exposure(cams_cfg, a.get("cam"))
                    B.teleop_note(time.strftime("%H:%M:%S ") + "exposure metered: "
                                  + (", ".join(f"{n} {v['exposure']} (median {v['median']:.0f})" for n, v in metered.items()) or "no camera answered"))
                    teleop_page["exposure"] = exposure_mod.state(cams_cfg)
                else:
                    teleop_page["exposure"] = exposure_mod.adjust(cams_cfg, str(a.get("action", "")), a.get("cam"), value=a.get("value"))
                teleop_page["exposure_t"] = time.time()
                B.teleop_note(time.strftime("%H:%M:%S ") + f"exposure {a.get('action')}{' ' + a['cam'] if a.get('cam') else ''}: "
                              + ", ".join(f"{n} {c['exposure']}" for n, c in teleop_page["exposure"].get("cameras", {}).items()))
            except Exception as e:  # noqa: BLE001
                B.teleop_note(time.strftime("%H:%M:%S ") + f"exposure failed: {e}")
        elif name in ("rating", "notes"):
            last = (B.teleop_state().get("last") or {})
            if last.get("ep") is None or not last.get("dataset"):
                B.teleop_note(time.strftime("%H:%M:%S ") + "no saved episode to annotate yet")
            else:
                fields = {"rating": int(a.get("stars", 0))} if name == "rating" else {"notes": str(a.get("text", "")).strip()}
                ann_mod.set_episode(str(datasets_dir / last["dataset"]), int(last["ep"]), fields)
                B.teleop_note(time.strftime("%H:%M:%S ") + f"episode {last['ep'] + 1}: {name} saved")
        elif name == "crop":
            cam, at = str(a.get("cam", "")), float(a.get("at", -1))
            t = B.teleop_state()
            squares = rd_config.camera_squares()
            if squares.get(cam) is None or not 0.0 <= at <= 1.0:
                note = f"crop: {cam or '?'} is not a cropped camera"
            elif t.get("recording") or t.get("saving") or t.get("episodes", 0) > 0:
                note = f"crop: fixed, the dataset {t.get('dataset') or ''} already has episodes cut at {squares[cam]:.2f} (choose a new dataset name first)"
            else:
                r = B.set_camera_square(cam, at)
                if r["success"]:
                    squares[cam] = at
                    f = rd_config.camera_squares_file()
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(json.dumps({k: v for k, v in squares.items() if v is not None}, indent=1))
                    note = f"crop {cam}: {at:.2f} (kept in {f.name}; datasets and policies must agree on it)"
                else:
                    note = f"crop {cam}: {r['message']}"
            B.teleop_note(time.strftime("%H:%M:%S ") + note)
        elif name == "input_mode":
            B.teleop_note(time.strftime("%H:%M:%S ") + "the SpaceMouse (or freedrive) is the only input")
        else:
            B.teleop_cmd(name, a)
        return {"ok": True}

    @app.get("/api/teleop/events")
    async def api_teleop_events(request: Request):
        """Server-Sent Events for the teleop page: `state` five times a second, `log` lines as they come."""
        import asyncio

        async def gen():
            seq = getattr(B, "_teleop_seq", 0) - min(len(getattr(B, "teleop_log", ())), 50) if B else 0        # the page starts with the recent lines
            while not await request.is_disconnected():
                if B:
                    for n, line in list(getattr(B, "teleop_log", ())):
                        if n > seq:
                            seq = n
                            yield f"event: log\ndata: {json.dumps(line)}\n\n"
                st = await asyncio.get_running_loop().run_in_executor(None, teleop_page_state)
                yield f"event: state\ndata: {json.dumps(st)}\n\n"
                await asyncio.sleep(0.2)
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/cameras/exposure")
    def api_exposure():
        return exposure_mod.state(rd_config.get("sensors.usb_cameras", {}) or {})

    @app.post("/api/cameras/exposure")
    def api_exposure_set(body: dict = Body(...)):
        """{locked: true} freezes each policy camera at the exposure and white balance it has now; false = auto again."""
        return exposure_mod.set_locked(rd_config.get("sensors.usb_cameras", {}) or {}, bool(body.get("locked")))

    tail_last: dict = {}             # how the last arm gesture asked for here went: {motion, ok, message, t}, t None while it runs

    # the beat tracker (rd_audio/tempo.py): its switch is kept here and said to it (latched) at start and on a change
    beat_file = Path(data_dir) / "beat_tracker.json"

    def _beat_kept() -> dict:
        """What the Expressions title bar keeps: {enabled: the beat tracker's switch, run_length: seconds the
        swaying gestures go on for, or None for their own length}."""
        try:
            d = json.loads(beat_file.read_text())
            run = d.get("run_length")
            return {"enabled": bool(d.get("enabled", True)), "run_length": float(run) if isinstance(run, (int, float)) and 3 <= run <= 120 else None}
        except (OSError, ValueError, AttributeError):
            return {"enabled": True, "run_length": None}

    def _beat_keep(**values) -> None:
        try:
            tmp = beat_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({**_beat_kept(), **values}) + "\n")
            tmp.replace(beat_file)
        except OSError as e:
            raise HTTPException(500, f"it could not be kept: {e}")

    def _beat_on() -> bool:
        return _beat_kept()["enabled"]

    def _beat_state() -> dict:
        """{enabled, running: the tracker is heard from, bpm: the music's tempo or None, listening: "speaker" |
        "microphone" | "" (silence, or off)}."""
        bpm, hears, heard = getattr(B, "beat", (0.0, -1.0, 0.0))
        running = heard > 0 and time.monotonic() - heard < 3.0
        return {"enabled": _beat_on(), "running": running, "bpm": round(bpm, 1) if running and bpm > 0 else None,
                "listening": {1.0: "speaker", 0.0: "microphone"}.get(hears, "") if running else ""}

    if B and hasattr(B, "set_beat_tracker"):
        B.set_beat_tracker(_beat_on())

    @app.post("/api/expressions/beat")
    def api_expressions_beat(body: dict = Body(...)):
        """{on}: the beat tracker on or off. Off, it listens to nothing (the microphone neither) and the tail's
        sways go at their own speed. Kept across restarts."""
        on = body.get("on")
        if not isinstance(on, bool):
            raise HTTPException(400, "on: true or false")
        _beat_keep(enabled=on)
        live = bool(B and hasattr(B, "set_beat_tracker"))
        if live:
            B.set_beat_tracker(on)
        return {"ok": True, "enabled": on, "live": live}

    @app.post("/api/expressions/run_length")
    def api_expressions_run_length(body: dict = Body(...)):
        """{seconds}: how long Groove and Raise the roof go on when clicked, 3 to 120; null = their own length
        (about 10 and 6 seconds). Kept across restarts."""
        sec = body.get("seconds")
        if sec is not None and not (isinstance(sec, (int, float)) and not isinstance(sec, bool) and 3 <= sec <= 120):
            raise HTTPException(400, "seconds: 3 to 120, or null")
        _beat_keep(run_length=float(sec) if sec is not None else None)
        return {"ok": True, "run_length": _beat_kept()["run_length"]}

    @app.post("/api/arm/wave")
    def api_arm_wave(body: dict = Body(default={})):
        """{motion: "wave" (a recording) or one of the tail's gestures (rd_arm/gestures.py: "thumbs_up", "point:-45", ...),
        return_to, speed_scale}. It moves the arm; how it went is in /api/expressions (tail.last)."""
        if not B:
            raise HTTPException(503, "no ROS")
        motion = str(body.get("motion", "wave"))

        def run():
            tail_last.update(motion=motion, ok=None, message="under way", t=None)
            try:
                r = B.wave(motion, str(body.get("return_to", "home")), float(body.get("speed_scale", 1.0)))
            except Exception as e:  # noqa: BLE001
                r = {"ok": False, "message": f"{type(e).__name__}: {e}"}
            tail_last.update(motion=motion, ok=bool(r.get("ok")), message=str(r.get("message", "")), t=time.time())
        threading.Thread(target=run, daemon=True).start()
        return {"ok": True, "message": "waving" if motion == "wave" else f"{motion}: started"}

    @app.post("/api/policy/run")
    def api_policy_run(body: dict = Body(...)):
        if not B:
            raise HTTPException(503, "no ROS")
        if B._task_handle is not None:
            raise HTTPException(409, "a policy run is active")
        kw = {k: body[k] for k in ("task", "checkpoint", "backend", "max_seconds", "record", "landmark", "done_when", "still_seconds", "home_first", "max_steps") if k in body}
        if not kw.get("task"):
            raise HTTPException(400, "task")
        result: dict = {"running": True}
        B.policy_result = result

        def run():
            result.update(B.run_policy(**kw))
            result["running"] = False
        threading.Thread(target=run, daemon=True).start()
        return {"ok": True, "started": kw}

    @app.get("/api/policy")
    def api_policy():
        return {"feedback": B.policy_feedback if B else {}, "result": getattr(B, "policy_result", {}) if B else {}, "active": bool(B and B._task_handle is not None)}

    @app.post("/api/policy/stop")
    def api_policy_stop():
        h = B._task_handle if B else None
        if h is None:
            return {"ok": False, "message": "no run active"}
        h.cancel_goal_async()
        return {"ok": True}

    hand_state = hand_api.HandState()
    hand_host = "127.0.0.1" if sim else str(rd_config.get("hand.ip", "127.0.0.1"))
    hand_port = int(rd_config.get("hand.ports.udp", 8766))

    def hand_publish(pub, msg, line: str, **fields) -> None:
        if not B:
            raise HTTPException(503, "no ROS")
        if pub.get_subscription_count() == 0:
            hand_state.sent(line, error="the hand node is not running")
            raise HTTPException(502, "the hand node is not running (unit rd_arm), nothing was sent")
        pub.publish(msg)
        hand_state.sent(line, **fields)

    @app.get("/api/hand")
    def api_hand(host: Optional[str] = None):
        """The hand's liveness (UDP probe), the last command this server sent it, and the gesture table."""
        h = (host or hand_host).strip()
        p = hand_api.probe(h, hand_port)
        if p["alive"]:
            hand_state.alive_t = time.time()
        seen = None if hand_state.alive_t is None else round(time.time() - hand_state.alive_t, 1)
        node = B.hand_state if B else []
        return {"host": h, "udp_port": hand_port, "alive": p["alive"], "uptime_ms": p["uptime_ms"], "error": p["error"],
                "last_alive_s": seen, "console_url": f"http://{h}/webserial", "gestures": hand_api.GESTURES,
                "speed_range": [hand_api.SPEED_MIN, hand_api.SPEED_MAX], "state": hand_state.snapshot(),
                "reported": node[4:8] if len(node) >= 8 else None}

    @app.post("/api/hand/curls")
    def api_hand_curls(body: dict = Body(...)):
        """Per-finger curl and abduction -> one J: line (v1's mapping), sent by the hand node."""
        from std_msgs.msg import Float32MultiArray
        try:
            cmd = hand_api.build_command(body.get("curls", []), body.get("abduct"), body.get("speed") or hand_state.snapshot()["speed"])
        except (TypeError, ValueError) as e:
            raise HTTPException(400, str(e))
        hand_publish(B.hand_offsets_pub if B else None, Float32MultiArray(data=cmd["offsets"] + [float(cmd["speed"])]), cmd["line"],
                     curls=cmd["curls"], abduct=cmd["abduct"], speed=cmd["speed"])
        return cmd

    def hand_line(line: str) -> None:
        from std_msgs.msg import String
        hand_publish(B.hand_raw_pub if B else None, String(data=line), line)

    @app.post("/api/hand/gesture")
    def api_hand_gesture(body: dict = Body(...)):
        """One of the firmware's gestures (a single character; it moves at the hand's own speed)."""
        c = str(body.get("line", "")).strip()
        if c not in hand_api.GESTURES:
            raise HTTPException(400, f"gesture must be one of: {' '.join(hand_api.GESTURES)}")
        hand_line(c)
        return {"line": c, "gesture": hand_api.GESTURES[c]}

    @app.post("/api/hand/raw")
    def api_hand_raw(body: dict = Body(...)):
        """Any one line as typed (J:..., a gesture character). Q is answered by the probe."""
        line = str(body.get("line", "")).strip()
        if not line or len(line) > 150 or not line.isascii() or not line.isprintable():
            raise HTTPException(400, "one printable ASCII line of at most 150 characters")
        if line == "Q":
            p = hand_api.probe((body.get("host") or hand_host).strip(), hand_port)
            return {"line": line, "reply": f"K:{p['uptime_ms']}" if p["alive"] else None, "error": p["error"]}
        hand_line(line)
        return {"line": line, "reply": None, "error": None}

    @app.post("/api/hand/{action}")
    def api_hand_action(action: str):
        if not B:
            raise HTTPException(503, "no ROS")
        if action == "open":
            return B.call_trigger(B.hand_open)
        if action == "close":
            return B.call_trigger(B.hand_close)
        if action == "recover":
            # the hand's supply on the tool connector off for two seconds and on again (at 12 V, rd_arm/freedrive.py):
            # what brings back a hand that has dropped off the network. The teleop page has the same button.
            return B.call_trigger(B.hand_power)
        raise HTTPException(404, "open|close|recover")

    # ------------------------------------------------------------------ routes (the editor pages)
    def route_files() -> list:
        return sorted(p.stem for p in routes_path.glob("*.yaml") if not p.name.endswith(".raw.yaml"))

    @app.get("/api/routes")
    def api_routes():
        return {"routes": route_files(), "maps": {n: route_map(routes_path / f"{n}.yaml") for n in route_files()}, "current": maps.active(),
                "runner": runner.state}

    @app.get("/api/route")
    def api_route(name: str):
        if not valid_route_name(name) or not (routes_path / f"{name}.yaml").exists():
            raise HTTPException(404, f"no route {name!r}")
        wps, init = _run(load_route, routes_path / f"{name}.yaml")
        return {"name": name, "waypoints": [w.as_dict() for w in wps], "initial_pose": init.as_dict() if init else None,
                "map": route_map(routes_path / f"{name}.yaml"), "check": check_route(routes_path / f"{name}.yaml")}

    @app.post("/api/route")
    def api_route_save(name: str = "", body: dict = Body(...)):
        name = name or str(body.get("name", ""))
        if not valid_route_name(name):
            raise HTTPException(400, "bad route name")
        save_route(routes_path / f"{name}.yaml", list(body.get("waypoints") or []), body.get("initial_pose"), maps.active() or "")
        return {"ok": True, "check": check_route(routes_path / f"{name}.yaml")}

    @app.delete("/api/route")
    def api_route_delete(name: str):
        p = routes_path / f"{_guard(name)}.yaml"
        if not p.exists():
            raise HTTPException(404, "no such route")
        p.unlink()
        return {"ok": True}

    @app.post("/api/route/run")
    def api_route_run(body: dict = Body(...)):
        name = _guard(str(body.get("name", "")))
        p = routes_path / f"{name}.yaml"
        if not p.exists():
            raise HTTPException(404, "no such route")
        if not ros_up():
            raise HTTPException(503, "the ROS bridge is not up")
        return _run(runner.start, p, str(body.get("from", "")))

    @app.post("/api/route/stop")
    def api_route_stop():
        return {"ok": True, "message": runner.stop()}

    @app.post("/api/tool")
    def api_tool(tool: str = "", name: str = "", body: dict = Body(default={})):
        return {"ok": False, "output": f"the {tool} tool is not ported yet (v1 record_path.py)", "route": api_route(name)}

    # ------------------------------------------------------------------ maps
    @app.get("/api/maps")
    def api_maps():
        d = maps.list()
        units = sv.states(set(MAPS_UNITS.values())) if sv else {}
        return {**d, "current": maps.active(), "mapping": state["mapping"], "slam": {k: v for k, v in state["slam"].items() if k != "served_t"},
                "ros_up": ros_up(), "map_rev": mapview.rev, "pose": pose(), "units": units, "job": state["maps_job"], "source": state["map_source"]}

    @app.get("/api/maps/{name}.png")
    def api_map_image(name: str):
        if not valid_map_name(name) or not maps.yaml_path(name).exists():
            raise HTTPException(404, f"no map {name!r}")
        return Response(maps.png(name), media_type="image/png")

    @app.post("/api/maps/slam/start")
    def api_slam_start(body: dict = Body(...)):
        mode, name = str(body.get("mode") or "new"), str(body.get("name") or "").strip()
        start_pose, seed = None, None
        if mode == "continue":
            p = pose()
            if body.get("seed_pose", True) and p and maps.active() == name:
                start_pose = [p["x"], p["y"], p["yaw"]]
                seed = {"seeded": True, "pose": start_pose}
            else:
                seed = {"seeded": False, "why": "no live pose" if not p else "not the active map" if maps.active() != name else "seed_pose off"}
        req = _run(maps.set_slam_request, mode, name, start_pose)
        state["mapping"] = True
        state["slam"] = {"request": req, "started": time.time(), "seed": seed}
        units = []
        if sv:
            try:
                for u in (MAPS_UNITS["localization"],):
                    sv.action(u, "stop")
                    units.append(f"stop {u}")
                sv.action(MAPS_UNITS["slam"], "start")
                units.append(f"start {MAPS_UNITS['slam']}")
            except Exception as e:  # noqa: BLE001
                units.append(f"supervisor: {e}")
        return {"ok": True, "request": req, "seed": seed, "units": units}

    @app.post("/api/maps/slam/save")
    def api_slam_save(body: dict = Body(...)):
        name = str(body.get("name") or (state["slam"].get("request") or {}).get("name") or "").strip()
        if not valid_map_name(name):
            raise HTTPException(400, f"bad map name {name!r}")
        if not B:
            raise HTTPException(503, "no ROS")
        res = B.slam_save(str(maps.dir / name))
        if res.get("error"):
            raise HTTPException(502, res["error"])
        state["slam"]["last_save"] = {**res, "name": name, "t": time.time()}
        return {"ok": True, "saved": res, "map": maps.info(name, maps.active()) if maps.yaml_path(name).exists() else None}

    @app.post("/api/maps/slam/stop")
    def api_slam_stop():
        state["mapping"] = False
        maps.clear_slam_request()
        state["slam"] = {k: v for k, v in state["slam"].items() if k == "last_save"}
        if sv:
            try:
                sv.action(MAPS_UNITS["slam"], "stop")
                sv.action(MAPS_UNITS["localization"], "start")
            except Exception as e:  # noqa: BLE001
                return {"ok": True, "active": maps.active(), "units": f"supervisor: {e}"}
        a = maps.active()
        if a:
            mapview.load_file(maps.yaml_path(a))
        return {"ok": True, "active": a}

    @app.post("/api/maps/{name}/activate")
    def api_map_activate(name: str, body: dict = Body(default={})):
        if not valid_map_name(name) or not maps.yaml_path(name).exists():
            raise HTTPException(404, f"no map {name!r}")
        maps.set_active(name)
        if not state["mapping"]:
            mapview.load_file(maps.yaml_path(name))
        job = state["maps_job"]
        if sv and body.get("restart", True) and not job["running"]:
            def run():
                job.update(running=True, log=[], t=time.time())
                try:
                    sv.action(MAPS_UNITS["localization"], "restart")
                    job["log"].append("restarted rd_nav on " + name)
                except Exception as e:  # noqa: BLE001
                    job["log"].append(f"failed: {e}")
                finally:
                    job["running"] = False
            threading.Thread(target=run, daemon=True).start()
        return {"ok": True, "active": name, "map": maps.info(name, name), "note": "localization + navigation restart on it" if sv else "restart rd_nav to run on it"}

    @app.post("/api/maps/{name}/draw")
    def api_map_draw(name: str, body: dict = Body(...)):
        if not valid_map_name(name) or not maps.yaml_path(name).exists():
            raise HTTPException(404, f"no map {name!r}")
        png = str(body.get("png") or "")
        if "," in png and png.startswith("data:"):
            png = png.split(",", 1)[1]
        info = _run(maps.save_drawn, name, base64.b64decode(png), (body.get("save_as") or "").strip() or None)
        if info["name"] == maps.active() and not state["mapping"]:
            mapview.load_file(maps.yaml_path(info["name"]))
        return {"ok": True, "map": info}

    @app.post("/api/maps/{name}/keepout")
    def api_map_keepout(name: str):
        return {"ok": True, "cells": _run(build_mask, maps.dir)}

    @app.delete("/api/maps/{name}")
    def api_map_delete(name: str):
        return {"ok": True, "deleted": _run(maps.delete, _guard(name))}

    @app.get("/api/map_source")
    def api_map_source(request: Request):
        return {"source": state["map_source"], "options": ["live", "sim"], "url": "/live/"}

    @app.post("/api/map_source")
    def api_map_source_set(body: dict = Body(...)):
        state["map_source"] = str(body.get("source", "live"))
        return {"ok": True, "source": state["map_source"]}

    # ------------------------------------------------------------------ landmarks
    def lm_payload(items):
        # "view": the landmark has a taught view (the back lidar's scan from the right spot), which a Go finishes by
        items = [dict(i, view=taught_view.view_file(landmarks.dir, i["id"]).is_file()) for i in items]
        return {"landmarks": items, "map": maps.active(), "pose": pose(), "ros": ros_status(), "ros_up": ros_up(), "sim": sim, "source": state["map_source"],
                "voice": bool(B and B.voice_task_pub.get_subscription_count()) if B else False,
                "cameras": {n: bool(B and B.cam_alive(n)) for n in LANDMARK_CAMS}}     # there to be photographed (a capture asks for frames itself)

    @app.get("/api/landmarks")
    def api_landmarks():
        return lm_payload(landmarks.all())

    @app.get("/api/landmarks/img/{name}")
    def api_landmark_image(name: str):
        p = (landmarks.img_dir / _guard(name)).resolve()
        if p.parent != landmarks.img_dir.resolve() or p.suffix != ".jpg" or not p.is_file():
            raise HTTPException(404, "no such image")
        return FileResponse(p, media_type="image/jpeg")

    @app.get("/landmarks/img/{name}")
    def landmark_image_v1(name: str):
        return api_landmark_image(name)

    @app.get("/api/landmarks/map")
    def api_landmark_map():
        return {"map": maps.active(), "meta": mapview.meta}

    @app.get("/api/landmarks/map.png")
    def api_landmark_map_png():
        return Response(mapview.png, media_type="image/png")

    @app.post("/api/landmarks")
    def api_landmark_add(body: dict = Body(...)):
        name = str(body.get("name") or "").strip() or f"landmark {len(landmarks.all()) + 1}"
        lid = slug(name)
        if "x" in body and "y" in body:
            cap = {"x": float(body["x"]), "y": float(body["y"]), "yaw": float(body.get("yaw", 0.0))}
            if B:
                B.fresh_frames(LANDMARK_CAMS)
                cap.update(capture_landmark(lid, landmarks.img_dir, None, B.jpeg, want_pose=False))
        else:
            if not B:
                raise HTTPException(503, "no ROS bridge")
            try:
                B.fresh_frames(LANDMARK_CAMS)
                cap = capture_landmark(lid, landmarks.img_dir, pose(), B.jpeg)
            except LookupError as e:
                raise HTTPException(409, f"{e}: {ros_status()}")
        item = {"id": lid, "name": name, "map": maps.active(), "x": cap["x"], "y": cap["y"], "yaw": cap["yaw"],
                "images": cap.get("images") or {}, "cameras": cap.get("cameras") or [], "photo": (cap.get("images") or {}).get("stitched"),
                "created": time.strftime("%Y-%m-%d %H:%M"), "updated": time.strftime("%Y-%m-%d %H:%M"), "tasks": []}
        saved = landmarks.upsert(item)
        taught_view.forget(landmarks.dir, lid)                    # a view of an older landmark of this name is not this one's
        view = B.teach_view(lid) if B and not ("x" in body and "y" in body) else None     # the robot stands there: teach its view
        return {"ok": True, "landmark": saved, "capture": cap, "view": view}

    @app.post("/api/landmarks/{lid}")
    def api_landmark_edit(lid: str, body: dict = Body(...)):
        lm = landmarks.get(lid)
        if lm is None:
            raise HTTPException(404, "no such landmark")
        for k in ("name", "x", "y", "yaw", "map"):
            if k in body:
                lm[k] = body[k]
        lm["updated"] = time.strftime("%Y-%m-%d %H:%M")
        return {"ok": True, "landmark": landmarks.upsert(lm)}

    @app.post("/api/landmarks/{lid}/goto")
    def api_landmark_goto(lid: str):
        lm = landmarks.get(lid)
        if lm is None:
            raise HTTPException(404, "no such landmark")
        if not ros_up():
            raise HTTPException(503, "the ROS bridge is not up")
        threading.Thread(target=B.go_to_landmark, args=(lid,), daemon=True).start()
        return {"ok": True, "landmark": lid, "message": f"heading to {lm.get('name', lid)}"}

    @app.post("/api/landmarks/{lid}/recapture")
    def api_landmark_recapture(lid: str, body: dict = Body(default={})):
        lm = landmarks.get(lid)
        if lm is None:
            raise HTTPException(404, "no such landmark")
        if not B:
            raise HTTPException(503, "no ROS bridge")
        want_pose = bool(body.get("pose", True))
        try:
            B.fresh_frames(LANDMARK_CAMS)
            cap = capture_landmark(lid, landmarks.img_dir, pose(), B.jpeg, want_pose=want_pose)
        except LookupError as e:
            raise HTTPException(409, str(e))
        if want_pose:
            lm.update(x=cap["x"], y=cap["y"], yaw=cap["yaw"], map=maps.active())
        if cap.get("images"):
            lm["images"] = cap["images"]
            lm["cameras"] = cap.get("cameras") or []
            lm["photo"] = cap["images"].get("stitched")
        lm["updated"] = time.strftime("%Y-%m-%d %H:%M")
        saved = landmarks.upsert(lm)
        return {"ok": True, "landmark": saved, "capture": cap, "view": B.teach_view(lid) if want_pose else None}

    @app.post("/api/landmarks/{lid}/view")
    def api_landmark_view_teach(lid: str):
        """Teach the landmark's view from where the robot stands (it has to be standing at the landmark)."""
        if landmarks.get(lid) is None:
            raise HTTPException(404, "no such landmark")
        if not B:
            raise HTTPException(503, "no ROS bridge")
        return B.teach_view(lid)

    @app.delete("/api/landmarks/{lid}/view")
    def api_landmark_view_forget(lid: str):
        return {"ok": taught_view.forget(landmarks.dir, lid)}

    @app.delete("/api/landmarks/{lid}")
    def api_landmark_delete(lid: str):
        if not landmarks.delete(lid):
            raise HTTPException(404, "no such landmark")
        taught_view.forget(landmarks.dir, lid)
        return {"ok": True}

    @app.post("/api/landmarks/{lid}/tasks")
    def api_task_add(lid: str, body: dict = Body(...)):
        return {"ok": True, "task": _run(landmarks.set_task, lid, body)}

    @app.post("/api/landmarks/{lid}/tasks/{tid}")
    def api_task_edit(lid: str, tid: str, body: dict = Body(...)):
        return {"ok": True, "task": _run(landmarks.set_task, lid, body, tid)}

    @app.post("/api/landmarks/{lid}/tasks/{tid}/run")
    def api_task_run(lid: str, tid: str):
        from std_msgs.msg import String
        if not B:
            raise HTTPException(503, "no ROS")
        if B.voice_task_pub.get_subscription_count():
            B.voice_task_pub.publish(String(data=f"{lid}/{tid}"))
            return {"ok": True, "via": "voice", "message": "the voice assistant drives there and runs it"}
        lm = landmarks.get(lid)
        task = next((t for t in (lm or {}).get("tasks", []) if t.get("id") == tid), None)
        if lm is None or task is None:
            raise HTTPException(404, "no such task")

        def run():
            B.prepare_policy(str(task.get("model", "")))      # the model loads during the drive
            r = B.go_to_landmark(lid)
            if r["ok"]:
                B.run_policy(task=str(task.get("task") or task["name"]), checkpoint=str(task.get("model", "")), max_seconds=float(task.get("seconds") or 120),
                             landmark=lid, done_when=str(task.get("done_when") or ""), still_seconds=float(task.get("still") or 0), record=bool(task.get("record", False)))
        threading.Thread(target=run, daemon=True).start()
        return {"ok": True, "via": "manager", "message": f"driving to {lm.get('name', lid)}, then {task['name']}"}

    @app.delete("/api/landmarks/{lid}/tasks/{tid}")
    def api_task_delete(lid: str, tid: str):
        if not landmarks.delete_task(lid, tid):
            raise HTTPException(404, "no such task")
        return {"ok": True}

    # ------------------------------------------------------------------ folks + volume
    @app.get("/api/folks")
    def api_folks(request: Request):
        people = (B.people or {}) if B else {}
        reachable = bool(B and B.people)
        return {"reachable": reachable, "url": "/folks/", "info": {"count": len(people.get("people", [])), "live": people.get("live", {})}}

    @app.get("/api/people")
    def api_people():
        return (B.people if B else None) or {"people": [], "live": {}}

    @app.get("/thumb/{pid}.jpg")
    def api_thumb(pid: str):
        people = (B.people or {}).get("people", []) if B else []
        p = next((x for x in people if x["id"] == _guard(pid)), None)
        if not p or not p.get("thumb") or not Path(p["thumb"]).is_file():
            raise HTTPException(404, "no thumb")
        return FileResponse(p["thumb"], media_type="image/jpeg")

    @app.get("/api/face/greeting")
    def api_face_greeting():
        """Whether the face says hello to the people it knows: {on: the running face's switch (null = not running),
        saved: what a restart comes up with (null = face.yaml's own value)}."""
        from rd_face import face_settings
        try:
            on = B.face_switch("greeting_enabled") if B else None
        except Exception:  # noqa: BLE001 - the face is going down or coming up
            on = None
        return {"on": on, "saved": face_settings.load().get("greeting_enabled")}

    @app.post("/api/face/greeting")
    def api_face_greeting_set(body: dict = Body(...)):
        """{on: bool}: kept for the next start and set on the running face at once."""
        from rd_face import face_settings
        on = body.get("on")
        if not isinstance(on, bool):
            raise HTTPException(400, "on: true or false")
        try:
            face_settings.save({"greeting_enabled": on})
        except OSError as e:
            raise HTTPException(500, f"the settings file could not be written: {e}")
        live = None
        if B:
            try:
                live = B.face_switch("greeting_enabled", on)
            except Exception:  # noqa: BLE001
                live = None
        return {"ok": True, "on": live, "saved": on,
                "message": ("says hello" if on else "says no hello") if live is not None else "saved; the face is not running: in use when it starts"}

    @app.get("/api/face/gestures")
    def api_face_gestures():
        """The mouth gestures the face can make (rd_face/mouth_gestures.py), and whether a face is there to make them."""
        from rd_face.mouth_gestures import GESTURES
        return {"gestures": list(GESTURES), "listeners": B.face_pubs["gesture"].get_subscription_count() if B else 0}

    @app.post("/api/face/gesture")
    def api_face_gesture(body: dict = Body(...)):
        """{name[, side: -1 | 1]}: the face makes that mouth gesture now."""
        from rd_face.mouth_gestures import GESTURES
        from std_msgs.msg import String
        name = str(body.get("name", "")).strip().lower().replace(" ", "_")
        if name not in GESTURES:
            raise HTTPException(400, f"no gesture '{name}': {', '.join(GESTURES)}")
        if not B:
            raise HTTPException(503, "no ROS")
        side = body.get("side")
        B.face_pubs["gesture"].publish(String(data=name if side in (None, "") else f"{name}:{-1 if str(side).strip() in ('-1', 'left') else 1}"))
        return {"ok": True, "name": name, "listeners": B.face_pubs["gesture"].get_subscription_count()}

    # ---- the Backdoor page's Expressions: face, panels and tail, each a row with a switch and a trigger
    def _gestures() -> list:
        try:
            from rd_arm import gestures
            return gestures.describe()
        except Exception:  # noqa: BLE001 - no rd_arm here (a console without the arm's package)
            return []

    from .panel_show import MUSIC
    MUSIC_AUTO = "while music plays, when it is the one of the three picked"
    FACE_DEFAULTS = {"greeting_enabled": True, "wink_enabled": True, "wave_enabled": True, "wled_enabled": True, "mouth_gestures_off": ""}

    def _face_values() -> tuple:
        """({the face's switches: as the running face has them, else as saved, else its defaults}, running)."""
        from rd_face import face_settings
        vals = {**FACE_DEFAULTS, **face_settings.load()}
        live = None
        if B and hasattr(B, "face_params"):
            try:
                live = B.face_params(list(FACE_DEFAULTS))
            except Exception:  # noqa: BLE001 - the face is going down or coming up
                live = None
        return ({**vals, **(live or {})}, live is not None)

    def _face_put(values: dict) -> bool:
        """Keep the switches for the next start and set them on the running face; True when a face took them."""
        from rd_face import face_settings
        try:
            face_settings.save(values)
        except OSError as e:
            raise HTTPException(500, f"the settings file could not be written: {e}")
        if B and hasattr(B, "face_params"):
            try:
                return B.face_params([], values) is not None
            except Exception:  # noqa: BLE001
                return False
        return False

    @app.get("/api/expressions")
    def api_expressions():
        """Everything the robot can express, in three groups, each row {name, label, enabled, auto (when it comes by
        itself; "" = only on a trigger)}: the face's wink and mouth gestures (points: the mouth's line for a small
        drawing), the LED panels' pictures (thumbnail at /api/panels/expressions/<name>.png) and the arm's wave."""
        from rd_face import mouth_gestures, panel_art
        vals, running = _face_values()
        off = {g.strip() for g in str(vals["mouth_gestures_off"]).split(",")}
        face = [{"name": "wink", "label": "wink", "enabled": bool(vals["wink_enabled"]), "auto": "for someone it knows, back within the hour"}]
        face += [{"name": g, "label": g.replace("_", " "), "enabled": g not in off, "auto": "now and then while nobody is there",
                  "points": mouth_gestures.thumbnail(g)} for g in mouth_gestures.GESTURES]
        st = show.state()
        panels = [{"name": "heart", "label": "Heart", "enabled": bool(vals["wled_enabled"]), "auto": "the face recognises someone it knows", "thumb": True},
                  {"name": "sound", "label": "Sound", "enabled": st["music"] == "sound", "radio": "music", "auto": MUSIC_AUTO, "thumb": True, "toggle": True,
                   "what": "the panels' own sound-reactive effect, on / off"},
                  {"name": "tree", "label": "Christmas tree", "enabled": st["music"] == "tree", "radio": "music", "auto": MUSIC_AUTO, "thumb": True, "toggle": True,
                   "on": bool(panel_fx.get("tree")), "what": "a tree whose lights follow the music, on / off"}]
        # the three that go with music are one choice (radio buttons): the one picked is what the panels do while it plays
        panels += [{"name": n, "label": e["label"], "enabled": bool(st["enabled"].get(n)), "auto": MUSIC_AUTO if n in MUSIC else e["auto"], "what": e["what"], "thumb": True,
                    **({"radio": "music"} if n in MUSIC else {})} for n, e in panel_art.EXPRESSIONS.items()]
        tail = [{"name": "wave", "label": "Wave", "enabled": bool(vals["wave_enabled"]), "auto": "with the hello, for someone it knows by name",
                 "what": "the arm waves and goes back home", "glyph": "\U0001F44B"}]
        # the tail's gestures (rd_arm/gestures.py): on a click only, none of them by itself yet
        tail += [{"name": g["name"], "label": g["label"], "enabled": None, "auto": "", "what": g["what"], "glyph": g["glyph"]} for g in _gestures()]
        try:
            signals = show.signals() if show.signals else None       # what the panels go by, for "why is it showing that"
        except Exception:  # noqa: BLE001
            signals = None
        return {"face": {"running": running, "rows": face},
                "panels": {"configured": bool(panels_url), "showing": st["showing"], "signals": signals, "rows": panels},
                "tail": {"rows": tail, "last": dict(tail_last) or None}, "beat": _beat_state(), "run_length": _beat_kept()["run_length"]}

    @app.get("/api/panels/expressions/{name}.png")
    def api_panel_expression_png(name: str, scale: int = 2):
        """One panel's worth of the expression, as it is drawn on the LEDs."""
        from fastapi.responses import Response
        from rd_face import panel_art
        from rd_face.wled_panels import heart_frame, tree_frame
        w, h = 32, 48
        if name == "heart":
            rgb = heart_frame(w, h, [(0, 0, w, h)], 1.0)
        elif name == "tree":
            rgb = tree_frame(w, h, [(0, 0, w, h)])
        elif name == "sound":
            rgb = panel_art.sound_thumbnail(w, h)
        elif name in panel_art.EXPRESSIONS:
            rgb = panel_art.thumbnail(name, w, h)
        else:
            raise HTTPException(404, f"no panel expression '{name}'")
        return Response(panel_art.png(rgb, w, h, max(1, min(8, int(scale)))), media_type="image/png", headers={"Cache-Control": "max-age=300"})

    @app.post("/api/expressions/enable")
    def api_expressions_enable(body: dict = Body(...)):
        """{group: face | panels | tail, name, on}: whether the robot does it by itself. Kept across restarts."""
        from rd_face import mouth_gestures, panel_art
        group, name, on = str(body.get("group", "")), str(body.get("name", "")), body.get("on")
        if not isinstance(on, bool):
            raise HTTPException(400, "on: true or false")
        key = {("face", "wink"): "wink_enabled", ("panels", "heart"): "wled_enabled", ("tail", "wave"): "wave_enabled"}.get((group, name))
        if key:
            return {"ok": True, "enabled": on, "live": _face_put({key: on})}
        if group == "face" and name in mouth_gestures.GESTURES:
            vals, _ = _face_values()
            off = {g.strip() for g in str(vals["mouth_gestures_off"]).split(",") if g.strip() in mouth_gestures.GESTURES}
            off = (off - {name}) if on else (off | {name})
            return {"ok": True, "enabled": on, "live": _face_put({"mouth_gestures_off": ",".join(g for g in mouth_gestures.GESTURES if g in off)})}
        if group == "panels" and name in MUSIC:
            if not on:
                raise HTTPException(400, "one of the three goes with music: pick another instead")
            show.pick_music(name)
            return {"ok": True, "enabled": True, "music": name, "live": bool(panels_url)}
        if group == "panels" and name in panel_art.EXPRESSIONS:
            show.enable(name, on)
            return {"ok": True, "enabled": on, "live": bool(panels_url)}
        raise HTTPException(404, f"no switch for {group} / {name}")

    @app.post("/api/expressions/trigger")
    def api_expressions_trigger(body: dict = Body(...)):
        """{group, name}: do it now, whatever its switch says. The tail's wave moves the arm."""
        from rd_face import mouth_gestures, panel_art
        group, name = str(body.get("group", "")), str(body.get("name", ""))
        if group == "face" and name == "wink":
            return api_people_action("any", "wink", {})
        if group == "face" and name in mouth_gestures.GESTURES:
            return api_face_gesture({"name": name})
        if group == "panels" and name in ("heart", "sound", "tree"):
            return {"heart": api_panels_heart, "sound": lambda: api_panels_sound({}), "tree": lambda: api_panels_tree({})}[name]()
        if group == "panels" and name in panel_art.EXPRESSIONS:
            if not panels_url:
                raise HTTPException(503, "no LED panels configured")
            extra = {"wheels": (0.2, 0.2)} if name == "arrows" else {}
            return {"ok": True, "started": show.trigger(name, **extra)}
        if group == "tail" and name == "wave":
            return api_arm_wave({})
        if group == "tail" and name in {g["name"] for g in _gestures()}:
            run = _beat_kept()["run_length"] if name in ("groove", "raise_roof") else None       # the title bar's run length
            return api_arm_wave({"motion": f"{name}:{run:g}" if run else name})
        raise HTTPException(404, f"nothing to trigger for {group} / {name}")

    @app.post("/api/people/{pid}/{action}")
    def api_people_action(pid: str, action: str, body: dict = Body(default={})):
        from std_msgs.msg import String
        if not B:
            raise HTTPException(503, "no ROS")
        if action == "name":
            B.face_pubs["set_person_name"].publish(String(data=f"{pid}={body.get('name', '')}"))
        elif action == "forget":
            B.face_pubs["forget_person"].publish(String(data=pid))
        elif action == "reset_greeting":
            B.face_pubs["reset_greeting"].publish(String(data=pid))
        elif action == "wink":
            return B.call_trigger(B.wink_client)
        else:
            raise HTTPException(404, "name|forget|reset_greeting|wink")
        return {"ok": True}

    # ---- Home Assistant: what the voice assistant switches lights with (the Backdoor page's card). The address, the
    #      token and the spoken names live in the robot's own ~/.robot_face/voice.env (rd_voice/home_config.py); the
    #      token goes in and is never given back out: not to the page, and not to another address either (the saved
    #      token is only ever sent to the address it was saved with, so a new address needs the token typed again).
    def _home_token_for(url: str, typed: str) -> str:
        from rd_voice import home_config
        cfg = home_config.load()
        if typed or not cfg["token"]:
            return typed
        if url != cfg["url"]:
            raise ValueError("a new address needs the token typed again: the saved one only goes to the address it was saved with")
        return cfg["token"]

    def _home_check(url: str, token: str) -> dict:
        from rd_voice.skills import HomeAssistantSkill
        skill = HomeAssistantSkill()
        skill.configure(url, token)                        # not its defaults: those are this unit's environment at its start
        return skill.check()

    def _home_view(check: bool = False) -> dict:
        from rd_voice import home_config
        cfg = home_config.load()
        out = {"url": cfg["url"], "token_set": bool(cfg["token"]), "aliases": "\n".join(f"{k} = {v}" for k, v in cfg["aliases"].items())}
        if check:
            out["check"] = _home_check(cfg["url"], cfg["token"])
        return out

    def _home_aliases(text: str) -> dict:
        """The page's box, one 'spoken name = entity_id' a line, or ValueError naming the line that is not one."""
        out = {}
        for i, line in enumerate(str(text or "").replace(";", "\n").splitlines(), 1):
            if not line.strip():
                continue
            name, eq, entity = (x.strip() for x in line.partition("="))
            if not eq or not name or not re.fullmatch(r"[a-z_]+\.[a-z0-9_]+", entity):
                raise ValueError(f"custom names, line {i}: write it as  reading lamp = light.den_lamp")
            out[name.lower()] = entity
        return out

    @app.get("/api/homeassistant")
    def api_homeassistant(check: bool = False):
        """{url, token_set, aliases (one 'name = entity_id' a line)}; with ?check=1 also check: {ok, message, ...},
        whether Home Assistant answers from this machine with what is saved."""
        return _home_view(check)

    @app.post("/api/homeassistant/test")
    def api_homeassistant_test(body: dict = Body(...)):
        """Try {url, token} without saving them (no token = the saved one): {ok, message, name, version, things}."""
        from rd_voice import home_config
        url = _run(home_config.check_url, body.get("url", ""))
        return _home_check(url, _run(_home_token_for, url, str(body.get("token") or "").strip()))

    @app.post("/api/homeassistant")
    def api_homeassistant_save(body: dict = Body(...)):
        """Save {url, token, aliases} (a missing or empty token keeps the saved one; forget_token: true removes it) and
        have the voice assistant take them at once. Returns the view with its check, and voice: what the assistant said."""
        from rd_voice import home_config
        token = "" if body.get("forget_token") else (str(body.get("token") or "").strip() or None)
        aliases = _run(_home_aliases, body["aliases"]) if "aliases" in body else None
        url = _run(home_config.check_url, body["url"]) if "url" in body else None
        if url is not None and token is None:
            _run(_home_token_for, url, "")
        _run(home_config.save, url, token, aliases)
        voice = "saved; the voice assistant takes it when it starts"
        if B:
            from std_srvs.srv import Trigger
            cl = B.node.create_client(Trigger, "/voice/reload_home", callback_group=B.cb)
            try:
                if cl.wait_for_service(timeout_sec=2.0):
                    voice = "the voice assistant has it: " + cl.call(Trigger.Request()).message
            finally:
                B.node.destroy_client(cl)
        return {**_home_view(check=True), "voice": voice}

    @app.get("/api/battery")
    def api_battery():
        """The pack as rd_base's battery_monitor last reported it; `age` in seconds, null fields where it has no value."""
        b = getattr(B, "battery", None) if B else None
        if not b:
            return {"present": False, "error": "no ROS" if not B else "nothing on /battery yet"}
        return {**{k: v for k, v in b.items() if k != "t"}, "age": round(time.time() - b["t"], 1)}

    @app.get("/api/gps")
    def api_gps():
        """The GPS as rd_gps last said it (/gps/state): the kind of fix, satellites, the receiver's own estimate of its
        error; `heard` is how many seconds ago that was. No receiver, no unit or no ROS: receiver false. Never the
        position: it is where the robot lives, no page needs it, and what a page is given ends up in screenshots."""
        g = getattr(B, "gps", None) if B else None
        if not g or time.time() - g["t"] > 10.0:
            return {"receiver": False, "fix": "none", "label": "no receiver", "error": "no ROS" if not B else "nothing on /gps/state (is rd_gps running?)"}
        return {**{k: v for k, v in g.items() if k not in ("t", "lat", "lon", "alt")}, "heard": round(time.time() - g["t"], 1)}

    # ---- the path outdoors, for Live's Outside view: metres east and north of where it began (rd_manager/gps_track.py)
    from .gps_track import GpsTrack
    gps_track = GpsTrack()
    if B:
        B.gps_track = gps_track

    @app.get("/api/gps/track")
    def api_gps_track():
        """The GPS's state and the path since the first usable fix (or the last reset), with no coordinates in it."""
        return {**gps_track.state(), "gps": api_gps()}

    @app.post("/api/gps/track/reset")
    def api_gps_track_reset():
        gps_track.reset()
        return {"ok": True}

    # ---- the ground outdoors: a street map or an aerial picture as tiles around the robot (rd_manager/geo_tiles.py).
    # A page asks for a tile by how far it lies from an anchor it does not know; this process alone knows where that is.
    from .geo_tiles import GeoTiles
    geo_cfg = rd_config.get("gps.map", {}) or {}
    gps_map = GeoTiles(Path(data_dir) / "map_tiles", layers=geo_cfg, user_agent=str(geo_cfg.get("user_agent") or ""), log=print)
    if B:
        B.gps_map = gps_map

    @app.get("/api/apriltags/picture/{tag_id}.svg")
    def api_apriltag_picture(tag_id: int):
        """What the tag with this number looks like (tag36h11), for the Anchors page: rd_manager/tag_art.py."""
        from . import tag_art
        try:
            return Response(content=tag_art.svg(tag_id), media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=604800"})
        except KeyError:
            raise HTTPException(404, f"tag36h11 has no tag {tag_id}")

    @app.get("/api/gps/map")
    def api_gps_map():
        """The outdoor ground map: whether there is an anchor (the path's start, or a rough fix and how rough), its
        `rev`, and per layer (street, satellite) the zoom, how many tiles each way, a tile's width in metres, where
        the anchor sits inside its own tile, and the credit to show. No coordinates."""
        return gps_map.meta()

    @app.get("/api/gps/map/tile/{layer}/{rev}/{dx}/{dy}")
    def api_gps_map_tile(layer: str, rev: int, dx: int, dy: int):
        """The tile dx east and dy south of the anchor's own, fetched from the map's server and kept on disk."""
        try:
            data, kind = gps_map.tile(layer, rev, dx, dy)
        except KeyError:
            raise HTTPException(404, "no such map")
        except LookupError as e:
            raise HTTPException(410, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(502, str(e))
        return Response(content=data, media_type=kind, headers={"Cache-Control": "no-store"})      # kept on the robot's disk, not in a browser

    # ---- music: the Plexamp player on the robot (:32500), the same one the voice assistant plays through
    music = {"skill": None, "status": None, "t": 0.0}

    def _music():
        if music["skill"] is None:
            from rd_voice.plexamp import PlexampSkill
            music["skill"] = PlexampSkill(server="")
            music["skill"]._cmd = int(time.time())     # command ids must keep rising across restarts, and clear of the voice assistant's
        return music["skill"]

    def _voice_music():
        """What the voice assistant says is playing (its own folder or Plex), or None when it is not saying."""
        return B.music_status() if B else None

    @app.get("/api/music")
    def api_music():
        """{available, source: local | plex, state: playing | paused | stopped, artist, title} of whatever is playing.
        The voice assistant says (it started the music and knows which player has it); when it is not running, Plexamp
        is asked directly, and available is false when that does not answer either."""
        live = _voice_music()
        if live is not None:
            return {"available": True, **live}
        if music["status"] is not None and time.monotonic() - music["t"] < 1.0:
            return music["status"]
        try:
            out = {"available": True, "source": "plex", **_music().status()}
        except Exception as e:  # noqa: BLE001  the unit is stopped until the first "play music", or rd_voice is not installed here
            out = {"available": False, "state": "stopped", "artist": "", "title": "", "error": str(e)[:120]}
        music["status"], music["t"] = out, time.monotonic()
        return out

    @app.post("/api/music/{action}")
    def api_music_do(action: str):
        """toggle (pause, carry on, or start the music when nothing is loaded), next, previous: for whatever is playing."""
        if action not in ("toggle", "pause", "resume", "next", "previous"):
            raise HTTPException(404, f"no music action {action!r}")
        live = _voice_music()
        if live is not None:
            # the voice assistant has the player: the order goes to it, and it acts on the source that is playing
            state = live.get("state", "stopped")
            if action == "toggle" and state == "stopped":
                sent = B.voice_text("play music")          # as "Robot Disco, play music": it picks the songs and sets the panels
                if not sent.get("listeners"):
                    raise HTTPException(503, "the voice assistant is not running, so nothing can start the music")
                return {"available": True, **live, "state": "starting"}
            do = ("pause" if state == "playing" else "resume") if action == "toggle" else action
            B.music_cmd(do)
            after = {"pause": "paused", "resume": "playing"}.get(do, state)
            return {"available": True, **live, "state": after}
        if action == "toggle":
            try:
                state = _music().status()["state"]
            except Exception:  # noqa: BLE001  the player is not running: it starts with the first "play music"
                state = "stopped"
            if state == "stopped":
                # nothing to carry on with: the voice assistant starts it, as "Robot Disco, play music" does (it
                # starts the player, picks the songs and sets the panels)
                if not ros_up():
                    raise HTTPException(503, "the ROS bridge is not up")
                sent = B.voice_text("play music")
                if not sent.get("listeners"):
                    raise HTTPException(503, "the voice assistant is not running, so nothing can start the music")
                music["status"] = None
                return {"available": True, "state": "starting", "artist": "", "title": ""}
        try:
            m = _music()
            if action == "toggle":
                action = "pause" if state == "playing" else "resume"
            if action not in ("pause", "resume", "next", "previous"):
                raise HTTPException(404, f"no music action {action!r}")
            getattr(m, action)()
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, f"the music player is not answering: {str(e)[:120]}")
        music["status"] = None
        time.sleep(0.4)             # the player's timeline takes a moment to show the new song
        return api_music()

    @app.get("/api/volume")
    def api_volume():
        if not B:
            return {"sink": None, "volume": None, "muted": False, "error": "no ROS"}
        v = getattr(B, "volume", None)
        return {"sink": "say_server", "volume": int(round(v * 100)) if v is not None else None, "muted": getattr(B, "muted", False)}

    @app.post("/api/volume")
    def api_volume_set(body: dict = Body(...)):
        if not B:
            raise HTTPException(503, "no ROS")
        if "volume" in body:
            level = max(0.0, min(1.0, float(body["volume"]) / 100.0))
            r = B.set_volume(level)
            if r.get("ok"):
                B.volume = level
        if "muted" in body:
            from std_srvs.srv import SetBool
            cl = B.node.create_client(SetBool, "/audio/mute", callback_group=B.cb)
            if cl.wait_for_service(timeout_sec=2.0):
                cl.call(SetBool.Request(data=bool(body["muted"])))
                B.muted = bool(body["muted"])
        return api_volume()

    # ------------------------------------------------------------------ the other instances (the GPU box's tabs)
    @app.get("/api/robot")
    def api_robot(request: Request):
        return {"reachable": ros_up(), "url": "/teleop/" if ros else robot_url + "/teleop/", "config": {"mode": "sim" if sim else "robot", "title": "teleop + recording"}}

    @app.get("/api/route_editor")
    def api_route_editor(request: Request, scope: str = "routes"):
        base = "/live/" if ros else robot_url + "/live/"
        return {"reachable": ros_up(), "url": base, "source": state["map_source"], "info": {"map": maps.active(), "pose": pose(), "ros": ros_status()}}

    # ------------------------------------------------------------------ services + activity
    @app.get("/api/services")
    def api_services():
        if not sv:
            return {"reachable": False, "error": "no supervisor (sim)", "url": "", "job": {"running": False, "log": []}}
        return sv.services()

    @app.post("/api/services/restart_base")
    def api_services_restart_base():
        if not sv:
            raise HTTPException(503, "no supervisor")
        return _run(sv.restart_base)

    @app.post("/api/services/{name}")
    def api_service_action(name: str, body: dict = Body(...)):
        if not sv:
            raise HTTPException(503, "no supervisor")
        try:
            return sv.action(name, str(body.get("action", "")))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"supervisor: {e}")

    @app.get("/api/services/{name}/log")
    def api_service_log(name: str, stream: str = "stdout", lines: int = 80):
        if not sv:
            raise HTTPException(503, "no supervisor")
        return _run(sv.log, name, stream, lines)

    @app.get("/api/activity")
    def api_activity(lines: int = 200, units: str = ""):
        if not sv:
            return {"reachable": False, "error": "no supervisor (sim)", "lines": [], "units": []}
        return sv.activity(lines, set(units.split(",")) if units else None)

    # ------------------------------------------------------------------ datasets / models / evals (v1 webui, over the data dir)
    @app.get("/api/datasets")
    def api_datasets():
        try:
            items = ds_mod.list_datasets(str(datasets_dir))
        except Exception as e:  # noqa: BLE001
            return {"datasets": [], "error": str(e), "dir": str(datasets_dir)}
        return {"datasets": items, "dir": str(datasets_dir)}

    @app.get("/api/datasets/{name}/episodes")
    def api_episodes(name: str):
        return {"episodes": _run(ds_mod.list_episodes, str(datasets_dir), _guard(name))}

    @app.get("/api/datasets/{name}/episodes/{episode}/videos")
    def api_episode_videos(name: str, episode: int):
        """The replay player's data: each camera's video file and the seconds of it that are this episode."""
        d = _run(ds_mod.episode_videos, str(datasets_dir), _guard(name), episode)
        for v in d["videos"]:
            v["url"] = f"/api/datasets/{name}/videofile/{v['key']}/{v['chunk']}/{v['file']}"
        return d

    @app.get("/api/datasets/{name}/videofile/{key}/{chunk}/{file}")
    def api_video_file(name: str, key: str, chunk: int, file: int, request: Request):
        """One video file, with byte ranges: a browser cannot seek to an episode in the middle of a file without them
        (and this Starlette's FileResponse has none)."""
        path = _run(ds_mod.video_file, str(datasets_dir), _guard(name), key, chunk, file)
        size = os.path.getsize(path)
        start, end = 0, size - 1
        rng = request.headers.get("range", "")
        m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})

        def body(pos=start, left=end - start + 1):
            with open(path, "rb") as f:
                f.seek(pos)
                while left > 0:
                    chunk_ = f.read(min(1 << 18, left))
                    if not chunk_:
                        return
                    left -= len(chunk_)
                    yield chunk_
        headers = {"Accept-Ranges": "bytes", "Content-Length": str(end - start + 1), "Cache-Control": "private, max-age=3600"}
        if m and (m.group(1) or m.group(2)):
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            return StreamingResponse(body(), status_code=206, media_type="video/mp4", headers=headers)
        return StreamingResponse(body(), media_type="video/mp4", headers=headers)

    @app.post("/api/viewer/stop")
    def api_viewer_stop():
        return {"ok": True}        # v1 stopped its rerun viewer here; the replay is the browser's own video now

    @app.post("/api/datasets/{name}/annotate")
    def api_annotate(name: str, payload: dict = Body(...)):
        from . import annotations as anno
        return _run(anno.set_episode, str(datasets_dir / _guard(name)), int(payload.get("episode", 0)), payload.get("fields") or {})

    @app.post("/api/datasets/{name}/rename_task")
    def api_rename_task(name: str, payload: dict = Body(...)):
        return _run(ops_mod.rename_task, str(datasets_dir), _guard(name), payload.get("task"))

    @app.post("/api/datasets/{name}/delete_episodes")
    def api_delete_episodes(name: str, payload: dict = Body(...)):
        return _run(ops_mod.delete_episodes, str(datasets_dir), _guard(name), [int(e) for e in payload.get("episodes", [])])

    @app.post("/api/datasets/{name}/trim")
    def api_trim(name: str, payload: dict = Body(...)):
        return _run(ops_mod.trim_episode, str(datasets_dir), _guard(name), int(payload["episode"]), int(payload.get("start", 0)), payload.get("end"))

    @app.post("/api/datasets/{name}/move")
    def api_move(name: str, payload: dict = Body(...)):
        return _run(ops_mod.move_episode, str(datasets_dir), _guard(name), int(payload["episode"]), _guard(str(payload["dst"])))

    @app.post("/api/datasets/merge")
    def api_merge(payload: dict = Body(...)):
        return _run(ops_mod.merge, str(datasets_dir), [_guard(n) for n in payload.get("names", [])], _guard(str(payload.get("out_name", ""))))

    @app.post("/api/datasets/{name}/to_video")
    def api_to_video(name: str, payload: dict = Body(default={})):
        return _run(ops_mod.to_video, str(datasets_dir), _guard(name), payload.get("out_name"))

    @app.post("/api/datasets/{name}/delete")
    def api_dataset_delete(name: str, payload: dict = Body(default={})):
        return _run(ops_mod.delete_dataset, str(datasets_dir), _guard(name))

    @app.post("/api/datasets/{name}/restore")
    def api_restore(name: str):
        return _run(ops_mod.restore_backup, str(datasets_dir), _guard(name))

    @app.post("/api/datasets/{name}/rename")
    def api_rename_dataset(name: str, payload: dict = Body(...)):
        return _run(ops_mod.rename_dataset, str(datasets_dir), _guard(name), _guard(str(payload.get("new_name", ""))))

    @app.post("/api/datasets/sync")
    def api_datasets_sync(payload: dict = Body(default={})):
        """Sync datasets between the robot and the GPU box: the GPU box pulls the robot's copy ({name} for one, none
        for all of them). Pressed on the robot's console, the request is handed to the GPU box's manager, which pulls."""
        name = str(payload.get("name") or "").strip() or None
        if name:
            _guard(name)
        if not ros:                                   # this is the GPU box (no ROS bridge): pull
            return _run(ops_mod.sync_from_robot, str(datasets_dir), name)
        import urllib.error
        import urllib.request
        url = f"http://{rd_config.get('gpu.ip')}:{int(rd_config.get('gpu.ports.manager', 8081))}/api/datasets/sync"
        req = urllib.request.Request(url, data=json.dumps({"name": name}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                return {**json.loads(r.read()), "via": url}
        except urllib.error.HTTPError as e:
            raise HTTPException(502, f"the GPU box's manager refused: {e.read()[:200].decode(errors='ignore')}")
        except OSError as e:
            raise HTTPException(502, f"the GPU box's manager at {url} is not reachable: {e}")

    @app.post("/api/datasets/add")
    def api_add(payload: dict = Body(...)):
        # the page sends {remote, source, as_name}; this passed `name=`, a keyword add_dataset does not have, so every
        # import from the robot failed with a TypeError (found by the first end-to-end check, 2026-11-12)
        return _run(ops_mod.add_dataset, str(datasets_dir), source=payload.get("source") or None,
                    remote=payload.get("remote") or None, as_name=payload.get("as_name") or payload.get("name") or None)

    @app.post("/api/datasets/{name}/train")
    def api_train(name: str, payload: dict = Body(default={})):
        return _run(models_mod.start_training, str(Path(data_dir)), str(datasets_dir), _guard(name), str(payload.get("policy", "smolvla")),
                    int(payload.get("steps", 20000)), int(payload.get("batch_size", 64)), int(payload.get("save_freq", 2500)), bool(payload.get("dry_run", False)))

    @app.get("/api/models")
    def api_models():
        rows = models_mod.list_models(str(Path(data_dir)))
        for m in rows:                      # "-> robot" pressed and the copy still running (minutes over Wi-Fi)
            if m["name"] in pushes:
                m["sending"] = {"step": pushes[m["name"]]["step"], "seconds": round(time.time() - pushes[m["name"]]["started"])}
        return {"models": rows, "runs": checkpoints.list_runs(outputs / "train"), "served": str(checkpoints.served(outputs) or "")}

    pushes: dict = {}                       # run name -> {step, started}: copies to the robot in progress

    @app.post("/api/models/{name}/rename")
    def api_model_rename(name: str, payload: dict = Body(...)):
        return _run(models_mod.rename_model, str(Path(data_dir)), _guard(name), _guard(str(payload.get("new_name", ""))))

    @app.post("/api/models/{name}/delete")
    def api_model_delete(name: str, payload: dict = Body(default={})):
        return _run(models_mod.delete_model, str(Path(data_dir)), _guard(name))

    @app.post("/api/models/{name}/push")
    def api_model_push(name: str, payload: dict = Body(default={})):
        """GPU box: copy a run's checkpoint to the robot and, unless {serve: false}, make it the one the robot serves."""
        if name in pushes:
            raise HTTPException(409, f"{name} is already being sent to the robot")
        pushes[name] = {"step": payload.get("step") or "newest", "started": time.time()}
        try:
            out = _run(models_mod.push_checkpoint, str(Path(data_dir)), _guard(name), payload.get("step") or None, payload.get("dest") or None)
        finally:
            pushes.pop(name, None)
        if payload.get("serve", True) and not payload.get("dest") and robot_url:
            try:
                import urllib.request
                req = urllib.request.Request(f"{robot_url}/api/models/{name}/serve", json.dumps({"step": out["step"]}).encode(), {"Content-Type": "application/json"})
                out["served"] = json.loads(urllib.request.urlopen(req, timeout=10).read()).get("served")
            except Exception as e:  # noqa: BLE001  copied, but the robot's manager did not answer
                out["serve_error"] = str(e)
        return out

    @app.post("/api/models/{name}/serve")
    def api_model_serve(name: str, payload: dict = Body(default={})):
        spec = _guard(name) + (f"@{payload['step']}" if payload.get("step") else "")
        path = _run(checkpoints.resolve, spec, outputs / "train")
        checkpoints.set_served(outputs, path)
        return {"ok": True, "served": str(path)}

    @app.get("/api/evals")
    def api_evals():
        return {"evals": evals.list(), "dir": str(evals.dir)}

    @app.get("/api/skills")
    def api_skills():
        """What the robot can be asked to do and how well it does it: one record per instruction, tying its datasets,
        models, eval runs and the landmark task that asks for it (rd_manager/skills.py)."""
        from .skills import build
        ds = api_datasets()
        ms = api_models()
        out = build(ds.get("datasets") or [], ms.get("models") or [], evals.list(), _health_part(landmarks.all) or [], ms.get("served") or "")
        if ds.get("error"):
            out["error"] = ds["error"]
        return out

    @app.post("/api/evals")
    def api_eval_create(payload: dict = Body(...)):
        return _run(evals.create, _guard(str(payload.get("name", ""))), payload.get("fields") or payload)

    @app.get("/api/evals/latest")
    def api_eval_latest():
        """The newest run, for the Stream Deck's pass / fail keys: {name, created, successes, judged, ended}, or {}."""
        runs = evals.list()
        return {k: runs[0].get(k) for k in ("name", "created", "successes", "judged", "ended", "task")} if runs else {}

    @app.get("/api/evals/groups")
    def api_eval_groups():
        return {"groups": evals.groups()}

    @app.post("/api/evals/bulk_annotate")
    def api_evals_bulk(payload: dict = Body(...)):
        out = [evals.annotate(_guard(n), payload.get("fields") or {}) for n in payload.get("names", [])]
        return {"ok": True, "updated": len(out)}

    @app.post("/api/evals/{name}/annotate")
    def api_eval_annotate(name: str, payload: dict = Body(...)):
        return _run(evals.annotate, _guard(name), payload.get("fields") or payload)

    @app.post("/api/evals/{name}/rename")
    def api_eval_rename(name: str, payload: dict = Body(...)):
        return _run(evals.rename, _guard(name), _guard(str(payload.get("new_name", ""))))

    @app.post("/api/evals/{name}/delete")
    def api_eval_delete(name: str, payload: dict = Body(default={})):
        evals.delete(_guard(name))
        return {"ok": True}

    def _browser_video(src: Path) -> Path:
        """The run's video in a codec a browser plays. v1's rollouts are MPEG-4 part 2, which none does: those are
        re-encoded to H.264 once, into .web/ beside them. Anything that fails serves the file as it is."""
        try:
            import cv2
            cap = cv2.VideoCapture(str(src))
            four = int(cap.get(cv2.CAP_PROP_FOURCC))
            codec = "".join(chr((four >> (8 * i)) & 0xFF) for i in range(4)).lower()
            if codec in ("avc1", "h264", "av01", "vp09", "vp90"):
                cap.release()
                return src
            out = src.parent / ".web" / (src.stem + "_h264.mp4")
            if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
                cap.release()
                return out
            out.parent.mkdir(exist_ok=True)
            cap.release()
            tmp = out.with_suffix(".tmp.mp4")
            r = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                "-movflags", "+faststart", str(tmp)], capture_output=True, timeout=180)
            if r.returncode != 0 or not tmp.exists():       # no libx264 in this ffmpeg (the robot's): OpenCV's own H.264 writer
                cap = cv2.VideoCapture(str(src))
                fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
                size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                w = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"avc1"), fps, size)
                if not w.isOpened():
                    return src
                while True:
                    ok_, frame = cap.read()
                    if not ok_:
                        break
                    w.write(frame)
                w.release()
                cap.release()
            os.replace(tmp, out)
            return out
        except Exception:  # noqa: BLE001
            return src

    @app.get("/api/evals/{name}/video")
    def api_eval_video(name: str):
        d = evals.path(_guard(name))
        vids = sorted(d.glob("*.mp4"))
        if not vids:
            raise HTTPException(404, "no video")
        return FileResponse(_browser_video(vids[0]), media_type="video/mp4")

    @app.get("/api/evals/{name}/csv")
    def api_eval_csv(name: str):
        d = evals.path(_guard(name))
        csvs = sorted(d.glob("*.csv"))
        if not csvs:
            raise HTTPException(404, "no csv")
        return FileResponse(csvs[0], media_type="text/csv")

    # ------------------------------------------------------------------ panels: the WLED matrices (rd_manager.panels)
    panels_relay = PanelsRelay(panels_url, gap=low.panels_gap)

    @app.get("/api/panels")
    def api_panels():
        """Where the WLED is and what it is set to; the 3D page draws the pixels from /ws/panels."""
        info = panels_info(panels_url) if panels_url else None
        return {"url": slash(panels_url) if panels_url else "", "reachable": info is not None, "info": info}

    panel_fx = {}
    # the panel expressions (rd_manager/panel_show.py): shown on a trigger, and by themselves from what the bridge knows
    from .panel_show import PanelShow
    show = PanelShow(panels_url, Path(data_dir) / "panel_expressions.json", signals=(B.panel_signals if B and hasattr(B, "panel_signals") else None), log=print)
    if B and hasattr(B, "panel_signals"):
        B.panel_event, B.panel_yield = show.event, show.yield_to
        B.panel_wants = lambda name: bool(show.enabled.get(name))
    show.start()
    halt_hooks.append(lambda: show.event("stop"))

    def _wled(path: str, body: dict | None = None):
        import urllib.request
        req = urllib.request.Request(panels_url.rstrip("/") + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
        with urllib.request.urlopen(req, timeout=3.0) as r:
            return json.loads(r.read() or b"{}")

    # ---- the WLED's own settings (rd_manager/wled_control.py): the Backdoor page's WLED section
    from .wled_control import WledControl
    wled = WledControl(panels_url, Path(data_dir) / "wled.json", log=print)
    wled.start()

    @app.get("/api/wled")
    def api_wled():
        """Where the WLED is and what it is set to: power, brightness, effect, palette, colour, presets."""
        return wled.status()

    @app.post("/api/wled")
    def api_wled_set(body: dict = Body(...)):
        """{on, brightness (1-255, kept across the WLED's restarts), effect, palette, speed, intensity, color, preset}."""
        if not panels_url:
            raise HTTPException(503, "no LED panels configured")
        try:
            sent = wled.set(body)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:  # noqa: BLE001
            raise HTTPException(502, f"the WLED is not answering: {str(e)[:120]}")
        return {"ok": True, "sent": sent, **wled.status()}

    @app.post("/api/panels/heart")
    def api_panels_heart():
        """The heart on both panels for a few seconds (the one a known face gets), then back to their own effect."""
        if not panels_url:
            raise HTTPException(503, "no LED panels configured")
        return {"ok": True, "started": show.trigger("heart", 3.0)}

    @app.post("/api/panels/tree")
    def api_panels_tree(body: dict = Body(default={})):
        """A Christmas tree on both panels until switched off ({on: bool}; without it, the other of the two), its
        lights and star following what the panels' own microphone hears. Off gives the panels back to their effect."""
        if not panels_url:
            raise HTTPException(503, "no LED panels configured")
        from urllib.parse import urlparse

        from rd_face.wled_panels import WledMic, WledPanels
        running = panel_fx.get("tree")
        on = (not running) if body.get("on") is None else bool(body["on"])
        if running:                                    # always stop the one that is up: on again restarts it cleanly
            running["stop"].set()
            running["thread"].join(timeout=3)
            panel_fx["tree"] = None
        show.yield_to("the tree", bool(on))         # the tree has the panels: no expression draws over it
        audio_ok = False
        if on:
            try:
                u = urlparse(panels_url)
                panels = WledPanels(u.hostname, http_port=u.port or 80)
                panels.layout()
            except Exception as e:  # noqa: BLE001
                raise HTTPException(503, f"the LED panels are not answering: {str(e)[:120]}")
            read = close = None
            try:
                panels.sound_sync(True)               # the WLED sends what its microphone hears
                mic = WledMic(u.hostname)
                read, close = mic.read, mic.close
            except Exception:  # noqa: BLE001  no microphone data: the lights are steady
                pass
            audio_ok = read is not None
            stop = threading.Event()

            def run():
                try:
                    panels.tree_show(stop, read)
                except Exception:  # noqa: BLE001  decoration: never the console's problem
                    pass
                finally:
                    if close:
                        close()
            th = threading.Thread(target=run, daemon=True, name="panels-tree")
            th.start()
            panel_fx["tree"] = {"stop": stop, "thread": th}
        return {"ok": True, "on": on, "follows_music": audio_ok}

    def _tree_with_music():
        """The Christmas tree comes up when music starts and goes when it stops, while it is the one picked for music.
        By edges: a tree switched off by hand in the middle of a song stays off until the next one."""
        wanted = started = False
        while True:
            time.sleep(1.0)
            try:
                want = show.music == "tree" and (B.music_status() or {}).get("state") == "playing"
                if want and not wanted and not panel_fx.get("tree"):
                    api_panels_tree({"on": True})
                    started = True
                elif wanted and not want:
                    if started and panel_fx.get("tree"):
                        api_panels_tree({"on": False})
                    started = False
                wanted = want
            except Exception:  # noqa: BLE001  decoration: the panels not answering is not the console's problem
                wanted = False
    if panels_url and B and hasattr(B, "music_status"):
        threading.Thread(target=_tree_with_music, daemon=True, name="panels-tree-music").start()

    @app.post("/api/panels/sound")
    def api_panels_sound(body: dict = Body(default={})):
        """The panels' sound-reactive effect ({effect}, Waverly by default: what they show while music plays) on, or,
        when they are already showing it, back to what they showed before. {on: bool} forces one or the other."""
        if not panels_url:
            raise HTTPException(503, "no LED panels configured")
        name = str(body.get("effect") or "Waverly")
        memory = Path(data_dir) / "outputs" / "panels_before_sound.json"
        try:
            names = [str(n).strip().lower() for n in _wled("/json/effects")]
            if name.lower() not in names:
                raise HTTPException(404, f"the panels have no effect named {name}")
            fx = names.index(name.lower())
            segs = [g for g in _wled("/json/state").get("seg", []) if g.get("stop", 0) > g.get("start", 0)]
            showing = bool(segs) and all(int(g.get("fx", -1)) == fx for g in segs)
            on = (not showing) if body.get("on") is None else bool(body["on"])
            if on and not showing:
                memory.parent.mkdir(parents=True, exist_ok=True)
                memory.write_text(json.dumps({str(g["id"]): int(g.get("fx", 0)) for g in segs}))
                _wled("/json/state", {"on": True, "seg": [{"id": g["id"], "fx": fx} for g in segs]})
            elif not on and showing:
                try:
                    before = {int(k): int(v) for k, v in json.loads(memory.read_text()).items()}
                except (OSError, ValueError):
                    before = {}
                _wled("/json/state", {"seg": [{"id": g["id"], "fx": before.get(int(g["id"]), 0)} for g in segs]})
            return {"ok": True, "on": on, "effect": name}
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, f"the LED panels are not answering: {str(e)[:120]}")

    @app.websocket("/ws/panels")
    async def ws_panels(socket: WebSocket):
        await socket.accept()
        await panels_relay.join(socket)
        try:
            while True:
                await socket.receive_text()                 # nothing is expected; this notices the close
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            panels_relay.leave(socket)

    # ------------------------------------------------------------------ the WebSocket: live data, 5 Hz
    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        try:
            while True:
                live_map_tick()
                if B:
                    from .ros_bridge import SCAN_TOPICS
                    B.touch(*SCAN_TOPICS)      # an open Live page shows the laser scans
                msg = {"t": time.time(), "pose": pose(), "ros": ros_status(), "ros_up": ros_up(), "map_rev": mapview.rev, "mapping": state["mapping"],
                       "nav": {k: v for k, v in (B.nav.items() if B else []) if k in ("goal", "polygons")}, "goal_state": B.nav_goal if B else {},
                       "route": runner.state, "policy": B.policy_feedback if B else {}, "speaking": B.speaking if B else False,
                       "voice": B.voice if B else {}, "stream": B.stream_state if B else "", "hand": B.hand_state if B else [],
                       "scans": {k: v for k, v in (B.scans.items() if B else []) if time.time() - v["t"] < 3.0}}
                slim = low.on
                if slim:
                    msg["scans"] = thin_scans(msg["scans"])
                msg["low_data"] = slim
                await socket.send_text(json.dumps(msg))
                await asyncio.sleep(TELEMETRY_S if slim else 0.2)
        except (WebSocketDisconnect, RuntimeError):
            return

    return app


def _route_action(bridge, act) -> tuple[bool, str]:
    s = act.spec
    if act.kind == "pause":
        time.sleep(float(s.get("pause", 0.0)))
        return True, "paused"
    if bridge is None:
        return False, "no ROS"
    if act.kind == "say":
        return (lambda r: (r["ok"], r["message"]))(bridge.say(str(s.get("say", "")), wait=True))
    if act.kind == "vla":
        r = bridge.run_policy(task=str(s.get("task", "")), checkpoint=str(s.get("vla", "")), max_seconds=float(s.get("seconds") or 120),
                              done_when=str(s.get("done") or ""), still_seconds=float(s.get("still") or 0), record=bool(s.get("record", False)),
                              home_first=bool(s.get("home", True)), max_steps=int(s.get("steps") or 0))
        return r["ok"], r["message"]
    return False, f"unknown action {act.kind}"
