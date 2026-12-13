# rd_manager

The one console: FastAPI + rclpy in one process. Every v1 page behind one port (8092 on the robot, 8081 on
the GPU box): the Live map with the drive pad and HALT, the 3D view, the route editor and runner, Maps
(SLAM new / continue, drawing editor, activate), Landmarks and their tasks, Folks, Panels (what the LED
matrices show), Services (supervisor), the arm / hand / policy page, datasets, models, evals, training.

```
manager --port 8092                  # the robot (ROS bridge on, supervisor on :9999)
manager --port 8081 --no-ros --robot-url http://192.168.11.80:8092     # the GPU box: data tabs here, robot tabs point at the robot
ros2 launch rd_manager manager.launch.py sim_mode:=true                # the rig
```

| Piece | Does | From v1 |
|---|---|---|
| `server.py` | every route; `/ws` streams pose / nav / scans at 5 Hz | `webui/server.py` + `route_editor.py`'s HTTP |
| `ros_bridge.py` | the live state (TF, scans, costmaps, cameras as JPEG, people, hand, speech) and the actions (drive, HALT, goals, GoToLandmark, Wave, RunPolicy, Say, ArmPower, volume, SLAM save) | `route_editor.py`'s ROS thread + proxies to five servers |
| `routes.py` | the route format and the runner over FollowWaypoints + RunPolicy / Say | `path.py` |
| `supervisor.py` | supervisord over XML-RPC, the ordered base restart, the activity log; a fake supervisord for the rig | `webui/server.py` |
| `grids.py`, `capture.py` | map / costmap PNGs, the stitched landmark photo | `route_editor.py` |
| `panels.py` | the Panels tab's server side: `/api/panels` (the WLED's matrix, segments and effects from its JSON API) and `/ws/panels`, one shared connection to the WLED's live pixel stream relayed to every open tab (the WLED serves a single live client); the address is robot.yaml `panels`, `--panels-url` overrides | `webui/server.py` (2026-11-09, v1's last change) |
| `panel_show.py` | plays the panel expressions (`rd_face/panel_art.py`) as WLED realtime UDP: on a trigger, and by themselves from what the bridge knows (voice state, the wheels' command, the battery, music, a drive or an arm task ending: `choose`, `ActionWatch`). The stop sign follows the collision monitor's stop polygon: the bridge counts the monitor's own scans inside the polygon from its parameter file, in the robot's frame, standing or driving (`stop_polygon`, `scan_points`, `count_inside`). The arrows run at one speed and fade through a reversal (`ArrowMotion`). A switch per expression in `panel_expressions.json` on the data disk; the disco ball starts off, since the panels already run a sound effect while music plays. It steps aside for the face's heart and the Christmas tree. `/api/expressions` lists face, panels and tail for the Backdoor page, `/api/expressions/enable` and `/trigger` switch and show them, `/api/panels/expressions/<name>.png` is the thumbnail |
| `wled_control.py` | the WLED controller's own settings over its JSON API: power, the global (master) brightness, effect, palette, speed, intensity, colour, presets. The brightness set here is kept in `<data>/wled.json` and put back once after each restart of the WLED, which otherwise comes up in its boot preset | `GET/POST /api/wled`; the Backdoor page's WLED section, with a link to the WLED's own page |
| `low_data.py` | low-data mode, for watching the robot over a phone's hotspot: one switch (Backdoor, Low Data; `/api/low_data`), kept in `<data>/low_data.json`. On, camera streams go out at 3 frames a second, 400 pixels wide; a lidar cloud is 1,500 points at most; the LED panel picture 2 frames a second; and the Live page, told by `/api/tf`, asks less often (the robot's joints twice a second, not 15 times). It changes what is sent, not what the robot uses: the bridge's own pictures and `/cam/<name>.jpg` stay full size. `provision/tools/measure_data.py` counts what a Live page and a camera use, in GB an hour; not yet measured on the robot. |
| `stacks.py` | where the console's own time goes: `GET /api/debug/stacks?seconds=5` watches every thread and gives each one's share of a core and the lines it was on most |
| `health.py` | the robot's state in plain words for the header's indicator: one level (green, amber, red, grey) and a checklist of driving (the arm guard), arm, hand, battery, cameras, map, services and GPS, each with what is the matter, the raw message it was read from and the buttons that fix it | `GET /api/health` |
| `skills.py` | what the robot can be asked to do and how well it does it: datasets, models, eval runs and the landmark tasks tied together by the instruction they share; the deployed model is the one a landmark's task names, never a guess | `GET /api/skills` |
| `gps_track.py` | the path outdoors for Live's Outside view: east / north metres from the first usable fix, fed from `/gps/state`. The coordinates stay inside it; `/api/gps` does not hand them out either | `GET /api/gps/track`, `POST /api/gps/track/reset` |
| `geo_tiles.py` | the ground for Live's Outside view: a street map (OpenStreetMap) or an aerial picture (Esri World Imagery on the robot; the USGS National Map by default) as tiles around the robot. A page asks for a tile by its offset from an anchor only this module knows, so no coordinates or tile numbers reach a page; tiles are fetched by the console and kept in `<data>/map_tiles` (never in the repository); sources, zoom and credit in `robot.yaml` `gps.map` | `GET /api/gps/map`, `GET /api/gps/map/tile/{layer}/{rev}/{dx}/{dy}` |
| `static/halt.js` | the console's one HALT: the header button's click and Escape twice, from the console and from every page it embeds (which hide their own button there). Sent twice, the second time to the manager's other port, so a console whose requests are all waiting still stops | `POST /api/halt` |
| `static/system.css`, `static/touch.css` | what a colour means (green healthy, amber attention, red fault, grey off) and the two fonts, for the console and every page it embeds; 44 px targets on a touch screen | |
| `datasets.py`, `models.py`, `ops.py`, `annotations.py` | LeRobot datasets, training runs, episode ops. Training runs under the LeRobot venv's python (`/opt/vla/bin/python` or `$RD_VLA_PYTHON`), not the manager's own; `models.push_checkpoint` (the Models tab's "→ robot") copies a checkpoint's `pretrained_model` to the robot and has it served | `webui/` |
| `trainers/` | `train_regrasp.py` (v1's wrapper that oversamples flagged re-grasp stretches) and `hf_cache.py`, launched by file path. In their own folder because a script's folder is first on sys.path and `rd_manager/datasets.py` would shadow Hugging Face's `datasets` | `scripts/train_regrasp.py`, `ur5e_lerobot/hf_cache.py` |
| `exposure.py` | the policy cameras' exposure and white balance through v4l2-ctl: v1's auto / − / + / lock keys, all cameras or one | `sensors/cameras.py` |
| `static/pages/robot/` | the VLA Teleop tab: v1's teleop page ported (REC / SAVE / DISCARD / HOME / +GRASP, hold-to-open and close, the three cameras, dataset and task, exposure, the last episode's stars and notes, the log). It talks to `/api/teleop/config`, `/api/teleop/cmd` and the `/api/teleop/events` stream, which the server composes from rd_vla's teleop node (`/teleop/state`, `/teleop/log`), the arm's status and the cameras. New: a TELEOP ON / OFF button (nothing moves while off). FREEDRIVE, the hand's power-cycle, the crop sliders (free until the dataset has an episode, kept in `<data>/outputs/camera_squares.json`) and the brightness medians are there too. Holding the scene or side tile shows the whole upright frame with the crop drawn in (`/cam/<cam>.raw.jpg`) | `webui/static/robot`, `ur5e_lerobot/ui/webpanel.py` |
| `static/` | `index.html` + `app.js` (the manager), `pages/live.html` (2D), `pages/map3d.html` (3D, vendored three.js), `pages/backdoor.html` (dev tools), `pages/folks.html` | the v1 pages; the Robot / Routes / Folks tabs now embed this server's own pages |

Not ported: the route tools (centre / densify from `record_path.py`), the Hand tab's firmware gestures and
raw lines (the hand speaks ROS now), the rerun episode viewer.

Tests: routes / runner / supervisor / grids (units); the HTTP API without ROS through the test client
(pages, maps incl. SLAM request and the drawing save, landmarks and tasks, routes, evals, services against
the fake supervisord); a launch test with the loopback simulator, Nav2, fake cameras and the Say server:
live pose, scans, map, camera JPEGs, a landmark captured with its photo, GoToLandmark from the API,
HALT stops the drive, the drive pad, speech, the WebSocket; the Panels tab against a fake WLED (its JSON and its
pixel stream on one loopback port: the info, two tabs sharing one upstream connection, the stream handed back when
the last tab leaves). Checked read-only against the real WLED on 2026-11-09: 64x48, segments Right and Left, a 32x24
thinned preview at 19 frames a second. The Live tab's text box sends typed text to the voice
assistant exactly as if Whisper had heard it (`POST /api/voice/text` -> `/voice/text_in`, so the wake phrase applies:
"Robot Disco, what time is it") and shows what it heard and answered (`/api/voice`, timestamped).

Training path checked on the GPU box (2026-11-12, RTX 4090, the console on a spare port, `tigger_1_merged`): the Train
button's request started a 30-step SmolVLA fine-tune at batch 4 (5 to 7 steps a second), checkpoints 000015 and
000030 appeared and the Models list showed them, the checkpoint was pushed to a stand-in folder (865 MB) and
`rd_vla`'s backend resolved it there and served an action. Three faults found on the way and fixed: the launcher used
the manager's own python (no lerobot), `scripts/train_regrasp.py` did not exist in 5.0, and the dataset import passed
a keyword `add_dataset` does not have. Not yet tried: the import from the real robot and the push to it (it was off).
