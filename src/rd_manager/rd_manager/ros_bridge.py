"""The manager's ROS side: one rclpy node (own executor thread) + a TF listener, keeping the latest of
everything the pages draw and doing what the pages ask (v1 route_editor.py's ros thread, now the only one).

State for the pages: pose (map->base_footprint, fresh only), scans / clouds in the map frame, costmaps and
the nav map (latched grids), TF frames + joints for the 3D view, nav paths / goal / polygons / particles,
camera JPEGs (from rgb8 Image topics, encoded here), the face image, the Folks data (/face/people), the
hand state, the arm stream state, speaking.
Doing: drive pad (TwistStamped on /cmd_vel_web at 10 Hz, dropped when stale), HALT (cancel every nav goal,
zero velocity, streaming off, cancel the running RunPolicy / Wave / Say), nav goal (NavigateToPose) and
initial pose, GoToLandmark / Wave / RunPolicy / Say / ArmPower / go_home / stream, voice text, the Say volume
parameter, slam_toolbox save, the face topics, hand curls.
"""
from __future__ import annotations

import collections
import json
import math
import os
from collections import deque
import threading
import time
from typing import Optional

import numpy as np

SCAN_TOPICS = {"s1": "/rp_s1_lidar/scan_filtered", "s2e": "/rp_s2e_lidar/scan_filtered", "velodyne_scan": "/velodyne/scan"}
CLOUD_TOPICS = {"velodyne": "/velodyne_points"}
COSTMAP_TOPICS = {"global": "/global_costmap/costmap", "local": "/local_costmap/costmap"}
NAV_TOPICS = {"plan": "/plan", "local_plan": "/local_plan"}
POLY_TOPICS = {"stop": "/polygon_stop", "slowdown": "/polygon_slowdown", "footprint": "/local_costmap/published_footprint"}
CAMERA_TOPICS = {"scene": "/cameras/scene/image", "wrist": "/cameras/wrist/image", "side": "/cameras/side/image",
                 "realsense": "/camera/camera/color/image_raw", "face": "/face/image"}
# the policy cameras before the cut: the teleop page shows these while a tile is held, with the square drawn in
RAW_TOPICS = {"scene.raw": "/cameras/scene/image_raw", "side.raw": "/cameras/side/image_raw"}
CAMERA_LABELS = {"scene": "Scene", "wrist": "Wrist", "side": "Side", "realsense": "RealSense", "face": "Face"}
POLY_MAX_POINTS = {"stop": 3, "slowdown": 3}
FRAME_FRESH_S, FRAME_HOLD_S = 2.0, 6.0
CAM_LINGER_S = 10.0          # a camera stays subscribed this long after the last page asked for it
DEMAND_LINGER_S = 10.0       # the same for scans, clouds, costmaps, particles and joint states
SCAN_MAX_POINTS, CLOUD_MAX_POINTS, CLOUD_BIN_MAX = 720, 4000, 60000
# The two lidars the collision monitor will not let the base move without (rd_base/config/collision_monitor.yaml):
# (the key in SCAN_TOPICS, what a person calls it, its entry in robot.yaml: `enabled: false` there takes it out)
LIDARS = (("s2e", "back lidar", "sensors.rplidar_s2e"), ("s1", "front lidar", "sensors.rplidar_s1"))
CLOUD_Z = (0.05, 2.0)
DRIVE_HZ, DRIVE_STALE_S, DRIVE_MAX_VX, DRIVE_MAX_WZ, DRIVE_TURBO = 10.0, 0.4, 0.25, 0.5, 4.0   # scales + LB turbo of rd_base joystick.yaml (1.0 m/s, 2.0 rad/s)


def _yaw(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


WAKE_PHRASE = "robot disco"       # rd_voice's wake_phrases default


def with_wake_phrase(text: str) -> str:
    """The typed text as the voice assistant wants to hear it: the wake phrase first, once."""
    text = text.strip()
    return text if text.lower().startswith(WAKE_PHRASE) else f"{WAKE_PHRASE}, {text}"


def upright_with_square(rgb: np.ndarray, cam: str, squares: dict | None = None, rotate: int | None = None) -> np.ndarray:
    """A policy camera's whole frame as image_rotate turns it, at half size, with the square it cuts drawn in:
    what the operator needs to see to place a crop (v1's camera service /<cam>.raw.jpg)."""
    from rd_bringup import config
    if rotate is None:
        rotate = int((config.get(f"sensors.usb_cameras.{cam}", {}) or {}).get("rotate", 0))
    at = (squares if squares is not None else config.camera_squares()).get(cam)
    a = np.ascontiguousarray(np.rot90(rgb, {0: 0, 90: 3, 180: 2, 270: 1}[rotate % 360])[::2, ::2]).copy()
    if at is not None:
        h, w = a.shape[:2]
        side = min(h, w)
        off = int(round((max(h, w) - side) * min(max(float(at), 0.0), 1.0)))
        y0, x0 = (off, 0) if h > w else (0, off)
        t = 3
        for sl in ((slice(y0, y0 + t), slice(x0, x0 + side)), (slice(y0 + side - t, y0 + side), slice(x0, x0 + side)),
                   (slice(y0, y0 + side), slice(x0, x0 + t)), (slice(y0, y0 + side), slice(x0 + side - t, x0 + side))):
            a[sl] = (255, 200, 0)
        outside = np.ones((h, w), bool)
        outside[y0:y0 + side, x0:x0 + side] = False
        a[outside] = a[outside] // 2                 # what the policy does not see, dimmed
    return a


def encode_jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


class RosBridge:
    def __init__(self, log=print):
        self._log = log
        self.up = False
        self.status = "starting"
        # The server's hooks into the panel expressions (rd_manager/panel_show.py). They are set HERE, not with the rest
        # of the state in _subscribe: that runs seconds later on the bridge's own thread, and setting them to None there
        # wiped what the server had handed over, so no tick, cross, question mark or battery ever came up by itself and
        # the heart's turn was never kept (found 2026-12-04, when the battery picture stayed dark).
        # The same goes for the GPS's two hooks: set in _subscribe they were wiped the same way, so on the robot the
        # outdoor path never began and the ground map never got an anchor (found 2026-12-06, the first time a console
        # with a receiver behind it was asked for the map).
        self.gps_track = None                          # a GpsTrack: the outdoor path (rd_manager/gps_track.py)
        self.gps_map = None                            # a GeoTiles: the street map / aerial picture under it (rd_manager/geo_tiles.py)
        self.after_run = None                          # an AfterRun: "how did that go?" after a run or a take (rd_manager/after_run.py)
        self.panel_event = None                        # called with an expression's name (and its arguments): one of its own moments
        self.panel_yield = None                        # called with (who, seconds): somebody else has the panels
        self.panel_wants = None                        # is this expression switched on? (name) -> bool
        self.lock = threading.Lock()
        self.pose = None
        self.pose_t = 0.0
        self.scans: dict = {}
        self.lidar_seen: dict = {}                     # the collision monitor's lidars: when each last sent a scan
        self.lidar_since = None                        # since when they are listened to
        self.latest: dict = {}
        self.costmaps: dict = {}
        self.live_map: dict = {}
        self.frames: dict = {}
        self.frame_tf: dict = {}
        self.joints: dict = {}
        self.nav: dict = {}
        self.particles: list = []
        self.jpeg: dict = {}
        self.cam_median: dict = {}
        self.urdf = ""
        self.people: dict = {}
        self.hand_state: list = []
        self.stream_state = ""
        self.speaking = False
        self.arm_status: dict = {}
        self.voice: dict = {}
        self.want: dict = {"names": [], "t": 0.0}
        # the on-demand subscriptions' books exist before the ROS thread does: a page's request can arrive first, and
        # touch() / want_cam() then simply find nothing to subscribe yet (they used to raise, 122 times at one start)
        self.node = None
        self.fast = self.cams = None          # the two side nodes (see _main)
        self.cam_want: dict = {}
        self._cam_subs: dict = {}
        self._cam_lock = threading.Lock()
        self._cam_qos = self._cam_type = None
        self._demand: dict = {}
        self._demand_lock = threading.Lock()
        self.want3d: dict = {}
        self.drive = {"vx": 0.0, "wz": 0.0, "t": 0.0, "n": 0}
        self.published: dict = {}
        self.tf_debug: dict = {}
        self.nav_goal: dict = {"active": False, "status": "", "feedback": {}}
        self._nav_handle = None
        self._task_handle = None
        self._wave_handle = None
        self._say_handle = None
        self.policy_feedback: dict = {}
        self.nav2_active = False

    # ---- lifecycle
    def start(self) -> None:
        threading.Thread(target=self._main, daemon=True, name="ros-bridge").start()

    def _main(self):
        try:
            import rclpy
            from rclpy.node import Node
            from tf2_ros import Buffer, TransformListener
        except Exception as e:  # noqa: BLE001
            self.status = f"no rclpy ({type(e).__name__})"
            return
        try:
            from rclpy.signals import SignalHandlerOptions
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        except (ImportError, TypeError):
            rclpy.init()
        self.rclpy = rclpy
        self.node = Node("rd_manager")
        tf_node = Node("rd_manager_tf")
        # Two small nodes beside the main one, each with a thread of its own. rclpy builds its wait set afresh for
        # every message, out of everything the node holds, and the main node holds some seventy subscriptions and
        # clients: a message cost it about 3 ms, a third of a core for the hundred a second it hears with nobody
        # watching (measured on the Orin, 2026-12-13). The topics that send many a second (the lidars, the tags, the
        # hand, the velocity commands, whatever a page asks for) wait in a set of a few, and so do the cameras, whose
        # pictures take a few milliseconds each to pack and must not hold the others up.
        # The side nodes carry nothing they do not need in that set: no parameter services, and no watch on each
        # subscription for a publisher with settings that do not match (the main node's keep theirs).
        self.fast, self.cams = (Node(name, start_parameter_services=False) for name in ("rd_manager_fast", "rd_manager_cams"))
        self.heard = {}                         # topic -> messages handled since the start (GET /api/debug/stacks)
        for n in (self.node, tf_node, self.fast, self.cams):
            n.create_subscription = self._counting(n.create_subscription, bare=n in (self.fast, self.cams))
        self.buf = Buffer(cache_time=rclpy.duration.Duration(seconds=30.0))
        TransformListener(self.buf, tf_node, spin_thread=True)
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
        self.cb = ReentrantCallbackGroup()
        self._subscribe()
        ex = MultiThreadedExecutor(num_threads=4)
        ex.add_node(self.node)
        side = []
        for node in (self.fast, self.cams):
            side.append(SingleThreadedExecutor())
            side[-1].add_node(node)

        def spin(ex=ex):
            # Subscriptions and clients come and go with the pages (touch, want_cam, set_camera_square), from other
            # threads. rclpy raises InvalidHandle out of spin() when one is destroyed while the wait set is being
            # built, and the thread used to end there: every topic froze, the pages kept their last frame
            # (2026-11-13). The entity is gone by the next pass, so spinning again is the whole recovery.
            from rclpy._rclpy_pybind11 import InvalidHandle
            while rclpy.ok():
                try:
                    ex.spin()
                except InvalidHandle:
                    continue
                except Exception as e:  # noqa: BLE001  a dead spin thread is a dead manager: log it and go on
                    print(f"[rd_manager] spin: {type(e).__name__}: {e}", flush=True)
                    time.sleep(0.1)

        threading.Thread(target=spin, daemon=True, name="rd_manager-spin").start()
        for one, name in zip(side, ("fast", "cams")):
            threading.Thread(target=spin, args=(one,), daemon=True, name=f"rd_manager-spin-{name}").start()
        threading.Thread(target=self._drive_loop, daemon=True, name="drive-pad").start()
        self.up = True
        self.status = "waiting for TF map->base_footprint"
        self._loop()

    def _counting(self, create, bare=False):
        """node.create_subscription, with every message counted by topic: what the executor's time goes on is how
        many messages it handles (each one costs a pass of rclpy's wait loop), and this says which topics send them.
        `bare`: without rclpy's own event watch on the subscription, which is one more thing to wait on each."""
        def create_subscription(msg_type, topic, callback, *args, **kwargs):
            if bare and "event_callbacks" not in kwargs:
                from rclpy.event_handler import SubscriptionEventCallbacks
                kwargs["event_callbacks"] = SubscriptionEventCallbacks(use_default_callbacks=False)

            def counted(msg, _cb=callback, _topic=str(topic)):
                self.heard[_topic] = self.heard.get(_topic, 0) + 1
                return _cb(msg)
            return create(msg_type, topic, counted, *args, **kwargs)
        return create_subscription

    def _subscribe(self):
        from action_msgs.srv import CancelGoal
        from geometry_msgs.msg import PolygonStamped, PoseStamped, PoseWithCovarianceStamped, TwistStamped
        from nav2_msgs.action import NavigateToPose, FollowWaypoints
        from nav_msgs.msg import OccupancyGrid, Path
        from rclpy.action import ActionClient
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from sensor_msgs.msg import Image, JointState, LaserScan, PointCloud2
        from std_msgs.msg import Bool, Float32, Float32MultiArray, String
        from std_srvs.srv import SetBool, Trigger
        from rd_interfaces.action import GoToLandmark, RunPolicy, Say, Wave
        from rd_interfaces.srv import ArmPower
        n, f = self.node, self.fast                 # f: the topics that send many messages a second (see _main)
        latched = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        best = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        keep = lambda name: (lambda m: self.latest.__setitem__(name, m))  # noqa: E731
        # The heavy and the fast topics are subscribed only while a page asks for what they feed (touch()), and for
        # DEMAND_LINGER_S after. Taken all the time, the Velodyne cloud alone was 7 MB/s into this process and the
        # manager held most of a core with nobody looking (2026-11-10).
        for name, topic in SCAN_TOPICS.items():
            self._on_demand(name, LaserScan, topic, qos_profile_sensor_data, keep(name), forget=lambda nm=name: self.latest.pop(nm, None))
        # Is each of the collision monitor's lidars still sending? Listened to all the time, but unread (raw): the
        # health list says why the base will not move when one goes quiet (the back lidar, 2026-12-07).
        for key, _label, _cfg in LIDARS:
            f.create_subscription(LaserScan, SCAN_TOPICS[key], lambda _m, k=key: self.lidar_seen.__setitem__(k, time.time()),
                                  qos_profile_sensor_data, raw=True)
        self.lidar_since = time.time()
        for name, topic in CLOUD_TOPICS.items():
            self._on_demand(name, PointCloud2, topic, qos_profile_sensor_data, keep(name), forget=lambda nm=name: self.latest.pop(nm, None))
        for name, topic in COSTMAP_TOPICS.items():
            self._on_demand("costmap:" + name, OccupancyGrid, topic, latched,
                            (lambda nm: (lambda m: self.costmaps.__setitem__(nm, {"msg": m, "t": time.time()})))(name))
        n.create_subscription(OccupancyGrid, "/map", lambda m: self.live_map.update(msg=m, t=time.time()), latched, callback_group=self.cb)
        n.create_subscription(String, "/robot_description", lambda m: setattr(self, "urdf", m.data), latched, callback_group=self.cb)
        self._on_demand("joints", JointState, "/joint_states", 10,
                        lambda m: self.joints.update({k: round(float(v), 5) for k, v in zip(m.name, m.position)}))
        for name, topic in NAV_TOPICS.items():
            f.create_subscription(Path, topic, (lambda nm: (lambda m: self.nav.__setitem__(nm, {"frame": m.header.frame_id, "t": time.time(),
                                  "pts": [[round(p.pose.position.x, 3), round(p.pose.position.y, 3), round(p.pose.position.z, 3)] for p in m.poses[::max(1, len(m.poses) // 400)]]})))(name), 10)
        n.create_subscription(PoseStamped, "/goal_pose", lambda m: self.nav.__setitem__("goal", {"frame": m.header.frame_id, "x": round(m.pose.position.x, 3), "y": round(m.pose.position.y, 3), "yaw": round(_yaw(m.pose.orientation), 4), "t": time.time()}), 10, callback_group=self.cb)
        self.polys: dict = {}
        for name, topic in POLY_TOPICS.items():
            f.create_subscription(PolygonStamped, topic, (lambda nm: (lambda m: self.polys.__setitem__(nm, m)))(name), 10)
        try:
            from nav2_msgs.msg import ParticleCloud
            self._on_demand("particles", ParticleCloud, "/particle_cloud", qos_profile_sensor_data, keep("particles"),
                            forget=lambda: self.latest.pop("particles", None))
        except Exception:  # noqa: BLE001
            pass
        # A camera is subscribed only while a page (or a landmark capture) wants it, and for CAM_LINGER_S after: the
        # bridge used to take every frame of every camera to throw it away, most of a core of deserialising (2026-11-10)
        self._cam_qos, self._cam_type = best, Image
        n.create_timer(1.0, self._cam_follow_demand, callback_group=self.cb)
        n.create_timer(1.0, self._demand_tick, callback_group=self.cb)
        n.create_subscription(String, "/face/people", lambda m: self._set_json("people", m.data), 10, callback_group=self.cb)
        f.create_subscription(Float32MultiArray, "/hand/state", lambda m: setattr(self, "hand_state", list(m.data)), 10)
        n.create_subscription(String, "/arm/stream_state", lambda m: setattr(self, "stream_state", m.data), 10, callback_group=self.cb)
        n.create_subscription(Bool, "/speaking", lambda m: setattr(self, "speaking", bool(m.data)), 10, callback_group=self.cb)
        # the speaker's level as the Say server reads it off the sink (1 Hz): without it the header's slider had no
        # value until somebody set one, and the page disables a slider with no value (the robot, 2026-11-10)
        self.volume = None
        n.create_subscription(Float32, "/audio/volume", lambda m: setattr(self, "volume", float(m.data)), 10, callback_group=self.cb)
        # the music's beat as rd_audio's tracker hears it (once a second): what the tail's sways keep time with.
        # (bpm or 0 = no steady beat, what it listens to: 1 speaker, 0 microphone, -1 silence, -2 switched off, when heard)
        from std_msgs.msg import Float64MultiArray
        self.beat = (0.0, -1.0, 0.0)
        f.create_subscription(Float64MultiArray, "/audio/beat",
                              lambda m: len(m.data) >= 3 and setattr(self, "beat", (float(m.data[0]), float(m.data[2]), time.monotonic())), 10)
        self.beat_enabled_pub = n.create_publisher(Bool, "/audio/beat_enabled", latched)       # the tracker's switch: it reads the last word said
        if getattr(self, "_beat_wanted", None) is not None:                                     # asked for before this publisher was there
            self.beat_enabled_pub.publish(Bool(data=self._beat_wanted))
        # and its mute: the header button showed only mutes made from this page, not the voice assistant's or the desktop's
        self.muted = False
        n.create_subscription(Bool, "/audio/muted", lambda m: setattr(self, "muted", bool(m.data)), 10, callback_group=self.cb)
        # the pack, from rd_base's battery_monitor (1 Hz): the header shows it on every tab
        from sensor_msgs.msg import BatteryState
        self.battery = None

        def on_battery(m):
            f = lambda x: None if x != x else round(float(x), 3)          # noqa: E731  nan -> None
            self.battery = {"present": bool(m.present), "voltage": f(m.voltage), "current": f(m.current),
                            "percentage": f(m.percentage), "temperature": f(m.temperature), "t": time.time()}
        n.create_subscription(BatteryState, "/battery", on_battery, 10, callback_group=self.cb)
        # the GPS's state in words, from rd_gps (1 Hz): the header shows the kind of fix on every tab
        self.gps = None

        def on_gps(m):
            try:
                self.gps = {**json.loads(m.data), "t": time.time()}
            except ValueError:
                return
            if self.gps_track is not None:
                self.gps_track.add(self.gps)
            if self.gps_map is not None:
                self.gps_map.note(self.gps, self.gps_track.origin() if self.gps_track is not None else None)
        n.create_subscription(String, "/gps/state", on_gps, 5, callback_group=self.cb)
        for key in ("state", "heard", "command", "reply"):   # what it heard (speech or typed), took as the command, answered
            n.create_subscription(String, f"/voice/{key}", (lambda k: lambda m: self._voice_set(k, m.data))(key), 10, callback_group=self.cb)
        # publishers
        self.goal_pub = n.create_publisher(PoseStamped, "/goal_pose", latched)
        self.init_pub = n.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.drive_pub = n.create_publisher(TwistStamped, "/cmd_vel_web", 10)
        self.halt_pubs = [n.create_publisher(TwistStamped, "/cmd_vel_joy", 10), n.create_publisher(TwistStamped, "/diff_cont/cmd_vel", 10)]
        self.say_text_pub = n.create_publisher(String, "/say_text", 10)
        self.voice_text_pub = n.create_publisher(String, "/voice/text_in", 10)
        # AprilTags in view right now (the Landmarks page's anchors, the 3D page): id -> {t, range_m}
        self.tags_seen: dict = {}
        try:
            from rd_interfaces.msg import TagDetectionArray

            # `share`: in how many of the last seconds' frames the tag was found. A tag found in one frame now and then
            # (a curled corner, 2026-12-02) is "in view" by its age alone, and is not one Teach or the corrector can use.
            frames, hits = deque(), {}

            def on_tags(m):
                now = time.time()
                frames.append(now)
                while now - frames[0] > 3.0:
                    frames.popleft()
                for d in m.detections:
                    p_ = d.pose.pose.position
                    hits.setdefault(int(d.id), deque()).append(now)
                    self.tags_seen[int(d.id)] = {"t": now, "range_m": round(math.sqrt(p_.x ** 2 + p_.y ** 2 + p_.z ** 2), 2)}
                for tid, h in list(hits.items()):
                    while h and now - h[0] > 3.0:
                        h.popleft()
                    if not h:
                        del hits[tid]
                    elif tid in self.tags_seen:
                        self.tags_seen[tid]["share"] = round(len(h) / len(frames), 2)
            f.create_subscription(TagDetectionArray, "/tags/detections", on_tags, 5)
        except ImportError:
            pass
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile
        from std_msgs.msg import Bool as _Bool
        self.mic_muted = False
        n.create_subscription(_Bool, "/voice/muted", lambda m: setattr(self, "mic_muted", bool(m.data)),
                              QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL), callback_group=self.cb)
        self.voice_task_pub = n.create_publisher(String, "/voice/run_task", 10)
        # "how did that go?": the question goes to the voice node, its answer comes back (rd_manager/after_run.py)
        self.debrief_pub = n.create_publisher(String, "/voice/debrief", 10)
        n.create_subscription(String, "/voice/debrief_result", self._on_debrief_result, 10, callback_group=self.cb)
        self.prepare_pub = n.create_publisher(String, "/vla/prepare", 5)
        # a landmark's taught view (rd_nav/taught_view.py): asked of the landmark node, which answers on view_taught
        self.teach_pub = n.create_publisher(String, "/landmarks/teach_view", 5)
        self._taught: dict = {}                  # landmark id -> (when, the node's answer)
        n.create_subscription(String, "/landmarks/view_taught", self._on_view_taught, 5, callback_group=self.cb)
        self.hand_curls_pub = n.create_publisher(Float32MultiArray, "/hand/curls", 10)
        self.hand_offsets_pub = n.create_publisher(Float32MultiArray, "/hand/offsets", 10)
        self.hand_raw_pub = n.create_publisher(String, "/hand/raw", 10)
        self.face_pubs = {k: n.create_publisher(String, f"/face/{k}", 10) for k in ("set_person_name", "forget_person", "reset_greeting", "gesture")}
        # clients
        self.cancel_clients = {a: n.create_client(CancelGoal, f"/{a}/_action/cancel_goal", callback_group=self.cb)
                               for a in ("follow_waypoints", "navigate_to_pose", "navigate_through_poses", "go_to_landmark", "navigate_with_doors")}
        self.nav_client = ActionClient(n, NavigateToPose, "navigate_to_pose", callback_group=self.cb)
        # a goal clicked on the map goes to rd_nav's own pose action when it is there (the same Nav2 goal, with the doors
        # on the route taken straight on: rd_nav/door_navigator.py), to Nav2 itself otherwise
        self.door_nav_client = ActionClient(n, NavigateToPose, "navigate_with_doors", callback_group=self.cb)
        self.waypoints_client = ActionClient(n, FollowWaypoints, "follow_waypoints", callback_group=self.cb)
        self.landmark_client = ActionClient(n, GoToLandmark, "go_to_landmark", callback_group=self.cb)
        self.wave_client = ActionClient(n, Wave, "wave", callback_group=self.cb)
        self.policy_client = ActionClient(n, RunPolicy, "run_policy", callback_group=self.cb)
        self.say_client = ActionClient(n, Say, "say", callback_group=self.cb)
        self.power_client = n.create_client(ArmPower, "/arm/power", callback_group=self.cb)
        self.stream_client = n.create_client(SetBool, "/arm/stream", callback_group=self.cb)
        self.home_client = n.create_client(Trigger, "/arm/go_home", callback_group=self.cb)
        # the arm over the footprint (rd_base/arm_guard.py): its state, the move to the travel pose, "drive anyway"
        from std_srvs.srv import SetBool as _SetBool
        self.travel_client = n.create_client(Trigger, "/arm/go_travel", callback_group=self.cb)
        from std_msgs.msg import Bool as _FreeBool
        self.freedrive = False                   # rd_arm's own word on it (/arm/freedrive_state)
        n.create_subscription(_FreeBool, "/arm/freedrive_state", lambda m: setattr(self, "freedrive", bool(m.data)), 5, callback_group=self.cb)
        self.freedrive_client = n.create_client(_SetBool, "/arm/freedrive", callback_group=self.cb)
        self.override_client = n.create_client(_SetBool, "/arm/drive_override", callback_group=self.cb)
        self.arm_guard = (None, 0.0)
        f.create_subscription(String, "/arm/footprint_state", lambda m: setattr(self, "arm_guard", (m.data, time.time())), 5)
        # the music, whatever is playing it (rd_voice: the robot's own folder or Plex): its state once a second, orders for it
        self.music = (None, 0.0)
        n.create_subscription(String, "/voice/music", lambda m: setattr(self, "music", (m.data, time.time())), 5, callback_group=self.cb)
        self.music_cmd_pub = n.create_publisher(String, "/voice/music_cmd", 10)
        # the odometry check (rd_base/odom_check.py): a measured straight run or spin, and what it proposes
        self.odom_check = (None, 0.0)
        n.create_subscription(String, "/odom_check/state", lambda m: setattr(self, "odom_check", (m.data, time.time())), 5, callback_group=self.cb)
        self.odom_check_pub = n.create_publisher(String, "/odom_check/cmd", 10)
        # the SpaceMouse teleop and its recorder (rd_vla teleop.py): its state once a second, its services
        self.teleop = None
        f.create_subscription(String, "/teleop/state", lambda m: setattr(self, "teleop", (m.data, time.time())), 10)
        self.teleop_cmd_pub = n.create_publisher(String, "/teleop/cmd", 20)
        # ---- what the panel expressions go by (rd_manager/panel_show.py): the wheels' command as asked for and as it
        # leaves the stop zone, the stop zone's verdict, every drive and arm task ending, and the face's own heart
        from .panel_show import ActionWatch
        # panel_event, panel_yield and panel_wants are set in __init__: the server hands them over at once, long before this runs
        self.wheel_cmd = self.raw_cmd = (0.0, 0.0, 0.0)          # (forward m/s, turn rad/s, when)
        self.collision = (0, 0.0)                      # (nav2 CollisionMonitorState action_type: 1 = stop, when)
        self._stop_poly = None                         # the monitor's stop polygon from its parameter file, read on first use
        self._stop_zone = (None, 0.0)                  # (lidar points inside it, when counted)
        self._stop_seen = 0.0                          # when it last held enough points to stop for
        self._scan_seen: dict = {}                     # scan name -> when its last message came
        self._scan_mounts: dict = {}                   # scan frame -> (translation, quaternion) in the polygon's frame
        self.wheel_half = 0.2                          # m from the robot's middle to a wheel: only which way each side moves is used
        self._action_watch = ActionWatch()
        self._last_active = time.time()
        self._wheels_moved = 0.0                       # when a wheel was last told to turn
        try:
            from action_msgs.msg import GoalStatusArray
            from geometry_msgs.msg import TwistStamped
            from std_msgs.msg import Float32 as _Seconds
            f.create_subscription(TwistStamped, "/diff_cont/cmd_vel", lambda m: setattr(self, "wheel_cmd", (m.twist.linear.x, m.twist.angular.z, time.time())), 5)
            f.create_subscription(TwistStamped, "/cmd_vel_raw", lambda m: setattr(self, "raw_cmd", (m.twist.linear.x, m.twist.angular.z, time.time())), 5)
            for action in ("go_to_landmark", "navigate_with_doors", "follow_waypoints", "navigate_to_pose", "run_policy"):
                n.create_subscription(GoalStatusArray, f"/{action}/_action/status", (lambda a: lambda m: self._on_action_status(a, m))(action), 10, callback_group=self.cb)
            n.create_subscription(_Seconds, "/face/heart", lambda m: self.panel_yield and self.panel_yield("the face's heart", float(m.data) + 0.3), 5, callback_group=self.cb)
            # the arm's Count (rd_arm/wave_server.py): each number on the panels as it is said and the finger comes up
            from std_msgs.msg import String as _Cue
            f.create_subscription(_Cue, "/arm/gesture_cue", self._on_gesture_cue, 10)
            from nav2_msgs.msg import CollisionMonitorState
            f.create_subscription(CollisionMonitorState, "/collision_monitor_state", lambda m: setattr(self, "collision", (int(m.action_type), time.time())), 5)
        except Exception as e:  # noqa: BLE001 - a message package missing (the simulator's image): those expressions never fire
            self.log(f"panel expressions: {e}")
        self.teleop_log: collections.deque = collections.deque(maxlen=400)      # (seq, line) for the page's log
        self._teleop_seq = 0
        n.create_subscription(String, "/teleop/log", lambda m: self.teleop_note(m.data), 50, callback_group=self.cb)
        self.hand_open = n.create_client(Trigger, "/hand/open", callback_group=self.cb)
        self.hand_close = n.create_client(Trigger, "/hand/close", callback_group=self.cb)
        self.hand_power = n.create_client(Trigger, "/hand/power_cycle", callback_group=self.cb)     # rd_arm/freedrive.py: the tool supply off and on
        self.wink_client = n.create_client(Trigger, "/face/wink", callback_group=self.cb)
        self.slam_clients: dict = {}
        self.param_client = None
        self.nav2_active_client = n.create_client(Trigger, "/lifecycle_manager_navigation/is_active", callback_group=self.cb)
        self.nav2_active = False
        self._nav2_fut = None

    def set_beat_tracker(self, on: bool) -> None:
        """Switch rd_audio's beat tracker on or off (latched: a tracker that starts later hears it too)."""
        from std_msgs.msg import Bool
        self._beat_wanted = bool(on)
        if getattr(self, "beat_enabled_pub", None) is not None:      # else _subscribe says it once the publisher is there
            self.beat_enabled_pub.publish(Bool(data=bool(on)))

    def _set_json(self, key, text):
        try:
            setattr(self, key, json.loads(text))
        except ValueError:
            pass

    def _on_demand(self, key: str, msg_type, topic: str, qos, callback, forget=None) -> None:
        self._demand[key] = {"type": msg_type, "topic": topic, "qos": qos, "cb": callback, "forget": forget, "sub": None, "t": 0.0}

    def lidar_state(self) -> list:
        """[{key, name, topic, age, listening_s}] for the lidars the base waits for: `age` is how long ago the last scan
        came (None: none yet), `listening_s` how long this console has been listening."""
        from rd_bringup import config
        now = time.time()
        out = []
        for key, label, cfg in LIDARS:
            try:
                if not (config.get(cfg) or {}).get("enabled", True):
                    continue
            except Exception:  # noqa: BLE001
                pass
            seen = self.lidar_seen.get(key)
            out.append({"key": key, "name": label, "topic": SCAN_TOPICS[key], "age": None if seen is None else now - seen,
                        "listening_s": 0.0 if self.lidar_since is None else now - self.lidar_since})
        return out

    def touch(self, *keys: str) -> None:
        """A page wants what these topics feed: subscribe now where it is not, and keep it for DEMAND_LINGER_S."""
        now = time.time()
        with self._demand_lock:
            for key in keys:
                d = self._demand.get(key)
                if d is None:
                    continue
                d["t"] = now
                if d["sub"] is None and self.node is not None:
                    d["sub"] = self.fast.create_subscription(d["type"], d["topic"], d["cb"], d["qos"])

    def _demand_tick(self):
        now = time.time()
        if now - self.want["t"] < 3.0:                      # /api/scans names what it shows
            self.touch(*self.want["names"])
        if now - self.want3d.get("particles", 0.0) < 3.0:
            self.touch("particles")
        with self._demand_lock:
            for d in self._demand.values():
                if d["sub"] is not None and now - d["t"] > DEMAND_LINGER_S:
                    self.fast.destroy_subscription(d["sub"])
                    d["sub"] = None
                    if d["forget"]:
                        d["forget"]()                       # a scan nobody refreshes must not be shown as the scan

    def want_cam(self, name: str) -> None:
        """A page is looking at this camera: subscribe now if it is not, and keep it for CAM_LINGER_S."""
        if name not in CAMERA_TOPICS and name not in RAW_TOPICS:
            return
        self.cam_want[name] = time.time()
        if self.node is None or self._cam_type is None:
            return
        with self._cam_lock:
            if name not in self._cam_subs:
                self._cam_subs[name] = self.cams.create_subscription(
                    self._cam_type, {**CAMERA_TOPICS, **RAW_TOPICS}[name], (lambda m, nm=name: self._on_image(nm, m)), self._cam_qos)

    def _cam_follow_demand(self):
        now = time.time()
        with self._cam_lock:
            for name in [n for n in self._cam_subs if now - self.cam_want.get(n, 0.0) > CAM_LINGER_S]:
                self.cams.destroy_subscription(self._cam_subs.pop(name))

    def cam_alive(self, name: str) -> bool:
        """Is the camera there: a frame in the last 3 s, or (not being watched) a publisher on its topic."""
        if time.time() - (self.jpeg.get(name) or {}).get("seen", 0.0) < 3.0:
            return True
        return name in CAMERA_TOPICS and self.node.count_publishers(CAMERA_TOPICS[name]) > 0

    def fresh_frames(self, names, timeout: float = 4.0, fresh_s: float = 1.5) -> None:
        """Want these cameras and wait until each has a frame newer than fresh_s (a landmark photo), or the timeout."""
        end = time.time() + timeout
        while True:
            for nm in names:
                self.want_cam(nm)
            now = time.time()
            if all(now - (self.jpeg.get(nm) or {}).get("t", 0.0) < fresh_s for nm in names) or now > end:
                return
            time.sleep(0.1)

    def _on_image(self, name, m):
        # encode only what is being watched (the pages ask for a JPEG / stream first) and at most 10 Hz
        now = time.time()
        if now - self.cam_want.get(name, 0.0) > 5.0 and name != "face":
            self.jpeg.setdefault(name, {"data": b"", "t": 0.0, "seen": 0.0})["seen"] = now
            return
        e = self.jpeg.get(name)
        if e and now - e["t"] < 0.1:
            return
        try:
            data = np.frombuffer(bytes(m.data), dtype=np.uint8)
            if m.encoding in ("rgb8", "bgr8"):
                a = data.reshape(m.height, m.step // 3, 3)[:, :m.width, :]
                rgb = a if m.encoding == "rgb8" else a[..., ::-1]
            else:
                return
            if name in RAW_TOPICS:
                rgb = upright_with_square(rgb, name.split(".")[0])
            self.jpeg[name] = {"data": encode_jpeg(rgb), "t": now, "seen": now, "w": m.width, "h": m.height}
            if now - self.cam_median.get(name, (0, 0.0))[1] > 1.0:       # how bright the frame is, for the exposure keys (target ~120)
                self.cam_median[name] = (int(np.median(rgb[::8, ::8].mean(axis=2))), now)
        except Exception as ex:  # noqa: BLE001
            self.status = f"{name}: {ex}"

    # ---- helpers
    def tf2d(self, frame: str):
        tf = self.buf.lookup_transform("map", frame, self.rclpy.time.Time())
        t, q = tf.transform.translation, tf.transform.rotation
        return t.x, t.y, t.z, _yaw(q)

    def _scan_to_map(self, m, full=False):
        try:
            tx, ty, _, yaw = self.tf2d(m.header.frame_id)
        except Exception:  # noqa: BLE001
            return None
        r = np.asarray(m.ranges, dtype=float)
        ang = m.angle_min + np.arange(len(r)) * m.angle_increment
        ok = np.isfinite(r) & (r > max(0.05, m.range_min)) & (r < min(30.0, m.range_max or 30.0))
        r, ang = r[ok], ang[ok]
        if not full and len(r) > SCAN_MAX_POINTS:
            step = int(math.ceil(len(r) / SCAN_MAX_POINTS))
            r, ang = r[::step], ang[::step]
        px, py = r * np.cos(ang), r * np.sin(ang)
        pts = np.stack([tx + px * math.cos(yaw) - py * math.sin(yaw), ty + px * math.sin(yaw) + py * math.cos(yaw)], 1)
        return pts if full else np.round(pts, 3).tolist()

    def _cloud_to_map(self, m):
        from sensor_msgs_py import point_cloud2 as pc2
        try:
            tx, ty, tz, yaw = self.tf2d(m.header.frame_id)
        except Exception:  # noqa: BLE001
            return None
        arr = pc2.read_points(m, field_names=("x", "y", "z"), skip_nans=True)
        if len(arr) == 0:
            return []
        pts = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(float)
        z = pts[:, 2] + tz
        pts = pts[(z > CLOUD_Z[0]) & (z < CLOUD_Z[1])]
        if len(pts) > CLOUD_MAX_POINTS:
            pts = pts[:: int(math.ceil(len(pts) / CLOUD_MAX_POINTS))]
        c, s = math.cos(yaw), math.sin(yaw)
        return np.round(np.stack([tx + pts[:, 0] * c - pts[:, 1] * s, ty + pts[:, 0] * s + pts[:, 1] * c], 1), 3).tolist()

    @staticmethod
    def inside_count(pts, poly) -> int:
        if pts is None or len(pts) == 0 or len(poly) < 3:
            return 0
        x, y = pts[:, 0], pts[:, 1]
        inside = np.zeros(len(pts), dtype=bool)
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            cond = (y1 > y) != (y2 > y)
            with np.errstate(divide="ignore", invalid="ignore"):
                xi = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1
            inside ^= cond & (x < xi)
        return int(inside.sum())

    # ---- the loop (5 Hz scans / frames, 10 Hz pose)
    def _loop(self):
        rclpy = self.rclpy
        last_scan = 0.0
        frames_listed_t, frame_names = 0.0, []
        frame_fresh: dict = {}
        scan_full: dict = {}
        nav2_t = 0.0
        while True:
            time.sleep(0.05)
            now = time.time()
            if now - nav2_t > 2.0:                       # is Nav2 up? (the lifecycle manager's is_active)
                nav2_t = now
                if self._nav2_fut is not None and self._nav2_fut.done():
                    r = self._nav2_fut.result()
                    self.nav2_active = bool(r and r.success)
                    self._nav2_fut = None
                if self._nav2_fut is None:
                    from std_srvs.srv import Trigger
                    if self.nav2_active_client.service_is_ready():
                        self._nav2_fut = self.nav2_active_client.call_async(Trigger.Request())
                    else:
                        self.nav2_active = False
            if now - last_scan > 0.2:
                last_scan = now
                wanted = set(self.want["names"]) if now - self.want["t"] < 3.0 else set()
                scans = dict(self.scans)
                for name, m in list(self.latest.items()):
                    if name not in SCAN_TOPICS and name not in CLOUD_TOPICS:
                        continue
                    try:
                        if name in CLOUD_TOPICS:
                            if name not in wanted:
                                continue
                            pts, topic = self._cloud_to_map(m), CLOUD_TOPICS[name]
                        else:
                            pts, topic = self._scan_to_map(m), SCAN_TOPICS[name]
                            full = self._scan_to_map(m, full=True)
                            if full is not None:
                                scan_full[name] = full
                    except Exception as e:  # noqa: BLE001
                        self.status = f"{name}: {type(e).__name__}: {str(e)[:80]}"
                        continue
                    if pts is not None:
                        scans[name] = {"points": pts, "frame": m.header.frame_id, "topic": topic, "t": now}
                self.scans = scans
                for entry in list(self.costmaps.values()):
                    fr = entry["msg"].header.frame_id
                    if fr and fr != "map":
                        try:
                            tx, ty, _, yaw = self.tf2d(fr)
                            self.frame_tf[fr] = (tx, ty, yaw)
                        except Exception:  # noqa: BLE001
                            pass
                if now - frames_listed_t > 2.0:
                    frames_listed_t = now
                    try:
                        import yaml
                        frame_names = sorted((yaml.safe_load(self.buf.all_frames_as_yaml()) or {}).keys())
                    except Exception:  # noqa: BLE001
                        frame_names = []
                fr = {"map": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]}
                prev = self.frames
                ros_now = self.node.get_clock().now().nanoseconds * 1e-9   # ROS time (= sim time under use_sim_time): TF stamps are ROS time, never wall time
                dbg = {"frames_in_buffer": len(frame_names), "t": round(now, 1)}
                for a, b, key in (("odom", "base_footprint", "odom_base_age_s"), ("map", "odom", "map_odom_age_s")):
                    try:
                        tf = self.buf.lookup_transform(a, b, rclpy.time.Time())
                        dbg[key] = round(ros_now - (tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9), 2)
                    except Exception as e:  # noqa: BLE001
                        dbg[key] = str(e)[:80]
                self.tf_debug = dbg
                for f in frame_names:
                    try:
                        tf = self.buf.lookup_transform("map", f, rclpy.time.Time())
                        if ros_now - (tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9) > FRAME_FRESH_S:
                            raise RuntimeError("stale")
                        t, q = tf.transform.translation, tf.transform.rotation
                        fr[f] = [round(t.x, 4), round(t.y, 4), round(t.z, 4), round(q.x, 5), round(q.y, 5), round(q.z, 5), round(q.w, 5)]
                        frame_fresh[f] = now
                    except Exception:  # noqa: BLE001
                        if f in prev and now - frame_fresh.get(f, 0.0) < FRAME_HOLD_S:
                            fr[f] = prev[f]
                self.frames = fr
                polys_out = {}
                for pname, pm in list(self.polys.items()):
                    f2 = (0.0, 0.0, 0.0) if pm.header.frame_id in ("", "map") else self.frames.get(pm.header.frame_id)
                    if f2 is None:
                        continue
                    if len(f2) == 7:
                        f2 = (f2[0], f2[1], math.atan2(2 * (f2[6] * f2[5] + f2[3] * f2[4]), 1 - 2 * (f2[4] ** 2 + f2[5] ** 2)))
                    tx, ty, yaw = f2
                    c, s = math.cos(yaw), math.sin(yaw)
                    polys_out[pname] = {"frame": pm.header.frame_id,
                                        "pts": [[round(tx + p.x * c - p.y * s, 3), round(ty + p.x * s + p.y * c, 3)] for p in pm.polygon.points]}
                for pname, pg in polys_out.items():
                    if pname in POLY_MAX_POINTS:
                        cnt = sum(self.inside_count(pts, pg["pts"]) for pts in scan_full.values())
                        pg.update(inside=cnt, max_points=POLY_MAX_POINTS[pname], triggered=cnt > POLY_MAX_POINTS[pname])
                self.nav["polygons"] = polys_out
                pc = self.latest.get("particles")
                if pc is not None and now - self.want3d.get("particles", 0) < 3.0:
                    ps = pc.particles
                    self.particles = [[round(p.pose.position.x, 3), round(p.pose.position.y, 3), round(_yaw(p.pose.orientation), 3)]
                                      for p in ps[::max(1, len(ps) // 1500)]]
            try:
                tf = self.buf.lookup_transform("map", "base_footprint", rclpy.time.Time())
                ros_now = self.node.get_clock().now().nanoseconds * 1e-9       # ROS time: = sim time under use_sim_time (Isaac), wall time otherwise
                age = ros_now - (tf.header.stamp.sec + tf.header.stamp.nanosec * 1e-9)
                if age > FRAME_FRESH_S:
                    raise RuntimeError(f"stale TF ({age:.0f} s old)")
                t, q = tf.transform.translation, tf.transform.rotation
                self.pose = {"x": round(t.x, 4), "y": round(t.y, 4), "yaw": round(_yaw(q), 4)}
                self.pose_t = now
                self.status = "ok"
            except Exception as e:  # noqa: BLE001
                if now - self.pose_t > FRAME_HOLD_S:
                    self.status = f"no live map->base_footprint: {e}" if "stale" in str(e) else "no map->base_footprint (localization not running or not initialised)"

    def pose_fresh(self):
        return self.pose if time.time() - self.pose_t < FRAME_HOLD_S else None

    def frame(self, parent: str, child: str) -> tuple | None:
        """Where `child` is in `parent` as the transforms have it now: (x, y, yaw), or None when they do not say."""
        try:
            from rclpy.time import Time
            tf = self.buf.lookup_transform(parent, child, Time())
        except Exception:  # noqa: BLE001
            return None
        t = tf.transform.translation
        return float(t.x), float(t.y), float(_yaw(tf.transform.rotation))

    # ---- the voice assistant
    def _voice_set(self, key: str, value: str):
        self.voice[key] = value
        self.voice[key + "_t"] = time.time()          # so a page can tell a new reply from the previous one
        if key == "reply" and self.panel_event:
            from .panel_show import reply_expression
            goes_with = reply_expression(value)       # not understood: the question mark; its battery: the battery
            if goes_with:
                self.panel_event(goes_with[0], **goes_with[1])

    def _on_gesture_cue(self, msg) -> None:
        """{"gesture": "count", "n": 2, "of": 3, "seconds": 0.9}: the number goes on the panels for that long (the last
        one through the hold at the end), when the Number expression is switched on."""
        try:
            cue = json.loads(msg.data)
            n, seconds = int(cue["n"]), float(cue.get("seconds") or 0.0)
        except (ValueError, KeyError, TypeError):
            return
        if cue.get("gesture") == "count" and 1 <= n <= 3 and self.panel_event:
            self.panel_event("number", min(max(seconds, 0.3), 5.0) + 0.1, n=n)        # a tenth over: the next number replaces it, no dark frame between

    def _on_action_status(self, action: str, msg) -> None:
        what = self._action_watch.feed(action, [(bytes(s.goal_info.goal_id.uuid), int(s.status)) for s in msg.status_list])
        if what and self.panel_event:
            self.panel_event(what)

    def stop_zone(self) -> Optional[int]:
        """How many lidar points are inside the collision monitor's stop polygon now: its polygon (from its parameter
        file; as it publishes it once it has), its scans, counted in the polygon's own frame, so with or without a
        map. None: not to be told (no polygon, or no scan in the last two seconds). Asking keeps the scans
        subscribed; the count is made at most ten times a second."""
        from .panel_show import count_inside, scan_points, stop_polygon
        now = time.time()
        if now - self._stop_zone[1] < 0.1:
            return self._stop_zone[0]
        if self._stop_poly is None:
            try:
                from ament_index_python.packages import get_package_share_directory
                self._stop_poly = stop_polygon(os.path.join(get_package_share_directory("rd_base"), "config", "collision_monitor.yaml")) or {}
            except Exception:  # noqa: BLE001
                self._stop_poly = {}
        poly = self._stop_poly
        live = self.polys.get("stop")                              # the monitor's own word, when it has spoken
        frame, points = (live.header.frame_id, [[p.x, p.y] for p in live.polygon.points]) if live is not None and len(live.polygon.points) >= 3 \
            else (poly.get("frame"), poly.get("points"))
        names = [n for n, t in SCAN_TOPICS.items() if t in (poly.get("scans") or [])]
        count = None
        if points and names:
            self.touch(*names)
            for n in names:
                m = self.latest.get(n)
                if m is None:
                    continue
                if self._scan_seen.get(n, (None, 0.0))[0] is not m:
                    self._scan_seen[n] = (m, now)
                if now - self._scan_seen[n][1] > 2.0:              # the lidar has gone quiet: its last scan says nothing about now
                    continue
                try:
                    mount = self._scan_mounts.get((frame, m.header.frame_id))
                    if mount is None:
                        tf = self.buf.lookup_transform(frame, m.header.frame_id, self.rclpy.time.Time())
                        t, q = tf.transform.translation, tf.transform.rotation
                        mount = self._scan_mounts[(frame, m.header.frame_id)] = ((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
                    pts = scan_points(m.ranges, m.angle_min, m.angle_increment, m.range_min, m.range_max, *mount)
                except Exception:  # noqa: BLE001 - no transform yet
                    continue
                count = (count or 0) + count_inside(pts, points)
        self._stop_zone = (count, now)
        return count

    def panel_signals(self) -> dict:
        """The robot's state as the panel expressions read it (panel_show.choose)."""
        now = time.time()
        zone = self.stop_zone() if (self.panel_wants is None or self.panel_wants("stop")) else None
        if zone is not None and zone >= int((self._stop_poly or {}).get("min_points", 4)):
            self._stop_seen = now
        v, w, t = self.wheel_cmd
        wheels = (v - w * self.wheel_half, v + w * self.wheel_half) if now - t < 0.4 else (0.0, 0.0)
        rv, rw, rt = self.raw_cmd
        asked = now - rt < 0.5 and (abs(rv) > 0.01 or abs(rw) > 0.02)
        voice = self.voice.get("state") if now - self.voice.get("state_t", 0.0) < 60.0 else "idle"
        music = (self.music_status() or {}).get("state") == "playing"
        pct = (self.battery or {}).get("percentage") if self.battery and now - self.battery.get("t", 0.0) < 30.0 else None
        try:
            teleop = bool(json.loads(self.teleop[0]).get("enabled")) if self.teleop and now - self.teleop[1] < 3.0 else False
        except (ValueError, AttributeError):
            teleop = False
        busy = (voice not in (None, "idle") or self.speaking or music or teleop or asked or any(abs(x) > 0.02 for x in wheels)
                or self._task_handle is not None or bool((self.people or {}).get("live")) or bool(getattr(self, "freedrive", False)))
        if busy:
            self._last_active = now
        # the stop sign: the stop polygon holds enough lidar points to stop for (held a second, so a count at the
        # edge does not flicker), or the monitor itself says it is stopping a command
        blocked = now - self._stop_seen < 1.0 or (asked and self.collision[0] == 1)
        if any(abs(x) > 0.02 for x in wheels):
            self._wheels_moved = now
        # "moving" outlasts a pause of the command by 0.7 s: the arrows stay through a stop-and-go instead of blinking
        return {"blocked": blocked, "stop_zone": zone, "voice": voice, "wheels": wheels, "moving": now - self._wheels_moved < 0.7, "battery": pct, "music": music,
                "idle_for": now - self._last_active}

    def voice_text(self, text: str) -> dict:
        """The Live tab's text box: the text reaches rd_voice on /voice/text_in as a Whisper transcript would, with
        the wake phrase put in front (typing to the robot is already addressing it); listeners = 0 means the voice
        assistant is not running."""
        from std_msgs.msg import String
        text = with_wake_phrase(text)
        self.voice_text_pub.publish(String(data=text))
        return {"ok": True, "text": text, "listeners": self.voice_text_pub.get_subscription_count()}

    # ---- the drive pad
    def _drive_loop(self):
        from geometry_msgs.msg import TwistStamped
        period, zeros_left = 1.0 / DRIVE_HZ, 0
        while True:
            d = self.drive
            fresh = d["t"] and (time.time() - d["t"]) <= DRIVE_STALE_S
            msg = TwistStamped()
            msg.header.stamp = self.node.get_clock().now().to_msg()
            msg.header.frame_id = "base_link"
            if fresh and (d["vx"] or d["wz"]):
                msg.twist.linear.x, msg.twist.angular.z = float(d["vx"]), float(d["wz"])
                self.drive_pub.publish(msg)
                zeros_left = int(DRIVE_HZ * 0.3)
            elif zeros_left > 0:
                self.drive_pub.publish(msg)
                zeros_left -= 1
            time.sleep(period)

    def set_drive(self, vx: float, wz: float, turbo: bool = False, stop: bool = False) -> dict:
        if vx != vx or wz != wz:
            raise ValueError("vx and wz must be finite")
        mx, mw = DRIVE_MAX_VX * (DRIVE_TURBO if turbo else 1.0), DRIVE_MAX_WZ * (DRIVE_TURBO if turbo else 1.0)
        vx, wz = max(-mx, min(mx, vx)), max(-mw, min(mw, wz))
        d = self.drive
        d["vx"], d["wz"] = (0.0, 0.0) if stop else (vx, wz)
        d["t"] = 0.0 if stop else time.time()
        d["n"] += 1
        return {"ok": True, "vx": d["vx"], "wz": d["wz"], "max": [mx, mw], "stop": stop}

    # ---- doing things
    def halt(self) -> list:
        from action_msgs.srv import CancelGoal
        from geometry_msgs.msg import TwistStamped
        from std_srvs.srv import SetBool
        did = []
        cancelled = [a for a, cl in self.cancel_clients.items() if cl.service_is_ready() and cl.call_async(CancelGoal.Request())]
        did.append(f"nav goals cancelled ({', '.join(cancelled) or 'none active'})")
        for h, label in ((self._task_handle, "policy run"), (self._wave_handle, "wave"), (self._say_handle, "speech")):
            if h is not None:
                try:
                    h.cancel_goal_async()
                    did.append(f"{label} cancelled")
                except Exception:  # noqa: BLE001
                    pass
        if self.stream_client.service_is_ready():
            self.stream_client.call_async(SetBool.Request(data=False))
            did.append("arm streaming off")
        if self.odom_check_state().get("busy"):
            from std_msgs.msg import String
            self.odom_check_pub.publish(String(data='{"cmd": "stop"}'))
            did.append("odometry check stopped")
        zero = TwistStamped()
        zero.header.frame_id = "base_link"
        for _ in range(6):
            zero.header.stamp = self.node.get_clock().now().to_msg()
            for pub in self.halt_pubs:
                pub.publish(zero)
            time.sleep(0.05)
        did.append("zero velocity sent")
        self.drive.update(vx=0.0, wz=0.0, t=0.0)
        self.published = {"type": "halt", "did": did, "t": time.time()}
        return did

    def arm_guard_state(self) -> dict:
        """{running, known, outside, locked, part, by_m, override_s, note}: running false = no guard (the rig, or it is off)."""
        raw, t = self.arm_guard
        if raw is None or time.time() - t > 2.0:
            return {"running": False, "locked": False}
        try:
            return {"running": True, **json.loads(raw)}
        except ValueError:
            return {"running": False, "locked": False}

    def music_status(self) -> dict | None:
        """{source, state, artist, title} from the voice assistant, which knows what is playing; None when it is not
        saying (the assistant is down: the caller may still ask Plexamp itself)."""
        raw, t = self.music
        if raw is None or time.time() - t > 3.5:
            return None
        try:
            return dict(json.loads(raw))
        except ValueError:
            return None

    def music_cmd(self, action: str) -> None:
        from std_msgs.msg import String
        self.music_cmd_pub.publish(String(data=action))

    def odom_check_state(self) -> dict:
        """The odometry check's state (rd_base/odom_check.py): running false = no check (the base unit is down)."""
        raw, t = self.odom_check
        if raw is None or time.time() - t > 2.0:
            return {"running": False, "lines": ["The odometry check is not running (is the base unit up?)."]}
        try:
            return {"running": True, **json.loads(raw)}
        except ValueError:
            return {"running": False, "lines": []}

    def odom_check_cmd(self, body: dict) -> dict:
        """One command to the check: straight {distance, speed}, spin {turns, speed}, taped {value | source: lidar}, apply, reset, stop."""
        if body.get("cmd") not in ("straight", "spin", "taped", "apply", "reset", "stop"):
            raise ValueError(f"unknown command {body.get('cmd')!r}")
        if not self.odom_check_state().get("running"):
            raise RuntimeError("the odometry check is not running (is the base unit up?)")
        from std_msgs.msg import String
        self.odom_check_pub.publish(String(data=json.dumps(body)))
        return {"ok": True}

    def end_freedrive(self) -> str:
        """Out of freedrive when the arm is in it: Home and Stow pressed on the page are a word to move the arm, and the
        arm refuses a move while it can be moved by hand. "" when there was nothing to end."""
        from std_srvs.srv import SetBool
        if not self.freedrive:
            return ""
        if not self.freedrive_client.wait_for_service(timeout_sec=2.0):
            return "freedrive is on and rd_arm's /arm/freedrive is not there"
        r = self.freedrive_client.call(SetBool.Request(data=False))
        end = time.time() + 2.0
        while r.success and self.freedrive and time.time() < end:
            time.sleep(0.05)
        return "freedrive was on: switched off" if r.success else f"freedrive is on and would not go off: {r.message}"

    def stow_arm(self) -> dict:
        """The arm to its travel pose (a planned move), then what the guard says."""
        r = self.call_trigger(self.travel_client, timeout=3.0)
        end = time.time() + 4.0
        while r.get("success") and time.time() < end and self.arm_guard_state().get("locked"):
            time.sleep(0.1)
        return {**r, "guard": self.arm_guard_state()}

    def drive_override(self, on: bool) -> dict:
        from std_srvs.srv import SetBool
        if not self.override_client.wait_for_service(timeout_sec=2.0):
            return {"success": False, "message": "no /arm/drive_override service (is the base unit's arm guard running?)"}
        r = self.override_client.call(SetBool.Request(data=bool(on)))
        return {"success": r.success, "message": r.message}

    def publish_goal(self, x: float, y: float, yaw: float) -> dict:
        from geometry_msgs.msg import PoseStamped
        from nav2_msgs.action import NavigateToPose
        g0 = self.arm_guard_state()
        if g0.get("locked"):            # the base would not move: the arm goes to its travel pose first
            if not g0.get("known", True):
                raise RuntimeError(f"the base is locked: {g0.get('note') or 'the arm position is not known'}")
            r = self.stow_arm()
            if not r.get("success") or r["guard"].get("locked"):
                raise RuntimeError(f"the arm could not be stowed for the drive: {r.get('message')}")
        g = PoseStamped()
        g.header.frame_id = "map"
        g.header.stamp = self.node.get_clock().now().to_msg()
        g.pose.position.x, g.pose.position.y = float(x), float(y)
        g.pose.orientation.z, g.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.goal_pub.publish(g)
        client = self.door_nav_client if self.door_nav_client.server_is_ready() else self.nav_client
        if client.server_is_ready():
            fut = client.send_goal_async(NavigateToPose.Goal(pose=g), feedback_callback=lambda fb: self.nav_goal.__setitem__(
                "feedback", {"distance_remaining": round(fb.feedback.distance_remaining, 2), "recoveries": fb.feedback.number_of_recoveries}))
            fut.add_done_callback(self._nav_sent)
        self.published = {"type": "goal", "x": x, "y": y, "yaw": yaw, "t": time.time()}
        return self.published

    def _nav_sent(self, fut):
        h = fut.result()
        self._nav_handle = h if h.accepted else None
        self.nav_goal.update(active=bool(h.accepted), status="accepted" if h.accepted else "rejected")
        if h.accepted:
            h.get_result_async().add_done_callback(lambda r: self.nav_goal.update(active=False, status=f"ended {r.result().status}"))

    def initialpose_listeners(self) -> int:
        """How many nodes listen for a pose on /initialpose (AMCL, once it is up)."""
        return self.init_pub.get_subscription_count()

    def publish_initialpose(self, x: float, y: float, yaw: float, std_xy: float = 0.5, std_yaw: float = 0.2617) -> dict:
        """A pose for AMCL. The standard deviations are how sure it is: the defaults are a click on the map (half a
        metre, 15 degrees); a pose the robot itself had a moment ago is given back much tighter."""
        from geometry_msgs.msg import PoseWithCovarianceStamped
        ip = PoseWithCovarianceStamped()
        ip.header.frame_id = "map"
        ip.pose.pose.position.x, ip.pose.pose.position.y = float(x), float(y)
        ip.pose.pose.orientation.z, ip.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        cov = [0.0] * 36
        cov[0] = cov[7] = float(std_xy) ** 2
        cov[35] = float(std_yaw) ** 2
        ip.pose.covariance = cov
        self.init_pub.publish(ip)
        self.published = {"type": "initialpose", "x": x, "y": y, "yaw": yaw, "t": time.time()}
        return self.published

    def _call_action(self, client, goal, timeout: float, keep: str, feedback=None) -> tuple[bool, str, object]:
        if not client.wait_for_server(timeout_sec=3.0):
            return False, "the server is not running", None
        fut = client.send_goal_async(goal, feedback_callback=feedback)
        t0 = time.monotonic()
        while not fut.done():
            if time.monotonic() - t0 > 10:
                return False, "no answer from the server", None
            time.sleep(0.05)
        h = fut.result()
        if not h.accepted:
            return False, "rejected (busy)", None
        setattr(self, keep, h)
        try:
            res = h.get_result_async()
            while not res.done():
                if time.monotonic() - t0 > timeout:
                    h.cancel_goal_async()
                    return False, "timed out", None
                time.sleep(0.1)
            r = res.result()
            ok = r.status == 4 and bool(getattr(r.result, "success", True))
            return ok, str(getattr(r.result, "message", "")) or f"status {r.status}", r.result
        finally:
            setattr(self, keep, None)

    def go_to_landmark(self, landmark: str, timeout: float = 300.0) -> dict:
        from rd_interfaces.action import GoToLandmark
        ok, msg, res = self._call_action(self.landmark_client, GoToLandmark.Goal(landmark=landmark), timeout, "_nav_handle")
        return {"ok": ok, "message": msg}

    def follow_waypoints(self, poses, timeout: float = 900.0) -> tuple[bool, str]:
        from geometry_msgs.msg import PoseStamped
        from nav2_msgs.action import FollowWaypoints
        goal = FollowWaypoints.Goal()
        for x, y, yaw in poses:
            p = PoseStamped()
            p.header.frame_id = "map"
            p.header.stamp = self.node.get_clock().now().to_msg()
            p.pose.position.x, p.pose.position.y = float(x), float(y)
            p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            goal.poses.append(p)
        ok, msg, res = self._call_action(self.waypoints_client, goal, timeout, "_nav_handle",
                                         feedback=lambda fb: self.nav_goal.__setitem__("feedback", {"waypoint": fb.feedback.current_waypoint}))
        if res is not None and getattr(res, "missed_waypoints", None):
            return False, f"missed waypoints {list(res.missed_waypoints)}"
        return ok, msg

    def _on_view_taught(self, m):
        try:
            d = json.loads(m.data)
            self._taught[str(d.get("id", ""))] = (time.monotonic(), d)
        except ValueError:
            pass

    def teach_view(self, landmark_id: str, wait: float = 8.0) -> dict:
        """Have the landmark node save what the back lidar sees now as this landmark's view (the robot is standing at
        it: it was just captured there). {ok, message}; navigation not running = not taught, and said so."""
        from std_msgs.msg import String
        if self.teach_pub.get_subscription_count() == 0:
            return {"ok": False, "message": "navigation is not running: no view taught"}
        t0 = time.monotonic()
        self.teach_pub.publish(String(data=landmark_id))
        while time.monotonic() - t0 < wait:
            got = self._taught.get(landmark_id)
            if got and got[0] >= t0:
                return {"ok": bool(got[1].get("ok")), "message": str(got[1].get("message", ""))}
            time.sleep(0.05)
        return {"ok": False, "message": "the landmark node did not answer"}

    def prepare_policy(self, checkpoint: str = "") -> None:
        """An arm job is setting off for the place it runs at: the policy runner starts its server and loads this model
        while the robot drives (rd_vla's /vla/prepare). Nobody listening = the run starts the server itself, later."""
        from std_msgs.msg import String
        self.prepare_pub.publish(String(data=str(checkpoint or "")))

    def run_policy(self, task: str, checkpoint: str = "", backend: str = "", max_seconds: float = 120.0, record: bool = False,
                   landmark: str = "", done_when: str = "", still_seconds: float = 0.0, home_first: bool = True, max_steps: int = 0) -> dict:
        from rd_interfaces.action import RunPolicy
        goal = RunPolicy.Goal(task=task, checkpoint=checkpoint, backend=backend, max_seconds=float(max_seconds), max_steps=int(max_steps),
                              home_first=home_first, record=record, landmark=landmark, done_when=done_when, still_seconds=float(still_seconds))
        ok, msg, res = self._call_action(self.policy_client, goal, max_seconds + 120.0, "_task_handle",
                                         feedback=lambda fb: setattr(self, "policy_feedback", {"step": fb.feedback.step, "seconds": round(fb.feedback.seconds, 1), "phase": fb.feedback.phase}))
        out = {"ok": ok, "message": msg}
        if res is not None:
            out.update(steps=int(getattr(res, "steps", 0)), seconds=round(float(getattr(res, "seconds", 0.0)), 1), run_dir=str(getattr(res, "run_dir", "")))
        return out

    def wave(self, motion: str = "wave", return_to: str = "home", speed_scale: float = 1.0) -> dict:
        from rd_interfaces.action import Wave
        ok, msg, _ = self._call_action(self.wave_client, Wave.Goal(motion=motion, return_to=return_to, speed_scale=float(speed_scale), wiggle_fingers=True), 200.0, "_wave_handle")      # a two minute run and the way there and back
        return {"ok": ok, "message": msg}

    def say(self, text: str, wait: bool = False) -> dict:
        from std_msgs.msg import String
        from rd_interfaces.action import Say
        if not wait:
            self.say_text_pub.publish(String(data=text))
            return {"ok": True, "message": "queued"}
        ok, msg, _ = self._call_action(self.say_client, Say.Goal(text=text), 60.0, "_say_handle")
        return {"ok": ok, "message": msg}

    def arm_power(self, command: int, timeout_s: float = 60.0) -> dict:
        from rd_interfaces.srv import ArmPower
        if not self.power_client.wait_for_service(timeout_sec=2.0):
            return {"success": False, "message": "no /arm/power service"}
        r = self.power_client.call(ArmPower.Request(command=int(command), timeout_s=float(timeout_s)))
        out = {"success": r.success, "message": r.message, "robot_mode": r.robot_mode, "safety_status": r.safety_status,
               "remote_control": r.remote_control, "program_running": r.program_running}
        if command == 0:
            self.arm_status = {**out, "t": time.time()}
        return out

    def call_trigger(self, client, timeout=5.0) -> dict:
        if not client.wait_for_service(timeout_sec=timeout):
            return {"success": False, "message": f"no {client.srv_name} service"}
        r = client.call(client.srv_type.Request())      # was type(...Request)(): the metaclass, a TypeError on every hand button
        return {"success": r.success, "message": r.message}

    def teleop_state(self) -> dict:
        if not self.teleop or time.time() - self.teleop[1] > 5.0:
            return {"running": False}
        try:
            return {"running": True, **json.loads(self.teleop[0])}
        except ValueError:
            return {"running": False}

    def set_camera_square(self, cam: str, at: float) -> dict:
        """Move a policy camera's square cut live: the `square` parameter of its image_rotate node."""
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParameters
        client = self.node.create_client(SetParameters, f"/cameras/{cam}/{cam}_rotate/set_parameters", callback_group=self.cb)
        try:
            if not client.wait_for_service(timeout_sec=2.0):
                return {"success": False, "message": f"the {cam} camera's rotate node is not running"}
            r = client.call(SetParameters.Request(parameters=[Parameter(name="square", value=ParameterValue(
                type=ParameterType.PARAMETER_DOUBLE, double_value=float(at)))]))
            ok = bool(r.results and r.results[0].successful)
            return {"success": ok, "message": "" if ok else (r.results[0].reason if r.results else "no answer")}
        finally:
            self.node.destroy_client(client)

    # ---- every node's parameters, for the Backdoor's Settings section (rd_manager/param_settings.py)
    def _ask(self, srv_type, name: str, request, timeout: float = 4.0):
        """One service call that cannot hang this thread: LookupError when nobody serves it or no answer comes."""
        client = self.node.create_client(srv_type, name, callback_group=self.cb)
        try:
            if not client.wait_for_service(timeout_sec=1.0):
                raise LookupError(f"{name} is not served")
            fut = client.call_async(request)
            end = time.monotonic() + timeout
            while not fut.done():
                if time.monotonic() > end:
                    fut.cancel()
                    raise LookupError(f"{name} did not answer in {timeout:.0f} s")
                time.sleep(0.01)
            return fut.result()
        finally:
            self.node.destroy_client(client)

    def param_node_names(self) -> list:
        """The full names of the nodes on the graph, as the parameter services are addressed."""
        if self.node is None:
            return []
        return sorted({(ns.rstrip("/") + "/" + name) for name, ns in self.node.get_node_names_and_namespaces()})

    @staticmethod
    def _param_value(v):
        kind = int(v.type)
        return (kind, {1: lambda: bool(v.bool_value), 2: lambda: int(v.integer_value), 3: lambda: float(v.double_value),
                       4: lambda: str(v.string_value), 5: lambda: [int(b[0]) if isinstance(b, bytes) else int(b) for b in v.byte_array_value],
                       6: lambda: [bool(x) for x in v.bool_array_value], 7: lambda: [int(x) for x in v.integer_array_value],
                       8: lambda: [float(x) for x in v.double_array_value], 9: lambda: [str(x) for x in v.string_array_value]}.get(kind, lambda: None)())

    def param_read(self, node: str) -> list:
        """[{name, kind, value, description, read_only, range?}] of a node, asked of the node itself. LookupError when
        it does not answer (not running, or started without parameter services)."""
        from rcl_interfaces.srv import DescribeParameters, GetParameters, ListParameters
        if self.node is None:
            raise LookupError("no ROS")
        names = list(self._ask(ListParameters, f"{node}/list_parameters", ListParameters.Request(depth=0)).result.names)
        out = []
        for i in range(0, len(names), 80):
            part = names[i:i + 80]
            values = self._ask(GetParameters, f"{node}/get_parameters", GetParameters.Request(names=part)).values
            try:
                described = self._ask(DescribeParameters, f"{node}/describe_parameters", DescribeParameters.Request(names=part)).descriptors
            except LookupError:
                described = []
            for j, name in enumerate(part):
                kind, value = self._param_value(values[j]) if j < len(values) else (0, None)
                d = described[j] if j < len(described) else None
                row = {"name": name, "kind": kind, "value": value, "description": (d.description if d else "") or "", "read_only": bool(d and d.read_only)}
                if d and d.floating_point_range:
                    row["range"] = {"from": d.floating_point_range[0].from_value, "to": d.floating_point_range[0].to_value}
                elif d and d.integer_range:
                    row["range"] = {"from": d.integer_range[0].from_value, "to": d.integer_range[0].to_value}
                out.append(row)
        return out

    def param_write(self, node: str, name: str, kind: int, value) -> tuple:
        """Set one parameter on a running node: (taken, the node's reason when it was not)."""
        from rcl_interfaces.msg import Parameter, ParameterValue
        from rcl_interfaces.srv import SetParameters
        field = {1: "bool_value", 2: "integer_value", 3: "double_value", 4: "string_value", 6: "bool_array_value",
                 7: "integer_array_value", 8: "double_array_value", 9: "string_array_value"}.get(int(kind))
        if field is None:
            return False, "that kind of value cannot be set"
        try:
            r = self._ask(SetParameters, f"{node}/set_parameters",
                          SetParameters.Request(parameters=[Parameter(name=name, value=ParameterValue(type=int(kind), **{field: value}))]))
        except LookupError as e:
            return False, str(e)
        res = r.results[0] if r.results else None
        return (bool(res and res.successful), "" if res and res.successful else (res.reason if res else "no answer"))

    def debrief_send(self, msg: dict) -> None:
        from std_msgs.msg import String
        self.debrief_pub.publish(String(data=json.dumps(msg)))

    def _on_debrief_result(self, m) -> None:
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        if self.after_run is not None:
            self.after_run.result(d, self.teleop_state())

    def teleop_note(self, line: str) -> None:
        self._teleop_seq += 1
        self.teleop_log.append((self._teleop_seq, line))

    def teleop_cmd(self, name: str, args: dict | None = None) -> None:
        from std_msgs.msg import String
        self.teleop_cmd_pub.publish(String(data=json.dumps({"name": name, "args": args or {}})))

    def set_stream(self, on: bool) -> dict:
        from std_srvs.srv import SetBool
        if not self.stream_client.wait_for_service(timeout_sec=2.0):
            return {"success": False, "message": "no /arm/stream service"}
        r = self.stream_client.call(SetBool.Request(data=bool(on)))
        return {"success": r.success, "message": r.message}

    def face_params(self, names, put: dict | None = None) -> dict | None:
        """Parameters of the face node (rd_face/face_settings.py: on / off switches and texts): with `put`, those are
        set first; then {name: value} of `names` as the node has them. None = the face is not running."""
        from rcl_interfaces.msg import Parameter, ParameterValue
        from rcl_interfaces.srv import GetParameters, SetParameters
        if getattr(self, "_face_clients", None) is None:
            self._face_clients = (self.node.create_client(GetParameters, "/face/get_parameters", callback_group=self.cb),
                                  self.node.create_client(SetParameters, "/face/set_parameters", callback_group=self.cb))
        get, setp = self._face_clients
        if not get.wait_for_service(timeout_sec=1.0):
            return None
        if put:
            vals = [Parameter(name=k, value=ParameterValue(type=1, bool_value=v) if isinstance(v, bool) else ParameterValue(type=4, string_value=str(v)))
                    for k, v in put.items()]
            r = setp.call(SetParameters.Request(parameters=vals))
            bad = [k for k, res in zip(put, r.results) if not res.successful]
            if bad or len(r.results) != len(vals):
                raise RuntimeError(f"the face did not take {', '.join(bad) or 'the change'}")
        names = list(names)
        r = get.call(GetParameters.Request(names=names))
        return {k: (bool(v.bool_value) if v.type == 1 else v.string_value) for k, v in zip(names, r.values) if v.type in (1, 4)}

    def face_switch(self, name: str, on: bool | None = None) -> bool | None:
        """One on / off parameter of the face node: read it, or with `on` set it first. None = the face is not running."""
        got = self.face_params([name], None if on is None else {name: bool(on)})
        return None if got is None else got.get(name)

    def door_pass(self, on: bool | None = None) -> dict:
        """The door pass of rd_nav (doorways taken straight on): read it, or with `on` switch it for the session.
        {running, on}: running false = the landmark server is not there."""
        from rcl_interfaces.msg import Parameter, ParameterValue
        from rcl_interfaces.srv import GetParameters, SetParameters
        if getattr(self, "_door_clients", None) is None:
            self._door_clients = (self.node.create_client(GetParameters, "/go_to_landmark/get_parameters", callback_group=self.cb),
                                  self.node.create_client(SetParameters, "/go_to_landmark/set_parameters", callback_group=self.cb))
        get, put = self._door_clients
        if not get.wait_for_service(timeout_sec=1.0):
            return {"running": False, "on": False}
        if on is not None:
            r = put.call(SetParameters.Request(parameters=[Parameter(name="door_pass", value=ParameterValue(type=1, bool_value=bool(on)))]))
            if not (r.results and r.results[0].successful):
                raise RuntimeError("the landmark server did not take the setting")
        r = get.call(GetParameters.Request(names=["door_pass"]))
        return {"running": True, "on": bool(r.values and r.values[0].bool_value)}

    def door_settings(self, values: dict | None = None) -> dict | None:
        """The door pass's settings on the running landmark server (rd_nav/door_config.py names them): read them, or
        with `values` set those first. None = the server is not there."""
        from rcl_interfaces.msg import Parameter, ParameterValue
        from rcl_interfaces.srv import GetParameters, SetParameters
        from rd_nav import door_config
        self.door_pass()                              # makes the two clients
        get, put = self._door_clients
        if not get.wait_for_service(timeout_sec=1.0):
            return None
        if values:
            params = [Parameter(name=k, value=ParameterValue(type=1, bool_value=v) if isinstance(v, bool)
                                else ParameterValue(type=3, double_value=float(v))) for k, v in values.items()]
            r = put.call(SetParameters.Request(parameters=params))
            bad = [f"{p.name} ({res.reason or 'refused'})" for p, res in zip(params, r.results) if not res.successful]
            if bad:
                raise RuntimeError("the landmark server did not take " + ", ".join(bad))
        r = get.call(GetParameters.Request(names=list(door_config.KEYS)))
        out = {}
        for key, v in zip(door_config.KEYS, r.values):
            if v.type == 1:
                out[key] = bool(v.bool_value)
            elif v.type in (2, 3):
                out[key] = round(float(v.double_value if v.type == 3 else v.integer_value), 3)
        return out

    def set_volume(self, level: float) -> dict:
        from rcl_interfaces.msg import Parameter, ParameterValue
        from rcl_interfaces.srv import SetParameters
        if self.param_client is None:
            self.param_client = self.node.create_client(SetParameters, "/say_server/set_parameters", callback_group=self.cb)
        if not self.param_client.wait_for_service(timeout_sec=2.0):
            return {"ok": False, "error": "no say_server"}
        pv = ParameterValue(type=3, double_value=float(level))
        r = self.param_client.call(SetParameters.Request(parameters=[Parameter(name="volume", value=pv)]))
        return {"ok": bool(r.results and r.results[0].successful)}

    def slam_save(self, path: str, timeout: float = 60.0) -> dict:
        from slam_toolbox.srv import SaveMap, SerializePoseGraph
        if not self.slam_clients:
            self.slam_clients["save"] = self.node.create_client(SaveMap, "/slam_toolbox/save_map", callback_group=self.cb)
            self.slam_clients["serialize"] = self.node.create_client(SerializePoseGraph, "/slam_toolbox/serialize_map", callback_group=self.cb)
        res: dict = {}
        for key, req in (("save_map", SaveMap.Request()), ("serialize", SerializePoseGraph.Request())):
            cl = self.slam_clients["save" if key == "save_map" else "serialize"]
            if not cl.wait_for_service(timeout_sec=3.0):
                return {"error": f"{key}: no server (is the SLAM unit running?)"}
            if key == "save_map":
                req.name.data = path
            else:
                req.filename = path
            fut = cl.call_async(req)
            t0 = time.time()
            while not fut.done():
                if time.time() - t0 > timeout:
                    return {"error": f"{key}: no answer within {timeout:.0f} s"}
                time.sleep(0.05)
            res[key] = int(getattr(fut.result(), "result", 0))
        if res.get("save_map") not in (0, 255):
            res["error"] = f"save_map returned {res['save_map']}"
        return res

    # ---- blobs
    def cloud_bin(self, name: str, max_points: int) -> Optional[bytes]:
        m = self.latest.get(name)
        if m is None:
            return None
        if name in CLOUD_TOPICS:
            from sensor_msgs_py import point_cloud2 as pc2
            names = [f.name for f in m.fields]
            want = ["x", "y", "z"] + (["intensity"] if "intensity" in names else [])
            arr = pc2.read_points(m, field_names=want, skip_nans=True)
            arr = arr[::max(1, int(math.ceil(len(arr) / max(1, max_points))))]
            out = np.empty((len(arr), 4), np.float32)
            out[:, 0], out[:, 1], out[:, 2] = arr["x"], arr["y"], arr["z"]
            out[:, 3] = arr["intensity"] if "intensity" in want else 0.0
        else:
            r = np.asarray(m.ranges, dtype=np.float32)
            ang = (m.angle_min + np.arange(len(r)) * m.angle_increment).astype(np.float32)
            ok = np.isfinite(r) & (r > max(0.02, m.range_min)) & (r < min(60.0, m.range_max or 60.0))
            inten = np.asarray(m.intensities, dtype=np.float32) if len(m.intensities) == len(r) else np.zeros(len(r), np.float32)
            r, ang, inten = r[ok], ang[ok], inten[ok]
            out = np.stack([r * np.cos(ang), r * np.sin(ang), np.zeros_like(r), inten], 1).astype(np.float32)
            out = out[::max(1, int(math.ceil(len(out) / max(1, max_points))))]      # as the clouds: no more than was asked for
        hdr = json.dumps({"name": name, "frame": m.header.frame_id, "n": int(len(out)), "fields": ["x", "y", "z", "i"],
                          "stamp": f"{m.header.stamp.sec}.{m.header.stamp.nanosec:09d}", "tf": self.frames.get(m.header.frame_id)}).encode()
        hdr += b" " * ((-(4 + len(hdr))) % 4)
        return len(hdr).to_bytes(4, "little") + hdr + out.tobytes()
