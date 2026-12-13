"""AprilTag pose corrector (v1 apriltag_relocalizer, same math).

Watches rd_interfaces/TagDetectionArray. For every detected tag with a taught map-frame pose it works out
where the robot must be on the map and, when that disagrees with AMCL by more than a threshold, publishes
the corrected pose on /initialpose.

Services (std_srvs/Trigger):
  ~/teach_landmarks   record map->tag for every tag seen steadily over the last seconds, from the current AMCL pose,
                      save to tag_poses_file; a tag seen too rarely or not twice the same is refused, with the reason
  ~/relocalize_now    publish /initialpose from the current detections, ignoring threshold and rate limit

Math (T_a_b = pose of b in a, 4x4):  teach  T_map_tag = T_map_base . T_base_tag
                                     use    T_map_base = T_map_tag . inv(T_base_tag)
T_base_tag = TF(base <- camera) . detection pose. The camera->tag pose comes from the detection message,
never from the tag_N TF frames a detector may broadcast (they arrive after the message; v1 2026-11-01).
"""
from __future__ import annotations
from rd_bringup.process import exit_with_parent

import math
import os
import tempfile
import time
from collections import deque

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from rd_interfaces.msg import TagDetectionArray


# --- homogeneous-transform helpers (no tf_transformations dependency) ---

def quat_to_mat(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return (0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s)
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s)


def transform_to_mat(tf):
    t, q = tf.transform.translation, tf.transform.rotation
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(q.x, q.y, q.z, q.w)
    M[:3, 3] = [t.x, t.y, t.z]
    return M


def pose_to_mat(pose):
    p, q = pose.position, pose.orientation
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(q.x, q.y, q.z, q.w)
    M[:3, 3] = [p.x, p.y, p.z]
    return M


def xy_yaw_to_mat(x, y, yaw):
    M = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    M[:2, :2] = [[c, -s], [s, c]]
    M[:2, 3] = [x, y]
    return M


def face_square(M):
    """How a taught tag sits, from its pose in the map: ("wall" | "ceiling" | "floor or a table top", degrees off
    square). The tag's axes (rd_perception tag_adapter): x out of its face, y to its right, z up the paper.

    On a wall the face looks level and the paper's edges are plumb. Which edge is up does not count: a printed tag has
    no top to go by, and one stuck on a quarter or a half turn round is as square as any (2026-12-13: five of the
    home's seven read as turned so, and were called 73 to 90 degrees off; not yet checked against the walls). Flat on a ceiling or the floor the face looks straight
    down or up, and the turn in its own plane is free."""
    n_up = max(-1.0, min(1.0, float(M[2, 0])))
    tilt = math.degrees(math.asin(abs(n_up)))                     # the face's direction, from level
    flat = 90.0 - tilt                                            # ... and from straight up or down
    turn = math.degrees(math.atan2(float(M[2, 1]), float(M[2, 2])))   # the paper's turn in its own plane, from z up
    crooked = abs((turn + 45.0) % 90.0 - 45.0)                    # ... from the nearest quarter turn
    wall = max(tilt, crooked)
    if wall <= flat:
        return "wall", wall
    return ("ceiling" if n_up < 0 else "floor or a table top"), flat


def mat_to_xy_yaw(M):
    return float(M[0, 3]), float(M[1, 3]), math.atan2(M[1, 0], M[0, 0])


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def circular_mean(angles):
    return math.atan2(sum(math.sin(a) for a in angles), sum(math.cos(a) for a in angles))


class Consensus:
    """A window of (time, tag, x, y, yaw) estimates; the mean when enough of them agree. ROS-free."""

    def __init__(self, min_detections=3, window_sec=1.0, spread_xy=0.15, spread_yaw=0.10):
        self.min_detections, self.window_sec = min_detections, window_sec
        self.spread_xy, self.spread_yaw = spread_xy, spread_yaw
        self.window: deque = deque()

    def add(self, now, tag_id, x, y, yaw):
        self.window.append((now, tag_id, x, y, yaw))
        self.forget(now)

    def forget(self, now):
        """Drop what is older than the window. Every reader does this first, not only add(): a sighting must not outlive
        the window because no taught tag has been seen since. It did until 2026-11-30: the last second of a tag stayed
        here after the tag left the camera, and the robot's pose was put back where it had seen it every five seconds,
        a pose set by hand included."""
        while self.window and now - self.window[0][0] > self.window_sec:
            self.window.popleft()

    def tags(self):
        return sorted({w[1] for w in self.window})

    def estimate(self, now):
        self.forget(now)
        if len(self.window) < self.min_detections:
            return None
        xs = [w[2] for w in self.window]
        ys = [w[3] for w in self.window]
        yaws = [w[4] for w in self.window]
        mx, my, myaw = sum(xs) / len(xs), sum(ys) / len(ys), circular_mean(yaws)
        if max(math.hypot(x - mx, y - my) for x, y in zip(xs, ys)) > self.spread_xy:
            return None
        if max(abs(wrap(a - myaw)) for a in yaws) > self.spread_yaw:
            return None
        return mx, my, myaw


class Sightings:
    """The last seconds of what the camera saw: when each frame came, and each tag found in it with where it was in the
    robot's frame. ROS-free. Teach is decided from this and not from one frame: until 2026-12-02 it took the single
    latest frame, so a tag the detector found in one frame in a hundred (a curled corner) was "not in view" on most
    presses and, on the press that caught it, taught from that one poor reading."""

    def __init__(self, window_sec=2.0):
        self.window_sec = window_sec
        self.frames: deque = deque()          # when each detections message came
        self.seen: deque = deque()            # (when, tag id, T_base_tag, range m, within range)

    def frame(self, now):
        self.frames.append(now)
        self.forget(now)

    def add(self, now, tag_id, T_base_tag, range_m, in_range=True):
        self.seen.append((now, int(tag_id), T_base_tag, float(range_m), bool(in_range)))

    def forget(self, now):
        while self.frames and now - self.frames[0] > self.window_sec:
            self.frames.popleft()
        while self.seen and now - self.seen[0][0] > self.window_sec:
            self.seen.popleft()

    def by_tag(self, now) -> dict:
        """tag id -> [(T_base_tag, range m, within range), ...] of the window, oldest first."""
        self.forget(now)
        out: dict = {}
        for _, tag_id, T, r, ok in self.seen:
            out.setdefault(tag_id, []).append((T, r, ok))
        return out


def pose_apart(A, B) -> tuple:
    """How far apart two poses are: (metres, radians)."""
    c = (float(np.trace(A[:3, :3].T @ B[:3, :3])) - 1.0) / 2.0
    return float(np.linalg.norm(A[:3, 3] - B[:3, 3])), math.acos(max(-1.0, min(1.0, c)))


def steady(mats, spread_pos=0.10, spread_angle=0.20) -> tuple:
    """Of several readings of one pose: the readings that agree with the middle one, as (their mean pose, how many
    they are, the furthest any reading lies from the middle one in metres, and in radians). The middle one is the
    reading nearest all the others, so a few wild readings do not move it (a tag's angle flips between two answers
    when it is seen poorly: they must not be averaged into the taught pose, and a tag that does it much is refused)."""
    mats = list(mats)
    if not mats:
        return None, 0, 0.0, 0.0
    apart = [[pose_apart(a, b) for b in mats] for a in mats]
    cost = [sum(d / spread_pos + a / spread_angle for d, a in row) for row in apart]
    mid = int(np.argmin(cost))
    agree = [m for m, (d, a) in zip(mats, apart[mid]) if d <= spread_pos and a <= spread_angle]
    q0 = np.array(mat_to_quat(mats[mid][:3, :3]))
    q = np.zeros(4)
    for m in agree:
        qi = np.array(mat_to_quat(m[:3, :3]))
        q += qi if float(qi @ q0) >= 0.0 else -qi           # q and -q are one rotation
    q /= np.linalg.norm(q)
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(*q)
    M[:3, 3] = np.mean([m[:3, 3] for m in agree], axis=0)
    return M, len(agree), max(d for d, _ in apart[mid]), max(a for _, a in apart[mid])


def teachable(by_tag: dict, frames: int, max_range=3.0, min_sightings=5, min_share=0.3, spread_pos=0.10,
              spread_angle=0.20) -> tuple:
    """Which of the tags seen in the window can be taught. -> ({tag id: (T_base_tag, sightings that agree, range m)},
    [why each of the others cannot]). A tag is taught when it was found in enough of the frames (`min_sightings`, and
    `min_share` of them) and those sightings say the same thing."""
    good, why = {}, []
    need = max(int(min_sightings), math.ceil(min_share * frames))
    for tag_id in sorted(by_tag):
        near = [T for T, _, ok in by_tag[tag_id] if ok]
        if not near:
            r = min(r for _, r, _ in by_tag[tag_id])
            why.append(f"tag {tag_id} is {r:.1f} m from the camera, further than the {max_range:.1f} m a tag is used from: "
                       "go closer")
            continue
        T, n, off_m, off_rad = steady(near, spread_pos, spread_angle)
        if len(near) < need:
            why.append(f"tag {tag_id} was found in only {len(near)} of the last {frames} camera frames: too poor a view of "
                       "it to teach from (is it flat on its wall, lit, and whole in the picture? stand closer or squarer "
                       "to it)")
        elif n < need or n < 0.7 * len(near):
            why.append(f"tag {tag_id}: its sightings do not agree (up to {off_m * 100:.0f} cm and {math.degrees(off_rad):.0f} "
                       "deg apart): the robot has to stand still, and a tag seen poorly jumps between two angles "
                       "(stand closer or squarer to it)")
        else:
            good[tag_id] = (T, n, float(np.median([r for _, r, ok in by_tag[tag_id] if ok])))
    return good, why


def load_tag_poses(path: str) -> dict:
    """tag id -> 4x4 T_map_tag from the YAML the teach service writes."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    data = yaml.safe_load(open(path)) or {}
    for tag_id, lm in (data.get("landmarks") or data.get("tags") or {}).items():
        pos, q = lm["position"], lm["orientation"]
        M = np.eye(4)
        M[:3, :3] = quat_to_mat(q["x"], q["y"], q["z"], q["w"])
        M[:3, 3] = [pos["x"], pos["y"], pos["z"]]
        out[int(tag_id)] = M
    return out


def save_tag_poses(path: str, poses: dict) -> None:
    out = {"tags": {}}
    for tag_id, M in sorted(poses.items()):
        qx, qy, qz, qw = mat_to_quat(M[:3, :3])
        out["tags"][int(tag_id)] = {
            "position": {"x": float(M[0, 3]), "y": float(M[1, 3]), "z": float(M[2, 3])},
            "orientation": {"x": float(qx), "y": float(qy), "z": float(qz), "w": float(qw)},
        }
    header = "# Map-frame poses of AprilTag landmarks, written by tag_corrector ~/teach_landmarks.\n# Re-teach after re-mapping or moving a tag.\n"
    # write through to the real file behind a symlink install (v1 lost taught poses to a replaced symlink)
    target = os.path.realpath(path)
    d = os.path.dirname(target) or "."
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(header)
        yaml.safe_dump(out, f, sort_keys=True)
    os.chmod(tmp, 0o644)
    os.replace(tmp, target)


class TagCorrector(Node):
    def __init__(self):
        super().__init__("tag_corrector")
        dp = self.declare_parameter
        dp("detections_topic", "/tags/detections")
        dp("tag_poses_file", "")
        dp("map_frame", "map")
        dp("base_frame", "base_footprint")
        dp("max_range", 3.0)
        dp("min_detections", 3)
        dp("window_sec", 1.0)
        dp("spread_xy", 0.15)
        dp("spread_yaw", 0.10)
        dp("auto_correct", True)
        dp("position_threshold", 0.30)
        dp("yaw_threshold", 0.20)
        dp("min_interval", 5.0)
        dp("initial_pose_std_xy", 0.10)
        dp("initial_pose_std_yaw", 0.10)
        dp("max_tilt", 0.25)
        dp("teach_window", 2.0)
        dp("teach_min_sightings", 5)
        dp("teach_min_share", 0.3)
        dp("teach_spread_xyz", 0.10)
        dp("teach_spread_angle", 0.20)
        p = lambda k: self.get_parameter(k).value  # noqa: E731
        self.tag_poses_file = p("tag_poses_file")
        self.map_frame, self.base_frame = p("map_frame"), p("base_frame")
        self.max_range = float(p("max_range"))
        self.auto_correct = bool(p("auto_correct"))
        self.position_threshold, self.yaw_threshold = float(p("position_threshold")), float(p("yaw_threshold"))
        self.min_interval = float(p("min_interval"))
        self.std_xy, self.std_yaw = float(p("initial_pose_std_xy")), float(p("initial_pose_std_yaw"))
        self.max_tilt = float(p("max_tilt"))
        self.consensus = Consensus(int(p("min_detections")), float(p("window_sec")), float(p("spread_xy")), float(p("spread_yaw")))
        self.tag_poses = load_tag_poses(self.tag_poses_file)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.sightings = Sightings(float(p("teach_window")))
        self.teach_min = (int(p("teach_min_sightings")), float(p("teach_min_share")))
        self.teach_spread = (float(p("teach_spread_xyz")), float(p("teach_spread_angle")))
        self.last_correction = 0.0
        self.corrections = 0
        self.initialpose_pub = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.estimate_pub = self.create_publisher(PoseStamped, "~/estimated_pose", 10)
        self.create_subscription(TagDetectionArray, p("detections_topic"), self.on_detections, 10)
        self.create_service(Trigger, "~/teach_landmarks", self.on_teach)
        self.create_service(Trigger, "~/relocalize_now", self.on_relocalize_now)
        self.get_logger().info(f"{len(self.tag_poses)} taught tag(s) from {self.tag_poses_file or '<none>'}; "
                               f"auto_correct={self.auto_correct}, thresholds {self.position_threshold} m / "
                               f"{math.degrees(self.yaw_threshold):.0f} deg")

    # ---- TF
    def lookup(self, target, source, stamp):
        return transform_to_mat(self.tf.lookup_transform(target, source, stamp))

    def current_map_base(self):
        try:
            return self.lookup(self.map_frame, self.base_frame, Time())
        except TransformException:
            return None

    def base_from_camera(self, msg):
        cam = msg.header.frame_id
        err = None
        for stamp in (Time.from_msg(msg.header.stamp), Time()):
            try:
                return self.lookup(self.base_frame, cam, stamp)
            except TransformException as e:
                err = e
        self.get_logger().warn(f"TF {self.base_frame} <- {cam}: {err}", throttle_duration_sec=5.0)
        return None

    def tags_in(self, msg):
        """(tag id, T_base_tag, range from the camera) of every tag in a detections message."""
        if not msg.detections:
            return
        T_base_cam = self.base_from_camera(msg)
        if T_base_cam is None:
            return
        for det in msg.detections:
            pos = det.pose.pose.position
            yield det.id, T_base_cam @ pose_to_mat(det.pose.pose), math.sqrt(pos.x ** 2 + pos.y ** 2 + pos.z ** 2)

    # ---- detections
    def reload_if_changed(self) -> None:
        """Take up the taught tags again when their file changed under us (a tag deleted or edited by hand: until
        2026-11-15 that needed a restart of all of navigation, and the pose with it)."""
        if not self.tag_poses_file:
            return
        try:
            m = os.path.getmtime(self.tag_poses_file)
        except OSError:
            return
        if m != getattr(self, "_poses_mtime", None):
            if getattr(self, "_poses_mtime", None) is not None:
                self.tag_poses = load_tag_poses(self.tag_poses_file)
                self.get_logger().info(f"taught tags reloaded: {sorted(self.tag_poses)}")
            self._poses_mtime = m

    def on_detections(self, msg):
        now = time.monotonic()
        self.sightings.frame(now)
        if now - getattr(self, "_reload_checked", 0.0) > 1.0:
            self._reload_checked = now
            self.reload_if_changed()
        for tag_id, T_base_tag, range_m in self.tags_in(msg):
            self.sightings.add(now, tag_id, T_base_tag, range_m, range_m <= self.max_range)
            if range_m > self.max_range:
                continue
            T_map_tag = self.tag_poses.get(tag_id)
            if T_map_tag is None:
                self.get_logger().info(f"tag {tag_id} seen but not taught", throttle_duration_sec=10.0)
                continue
            T_map_base = T_map_tag @ np.linalg.inv(T_base_tag)
            if not self.level(T_map_base, tag_id):
                continue
            x, y, yaw = mat_to_xy_yaw(T_map_base)
            self.consensus.add(now, tag_id, x, y, yaw)
        est = self.consensus.estimate(now)
        if est is None:
            return
        x, y, yaw = est
        self.publish_estimate(x, y, yaw)
        if not self.auto_correct or now - self.last_correction < self.min_interval:
            return
        cur = self.current_map_base()
        if cur is None:
            self.get_logger().warn("no map->base TF (AMCL down?); correcting anyway", throttle_duration_sec=10.0)
            self.correct(x, y, yaw, "no AMCL pose")
            return
        cx, cy, cyaw = mat_to_xy_yaw(cur)
        dpos, dyaw = math.hypot(x - cx, y - cy), abs(wrap(yaw - cyaw))
        if dpos > self.position_threshold or dyaw > self.yaw_threshold:
            self.correct(x, y, yaw, f"off by {dpos:.2f} m / {math.degrees(dyaw):.1f} deg")

    def level(self, T, tag_id) -> bool:
        """Whether a sighting puts the robot flat on the floor. One that has it rolled or pitched is a bad reading of the
        tag (a small or dim tag's orientation flips from frame to frame), and its position and heading are as wrong
        as its tilt: it is left out. (It was only warned about until 2026-11-30, and used.)"""
        R = T[:3, :3]
        pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
        roll = math.atan2(R[2, 1], R[2, 2])
        if abs(roll) > self.max_tilt or abs(pitch) > self.max_tilt:
            self.get_logger().warn(f"tag {tag_id}: this sighting has the robot rolled / pitched {math.degrees(roll):.0f}/"
                                   f"{math.degrees(pitch):.0f} deg, ignored (a poor view of the tag; if it is always so, "
                                   "re-teach it or check the camera mount)", throttle_duration_sec=10.0)
            return False
        return True

    # ---- publishing
    def pose_msg(self, x, y, yaw):
        m = PoseWithCovarianceStamped()
        m.header.frame_id = self.map_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.pose.pose.position.x = x
        m.pose.pose.position.y = y
        m.pose.pose.orientation.z = math.sin(yaw / 2)
        m.pose.pose.orientation.w = math.cos(yaw / 2)
        cov = [0.0] * 36
        cov[0] = cov[7] = self.std_xy ** 2
        cov[35] = self.std_yaw ** 2
        m.pose.covariance = cov
        return m

    def publish_estimate(self, x, y, yaw):
        m = self.pose_msg(x, y, yaw)
        ps = PoseStamped()
        ps.header = m.header
        ps.pose = m.pose.pose
        self.estimate_pub.publish(ps)

    def correct(self, x, y, yaw, why):
        self.initialpose_pub.publish(self.pose_msg(x, y, yaw))
        self.last_correction = time.monotonic()
        self.corrections += 1
        self.get_logger().info(f"relocalized to ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f} deg) "
                               f"from tag(s) {self.consensus.tags()}: {why}")

    # ---- services
    def on_teach(self, _req, res):
        """Teach every tag the camera has seen steadily over the last seconds (Sightings), from where the robot is."""
        now = time.monotonic()
        by_tag, frames = self.sightings.by_tag(now), self.sightings.frames
        if not frames or now - frames[-1] > 1.0:
            res.message = "no detections are arriving from the camera (is perception running?)"
            return res
        T_map_base = self.current_map_base()
        if T_map_base is None:
            res.message = f"no {self.map_frame}->{self.base_frame} TF; is AMCL running and localized?"
            return res
        good, why = teachable(by_tag, len(frames), self.max_range, *self.teach_min, *self.teach_spread)
        for line in why:
            self.get_logger().info(f"not taught: {line}")
        if not good:
            res.message = "; ".join(why) or (f"no tag found in the last {self.sightings.window_sec:.0f} s "
                                             f"({len(frames)} camera frames)")
            return res
        for tag_id, (T_base_tag, _, _) in good.items():
            self.tag_poses[tag_id] = T_map_base @ T_base_tag
        taught = ", ".join(f"{t} (in {n} of {len(frames)} frames, {r:.1f} m away)" for t, (_, n, r) in good.items())
        rest = ("; not taught: " + "; ".join(why)) if why else ""
        if not self.tag_poses_file:
            res.success = True
            res.message = f"taught tag {taught} in memory only; tag_poses_file is not set{rest}"
            return res
        try:
            save_tag_poses(self.tag_poses_file, self.tag_poses)
            self._poses_mtime = os.path.getmtime(self.tag_poses_file)      # our own write is not a change to reload
        except OSError as e:
            res.message = f"taught tag {taught} but could not write {self.tag_poses_file}: {e}"
            return res
        res.success = True
        res.message = f"taught tag {taught}{rest}"
        self.get_logger().info(f"{res.message} -> {self.tag_poses_file}")
        return res

    def on_relocalize_now(self, _req, res):
        est = self.consensus.estimate(time.monotonic())
        if est is None:
            res.message = (f"need {self.consensus.min_detections} agreeing detections of a taught tag in the "
                           f"last {self.consensus.window_sec}s; have {len(self.consensus.window)}")
            return res
        self.correct(*est, "requested")
        res.success = True
        res.message = "published /initialpose"
        return res


def main():
    rclpy.init()
    exit_with_parent()   # end with the launch that started us (rd_bringup.process)
    node = TagCorrector()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
