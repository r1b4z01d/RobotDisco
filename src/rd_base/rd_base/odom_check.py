"""Odometry check: drive a measured move, compare what the wheels say with what happened, propose the correction.

Two moves, both by wheel odometry alone (nothing steers them: a drift is what is being measured):

  straight   so many metres forward or back. The truth is a tape measure (typed in afterwards); the lidars give the
             heading drift and a second opinion on the distance.            -> the two wheel radius multipliers
  spin       so many turns in place. The truth is the lidars: the scan after the spin is laid over the scan before
             it, and what is left over is the error.                         -> the wheel separation multiplier

The wheel controller (diff_drive_controller) has exactly these three multipliers. They live in a small file on the
robot's data disk (robot.yaml base.odometry_file), which base.launch.py hands to the controller: "apply" writes the
file, and the base unit has to be restarted to take it. A straight run and a spin can be done one after the other
and applied together: the spin's figure is corrected for the wheel radius change still waiting.

  sub  /odom_check/cmd     std_msgs/String  JSON: {"cmd": "straight", "distance": 2.0, "speed": 0.2}
                                                  {"cmd": "spin", "turns": 2, "speed": 0.4}        (turns < 0 = clockwise)
                                                  {"cmd": "taped", "value": 1.962}                 (the last straight)
                                                  {"cmd": "taped", "source": "lidar"}              (no tape: the lidars' figure)
                                                  {"cmd": "apply"}   {"cmd": "reset"}   {"cmd": "stop"}
  pub  /odom_check/state   std_msgs/String  JSON, 2 Hz: phase, progress, lines (what to show), proposal, live (what the
                                            wheels use), saved (what the file holds), restart_needed
  pub  cmd_vel_cal         TwistStamped     its own input of the velocity mux (below the pad and the gamepad, above
                                            navigation): the collision monitor and the arm guard still apply

The scan matching and the arithmetic are pure functions (tested).
"""
from __future__ import annotations

import json
import math
import os
import threading
import time

import numpy as np

MULTIPLIERS = ("left_wheel_radius_multiplier", "right_wheel_radius_multiplier", "wheel_separation_multiplier")


# ---- pure: scans
def scan_points(ranges, angle_min: float, angle_increment: float, r_min: float = 0.3, r_max: float = 8.0) -> np.ndarray:
    """(N, 2) points of a scan in the lidar's own frame, the unusable ranges left out."""
    r = np.asarray(ranges, dtype=float)
    a = angle_min + np.arange(len(r)) * angle_increment
    ok = np.isfinite(r) & (r > r_min) & (r < r_max)
    return np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])]


def chain_to(frames: dict, child: str, root: str = "base_link"):
    """The 4x4 transform of `child` in `root` through static transforms {child: (parent, 4x4)}; None when there is no path."""
    m, seen = np.eye(4), set()
    while child != root:
        if child not in frames or child in seen:
            return None
        seen.add(child)
        parent, t = frames[child]
        m, child = t @ m, parent
    return m


def transform_matrix(t, q) -> np.ndarray:
    """4x4 from a translation (x, y, z) and a quaternion (x, y, z, w)."""
    x, y, z, w = q
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = t
    return m


def to_base(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Scan points (N, 2) of a lidar laid on the floor plan of the base frame (a lidar mounted upside down turns over)."""
    return points @ m[:2, :2].T + m[:2, 3]


def _moved(pts: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.c_[c * pts[:, 0] - s * pts[:, 1] + x, s * pts[:, 0] + c * pts[:, 1] + y]


def match_scans(before: np.ndarray, after: np.ndarray, guess=(0.0, 0.0, 0.0), span=(0.0, 0.0, math.radians(20.0)),
                steps=(0.02, 0.05, math.radians(1.0)), tol: float = 0.05) -> dict:
    """How the lidar moved between two scans of the same room: {x, y, yaw, quality, points}.

    (x, y, yaw) is the pose of the lidar at `after` in its frame at `before`: a point seen at p_after sits at
    R(yaw) p_after + (x, y) in the `before` scan. A coarse search around `guess` (within +-span, in `steps`), then a
    least-squares refinement on the points that found a partner. quality = the share of `after` that lands within
    3 cm of `before`; under about 0.3 the answer is not to be trusted."""
    from scipy.spatial import cKDTree
    if len(before) < 30 or len(after) < 30:
        return {"x": float(guess[0]), "y": float(guess[1]), "yaw": float(guess[2]), "quality": 0.0, "points": int(min(len(before), len(after)))}
    tree = cKDTree(before)
    thin = after[::max(1, len(after) // 350)]

    def score(x, y, yaw, t=tol, pts=thin):
        d, _ = tree.query(_moved(pts, x, y, yaw), distance_upper_bound=t)
        return float(np.isfinite(d).mean())

    def axis(centre, half, step):
        n = int(round(half / step)) if step > 0 and half > 0 else 0
        return [centre + i * step for i in range(-n, n + 1)]

    best = (-1.0, guess[0], guess[1], guess[2])
    for yaw in axis(guess[2], span[2], steps[2]):
        for x in axis(guess[0], span[0], steps[0]):
            for y in axis(guess[1], span[1], steps[1]):
                s = score(x, y, yaw)
                if s > best[0]:
                    best = (s, x, y, yaw)
    _, x, y, yaw = best
    for _ in range(25):                                   # refine: partners within tol, the rigid fit to them (Kabsch)
        d, i = tree.query(_moved(after, x, y, yaw), distance_upper_bound=tol)
        ok = np.isfinite(d)
        if ok.sum() < 30:
            break
        a, b = after[ok], before[i[ok]]
        ca, cb = a.mean(0), b.mean(0)
        u, _s, vt = np.linalg.svd((a - ca).T @ (b - cb))
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:
            vt[-1] *= -1
            r = vt.T @ u.T
        nyaw = math.atan2(r[1, 0], r[0, 0])
        nx, ny = cb - r @ ca
        done = abs(nyaw - yaw) < 1e-5 and abs(nx - x) < 1e-4 and abs(ny - y) < 1e-4
        x, y, yaw = float(nx), float(ny), float(nyaw)
        if done:
            break
    return {"x": x, "y": y, "yaw": yaw, "quality": round(score(x, y, yaw, 0.03, after), 3), "points": int(len(after))}


# ---- pure: the corrections
def straight_proposal(odom_m: float, taped_m: float, drift_true_rad: float | None, drift_odom_rad: float,
                      separation_m: float, now: dict) -> dict:
    """The wheel radius multipliers after a straight run: both scale by taped / odometry; a heading drift the odometry
    did not see (the lidars did) splits them, right minus left = drift * separation / distance. `separation_m` is the
    real distance between the wheels as far as it is known."""
    scale = abs(taped_m) / abs(odom_m)
    split = 0.0                                                                  # (right - left) / their mean
    if drift_true_rad is not None and abs(taped_m) > 0.3:
        split = (drift_true_rad - drift_odom_rad) * separation_m / taped_m       # signed: backwards flips it by itself
    left = now["left_wheel_radius_multiplier"] * scale * (1.0 - split / 2.0)
    right = now["right_wheel_radius_multiplier"] * scale * (1.0 + split / 2.0)
    return {"left_wheel_radius_multiplier": round(left, 5), "right_wheel_radius_multiplier": round(right, 5),
            "scale": round(scale, 5), "split": round(split, 5)}


def spin_proposal(odom_rad: float, true_rad: float, now: dict) -> dict:
    """The wheel separation multiplier after a spin: the odometry turned odom_rad, the robot really turned true_rad.
    A robot that turned less than it thought has its wheels further apart than the controller believes."""
    ratio = abs(odom_rad) / abs(true_rad)
    return {"wheel_separation_multiplier": round(now["wheel_separation_multiplier"] * ratio, 5), "ratio": round(ratio, 5)}


def load_multipliers(path: str) -> dict:
    """The three multipliers from the calibration file; 1.0 for all three when there is no file, or it cannot be read,
    or it holds a value no calibration gives (the base must come up either way)."""
    ones = {k: 1.0 for k in MULTIPLIERS}
    try:
        import yaml
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        out = {k: float(d.get(k, 1.0)) for k in MULTIPLIERS}
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError):
        return ones
    return out if all(0.7 < v < 1.3 for v in out.values()) else ones


def save_multipliers(path: str, values: dict, note: str = "") -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("# Wheel odometry calibration (rd_base/odom_check.py): diff_drive_controller's multipliers.\n")
        f.write("# base.launch.py hands this file to the controller; the base unit must be restarted to take a change.\n")
        if note:
            f.write(f"# {note}\n")
        for k in MULTIPLIERS:
            f.write(f"{k}: {float(values.get(k, 1.0)):.5f}\n")
    os.replace(tmp, path)


def main():
    import rclpy
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage

    from rd_bringup.process import exit_with_parent

    left, right, sep = MULTIPLIERS

    class OdomCheck(Node):
        def __init__(self):
            super().__init__("odom_check")
            dp = self.declare_parameter
            dp("calibration_file", "/mnt/data/odom_calibration.yaml")
            dp("wheel_separation", 0.563)
            dp("scans", ["/rp_s2e_lidar/scan_filtered", "/rp_s1_lidar/scan_filtered"])
            dp("scan_names", ["back lidar", "front lidar"])
            dp("base_frame", "base_link")
            dp("accel", 0.25)                    # m/s^2; a spin takes 1.4 x this in rad/s^2 (the controller allows 0.45 of each)
            dp("log_file", "/mnt/data/outputs/odom_check.jsonl")
            for k in MULTIPLIERS:                # what the wheel controller was started with (base.launch.py); < 0 = read the file
                dp(k, -1.0)
            self.file = str(self.get_parameter("calibration_file").value)
            self.saved = load_multipliers(self.file)
            self.live = {k: (float(self.get_parameter(k).value) if float(self.get_parameter(k).value) > 0 else self.saved[k]) for k in MULTIPLIERS}
            self.cmd_pub = self.create_publisher(TwistStamped, "cmd_vel_cal", 10)
            self.state_pub = self.create_publisher(String, "/odom_check/state", 10)
            self.create_subscription(String, "/odom_check/cmd", self.on_cmd, 10)
            self.create_subscription(String, "/arm/footprint_state", self.on_guard, 5)
            # where the lidars sit: the static transforms only (the moving ones are the arm's, hundreds a second)
            self.frames = {}
            static = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(TFMessage, "/tf_static", self.on_static, static)
            # The odometry and the scans are listened to only while a move runs (this node idles beside the wheel
            # controller, on a busy computer), and the scans are decoded only when a look at the room is being taken.
            names = list(self.get_parameter("scan_names").value)
            self.scan_topics = {(names[i] if i < len(names) else t): t for i, t in enumerate(self.get_parameter("scans").value)}
            self.scans, self._want, self._subs = {name: [] for name in self.scan_topics}, False, []
            self.odom = None            # (x, y, yaw unwrapped, stamp), kept while a move runs
            self._yaw_last = None
            self._active = False
            self._ticks = 0
            self.guard_locked = False
            self.phase, self.progress, self.report = "idle", 0.0, ["Ready."]
            self.proposal, self.gain = {}, 1.0
            self.last_straight = None   # the last straight run, waiting for its taped distance
            self.straight_fix = None    # that run with its taped distance: what the radius multipliers come from
            self.last_spin = None       # {odom_rad, true_rad}
            self.ang_scale = 1.0        # true / odometry rotation, as far as known: centres the next spin's search
            self._stop = threading.Event()
            self._thread = None
            self.create_timer(0.25, self.publish_state)
            self.get_logger().info(f"odometry check ready; the wheels use {self.live}, {self.file} holds {self.saved}")

        # ---- inputs
        def _listen(self, on: bool):
            """Start or end listening to the wheels and the lidars. Only ever called on the executor's own thread."""
            if on and not self._subs:
                self._subs = [self.create_subscription(Odometry, "/diff_cont/odom", self.on_odom, 50)]
                for name, topic in self.scan_topics.items():
                    self._subs.append(self.create_subscription(LaserScan, topic, (lambda n: lambda raw: self._scan(n, raw))(name),
                                                               qos_profile_sensor_data, raw=True))
            elif not on and self._subs:
                for sub in self._subs:
                    self.destroy_subscription(sub)
                self._subs = []

        def _scan(self, name, raw):
            if self._want:
                buf = self.scans[name]
                buf.append(bytes(raw))
                del buf[:-12]

        def on_static(self, m: TFMessage):
            for t in m.transforms:
                tr, q = t.transform.translation, t.transform.rotation
                self.frames[t.child_frame_id] = (t.header.frame_id, transform_matrix((tr.x, tr.y, tr.z), (q.x, q.y, q.z, q.w)))

        def on_odom(self, m: Odometry):
            q = m.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            if self._yaw_last is None:
                total = yaw
            else:
                total = self.odom[2] + (yaw - self._yaw_last + math.pi) % (2 * math.pi) - math.pi
            self._yaw_last = yaw
            self.odom = (m.pose.pose.position.x, m.pose.pose.position.y, total, time.monotonic())

        def on_guard(self, m: String):
            try:
                self.guard_locked = bool(json.loads(m.data).get("locked"))
            except ValueError:
                pass

        def on_cmd(self, m: String):
            try:
                c = json.loads(m.data)
                cmd = c.get("cmd")
            except (ValueError, AttributeError):
                return
            if cmd == "stop":
                self._stop.set()
                self._drive(0.0, 0.0)
                return
            if self._thread is not None and self._thread.is_alive():
                return                                     # a move is running: only Stop is heard
            try:
                if cmd in ("straight", "spin"):
                    self._stop.clear()
                    self.odom, self._yaw_last, self._active = None, None, True
                    self._listen(True)
                    target = self.straight if cmd == "straight" else self.spin
                    self._thread = threading.Thread(target=self._guarded, args=(target, c), daemon=True, name="odom-check")
                    self._thread.start()
                elif cmd == "taped":
                    self.taped(c)
                elif cmd == "apply":
                    self.apply()
                elif cmd == "reset":
                    self.saved = {k: 1.0 for k in MULTIPLIERS}
                    save_multipliers(self.file, self.saved, "reset to 1.0 " + time.strftime("%Y-%m-%d %H:%M"))
                    self._forget()
                    self.phase, self.report = "idle", ["The file now holds 1.0 for all three."]
            except (TypeError, ValueError, OSError) as e:
                self.report = [f"Refused: {e}"]

        # ---- helpers
        def _drive(self, v: float, w: float):
            t = TwistStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = str(self.get_parameter("base_frame").value)
            t.twist.linear.x, t.twist.angular.z = float(v), float(w)
            self.cmd_pub.publish(t)

        def _forget(self):
            self.proposal, self.gain, self.last_straight, self.straight_fix, self.last_spin = {}, 1.0, None, None, None

        def restart_needed(self) -> bool:
            return any(abs(self.saved[k] - self.live[k]) > 1e-6 for k in MULTIPLIERS)

        def _still_scans(self, seconds: float = 1.2) -> dict:
            """Each lidar's median scan over a moment at rest, laid in the base frame: {name: points}. A lidar that is
            silent, or whose place on the robot is not known, is left out."""
            for buf in self.scans.values():
                buf.clear()
            self._want = True
            t0 = time.monotonic()                            # at least `seconds`; up to 4 s more for a lidar yet to be heard
            while not self._stop.is_set() and (time.monotonic() - t0 < seconds + 0.6 or
                                               (time.monotonic() - t0 < seconds + 4.6 and min(len(b) for b in self.scans.values()) < 6)):
                time.sleep(0.05)
            self._want = False
            out = {}
            for name, buf in self.scans.items():
                msgs = [deserialize_message(raw, LaserScan) for raw in list(buf)]
                if msgs:                                   # the scans of one length only (a driver may change its count)
                    n = max(set(len(m.ranges) for m in msgs), key=[len(m.ranges) for m in msgs].count)
                    msgs = [m for m in msgs if len(m.ranges) == n]
                if len(msgs) < 3:
                    self.get_logger().warn(f"{name}: silent, left out")
                    continue
                place = chain_to(self.frames, msgs[0].header.frame_id, str(self.get_parameter("base_frame").value))
                if place is None:
                    self.get_logger().warn(f"{name}: no static transform from {msgs[0].header.frame_id} to the base, left out")
                    continue
                r = np.array([np.asarray(m.ranges, dtype=float) for m in msgs])
                r[~np.isfinite(r)] = np.nan
                with np.errstate(all="ignore"):
                    med = np.nanmedian(r, axis=0)
                    seen = np.isfinite(r).mean(axis=0) >= 0.5       # a beam that returned in under half the scans is not a wall
                med = np.where(seen, np.nan_to_num(med, nan=0.0), 0.0)
                out[name] = to_base(scan_points(med, msgs[0].angle_min, msgs[0].angle_increment), place)
            return out

        def _guarded(self, target, c):
            try:
                end = time.monotonic() + 4.0                 # the wheels have only just been asked for their odometry
                while self.odom is None and time.monotonic() < end:
                    time.sleep(0.02)
                target(c)
            except Exception as e:  # noqa: BLE001
                self.phase = "aborted"
                self.report = [f"Aborted: {type(e).__name__}: {e}"]
                self.get_logger().error(self.report[0])
            finally:
                self._want = False
                for _ in range(5):
                    self._drive(0.0, 0.0)
                    time.sleep(0.05)
                self._active = False

        def _ready(self) -> bool:
            if self.restart_needed():
                self.phase, self.report = "aborted", ["The calibration file was changed and the wheels are not using it yet: restart the base first."]
            elif self.odom is None or time.monotonic() - self.odom[3] > 1.0:
                self.phase, self.report = "aborted", ["No wheel odometry (/diff_cont/odom): is the base unit up?"]
            elif self.guard_locked:
                self.phase, self.report = "aborted", ["The base is locked: the arm is outside the footprint. Stow the arm first."]
            else:
                return True
            return False

        def _move(self, reached, command, what: str, near: float) -> bool:
            """Run `command(remaining) -> (v, w)` at 20 Hz until `reached() -> (remaining, fraction)` says done. A base that
            stops within `near` of the end has arrived (what counts is what it did, not where it was sent)."""
            self.phase = "moving"
            stuck_since, last = None, self.odom[:3]
            while not self._stop.is_set():
                if time.monotonic() - self.odom[3] > 1.0:
                    self.phase, self.report = "aborted", [f"Aborted: the wheel odometry stopped arriving during the {what}."]
                    return False
                remaining, frac = reached()
                self.progress = max(0.0, min(1.0, frac))
                if remaining <= 0.0:
                    break
                self._drive(*command(remaining))
                time.sleep(0.05)
                now = self.odom[:3]
                moving = math.hypot(now[0] - last[0], now[1] - last[1]) > 0.0015 or abs(now[2] - last[2]) > 0.003
                last = now
                stuck_since = None if moving else (stuck_since or time.monotonic())
                if stuck_since and time.monotonic() - stuck_since > (1.0 if remaining < near else 4.0):
                    if remaining < near:
                        break
                    self.phase = "aborted"
                    self.report = [f"Aborted: the base stopped moving during the {what} (something in the safety zone, the arm guard, "
                                   "a hand on the gamepad, or the motors)."]
                    return False
            for _ in range(8):
                self._drive(0.0, 0.0)
                time.sleep(0.05)
            if self._stop.is_set():
                self.phase, self.report = "aborted", ["Stopped."]
                return False
            self.phase = "settling"
            time.sleep(1.2)
            return True

        def _record(self, entry: dict):
            try:
                path = str(self.get_parameter("log_file").value)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "a") as f:
                    f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "live": self.live, **entry}) + "\n")
            except OSError:
                pass

        def _propose(self):
            """The proposal from what has been measured since the wheels last changed: the straight run's two radius
            multipliers, and the spin's separation with the radius change that is still waiting counted in (larger wheels
            turn the robot further for the same encoder counts)."""
            p, gain, fix = {}, 1.0, None
            if self.straight_fix:
                gain = abs(self.straight_fix["taped_m"]) / abs(self.straight_fix["odom_m"])
            if self.last_spin:
                p[sep] = spin_proposal(self.last_spin["odom_rad"] * gain, self.last_spin["true_rad"], self.live)[sep]
            if self.straight_fix:      # a left / right difference is a drift over the real distance between the wheels
                fix = straight_proposal(**self.straight_fix, now=self.live,
                                        separation_m=float(self.get_parameter("wheel_separation").value) * p.get(sep, self.live[sep]))
                p[left], p[right] = fix[left], fix[right]
            self.proposal, self.gain = p, gain
            return fix

        def _proposal_lines(self) -> list:
            p, out = self.proposal, []
            if left in p:
                out.append(f"Proposed wheel radius multipliers: left {p[left]:.4f}, right {p[right]:.4f} (now {self.live[left]:.4f}, {self.live[right]:.4f}).")
            if sep in p:
                out.append(f"Proposed wheel separation multiplier: {p[sep]:.4f} (now {self.live[sep]:.4f})"
                           + (", with the wheel radius change above counted in." if abs(self.gain - 1.0) > 1e-5 else "."))
            if p:
                out.append("Apply writes them to the robot; the base restarts to use them. Then run both tests again to confirm.")
            elif self.restart_needed():
                out.append(f"The file holds left {self.saved[left]:.4f}, right {self.saved[right]:.4f}, separation {self.saved[sep]:.4f}; "
                           "the wheels are not using them yet: restart the base.")
            return out

        # ---- the two moves
        def straight(self, c):
            dist = float(c.get("distance", 2.0))
            vmax = max(0.08, min(0.4, abs(float(c.get("speed", 0.2)))))
            if abs(dist) < 0.3 or abs(dist) > 6.0:
                self.phase, self.report = "aborted", ["Distance must be between 0.3 and 6 metres (negative = backwards)."]
                return
            if not self._ready():
                return
            self.phase, self.progress = "measuring", 0.0
            self.report = [f"Straight {dist:+.2f} m: looking at the room before the move…"]
            before = self._still_scans()
            x0, y0, yaw0, _ = self.odom
            sign, acc = (1.0 if dist > 0 else -1.0), float(self.get_parameter("accel").value)
            t0 = time.monotonic()

            def reached():
                x, y, _yaw, _ = self.odom
                gone = math.hypot(x - x0, y - y0)
                return abs(dist) - gone, gone / abs(dist)

            def command(remaining):
                v = min(vmax, acc * (time.monotonic() - t0) + 0.05, math.sqrt(2 * acc * 0.6 * max(remaining, 0.0)) + 0.05)
                return sign * v, 0.0

            self.report = [f"Driving {dist:+.2f} m by the wheels, nothing steering…"]
            if not self._move(reached, command, "straight run", near=0.03):
                return
            x1, y1, yaw1, _ = self.odom
            odom_m = sign * math.hypot(x1 - x0, y1 - y0)
            drift_odom = yaw1 - yaw0
            self.phase = "matching"
            after = self._still_scans()
            res = {"test": "straight", "asked_m": dist, "odom_m": round(odom_m, 4), "odom_drift_deg": round(math.degrees(drift_odom), 2), "lidar": {}}
            lines = [f"Odometry: {odom_m:+.3f} m, heading change {math.degrees(drift_odom):+.2f}°."]
            lines += [f"{name.capitalize()}: no scans (or its place on the robot is not known), left out." for name in self.scans
                      if name not in before or name not in after]
            drift_true, dist_true, weight = 0.0, 0.0, 0.0
            for name in before:
                if name not in after:
                    continue
                m = match_scans(before[name], after[name], guess=(odom_m, 0.0, drift_odom),
                                span=(max(0.12, 0.12 * abs(odom_m)), 0.15, math.radians(8.0)), steps=(0.02, 0.05, math.radians(1.0)))
                res["lidar"][name] = {"x": round(m["x"], 3), "y": round(m["y"], 3), "yaw_deg": round(math.degrees(m["yaw"]), 2), "quality": m["quality"]}
                ok = m["quality"] >= 0.3
                lines.append(f"{name.capitalize()}: {m['x']:+.3f} m, sideways {m['y'] * 100:+.0f} cm, heading change {math.degrees(m['yaw']):+.2f}° "
                             f"(match {m['quality'] * 100:.0f} %{'' if ok else ': too weak to use'}).")
                if ok:
                    drift_true += m["yaw"] * m["quality"]
                    dist_true += math.hypot(m["x"], m["y"]) * m["quality"]
                    weight += m["quality"]
            res["true_drift_deg"] = round(math.degrees(drift_true / weight), 2) if weight else None
            res["lidar_m"] = round(sign * dist_true / weight, 4) if weight else None
            self.last_straight = res
            lines.append("Now tape how far the robot really moved (floor mark to the same point on the robot), type it in, and press Use.")
            self.report, self.phase, self.progress = lines, "done", 1.0
            self._record(res)

        def taped(self, c: dict):
            s = self.last_straight
            if not s:
                self.report = ["Drive a straight run first, then type in the taped distance."]
                return
            if c.get("source") == "lidar":
                if s.get("lidar_m") is None:
                    self.report = self.report + ["The lidars could not measure that run: use a tape."]
                    return
                value, how = abs(s["lidar_m"]), "By the lidars"
            else:
                value, how = abs(float(c.get("value") or 0.0)), "Taped"
            if not 0.2 < value < 8.0 or abs(value - abs(s["odom_m"])) > 0.3 * abs(s["odom_m"]):
                self.report = self.report + [f"{value:.3f} m is more than 30 % from what the odometry said ({abs(s['odom_m']):.3f} m): check the number."]
                return
            drift = math.radians(s["true_drift_deg"]) if s.get("true_drift_deg") is not None else None
            self.straight_fix = {"odom_m": s["odom_m"], "taped_m": math.copysign(value, s["odom_m"]), "drift_true_rad": drift,
                                 "drift_odom_rad": math.radians(s["odom_drift_deg"])}
            p = self._propose()
            off = (p["scale"] - 1.0) * 100
            keep = [ln for ln in self.report if not ln.startswith(("Now tape", "Taped", "By the lidars", "The two wheels", "The lidars could", "Refused"))
                    and "30 % from" not in ln]
            keep.append(f"{how} {value:.3f} m against {abs(s['odom_m']):.3f} m by odometry: the robot goes {abs(off):.1f} % "
                        f"{'further' if off > 0 else 'less far'} than its odometry says.")
            if abs(p["split"]) > 1e-4:
                keep.append(f"The two wheels differ: the heading drifted {s['true_drift_deg'] - s['odom_drift_deg']:+.2f}° more than the odometry saw. "
                            "Repeat the run in the other direction before trusting that.")
            self.report = keep
            self._record({"test": "taped", "value_m": value, "source": how, "proposal": p})

        def spin(self, c):
            turns = float(c.get("turns", 2.0))
            wmax = max(0.2, min(0.5, abs(float(c.get("speed", 0.4)))))
            if abs(turns) < 0.25 or abs(turns) > 10:
                self.phase, self.report = "aborted", ["Turns must be between 0.25 and 10 (negative = clockwise)."]
                return
            if not self._ready():
                return
            self.phase, self.progress = "measuring", 0.0
            self.report = [f"Spin {turns:+.2f} turns: looking at the room before the move…"]
            before = self._still_scans()
            yaw0 = self.odom[2]
            target = abs(turns) * 2 * math.pi
            sign, acc = (1.0 if turns > 0 else -1.0), float(self.get_parameter("accel").value) * 1.4
            t0 = time.monotonic()

            def reached():
                gone = abs(self.odom[2] - yaw0)
                return target - gone, gone / target

            def command(remaining):
                w = min(wmax, acc * (time.monotonic() - t0) + 0.15, math.sqrt(2 * acc * 0.5 * max(remaining, 0.0)) + 0.12)
                return 0.0, sign * w

            self.report = [f"Spinning {turns:+.2f} turns by the wheels…"]
            if not self._move(reached, command, "spin", near=0.05):
                return
            odom_rad = self.odom[2] - yaw0
            self.phase = "matching"
            after = self._still_scans()
            # what the scans should show left over if the odometry were right, moved by what is already known of its error
            expect = odom_rad * self.ang_scale
            left_over = (expect + math.pi) % (2 * math.pi) - math.pi
            span = min(math.radians(170.0), max(math.radians(15.0), 0.12 * abs(odom_rad)))
            res = {"test": "spin", "asked_turns": turns, "odom_deg": round(math.degrees(odom_rad), 2), "lidar": {}}
            lines = [f"Odometry: {math.degrees(odom_rad):+.1f}°."]
            lines += [f"{name.capitalize()}: no scans (or its place on the robot is not known), left out." for name in self.scans
                      if name not in before or name not in after]
            true_sum, weight = 0.0, 0.0
            for name in before:
                if name not in after:
                    continue
                m = match_scans(before[name], after[name], guess=(0.0, 0.0, left_over), span=(0.0, 0.0, span), steps=(0.02, 0.05, math.radians(1.0)), tol=0.08)
                # the whole rotation: the left-over the scans show, on the number of turns nearest to what was expected
                true = expect + ((m["yaw"] - left_over + math.pi) % (2 * math.pi) - math.pi)
                res["lidar"][name] = {"true_deg": round(math.degrees(true), 2), "quality": m["quality"], "shift_cm": round(100 * math.hypot(m["x"], m["y"]), 1)}
                ok = m["quality"] >= 0.3
                lines.append(f"{name.capitalize()}: the robot really turned {math.degrees(true):+.1f}°, and its centre moved "
                             f"{100 * math.hypot(m['x'], m['y']):.0f} cm (match {m['quality'] * 100:.0f} %{'' if ok else ': too weak to use'}).")
                if ok:
                    true_sum += true * m["quality"]
                    weight += m["quality"]
            if not weight:
                self.report = lines + ["No lidar could lay the two scans over each other: try again somewhere with walls in view."]
                self.phase, self.progress = "done", 1.0
                self._record(res)
                return
            true = true_sum / weight
            self.ang_scale = true / odom_rad
            self.last_spin = {"odom_rad": odom_rad, "true_rad": true}
            self._propose()
            off = (true / odom_rad - 1.0) * 100
            per_turn = math.degrees(abs(true) - abs(odom_rad)) / abs(turns)
            lines.append(f"The robot turned {abs(off):.1f} % {'more' if off > 0 else 'less'} than its odometry says ({per_turn:+.1f}° a turn).")
            if abs(turns) < 3:
                lines.append("A longer spin (5 turns) gives a finer number once a short one is close.")
            res.update(true_deg=round(math.degrees(true), 2), separation=self.proposal.get(sep))
            self.report, self.phase, self.progress = lines, "done", 1.0
            self._record(res)

        def apply(self):
            if not self.proposal:
                self.report = ["Nothing to apply: run a test first (and for the straight run, give the taped distance)."]
                return
            new = {**self.saved, **self.proposal}
            if any(not 0.7 < float(v) < 1.3 for v in new.values()):
                self.report = [f"Refused: a multiplier outside 0.7 .. 1.3 ({new}) is a measuring mistake, not a calibration."]
                return
            save_multipliers(self.file, new, "written by the odometry check " + time.strftime("%Y-%m-%d %H:%M"))
            self.saved = new
            self._record({"test": "apply", "applied": new})
            self._forget()
            self.phase, self.report = "idle", [f"Written to {self.file}."]

        def publish_state(self):
            self._ticks += 1
            if not self._active:
                self._listen(False)
                if self._ticks % 2:                          # 4 Hz during a move, 2 Hz otherwise
                    return
            self.state_pub.publish(String(data=json.dumps({
                "phase": self.phase, "progress": round(self.progress, 3), "lines": (self.report + self._proposal_lines())[-10:],
                "proposal": self.proposal, "live": self.live, "saved": self.saved, "restart_needed": self.restart_needed(), "file": self.file,
                "busy": bool(self._thread is not None and self._thread.is_alive()), "locked": self.guard_locked,
                "have_straight": self.last_straight is not None, "lidar_m": (self.last_straight or {}).get("lidar_m"),
                "lidars": sorted(self.scans)})))

    rclpy.init()
    exit_with_parent()
    node = OdomCheck()
    try:
        rclpy.spin(node)        # the moves run in a thread of their own; every callback here returns at once
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
