"""The arm stays over the base while the base drives: this node says whether it does, and twist_mux locks on it.

The hand broke fingers on walls because the arm's home pose leaves it 27 cm behind the robot (2026-11-28). The
planner keeps obstacles out of the base's footprint and knows nothing of an arm that sticks out of it, so the rule is
simple: while any part of the arm or the hand is outside the footprint, no velocity source moves the base.

  pub  /arm/outside_footprint   std_msgs/Bool    10 Hz: true = the base is locked. twist_mux takes it as a lock above
                                                 every velocity topic (base.launch.py), and treats silence as true.
  pub  /arm/footprint_state     std_msgs/String  JSON: {known, outside, part, by_m, margin_m, override_s}
  srv  /arm/drive_override      std_srvs/SetBool on = drive anyway for `override_seconds` (to get a robot with a dead
                                                 arm driver home); off = end it now

The arm's volume is sampled from its link frames (TF), with the tubes where they really are: the upper arm runs
0.138 m and the forearm 0.007 m off the joint line, along the elbow's axis (the URDF's visual origins). An arm whose
transforms are missing or stale is not known to be inside: locked.
"""
from __future__ import annotations

import json
import math
import time

ARM_FRAMES = ("ur_upper_arm_link", "ur_forearm_link", "ur_wrist_1_link", "ur_wrist_2_link", "ur_wrist_3_link", "ur_tool0")
UPPER_ARM_M, FOREARM_M = 0.425, 0.3922            # link lengths, along -x of the link's frame
UPPER_OFFSET_M, FOREARM_OFFSET_M = 0.138, 0.007   # the tubes' offset along the link's z (the joint axis)


def _apply(T, p):
    """A point given in a frame, in the parent (T is 4 rows of 4: the frame in the parent)."""
    return tuple(T[i][0] * p[0] + T[i][1] * p[1] + T[i][2] * p[2] + T[i][3] for i in range(3))


def arm_volume(frames: dict, hand_length: float = 0.22) -> list:
    """[(part, (x, y, z), radius)]: spheres along the arm and the hand, in the frame the transforms are given in.
    `frames` maps each of ARM_FRAMES to its 4x4 transform (rows). Pure, tested."""
    up, fo = frames["ur_upper_arm_link"], frames["ur_forearm_link"]
    out = []

    def seg(part, a, b, r, k):
        for i in range(k):
            t = i / (k - 1) if k > 1 else 0.0
            out.append((part, tuple(a[j] + (b[j] - a[j]) * t for j in range(3)), r))

    seg("shoulder", _apply(up, (0, 0, 0)), _apply(up, (0, 0, UPPER_OFFSET_M)), 0.065, 3)
    seg("upper arm", _apply(up, (0, 0, UPPER_OFFSET_M)), _apply(up, (-UPPER_ARM_M, 0, UPPER_OFFSET_M)), 0.06, 7)
    seg("elbow", _apply(up, (-UPPER_ARM_M, 0, UPPER_OFFSET_M)), _apply(fo, (0, 0, FOREARM_OFFSET_M)), 0.06, 3)
    seg("forearm", _apply(fo, (0, 0, FOREARM_OFFSET_M)), _apply(fo, (-FOREARM_M, 0, FOREARM_OFFSET_M)), 0.045, 7)
    w1, w2, w3 = (_apply(frames[f], (0, 0, 0)) for f in ("ur_wrist_1_link", "ur_wrist_2_link", "ur_wrist_3_link"))
    seg("wrist", _apply(fo, (-FOREARM_M, 0, FOREARM_OFFSET_M)), w1, 0.045, 3)
    seg("wrist", w1, w2, 0.045, 3)
    seg("wrist", w2, w3, 0.045, 3)
    tool = frames["ur_tool0"]
    seg("hand", _apply(tool, (0, 0, 0)), _apply(tool, (0, 0, hand_length)), 0.055, 5)
    return out


def convex_hull(points) -> list:
    """The outline a rotating footprint sweeps no further than: its convex hull (monotone chain), counter-clockwise."""
    pts = sorted(set((float(x), float(y)) for x, y in points))
    if len(pts) < 3:
        return pts

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]
    return half(pts) + half(pts[::-1])


def inside_by(point, polygon) -> float:
    """How far a point (x, y) is inside a polygon, in metres: negative = that far outside. Pure, tested."""
    x, y = point
    n = len(polygon)
    inside, best = False, float("inf")
    for i in range(n):
        (x1, y1), (x2, y2) = polygon[i], polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
        dx, dy = x2 - x1, y2 - y1
        t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy))) if (dx or dy) else 0.0
        best = min(best, math.hypot(x - (x1 + t * dx), y - (y1 + t * dy)))
    return best if inside else -best


def worst_margin(volume, polygon) -> tuple:
    """(margin_m, part): the smallest distance any sphere keeps inside the polygon (negative = outside), and whose."""
    margin, part = float("inf"), ""
    for name, (x, y, _z), r in volume:
        m = inside_by((x, y), polygon) - r
        if m < margin:
            margin, part = m, name
    return margin, part


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.time import Time
    from std_msgs.msg import Bool, String
    from std_srvs.srv import SetBool
    from tf2_ros import Buffer, TransformListener

    from rd_bringup.process import exit_with_parent

    class ArmGuard(Node):
        def __init__(self):
            super().__init__("arm_guard")
            self.declare_parameter("footprint", "[[0.32, 0.32], [0.45, 0.25], [0.45, -0.25], [0.32, -0.32], [-0.45, -0.32], [-0.45, -0.1], [-0.6, -0.1], [-0.6, 0.1], [-0.45, 0.1], [-0.45, 0.32]]")
            self.declare_parameter("outline", "hull")           # hull = the footprint's convex outline; polygon = the footprint itself
            self.declare_parameter("base_frame", "base_link")
            self.declare_parameter("hand_length", 0.22)
            self.declare_parameter("margin", 0.0)               # metres the arm must keep inside the outline
            self.declare_parameter("release_margin", 0.01)      # and this much more before a lock lets go (no chatter at the edge)
            self.declare_parameter("stale_seconds", 1.0)
            self.declare_parameter("override_seconds", 600.0)
            pts = [tuple(float(v) for v in p) for p in json.loads(self.get_parameter("footprint").value)]
            self.polygon = convex_hull(pts) if str(self.get_parameter("outline").value) == "hull" else pts
            self.buf = Buffer()
            self.tf = TransformListener(self.buf, self)
            self.lock_pub = self.create_publisher(Bool, "/arm/outside_footprint", 10)
            self.state_pub = self.create_publisher(String, "/arm/footprint_state", 10)
            self.create_service(SetBool, "/arm/drive_override", self.on_override)
            self.outside = True
            self.override_until = 0.0
            self.said = None
            self.create_timer(0.1, self.tick)
            self.get_logger().info(f"the base is locked while the arm is outside its footprint ({self.get_parameter('outline').value}, {len(self.polygon)} corners)")

        def on_override(self, req, res):
            secs = float(self.get_parameter("override_seconds").value)
            self.override_until = time.monotonic() + secs if req.data else 0.0
            res.success = True
            res.message = f"driving with the arm out is allowed for {secs:.0f} s" if req.data else "override ended"
            self.get_logger().warn(res.message)
            return res

        def volume(self):
            base, now = str(self.get_parameter("base_frame").value), self.get_clock().now()
            stale = float(self.get_parameter("stale_seconds").value)
            frames = {}
            for f in ARM_FRAMES:
                t = self.buf.lookup_transform(base, f, Time())
                if (now - Time.from_msg(t.header.stamp)).nanoseconds / 1e9 > stale:
                    raise RuntimeError(f"{f} is {(now - Time.from_msg(t.header.stamp)).nanoseconds / 1e9:.1f} s old")
                q, p = t.transform.rotation, t.transform.translation
                x, y, z, w = q.x, q.y, q.z, q.w
                frames[f] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), p.x],
                             [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), p.y],
                             [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), p.z],
                             [0.0, 0.0, 0.0, 1.0]]
            return arm_volume(frames, float(self.get_parameter("hand_length").value))

        def tick(self):
            state = {"known": False, "outside": True, "part": "", "by_m": 0.0, "margin_m": 0.0, "note": ""}
            try:
                margin, part = worst_margin(self.volume(), self.polygon)
                need = float(self.get_parameter("margin").value)
                # locked below the margin, released only a little above it
                self.outside = margin < need if not self.outside else margin < need + float(self.get_parameter("release_margin").value)
                state.update(known=True, outside=self.outside, part=part, margin_m=round(margin, 3), by_m=round(max(0.0, need - margin), 3))
            except Exception as e:  # noqa: BLE001  no transform, or a stale one: not known to be inside
                self.outside = True
                state["note"] = f"arm position unknown ({str(e)[:80]})"
            left = self.override_until - time.monotonic()
            state["override_s"] = round(max(0.0, left))
            locked = self.outside and left <= 0.0
            state["locked"] = locked
            self.lock_pub.publish(Bool(data=locked))
            self.state_pub.publish(String(data=json.dumps(state)))
            said = (locked, state["known"], state["part"] if locked else "")
            if said != self.said:
                self.said = said
                if locked:
                    self.get_logger().warn("base locked: " + (state["note"] or f"the {part} is {state['by_m'] * 100:.0f} cm outside the footprint"))
                else:
                    self.get_logger().info("base free: the arm is over the footprint" if not self.outside else "base free: override")

    rclpy.init()
    exit_with_parent()
    node = ArmGuard()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
