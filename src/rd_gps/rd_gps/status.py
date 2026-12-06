"""The GPS's state in a few words, for the console and for anything that only wants to know whether there is a fix.

    /gps/gpsfix   in    gps_msgs/GPSFix, from the receiver's driver (rd_gps/launch/gps.launch.py)
    /gps/state    out   std_msgs/String, JSON, once a second:
                        {receiver, fix, label, satellites, visible, h_err, v_err, hdop, speed, lat, lon, alt, age}

receiver: the driver is sending (it sends without a fix too). fix: none, gps, sbas, dgps, rtk_float or rtk_fixed.
h_err and v_err: the receiver's own estimate of its error in metres (None without a fix), lat/lon in degrees and alt
in metres (None without a fix), speed in m/s, age: seconds since the last message.

The position is where the robot lives: it goes out on this topic and to the console and nowhere else. Nothing here
writes it to a log.
"""
from __future__ import annotations

import json
import math
import time

import rclpy
from gps_msgs.msg import GPSFix, GPSStatus
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String

FIXES = {GPSStatus.STATUS_FIX: ("gps", "GPS"), GPSStatus.STATUS_SBAS_FIX: ("sbas", "GPS + SBAS"), GPSStatus.STATUS_WAAS_FIX: ("sbas", "GPS + SBAS"),
         GPSStatus.STATUS_GBAS_FIX: ("dgps", "differential"), GPSStatus.STATUS_DGPS_FIX: ("dgps", "differential"),
         GPSStatus.STATUS_RTK_FLOAT: ("rtk_float", "RTK float"), GPSStatus.STATUS_RTK_FIX: ("rtk_fixed", "RTK fixed")}
STALE = 3.0            # seconds without a message: the receiver is not there (the driver sends five a second)


def _num(v, digits: int):
    """A number for JSON: rounded, or None for NaN and infinity (which JSON has no word for)."""
    v = float(v)
    return round(v, digits) if math.isfinite(v) else None


def summarize(status: int, used: int, visible: int, lat: float, lon: float, alt: float, err_horz: float, err_vert: float,
              hdop: float, speed: float, age) -> dict:
    """The state from the fields of a GPSFix and the seconds since it came (None: none has come)."""
    if age is None or age > STALE:
        return {"receiver": False, "fix": "none", "label": "no receiver", "satellites": 0, "visible": 0, "h_err": None, "v_err": None,
                "hdop": None, "speed": None, "lat": None, "lon": None, "alt": None, "age": None if age is None else round(age, 1)}
    fix, label = FIXES.get(int(status), ("none", "no fix"))
    has = fix != "none" and math.isfinite(lat) and math.isfinite(lon)
    if not has:
        fix, label = "none", "no fix"
    return {"receiver": True, "fix": fix, "label": label, "satellites": int(used), "visible": int(visible),
            "h_err": _num(err_horz, 2) if has else None, "v_err": _num(err_vert, 2) if has else None,
            "hdop": _num(hdop, 1) if has and hdop >= 0 else None, "speed": _num(speed, 2) if has else None,
            "lat": _num(lat, 7) if has else None, "lon": _num(lon, 7) if has else None, "alt": _num(alt, 2) if has else None,
            "age": round(age, 1)}


class GpsStatus(Node):
    def __init__(self):
        super().__init__("gps_status")
        self.last = None            # (monotonic, GPSFix)
        self.said = None
        self.create_subscription(GPSFix, "/gps/gpsfix", self.on_fix, qos_profile_sensor_data)
        self.pub = self.create_publisher(String, "/gps/state", 5)
        self.create_timer(1.0, self.tick)
        self.get_logger().info("GPS state on /gps/state")

    def on_fix(self, m: GPSFix):
        self.last = (time.monotonic(), m)

    def state(self) -> dict:
        if self.last is None:
            return summarize(GPSStatus.STATUS_NO_FIX, 0, 0, math.nan, math.nan, math.nan, math.nan, math.nan, -1.0, math.nan, None)
        t, m = self.last
        return summarize(m.status.status, m.status.satellites_used, m.status.satellites_visible, m.latitude, m.longitude, m.altitude,
                         m.err_horz, m.err_vert, m.hdop, m.speed, time.monotonic() - t)

    def tick(self):
        s = self.state()
        self.pub.publish(String(data=json.dumps(s)))
        if s["label"] != self.said:               # the kind of fix when it changes, never where
            self.said = s["label"]
            self.get_logger().info(f"GPS: {s['label']}" + (f", {s['satellites']} satellites" if s["receiver"] else ""))


def main():
    rclpy.init()
    node = GpsStatus()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
