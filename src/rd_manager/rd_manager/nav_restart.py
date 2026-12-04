"""Restart the navigation unit and put the robot back on the map.

A restart of rd_nav leaves AMCL with no pose ("Please set the initial pose"): navigation does not restore it by
itself, and until someone sets one the robot is nowhere. The wheel odometry (rd_base) runs on through the restart, so
where the map sits against the odometry frame before the restart, joined to where the odometry has the robot
afterwards, is where the robot is: also when it was pushed meanwhile. That pose is given back to AMCL, tightly (the
robot knew it a moment ago; a pose as loose as a click on the map left it 8 cm off, 2026-12-03).
"""
from __future__ import annotations

import math
import time

UNIT = "rd_nav"
STD_XY, STD_YAW = 0.05, 0.03          # m, rad: how sure the pose given back is


def compose(a: tuple, b: tuple) -> tuple:
    """Frame b, given in frame a's child, as seen from a's parent: (x, y, yaw) each."""
    c, s = math.cos(a[2]), math.sin(a[2])
    yaw = a[2] + b[2]
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], math.atan2(math.sin(yaw), math.cos(yaw))


def restart_navigation(sv, bridge, log, unit: str = UNIT, wait_amcl: float = 90.0, wait_pose: float = 10.0, tries: int = 3,
                       sleep=time.sleep) -> bool:
    """Restart the unit; True when the robot is on the map again (or was not on it before). `log(text)` is told each
    step. sv: the Supervisor; bridge: the ROS bridge (frame(), initialpose_listeners(), publish_initialpose(),
    pose_fresh())."""
    map_odom = bridge.frame("map", "odom") if bridge.pose_fresh() else None
    log("the robot's place on the map is noted" if map_odom else "the robot has no place on the map now: there is none to put back")
    log(f"restarting {unit}")
    sv.action(unit, "restart")
    log(f"{unit} is running")
    if not map_odom:
        return True
    end = time.time() + wait_amcl
    while bridge.initialpose_listeners() == 0:
        if time.time() > end:
            log(f"nothing listens for a pose after {wait_amcl:.0f} s: set the robot's place on the map by hand")
            return False
        sleep(0.5)
    for n in range(tries):
        odom_base = bridge.frame("odom", "base_footprint")
        if odom_base is None:
            log("the wheel odometry is not there: set the robot's place on the map by hand")
            return False
        x, y, yaw = compose(map_odom, odom_base)
        sent = time.time()
        bridge.publish_initialpose(x, y, yaw, std_xy=STD_XY, std_yaw=STD_YAW)
        end = time.time() + wait_pose
        while time.time() < end:
            sleep(0.5)
            now = bridge.pose_fresh()
            if now and bridge.pose_t > sent:
                off = math.hypot(now["x"] - x, now["y"] - y)
                log(f"the robot is back on the map, {off * 100:.0f} cm from the place given")
                return True
        log(f"no pose from the localization yet (try {n + 1} of {tries})")
    log("the localization did not take the pose: set the robot's place on the map by hand")
    return False
