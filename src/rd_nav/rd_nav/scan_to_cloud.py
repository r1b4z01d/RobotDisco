"""Laser scans as point clouds, for Nav2's costmaps.

Nav2's obstacle layer turns every LaserScan into points with ONE laser projector shared by all of the layer's scan
sources. The projector keeps a table of sines and cosines sized for the last scan it saw and makes a new one whenever a
scan of another size comes in, without a lock; a scan's callback runs either on the costmap's own thread or, when its
transform was not there yet, on the transform listener's. With two lidars of different sizes in one layer (the back
S2E's 3240 beams, the front Hokuyo's 683, since 2026-11-28) one callback can be writing its 3240 rows while the other
swaps the table for one of 683: memory beyond the table is overwritten. That is what was killing the planner and the
controller about once a day ("malloc(): invalid size", "corrupted size vs. prev_size", plain segfaults), each time
taking navigation down for a minute.

A PointCloud2 source does not go through the projector. So each filtered scan is published once more as a cloud, in
the lidar's own frame and with the scan's own stamp, and the costmaps read those: the same points, the same origin
for clearing, nothing shared.

    <scan topic>  ->  <cloud topic>     (parameters `scans` and `clouds`, pairwise)

Beams that are not a measurement (nan, inf, outside range_min..range_max) are left out, as the projector leaves them.
"""
from __future__ import annotations

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2, PointField

from rd_bringup.process import exit_with_parent

FIELDS = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]


class Beams:
    """The directions of a scan's beams, kept while the scan's shape stays the same (one per topic: nothing shared)."""

    def __init__(self):
        self.key, self.cos, self.sin = None, None, None

    def of(self, n: int, angle_min: float, angle_increment: float):
        key = (n, angle_min, angle_increment)
        if key != self.key:
            a = angle_min + np.arange(n, dtype=np.float64) * angle_increment
            self.key, self.cos, self.sin = key, np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)
        return self.cos, self.sin


def scan_points(ranges, angle_min: float, angle_increment: float, range_min: float, range_max: float, beams: Beams | None = None) -> np.ndarray:
    """(N, 3) float32 points in the scan's frame for the beams that measured something (pure, tested)."""
    r = np.frombuffer(ranges, dtype=np.float32) if hasattr(ranges, "tobytes") else np.asarray(ranges, dtype=np.float32)
    cos, sin = (beams or Beams()).of(len(r), float(angle_min), float(angle_increment))
    ok = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    out = np.zeros((int(ok.sum()), 3), dtype=np.float32)
    out[:, 0], out[:, 1] = r[ok] * cos[ok], r[ok] * sin[ok]
    return out


def cloud_of(header, points: np.ndarray) -> PointCloud2:
    m = PointCloud2(header=header, height=1, width=int(points.shape[0]), fields=FIELDS, is_bigendian=False,
                    point_step=12, row_step=12 * int(points.shape[0]), is_dense=True)
    m.data = points.astype("<f4", copy=False).tobytes()
    return m


class ScanToCloud(Node):
    def __init__(self):
        super().__init__("scan_to_cloud")
        self.declare_parameter("scans", ["/rp_s1_lidar/scan_filtered", "/rp_s2e_lidar/scan_filtered"])
        self.declare_parameter("clouds", ["/rp_s1_lidar/points_filtered", "/rp_s2e_lidar/points_filtered"])
        scans, clouds = list(self.get_parameter("scans").value), list(self.get_parameter("clouds").value)
        if len(scans) != len(clouds):
            raise ValueError(f"scan_to_cloud: {len(scans)} scans but {len(clouds)} clouds")
        self._subs = []
        for scan, cloud in zip(scans, clouds):
            pub, beams = self.create_publisher(PointCloud2, cloud, qos_profile_sensor_data), Beams()
            self._subs.append(self.create_subscription(LaserScan, scan, lambda m, pub=pub, beams=beams: self.on_scan(m, pub, beams),
                                                       qos_profile_sensor_data))
        self.get_logger().info("; ".join(f"{s} -> {c}" for s, c in zip(scans, clouds)))

    @staticmethod
    def on_scan(m: LaserScan, pub, beams: Beams):
        pub.publish(cloud_of(m.header, scan_points(m.ranges, m.angle_min, m.angle_increment, m.range_min, m.range_max, beams)))


def main():
    rclpy.init()
    exit_with_parent()
    node = ScanToCloud()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
