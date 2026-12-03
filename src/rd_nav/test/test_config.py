"""nav2.yaml, read as data: the things a costmap must not be given."""
from pathlib import Path

import numpy as np
import yaml

from rd_nav.scan_to_cloud import Beams, cloud_of, scan_points

NAV2 = Path(__file__).resolve().parents[1] / "config" / "nav2.yaml"


def obstacle_layers(node):
    """Every (path, layer) under `node` whose plugin is Nav2's obstacle or voxel layer."""
    out = []

    def walk(d, path):
        if not isinstance(d, dict):
            return
        if str(d.get("plugin", "")).endswith(("::ObstacleLayer", "::VoxelLayer")):
            out.append((path, d))
        for k, v in d.items():
            walk(v, f"{path}/{k}")
    walk(node, "")
    return out


def test_no_costmap_layer_reads_two_laser_scans():
    """Nav2's obstacle layer shares one unlocked laser projector between its LaserScan sources: two scans of different
    sizes in one layer overwrite memory and the planner or the controller dies (2026-11-28 to 2026-12-02, about once a
    day; a bare costmap fed 683 and 3240 beam scans at 100 Hz died in 10 s). The lidars go in as PointCloud2."""
    layers = obstacle_layers(yaml.safe_load(NAV2.read_text()))
    assert len(layers) >= 2, "the global and the local costmap each have an obstacle layer"
    for path, layer in layers:
        sources = str(layer.get("observation_sources", "")).split()
        scans = [s for s in sources if str(layer[s].get("data_type", "LaserScan")) == "LaserScan"]
        assert len(scans) <= 1, f"{path}: {scans} are LaserScan sources of one layer"
        for s in sources:
            assert "scan_filtered" not in str(layer[s].get("topic", "")), f"{path}/{s} reads a scan, not its point cloud"


def test_a_scan_becomes_the_points_its_beams_measured():
    beams = Beams()
    r = np.array([1.0, np.nan, 2.0, np.inf, 0.01, 40.0, 3.0], dtype=np.float32)       # nan, inf, too near, too far: left out
    pts = scan_points(r, -np.pi / 2, np.pi / 6, 0.05, 30.0, beams)
    assert pts.shape == (3, 3) and pts.dtype == np.float32
    np.testing.assert_allclose(pts[0], [0.0, -1.0, 0.0], atol=1e-6)                   # the first beam points along -y
    np.testing.assert_allclose(pts[1], [2.0 * np.cos(-np.pi / 6), 2.0 * np.sin(-np.pi / 6), 0.0], atol=1e-6)
    np.testing.assert_allclose(pts[2], [0.0, 3.0, 0.0], atol=1e-6)                    # the seventh: +y
    table = beams.cos
    scan_points(r, -np.pi / 2, np.pi / 6, 0.05, 30.0, beams)
    assert beams.cos is table                                                          # same shape of scan: the table is kept
    import array
    from_msg = scan_points(array.array("f", r.tolist()), -np.pi / 2, np.pi / 6, 0.05, 30.0)   # a message's ranges are an array
    np.testing.assert_allclose(from_msg, pts)
    assert scan_points(np.array([], dtype=np.float32), 0.0, 0.1, 0.05, 30.0).shape == (0, 3)


def test_the_cloud_message_carries_the_points_and_the_scans_header():
    from std_msgs.msg import Header
    pts = np.array([[1.0, 2.0, 0.0], [-3.0, 0.5, 0.0]], dtype=np.float32)
    m = cloud_of(Header(frame_id="front_lidar"), pts)
    assert m.header.frame_id == "front_lidar" and (m.height, m.width, m.point_step, m.row_step) == (1, 2, 12, 24)
    assert [f.name for f in m.fields] == ["x", "y", "z"] and [f.offset for f in m.fields] == [0, 4, 8]
    np.testing.assert_allclose(np.frombuffer(bytes(m.data), dtype="<f4").reshape(-1, 3), pts)
