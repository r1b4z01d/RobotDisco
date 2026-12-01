"""ROS-free tests: maps store, landmark store, keepout mask builder."""
import shutil
from pathlib import Path

import pytest
import yaml

from rd_nav.keepout import build_mask, mask_for, pgm_header
from rd_nav.landmarks import LandmarkStore, task_from_body
from rd_nav.maps_store import MapsStore, valid_name

PKG = Path(__file__).resolve().parents[1]


@pytest.fixture
def maps(tmp_path):
    d = tmp_path / "maps"
    shutil.copytree(PKG / "maps", d)
    return MapsStore(d)


def test_maps_list_and_active(maps):
    assert maps.names() == ["demo"]
    assert maps.active() == "demo"
    info = maps.list()["maps"][0]
    assert info["active"] and info["width"] and info["height"] and info["resolution"] == 0.05
    assert maps.active_yaml().name == "demo.yaml"
    with pytest.raises(FileNotFoundError):
        maps.set_active("nope")


def test_maps_slam_request(maps):
    req = maps.set_slam_request("new", "kitchen")
    assert req["mode"] == "new" and maps.slam_request()["name"] == "kitchen"
    assert maps.slam_overrides() == {"mode": "mapping", "map_file_name": "", "map_start_at_dock": False}
    with pytest.raises(FileNotFoundError):
        maps.set_slam_request("continue", "demo")        # no posegraph in the rig copy
    (maps.dir / "demo.posegraph").write_bytes(b"x")
    maps.set_slam_request("continue", "demo", [1.0, 2.0, 0.5])
    o = maps.slam_overrides()
    assert o["map_file_name"].endswith("demo") and o["map_start_pose"] == [1.0, 2.0, 0.5]
    maps.clear_slam_request()
    assert maps.slam_request() is None
    assert not valid_name("keepout_mask") and valid_name("zone-2") and not valid_name("../x")


def test_maps_png_and_drawn(maps):
    png = maps.png("demo")
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    out = maps.save_drawn("demo", png, save_as="zone_copy")
    assert out["name"] == "zone_copy" and (maps.dir / "zone_copy.pgm").exists()
    assert pgm_header(maps.dir / "zone_copy.pgm") == pgm_header(maps.dir / "demo.pgm")
    with pytest.raises(PermissionError):
        maps.delete("demo")
    assert "zone_copy.pgm" in maps.delete("zone_copy")


def test_keepout_mask(maps):
    counts = build_mask(maps.dir)
    assert set(counts) == {"top_box", "right_box", "bottom_L"} and all(n > 100 for n in counts.values())
    assert pgm_header(maps.dir / "keepout_mask.pgm") == pgm_header(maps.dir / "demo.pgm")
    meta = yaml.safe_load((maps.dir / "keepout_mask.yaml").read_text())
    assert meta["origin"][:2] == [-0.797, -9.6] and meta["resolution"] == 0.05


def test_keepout_zones_apply_to_their_own_map_only(maps):
    """The zones name the map they were drawn on. On another map nothing is no-go, and the mask is that map's size:
    the old map's mask once stayed in force on a new map, its zones in the wrong places (2026-11-30)."""
    import os
    assert mask_for(maps.dir, "demo") == maps.dir / "keepout_mask.yaml"
    assert pgm_header(maps.dir / "keepout_mask.pgm") == pgm_header(maps.dir / "demo.pgm")
    # the zones are edited: the next start of navigation rebuilds the mask by itself
    zones = yaml.safe_load((maps.dir / "keepout_zones.yaml").read_text())
    zones["zones"] = zones["zones"][:1]
    (maps.dir / "keepout_zones.yaml").write_text(yaml.safe_dump(zones))
    later = (maps.dir / "keepout_mask.yaml").stat().st_mtime + 5
    os.utime(maps.dir / "keepout_zones.yaml", (later, later))
    before = (maps.dir / "keepout_mask.pgm").read_bytes()
    assert mask_for(maps.dir, "demo") == maps.dir / "keepout_mask.yaml"
    assert (maps.dir / "keepout_mask.pgm").read_bytes().count(0) < before.count(0)
    # a new map, of another size and origin, becomes the active one
    (maps.dir / "upstairs.pgm").write_bytes(b"P5\n40 30\n255\n" + bytes([254]) * 1200)
    (maps.dir / "upstairs.yaml").write_text("image: upstairs.pgm\nresolution: 0.05\norigin: [1.5, -2.0, 0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    none = mask_for(maps.dir, "upstairs")
    assert none == maps.dir / "keepout_none.yaml" and pgm_header(maps.dir / "keepout_none.pgm") == (40, 30)
    meta = yaml.safe_load(none.read_text())
    assert meta["origin"][:2] == [1.5, -2.0] and meta["image"] == "keepout_none.pgm"
    assert set((maps.dir / "keepout_none.pgm").read_bytes()[-1200:]) == {254}          # nothing is no-go
    assert "keepout_none" not in maps.names() and "upstairs" in maps.names()
    assert mask_for(maps.dir, None).name == "keepout_none.yaml"                          # no map at all: still a mask


@pytest.fixture
def landmarks(tmp_path):
    d = tmp_path / "landmarks"
    shutil.copytree(PKG / "landmarks", d)
    return LandmarkStore(d)


def test_landmarks_find(landmarks):
    assert {i["id"] for i in landmarks.all()} == {"charger", "dining-room", "hallway"}
    assert landmarks.find("Dining Room")["id"] == "dining-room"
    assert landmarks.find("dining rom")["id"] == "dining-room"          # fuzzy
    assert landmarks.find("charger", map_name="demo")["id"] == "charger"
    assert landmarks.find("charger", map_name="other_map") is None
    assert landmarks.find("mars") is None


def test_landmarks_tasks(landmarks):
    lm, t = landmarks.find_task("robot disco, pick up tigger please")
    assert lm["id"] == "dining-room" and t["model"] == "tigger_1_merged_smolvla_1"
    assert landmarks.find_task("pick up tiger")[1]["id"] == "pick-up-tigger"   # fuzzy
    assert landmarks.find_task("make coffee") is None


def test_landmarks_edit_roundtrip(landmarks):
    new = landmarks.upsert({"name": "Left Bookshelf", "map": "demo", "x": 1, "y": 2, "yaw": 0.1})
    assert new["id"] == "left-bookshelf"
    again = landmarks.upsert({"name": "Left Bookshelf", "map": "demo", "x": 1, "y": 2, "yaw": 0.1})
    assert again["id"] == "left-bookshelf-2"
    t = landmarks.set_task("left-bookshelf", {"name": "Grab the cup.", "model": "cups_v3", "task": "grab the cup", "seconds": "45"})
    assert t == {"name": "grab the cup", "model": "cups_v3", "task": "grab the cup", "seconds": 45.0, "id": "grab-the-cup"}
    t2 = landmarks.set_task("left-bookshelf", {"keep_grasp": "true"}, task_id="grab-the-cup")
    assert t2["keep_grasp"] is True and t2["seconds"] == 45.0
    fresh = LandmarkStore(landmarks.dir)                  # re-read from disk
    assert fresh.find_task("grab the cup")[0]["id"] == "left-bookshelf"
    assert landmarks.delete_task("left-bookshelf", "grab-the-cup") and not landmarks.delete_task("left-bookshelf", "x")
    assert landmarks.delete("left-bookshelf-2") and landmarks.get("left-bookshelf-2") is None
    with pytest.raises(ValueError):
        task_from_body({"name": "x", "model": "m", "task": "t", "done_when": "maybe"})
