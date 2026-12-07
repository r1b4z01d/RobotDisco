import os
from pathlib import Path

import pytest

from rd_bringup import config

ROOT = Path(__file__).resolve().parents[3]          # src/rd_bringup/test -> workspace root


@pytest.fixture(autouse=True)
def _point_at_repo_config(monkeypatch):
    monkeypatch.setenv(config.ENV_PATH, str(ROOT / "config" / "robot.yaml"))
    config._load.cache_clear()


def test_path_is_the_repo_file():
    assert config.path() == ROOT / "config" / "robot.yaml"


@pytest.mark.parametrize("key,expect", [
    ("arm.ip", "192.168.11.21"),
    ("hand.ip", "192.168.11.117"),
    ("robot.ip", "192.168.11.80"),
    ("gpu.ip", "192.168.11.119"),
    ("hand.ports.udp", 8766),
    ("arm.ports.dashboard", 29999),
    ("robot.ports.manager", 8092),
    ("robot.ros.rmw", "rmw_cyclonedds_cpp"),
])
def test_known_values(key, expect):
    assert config.get(key) == expect


def test_tool_voltage_is_the_hands_12_volts():
    """The AmazingHand is fed from the UR's tool connector at 12 V; 24 V there would be into its ESP32 and servos."""
    assert config.get("arm.tool_voltage") == 12
    root = Path(__file__).resolve().parents[3]
    xacro = (root / "src/rd_description/urdf/robot.urdf.xacro").read_text()
    assert '<xacro:arg name="tool_voltage" default="12"/>' in xacro
    for rel in ("src/rd_arm/launch/arm.launch.py", "src/rd_arm/rd_arm/arm_power.py"):
        assert "tool_voltage', 24" not in (root / rel).read_text() and 'tool_voltage", 24' not in (root / rel).read_text(), rel


def test_every_section_present():
    cfg = config.load()
    for section in ("network", "robot", "arm", "hand", "gpu", "sensors", "audio", "gamepad"):
        assert section in cfg, section


def test_missing_key_raises_and_default_works():
    with pytest.raises(KeyError):
        config.get("arm.nope")
    assert config.get("arm.nope", 7) == 7


def test_env_override(monkeypatch):
    monkeypatch.setenv("RD__arm__ip", "127.0.0.1")
    assert config.get("arm.ip") == "127.0.0.1"
    monkeypatch.setenv("RD__hand__ports__udp", "9000")
    assert config.get("hand.ports.udp", as_type=int) == 9000


def test_cli(capsys):
    assert config.main(["arm.ip"]) == 0
    assert capsys.readouterr().out.strip() == "192.168.11.21"
    assert config.main(["nope.nope"]) == 1
    assert config.main(["nope.nope", "fallback"]) == 0


def test_no_ip_typed_anywhere_else():
    """The rule from the plan: addresses live in robot.yaml only. Scan every tracked source file."""
    import re
    import subprocess
    files = subprocess.run(["git", "ls-files", "src", "rig"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    ip = re.compile(r"\b192\.168\.\d+\.\d+\b")
    offenders = []
    for f in files:
        p = ROOT / f
        if p.suffix in (".stl", ".png", ".pgm", ".jpg", ".md", ".json", ".js", ".html", ".css", ".svg") or not p.is_file():
            continue
        if "/static/" in f or "/vendor/" in f:          # the pages' hint texts and vendored libraries
            continue
        try:
            text = p.read_text(errors="ignore")
        except OSError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if ip.search(line) and "test_config.py" not in f and not line.lstrip().startswith("#"):
                offenders.append(f"{f}:{n}: {line.strip()[:80]}")
    assert not offenders, "\n".join(offenders)


def test_values_kept_from_the_console_are_laid_over_the_file(tmp_path, monkeypatch):
    """The Backdoor's Settings section keeps changed robot.yaml values beside the data (rd_bringup.config.overlay): a
    key the file has, with a value of the same kind, and nothing else. A bad kept file changes nothing."""
    f = tmp_path / "settings" / "robot.yaml"
    monkeypatch.delenv(config.ENV_OVERLAY, raising=False)
    assert config.overlay_path() is None and config.overlay() == {}              # under pytest: off unless a file is named
    monkeypatch.setenv(config.ENV_OVERLAY, str(f))
    own = config.base()
    low, gain = own["battery"]["low_v"], own["arm"]["servoj"]["gain"]
    assert config.load() == own and config.overlay() == {}
    config.save_overlay({"battery.low_v": low + 1, "arm.servoj.gain": gain + 50, "arm.drive_guard.enabled": not own["arm"]["drive_guard"]["enabled"],
                         "audio.tts_voice": "another", "arm.workspace.no_go_xy": [0.1, 0.2, 0.3, 0.4]})
    got = config.load()
    assert got["battery"]["low_v"] == low + 1 and got["arm"]["servoj"]["gain"] == gain + 50 and got["audio"]["tts_voice"] == "another"
    assert got["arm"]["workspace"]["no_go_xy"] == [0.1, 0.2, 0.3, 0.4] and config.get("battery.low_v") == low + 1
    assert config.base()["battery"]["low_v"] == low and got["battery"]["full_v"] == own["battery"]["full_v"]      # the file itself is untouched
    # what is passed over: a key the file does not have, another kind of value, a section, where the kept values live
    f.write_text("battery.low_v: low\nno.such.key: 1\narm.servoj.gain: 310.5\nbattery: 3\nrobot.data: /tmp/x\narm.servoj.lookahead_time: 1\nbase.footprint: [1.0]\n")
    assert config.overlay() == {"arm.servoj.lookahead_time": 1.0}
    assert config.load()["battery"]["low_v"] == low and config.load()["robot"]["data"] == own["robot"]["data"]
    for junk in ("- a\n", ": : :", "just text", ""):
        f.write_text(junk)
        assert config.overlay() == {} and config.load() == own, junk
    config.save_overlay({"battery.low_v": low + 2})
    assert config.load()["battery"]["low_v"] == low + 2
    config.save_overlay({})
    assert not f.exists() and config.load() == own
