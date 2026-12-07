"""The settings kept from the Backdoor page (rd_bringup/kept_params.py): the file, and that a node a launch starts
takes a kept value over its own launch file's."""
import json
import os
import subprocess
import sys
import textwrap

import pytest

from rd_bringup import kept_params


def test_the_file_round_trips_and_an_empty_one_is_removed(tmp_path):
    f = tmp_path / "settings" / "params.yaml"
    assert kept_params.load(f) == {} and kept_params.usable(f) is None
    data = {"/controller_server": {"FollowPath.max_vel_x": 0.3, "controller_frequency": 20.0},
            "/voice": {"follow_up_seconds": 8.0, "wake_phrases": ["robot disco", "hey disco"], "llm_enabled": False, "asr_threads": 4, "persona": "7"}}
    kept_params.save(data, f)
    assert kept_params.load(f) == data and kept_params.usable(f) == f
    text = f.read_text()
    assert "ros__parameters:" in text and "persona: '7'" in text and "controller_frequency: 20.0" in text      # types survive
    kept_params.save({"/voice": {}, "/controller_server": {}}, f)
    assert not f.exists() and kept_params.usable(f) is None
    kept_params.save({}, f)                                              # nothing to remove: no error
    # text is always in quotes: unquoted, ROS reads these as a switch or a number and the node refuses its own setting
    tricky = {"/voice": {"a": "y", "b": "1e5", "c": "true", "d": "it's: a #test", "e": ["no", "x"], "k": "", "on": 1}}
    kept_params.save(tricky, f)
    text = f.read_text()
    assert "a: 'y'" in text and "b: '1e5'" in text and "c: 'true'" in text and "- 'no'" in text and "'on': 1" in text
    assert kept_params.load(f) == tricky and kept_params.sound(f)
    for bad in ({"/v": {"a": None}}, {"/v": {"a": {"b": 1}}}, {"/v": {"a": []}}, {"/v": {"a": [1, "x"]}}, {"/v": {"a": float("nan")}}):
        with pytest.raises(ValueError):
            kept_params.save(bad, f)
    # one line that is not a plain value: what is good is still listed, and no node is handed the file
    f.write_text("/voice:\n  ros__parameters:\n    a: 1\n    b: {c: 2}\n/face:\n  ros__parameters:\n    w: 2.0\n")
    assert kept_params.load(f) == {"/voice": {"a": 1}, "/face": {"w": 2.0}} and not kept_params.sound(f) and kept_params.usable(f) is None
    f.unlink()
    assert kept_params.sound(f) and kept_params.overlay("/voice") == []
    for junk in ("", "just a string", "- a\n- list\n", "/voice: 3\n", "voice:\n  ros__parameters:\n    a: 1\n", ": : :"):
        f.write_text(junk)
        assert kept_params.load(f) == {} and kept_params.usable(f) is None, junk
        assert kept_params.sound(f) is (junk == ""), junk


def test_switched_off_and_pointed_elsewhere_by_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv(kept_params.ENV, raising=False)
    assert kept_params.file() is None                 # under pytest: never the values kept on the machine the test runs on
    monkeypatch.setenv(kept_params.ENV, "")
    assert kept_params.file() is None and kept_params.load() == {} and kept_params.usable() is None
    ext = kept_params.KeptParams()
    assert ext.prepare_for_execute(None, {"name": "x"}, None) == ([], {"name": "x"})
    f = tmp_path / "p.yaml"
    monkeypatch.setenv(kept_params.ENV, str(f))
    assert kept_params.file() == f
    assert ext.prepare_for_execute(None, {}, None) == ([], {})           # no file yet: nothing is added
    kept_params.save({"/n": {"a": 1}}, f)
    cmd, args = ext.prepare_for_execute(None, {}, None)
    assert [c[0].text for c in cmd] == ["--params-file", str(f)] and args == {}
    assert kept_params.overlay("/n") == [{"a": 1}] and kept_params.overlay("/other") == []      # for a component's launch entry
    f.write_text("/n:\n  ros__parameters:\n    a: [1, {b: 2}]\n")                                # damaged: handed to nobody
    assert ext.prepare_for_execute(None, {}, None) == ([], {}) and kept_params.overlay("/n") == []


PROBE = """
import json, sys
import rclpy
rclpy.init()
n = rclpy.create_node("kept_probe")
out = {k: n.declare_parameter(k, d).value for k, d in (("speed", 1.0), ("name", "none"), ("turns", 1), ("untouched", 5))}
json.dump(out, open(sys.argv[1], "w"))
rclpy.shutdown()
"""

LAUNCH = """
import sys
from launch import LaunchDescription
from launch.actions import RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch_ros.actions import Node


def generate_launch_description():
    probe = Node(executable=sys.executable, arguments=[{probe!r}, {out!r}], name="kept_probe",
                 parameters=[{{"speed": 2.0, "name": "from the launch file"}}])
    return LaunchDescription([probe, RegisterEventHandler(OnProcessExit(target_action=probe, on_exit=[Shutdown()]))])
"""

# The shapes the robot's own launch files have, with C++ nodes: a YAML file keyed by the node's name and then a
# dictionary (Nav2, the collision monitor), a namespace, and a component loaded into a container, whose launch entry
# ends with kept_params.overlay() because the container's command line does not reach it.
CPP_YAML = """
/kept_cpp:
  ros__parameters: {from_file: 1, from_both: 1, text: plain}
/ns/kept_cpp:
  ros__parameters: {from_file: 1, from_both: 1}
"""

CPP_LAUNCH = """
from launch import LaunchDescription
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode
from rd_bringup import kept_params


def generate_launch_description():
    def board(namespace=""):
        return Node(package="demo_nodes_cpp", executable="parameter_blackboard", name="kept_cpp", namespace=namespace,
                    parameters=[{yaml!r}, {{"from_both": 2, "from_dict": 2}}])
    part = ComposableNode(package="demo_nodes_cpp", plugin="demo_nodes_cpp::ParameterBlackboard", name="kept_part",
                          parameters=[{{"from_dict": 2, "untouched": 5}}, *kept_params.overlay("/kept_part")])
    return LaunchDescription([board(), board("ns"), ComposableNodeContainer(
        name="kept_container", namespace="", package="rclcpp_components", executable="component_container", composable_node_descriptions=[part])])
"""


def _launch(tmp_path, kept):
    probe, out, launch = tmp_path / "probe.py", tmp_path / "out.json", tmp_path / "probe.launch.py"
    probe.write_text(textwrap.dedent(PROBE))
    launch.write_text(textwrap.dedent(LAUNCH.format(probe=str(probe), out=str(out))))
    if out.exists():
        out.unlink()
    env = {**os.environ, kept_params.ENV: kept}
    r = subprocess.run(["ros2", "launch", str(launch)], env=env, capture_output=True, text=True, timeout=90)
    assert out.exists(), r.stdout[-2000:] + r.stderr[-2000:]
    return json.loads(out.read_text())


def test_a_launched_node_takes_the_kept_value_over_its_launch_files(tmp_path):
    """The real thing: `ros2 launch` of a node whose launch file sets speed 2.0. With a kept 3.5 the node runs at 3.5;
    with no kept file, at 2.0. Needs this package installed (the extension is an entry point)."""
    from importlib import metadata
    if not any(e.name == "rd_kept_params" for e in metadata.entry_points().select(group="launch_ros.node_action")):
        pytest.skip("rd_bringup is not built with the launch_ros.node_action entry point yet (colcon build --packages-select rd_bringup)")
    f = tmp_path / "params.yaml"
    assert _launch(tmp_path, "") == {"speed": 2.0, "name": "from the launch file", "turns": 1, "untouched": 5}
    assert _launch(tmp_path, str(f)) == {"speed": 2.0, "name": "from the launch file", "turns": 1, "untouched": 5}      # no file
    kept_params.save({"/kept_probe": {"speed": 3.5, "turns": 4}, "/somebody_else": {"speed": 9.0, "untouched": 0}}, f)
    assert _launch(tmp_path, str(f)) == {"speed": 3.5, "name": "from the launch file", "turns": 4, "untouched": 5}


def test_cpp_nodes_and_a_component_take_the_kept_values(tmp_path):
    """Kept values against a C++ node's YAML file and launch dictionary, in a namespace, and for a component in a
    container. Text that looks like a number stays text (a node refuses a number for a text parameter)."""
    import signal
    import time
    from importlib import metadata
    try:
        from ament_index_python.packages import get_package_prefix
        get_package_prefix("demo_nodes_cpp")
    except Exception:  # noqa: BLE001
        pytest.skip("demo_nodes_cpp is not installed here")
    if not any(e.name == "rd_kept_params" for e in metadata.entry_points().select(group="launch_ros.node_action")):
        pytest.skip("rd_bringup is not built with the launch_ros.node_action entry point yet")
    f, base, launch = tmp_path / "params.yaml", tmp_path / "base.yaml", tmp_path / "cpp.launch.py"
    base.write_text(textwrap.dedent(CPP_YAML))
    launch.write_text(textwrap.dedent(CPP_LAUNCH.format(yaml=str(base))))
    kept_params.save({"/kept_cpp": {"from_file": 9, "from_both": 9, "from_dict": 9, "text": "1e5"}, "/ns/kept_cpp": {"from_both": 8},
                      "/kept_part": {"from_dict": 9, "added": 2.5}}, f)
    env = {**os.environ, kept_params.ENV: str(f), "ROS_DOMAIN_ID": os.environ.get("ROS_DOMAIN_ID", "93")}
    proc = subprocess.Popen(["ros2", "launch", str(launch)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def get(node, name):
        r = subprocess.run(["ros2", "param", "get", node, name], env=env, capture_output=True, text=True, timeout=30)
        return r.stdout.strip()
    try:
        end = time.monotonic() + 40
        while time.monotonic() < end and "9" not in get("/kept_part", "from_dict"):
            time.sleep(1.0)
        got = {(n, p): get(n, p) for n, p in (("/kept_cpp", "from_file"), ("/kept_cpp", "from_both"), ("/kept_cpp", "from_dict"), ("/kept_cpp", "text"),
                                              ("/ns/kept_cpp", "from_file"), ("/ns/kept_cpp", "from_both"), ("/ns/kept_cpp", "from_dict"),
                                              ("/kept_part", "from_dict"), ("/kept_part", "added"), ("/kept_part", "untouched"))}
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    assert got == {("/kept_cpp", "from_file"): "Integer value is: 9", ("/kept_cpp", "from_both"): "Integer value is: 9",
                   ("/kept_cpp", "from_dict"): "Integer value is: 9", ("/kept_cpp", "text"): "String value is: 1e5",
                   ("/ns/kept_cpp", "from_file"): "Integer value is: 1", ("/ns/kept_cpp", "from_both"): "Integer value is: 8",
                   ("/ns/kept_cpp", "from_dict"): "Integer value is: 2",
                   ("/kept_part", "from_dict"): "Integer value is: 9", ("/kept_part", "added"): "Double value is: 2.5",
                   ("/kept_part", "untouched"): "Integer value is: 5"}, got
