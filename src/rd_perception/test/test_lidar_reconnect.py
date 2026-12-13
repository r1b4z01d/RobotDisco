"""The back lidar's driver leaves when the lidar goes quiet, and is started again (ledger: "the S2E keeps
dropping off the network"). The driver is Slamtec's with provision/patches/rplidar_ros-exit-when-silent.patch; the
lidar here is a stand-in on UDP that answers the start-up questions and then sends no scan, which is what the real
one does after it lost its power or its link and came back.

    python3 -m pytest -q src/rd_perception/test/test_lidar_reconnect.py
"""
import os
import signal
import socket
import struct
import subprocess
import textwrap
import threading
import time

import pytest
from ament_index_python.packages import PackageNotFoundError, get_package_prefix

try:
    DRIVER = os.path.join(get_package_prefix('rplidar_ros'), 'lib', 'rplidar_ros', 'rplidar_node')
except PackageNotFoundError:
    DRIVER = ''
pytestmark = pytest.mark.skipif(not os.path.exists(DRIVER), reason='rplidar_ros (vendor/) is not built here')

SCAN_START = 0x82


class FakeLidar:
    """Answers who it is and that it is healthy (an A1 with old firmware, the shortest start-up), never scans."""

    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(('127.0.0.1', 0))
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self.commands = []
        self._stop = threading.Event()
        head = lambda size, kind: b'\xa5\x5a' + struct.pack('<I', size) + bytes([kind])
        self.answers = {0x50: head(20, 0x04) + bytes([0x18, 20, 1, 5]) + bytes(range(16)),     # device info
                        0x52: head(3, 0x06) + b'\x00\x00\x00',                                 # health: good
                        0x59: head(4, 0x15) + struct.pack('<HH', 500, 250)}                    # sample rate
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while not self._stop.is_set():
            try:
                data, who = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                return
            if len(data) > 1 and data[0] == 0xA5:
                self.commands.append(data[1])
                if data[1] in self.answers:
                    self.sock.sendto(self.answers[data[1]], who)

    def scan_starts(self):
        return self.commands.count(SCAN_START)

    def close(self):
        self._stop.set()
        self.thread.join(timeout=2)
        self.sock.close()


@pytest.fixture
def lidar():
    fake = FakeLidar()
    yield fake
    fake.close()


def driver(port, *more):
    return subprocess.Popen([DRIVER, '--ros-args', '-p', 'channel_type:=udp', '-p', 'udp_ip:=127.0.0.1', '-p', f'udp_port:={port}',
                             '-p', 'topic_name:=t_lidar_reconnect/scan', *more],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def wait_for(what, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if what():
            return True
        time.sleep(0.2)
    return False


def test_the_driver_leaves_when_the_lidar_sends_no_scan(lidar):
    p = driver(lidar.port, '-p', 'no_scan_exit_s:=4.0')
    try:
        out, _ = p.communicate(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    assert lidar.scan_starts() == 1, lidar.commands            # it did get as far as asking for scans
    assert p.returncode == 1, out
    assert 'no scan from the lidar for 4 s' in out


def test_without_the_setting_it_waits_as_upstream_does(lidar):
    p = driver(lidar.port)
    try:
        assert wait_for(lambda: lidar.scan_starts() == 1, 15), lidar.commands
        time.sleep(7.0)
        assert p.poll() is None                                # still waiting on the quiet lidar
        p.send_signal(signal.SIGINT)
        out, _ = p.communicate(timeout=15)
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 0, out
    assert 'no scan from the lidar' not in out


def test_respawn_starts_it_again_and_it_asks_for_scans_again(lidar, tmp_path):
    """The whole of it, as lidars.launch.py has the S2E: the driver leaves, launch starts it again, it reconnects."""
    launch_file = tmp_path / 'one_lidar.launch.py'
    launch_file.write_text(textwrap.dedent(f"""
        from launch import LaunchDescription
        from launch_ros.actions import Node

        def generate_launch_description():
            return LaunchDescription([
                Node(package='rplidar_ros', executable='rplidar_node', name='t_lidar_reconnect', output='screen',
                     respawn=True, respawn_delay=1.0,
                     parameters=[{{'channel_type': 'udp', 'udp_ip': '127.0.0.1', 'udp_port': {lidar.port},
                                  'topic_name': 't_lidar_reconnect/scan', 'no_scan_exit_s': 4.0}}]),
            ])
        """))
    p = subprocess.Popen(['ros2', 'launch', str(launch_file)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    try:
        again = wait_for(lambda: lidar.scan_starts() >= 2, 45)
    finally:
        os.killpg(p.pid, signal.SIGINT)
        try:
            out, _ = p.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out, _ = p.communicate()
    assert again, out
    assert 'no scan from the lidar for 4 s' in out


def test_the_launch_file_sets_it_for_the_back_lidar():
    import importlib.util
    spec = importlib.util.spec_from_file_location('lidars_launch', os.path.join(os.path.dirname(__file__), '..', 'launch', 'lidars.launch.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from launch_ros.actions import Node
    nodes = [e for e in mod.generate_launch_description().entities if isinstance(e, Node)]
    s2e = [n for n in nodes if getattr(n, '_Node__node_name', None) == 'rplidar_s2e_node']
    assert len(s2e) == 1
    assert getattr(s2e[0], '_ExecuteLocal__respawn') is True                         # what starts it again
    given = {''.join(part.text for part in name): value
             for group in getattr(s2e[0], '_Node__parameters') if isinstance(group, dict) for name, value in group.items()}
    assert given['no_scan_exit_s'] > 0
