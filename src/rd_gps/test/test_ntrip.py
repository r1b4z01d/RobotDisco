"""The RTK corrections relay (rd_gps/ntrip.py) against a stand-in caster and a stand-in receiver on this machine. The
positions here are invented (the NMEA standard's own example), and nothing leaves the machine."""
import base64
import socket
import threading
import time

from rd_gps import ntrip
from rd_gps.ntrip import Dechunk, Refused, Relay, Settings, coarse_gga, load_login, read_answer, request

GGA = "$GPGGA,123519,4807.0380,N,01131.0000,E,1,08,0.9,545.4,M,46.9,M,,*"


def sentence(body_and_star: str) -> str:
    body = body_and_star[1:-1]
    return f"${body}*{ntrip._checksum(body)}"


def test_the_position_sent_to_the_caster_is_rounded():
    """The caster picks the base station by the rover's position: a kilometre is near enough for that, and it is the
    home's position, so that is all it gets."""
    real = sentence(GGA)
    out = coarse_gga(real + "\r\n", 0.01)
    f = out.strip()[1:].split("*")[0].split(",")
    assert out.endswith("\r\n") and out.strip().split("*")[1] == ntrip._checksum(out.strip()[1:].split("*")[0])
    assert (f[2], f[3], f[4], f[5]) == ("4807.2000", "N", "01131.2000", "E")        # 48.1173 -> 48.12, 11.5167 -> 11.52
    assert f[9] == "550.0" and "4807.038" not in out and f[1] == "123519" and f[6:9] == ["1", "08", "0.9"]
    assert coarse_gga(real, 0) == real + "\r\n"                                     # 0: as the receiver gives it
    south_west = coarse_gga(sentence("$GNGGA,010203.00,3355.9700,S,15112.4000,W,4,20,0.6,12.0,M,20.0,M,1.0,0001*"), 0.01)
    f = south_west.strip()[1:].split("*")[0].split(",")
    assert (f[2], f[3], f[4], f[5]) == ("3355.8000", "S", "15112.6000", "W")
    assert coarse_gga(sentence("$GPGGA,123519,5959.9990,N,00059.9990,E,1,08,0.9,5.0,M,0,M,,*"), 0.01).split(",")[2:6] == ["6000.0000", "N", "00100.0000", "E"]
    for bad in (sentence("$GPGGA,123519,,,,,0,00,,,M,,M,,*"),                     # no fix
                real[:-2] + "00",                                                   # a damaged sentence
                sentence("$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*"), "", "garbage"):
        assert coarse_gga(bad, 0.01) is None, bad


def test_the_login_comes_from_a_file_on_the_robot_only(tmp_path):
    f = tmp_path / "ntrip.env"
    assert load_login(str(f)) is None
    f.write_text("# onocoy\nNTRIP_USERNAME=someone\n")
    assert load_login(str(f)) is None                                               # half a login is none
    f.write_text("# onocoy\nexport NTRIP_USERNAME = someone\nNTRIP_PASSWORD='p=ss word'\n")
    assert load_login(str(f)) == ("someone", "p=ss word")
    v1, v2 = request(Settings.of({"caster": "c.example", "port": 2101, "mountpoint": "MP"}), "someone", "pw"), \
        request(Settings.of({"caster": "c.example", "port": 2121, "mountpoint": "MP", "version": 2}), "someone", "pw")
    auth = b"Authorization: Basic " + base64.b64encode(b"someone:pw")
    assert v1.startswith(b"GET /MP HTTP/1.0\r\n") and auth in v1 and v1.endswith(b"\r\n\r\n") and b"Ntrip-Version" not in v1
    assert v2.startswith(b"GET /MP HTTP/1.1\r\nHost: c.example:2121\r\nNtrip-Version: Ntrip/2.0\r\n") and auth in v2
    assert Settings.of({"caster": "c.example"}).missing() == ["mountpoint", "login_file", "receiver", "receiver_port"]


def test_the_casters_answers():
    def answer(*parts):
        left = list(parts)
        return read_answer(lambda: left.pop(0) if left else b"")
    assert answer(b"ICY 200 OK\r\n\r\n\xd3\x00\x13") == (False, b"\xd3\x00\x13")
    assert answer(b"ICY 20", b"0 OK\r\n", ) == (False, b"")
    assert answer(b"HTTP/1.1 200 OK\r\nNtrip-Version: Ntrip/2.0\r\nTransfer-Encoding: chunked\r\n", b"\r\n3\r\nabc\r\n") == (True, b"3\r\nabc\r\n")
    assert answer(b"HTTP/1.1 200 OK\r\n\r\nxyz") == (False, b"xyz")
    for reply, code in ((b"HTTP/1.1 401 Unauthorized\r\n\r\nsecret words", 401), (b"SOURCETABLE 200 OK\r\nSTR;A;B\r\n", 404),
                        (b"HTTP/1.1 200 OK\r\nContent-Type: gnss/sourcetable\r\n\r\nSTR;", 404), (b"HTTP/1.0 503 Busy\r\n\r\n", 503), (b"hello there\r\n", 0),
                        (b"HTTP/1.1 403 Forbidden\r\n\r\n", 403)):                # onocoy: a right login whose plan is not switched on
        try:
            answer(reply)
            raise AssertionError(reply)
        except Refused as e:
            assert e.code == code and "secret" not in e.why and "STR" not in e.why
    d = Dechunk()
    assert d.feed(b"3\r\nab") == b"ab" and d.feed(b"c\r") == b"c" and d.feed(b"\n4;x=1\r\nwxyz\r\n") == b"wxyz" and d.feed(b"1\r\n!\r\n") == b"!"


class Peer:
    """A listening socket on this machine and what one connection to it did."""
    def __init__(self, serve):
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(4)
        self.port, self.got, self.connections, self.done = self.srv.getsockname()[1], b"", 0, threading.Event()
        threading.Thread(target=self._accept, args=(serve,), daemon=True).start()

    def _accept(self, serve):
        while not self.done.is_set():
            try:
                conn, _ = self.srv.accept()
            except OSError:
                return
            self.connections += 1
            threading.Thread(target=serve, args=(self, conn), daemon=True).start()

    def close(self):
        self.done.set()
        self.srv.close()


def receiver(peer, conn):                       # puts out its position, takes the corrections
    conn.settimeout(0.05)
    while not peer.done.is_set():
        try:
            conn.sendall((sentence(GGA) + "\r\n").encode())
            data = conn.recv(4096)
            if not data:
                return
            peer.got += data
        except socket.timeout:
            pass
        except OSError:
            return


def wait_for(pred, seconds=5.0):
    end = time.time() + seconds
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def run(cfg, logs):
    relay = Relay(cfg, log=logs.append)
    threading.Thread(target=relay.run, daemon=True).start()
    return relay


def test_corrections_go_to_the_receiver_and_a_rounded_position_to_the_caster(tmp_path):
    rtcm = bytes([0xD3, 0x00, 0x04, 1, 2, 3, 4]) * 40
    for version in (1, 2):
        def caster(peer, conn, version=version):
            conn.settimeout(2.0)
            head = b""
            while b"\r\n\r\n" not in head:
                head += conn.recv(4096)
            peer.got += head
            conn.sendall(b"ICY 200 OK\r\n\r\n" if version == 1 else b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
            conn.settimeout(0.05)
            while not peer.done.is_set():
                try:
                    conn.sendall(rtcm if version == 1 else b"%x\r\n%s\r\n" % (len(rtcm), rtcm))
                    peer.got += conn.recv(4096)
                except socket.timeout:
                    pass
                except OSError:
                    return
        rx, cs, logs = Peer(receiver), Peer(caster), []
        login = tmp_path / f"ntrip{version}.env"
        login.write_text("NTRIP_USERNAME=rover-user\nNTRIP_PASSWORD=rover-pass\n")
        relay = run(Settings.of({"caster": "127.0.0.1", "port": cs.port, "mountpoint": "NRBY_ADV", "version": version, "gga_every_s": 0.1,
                                 "login_file": str(login), "receiver": "127.0.0.1", "receiver_port": rx.port}), logs)
        try:
            assert wait_for(lambda: len(rx.got) >= 3 * len(rtcm) and cs.got.count(b"GGA") >= 3), (len(rx.got), cs.got[-200:], logs)
            assert rx.got[:len(rtcm)] == rtcm and rx.got[:3 * len(rtcm)] == rtcm * 3            # untouched, chunks or not
            assert b"GET /NRBY_ADV HTTP/1." in cs.got and base64.b64encode(b"rover-user:rover-pass") in cs.got
            assert b"4807.2000,N,01131.2000,E" in cs.got and b"4807.038" not in cs.got       # rounded: never where it really is
            assert relay.passed >= 3 * len(rtcm) and logs[-1] == "ntrip: connected to 127.0.0.1, mountpoint NRBY_ADV: corrections are going to the receiver"
            said = " ".join(logs)
            for secret in ("rover-user", "rover-pass", base64.b64encode(b"rover-user:rover-pass").decode(), "GGA", "4807"):
                assert secret not in said, secret
        finally:
            relay.stop.set()
            rx.close()
            cs.close()


def test_without_a_login_it_connects_to_nothing(tmp_path):
    logs = []

    def opener(*a):
        raise AssertionError("a connection without a login")
    relay = Relay(Settings.of({"caster": "c.example", "mountpoint": "MP", "login_file": str(tmp_path / "none.env"), "receiver": "r.example", "receiver_port": 1}), log=logs.append, opener=opener)
    threading.Thread(target=relay.run, daemon=True).start()
    assert wait_for(lambda: logs) and "no login yet" in logs[0] and "connecting to nothing" in logs[0]
    relay.stop.set()
    logs2 = []
    idle = Relay(Settings.of({}), log=logs2.append, opener=opener)                     # nothing in robot.yaml at all
    threading.Thread(target=idle.run, daemon=True).start()
    assert wait_for(lambda: logs2) and "not set up" in logs2[0]
    idle.stop.set()


def test_a_refused_login_is_said_once_and_not_hammered(tmp_path):
    def caster(peer, conn):
        conn.settimeout(2.0)
        conn.recv(4096)
        conn.sendall(b"HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Basic realm=\"private words\"\r\n\r\nno such user rover-user")
        conn.close()
    rx, cs, logs = Peer(receiver), Peer(caster), []
    login = tmp_path / "ntrip.env"
    login.write_text("NTRIP_USERNAME=rover-user\nNTRIP_PASSWORD=wrong\n")
    relay = run(Settings.of({"caster": "127.0.0.1", "port": cs.port, "mountpoint": "NRBY_ADV", "login_file": str(login),
                             "receiver": "127.0.0.1", "receiver_port": rx.port}), logs)
    try:
        assert wait_for(lambda: logs), logs
        time.sleep(0.5)
        assert logs == ["ntrip: the caster refused the login"] and cs.connections == 1 and rx.got == b""
    finally:
        relay.stop.set()
        rx.close()
        cs.close()


def test_a_receiver_port_that_is_not_open_is_said_without_touching_the_caster(tmp_path):
    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    port = closed.getsockname()[1]
    closed.close()
    login = tmp_path / "ntrip.env"
    login.write_text("NTRIP_USERNAME=u\nNTRIP_PASSWORD=p\n")
    logs = []
    relay = run(Settings.of({"caster": "192.0.2.1", "port": 2101, "mountpoint": "MP", "login_file": str(login), "receiver": "127.0.0.1", "receiver_port": port}), logs)
    try:
        assert wait_for(lambda: logs) and "corrections port" in logs[0] and "is not open" in logs[0]
    finally:
        relay.stop.set()


def test_the_receivers_address_is_robot_yamls_and_typed_nowhere_in_the_package():
    """Addresses are kept in robot.yaml alone (rd_bringup's test_no_ip_typed_anywhere_else): the driver's connection is
    gps.device, handed over by the launch file, and the relay's is gps.rtk.receiver, with no address of its own."""
    import re
    from pathlib import Path
    import yaml
    from launch import LaunchContext
    from launch_ros.actions import Node
    from rd_bringup import config as rd_config
    pkg = Path(__file__).resolve().parents[1]
    assert Settings().receiver == "" and "receiver" in Settings().missing()
    own = yaml.safe_load((pkg / "config" / "gps.yaml").read_text())["/**"]["ros__parameters"]
    assert "device" not in own
    for f in list((pkg / "rd_gps").glob("*.py")) + [pkg / "config" / "gps.yaml", pkg / "launch" / "gps.launch.py"]:
        assert not re.search(r"\b\d+\.\d+\.\d+\.\d+\b", f.read_text()), f.name
    device = rd_config.get("gps.device")
    assert re.fullmatch(r"tcp://[\w.]+:\d+", device)
    assert rd_config.get("gps.rtk.receiver") in device                       # one receiver, one address
    spec = {}
    exec(compile((pkg / "launch" / "gps.launch.py").read_text(), "gps.launch.py", "exec"), spec)
    driver = next(e for e in spec["generate_launch_description"]().entities if isinstance(e, Node) and e.node_executable == "septentrio_gnss_driver_node")
    given = {}
    for part in driver._Node__parameters:
        if isinstance(part, dict):
            for name, value in part.items():
                given["".join(x.perform(LaunchContext()) for x in name)] = "".join(x.perform(LaunchContext()) for x in value)
    assert {k: yaml.safe_load(v) for k, v in given.items()} == {"device": device}      # launch hands a string over as YAML
