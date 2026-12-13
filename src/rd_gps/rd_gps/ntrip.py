"""RTK corrections for the receiver: an NTRIP client on the robot that hands what the caster sends to the receiver.

The receiver hangs on a USB network link with no way to the internet, so it cannot fetch corrections itself. The
driver opens a port on it for corrections (gps.yaml, rtk_settings.ip_server_1); this program connects to that port
and to the caster (robot.yaml, gps.rtk), passes the caster's bytes to the receiver untouched, and passes the
receiver's position (an NMEA GGA sentence, which it puts out on the same port) to the caster, which picks the base
station by it. Not a ROS node: two sockets and nothing else.

What it keeps to itself:
- The login. It is read from a file that exists on the robot only (gps.rtk.login_file: NTRIP_USERNAME=... and
  NTRIP_PASSWORD=..., one a line), never from a parameter, a command line or the repository. With no such file this
  program connects to nothing and says so once.
- The position. The caster needs to know roughly where the rover is, not where exactly: the GGA sent on is rounded
  to gps.rtk.gga_round_deg (0.01 degrees is about a kilometre), which still picks the same base station. The
  corrections are the base station's own measurements, so the rounding costs no accuracy.
- Nothing it logs holds the login, a GGA sentence or what the caster answered beyond its status number.
"""
from __future__ import annotations

import base64
import os
import select
import signal
import socket
import ssl
import threading
import time
from dataclasses import dataclass, fields
from typing import Callable, Optional

USER_AGENT = "NTRIP rd-gps/1.0"
QUIET_S = 30.0           # a caster that sends nothing this long is connected to again
WAIT_FIX_S = 30.0        # how long the receiver is waited on for a first position before saying so
REFUSED_S = 300.0        # after the caster refused the login: do not hammer it (so a plan switched on is picked up in five minutes)
RETRY_S = (5.0, 10.0, 20.0, 40.0, 60.0)


@dataclass
class Settings:
    caster: str = ""
    port: int = 2101
    tls: bool = False
    mountpoint: str = ""
    version: int = 1                 # NTRIP 1 (the answer is "ICY 200 OK" and then the corrections) or 2 (HTTP/1.1)
    gga_every_s: float = 10.0
    gga_round_deg: float = 0.01      # 0: the position as the receiver gives it
    login_file: str = ""
    receiver: str = ""               # the receiver's address on its USB network link (robot.yaml, gps.rtk.receiver)
    receiver_port: int = 0

    @classmethod
    def of(cls, d: Optional[dict]) -> "Settings":
        d = d or {}
        out = cls()
        for f in fields(cls):
            if d.get(f.name) not in (None, ""):
                setattr(out, f.name, type(getattr(out, f.name))(d[f.name]))
        return out

    def missing(self) -> list:
        return [n for n in ("caster", "mountpoint", "login_file", "receiver", "receiver_port") if not getattr(self, n)]


def load_login(path: str) -> Optional[tuple]:
    """(username, password) from a KEY=value file, or None when the file or either value is not there."""
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    got = {}
    for line in lines:
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        got[k.strip()] = v
    user, password = got.get("NTRIP_USERNAME"), got.get("NTRIP_PASSWORD")
    return (user, password) if user and password else None


def _checksum(body: str) -> str:
    c = 0
    for ch in body.encode("ascii", "replace"):
        c ^= ch
    return f"{c:02X}"


def _degrees(dm: str, hemi: str) -> float:
    v = float(dm)
    d = int(v // 100)
    out = d + (v - 100 * d) / 60.0
    return -out if hemi in ("S", "W") else out


def _dm(value: float, width: int) -> str:
    value = abs(value)
    d = int(value)
    m = (value - d) * 60.0
    if m >= 59.99995:                # 60.0000 minutes is the next degree
        d, m = d + 1, 0.0
    return f"{d:0{width}d}{m:07.4f}"


def coarse_gga(sentence: str, step_deg: float) -> Optional[str]:
    """The GGA sentence to send the caster: the receiver's own, its position rounded to `step_deg` degrees (and its
    height to 10 m), with a new checksum. None when the sentence is no GGA, is damaged, or holds no fix."""
    s = sentence.strip()
    if not s.startswith("$") or "*" not in s:
        return None
    body, _, given = s[1:].partition("*")
    f = body.split(",")
    if len(f) < 10 or not f[0].endswith("GGA") or _checksum(body) != given.strip().upper()[:2]:
        return None
    if f[6] in ("", "0") or not f[2] or not f[4]:
        return None
    try:
        lat, lon = _degrees(f[2], f[3]), _degrees(f[4], f[5])
        if step_deg > 0:
            lat, lon = round(lat / step_deg) * step_deg, round(lon / step_deg) * step_deg
            f[2], f[3] = _dm(lat, 2), "S" if lat < 0 else "N"
            f[4], f[5] = _dm(lon, 3), "W" if lon < 0 else "E"
            if f[9]:
                f[9] = f"{round(float(f[9]) / 10.0) * 10.0:.1f}"
    except ValueError:
        return None
    body = ",".join(f)
    return f"${body}*{_checksum(body)}\r\n"


def request(cfg: Settings, user: str, password: str) -> bytes:
    auth = base64.b64encode(f"{user}:{password}".encode()).decode()
    if cfg.version >= 2:
        head = [f"GET /{cfg.mountpoint} HTTP/1.1", f"Host: {cfg.caster}:{cfg.port}", "Ntrip-Version: Ntrip/2.0",
                f"User-Agent: {USER_AGENT}", f"Authorization: Basic {auth}", "Connection: close"]
    else:
        head = [f"GET /{cfg.mountpoint} HTTP/1.0", f"User-Agent: {USER_AGENT}", f"Authorization: Basic {auth}"]
    return ("\r\n".join(head) + "\r\n\r\n").encode()


class Refused(Exception):
    """The caster answered, and not with the corrections. `.code` is its status number, `.why` a few words."""
    def __init__(self, code: int, why: str):
        super().__init__(why)
        self.code, self.why = code, why


def read_answer(recv: Callable[[], bytes]) -> tuple:
    """The caster's answer to the request: (chunked, the corrections that came with it). Raises Refused."""
    buf = b""
    while b"\r\n" not in buf:
        more = recv()
        if not more:
            raise ConnectionError("the caster closed the connection")
        buf += more
        if len(buf) > 65536:
            raise Refused(0, "the caster's answer is not NTRIP")
    first, _, rest = buf.partition(b"\r\n")
    words = first.decode("latin-1").split()
    if words[:2] == ["ICY", "200"]:
        return False, rest[2:] if rest.startswith(b"\r\n") else rest
    if words[:1] == ["SOURCETABLE"]:
        raise Refused(404, "the caster has no such mountpoint (it sent its list instead)")
    if not words or not words[0].startswith("HTTP/") or len(words) < 2 or not words[1].isdigit():
        raise Refused(0, "the caster's answer is not NTRIP")
    code = int(words[1])
    if code == 401:
        raise Refused(401, "the caster refused the login")
    if code == 403:                  # onocoy: the name and password are right, the credential is not enabled or has no credit
        raise Refused(403, "the caster knows the login but will not serve it (403): is the subscription active and in credit?")
    if code != 200:
        raise Refused(code, f"the caster answered {code}")
    while b"\r\n\r\n" not in b"\r\n" + rest:
        more = recv()
        if not more:
            raise ConnectionError("the caster closed the connection")
        rest += more
        if len(rest) > 65536:
            raise Refused(0, "the caster's answer is not NTRIP")
    head, _, body = (b"\r\n" + rest).partition(b"\r\n\r\n")
    lines = [ln.decode("latin-1").lower() for ln in head.split(b"\r\n") if ln]
    if any(ln.startswith("content-type:") and "sourcetable" in ln for ln in lines):
        raise Refused(404, "the caster has no such mountpoint (it sent its list instead)")
    return any(ln.startswith("transfer-encoding:") and "chunked" in ln for ln in lines), body


class Dechunk:
    """HTTP/1.1 chunked transfer, as an NTRIP 2 caster may send the corrections: the payload out of the chunks."""
    def __init__(self):
        self.buf, self.left = b"", 0          # left: bytes of the current chunk still to come (-1: its closing CRLF)

    def feed(self, data: bytes) -> bytes:
        self.buf += data
        out = b""
        while self.buf:
            if self.left > 0:
                take, self.buf = self.buf[:self.left], self.buf[self.left:]
                out += take
                self.left -= len(take)
                if self.left == 0:
                    self.left = -1
            elif self.left == -1:
                if len(self.buf) < 2:
                    break
                self.buf, self.left = self.buf[2:], 0
            else:
                if b"\r\n" not in self.buf:
                    break
                size, _, self.buf = self.buf.partition(b"\r\n")
                try:
                    self.left = int(size.split(b";")[0].strip() or b"0", 16)
                except ValueError:
                    raise ConnectionError("the caster's chunks are damaged") from None
                if self.left == 0:
                    raise ConnectionError("the caster ended the stream")
        return out


def _open(host: str, port: int, tls: bool, timeout: float = 8.0):
    s = socket.create_connection((host, port), timeout=timeout)
    if tls:
        s = ssl.create_default_context().wrap_socket(s, server_hostname=host)
    return s


class Relay:
    def __init__(self, cfg: Settings, log: Callable[[str], None] = print, opener: Callable = _open,
                 clock: Callable[[], float] = time.monotonic):
        self.cfg, self.log, self.opener, self.clock = cfg, log, opener, clock
        self.stop = threading.Event()
        self._said = ""
        self.passed = 0                      # bytes of corrections handed to the receiver, in all
        self.state = "starting"

    def say(self, what: str) -> None:
        """A line in the log when the state changes, not once a try."""
        self.state = what
        if what != self._said:
            self._said = what
            self.log(f"ntrip: {what}")

    def run(self) -> None:
        cfg, tries = self.cfg, 0
        if cfg.missing():
            self.say("not set up (robot.yaml gps.rtk lacks " + ", ".join(cfg.missing()) + "): idle")
            self.stop.wait()
            return
        while not self.stop.is_set():
            login = load_login(cfg.login_file)
            if login is None:
                self.say(f"no login yet ({cfg.login_file} with NTRIP_USERNAME and NTRIP_PASSWORD): connecting to nothing")
                self.stop.wait(30.0)
                continue
            wait = RETRY_S[min(tries, len(RETRY_S) - 1)]
            try:
                self.once(login)
                tries = 0
            except Refused as e:
                self.say(e.why)
                wait, tries = (REFUSED_S if e.code in (401, 403, 404) else 60.0), 0
            except _NoReceiver as e:
                self.say(str(e))
                tries += 1
            except (OSError, ConnectionError, TimeoutError) as e:        # never the text of an error from the caster's side
                self.say(f"the link to the caster dropped ({type(e).__name__}): trying again")
                tries += 1
            self.stop.wait(wait)

    def once(self, login: tuple) -> None:
        """One connection: the receiver, its position, the caster, then corrections one way and the position the other
        until either side drops."""
        cfg = self.cfg
        try:
            rx = self.opener(cfg.receiver, cfg.receiver_port, False)
        except OSError:
            raise _NoReceiver(f"the receiver's corrections port ({cfg.receiver}:{cfg.receiver_port}) is not open: is rd_gps's driver up?") from None
        caster = None
        try:
            lines, gga, since = _Lines(), None, self.clock()
            while gga is None and not self.stop.is_set():                # the caster picks the base station by this
                for line in lines.feed(self._read(rx, 1.0)):
                    gga = coarse_gga(line, cfg.gga_round_deg) or gga
                if gga is None and self.clock() - since > WAIT_FIX_S:
                    self.say("waiting for the receiver's first position (no fix yet, or it sends none on the corrections port)")
            if gga is None:
                return
            try:
                caster = self.opener(cfg.caster, cfg.port, cfg.tls)
                caster.settimeout(8.0)
                caster.sendall(request(cfg, *login))
                chunked, data = read_answer(lambda: caster.recv(4096))
            except Refused:
                raise
            except (OSError, ssl.SSLError):
                raise ConnectionError("no connection to the caster") from None
            caster.sendall(gga.encode())
            caster.settimeout(0.25)
            unchunk = Dechunk() if chunked else None
            last_gga = last_data = last_note = self.clock()
            noted = self.passed
            self.say(f"connected to {cfg.caster}, mountpoint {cfg.mountpoint}: corrections are going to the receiver")
            while not self.stop.is_set():
                if data:
                    data = unchunk.feed(data) if unchunk else data
                    if data:
                        rx.sendall(data)
                        self.passed += len(data)
                        last_data = self.clock()
                for line in lines.feed(self._read(rx, 0.0)):
                    gga = coarse_gga(line, cfg.gga_round_deg) or gga
                now = self.clock()
                if now - last_gga >= cfg.gga_every_s:
                    caster.sendall(gga.encode())
                    last_gga = now
                if now - last_data > QUIET_S:
                    raise TimeoutError("the caster went quiet")
                if now - last_note >= 600.0:                             # a sign of life in the log every ten minutes
                    self.log(f"ntrip: {(self.passed - noted) / 1024.0:.0f} kB of corrections in the last ten minutes")
                    last_note, noted = now, self.passed
                try:
                    data = caster.recv(4096)
                    if not data:
                        raise ConnectionError("the caster closed the connection")
                except (socket.timeout, ssl.SSLWantReadError):
                    data = b""
        finally:
            for s in (caster, rx):
                try:
                    if s is not None:
                        s.close()
                except OSError:
                    pass

    @staticmethod
    def _read(rx, timeout: float) -> bytes:
        ready, _, _ = select.select([rx], [], [], timeout)
        if not ready:
            return b""
        data = rx.recv(4096)
        if not data:
            raise _NoReceiver("the receiver closed its corrections port")
        return data


class _NoReceiver(Exception):
    pass


class _Lines:
    def __init__(self):
        self.buf = b""

    def feed(self, data: bytes) -> list:
        self.buf = (self.buf + data)[-8192:]
        *whole, self.buf = self.buf.split(b"\n")
        return [w.decode("ascii", "replace") for w in whole]


def main() -> None:
    from rd_bringup import config as rd_config
    relay = Relay(Settings.of(rd_config.get("gps.rtk", {})), log=lambda s: print(s, flush=True))
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: relay.stop.set())
    while not relay.stop.is_set():
        try:
            relay.run()
        except Exception as e:  # noqa: BLE001  whatever went wrong, the unit stays up and the login stays out of the log
            print(f"ntrip: stopped by {type(e).__name__}: starting again in a minute", flush=True)
            relay.stop.wait(60.0)
    os._exit(0)


if __name__ == "__main__":
    main()
