"""The pictures the LED matrix panels can show besides their own effect: the "panel expressions".

    tick  cross  question  listening  thinking  battery  arrows  zzz  stop  disco  number      (and heart, from wled_panels)

frame(name, width, height, boxes, t, ...) gives one RGB frame (row-major bytes, width * height * 3) with the picture
drawn once in each box (a box is one panel: x0, y0, x1, y1). t is the seconds since the expression started: every one
is a function of t alone, so two calls with the same arguments give the same frame. Drawn for the robot's 32 x 48
panels; any box of about that shape works.

Who shows them and when is not decided here: rd_manager/panel_show.py plays them (the console's Backdoor page lists
them with a switch and a trigger each). No ROS, numpy only.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from .wled_panels import heart_frame

# name -> label, how long one showing lasts when triggered (s), what it is, when it comes up by itself
EXPRESSIONS = {
    "tick":      dict(label="Tick", seconds=2.5, what="a green check mark", auto="a drive or an arm task ends well"),
    "cross":     dict(label="Cross", seconds=2.5, what="a red X", auto="a drive or an arm task fails"),
    "question":  dict(label="Question mark", seconds=3.0, what="a question mark", auto="it did not understand what was said"),
    "listening": dict(label="Listening", seconds=4.0, what="a soft pulsing ring", auto="after its name, while it waits for the rest"),
    "thinking":  dict(label="Thinking", seconds=4.0, what="an arc chasing round", auto="while it works out an answer"),
    "battery":   dict(label="Battery", seconds=5.0, what="the battery, filled to its charge", auto="for 5 s a minute at 15 % and under, and when it answers a question about its battery"),
    "arrows":    dict(label="Arrows", seconds=4.0, what="chevrons running the way each side moves", auto="while the wheels turn"),
    "zzz":       dict(label="Zzz", seconds=8.0, what="drifting Z's", auto="after 10 minutes with nothing going on"),
    "stop":      dict(label="Stop", seconds=4.0, what="an amber warning triangle", auto="something is inside the stop polygon, and after HALT"),
    "disco":     dict(label="Disco ball", seconds=8.0, what="a turning mirror ball", auto="while music plays"),
    # Bryan, 2026-12-13: "Robot Disco should count 1, 2, 3 verbally when the count expression is ran. The LED matrix
    # should display the same count down."
    "number":    dict(label="Number", seconds=2.0, what="a number, 1 to 3, filling the panel", auto="with the arm's Count: each number as it is said"),
}
NAMES = tuple(EXPRESSIONS)

GREEN, RED, AMBER, YELLOW = (0, 220, 60), (255, 25, 25), (255, 140, 0), (255, 200, 0)
CYAN, VIOLET, BLUE, WHITE = (0, 170, 255), (150, 100, 255), (70, 120, 255), (255, 255, 255)


# ---- drawing: everything is a coverage map (0..1 per pixel) times a colour, added into the box
def _grid(bw: int, bh: int):
    """Pixel centres of a box, origin at its middle: (X right, Y down)."""
    xs = np.arange(bw, dtype=np.float32) + 0.5 - bw / 2.0
    ys = np.arange(bh, dtype=np.float32) + 0.5 - bh / 2.0
    return np.meshgrid(xs, ys)


def _seg(X, Y, x0, y0, x1, y1):
    """Distance of every pixel from the segment (x0, y0) - (x1, y1)."""
    dx, dy = x1 - x0, y1 - y0
    L2 = dx * dx + dy * dy
    if L2 <= 1e-9:
        return np.hypot(X - x0, Y - y0)
    u = np.clip(((X - x0) * dx + (Y - y0) * dy) / L2, 0.0, 1.0)
    return np.hypot(X - (x0 + u * dx), Y - (y0 + u * dy))


def _stroke(d, width: float):
    """Coverage of a line `width` pixels thick from a distance map: soft over one pixel at the edge."""
    return np.clip(width / 2.0 + 0.5 - d, 0.0, 1.0)


def _path(X, Y, pts: Sequence, width: float, upto: float = 1.0):
    """A polyline drawn from its start as far as the fraction `upto` of its length."""
    lens = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
    left = max(0.0, min(1.0, upto)) * sum(lens)
    cov = np.zeros_like(X)
    for (a, b), ln in zip(zip(pts, pts[1:]), lens):
        if left <= 0.0 or ln <= 0.0:
            break
        k = min(1.0, left / ln)
        cov = np.maximum(cov, _stroke(_seg(X, Y, a[0], a[1], a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k), width))
        left -= ln
    return cov


def _paint(img, cov, colour, k: float = 1.0):
    img += cov[..., None] * (np.asarray(colour, dtype=np.float32) * k)


def _hash(a, b=0.0, c=0.0):
    """A steady pseudo-random 0..1 from numbers (arrays allowed): the two panels must show the same picture."""
    v = np.sin(np.asarray(a, dtype=np.float64) * 127.1 + np.asarray(b, dtype=np.float64) * 311.7 + np.asarray(c, dtype=np.float64) * 74.7) * 43758.5453
    return v - np.floor(v)


# ---- the ten
def _tick(X, Y, t, **_):
    img = np.zeros(X.shape + (3,), np.float32)
    _paint(img, _path(X, Y, [(-10, 1), (-4, 8), (10, -8)], 3.4, upto=t / 0.35), GREEN)
    return img


def _cross(X, Y, t, **_):
    img = np.zeros(X.shape + (3,), np.float32)
    cov = np.maximum(_path(X, Y, [(-9, -9), (9, 9)], 3.4, upto=t / 0.2), _path(X, Y, [(9, -9), (-9, 9)], 3.4, upto=(t - 0.2) / 0.2))
    _paint(img, cov, RED)
    return img


def _question(X, Y, t, **_):
    img = np.zeros(X.shape + (3,), np.float32)
    Y = Y - 1.5 * math.sin(t * 3.0)                                   # it bobs a little
    # the hook: three quarters of a circle from its left round over the top to straight down, then the stem and the dot
    hook = [(7.0 * math.cos(a), -7.0 + 7.0 * math.sin(a)) for a in np.linspace(math.pi, 2.5 * math.pi, 20)]
    cov = np.maximum(_path(X, Y, hook + [(0.0, 5.0)], 3.2), _stroke(np.hypot(X, Y - 11.5), 3.6))
    _paint(img, cov, YELLOW)
    return img


def _listening(X, Y, t, **_):
    img = np.zeros(X.shape + (3,), np.float32)
    beat = 0.5 + 0.5 * math.sin(t * 2.0 * math.pi / 1.3)
    r = np.hypot(X, Y)
    _paint(img, _stroke(np.abs(r - (8.5 + 3.5 * beat)), 2.4), CYAN, 0.45 + 0.55 * beat)
    _paint(img, _stroke(r, 5.0), CYAN, 0.9)
    return img


def _thinking(X, Y, t, **_):
    img = np.zeros(X.shape + (3,), np.float32)
    r = np.hypot(X, Y)
    head = t * 2.0 * math.pi / 1.1                                    # once round in 1.1 s, clockwise on the panel
    behind = np.mod(head - np.arctan2(Y, X), 2.0 * math.pi)           # how far behind the head, 0 .. 2 pi
    tail = np.clip(1.0 - behind / (1.5 * math.pi), 0.0, 1.0) ** 1.6
    _paint(img, _stroke(np.abs(r - 10.5), 3.0) * tail, VIOLET)
    return img


def _battery(X, Y, t, level: Optional[float] = None, **_):
    img = np.zeros(X.shape + (3,), np.float32)
    level = 0.6 if level is None else max(0.0, min(1.0, float(level)))
    colour = GREEN if level > 0.5 else AMBER if level > 0.25 else RED
    if level <= 0.10 and (t * 2.0) % 1.0 > 0.5:                      # nearly empty: it blinks
        return img
    hw, top, bot = 9.0, -14.0, 16.0                                   # the body; the terminal sits on top of it
    edge = np.maximum(np.abs(X) - hw, np.maximum(top - Y, Y - bot))   # signed distance from the body's outline
    _paint(img, _stroke(np.abs(edge), 2.0), WHITE, 0.75)
    _paint(img, ((np.abs(X) <= 4.0) & (Y >= top - 4.0) & (Y < top - 1.0)).astype(np.float32), WHITE, 0.75)
    inner_top, inner_bot = top + 3.0, bot - 3.0
    fill_top = inner_bot - (inner_bot - inner_top) * level
    _paint(img, ((np.abs(X) <= hw - 3.0) & (Y <= inner_bot) & (Y >= fill_top)).astype(np.float32), colour)
    return img


ARROW_SPEED = 14.0           # LEDs a second: about one a frame, so the chevrons glide


def _arrows(X, Y, t, way: float = 1.0, shift: Optional[float] = None, **_):
    """Chevrons from the panel's top edge to its bottom, running to the picture's right (way > 0) or left (< 0), as
    bright as |way| (0 = a dark panel). They
    have moved `shift` LEDs along; left out, that is ARROW_SPEED times t. The speed is always the same: the player
    counts `shift` up itself, so a change of `way` never makes them jump."""
    img = np.zeros(X.shape + (3,), np.float32)
    if abs(way) < 1e-3:
        return img
    s = 1.0 if way > 0 else -1.0
    period = 11.0
    phase = np.mod(X * s + np.abs(Y) * 0.75 - (t * ARROW_SPEED if shift is None else shift), period)
    band = np.clip(1.5 - np.abs(phase - period / 2.0) + 0.5, 0.0, 1.0)
    _paint(img, band, AMBER, min(1.0, abs(way)))                    # the panel's full height (Bryan, 2026-12-06; they were the middle 26 rows)
    return img


def _zzz(X, Y, t, **_):
    img = np.zeros(X.shape + (3,), np.float32)
    for i in range(3):
        u = ((t / 4.0) + i / 3.0) % 1.0                               # each Z's life, 0 .. 1: up and to the right, growing
        size = 2.0 + 3.5 * u
        cx, cy = -9.0 + 18.0 * u, 17.0 - 34.0 * u
        z = [(cx - size, cy - size), (cx + size, cy - size), (cx - size, cy + size), (cx + size, cy + size)]
        _paint(img, _path(X, Y, z, 1.8), BLUE, math.sin(math.pi * u) ** 0.7)
    return img


def _stop(X, Y, t, **_):
    img = np.zeros(X.shape + (3,), np.float32)
    k = 0.6 + 0.4 * (0.5 + 0.5 * math.cos(t * 2.0 * math.pi / 1.0))
    tri = [(0.0, -13.0), (13.0, 10.0), (-13.0, 10.0), (0.0, -13.0)]
    cov = np.maximum(_path(X, Y, tri, 2.6), np.maximum(_stroke(_seg(X, Y, 0.0, -5.0, 0.0, 2.0), 2.8), _stroke(np.hypot(X, Y - 6.0), 3.0)))
    _paint(img, cov, AMBER, k)
    return img


def _disco(X, Y, t, **_):
    img = np.zeros(X.shape + (3,), np.float32)
    R, cy = 12.5, 4.0
    nx, ny = X / R, (Y - cy) / R
    rr = nx * nx + ny * ny
    ball = rr <= 1.0
    nz = np.sqrt(np.clip(1.0 - rr, 0.0, 1.0))
    lon = np.arctan2(nx, np.maximum(nz, 1e-6)) + t * 1.1              # it turns
    lat = np.arcsin(np.clip(ny, -1.0, 1.0))
    tile = math.pi / 7.0
    i, j = np.floor(lat / tile), np.floor(lon / tile)
    fi, fj = lat / tile - i, lon / tile - j
    gap = (np.minimum(fi, 1.0 - fi) > 0.1) & (np.minimum(fj, 1.0 - fj) > 0.1)      # the dark lines between the mirrors
    h = _hash(i, j)
    glint = _hash(i, j, np.floor(t * 5.0)) > 0.86                     # now and then a mirror catches the light
    shade = (0.25 + 0.75 * nz) * (0.3 + 0.5 * h)
    grey = np.where(glint, 1.0, shade) * ball * gap
    tint = np.stack([0.75 + 0.25 * _hash(i, j, 1.0), 0.75 + 0.25 * _hash(i, j, 2.0), 0.85 + 0.15 * _hash(i, j, 3.0)], axis=-1)
    img += (grey[..., None] * tint * 255.0).astype(np.float32)
    _paint(img, _stroke(_seg(X, Y, 0.0, -1000.0, 0.0, cy - R), 1.0), WHITE, 0.35)                  # what it hangs from
    # sparkles in the room: a few points that come and go, each its own colour
    spark = (_hash(np.floor(X), np.floor(Y), np.floor(t * 3.0)) > 0.985) & ~ball
    hue = _hash(np.floor(X), np.floor(Y), 9.0)
    colours = np.stack([np.where(hue < 0.33, 255, 80), np.where((hue >= 0.33) & (hue < 0.66), 255, 120), np.where(hue >= 0.66, 255, 90)], axis=-1)
    img += spark[..., None] * colours.astype(np.float32)
    return img


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int = 14) -> list:
    """Points along a circle's arc, the angle from the right and growing downwards (Y is down)."""
    return [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in np.linspace(a0, a1, n)]


# the numbers Count shows: each a path (or two) in a box 18 wide and 30 high round the panel's middle
DIGITS = {
    1: [[(-6.0, -8.0), (1.0, -15.0), (1.0, 15.0)], [(-6.0, 15.0), (8.0, 15.0)]],
    2: [_arc(0.0, -7.0, 8.0, math.pi, 2.0 * math.pi + 0.7) + [(-8.0, 15.0), (8.5, 15.0)]],
    3: [_arc(0.0, -7.5, 7.5, math.pi + 0.5, 2.5 * math.pi) + _arc(0.0, 7.5, 7.5, -0.5 * math.pi, math.pi - 0.5)],
}
DIGIT_COLOURS = {1: CYAN, 2: YELLOW, 3: GREEN}


def _number(X, Y, t, n: Optional[int] = None, **_):
    """The number `n` (1 to 3; left out: 3). It comes up a little large and settles in the first fifth of a second, so
    a new number is seen to arrive even from the side."""
    img = np.zeros(X.shape + (3,), np.float32)
    n = min(max(int(n or 3), 1), 3)
    grow = 1.0 + 0.25 * max(0.0, 1.0 - t / 0.2)
    cov = np.zeros(X.shape, np.float32)
    for pts in DIGITS[n]:
        cov = np.maximum(cov, _path(X / grow, Y / grow, pts, 4.0))
    _paint(img, cov, DIGIT_COLOURS[n])
    return img


_DRAW = {"tick": _tick, "cross": _cross, "question": _question, "listening": _listening, "thinking": _thinking,
         "battery": _battery, "arrows": _arrows, "zzz": _zzz, "stop": _stop, "disco": _disco, "number": _number}


def frame(name: str, width: int, height: int, boxes, t: float, level: Optional[float] = None, ways: Optional[Sequence[float]] = None,
          shift: Optional[float] = None, n: Optional[int] = None) -> bytes:
    """One frame of the expression. level: the battery's charge 0..1. ways: for the arrows, one number per box, which
    way that panel's chevrons run across the picture (+ to the right, - to the left) and how bright (0 none .. 1);
    shift: how far they have run, in LEDs (left out: by t). n: the number to show (1 to 3)."""
    if name == "heart":
        return heart_frame(width, height, boxes, 1.0)
    draw = _DRAW[name]
    out = np.zeros((height, width, 3), np.float32)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        X, Y = _grid(x1 - x0, y1 - y0)
        way = 1.0 if ways is None else (float(ways[i]) if i < len(ways) else 0.0)
        out[y0:y1, x0:x1] = draw(X, Y, float(t), level=level, way=way, shift=shift, n=n)
    return np.clip(out, 0.0, 255.0).astype(np.uint8).tobytes()


THUMB_AT = {"tick": 1.0, "cross": 1.0, "question": 0.0, "listening": 0.33, "thinking": 0.6, "battery": 0.0, "arrows": 0.3,
            "zzz": 2.0, "stop": 0.0, "disco": 0.4, "number": 1.0}


def thumbnail(name: str, width: int = 32, height: int = 48) -> bytes:
    """One panel's worth of the expression at a telling moment, as RGB bytes (width * height * 3)."""
    return frame(name, width, height, [(0, 0, width, height)], THUMB_AT.get(name, 0.0))


def sound_thumbnail(width: int = 32, height: int = 48) -> bytes:
    """A picture for the Sound row: equaliser bars. The effect itself is the LED controller's own and follows the
    music; this only stands for it on the page."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    blocks = (3, 5, 9, 7, 10, 5, 7, 4)                     # each bar's height, in blocks of three rows and a dark one
    bar = max(2, width // len(blocks))
    most = max(1, (height - 6) // 4)
    for i, n in enumerate(blocks):
        for b in range(min(n, most)):
            colour = (0, 220, 70) if b < 0.6 * most else (245, 200, 0) if b < 0.8 * most else (255, 50, 30)
            y = height - 4 - b * 4
            img[y - 2:y + 1, i * bar + 1:(i + 1) * bar] = colour
    return img.tobytes()


def png(rgb: bytes, width: int, height: int, scale: int = 1) -> bytes:
    """The RGB picture as a PNG, each pixel `scale` wide (no library: zlib and four chunks)."""
    import struct
    import zlib
    a = np.frombuffer(rgb, np.uint8).reshape(height, width, 3)
    if scale > 1:
        a = np.repeat(np.repeat(a, scale, axis=0), scale, axis=1)
    h, w = a.shape[:2]
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
