"""The last few centimetres to a landmark.

Nav2 calls a goal reached inside its tolerance (0.25 m, 0.5 rad here), and a differential drive that arrives beside
its goal cannot sidestep onto it. A manipulation policy recorded from one spot wants the robot within a few
centimetres and a degree or two of that spot (the picks of 2026-11-14 missed with the robot 10 to 20 cm off). So once
Nav2 has arrived, the landmark server finishes the job itself, slowly, in three plain moves:

    turn    on the spot to face the goal point (or to face away from it, when backing up is the shorter way)
    drive   straight until the goal point is abeam, steering lightly to hold the line
    align   on the spot to the landmark's own heading

`step()` is the whole controller: pure, one call per control tick, tested against a simulated robot. The velocities
go out on the navigation's own topic, through the twist mux and the collision monitor like any other.

The three moves are off on the robot (2026-11-30). What runs at a landmark is the gentler finish (State.phase "align",
State.creep):

    align   on the spot to the landmark's heading
    creep   straight, holding that heading, until the landmark is abeam: onto the landmark's line, the line through
            it across its heading. A robot that stopped short of the landmark comes up to where it was taught. One
            that stopped past the line backs onto it when the caller allows that (Params.back_max) and says how much
            room there is behind (step's clear_behind, from the back lidar: the collision monitor does not watch behind
            the robot, its stop polygon ends inside the body at the rear); otherwise it stays where it is. The sideways
            offset stays as Nav2 left it.
    align   once more, the creep may have turned it a little

The creep ends early after creep_max / back_max, when the robot stops getting nearer (forwards: the collision monitor
is holding it, something is in front), or, backwards, when less than back_clear is free behind it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class Params:
    pos_tol: float = 0.03          # m: nearer than this to the goal point is there
    yaw_tol: float = 0.025         # rad (1.4 deg): the final heading
    max_start: float = 0.6         # m: further than this is not a final approach (Nav2 did not arrive)
    v_max: float = 0.08            # m/s
    v_min: float = 0.03            # below this the base does not move at all
    w_max: float = 0.5             # rad/s
    w_min: float = 0.12
    k_v: float = 1.2               # 1/s: speed per metre still to go
    k_w: float = 2.0               # 1/s: turn rate per radian of heading error
    face_tol: float = 0.06         # rad: facing the goal point well enough to start driving
    reverse_beyond: float = 1.75   # rad (100 deg): a goal further round than this is backed onto
    max_passes: int = 3            # turn-and-drive attempts before settling for the heading alone
    creep_max: float = 0.35        # m: the most one creep covers (Nav2's tolerance is 0.25)
    creep_v_min: float = 0.05      # m/s: the collision monitor's slow polygon takes 0.6 of it, and 0.03 is the least that moves
    stall_step: float = 0.004      # m nearer ...
    stall_ticks: int = 60          # ... within this many ticks (3 s at 20 Hz), or the creep is being held back
    back_max: float = 0.0          # m: the most a creep backs up; 0 = forwards only
    back_clear: float = 0.15       # m: backing up stops with less than this free behind the robot


@dataclass
class State:
    phase: str = "turn"            # turn | drive | align | done
    passes: int = 0
    reverse: bool = False
    note: str = ""
    last_along: float = field(default=float("nan"))
    creep: bool = False            # after the align, creep forward onto the landmark's line (once)
    crept: str = ""                # what the creep did, for the note
    origin: tuple = (0.0, 0.0)     # where the creep began
    best: float = 0.0              # the nearest the line has been
    still: int = 0                 # ticks since it last came nearer
    back: bool = False             # this creep goes backwards


def _spin(err: float, p: Params) -> float:
    w = max(p.w_min, min(p.w_max, abs(err) * p.k_w))
    return math.copysign(w, err)


def step(state: State, pose: tuple, goal: tuple, p: Params = Params(), clear_behind: float = 0.0) -> tuple:
    """One tick: (v, w) for the robot at pose (x, y, yaw) heading for goal (x, y, yaw). Advances `state`.
    clear_behind: metres free behind the robot's rear edge as the back lidar has it now (0 = not known: no backing)."""
    x, y, yaw = pose
    dx, dy = goal[0] - x, goal[1] - y
    dist = math.hypot(dx, dy)
    if state.phase == "turn":
        if dist <= p.pos_tol or state.passes >= p.max_passes:
            state.phase = "align"
        else:
            bearing = math.atan2(dy, dx)
            if state.passes == 0 or math.isnan(state.last_along):
                state.reverse = abs(wrap(bearing - yaw)) > p.reverse_beyond
            err = wrap(bearing + (math.pi if state.reverse else 0.0) - yaw)
            if abs(err) <= p.face_tol:
                state.phase, state.last_along = "drive", float("nan")
            else:
                return 0.0, _spin(err, p)
    if state.phase == "drive":
        along = dx * math.cos(yaw) + dy * math.sin(yaw)          # how far ahead (+) or behind (-) the goal point is
        passed = not math.isnan(state.last_along) and along * state.last_along < 0.0
        state.last_along = along
        if abs(along) <= p.pos_tol * 0.5 or passed:
            state.passes += 1
            state.phase = "turn" if dist > p.pos_tol else "align"   # still off to one side: once more round
            return 0.0, 0.0
        v = math.copysign(max(p.v_min, min(p.v_max, abs(along) * p.k_v)), along)
        bearing = math.atan2(dy, dx)
        err = wrap(bearing + (math.pi if along < 0 else 0.0) - yaw)
        w = max(-0.3, min(0.3, err * p.k_w)) if dist > 2.0 * p.pos_tol else 0.0   # no steering at the very end: the bearing swings
        return v, w
    ahead = dx * math.cos(goal[2]) + dy * math.sin(goal[2])      # the landmark's line: this far ahead (+) or behind (-)
    if state.phase == "creep":
        gone = math.hypot(x - state.origin[0], y - state.origin[1])
        left = -ahead if state.back else ahead                    # still to go, the way this creep goes
        way, where = ("back", "behind") if state.back else ("forward", "ahead")
        if left < state.best - p.stall_step:
            state.best, state.still = left, 0
        else:
            state.still += 1
        if left <= p.pos_tol * 0.5:
            state.crept = f"crept {gone * 100:.0f} cm {way} onto the landmark's line"
        elif gone >= (p.back_max if state.back else p.creep_max):
            state.crept = f"crept {gone * 100:.0f} cm {way}, the most a creep goes, the line still {left * 100:.0f} cm {where}"
        elif state.back and clear_behind < p.back_clear:
            state.crept = (f"crept {gone * 100:.0f} cm back and stopped with {max(clear_behind, 0.0) * 100:.0f} cm free behind, "
                           f"the line still {left * 100:.0f} cm behind")
        elif state.still >= p.stall_ticks:
            state.crept = (f"crept {gone * 100:.0f} cm {way} and was held there" + ("" if state.back else " (something in front)")
                           + f", the line still {left * 100:.0f} cm {where}")
        else:
            v = max(p.creep_v_min, min(p.v_max, left * p.k_v))
            return (-v if state.back else v), max(-0.3, min(0.3, wrap(goal[2] - yaw) * p.k_w))   # holding the landmark's heading
        state.phase = "align"
        return 0.0, 0.0
    if state.phase == "align":
        err = wrap(goal[2] - yaw)
        if abs(err) > p.yaw_tol:
            return 0.0, _spin(err, p)
        if state.creep:
            state.creep = False                                    # one creep
            if ahead > p.pos_tol:
                state.phase, state.back, state.origin, state.best, state.still = "creep", False, (x, y), ahead, 0
                return 0.0, 0.0
            if ahead < -p.pos_tol:
                if p.back_max > 0.0 and clear_behind >= p.back_clear:
                    state.phase, state.back, state.origin, state.best, state.still = "creep", True, (x, y), -ahead, 0
                    return 0.0, 0.0
                state.crept = f"the landmark's line is {-ahead * 100:.0f} cm behind, not backed onto" + (
                    f" ({max(clear_behind, 0.0) * 100:.0f} cm free behind)" if p.back_max > 0.0 else "")
        state.phase = "done"
        state.note = (state.crept + "; " if state.crept else "") + f"{dist * 100:.0f} cm, {abs(math.degrees(err)):.1f} deg off"
    return 0.0, 0.0
