"""The final approach to a landmark against a simulated differential drive: from where Nav2 may leave the robot
(up to 25 cm and 14 deg off, any side) to within 3 cm and 1.5 deg, with a noisy pose and a base that lags."""
import math
import random

from rd_nav.final_approach import Params, State, step, wrap


def run(start, goal=(0.0, 0.0, 0.0), noise=0.0, lag=0.15, seconds=40.0, dt=0.05, seed=1):
    rng = random.Random(seed)
    x, y, yaw = start
    v = w = 0.0
    st, p = State(), Params()
    t, travelled = 0.0, 0.0
    while t < seconds and st.phase != "done":
        seen = (x + rng.gauss(0, noise), y + rng.gauss(0, noise), yaw + rng.gauss(0, noise * 0.5))
        cv, cw = step(st, seen, goal, p)
        assert abs(cv) <= p.v_max + 1e-9 and abs(cw) <= p.w_max + 1e-9
        a = dt / max(lag, dt)                      # the base follows its command with a lag
        v, w = v + (cv - v) * a, w + (cw - w) * a
        x, y, yaw = x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt, wrap(yaw + w * dt)
        travelled += abs(v) * dt
        t += dt
    return st, math.hypot(goal[0] - x, goal[1] - y), abs(wrap(goal[2] - yaw)), t, travelled


def test_reaches_the_spot_from_every_side():
    worst = (0.0, 0.0, 0.0)
    for ang in range(0, 360, 30):                  # 25 cm off in every direction, heading off by up to 14 deg
        for dyaw in (-0.25, 0.0, 0.25):
            s = (0.25 * math.cos(math.radians(ang)), 0.25 * math.sin(math.radians(ang)), dyaw)
            st, d, e, t, travelled = run(s)
            assert st.phase == "done", (ang, dyaw, st)
            assert d <= 0.035 and e <= 0.03, (ang, dyaw, d, e)
            assert travelled <= 0.45, (ang, dyaw, travelled)      # no wandering: about the offset itself
            worst = max(worst, (d, e, t))
    assert worst[2] < 30.0


def test_beside_the_goal_and_already_facing_its_way():
    """The case that stuck Nav2 on 2026-11-15: 27 cm to the side, heading right."""
    st, d, e, t, _ = run((0.06, 0.26, 0.0))
    assert st.phase == "done" and d <= 0.035 and e <= 0.03


def test_with_a_noisy_pose_and_already_there():
    for seed in range(5):
        st, d, e, _t, _ = run((0.15, -0.12, 0.2), noise=0.006, seed=seed)
        assert st.phase == "done" and d <= 0.05 and e <= 0.04, (seed, d, e)
    st, d, e, t, travelled = run((0.01, 0.01, 0.01))             # nothing to do: no motion
    assert st.phase == "done" and travelled < 0.005 and t < 1.0


def test_a_short_way_behind_is_backed_onto():
    st, d, e, _t, travelled = run((0.12, 0.0, 0.0))               # the goal is 12 cm behind the robot
    assert st.phase == "done" and d <= 0.035 and travelled <= 0.2 and st.reverse


def test_squaring_up_turns_on_the_spot_and_goes_nowhere():
    """The heading alone (the landmark server's final_align): from 29 degrees off, the robot turns to the landmark's
    heading where it stands. It is never told to drive."""
    import math

    from rd_nav.final_approach import Params, State, step
    goal = (2.0, 1.0, 0.3)
    x, y, yaw = 2.2, 0.9, 0.3 + math.radians(29.0)             # 22 cm from the point and well round: where Nav2 may leave it
    st, p = State(phase="align"), Params(yaw_tol=0.025)
    for _ in range(400):
        v, w = step(st, (x, y, yaw), goal, p)
        assert v == 0.0
        if st.phase == "done":
            break
        yaw += w * 0.05
    assert st.phase == "done" and abs(yaw - 0.3) <= 0.025 and (x, y) == (2.2, 0.9)



def finish(start, goal, held_after=None, noise=0.0, lag=0.15, dt=0.05, seconds=40.0, seed=3, p=None, room_behind=None):
    """The landmark server's finish as the robot runs it (square up, creep, square up) against a base that lags.
    held_after: metres after which the base stops answering forward commands (the collision monitor holding it).
    room_behind: metres free behind the robot at the start, as the back lidar would have it (None: no back lidar)."""
    rng = random.Random(seed)
    x, y, yaw = start
    v = w = 0.0
    st, p = State(phase="align", creep=True), p or Params()
    t, forward, backward = 0.0, 0.0, 0.0
    while t < seconds and st.phase != "done":
        seen = (x + rng.gauss(0, noise), y + rng.gauss(0, noise), yaw + rng.gauss(0, noise * 0.5))
        clear = 0.0 if room_behind is None else room_behind - backward
        cv, cw = step(st, seen, goal, p, clear)
        if p.back_max <= 0.0 or room_behind is None:
            assert cv >= 0.0, "forwards only, and never backwards without the back lidar's word"
        if cv < 0.0:
            assert clear >= p.back_clear, f"backing up with {clear:.2f} m behind"
        assert abs(cv) <= p.v_max + 1e-9 and abs(cw) <= p.w_max + 1e-9
        if held_after is not None and forward >= held_after:
            cv = 0.0
        a = dt / max(lag, dt)
        v, w = v + (cv - v) * a, w + (cw - w) * a
        x, y, yaw = x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt, wrap(yaw + w * dt)
        forward, backward = forward + max(v, 0.0) * dt, backward + max(-v, 0.0) * dt
        t += dt
    ahead = (goal[0] - x) * math.cos(goal[2]) + (goal[1] - y) * math.sin(goal[2])       # the landmark's line from the robot
    left = -(goal[0] - x) * math.sin(goal[2]) + (goal[1] - y) * math.cos(goal[2])       # the landmark, to the robot's left
    st.backed = backward
    return st, ahead, left, abs(wrap(goal[2] - yaw)), forward, t


def at(goal, behind, left, dyaw):
    """A pose `behind` metres short of the landmark's line and with the landmark `left` metres to its left."""
    c, s = math.cos(goal[2]), math.sin(goal[2])
    return (goal[0] - behind * c + left * s, goal[1] - behind * s - left * c, goal[2] + dyaw)


def test_stopped_short_it_creeps_forward_onto_the_landmarks_line():
    """Nav2 calls the landmark reached within 25 cm, and coming from the Left Bookshelf the robot stopped short of Right
    of Couch, "not far enough from the wall" (2026-12-02). Squared up, it goes straight ahead until the landmark is
    abeam; what it was off to the side stays."""
    goal = (2.0, 1.0, 1.51)
    for behind in (0.05, 0.12, 0.2, 0.25):
        for left in (-0.15, 0.0, 0.1):
            for dyaw in (-0.45, 0.0, 0.3):
                st, ahead, side, err, forward, t = finish(at(goal, behind, left, dyaw), goal)
                assert st.phase == "done", (behind, left, dyaw, st)
                assert abs(ahead) <= 0.025, (behind, left, dyaw, ahead)
                assert abs(side - left) <= 0.015, (behind, left, dyaw, side)       # straight: not pulled towards the point
                assert err <= 0.03 and abs(forward - behind) <= 0.03 and t < 20.0, (behind, left, dyaw, err, forward, t)
                assert "onto the landmark's line" in st.note, st.note
    for seed in range(4):                                     # with the pose it really has: a noisy one
        st, ahead, _side, err, _f, _t = finish(at(goal, 0.2, 0.1, 0.2), goal, noise=0.005, seed=seed)
        assert st.phase == "done" and abs(ahead) <= 0.04 and err <= 0.04, (seed, ahead, err)


def test_past_the_line_it_stays_where_it_is():
    """Forwards only (Bryan, 2026-12-02): the collision monitor does not watch behind the robot, so a robot that stopped
    past the landmark's line squares up and is not backed onto it."""
    goal = (2.0, 1.0, 1.51)
    start = at(goal, -0.18, 0.05, 0.3)
    st, ahead, side, err, forward, _t = finish(start, goal)
    assert st.phase == "done" and forward == 0.0 and err <= 0.03
    assert abs(ahead + 0.18) < 1e-6 and abs(side - 0.05) < 1e-6
    assert "18 cm behind, not backed onto" in st.note, st.note
    st, _ahead, _side, _err, forward, _t = finish(at(goal, 0.02, 0.2, 0.1), goal)       # on the line already: nothing to creep
    assert st.phase == "done" and forward == 0.0 and "crept" not in st.note


def test_a_creep_ends_when_the_robot_is_held_or_has_gone_far_enough():
    goal = (2.0, 1.0, 1.51)
    p = Params()
    st, ahead, _side, _err, forward, t = finish(at(goal, 0.22, 0.0, 0.0), goal, held_after=0.08)     # something in front after 8 cm
    assert st.phase == "done" and 0.07 <= forward <= 0.1 and ahead > 0.1, (st, forward, ahead)
    assert "was held there" in st.note and t < 10.0, (st.note, t)
    st, ahead, _side, _err, forward, _t = finish(at(goal, 0.55, 0.0, 0.0), goal)                      # further than a creep goes
    assert st.phase == "done" and p.creep_max <= forward <= p.creep_max + 0.03 and ahead > 0.15, (forward, ahead)
    assert "the most a creep goes" in st.note, st.note


def test_past_the_line_it_backs_onto_it_when_the_back_lidar_shows_room():
    """"The bookshelf runs are now too close" (2026-12-02): Nav2 stopped 16 and 21 cm past the landmark's line and the
    forwards-only creep left the robot there. With the back lidar saying how much is free behind, it backs onto the line."""
    goal, p = (2.0, 1.0, 1.51), Params(back_max=0.3)
    for past in (0.06, 0.16, 0.21):
        for left in (-0.1, 0.0, 0.12):
            for dyaw in (-0.4, 0.0, 0.3):
                st, ahead, side, err, forward, t = finish(at(goal, -past, left, dyaw), goal, p=p, room_behind=0.48)
                assert st.phase == "done" and forward < 0.01, (past, left, dyaw, st)
                assert abs(ahead) <= 0.025 and abs(st.backed - past) <= 0.03, (past, left, dyaw, ahead, st.backed)
                assert abs(side - left) <= 0.015 and err <= 0.03 and t < 20.0, (past, left, dyaw, side, err, t)
                assert "back onto the landmark's line" in st.note, st.note
    st, ahead, _side, _err, forward, _t = finish(at(goal, 0.2, 0.05, 0.2), goal, p=p, room_behind=0.48)      # short of it: forwards as before
    assert st.phase == "done" and abs(ahead) <= 0.025 and st.backed == 0.0 and "forward onto the landmark's line" in st.note


def test_it_backs_up_only_as_far_as_there_is_room():
    goal, p = (2.0, 1.0, 1.51), Params(back_max=0.3)
    st, ahead, _side, _err, _f, _t = finish(at(goal, -0.2, 0.0, 0.0), goal, p=p, room_behind=0.1)       # a wall 10 cm behind
    assert st.phase == "done" and st.backed == 0.0 and "not backed onto (10 cm free behind)" in st.note, st.note
    st, ahead, _side, _err, _f, _t = finish(at(goal, -0.2, 0.0, 0.0), goal, p=p, room_behind=0.25)      # room for 10 cm of the 20
    assert st.phase == "done" and 0.08 <= st.backed <= 0.115 and ahead < -0.08, (st.backed, ahead)
    assert "free behind" in st.note and "back and stopped" in st.note, st.note
    st, ahead, _side, _err, _f, _t = finish(at(goal, -0.2, 0.0, 0.0), goal, p=p, room_behind=None)      # the back lidar silent: stays
    assert st.phase == "done" and st.backed == 0.0 and "not backed onto" in st.note
    st, ahead, _side, _err, _f, _t = finish(at(goal, -0.5, 0.0, 0.0), goal, p=p, room_behind=2.0)       # further than a creep backs
    assert st.phase == "done" and p.back_max <= st.backed <= p.back_max + 0.03 and "the most a creep goes" in st.note, (st.backed, st.note)
