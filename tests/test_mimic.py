import numpy as np
import pytest

from handdesk import arm as A
from handdesk.mimic import Mimic, Reach, Reader

pytestmark = pytest.mark.skipif(not A.URDF.exists(), reason="OpenArm 설명 파일이 없음")

DOWN, UP, FRONT, LEFT = (np.array(v, float) for v in ((0, -1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)))    # 사람 좌표


@pytest.fixture(scope="module")
def robot():
    return A.Robot()


def hand(wrist, ahead, thumb, wide):
    """손목에서 ahead로 뻗고 엄지가 thumb 쪽에 있는 손. wide: 엄지와 검지 사이(손 크기 대비)."""
    ahead, thumb = A.unit(ahead), A.unit(thumb)
    h = np.tile(np.asarray(wrist, float), (21, 1))
    for i, side in ((5, 0.35), (9, 0.1), (13, -0.15), (17, -0.4)):
        h[i] += 0.09 * ahead + 0.09 * side * thumb
    tip = h[0] + 0.15 * ahead
    h[4], h[8] = tip - 0.045 * wide * thumb * -1, tip + 0.045 * wide * thumb * -1
    h[12] = h[8] + 0.01 * ahead
    return h.astype(np.float32)


def person(left, right, hands=None, n=1, **more):
    """left, right: (위팔 방향, 아래팔 방향)."""
    j = np.zeros((33, 3))
    j[11], j[12] = (0.18, 0, -2), (-0.18, 0, -2)
    j[23], j[24] = (0.1, -0.5, -2), (-0.1, -0.5, -2)
    for (u, f), (s, e, w) in ((left, (11, 13, 15)), (right, (12, 14, 16))):
        j[e] = j[s] + 0.28 * A.unit(np.asarray(u, float))
        j[w] = j[e] + 0.25 * A.unit(np.asarray(f, float))
    return dict(id=n, joints=j.astype(np.float32), seen=np.ones(33, bool), hands=hands or {}, fresh=list(hands or {}), **more)


def play(m, p, seconds, t=0.0):
    """30장/초로 같은 자세를 보여 주며 시간을 흘린다."""
    for _ in range(int(seconds * 30)):
        t += 1 / 30
        m.update(dict(people=[p] if p else []), t)
        m.step(t, 1 / 30)
    return t


def ways(m, side):
    p = m.robot.arms[side].pose(m.body.q[side])
    return A.unit(p.elbow - p.shoulder), A.unit(p.wrist - p.elbow), p


@pytest.mark.parametrize("left,right,want", [
    ((DOWN, FRONT), (DOWN, DOWN), (((0, 0, -1), (1, 0, 0)), ((0, 0, -1), (0, 0, -1)))),
    ((DOWN, DOWN), (FRONT, FRONT), (((0, 0, -1), (0, 0, -1)), ((1, 0, 0), (1, 0, 0)))),
    ((LEFT, UP), (-LEFT, UP), (((0, 1, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, 1)))),
    ((FRONT + DOWN, FRONT + UP), (DOWN + FRONT, FRONT), (((.7, 0, -.7), (.7, 0, .7)), ((.7, 0, -.7), (1, 0, 0)))),
])
def test_robot_copies_each_arm_on_its_own_side(robot, left, right, want):
    m = Mimic(robot)
    play(m, person(left, right), 5)
    for side, (u, f) in zip(A.SIDES, want):
        got = ways(m, side)
        assert got[0] @ A.unit(np.array(u, float)) > 0.97 and got[1] @ A.unit(np.array(f, float)) > 0.97, (side, got[:2])


def test_turning_the_body_does_not_change_the_robot(robot):
    p = person((DOWN + FRONT, FRONT), (DOWN, DOWN))
    turned = person((DOWN + FRONT, FRONT), (DOWN, DOWN))
    spin = A.rotation((0, 1, 0), 0.6)
    turned["joints"] = ((p["joints"] - p["joints"][0]) @ spin.T).astype(np.float32)
    a, b = Reader()(p, 0.0)[0], Reader()(turned, 0.0)[0]
    assert np.allclose(a["left"].upper, b["left"].upper, atol=0.05) and np.allclose(a["left"].fore, b["left"].fore, atol=0.05)


def test_gripper_follows_the_fingers(robot):
    m = Mimic(robot)
    wrist = np.array([0.18, -0.28, -1.75])
    wide = person((DOWN, FRONT), (DOWN, DOWN), dict(Left=hand(wrist, FRONT, UP, 1.6)))
    shut = person((DOWN, FRONT), (DOWN, DOWN), dict(Left=hand(wrist, FRONT, UP, 0.05)))
    t = play(m, wide, 3)
    assert m.body.grip["left"] > 0.9 * A.OPEN and m.body.grip["right"] == 0
    _, _, p = ways(m, "left")
    assert p.reach @ (1, 0, 0) > 0.95 and abs(p.jaw @ (0, 0, 1)) > 0.9      # 앞으로 뻗고 위아래로 벌림
    t = play(m, shut, 2, t)
    assert m.body.grip["left"] < 0.1 * A.OPEN
    _, _, p = ways(m, "left")
    assert abs(p.jaw @ (0, 0, 1)) > 0.9                                     # 오므려도 집게 방향은 그대로
    play(m, person((DOWN, FRONT), (DOWN, DOWN)), 2, t)                      # 손을 놓쳐도 쥔 채로 있다
    assert m.body.grip["left"] < 0.1 * A.OPEN


def test_robot_stops_when_the_person_is_lost_and_rejoins_slowly(robot):
    m = Mimic(robot)
    t = play(m, person((DOWN, FRONT), (DOWN, FRONT)), 4)
    held = {s: q.copy() for s, q in m.body.q.items()}
    old = person((DOWN, FRONT), (DOWN, FRONT), old=True)
    t = play(m, old, 2, t)
    t = play(m, None, 2, t)
    assert all(np.abs(m.body.q[s] - held[s]).max() < 0.02 for s in A.SIDES) and not any(m.state.values())
    peak = 0
    for _ in range(9):                                       # 전혀 다른 자세로 다시 나타남
        t = play(m, person((LEFT, LEFT), (-LEFT, -LEFT)), 1 / 30, t)
        peak = max(peak, max(np.abs(v).max() for v in m.body.v.values()))
    assert 0.1 < peak < 0.5 * m.body.speed


def test_speed_limits_and_distance_hold_for_wild_motion(robot):
    m, r, t = Mimic(robot), np.random.default_rng(3), 0.0
    before = {s: q.copy() for s, q in m.body.q.items()}
    closest = 9.0
    for i in range(180):
        if i % 12 == 0:
            p = person(*[(r.normal(size=3) + 0.6 * FRONT, r.normal(size=3) + 0.6 * FRONT) for _ in range(2)])
        t += 1 / 30
        m.update(dict(people=[p]), t)
        m.step(t, 1 / 30)
        for s in A.SIDES:
            assert np.abs(m.body.q[s] - before[s]).max() <= m.body.speed / 30 + 1e-6
            assert (m.body.q[s] >= robot.arms[s].lower - 1e-9).all() and (m.body.q[s] <= robot.arms[s].upper + 1e-9).all()
        before = {s: q.copy() for s, q in m.body.q.items()}
        closest = min(closest, A.clearance({s: robot.arms[s].pose(before[s]) for s in A.SIDES}))
    assert closest > 0


def test_hands_brought_together_do_not_collide(robot):
    m = Mimic(robot)
    play(m, person((DOWN + 0.3 * FRONT, FRONT - 1.5 * LEFT), (DOWN + 0.3 * FRONT, FRONT + 1.5 * LEFT)), 6)
    gap = A.clearance({s: robot.arms[s].pose(m.body.q[s]) for s in A.SIDES})
    assert 0 < gap < 0.1


def test_stays_with_the_same_person(robot):
    m = Mimic(robot)
    a, b = person((DOWN, FRONT), (DOWN, DOWN), n=1), person((DOWN, DOWN), (DOWN, DOWN), n=2)
    a["joints"][:, 2] -= 1
    m.update(dict(people=[a]), 0.0)
    m.update(dict(people=[a, b]), 0.1)
    assert m.who == 1
    m.update(dict(people=[b]), 0.2)
    assert m.who == 2


def test_moves_on_to_someone_much_closer(robot):
    m, t = Mimic(robot), 0.0
    back, me = person((DOWN, FRONT), (DOWN, FRONT), n=1), person((DOWN, DOWN), (DOWN, DOWN), n=2)
    back["joints"][:, 2] -= 1.4                         # 뒤에 앉은 사람 3.4m, 나 2m
    t = play(m, back, 2)
    assert m.who == 1
    for i in range(120):
        t += 1 / 30
        m.update(dict(people=[back, me]), t)
        m.step(t, 1 / 30)
        if m.who == 2:
            break
    assert 30 < i < 119 and max(m._ease.values()) < 0.4
    back["joints"][:, 2] += 0.9                         # 비슷한 거리의 사람이 있어도 그대로
    for _ in range(90):
        t += 1 / 30
        m.update(dict(people=[back, me]), t)
    assert m.who == 2


def test_waits_for_the_same_person_after_losing_them(robot):
    m = Mimic(robot)
    me, other = person((DOWN, FRONT), (DOWN, FRONT), n=1), person((DOWN, DOWN), (DOWN, DOWN), n=2)
    other["joints"][:, 0] += 1.2
    t = play(m, me, 2)
    t = play(m, other, 3, t)
    assert m.who == 1 and not any(m.state.values())     # 옆 사람으로 넘어가지 않고 멈춰서 기다린다
    again = person((DOWN, FRONT), (DOWN, FRONT), n=9)
    t = play(m, again, 0.2, t)                          # 같은 자리에 번호만 바뀌어 나타남
    assert m.who == 9 and all(m.state.values()) and m.count["people"] == 1
    play(m, other, 8, t)                                # 아주 나갔으면 다음 사람
    assert m.who == 2


def test_arm_does_not_flicker_near_the_limit_of_sight(robot):
    m, t, p = Mimic(robot), 0.0, person((DOWN, FRONT), (DOWN, FRONT))
    for i in range(90):
        t += 1 / 30
        p["vis"] = np.ones(33, np.float32)
        p["vis"][13] = 0.55 if i % 4 < 2 else 0.35      # 팔꿈치가 보였다 안 보였다
        m.update(dict(people=[p]), t)
        assert m.state["left"]
    assert m.count["left"] == 0


@pytest.mark.parametrize("hz", [0.5, 1.0])
def test_motion_is_smooth_and_prompt(robot, hz):
    """1초에 한 번 흔들어도 크기가 줄거나 많이 늦지 않고, 장면마다 멈칫하지 않는다."""
    m, t, want, got = Mimic(robot), 0.0, [], []
    for _ in range(int(30 * (3 + 2 / hz))):
        t += 1 / 30
        a = 0.6 * np.sin(2 * np.pi * hz * t)
        m.update(dict(people=[person((DOWN, FRONT * np.cos(a) + UP * np.sin(a)), (DOWN, DOWN))]), t)
        for k in range(3):
            m.step(t, 1 / 90)
            want.append(0.6 * np.sin(2 * np.pi * hz * (t + (k + 1) / 90)))
            got.append(m.body.q["left"][3])
    want, got = np.array(want[270:]), np.array(got[270:])
    lag = np.argmax([np.corrcoef(want[:-k or None], got[k:])[0, 1] for k in range(30)]) / 90
    assert lag < 0.13 and 0.9 < got.std() / want.std() < 1.15
    jerk = np.abs(np.diff(got, 2)).max() * 90 ** 2       # 같은 크기의 매끈한 흔들기보다 많이 거칠지 않다
    assert jerk < 2.5 * 0.6 * (2 * np.pi * hz) ** 2 + 1.0


def test_does_not_start_with_someone_sitting_sideways_far_behind(robot):
    m, side = Mimic(robot), person((DOWN, FRONT), (DOWN, FRONT))
    side["joints"][11], side["joints"][12] = (0.05, 0, -2.5), (-0.05, 0, -2.8)
    t = play(m, side, 3)
    assert m.who is None
    m.update(dict(people=[side], picked=True), t)       # 직접 골랐으면 따라 한다
    assert m.who == 1


@pytest.mark.parametrize("upper,fore", [(DOWN, FRONT), (FRONT + 0.02 * DOWN, FRONT), (DOWN, DOWN)])      # 굽힘, 앞으로 뻗음, 늘어뜨림
def test_wrist_moves_without_turning_the_arm(robot, upper, fore):
    fore = A.unit(np.asarray(fore, float))
    thumb = UP if abs(fore @ UP) < 0.5 else FRONT
    m, t, base = Mimic(robot), 0.0, None
    wrist = person((upper, fore), (DOWN, DOWN))["joints"][15]
    for axis, most in ((fore, 80), (thumb, 60), (np.cross(fore, thumb), 30)):        # 돌리기, 바깥으로 꺾기(안쪽은 몸통을 피해 어깨가 비킨다), 옆으로 기울이기
        for angle in (0, most / 2, most, 0):
            turn = A.rotation(axis, np.radians(angle))
            t = play(m, person((upper, fore), (LEFT * -1, DOWN), {"Left": hand(wrist, turn @ fore, turn @ thumb, 1.0)}), 2.5, t)
            q = m.body.q["left"]
            base = q.copy() if base is None else base
            # 돌릴 때는 팔이 그대로다. 꺾을 때는 로봇 손이 사람 손보다 길어, 손끝 자리를 지키려고 팔이 조금 움직인다
            assert np.abs(np.degrees(q[:4] - base[:4])).max() < (4 if axis is fore else 20)
            pose = robot.arms["left"].pose(q)
            assert pose.reach @ m.read(person((upper, fore), (LEFT * -1, DOWN), {"Left": hand(wrist, turn @ fore, turn @ thumb, 1.0)}), t)[0]["left"].reach > 0.95


def test_gripper_goes_to_the_fingertips(robot):
    """어깨 가운데에서 본 손끝 자리에 같은 배율로 간다. 두 손끝이 가까워지면 두 집게도 가까워진다."""
    m, t = Mimic(robot), 0.0
    for gap in (0.5, 0.3, 0.16):
        hands, joints = {}, person((DOWN, FRONT), (DOWN, FRONT))
        for name, x, (s, e, w) in (("Left", 1, (11, 13, 15)), ("Right", -1, (12, 14, 16))):
            tip = np.array([x * gap / 2, -0.25, -1.6])
            wrist = tip - 0.15 * FRONT
            to = wrist - joints["joints"][s]
            long = np.linalg.norm(to)
            bend = np.sqrt(max(0.28 ** 2 - (long / 2) ** 2, 0))         # 팔꿈치는 아래쪽
            joints["joints"][e] = joints["joints"][s] + to / 2 + bend * A.unit(DOWN - (DOWN @ A.unit(to)) * A.unit(to))
            joints["joints"][w] = wrist
            hands[name] = hand(wrist, FRONT, UP, 1.0)
        p = dict(joints, hands=hands, fresh=list(hands))
        t = play(m, p, 4, t)
        reach = m.read.reach
        got = {s: robot.arms[s].pose(m.body.q[s]).tip for s in A.SIDES}
        for s, x in (("left", 1), ("right", -1)):
            want = reach.middle + reach.scale * np.array([0.4, x * gap / 2, -0.25])     # 앞, 왼쪽, 위
            assert np.linalg.norm(got[s] - want) < 0.025, (gap, s, got[s], want)
    assert np.linalg.norm(got["left"] - got["right"]) < 0.2


def test_gripper_holds_its_place_when_the_hand_is_lost(robot):
    m, p = Mimic(robot), person((DOWN, FRONT), (DOWN, DOWN))
    p["hands"] = {"Left": hand(p["joints"][15], FRONT, UP, 1.0)}
    p["fresh"] = ["Left"]
    t = play(m, p, 3)
    before = robot.arms["left"].pose(m.body.q["left"]).tip
    play(m, dict(p, fresh=[]), 3, t)
    assert np.linalg.norm(robot.arms["left"].pose(m.body.q["left"]).tip - before) < 0.01


def test_a_target_out_of_reach_is_pulled_in(robot):
    reach = Reach(robot)
    for side, y in (("left", 1), ("right", -1)):
        tip = reach(side, np.array([2.0, 0.5 * y, 0.3]), np.array([1.0, 0, 0]))
        assert np.linalg.norm(tip - reach.shoulder[side]) < reach.arm + reach.hand
    near = np.array([0.3, 0.1, -0.2])
    assert np.allclose(reach("left", near, np.array([1.0, 0, 0])), reach.middle + near)
