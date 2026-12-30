"""나만의 손동작: 두 번 보여 등록하고, 멈춰 있을 때 한 번만 하고, 저절로 눌릴 모양은 받지 않는다."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from handdesk.signs import APP, JOINTS, KEYS, Lesson, Recent, Sign, Signs, apart, feature, slips, usual

DT = 1 / 28
OPEN = np.zeros((21, 3))                    # 편 오른손. x 오른쪽(엄지 쪽), y 손끝 쪽, 손바닥 길이 1
for root, x, y, long in ((5, .28, .95, .75), (9, 0, 1, .85), (13, -.22, .95, .78), (17, -.42, .82, .62)):
    for j, k in enumerate((0, .5, .78, 1)):
        OPEN[root + j] = (x * (1 + .15 * k), y + long * k, 0)
OPEN[1:5] = [(.25, .2, 0), (.5, .42, 0), (.68, .62, 0), (.85, .8, 0)]


def shape(index=0, middle=0, ring=0, little=0, thumb=0):
    """0은 편 것, 1은 접은 것."""
    p = OPEN.copy()
    for root, c in ((5, index), (9, middle), (13, ring), (17, little)):
        ang = 0.0
        for j, turn in enumerate((75, 95, 60)):
            ang += c * math.radians(turn)
            long = np.linalg.norm(OPEN[root + j + 1] - OPEN[root + j])
            p[root + j + 1] = p[root + j] + (0, long * math.cos(ang), long * math.sin(ang))
    if thumb:
        p[2:5] = [(.38, .45, .15), (.25, .65, .3), (.05, .75, .38)]
    return p


V, FIST, ROCK, ONE = shape(ring=1, little=1, thumb=1), shape(1, 1, 1, 1, 1), shape(middle=1, ring=1, thumb=1), shape(middle=1, ring=1, little=1, thumb=1)
UP = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])      # 세운 손(카메라 좌표는 아래가 +y)


class Shower:
    def __init__(self, shake=0.03):
        self.t, self.rng, self.e, self.shake = 0.0, np.random.default_rng(0), np.zeros((21, 3)), shake

    def hand(self, p, side="Right", lean=0.0, pinching=False, i=1):
        self.t += DT
        self.e = 0.7 * self.e + self.rng.normal(0, self.shake, (21, 3))
        c, s = math.cos(lean), math.sin(lean)
        w = (p + self.e) @ UP @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) * 0.09
        points = np.zeros((21, 3))
        points[9] = (0, -110, 0)
        return NS(id=i, side=side, visible=True, pinching=pinching, right=False, drag=False, raw=NS(points=points, world=w * (-1, 1, 1) if side == "Left" else w))


def teach(p, name="펜", others=(), seen=(), rest=FIST, pinching=False, again=None):
    lesson, show = Lesson(name, "app:pen", others, list(seen)), Shower()
    while not lesson.done and show.t < 40:
        q = rest if lesson.state == "rest" else again if again is not None and lesson.state == "second" else p
        lesson.update([show.hand(q, pinching=pinching)], show.t, 1280)
    return lesson


def signs(*ones, tmp="/nonexistent"):
    from pathlib import Path
    s = Signs(Path(tmp))
    s.all = list(ones)
    return s


def test_shown_twice_is_registered_and_recognised_with_either_hand():
    lesson = teach(V)
    assert lesson.state == "done", lesson.why
    for side in ("Right", "Left"):
        s, show, got = signs(lesson.sign), Shower(), []
        for _ in range(60):
            got += s.update([show.hand(V, side, lean=0.2)], show.t, 1280)
        assert [g.name for g in got] == ["펜"]          # 계속 보이고 있어도 한 번만


def test_needs_dwell_and_release_to_repeat():
    s, show = signs(teach(V).sign), Shower()
    got = [s.update([show.hand(V)], show.t, 1280) for _ in range(int(0.45 / DT))]
    assert not any(got) and s.doing and s.doing[1] == "펜"
    for _ in range(15):
        got.append(s.update([show.hand(FIST)], show.t, 1280))
    for _ in range(30):
        got.append(s.update([show.hand(V)], show.t, 1280))
    assert sum(map(len, got)) == 1


def test_other_shapes_pinching_busy_and_far_hands_do_nothing():
    s, show, got = signs(teach(V).sign), Shower(), []
    for p in (OPEN, FIST, ROCK, ONE):
        for _ in range(40):
            got += s.update([show.hand(p)], show.t, 1280)
    for _ in range(40):
        got += s.update([show.hand(V, pinching=True)], show.t, 1280)
    for _ in range(40):
        got += s.update([show.hand(V)], show.t, 1280, busy={1})
    for _ in range(40):
        got += s.update([show.hand(V)], show.t, 5000)           # 멀리 있어 작게 보이는 손
    for _ in range(40):
        got += s.update([show.hand(V, lean=math.pi / 2)], show.t, 1280)     # 눕힌 손
    assert got == []


def test_shapes_differing_by_one_finger_are_told_apart():
    a, b = teach(ROCK, "록"), teach(ONE, "하나")
    assert a.state == b.state == "done"
    s, show, got = signs(a.sign, b.sign), Shower(), []
    for p in (ONE, OPEN, ROCK, OPEN, ONE):
        for _ in range(30):
            got += s.update([show.hand(p)], show.t, 1280)
    assert [g.name for g in got] == ["하나", "록", "하나"]


@pytest.mark.parametrize("lesson, why", [
    (lambda: teach(V, others=[teach(V, "녹화").sign]), "비슷"),
    (lambda: teach(OPEN, pinching=True), "누르기"),
    (lambda: teach(V, again=shape(ring=.45, little=1, thumb=1)), "다릅니다")])
def test_refuses_shapes_that_would_misfire(lesson, why):
    one = lesson()
    assert one.state == "failed" and one.sign is None and why in one.why


def test_refuses_what_hands_usually_do():
    show = Shower(0.01)
    seen = [show.hand(OPEN) for _ in range(60)]
    f = [feature(h.raw.world, h.side) for h in seen]
    usual_open = [(np.arange(60) * DT, np.array([a for a, _ in f]), np.array([b for _, b in f]))]
    assert slips(teach(OPEN).sign, usual_open) == 1
    asked = teach(OPEN, seen=usual_open + [(t + 100, a, b) for t, a, b in usual_open])
    assert asked.state == "unsure" and asked.sign is None and "2번" in asked.why
    asked.keep()                                                            # 그래도 등록
    assert asked.state == "done" and asked.sign.dwell == 1.0 and slips(asked.sign, usual_open, 0.6) == 1
    assert teach(V, seen=usual_open).state == "done" and teach(V, seen=usual_open).sign.dwell == 0.6


def test_shape_that_passes_by_briefly_only_needs_a_longer_hold():
    """평소에 잠깐씩 나오는 모양은 거절하지 않고 더 오래 멈춰야 되게 한다."""
    show = Shower()
    f = [feature(h.raw.world, h.side) for h in (show.hand(OPEN) for _ in range(int(0.8 / DT)))]
    brief = [(np.arange(len(f)) * DT, np.array([a for a, _ in f]), np.array([b for _, b in f]))]
    one = teach(OPEN, seen=brief)
    assert one.state == "done" and one.sign.dwell == 1.0 and "1.0초" in one.why
    assert Sign(**one.sign.data()).dwell == 1.0


def test_trying_again_does_not_count_as_a_habit():
    """등록이 안 돼서 연습한 모양이 '자주 하는 모양'으로 남아 계속 막히지 않게 한다."""
    recent, show = Recent(), Shower()
    recent.tried.append(teach(OPEN).maybe)
    for p, seconds in ((OPEN, 6), (FIST, 25)):
        for _ in range(int(seconds / DT)):
            recent.add([show.hand(p)], show.t, signs(), 1280)
    assert teach(OPEN, seen=recent.seen()).state == "done" and teach(OPEN, seen=recent.seen()).sign.dwell == 0.6


def test_refuses_what_this_person_just_did():
    """앱을 쓰는 동안 자주 하던 모양은 받지 않는다. 방금 연습한 모양과 등록해 둔 동작은 자주 하던 것으로 치지 않는다."""
    recent, show, known = Recent(), Shower(), signs(teach(ROCK).sign)
    for p, seconds in ((OPEN, 4), (ROCK, 4), (FIST, 14), (V, 8)):
        for _ in range(int(seconds / DT)):
            recent.add([show.hand(p)], show.t, known, 1280)
    assert teach(OPEN, seen=recent.seen()).state == "unsure"
    assert teach(V, seen=recent.seen()).state == "done" and teach(ROCK, seen=recent.seen()).state == "done"
    for _ in range(int((Recent.KEEP + 5) / DT / 20)):
        show.t += 19 * DT
        recent.add([show.hand(FIST)], show.t, known, 1280)
    assert recent.rows[0][0] > show.t - Recent.KEEP - 1 and teach(OPEN, seen=recent.seen()).state == "done"


def test_actions_outside_the_app_need_a_longer_hold():
    for do, dwell in (("app:pen", 0.6), ("app:pen:undo", 0.6), ("app:pen:clear", 1.0), ("key:Control_L+v", 1.0), ("run:a.desktop", 1.0)):
        one, show = teach(V).sign, Shower()
        s = signs(Sign(one.name, do, one.shapes, one.turns, one.near))
        took = next(show.t for _ in range(60) if s.update([show.hand(V)], show.t, 1280))
        assert took == pytest.approx(dwell, abs=.1), do


@pytest.mark.parametrize("do", ["app:pen", "key:Control_L+v"])
def test_time_nobody_looked_is_not_holding_still(do):
    """점검이나 촬영을 하는 동안에는 보지 않는다. 그 앞뒤로 같은 모양이 한 장면씩 보인 것을 멈춰 있던 것으로 치지 않는다."""
    one, show = teach(V).sign, Shower()
    s = signs(Sign(one.name, do, one.shapes, one.turns, one.near))
    see = lambda t, p=V: len(s.update([show.hand(p)], t, 1280))
    assert [see(t) for t in (0, .1, .2, 30, 32, 32.3)] == [0] * 6
    assert sum(see(40 + i * DT) for i in range(60)) == 1        # 멈춰 있으면 한 번
    assert sum(see(80 + i * DT) for i in range(60)) == 0        # 끊겼다 돌아와도 손 모양을 풀기 전에는 또 하지 않는다
    assert sum(see(90 + i * DT, FIST) for i in range(10)) + sum(see(91 + i * DT) for i in range(60)) == 1


def test_nobody_there_gives_up():
    lesson = Lesson("펜", "app:pen", (), [])
    for i in range(int(20 / DT)):
        lesson.update([], i * DT, 1280)
    assert lesson.state == "failed" and "보이지" in lesson.why


def test_saved_and_loaded(tmp_path):
    s = Signs(tmp_path / "signs.json")
    s.all = [teach(V).sign]
    s.save()
    back = Signs(tmp_path / "signs.json")
    assert back.all[0].name == "펜" and back.all[0].do == "app:pen"
    assert back.which(*feature(Shower(0).hand(V).raw.world, "Right")) is back.all[0]
    (tmp_path / "signs.json").write_text("깨진 파일")
    assert Signs(tmp_path / "signs.json").all == []


def test_usual_hands_ship_with_the_app():
    seen = usual()
    assert sum(len(t) for t, *_ in seen) > 1000 and seen[0][1].shape[1:] == (len(JOINTS), 3)
    assert apart(seen[0][1][0], seen[0][1][0]) == 0


def test_every_action_exists_in_the_app():
    from pathlib import Path

    from handdesk import app, pen
    code = Path(app.__file__).read_text(encoding="utf-8") + Path(pen.__file__).read_text(encoding="utf-8")
    assert all(f'"{k}"' in code for k in APP.values())
    assert not any("F4" in v or "Delete" in v for v in KEYS.values())           # 창을 닫거나 지우는 단축키는 두지 않는다
    assert isinstance(Sign("a", "b", np.zeros((1, 10, 3)), np.eye(3)[None], .3).data()["near"], float)
