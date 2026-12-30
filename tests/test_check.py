"""모션 점검. 손을 흉내 내어 처음부터 끝까지 시켜 보고, 잰 값이 흉내 낸 버릇과 맞는지 본다."""
import time

import numpy as np
import pytest

from handdesk import check as C
from handdesk.check import SETS, STEPS, Judge, MotionCheck, Trial, again, choose, load, score, table
from handdesk.desktop import AREA
from handdesk.panel import Panel
from handdesk.tracker import TOUCH, Detection, HandTracks

VIEW, SIZE = (1280, 720), (1920, 1080)
LO, SPAN = np.array(AREA[:2]), np.array(AREA[2:]) - np.array(AREA[:2])


def shape(at, index=0.9, little=0.9, side="Right"):
    """손마디(5, 9번의 가운데)가 at에 있는 손. index, little: 엄지와 검지, 엄지와 새끼의 간격(손바닥이 1)."""
    p = np.zeros((21, 3))
    p[0], p[5], p[9], p[13], p[17] = (0, 100, 0), (-15, 0, 0), (15, 0, 0), (35, 5, 0), (55, 15, 0)
    p[4] = (-40, -30, 0)
    p[8], p[20] = p[4] + (0, -100 * index, 0), p[4] + (100 * little, 0, 0)
    p[6], p[7] = (-25, -45, 0), (p[8] + (-25, -45, 0)) / 2 + (6, 0, 0)
    p[12], p[16] = (15, -110, 0), (40, -95, 0)
    w = p * 0.09 / 100
    p[:, :2] += np.array(at, float) - p[[5, 9], :2].mean(0)
    return Detection(side, 0.95, p, w)


class User:
    """점검 화면을 보고 시키는 대로 하는 사람.

    close: 붙였을 때의 간격, quick: 모으는 데 걸리는 시간(초), idle: 손만 움직일 때의 간격(시간의 함수)
    """

    def __init__(self, close=0.06, quick=0.12, idle=lambda s: 0.9, rush=1.0):
        self.close, self.quick, self.idle, self.rush = close, quick, idle, rush
        self.at = {1: np.array([700.0, 360.0]), 2: np.array([480.0, 360.0])}
        self.go, self.calm = None, 0

    def aim(self, check, goal):
        """포인터를 보면서 goal로 손을 옮긴다. 다 와서 멈췄는지."""
        here = next((f.cursor / check.scale for f in check.fingers if f.id == (check.judge.pointer.id or f.id)), None)
        if here is None:
            return False
        off = np.asarray(goal, float) - here
        step = off / SIZE * SPAN * VIEW
        self.at[1] = np.clip(self.at[1] + step * (0.25 if np.linalg.norm(off) > 60 else 0.12), LO * VIEW - 10, (LO + SPAN) * VIEW + 10)
        self.calm = self.calm + 1 if np.linalg.norm(off) < 15 else 0
        return self.calm > 6

    def squeeze(self, s, hold):
        """s초 전에 모으기 시작한 손가락의 간격. hold초 붙이고 있다가 뗀다."""
        q = self.quick
        return float(np.interp(s, [0, q, q + hold, 2 * q + hold], [0.9, self.close, self.close, 0.9]))

    def frame(self, check, t):
        step, tr = check.step, check.judge.trial
        index, little, two = 0.9, 0.9, step == "zoom"
        if tr is None or tr is not self.go:
            self.go, self.at_goal, self.base, self.calm = tr, None, None, 0
        if two and tr is None:
            wide = 150 if check.want[0] < 0 else 60
            mid = np.array([640.0, 360.0])
            self.at[1], self.at[2] = (self.at[i] + 0.2 * (mid + (s * wide, 0) - self.at[i]) for i, s in ((1, 1), (2, -1)))
        elif tr is None:
            pass
        elif step == "still":
            self.aim(check, check.dot)
            index = self.idle(t)
        else:
            goal = tr.want if step in ("tap", "double", "right") else tr.want[0] if step == "drag" else (960, 1079) if step in ("home", "windows", "switch") else (960, 600)
            if self.at_goal is None:
                if two or self.aim(check, goal):
                    self.at_goal, self.base = t + 0.15, {k: v.copy() for k, v in self.at.items()}
            else:
                s, q = max(t - self.at_goal, 0.0), self.quick
                if step in ("tap", "right"):
                    near = self.squeeze(s % (2 * q + 1.2), 0.1 if step == "tap" else 0.2)
                    index, little = (near, 0.9) if step == "tap" else (0.9, near)
                elif step == "double":
                    turn = s % (4 * q + 1.5)
                    index = min(self.squeeze(turn, 0.06), self.squeeze(turn - 2 * q - 0.06, 0.06))
                elif step == "drag":                # 끌기가 시작되면 옮기고, 다 가면 뗀다
                    if self.calm < 100:
                        index = self.squeeze(min(s, q), 1)
                        if s > q + 0.7:
                            self.calm = 100 if self.aim(check, tr.want[1]) or s > 6 else self.calm
                            self.left = s
                    else:
                        index = self.squeeze(q + 1 + s - self.left, 1)
                else:
                    turn = s % 3.2
                    index = self.squeeze(turn, 1.6 if step == "windows" else 0.7)
                    k = np.clip((turn - q - 0.05) / 0.5, 0, 1)
                    if two:
                        for i, sign in ((1, 1), (2, -1)):
                            self.at[i] = self.base[i] + (sign * check.want[0] * 80 * k, 0)
                    else:
                        way = check.want if step == "scroll" else (1, 0) if step == "switch" else (0, -1)
                        self.at[1] = self.base[1] + np.array(way) * k * (110 if step == "scroll" else 150)
        out = [shape(self.at[1], index, little)]
        return out + [shape(self.at[2], index, little, "Left")] if two else out


def run(user, steps, tmp_path, touch="보통", tries=6, fps=30, noise=0.0):
    c = MotionCheck(steps, VIEW, SIZE, touch, tries, tmp_path)
    tracks, dice, t = HandTracks(touch=touch), np.random.default_rng(1), 100.0
    while c.running and t < 1500:
        t += 1 / fps
        found = user.frame(c, t)
        for d in found:
            d.points = d.points + dice.normal(0, noise, d.points.shape) * (1, 1, 0)
        hands = tracks.update(found, t, VIEW[0])
        c.point(hands, t)
        c.update(found, hands, t, (), 25.0)
    end = time.monotonic() + 60
    while c.state == "work" and time.monotonic() < end:
        time.sleep(0.02)
    assert c.state == "done"
    return c


def test_every_motion_is_recognised_when_done_well(tmp_path):
    c = run(User(), SETS["모두"], tmp_path, noise=0.4)
    got = {row[0]: row[1:5] for row in c.rows}
    assert list(got) == [s.name for s in STEPS.values()]
    assert got.pop("손만 움직이기") == (0, 0, 0, 0)
    assert all(v == (6, 6, 0, 0) for v in got.values()), [(x.step, x.bad) for x in c.trials if not x.first]
    assert c.better is None and "그대로" in c.advice[0]
    assert 29 < c.fps < 31 and c.delay == 25


def test_fingers_that_do_not_quite_touch_ask_for_the_light_setting(tmp_path):
    """천천히, 0.18까지만 모으는 사람. '꼭 붙이기'에서는 놓치고 '가볍게'에서는 된다."""
    c = run(User(close=0.18, quick=1.0), ["still", "tap", "drag"], tmp_path, "꼭 붙이기")
    assert sum(x.first for x in c.trials) <= 2 and any(C.APART in x.bad for x in c.trials)
    assert c.better in ("보통", "가볍게") and c.tried[c.better][0] >= 9
    assert run(User(close=0.18, quick=1.0), ["still", "tap", "drag"], tmp_path, c.better).better is None


def test_a_hand_that_touches_by_itself_asks_for_the_strict_setting(tmp_path):
    """손을 움직이는 동안 손가락이 0.17까지 천천히 모이는 사람."""
    c = run(User(idle=lambda s: 0.53 - 0.36 * np.cos(2.2 * s)), ["still", "tap", "double"], tmp_path, "가볍게")
    assert c.rows[0][4] >= 3 and c.tried["꼭 붙이기"][1] == 0
    assert c.better == "꼭 붙이기" or c.tried[c.better][1] == 0


def test_replay_gives_the_same_answer_and_survives_the_file(tmp_path):
    c = run(User(close=0.2, quick=0.3), ["still", "tap", "double"], tmp_path, noise=0.8)
    same = again(c.frames, c.trials, VIEW, SIZE, "보통")
    assert [(x.ok, x.bad, x.false) for x in same] == [(x.ok, x.bad, x.false) for x in c.trials]
    d, frames, trials = load(c.file)
    assert score(again(frames, trials, d["view"], d["size"], "보통")) == score(c.trials)
    assert [list(r) for r in table(c.trials)] == d["table"] and len(frames) == len(c.frames)


def judge(step, want, path):
    """path: [(x, y, 붙임, 새끼 붙임)] 포인터를 바로 움직여 본다."""
    from handdesk.desktop import Finger
    from types import SimpleNamespace as NS
    j, tr = Judge(SIZE), Trial(step, np.array(want, float), 0.0)
    for i, (x, y, on, right) in enumerate([(*path[0][:2], False, False)] * 8 + path):
        if i == 8:
            j.begin(tr)
        f = Finger(1, "Right", np.array([x, y], float), on, right=right, gap=0.1 if on else 0.9, little=0.1 if right else 0.9)
        j.feed([NS(id=1, visible=True, pinching=on, right=right, drag=False, pinch_ratio=f.gap, little=f.little)], [f], i / 30)
    return tr


def test_wrong_motions_are_named():
    tap = [(500, 400, True, False)] * 3 + [(500, 400, False, False)] * 45
    assert judge("tap", (500, 400), tap).first
    assert judge("tap", (900, 400), tap).bad == ["원 밖을 누름"]
    assert judge("double", (500, 400), tap).bad == ["한 번만 눌림"]
    assert judge("right", (500, 400), tap).bad == ["누르기"]
    push = [(500, 400 + 20 * i, True, False) for i in range(12)] + [(500, 620, False, False)] * 5
    assert judge("tap", (500, 400), push).bad == ["밀기"]
    assert judge("scroll", (0, 1), push).first and judge("scroll", (0, -1), push).bad == ["반대로 밀림"]
    assert judge("right", (500, 400), [(500, 400, False, True)] * 5).first
    drag = [(500, 400, True, False)] * 14 + [(500 + 25 * i, 400, True, False) for i in range(1, 17)] + [(900, 400, False, False)] * 5
    assert judge("drag", ((500, 400), (900, 400)), drag).first
    assert judge("drag", ((600, 400), (900, 400)), drag).bad == ["원 밖을 잡음"] and judge("drag", ((500, 400), (1000, 400)), drag).bad == ["원 밖에 놓음"]


def test_setting_is_changed_only_for_a_clear_difference():
    assert choose({"꼭 붙이기": (40, 0), "보통": (43, 0), "가볍게": (45, 0)}, "보통") == "보통"
    assert choose({"꼭 붙이기": (30, 0), "보통": (38, 0), "가볍게": (48, 0)}, "보통") == "가볍게"
    assert choose({"꼭 붙이기": (45, 0), "보통": (46, 6), "가볍게": (47, 9)}, "보통") == "꼭 붙이기"


def test_stopping_early_and_skipping(tmp_path):
    c = MotionCheck(["still", "tap"], VIEW, SIZE, folder=tmp_path)
    c.stop()
    assert c.state == "closed" and not list(tmp_path.iterdir())         # 한 것이 없으면 남기지 않는다
    c = MotionCheck(["tap", "right"], VIEW, SIZE, folder=tmp_path)
    c.skip(1.0)
    assert c.step == "right" and c.running
    c.skip(2.0)
    assert c.state == "closed"


def test_waits_until_a_hand_is_raised(tmp_path):
    c, tracks = MotionCheck(["tap"], VIEW, SIZE, folder=tmp_path), HandTracks()
    for i in range(600):
        hands = tracks.update([], i / 30, VIEW[0])
        c.point(hands, i / 30)
        c.update([], hands, i / 30)
    assert c.state == "intro" and c.hint()


@pytest.mark.parametrize("steps", SETS.values())
def test_screens_are_drawn(steps, tmp_path):
    from handdesk.hud import draw_check
    c, tracks, user, panel = MotionCheck(steps, VIEW, SIZE, tries=1, folder=tmp_path), HandTracks(), User(), Panel(*VIEW)
    t, seen = 0.0, set()
    while c.running:
        t += 1 / 30
        found = user.frame(c, t)
        hands = tracks.update(found, t, VIEW[0])
        c.point(hands, t)
        c.update(found, hands, t)
        if (c.i, c.state) not in seen:
            seen.add((c.i, c.state))
            panel.use(c.buttons())
            a, b = np.zeros((720, 1280, 3), np.uint8), np.full((720, 1280, 3), 255, np.uint8)
            draw_check(a, c, panel), draw_check(b, c, panel)
            assert (a == b).all()                   # 카메라 모습이 비치면 포인터 대신 손끝을 원에 대게 된다
    while c.state == "work":
        time.sleep(0.01)
    panel.use(c.buttons())
    img = np.zeros((720, 1280, 3), np.uint8)
    draw_check(img, c, panel)
    assert img.any() and [b.key for b in panel.buttons] == ["check:again", "check:end"]


def test_settings_button_is_on_the_panel():
    keys = [b.key for b in Panel(*VIEW).home]
    assert "set" in keys and "touch" not in keys and set(TOUCH) == {"꼭 붙이기", "보통", "가볍게"}
