"""바탕화면 조작. 진짜 화면은 건드리지 않고, 누르기 시험은 가상 화면(Xvfb)에서만 한다."""
import os
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from handdesk.desktop import AREA, Finger, Fingers, Overlay, Pointer, paint, Wheel
from handdesk.mesh import cube
from handdesk.panel import Panel
from handdesk.scene import Scene

W, H = 1920, 1080


class Fake:
    """마우스 흉내. 한 일을 순서대로 적는다."""

    def __init__(self):
        self.at, self.log = np.zeros(2), []

    def where(self):
        return self.at.copy()

    def move(self, p):
        self.at = np.clip(np.round(p), 0, (W - 1, H - 1)).astype(float)
        return self.at.copy()

    def button(self, down, which=1):
        self.log.append((down, *self.at) if which == 1 else (down, which))

    def key(self, *names):
        self.log.append(names)

    def zoom(self, steps):
        self.log.append(("zoom", steps))


def play(steps, mouse=None, busy=(), fps=30, start=0.0):
    """steps: [(x, y, 모았는지)] 또는 손이 없는 장면 None."""
    mouse = mouse or Fake()
    p = Pointer(mouse, W)
    for i, s in enumerate(steps):
        p.update([Finger(1, "Right", np.array(s[:2], float), s[2])] if s else [], start + i / fps, busy)
    return mouse, p


def test_pinch_presses_where_it_pointed_before_the_hand_shook():
    steps = [(500, 400, False)] * 10 + [(506, 409, False), (512, 415, False), (514, 418, True), (514, 418, True), (514, 418, False)]
    mouse, _ = play(steps)
    assert mouse.log == [(True, 500, 400), (False, 500, 400)]


def test_two_pinches_press_the_same_spot_twice():
    one = [(500, 400, True)] * 4 + [(507, 404, False)] * 4
    mouse, _ = play([(500, 400, False)] * 8 + one + [(507, 404, True)] * 4 + [(507, 404, False)])
    assert [m[1:] for m in mouse.log] == [(500, 400)] * 4


HELD = [(500, 400, False)] * 8 + [(500, 400, True)] * 14        # 붙이고 0.4초 넘게 머문 손


def test_press_is_sent_when_the_fingers_part():
    assert play([(500, 400, False)] * 8 + [(500, 400, True)] * 4)[0].log == []      # 아직 밀기인지 끌기인지 모른다


def test_holding_then_moving_drags_without_a_jump():
    mouse, _ = play(HELD + [(500 + 20 * i, 400, True) for i in range(1, 21)] + [(900, 400, False)])
    assert mouse.log[0] == (True, 500, 400) and mouse.log[1][0] is False
    assert 860 <= mouse.log[1][1] <= 900 and len(mouse.log) == 2


def test_button_is_released_when_hand_disappears_or_app_ends():
    mouse, p = play(HELD + [None])
    assert [m[0] for m in mouse.log] == [True, False] and p.id is None
    mouse, p = play(HELD)
    p.release()
    assert [m[0] for m in mouse.log] == [True, False]


def wheel(mouse):
    return {w: sum(m == (True, w) for m in mouse.log) for w in (4, 5, 6, 7) if (True, w) in mouse.log}


def test_pushing_scrolls_with_the_hand_and_does_not_click():
    up = [(500, 600, False)] * 8 + [(500, 600 - 15 * i, True) for i in range(1, 25)] + [(500, 240, True)] * 6 + [(500, 240, False)] * 10
    mouse, _ = play(up)
    assert list(wheel(mouse)) == [5] and 9 <= wheel(mouse)[5] <= 12         # 손을 올리면 내용도 올라간다. 360픽셀에 32픽셀씩
    assert len(mouse.log) == 2 * wheel(mouse)[5]                            # 누르기는 없다
    side = [(900, 600, False)] * 8 + [(900 - 15 * i, 600 + i, True) for i in range(1, 25)] + [(540, 624, True)] * 6 + [(540, 624, False)]
    assert list(wheel(play(side)[0])) == [7]


def test_first_wheel_step_comes_as_soon_as_the_push_is_known():
    mouse, _ = play([(500, 600, False)] * 8 + [(500, 600 - 10 * i, True) for i in range(1, 9)])
    assert wheel(mouse) == {5: 1}                                           # 80픽셀(카메라 화면 폭의 3%) 안에 첫 칸


def test_wheel_steps_are_spread_between_frames():
    mouse, sent = Fake(), []
    w = Wheel(mouse)
    for _ in range(12):                                                     # 0.04초마다 두 칸 반씩 들어온다
        w.push(np.array([0.0, -2.5]), over=0.04)
        for _ in range(5):
            before = len(mouse.log)
            w.tick(0.008)
            sent.append((len(mouse.log) - before) // 2)
    assert max(sent) == 1 and 28 <= sum(sent) <= 30                         # 몰아서 보내지 않고, 빠뜨리지도 않는다
    quiet = [i for i, n in enumerate(sent) if n]
    assert max(np.diff(quiet)) <= 3


def test_hand_shaking_while_the_fingers_part_does_not_scroll_back():
    mouse = Fake()
    p = Pointer(mouse, W)
    y = [600.0] * 8 + [600.0 - 15 * i for i in range(1, 21)] + [340.0, 390.0] + [390.0] * 5
    for i, v in enumerate(y):
        gap = 0.9 if i < 8 or i >= 30 else 0.35 if i >= 28 else 0.15
        p.update([Finger(1, "Right", np.array([500.0, v]), 8 <= i < 30, gap=gap)], i / 30)
    assert list(wheel(mouse)) == [5]


def pushed(xy, gaps, start=8):
    """붙이고 xy를 따라 미는 손. gaps: 붙인 동안의 손가락 간격."""
    mouse, xy = Fake(), [xy[0]] * start + list(xy)
    p = Pointer(mouse, W)
    for i, v in enumerate(xy):
        on = start <= i < start + len(gaps)
        p.update([Finger(1, "Right", np.array(v, float), on, gap=gaps[i - start] if on else 0.9)], i / 30)
    return wheel(mouse)


def test_blurred_fingers_do_not_eat_the_scroll():
    """빨리 미는 손은 손끝이 번져 간격이 흔들린다. 그동안 간 거리를 버리면 화면이 손을 못 따라온다(2026-12-30 녹화에서 절반쯤 버렸다)."""
    path = [(500, 900 - 15 * i) for i in range(40)] + [(500, 315)] * 12
    calm = pushed(path, [0.1] * 46)[5]
    assert 16 <= calm <= 19                                                 # 585픽셀에 32픽셀씩
    assert pushed(path, [0.05, 0.1] + [0.12, 0.3, 0.34, 0.2] * 11)[5] >= calm - 1
    assert pushed(path, [0.05] * 4 + [0.3] * 42)[5] >= calm - 1             # 벌어져 보인 채 머물러도


def test_scroll_changes_direction_when_the_hand_does():
    """처음 조금 옆으로 흘러 가로로 알아본 손도 위로 밀면 위로 민다."""
    path = [(500 + 14 * i, 800 - 2 * i) for i in range(8)] + [(600, 786 - 20 * i) for i in range(25)]
    sent = pushed(path, [0.1] * 33)
    assert sent[5] >= 12 and sent.get(6, 0) + sent.get(7, 0) <= 4
    wavy = [(500 + 40 * np.sin(i / 4), 900 - 15 * i) for i in range(40)]   # 세로로 미는 손이 조금 휘는 것은 옆으로 미는 것이 아니다
    assert list(pushed(wavy, [0.1] * 40)) == [5]


@pytest.mark.parametrize("gaps", [[0.1] * 14, [0.1] * 11 + [0.17, 0.24, 0.3], [0.1] * 10 + [0.22, 0.28, 0.34, 0.4]])
def test_hand_coming_back_after_a_push_does_not_slide_the_page_back(gaps):
    """되풀이해 밀 때는 손이 되돌아오기 시작하고 나서 손가락이 떨어진다(2026-12-30 점검 147초). 그 빠르기로 미끄러지면 민 것이 되돌아간다."""
    up = [(500, 900 - 50 * i) for i in range(11)]
    sent = pushed(up + [(500, 400 + 35 * i) for i in range(1, 4)] + [(500, 505)] * 60, gaps)
    assert sent[5] >= 11 and sent.get(4, 0) <= 4


def pull(steps):
    """steps: [(x, y, 중지를 붙였는지)]. 중지의 간격은 붙이기 세 장면 앞부터 줄어든다."""
    mouse, p = Fake(), Pointer(Fake(), W)
    p.mouse = mouse
    for i, (x, y, on) in enumerate(steps):
        soon = any(s[2] for s in steps[i:i + 3])
        p.update([Finger(1, "Right", np.array([x, y], float), False, drag=on, middle=0.1 if on else 0.4 if soon else 0.9)], i / 30)
    return mouse, p


def test_middle_finger_drags_at_once():
    """엄지와 중지를 붙이면 머물지 않고 바로 움직여도 끌기다. 검지는 바로 움직이면 스크롤이다."""
    start = [(500, 400, False)] * 8
    mouse, p = pull(start + [(500 + 40 * i, 400, True) for i in range(1, 11)] + [(900, 400, False)] * 3)
    assert [m[0] for m in mouse.log] == [True, False] and p.mode is None
    assert np.linalg.norm(np.subtract(mouse.log[0][1:], (500, 400))) < 5 and mouse.log[1][1] >= 860
    mouse, _ = pull(start + [(503, 401, True)] * 6 + [(503, 401, False)] * 3)
    assert [m[1:] for m in mouse.log] == [(500, 400)] * 2                    # 움직이지 않으면 그 자리 누르기
    mouse, p = pull(start + [(500 + 40 * i, 400, True) for i in range(1, 6)])
    p.update([], 1.0)
    assert [m[0] for m in mouse.log] == [True, False]                        # 손을 놓치면 버튼도 놓는다


def test_middle_finger_grabs_where_the_pointer_was_seen():
    """목표로 다가가면서 천천히 모아도, 모으기 시작한 때의 먼 자리가 아니라 붙인 자리를 잡는다."""
    mouse = Fake()
    p = Pointer(mouse, W)
    for i in range(20):
        shut = max(i - 7, 0)                    # 여덟 장면 동안 60픽셀을 다가가며 모은다
        p.update([Finger(1, "Right", np.array([440 + 7.5 * min(shut, 8), 400]), False, drag=shut >= 8, middle=max(0.9 - 0.1 * shut, 0.1))], i / 30)
    assert mouse.log[0][0] and mouse.log[0][1] > 475


def test_middle_finger_drops_where_it_began_to_open():
    """벌리면서도 손이 계속 가면, 뗀 것을 알아본 자리가 아니라 벌리기 시작한 자리에 놓는다."""
    mouse = Fake()
    p = Pointer(mouse, W)
    for i in range(20):
        held, apart = i >= 3, max(i - 12, 0)                    # 13번째 장면부터 벌어지고, 세 장면 뒤에 뗀 것으로 본다
        p.update([Finger(1, "Right", np.array([200 + 30 * i, 400]), False, gap=0.9, drag=held and apart < 3, middle=0.1 + 0.15 * apart if held else 0.9)], i / 30)
    assert [m[0] for m in mouse.log] == [True, False] and mouse.log[1][1] == 200 + 30 * 12


def test_index_that_turns_out_to_be_the_middle_finger_drags():
    """검지가 겹쳐 보여 검지로 먼저 잡혔다가 중지로 드러나도 누르기나 스크롤이 되지 않고 끌기가 된다."""
    mouse = Fake()
    p = Pointer(mouse, W)
    steps = [(500, False, False)] * 8 + [(500, True, False)] * 2 + [(500 + 30 * i, False, True) for i in range(1, 11)] + [(800, False, False)] * 20
    for i, (x, on, drag) in enumerate(steps):
        p.update([Finger(1, "Right", np.array([x, 400], float), on, drag=drag, gap=0.1 if on else 0.6, middle=0.1 if drag else 0.9)], i / 30)
    assert [m[0] for m in mouse.log] == [True, False] and p.mode is None
    assert abs(mouse.log[0][1] - 500) < 5 and mouse.log[1][1] > 760


def test_middle_finger_hand_already_closed_does_not_take_the_mouse():
    mouse, _ = pull([(500 + 20 * i, 400, True) for i in range(12)])
    assert mouse.log == []


def test_flick_keeps_sliding_and_a_touch_stops_it():
    flick = [(500, 700, False)] * 8 + [(500, 700 - 45 * i, True) for i in range(1, 9)]
    away = [(500, 340, False)]
    short, long = (wheel(play(flick + away * n)[0])[5] for n in (1, 60))
    assert long > short + 5
    assert wheel(play(flick + away * 200)[0])[5] <= long + 1                # 저절로 멈춘다
    mouse, _ = play(flick + away * 4 + [(500, 340, True)] * 4 + away * 60)
    assert wheel(mouse)[5] < long - 3 and all(len(m) == 2 for m in mouse.log)       # 멈추려고 붙인 것은 누르기가 아니다


def test_second_tap_is_sent_at_contact():
    mouse, _ = play([(500, 400, False)] * 8 + [(500, 400, True)] * 3 + [(500, 400, False)] * 5 + [(500, 400, True)] * 3)
    assert [m[0] for m in mouse.log] == [True, False, True]


def test_short_tap_with_a_drifting_hand_is_still_a_click():
    mouse, _ = play([(500, 400, False)] * 8 + [(500 + 10 * i, 400, True) for i in range(1, 8)] + [(570, 400, True)] * 3 + [(570, 400, False)])
    assert [m[0] for m in mouse.log] == [True, False]


def slide(speed, seconds, start=(500.0, 600.0), way=(0, -1), fps=30):
    """1초에 speed픽셀로 seconds초 동안 붙인 채 움직인 손."""
    return [(*(np.array(start) + np.array(way) * speed * i / fps), True) for i in range(int(seconds * fps))]


OPEN = [(500, 600, False)] * 8


@pytest.mark.parametrize("speed, seconds", [(60, 0.25), (110, 0.4), (70, 0.8), (40, 1.5)])
def test_press_whose_hand_drifts_is_a_click(speed, seconds):
    """붙인 손은 멈춰 있어도 1초에 50~150픽셀씩 흐른다(2026-12-30 점검). 스크롤도 끌기도 아니다."""
    path = slide(speed, seconds)
    mouse = Fake()
    p = Pointer(mouse, W)
    for i, (x, y, on) in enumerate(OPEN + path + [(*path[-1][:2], False)] * 3):
        slow = np.array([x, 600 + 0.3 * (y - 600)])             # 포인터는 천천히 움직이는 손을 0.3배로 따라간다
        p.update([Finger(1, "Right", slow, on, hand=np.array([x, y], float))], i / 30)
    assert mouse.log == [(True, 500, 600), (False, 500, 600)]


def test_drag_starts_though_the_hand_drifts_while_waiting():
    path = slide(80, 0.6)
    mouse, _ = play(OPEN + path + [(500 + 25 * i, path[-1][1], True) for i in range(1, 17)] + [(900, path[-1][1], False)])
    assert [m[0] for m in mouse.log] == [True, False] and mouse.log[0][1:] == (500, 600) and mouse.log[1][1] > 850
    assert wheel(mouse) == {}


@pytest.mark.parametrize("speed", [350, 700, 1500, 3000])
def test_real_pushes_scroll(speed):
    mouse, _ = play(OPEN + slide(speed, 0.3) + [(500, 600 - speed * 0.3, False)] * 3)
    assert list(wheel(mouse)) == [5] and wheel(mouse)[5] >= speed * 0.3 / 32 * 0.6
    assert all(len(m) == 2 for m in mouse.log)                              # 누르기나 끌기가 섞이지 않는다


def test_pinch_seen_in_a_single_frame_is_not_a_click():
    assert play([(500 + 60 * i, 400, i == 8) for i in range(20)])[0].log == []


def presses(step, n=6, gap=5):
    """손을 step픽셀씩 옮기며 빠르게 n번 누른다. 포인터는 손의 0.3배로 움직인다. 누른 가로 자리들."""
    mouse, p, k = Fake(), None, 0
    p = Pointer(mouse, W)
    for i in range(8 + n * (3 + gap)):
        j, phase = divmod(max(i - 8, 0), 3 + gap)
        hand = 500.0 + step * (j + (phase >= 3)) * (i >= 8)
        p.update([Finger(1, "Right", np.array([500 + 0.3 * (hand - 500), 400.0]), i >= 8 and phase < 3, gap=0.1 if i >= 8 and phase < 3 else 0.9 + 0.1 * (i % 2),
                         hand=np.array([hand, 400.0]))], i / 30)
    return [m[1] for m in mouse.log if m[0] is True]


def test_moving_on_and_pressing_again_does_not_snap_back():
    """빗나가서 바로 옮겨 누르면 앞 자리가 아니라 옮겨 간 자리를 누른다. 같은 자리를 다시 누르는 것은 그대로다."""
    assert len(set(presses(0))) == 1 and len(set(presses(8, n=3))) == 1
    far = presses(100)
    assert all(b > a + 15 for a, b in zip(far, far[1:]))
    small = presses(35, n=11)                               # 조금씩 옮겨 가며 계속 눌러도 처음 자리에 붙어 있지 않는다
    assert len(set(small)) >= 4 and small[-1] > small[0] + 60


def test_other_hand_that_was_already_closed_does_not_block_a_click():
    mouse = Fake()
    p = Pointer(mouse, W)
    for i in range(45):
        p.update([Finger(1, "Right", np.array([800.0, 500.0]), 35 < i < 40), Finger(2, "Left", np.array([300.0, 500.0]), True)], i / 30)
    assert [m[0] for m in mouse.log] == [True, False]


def test_two_hands_zoom():
    def run(sign):
        mouse, p = Fake(), Pointer(Fake(), W)
        p.mouse = mouse
        for i in range(50):
            wide, on = 150 + sign * 5 * max(i - 15, 0) if i < 40 else 150 + sign * 125, 8 < i < 45
            p.update([Finger(n, "Right", np.array([800.0 + (wide if n == 1 else -wide), 500.0]), on) for n in (1, 2)], i / 30)
        return mouse.log
    out, close = run(1), run(-0.8)
    assert sum(s for _, s in out) in range(3, 7) and sum(s for _, s in close) < -5
    assert all(m[0] == "zoom" for m in out + close)                         # 누르기나 휠이 섞이지 않는다


def zooming(one, two, grow=8, n=60, up=True):
    """두 손을 벌린다. one, two: 장면 번호 → 그 손이 붙어 있는지."""
    mouse = Fake()
    p = Pointer(mouse, W)
    for i in range(n):
        wide = 150 + grow * max(i - 26, 0)
        p.update([Finger(k, "Right", np.array([800.0 + (wide if k == 1 else -wide), 500.0]), on(i), ready=up) for k, on in ((1, one), (2, two))], i / 30)
    return mouse.log


def test_second_hand_may_come_late():
    """두 손은 조금 어긋나게 붙는다. 0.5초 늦게 붙어도 끌기가 되지 않고 확대가 된다."""
    log = zooming(lambda i: 8 <= i < 55, lambda i: 23 <= i < 55)
    assert sum(s for _, s in log) >= 4 and all(m[0] == "zoom" for m in log)


def test_zoom_goes_on_after_a_hand_slips_for_a_moment():
    whole = sum(s for _, s in zooming(lambda i: 8 <= i < 55, lambda i: 10 <= i < 55))
    for one, two in ((lambda i: 8 <= i < 55, lambda i: 10 <= i < 55 and not 36 <= i < 42), (lambda i: 8 <= i < 55 and not 36 <= i < 42, lambda i: 10 <= i < 55)):
        log = zooming(one, two)
        assert all(m[0] == "zoom" for m in log) and sum(s for _, s in log) >= whole - 2


def test_zoom_can_be_continued_by_pinching_again():
    log = zooming(lambda i: 8 <= i < 58, lambda i: 10 <= i < 58 and not 36 <= i < 48, n=62)       # 0.4초 떼었다 다시
    assert all(m[0] == "zoom" for m in log) and sum(s for _, s in log) >= 4


@pytest.mark.parametrize("gone", [3, 12])
@pytest.mark.parametrize("hand", [1, 2])
def test_zoom_stays_between_the_hands_after_a_slip(gone, hand):
    """마우스를 잡은 손이 떨어졌다 다시 붙어도 확대하는 자리는 두 손 사이다. 한 손 쪽으로 튀면 옆 창이 커진다."""
    places = []

    class Watch(Fake):
        def zoom(self, steps):
            places.append(self.at[0])
    p = Pointer(Watch(), W)
    for i in range(75):
        wide = min(150 + 8 * max(i - 26, 0), 480)
        on = {k: (8 if k == 1 else 10) <= i < 68 and not (k == hand and 40 <= i < 40 + gone) for k in (1, 2)}
        p.update([Finger(k, "Right", np.array([960.0 + (wide if k == 2 else -wide), 500.0]), on[k]) for k in (1, 2)], i / 30)
    assert len(places) >= 6 and all(abs(x - 960) < 5 for x in places)


@pytest.mark.parametrize("blink", [1, 2])
def test_other_raised_hand_seen_pinched_for_a_frame_does_not_stop_a_drag(blink):
    mouse = Fake()
    p = Pointer(mouse, W)
    for i in range(70):
        x = 500.0 + 20 * min(max(i - 35, 0), 20)                             # 0.9초 기다렸다 끈다
        p.update([Finger(1, "Right", np.array([x, 500.0]), 8 <= i < 60), Finger(2, "Left", np.array([1500.0, 600.0]), 10 <= i < 10 + blink)], i / 30)
    assert mouse.log == [(True, 500, 500), (False, 900, 500)]


def test_quick_two_hand_pinch_zooms_and_does_not_scroll():
    """진짜 확대는 빠르다(2026-12-30 녹화: 두 손이 0.03초 차이로 붙어 0.13초 만에 1초에 2000픽셀로 벌어진다). 다른 손을 기다리느라 스크롤이 먼저 나가지 않게."""
    mouse = Fake()
    p = Pointer(mouse, W)
    for i in range(20):
        far = 250 + 66 * max(i - 8, 0)
        p.update([Finger(1, "Right", np.array([960.0 + far, 500.0]), 8 <= i < 13), Finger(2, "Left", np.array([960.0 - far, 500.0]), 9 <= i < 13)], i / 30)
    assert sum(m[1] for m in mouse.log if m[0] == "zoom") >= 2 and wheel(mouse).get(5, 0) + wheel(mouse).get(4, 0) + wheel(mouse).get(6, 0) + wheel(mouse).get(7, 0) <= 1


def test_one_hand_whose_number_flips_does_not_zoom():
    """한 손이 두 번호로 번갈아 잡힐 때(2026-12-30 녹화 228.5초)는 늘 하나만 보인다. 두 손으로 보면 저절로 확대된다."""
    mouse = Fake()
    p = Pointer(mouse, W)
    for i in range(30):
        at = np.array([1050.0 + 6 * i, 700.0])
        p.update([Finger(1, "Right", at + (120 - 12 * max(i - 9, 0), 0), i >= 9, visible=i % 3 != 0 or i < 9), Finger(2, "Right", at, i >= 8, visible=i % 3 == 0 or i < 9)], i / 30)
    assert not any(m[0] == "zoom" for m in mouse.log)


def test_hand_that_turns_back_is_not_resting():
    """조금 내렸다 바로 올리는 손은 0.2초 전 자리를 다시 지난다. 멈춘 것으로 보면 스크롤 대신 끌기가 된다."""
    down = slide(140, 0.25, way=(0, 1))
    mouse, _ = play(OPEN + down + slide(600, 0.8, start=down[-1][:2]) + [(500, 160, False)] * 3)
    assert list(wheel(mouse)) == [5] and wheel(mouse)[5] >= 10 and all(len(m) == 2 for m in mouse.log)


def spread(widths, gaps=lambda i, k: 0.1, on=lambda i, k: True):
    """두 손을 붙인 채 사이를 widths로 바꾼다. 확대 칸 수의 합."""
    mouse = Fake()
    p = Pointer(mouse, W)
    for i, w in enumerate([widths[0]] * 8 + list(widths)):
        n = i - 8
        p.update([Finger(k, "Right", np.array([960.0 + s * w / 2, 500.0]), n >= 0 and on(n, k), gap=gaps(n, k) if n >= 0 else 1.0) for k, s in ((1, -1), (2, 1))], i / 30)
    return sum(m[1] for m in mouse.log if m[0] == "zoom")


def test_zoom_works_for_a_user_who_sits_close():
    """가까이 앉으면 손끝을 맞대도 손마디 사이가 화면 폭의 3/4이다(2026-12-30 녹화 7.5초). 비율은 거의 안 변해도 벌린 만큼 커진다."""
    assert spread(np.linspace(1460, 1920, 12)) >= 3
    assert spread(np.linspace(1500, 900, 12)) <= -4


def test_zoom_step_does_not_jump_where_the_measure_changes():
    p = Pointer(Fake(), W)
    at = [p._span(Finger(1, "Right", np.array([0.0, 0.0]), True), Finger(2, "Left", np.array([w, 0.0]), True)) for w in np.linspace(200, 1900, 400)]
    step = np.diff(at)
    assert (step > 0).all() and np.abs(np.diff(step)).max() < 0.01


def test_zoom_goes_on_while_one_hand_looks_ajar():
    """빨리 벌리는 손은 손끝이 번져 잠깐 떨어져 보인다(7.51~7.64초: 간격 0.34, 0.17, 0.31, 0.30)."""
    for hand in (1, 2):
        ajar = lambda i, k: k == hand and 4 <= i < 9
        assert spread(np.linspace(600, 1300, 14), lambda i, k: 0.33 if ajar(i, k) else 0.1, lambda i, k: not ajar(i, k)) == spread(np.linspace(600, 1300, 14))


def test_relaxed_hands_do_not_keep_zooming():
    """손을 풀어 간격이 어중간하게 남아도 확대가 계속되지 않는다."""
    widths = [700] * 6 + [700] * 14 + list(np.linspace(700, 1500, 15))
    assert spread(widths, lambda i, k: 0.1 if i < 6 else 0.4, lambda i, k: i < 6) == 0


def test_title_bar_drags_at_once():
    """제목 줄에는 밀어 볼 것이 없다. 붙이고 바로 움직여도 창이 끌린다."""
    for title in (True, False):
        mouse = Fake()
        p = Pointer(mouse, W, grip=lambda at: title)
        for i, (x, y, on) in enumerate(OPEN + slide(900, 0.5, way=(1, 0)) + [(950, 600, False)] * 2):
            p.update([Finger(1, "Right", np.array([x, y], float), on)], i / 30)
        if title:
            assert mouse.log[0] == (True, 500, 600) and mouse.log[1][0] is False and mouse.log[1][1] > 800 and len(mouse.log) == 2
        else:
            assert wheel(mouse) and all(len(m) == 2 for m in mouse.log)


def test_click_on_a_title_bar_is_still_a_click():
    mouse = Fake()
    p = Pointer(mouse, W, grip=lambda at: True)
    for i, (x, y, on) in enumerate(OPEN + slide(110, 0.25) + [(500, 573, False)] * 2):
        p.update([Finger(1, "Right", np.array([x, y], float), on)], i / 30)
    assert mouse.log == [(True, 500, 600), (False, 500, 600)]


def test_drag_that_starts_slowly_is_a_drag():
    """붙이고 0.1초에 20픽셀쯤으로 서서히 움직이기 시작한 손(2026-12-30 점검 242초)."""
    path = [0, 7, 11, 22, 28, 35, 41, 46, 53, 62, 85, 160, 200, 240, 280]
    mouse, _ = play(OPEN + [(500 + x, 600, True) for x in path] + [(780, 600, False)] * 2)
    assert mouse.log[0][0] is True and mouse.log[0][1:] == (500, 600) and mouse.log[-1][0] is False and mouse.log[-1][1] > 650


def test_one_hand_alone_still_drags_soon():
    """다른 손이 없거나 내려놓았으면 끌기는 0.3초쯤 뒤에 시작한다."""
    for up in (False, True):
        mouse = Fake()
        p, began = Pointer(mouse, W), None
        for i in range(50):
            p.update([Finger(1, "Right", np.array([800.0, 500.0]), i >= 8), Finger(2, "Left", np.array([300.0, 500.0]), False, ready=up)], i / 30)
            began = i if p.mode == "끌기" and began is None else began
        assert (began - 8) / 30 == pytest.approx(0.8 if up else 0.3, abs=0.07)


def bottom(path):
    mouse = Fake()
    p = Pointer(mouse, W, height=H)
    for i, (x, y, on) in enumerate([(900, H - 1, False)] * 8 + path):
        p.update([Finger(1, "Right", np.array([x, y], float), on)], i / 30)
    return mouse.log



def test_long_scroll_that_starts_low_is_still_a_scroll():
    """길게 위로 밀려는 손은 먼저 내려가서 붙인다. 내려오자마자 붙였거나 밀던 것을 이어 미는 것이면 스크롤이다. 바탕화면 보기가 나가면 창이 모두 사라진다."""
    down = [(900, 300 + 78 * i, False) for i in range(1, 11)]
    push = [(900, H - 1 - 40 * i, True) for i in range(1, 12)] + [(900, 640, False)] * 2
    scroll = [(900, 800 - 40 * i, True) for i in range(12)]
    rest = [(900, H - 1, False)]
    for before, home in ((down + rest, False), (down + rest * 14, True), (scroll + down + rest * 14, False), (scroll + down + rest * 40, True)):
        mouse = Fake()
        p = Pointer(mouse, W, height=H)
        n = 6 + len(before)
        for i, (x, y, on) in enumerate([(900, 800, False)] * 6 + before + push):
            if i == n:
                mouse.log.clear()
            p.update([Finger(1, "Right", np.array([x, y], float), on)], i / 30)
        assert (("Super_L", "d") in mouse.log) is home and (wheel(mouse).get(5, 0) > 5) is not home


def test_swipes_from_the_bottom_edge():
    up = [(900, H - 1 - 40 * i, True) for i in range(1, 9)]
    assert bottom(up + [(900, 760, False)]) == [("Super_L", "d")]                                  # 홈
    assert bottom(up + [(900, 760, True)] * 15 + [(900, 760, False)] * 3) == [("Super_L",)]        # 위에서 멈춤: 열린 창 모두
    assert bottom([(900 + 40 * i, H - 1, True) for i in range(1, 12)] + [(1340, H - 1, False)]) == [("Alt_L", "Tab")]
    assert [m[0] for m in bottom([(900, H - 1, True)] * 4 + [(900, H - 1, False)])] == [True, False]        # 그냥 누르기


def test_hand_that_arrives_pinched_or_holds_a_button_does_not_press():
    assert play([(500, 400, True)] * 10)[0].log == []
    assert play([(500, 400, False)] * 5 + [(500, 400, True)] * 5, busy={1})[0].log == []


def test_resting_hand_does_not_take_the_mouse():
    mouse = Fake()
    p = Pointer(mouse, W)
    for i in range(20):
        p.update([Finger(1, "Right", np.array([500.0, 400.0]), i > 10, ready=False)], i / 30)
    assert mouse.log == [] and (mouse.at == 0).all()


def test_real_mouse_wins_for_a_while():
    mouse, p = play([(500, 400, False)] * 8)
    mouse.at = np.array([50.0, 60.0])                       # 사람이 진짜 마우스를 움직였다
    for i in range(20):
        p.update([Finger(1, "Right", np.array([700.0, 400.0]), i % 4 > 1)], 0.3 + i / 30)
    assert (mouse.at == (50, 60)).all() and mouse.log == []
    p.update([Finger(1, "Right", np.array([700.0, 400.0]), False)], 2.0)
    assert (mouse.at == (700, 400)).all()


def test_dragging_past_the_edge_keeps_control():
    steps = [(1800, 400, False)] * 8 + [(1800, 400, True)] * 14 + [(1800 + 30 * i, 400, True) for i in range(1, 12)] + [(1900, 400, False)] * 20
    mouse, p = play(steps + [(1500, 400, False)] * 3)
    assert [m[0] for m in mouse.log] == [True, False] and mouse.at[0] == 1500


def shown(cursor, up=True, gap=1.0):
    """손목이 아래에 있는(up) 손."""
    q = np.zeros((21, 3))
    q[0], q[5], q[9], q[17] = (0, 100 if up else 5, 0), (-30, 0, 0), (0, 0, 0), (40, 0, 0)
    q[:, :2] += np.array(cursor, float) - q[[5, 9], :2].mean(0)         # 가리키는 곳은 손마디다
    return SimpleNamespace(id=1, side="Right", cursor=np.array(cursor, float), points=q, pinching=False, visible=True,
                           right=False, drag=False, pinch_ratio=gap, little=1.0, middle=1.0, near=0.0)


def test_camera_area_covers_whole_screen():
    x0, y0, x1, y1 = AREA
    a, = Fingers((W, H))([shown((x0 * 1280, y0 * 720))], (1280, 720), 0)
    b, = Fingers((W, H))([shown((x1 * 1280, y1 * 720), up=False)], (1280, 720), 0)
    assert np.allclose(a.cursor, 0, atol=1) and np.allclose(b.cursor, (W - 1, H - 1), atol=1)
    assert a.ready and not b.ready


def travel(speed, gaps=None, n=15):
    """손을 옆으로 n장면 움직였을 때 포인터가 손보다 얼마나 갔는지. speed: 1초에 카메라 화면 폭의 몇 배."""
    f, xs = Fingers((W, H)), []
    for i in range(n):
        xs.append(f([shown((400 + 1280 * speed * i / 30, 360), gap=gaps[i] if gaps else 1.0)], (1280, 720), i / 30)[0].cursor[0])
    return (xs[-1] - xs[0]) / ((n - 1) / 30 * speed * W / (AREA[2] - AREA[0]))


def test_slow_hand_moves_pointer_finely_and_fast_hand_directly():
    assert travel(0.03) < 0.4 < 0.75 < travel(0.8)


def test_pointer_nearly_stops_while_fingers_close():
    assert travel(0.045, [0.6 - 0.04 * i for i in range(15)]) < 0.7 * travel(0.045)


@pytest.mark.parametrize("wobble", [[0.35, 0.6], [0.2, 0.32], [0.65, 0.5, 0.4]])
def test_pointer_follows_a_moving_hand_whose_fingers_look_unsteady(wobble):
    """옮기는 손은 모양이 흔들려 보인다. 누르려는 것으로 보고 붙잡으면 포인터가 뻣뻣하다(2026-12-30 사용자)."""
    assert travel(0.4, [wobble[i % len(wobble)] for i in range(15)]) > 0.9 * travel(0.4)


def test_pointer_leaves_the_screen_before_the_hand_leaves_the_camera():
    x0, y0, x1, y1 = AREA
    assert min(x0, y0, 1 - x1, 1 - y1) >= 0.16                              # 손마디에서 손끝까지 카메라 화면의 0.10~0.16(가까이 앉은 사용자의 가운데값)
    assert 0.6 <= x1 - x0 <= 0.7                                            # 손이 편하게 움직이는 폭(카메라 화면의 2/3)보다 좁지도 넓지도 않게
    assert abs((x1 - x0) / (y1 - y0) - 1) < 0.05                            # 동그라미가 찌그러지지 않게


@pytest.mark.parametrize("took", [0.3, 1.5, 4.0])
def test_pointer_reaches_every_edge_however_slowly_the_hand_moves(took):
    x0, y0, x1, y1 = AREA
    for axis, end, edge in ((1, y1, H - 1), (1, y0, 0), (0, x1, W - 1), (0, x0, 0)):
        f, n = Fingers((W, H)), int(took * 30)
        for i in range(n + 25):
            at = np.array([640.0, 340.0])
            at[axis] += (end * (1280, 720)[axis] - at[axis]) * min(i / n, 1)
            p = f([shown(at)], (1280, 720), i / 30)[0].cursor
        assert abs(p[axis] - edge) < 0.02 * (W, H)[axis], (axis, edge, p)


def at_edge(target, took, shake=0.0, rest=10.0):
    """가운데서 화면의 target 자리로 took초에 가서 rest초 동안 멈춘 손. 멈춘 뒤의 포인터 자리들."""
    x0, y0, x1, y1 = AREA
    end = (np.array(target) / (W - 1, H - 1) * (x1 - x0, y1 - y0) + (x0, y0)) * (1280, 720)
    f, rng, out = Fingers((W, H)), np.random.default_rng(5), []
    for i in range(int((took + rest) * 30)):
        k = min(i / (took * 30), 1)
        at = np.array([640.0, 340.0]) + (end - (640, 340)) * k * k * (3 - 2 * k) + rng.normal(0, shake, 2)
        out.append(f([shown(at)], (1280, 720), i / 30)[0].cursor)
    return np.array(out[int(took * 30) + 8:])


@pytest.mark.parametrize("target", [(1840, 540), (1840, 60), (960, 1040), (60, 400)])
def test_pointer_stops_when_the_hand_stops_near_the_edge(target):
    for took in (1.0, 2.0, 3.0):
        still = at_edge(target, took, rest=1.5)
        assert np.linalg.norm(still[30] - still[0]) < 5, took


@pytest.mark.parametrize("target", [(1760, 540), (1840, 540), (960, 1000), (140, 400)])
def test_shaking_hand_does_not_creep_outward_at_the_edge(target):
    """바깥쪽 떨림만 키우면 가만히 있는 손에서도 포인터가 계속 밀려난다."""
    still = at_edge(target, 2.0, shake=0.8)
    assert np.linalg.norm(still[-10:].mean(0) - still[:10].mean(0)) < 15


def test_pointer_does_not_slide_at_the_edge_while_pinching():
    f, at = Fingers((W, H)), np.array([640.0, 0.80 * 720])
    for i in range(60):
        f([shown(at)], (1280, 720), i / 30)
    f.put(1, (900, 700))
    h = shown(at, gap=0.1)
    h.pinching = True
    for i in range(60, 90):
        p = f([h], (1280, 720), i / 30)[0].cursor
    assert np.allclose(p, (900, 700), atol=3)


def test_right_click_once_and_no_left():
    mouse = Fake()
    p = Pointer(mouse, W)
    for i in range(40):
        p.update([Finger(1, "Right", np.array([500.0, 400.0]), False, right=10 < i < 25)], i / 30)
    assert mouse.log == [(True, 3), (False, 3)]


def test_hand_that_ended_the_pen_does_not_press_what_is_below():
    """펜을 쓰는 동안(모두 바쁜 손) 붙인 손은 펜이 끝난 뒤에도 뗐다 다시 붙여야 누르기다."""
    for kind in ("pinching", "right"):
        mouse, fingers = Fake(), lambda on: [Finger(2, "Left", np.array([500.0, 400.0]), on and kind == "pinching", right=on and kind == "right")]
        p = Pointer(mouse, W)
        for i in range(60):
            p.update(fingers(10 <= i < 30), i / 30, {2} if i < 20 else ())
        assert mouse.log == [], kind
        for i in range(60, 90):
            p.update(fingers(70 <= i < 75), i / 30)
        assert [x[0] for x in mouse.log] == [True, False], kind


def test_zoom_uses_keys_where_the_wheel_does_nothing(tmp_path, monkeypatch):
    """Electron으로 만든 프로그램과 터미널은 Ctrl+휠로 커지지 않는다. 그 창이 자판을 받을 수 있을 때만 자판으로 보낸다."""
    from handdesk import desktop, x11
    sent, exe = [], {}
    screen = SimpleNamespace(under=lambda p: 7, activate=lambda w: ok[0], numbers=lambda w, name: [99])
    screen.wants_keys = lambda w: desktop.Screen.wants_keys(screen, w)
    monkeypatch.setattr(x11.os, "readlink", lambda p: exe["at"])
    mouse, ok = desktop.Mouse(screen), [True]
    mouse.where, mouse.key = (lambda: np.zeros(2)), lambda *names, between=(): sent.append((names, tuple(between)))
    (tmp_path / "slack" / "resources").mkdir(parents=True)
    (tmp_path / "slack" / "resources" / "app.asar").write_text("")
    for at, keys in ((tmp_path / "slack" / "slack", True), (tmp_path / "slack" / "slack (deleted)", True), ("/usr/libexec/gnome-terminal-server", True), ("/opt/google/chrome/chrome", False)):
        sent.clear()
        exe["at"], ok[0] = str(at), True
        mouse.zoom(2), mouse.zoom(-1)
        assert sent == ([(("Control_L", "Shift_L", "equal"), ())] * 2 + [(("Control_L", "minus"), ())] if keys else [(("Control_L",), (4, 4)), (("Control_L",), (5,))]), at
        ok[0] = False                                       # 앞으로 가져오지 못한 창에는 자판을 보내지 않는다. 다른 프로그램이 받는다
        sent.clear()
        mouse.zoom(1)
        assert sent == [(("Control_L",), (4,))]


def test_scene_moves_to_desktop_and_back():
    s = Scene(1280, 720)
    s.add("큐브", cube())
    s.items[-1].center, size = np.array([640.0, 360.0]), s.items[-1].size.copy()
    s.resize(W, H, widgets=False)
    assert [i.kind for i in s.items] == ["mesh"] and np.allclose(s.items[0].center, (960, 540))
    s.resize(1280, 720)
    assert [i.kind for i in s.items] == ["clock", "status", "mesh"] and np.allclose(s.items[-1].size, size)


def test_hand_already_pinched_does_not_grab_after_the_screen_changes():
    s = Scene(1280, 720)
    s.add("큐브", cube())
    s.items[-1].center = np.array([640.0, 360.0])
    s.update([Finger(1, "Right", np.array([640.0, 360.0]), True)], {1})        # 버튼을 누른 손
    s.resize(W, H, widgets=False)
    s.update([Finger(1, "Right", np.array([960.0, 540.0]), True)])
    assert not s.grabs


def test_everything_painted_lies_inside_the_reported_boxes():
    img, cover = np.zeros((H, W, 3), np.uint8), np.zeros((H, W), np.uint8)
    p, s = Panel(W, H, dict(x=0.01, y=0.05, scale=0.7)), Scene(1280, 720)
    s.add("큐브", cube())
    s.add("그림", np.full((360, 640, 3), 200, np.uint8))
    s.resize(W, H, widgets=False)
    s.items[0].center, s.items[1].center = np.array([1000.0, 500.0]), np.array([1700.0, 900.0])
    s.items[1].angle = 0.4
    p.toggle()
    boxes = paint(img, cover, p, s, [Finger(1, "Right", np.array([400.0, 700.0]), False)], "안내 글", True, told=("스크린샷을 저장했습니다", "~/그림/" + "가" * 60))
    left = cover.copy()
    for x0, y0, x1, y1 in boxes:
        left[max(int(y0), 0):max(int(y1), 0), max(int(x0), 0):max(int(x1), 0)] = 0
    assert cover.any() and not left.any()


REAL = r'''
import sys, time
import numpy as np
from handdesk.desktop import Desk, Finger
from handdesk.panel import Panel
from handdesk.scene import Scene
d = Desk()
p, s = Panel(*d.size, dict(x=0.01, y=0.02, scale=1.0)), Scene(*d.size)
s.resize(*d.size, widgets=False)
t = 0
def go(x, y, pinch, n=5):
    global t
    for _ in range(n):
        t += 1 / 30
        f = [Finger(1, "Right", np.array([x, y], float), pinch)]
        clicked, busy = p.update(f, t)
        got.extend(clicked)
        for c in clicked:
            p.toggle()
        d.pointer.update(f, t, busy)
        d.show(p, s, f)
        real.extend(d.layer.clicks())
        time.sleep(0.005)
got, real = [], []
go(600, 500, False, 8); go(600, 500, True); go(600, 500, False, 20)         # 아래 창 누르기
x, y, w, h = p.arrow.rect
a = x + w / 2, y + h / 2
go(*a, False, 8); go(*a, True); go(*a, False, 20)                            # 화살표 누르기
assert got == ["fold"] and not p.folded, got
d.mouse.move(a); d.mouse.button(True); d.mouse.button(False)                  # 진짜 마우스로 화살표 누르기
d.screen.x.XSync(d.screen.d, 0); time.sleep(0.1)
real += d.layer.clicks()
assert len(real) == 1 and abs(real[0][0] - a[0]) < 2, real
t += 1; f = Finger(1, "Right", np.array([640.0, 500.0]), False)
for i in range(60):                                                           # 오른쪽 누르기, 밀기, 확대
    t += 1 / 30; f.right, f.pinching = 5 < i < 10, 15 < i < 40
    f.hand = np.array([640.0, 500.0 - 12 * min(max(i - 18, 0), 15)])
    d.pointer.update([f], t)
d.mouse.zoom(2)
t += 5; go(700, 520, False, 40); go(700, 520, True, 16)
d.close()                                                                     # 누른 채 끝내기
print("ok")
'''


@pytest.fixture
def virtual():
    """가상 화면 하나. 그 화면을 쓰는 환경 값."""
    r, w = os.pipe()
    server = subprocess.Popen(["Xvfb", "-displayfd", str(w), "-screen", "0", "1280x720x24", "-nolisten", "tcp"], pass_fds=[w],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.close(w)
    try:
        number = os.read(r, 16).decode().strip()
        yield {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "XDG_SESSION_TYPE", "WAYLAND_DISPLAY")} | {"DISPLAY": f":{number}"}
    finally:
        os.close(r)
        server.kill()
        server.wait()


@pytest.mark.skipif(not (shutil.which("Xvfb") and shutil.which("xev")), reason="Xvfb와 xev가 필요")
def test_clicks_reach_the_program_below_but_not_through_the_panel(virtual):
    env, below = virtual, None
    try:
        below = subprocess.Popen(["stdbuf", "-oL", "xev", "-geometry", "1280x720+0+0", "-event", "button"], env=env, stdout=subprocess.PIPE, text=True)
        time.sleep(0.7)
        out = subprocess.run([sys.executable, "-c", REAL], env=env, capture_output=True, text=True, timeout=60)
        assert out.stdout.strip().endswith("ok"), out.stdout + out.stderr
        time.sleep(0.3)
        below.terminate()
        log = below.communicate(timeout=5)[0]
        seen = [(a, int(x), int(y)) for a, x, y in re.findall(r"(ButtonPress|ButtonRelease) event[^B]*?root:\((\d+),(\d+)\),\n\s+state 0x\w+, button 1,", log)]
        others = re.findall(r"ButtonPress event[^B]*?button (\d)", log)
        zoomed = re.findall(r"ButtonPress event[^B]*?state 0x4, button (\d)", log)
        assert others.count("3") == 1 and 2 <= others.count("5") <= 5 and zoomed == ["4", "4"] == [b for b in others if b == "4"]
        assert seen == [("ButtonPress", 600, 500), ("ButtonRelease", 600, 500), ("ButtonPress", 700, 520), ("ButtonRelease", 700, 520)]
    finally:
        if below:
            below.kill()
            below.wait()


BOTH = r"""
import threading
import numpy as np
from handdesk.desktop import Mouse, Screen, Wheel
mouse, wheel = Mouse(Screen()), Wheel(Mouse(Screen()))          # Desk처럼 연결을 따로 쓴다
mouse.move((600, 500))
back = threading.Thread(target=lambda: [wheel.push(np.array([0, -1.0]), now=True) for _ in range(300)])
back.start()
for _ in range(300):
    mouse.key("Control_L", between=[4])
back.join()
print("ok")
"""


@pytest.mark.skipif(not (shutil.which("Xvfb") and shutil.which("xev")), reason="Xvfb와 xev가 필요")
def test_scrolling_does_not_slip_into_a_zoom(virtual, tmp_path):
    """미끄러지는 스크롤은 뒤에서 따로 나간다. 확대하느라 Ctrl을 누르고 있는 사이에 끼어들면 스크롤이 확대가 된다."""
    with open(tmp_path / "log", "w") as log:                    # 기록이 길어 파이프로 받으면 막힌다
        below = subprocess.Popen(["stdbuf", "-oL", "xev", "-geometry", "1280x720+0+0", "-event", "button"], env=virtual, stdout=log)
        try:
            time.sleep(0.7)
            out = subprocess.run([sys.executable, "-c", BOTH], env=virtual, capture_output=True, text=True, timeout=60)
            assert out.stdout.strip() == "ok", out.stdout + out.stderr
            time.sleep(0.5)
        finally:
            below.kill()
            below.wait()
    seen = re.findall(r"ButtonPress event[^B]*?state (0x\w+), button (\d)", (tmp_path / "log").read_text())
    assert len(seen) == 600 and set(seen) == {("0x4", "4"), ("0x0", "5")}


KEYS = '''
"""펜을 쓰는 동안 원래 창이 없어지거나 가려져도, 펜을 끝낸 뒤 친 자판이 어느 창엔가 간다."""
import ctypes as C, time
import numpy as np
from handdesk.desktop import Desk
from handdesk.panel import Panel
from handdesk.pen import Pen
from handdesk.scene import Scene

desk = Desk()
x, w, h = desk.wires.x, *desk.size
panel, scene = Panel(w, h), Scene(w, h)
scene.items = []
P, L, I, U = C.c_void_p, C.c_ulong, C.c_int, C.c_uint
d = P(x.XOpenDisplay(None))
T = C.CDLL("libXtst.so.6")
T.XTestFakeKeyEvent.argtypes, T.XTestFakeMotionEvent.argtypes = [P, U, I, L], [P, I, I, I, L]
x.XCreateSimpleWindow.argtypes, x.XCreateSimpleWindow.restype = [P, L, I, I, U, U, U, L, L], L
x.XSelectInput.argtypes, x.XCheckTypedWindowEvent.argtypes, x.XUnmapWindow.argtypes = [P, L, C.c_long], [P, L, I, P], [P, L]
x.XMapWindow.argtypes = x.XDestroyWindow.argtypes = [P, L]
x.XKeysymToKeycode.argtypes, x.XKeysymToKeycode.restype = [P, L], C.c_ubyte

def window(*box):
    at = x.XCreateSimpleWindow(d, desk.screen.root, *box, 0, 0, 0xFFFFFF)
    x.XSelectInput(d, at, 1)
    x.XMapWindow(d, at)
    x.XSync(d, 0)
    return at

def typed(at):
    n, e = 0, (C.c_long * 24)()
    while x.XCheckTypedWindowEvent(d, at, 2, e):
        n += 1
    return n

below = window(0, 0, w, h)                      # 마우스가 있는 창
T.XTestFakeMotionEvent(d, -1, 900, 600, 0)
for case, right in (("그대로", "own"), ("닫힘", "below"), ("최소화", "below"), ("처음부터 마우스 밑", "below"), ("처음부터 없음", "below"), ("다른 창이 가져감", "other")):
    own, other = window(50, 50, 200, 150), window(300, 50, 200, 150)
    x.XSetInputFocus(d, {"처음부터 마우스 밑": 1, "처음부터 없음": 0}.get(case, own), 0, 0)
    x.XSync(d, 0)
    pen = Pen((w, h))
    desk.show(panel, scene, [], "")
    pen.freeze(desk.shot(scene))
    desk.draw(pen)
    desk.show(panel, scene, [], "")
    if case == "닫힘":
        x.XDestroyWindow(d, own)
    if case == "최소화":
        x.XUnmapWindow(d, own)
    if case == "다른 창이 가져감":
        x.XSetInputFocus(d, other, 0, 0)
    x.XSync(d, 0)
    desk.draw(None)
    desk.show(panel, scene, [], "")
    code = x.XKeysymToKeycode(d, 0x61)
    T.XTestFakeKeyEvent(d, code, 1, 0)
    T.XTestFakeKeyEvent(d, code, 0, 0)
    x.XSync(d, 0)
    time.sleep(0.05)
    got = dict(own=typed(own) if case != "닫힘" else 0, below=typed(below), other=typed(other))
    print(case, got, "맞음" if got == dict(own=0, below=0, other=0) | {right: 1} else "틀림")
    if case != "닫힘":
        x.XDestroyWindow(d, own)
    x.XDestroyWindow(d, other)
desk.close()
'''


@pytest.mark.skipif(not shutil.which("Xvfb"), reason="Xvfb가 필요")
def test_keyboard_comes_back_after_the_pen(virtual):
    out = subprocess.run([sys.executable, "-c", KEYS], env=virtual, capture_output=True, text=True, timeout=60)
    assert out.stdout.count("맞음") == 6 and "틀림" not in out.stdout, out.stdout + out.stderr


# ---- 화면을 덮는 창 ----

class Sheet(Overlay):
    """X 없이 보낸 조각들을 모아 보는 창."""

    def __init__(self, w, h):
        quiet = lambda *_: 0
        self.s, self.win, self.solid = SimpleNamespace(d=0, x=SimpleNamespace(XRaiseWindow=quiet, XFlush=quiet)), 0, False
        self.img, self.cover = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8)
        self._shown, self._old, self._n, self.under, self._fresh = {}, [], 0, None, None
        self.seen, self.catching = np.zeros((h, w, 4), np.uint8), None

    def catch(self, boxes):
        self.catching = boxes

    def _put(self, x, y, part):
        self.seen[y:y + part.shape[0], x:x + part.shape[1]] = part


def test_frozen_screen_and_buttons_share_one_window():
    """바뀐 상자만 보내도 늘 처음부터 다시 그린 것과 같다. 깔았다가 걷어도 자국이 남지 않는다."""
    rng, sheet, w, h = np.random.default_rng(3), Sheet(320, 180), 320, 180
    under = rng.integers(0, 256, (h, w, 3), np.uint8)
    def spot():
        x, y = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 30))
        return x, y, x + int(rng.integers(5, 40)), y + int(rng.integers(5, 30))
    for step in range(60):
        frozen = 15 <= step < 45
        if frozen:
            box = spot()
            under[box[1]:box[3], box[0]:box[2]] = rng.integers(0, 256, 3, np.uint8)
            sheet.lay(under, box)
        elif step == 45:
            sheet.lay(None)
        assert step < 15 or bool(sheet.catching) == frozen          # 덮는 동안은 화면 전체에서 마우스를 받는다
        sheet.begin()
        boxes = [spot() for _ in range(3)]
        for x0, y0, x1, y1 in boxes:
            sheet.img[y0:y1, x0:x1], sheet.cover[y0:y1, x0:x1] = rng.integers(0, 256, 3, np.uint8), int(rng.integers(1, 256))
        sheet.show(boxes)
        assert np.array_equal(sheet.seen, sheet._mix((0, 0, w, h)))
        assert (sheet.seen[..., 3] == 255).all() == frozen          # 뒤의 화면이 비치지 않는다
