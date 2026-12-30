from types import SimpleNamespace as NS

import numpy as np

from handdesk.filters import OneEuro
from handdesk.mesh import cube
from handdesk.recorder import Recorder
from handdesk.scene import Scene
from handdesk.source import VideoFile
from handdesk.tracker import Detection, HandTracks

W, H = 1280, 720


def hand(i, xy, pinch):
    return NS(id=i, cursor=np.array(xy, float), pinching=pinch)


def det(x, y, tip_gap, side="Right"):
    p = np.zeros((21, 3))
    p[:, :2] = (x, y)
    p[9, 1] -= 100          # 손 크기 100픽셀
    p[4, :2] = (x, y - 120)
    p[8, :2] = (x + tip_gap, y - 120)
    return Detection(side, .9, p, np.zeros((21, 3)))


def scene():
    s = Scene(W, H)
    s.add("큐브", cube())
    return s, s.items[-1]


def test_drag_and_release():
    s, c = scene()
    s.update([hand(1, (640, 360), False)])
    s.update([hand(1, (650, 370), True)])
    assert np.allclose(c.center, (640, 360))      # 집는 순간 튀지 않는다
    s.update([hand(1, (750, 470), True)])
    assert np.allclose(c.center, (740, 460))
    s.update([hand(1, (750, 470), False)])
    s.update([hand(1, (100, 100), False)])
    assert np.allclose(c.center, (740, 460))


def test_pinch_started_outside_does_not_grab():
    s, _ = scene()
    s.update([hand(1, (640, 690), True)])
    s.update([hand(1, (640, 360), True)])
    assert not s.grabs


def test_two_hands_scale_rotate_then_one_hand_keeps_position():
    s, c = scene()
    s.update([hand(1, (600, 360), True), hand(2, (680, 360), True)])
    s.update([hand(1, (600, 360), True), hand(2, (680, 360), True)])
    s.update([hand(1, (560, 360), True), hand(2, (720, 360), True)])
    assert np.isclose(c.scale, 2) and np.allclose(c.center, (640, 360))
    s.update([hand(1, (640, 280), True), hand(2, (640, 440), True)])
    assert np.isclose(c.angle, np.pi / 2)
    before = c.center.copy()
    s.update([hand(1, (640, 280), True), hand(2, (640, 440), False)])
    assert np.allclose(c.center, before) and np.isclose(c.scale, 2)


def test_lost_hand_releases():
    s, _ = scene()
    s.update([hand(1, (640, 360), True)])
    assert s.grabs
    s.update([])
    assert not s.grabs


def test_pinch_hysteresis_and_short_dropout():
    tr = HandTracks()
    assert not tr.update([det(300, 400, 25)], 0, W)[0].pinching       # 가까워도 닿지 않았으면 누르기가 아니다
    tr.update([det(300, 400, 12)], .03, W)
    h = tr.update([det(300, 400, 12)], .06, W)[0]
    assert h.pinching
    tr.update([det(300, 400, 25)], .09, W)
    assert h.pinching                              # 경계에서 깜박이지 않는다
    assert tr.update([], .15, W)[0].pinching        # 잠깐 놓쳐도 유지
    assert tr.update([det(320, 400, 25)], .2, W)[0].id == h.id
    tr.update([det(320, 400, 60)], .23, W)
    assert not h.pinching
    assert tr.update([], 1.0, W) == []


def test_one_hand_seen_twice_is_one_hand():
    """모델이 한 손을 두 번 잡거나 번호를 바꾸면 한 손에 포인터가 둘이 됐다(2026-12-30 녹화에서 10분에 65번)."""
    tr, seen = HandTracks(), set()
    for i in range(30):
        two = [det(300, 400, 60)] + ([det(330, 410, 50, "Left")] if i % 3 == 1 else [])
        hands = tr.update(two[::-1] if i % 2 else two, i / 30, W)
        assert len(hands) == 1
        seen.add(hands[0].id)
    assert len(seen) == 1


def whole(x, y, size, side="Right"):
    """손가락 다섯을 편 손. (x, y)는 손목."""
    p = np.zeros((21, 3))
    for k, way in enumerate((-0.9, -0.35, -0.1, 0.15, 0.4)):
        p[1 + 4 * k:5 + 4 * k, :2] = [np.array([np.sin(way), -np.cos(way)]) * r for r in ((0.4, 0.7, 0.95, 1.2) if k == 0 else (0.95, 1.4, 1.7, 1.9))]
    p[:, :2] = p[:, :2] * size + (x, y)
    return Detection(side, .9, p, np.zeros((21, 3)))


def test_small_hand_seen_on_the_fingers_is_not_a_hand():
    """큰 손의 손가락 끝을 작은 손으로 한 번 더 본다(2026-12-30 녹화 103, 118, 129초). 손마디끼리는 멀어서 TWIN으로는 못 거른다. 뒤에 있는 진짜 작은 손은 남긴다(9.7초)."""
    big = whole(600, 500, 200)
    ghost = whole(*big.points[10, :2], 200, "Left")
    ghost.points[:, :2] = big.points[10, :2] + (ghost.points[:, :2] - big.points[10, :2]) * (0.1, 0.25)
    tr = HandTracks()
    for i in range(12):
        hands = tr.update([ghost, big] if i % 4 else [big], i / 30, W)
        assert len(hands) == 1 and hands[0].raw is big
    for i in range(12, 20):
        hands = tr.update([big, whole(500, 200, 70, "Left")], i / 30, W)
    assert len(hands) == 2


def test_two_hands_with_touching_tips_stay_two():
    tr = HandTracks()
    for i in range(10):
        hands = tr.update([det(300, 400, 12), det(430, 400, 12, "Left")], i / 30, W)
    assert len(hands) == 2 and all(h.visible and h.pinching for h in hands)


def test_lost_hand_is_dropped_when_another_takes_its_place_unless_it_was_holding():
    for gap, left in ((60, 1), (12, 2)):
        tr = HandTracks()
        for i in range(6):
            tr.update([det(300, 400, gap), det(700, 400, 60, "Left")], i / 30, W)
        tr.hands[0].raw.points[:, 0] += 390          # 놓친 손이 다른 손 바로 뒤에 있었다
        assert len(tr.update([det(700, 400, 60, "Left")], 0.2, W)) == left


def test_one_odd_frame_neither_presses_nor_lets_go():
    tr, got = HandTracks(), []
    for i, gap in enumerate([60, 12, 60, 60, 12, 12, 12, 30, 12, 12, 30, 30, 60]):
        got.append(tr.update([det(300, 400, gap)], i / 30, W)[0].pinching)
    assert got == [False] * 5 + [True] * 6 + [False] * 2


def shape(index, middle, ring, thumb):
    """손 모양. 손가락마다 편 정도(1 폄, 0 접음), thumb: 엄지 끝을 붙일 손가락의 번호나 None."""
    p = np.zeros((21, 3))
    for n, (tip, bend) in enumerate([(8, index), (12, middle), (16, ring), (20, ring)]):
        x = -30 + 25 * n
        p[tip - 3], p[tip - 2] = (x, -100, 0), (x, -145, 0)
        p[tip] = p[tip - 2] + ((0, -45, 0) if bend else (0, 40, -20))
    p[4] = p[thumb] + (3, 3, 0) if thumb else (-90, -60, 0)
    p += (640, 400, 0)
    return Detection("Right", .9, p, p * .09 / 100)


def gaps(seq, dt=1 / 24, lay=0, move=0):
    """간격이 seq대로 변하는 손(손바닥 100픽셀). lay: 손끝을 이만큼 아래로 늘어뜨린다."""
    tr, out = HandTracks(), []
    for i, g in enumerate(seq):
        d = det(300 + move * i, 400, g)
        d.points[[4, 8, 12], 1] += lay
        h = tr.update([d], i * dt, W)[0]
        out.append((h.pinching, h.cursor.copy()))
    return out


def test_quick_tap_counts_even_when_the_tips_look_apart():
    # 실제 녹화에서 닿은 손끝의 간격은 0.25까지 나온다. 초당 24장이면 짧은 누름은 한두 장면뿐이다
    assert [p for p, _ in gaps([100, 100, 70, 40, 22, 45, 80, 100])] == [False] * 4 + [True] + [True, False, False]
    assert not any(p for p, _ in gaps([38, 36, 33, 30, 27, 25, 23, 22, 21, 22, 23]))       # 천천히 가까워지기만 한 손


def test_wide_open_hand_that_snaps_shut_counts_even_when_the_tips_look_apart():
    """카메라에 가까운 손은 손끝을 붙여도 간격이 0.3 가까이 나온다. 크게 벌렸다 단숨에 모은 것만 받는다(2026-12-30 점검 104.5초: 0.83 0.78 0.27 0.71)."""
    assert any(p for p, _ in gaps([88, 87, 86, 83, 60, 27, 28, 71, 90]))
    assert not any(p for p, _ in gaps([60, 60, 60, 50, 40, 28, 28, 45, 60]))                # 조금 벌렸다 모은 것은 더 가까워야 한다


def test_slow_touch_is_accepted_when_held():
    seen = [p for p, _ in gaps(list(range(60, 18, -2)) + [18] * 6)]     # 1초 가까이 걸려 모은 손
    assert not any(seen[:20]) and seen[-1]


def test_hand_dropping_down_is_not_a_press():
    assert not any(p for p, _ in gaps([100, 100, 70, 40, 22, 21, 22], lay=190))


def test_contact_that_looks_wide_is_kept_while_dragging():
    assert all(p for p, _ in gaps([100, 70, 40, 23, 26, 28, 31, 27, 29, 26], move=8)[3:])


def test_pointer_stays_where_it_pointed_while_the_fingers_close():
    p = gaps([100] * 6 + [80, 60, 40, 20, 10, 10, 10])
    before, pressed = p[5][1], next(c for on, c in p if on)
    assert np.linalg.norm(pressed - before) < 8         # 가운데가 45픽셀 밀리는 손이다
    assert np.linalg.norm(gaps([100] * 6)[-1][1] - (350, 280)) < 1


def test_little_finger_and_thumb_is_the_right_click():
    def last(*s):
        tr = HandTracks()
        for i in range(8):
            h = tr.update([shape(*s)], i / 30, W)[0]
        return h.pinching, h.right
    assert last(1, 1, 1, None) == (False, False)            # 편 손
    assert last(1, 1, 1, 20) == last(1, 1, 0, 20) == (False, True)
    assert last(1, 1, 1, 12) == (False, False)              # 중지는 이제 쓰지 않는다
    assert last(0, 1, 1, 8) == (True, False)
    assert last(0, 0, 0, 8)[1] is False                     # 손가락을 모두 모은 채 엄지와 검지를 붙인 손


def curled(index, little):
    """엄지에서 검지 끝과 새끼 끝까지의 간격이 주어진 손(손바닥 100픽셀). 중지는 멀리 있다."""
    d = shape(1, 1, 1, None)
    p = d.points
    p[8, :2], p[20, :2] = p[4, :2] + (0, -100 * index), p[4, :2] + (100 * little, 0)
    d.world[:] = p * .09 / 100
    return d


def test_right_click_with_the_index_finger_not_far_away():
    """멀리 앉아 손을 오므린 사람은 새끼를 붙일 때 검지도 엄지에서 0.3~0.5밖에 안 떨어진다(2026-12-30 점검에서 17번을 놓침)."""
    def seen(steps):
        tr, out = HandTracks(), []
        for i, s in enumerate(steps):
            h = tr.update([curled(*s)], i / 30, W)[0]
            out.append((h.pinching, h.right))
        return out
    away = [(0.7, 0.9)] * 8
    assert seen(away + [(0.42, 0.1)] * 5)[-1] == (False, True)
    assert not any(r for _, r in seen(away + [(0.25, 0.1)] * 8))            # 검지도 붙다시피 한 손은 가를 수 없다
    assert not any(r for _, r in seen([(0.42, 0.25)] * 30))                 # 가만히 오므리고 있는 손
    assert not any(r for _, r in seen(away + [(0.45, 0.6), (0.15, 0.5), (0.1, 0.45), (0.1, 0.4)]))        # 왼쪽 누르기


def middled(index, middle, ring=1.0, little=1.4, x=640):
    """엄지에서 네 손가락 끝까지의 간격이 주어진 손(손바닥 100픽셀)."""
    d = shape(1, 1, 1, None)
    p = d.points
    for tip, way in ((8, (0, -index)), (12, (middle, 0)), (16, (-ring, 0)), (20, (0, little))):
        p[tip, :2] = p[4, :2] + 100 * np.array(way)
    d.world[:] = p * .09 / 100
    p[:, 0] += x - 640
    return d


def test_middle_finger_and_thumb_is_the_drag():
    """숫자는 2026-12-30 녹화의 진짜 손에서 잰 것과 비슷하게 둔다."""
    def seen(steps, move=0):
        tr, out = HandTracks(), []
        for i, s in enumerate(steps):
            h = tr.update([middled(*s, x=200 + move * i)], i / 30, W)[0]
            out.append((h.pinching, h.right, h.drag))
        return out
    away, drag = [(0.8, 0.8)] * 8, (False, False, True)
    assert seen(away + [(0.7, 0.45), (0.6, 0.12), (0.6, 0.12)])[-1] == drag
    assert seen(away + [(0.7, 0.45), (0.6, 0.28), (0.6, 0.28)])[-1] == drag                          # 손끝을 붙여도 0.3 가까이 나온다
    slow = away + [(0.7, 0.8 - 0.04 * i) for i in range(1, 17)] + [(0.7, 0.14)] * 6
    assert seen(slow)[-1] == drag and not any(d for *_, d in seen(slow[:18]))                        # 끌려고 조심스럽게 붙이는 손
    held = away + [(0.6, 0.12)] * 4 + [(0.6, 0.25)] * 4
    assert seen(held)[-1] == drag and not seen(held + [(0.8, 0.8)] * 2)[-1][2]
    assert all(d for *_, d in seen(held + [(0.21, 0.42)] * 5 + [(0.22, 0.66)] * 3 + [(0.6, 0.2)] * 2)[len(held):])       # 끄는 도중 검지와 중지가 뒤바뀌어 보여도 놓지 않는다
    assert seen(away + [(0.24, 0.45), (0.12, 0.26)] + [(0.13, 0.20)] * 3)[-1] == drag                # 검지가 중지 뒤에 겹쳐 함께 가까워 보인다
    assert seen(away + [(0.45, 0.8), (0.12, 0.7)] + [(0.1, 0.7)] * 6 + [(0.2, 0.25)] * 4)[-1] == (True, False, False)       # 검지로 붙인 지 오래면 바꾸지 않는다


def test_middle_finger_drag_is_not_dropped_on_the_way():
    """옮기는 동안에는 붙인 채로도 중지가 0.38까지 벌어져 보인다(2026-12-30 점검에서 17번 가운데 8번을 도중에 놓쳤다)."""
    def drags(steps, move):
        tr, x, out = HandTracks(), 200, []
        for i, s in enumerate(steps):
            x += move * (i >= 12)
            out.append(tr.update([middled(*s, x=x)], i / 30, W)[0].drag)
        return out[12:]
    held = [(0.8, 0.8)] * 8 + [(0.6, 0.12)] * 4
    assert all(drags(held + [(0.95, 0.3)] * 4 + [(1.0, 0.35)] * 26, 12))                      # 간격으로는 0.39
    assert not drags(held + [(0.95, 0.3)] * 4 + [(1.0, 0.6)] * 4, 12)[-1]                            # 옮기면서 떼기
    assert not drags(held + [(0.6, 0.2)] * 4 + [(0.7, 0.5)] * 2, 0)[-1]                              # 멈춰서 떼면 바로 놓는다
    still = drags(held + [(0.7, 0.35)] * 12, 0)
    assert still[4] and not still[-1]                                                                # 조금만 벌린 채 멈춘 손도 놓은 것이다


def test_time_ajar_is_not_carried_over_to_the_next_drag():
    tr, out = HandTracks(), []
    for i, s in enumerate([(0.8, 0.8)] * 8 + [(0.6, 0.12)] * 4 + [(0.7, 0.3), (0.8, 0.6), (0.8, 0.8), (0.8, 0.8), (0.8, 0.8), (0.6, 0.12), (0.6, 0.12), (0.7, 0.3), (0.7, 0.3), (0.6, 0.12)]):
        out.append(tr.update([middled(*s)], i / 30, W)[0].drag)
    assert not out[14] and all(out[-4:])


def test_closing_or_moving_hand_is_not_a_middle_finger_drag():
    def drags(steps, move=0):
        tr = HandTracks()
        return any([tr.update([middled(*s, x=200 + move * i)], i / 30, W)[0].drag for i, s in enumerate(steps)])
    away = [(0.8, 0.8)] * 8
    assert not drags(away + [(0.6, 0.6, 0.7, 0.9)] + [(0.12, 0.1, 0.4, 0.6)] * 8)                    # 손가락을 모두 오므린 손
    assert not drags(away + [(0.29, 0.16, 0.69, 0.90)] * 8)                                          # 스크롤하려고 검지와 중지를 함께 모은 손
    assert not drags(away + [(0.8, 0.12, 1.0, 0.1)] * 8)                                             # 새끼도 붙은 손
    assert not drags(away + [(0.8, 0.12, 0.7, 1.0)] * 8, move=25)                                    # 빨리 움직이는 손은 검지와 중지가 뒤바뀌어 보인다
    assert drags(away + [(0.6, 0.12, 1.1, 1.4)] * 8, move=25)                                        # 붙이면서 바로 옮기는 손


def test_ids_stay_when_order_and_label_flip():
    tr = HandTracks()
    a, b = tr.update([det(300, 400, 90, "Left"), det(900, 400, 90, "Right")], 0, W)
    tr.update([det(890, 400, 90, "Left"), det(310, 400, 90, "Left")], .03, W)
    assert a.raw.points[0, 0] == 310 and b.raw.points[0, 0] == 890


def test_filter_reduces_jitter_and_follows_fast_motion():
    rng = np.random.default_rng(0)
    f, out = OneEuro(), []
    noise = rng.normal(0, .002, (120, 1, 2))
    for i in range(120):
        out.append(f(.5 + noise[i], i / 30))
    assert np.std(out[30:]) < .6 * np.std(noise[30:])
    f = OneEuro()
    for i in range(16):
        y = f(np.full((1, 2), i / 15), i / 30)     # 0.5초에 화면을 가로지름
    assert abs(y[0, 0] - 1) < .05


def test_recording_round_trip(tmp_path):
    r = Recorder(tmp_path, (320, 240), 30, True)
    tr = HandTracks()
    for k, t in enumerate([5.0, 5.05, 5.2]):
        r.write(np.full((240, 320, 3), k * 40, np.uint8), t, tr.update([det(100, 200, 20)], t, 320))
    r.close()
    v = VideoFile(r.dir)
    got = [v.read()[1] for _ in range(3)]
    assert np.allclose(got, [0, .05, .2]) and v.read() is None
