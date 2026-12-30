"""펜: 멈춘 화면에 붙이면 그리고 떼면 끝난다. 반듯하게 다듬기, 지우개, 되돌리기, 색 표, 스크린샷 범위 고르기."""
from types import SimpleNamespace

import numpy as np
import pytest

from handdesk.crop import Crop
from handdesk.desktop import Finger, Fingers
from handdesk.panel import Panel
from handdesk.pen import HUES, MOUSE, RED, Pen, bgr, shape, smooth, table

SIZE, DT = (1920, 1080), 1 / 28
u = np.linspace(0, 2 * np.pi, 50)
RING = np.stack([900 + 200 * np.cos(u), 500 + 200 * np.sin(u)], 1)


class Hand:
    """펜을 쥔 손. shake: 떨림(화소)"""

    def __init__(self, pen, shake=0.0):
        self.pen, self.t, self.shake, self.rng = pen, 0.0, shake, np.random.default_rng(0)

    def at(self, p, down=True, right=False, gap=None, busy=(), visible=True, **more):
        self.t += DT
        q = np.array(p, float) + self.rng.normal(0, self.shake, 2)
        self.pen.update([Finger(1, "Right", q, down, right=right, visible=visible, gap=(0.06 if down else 0.9) if gap is None else gap, **more)], self.t, busy)

    def draw(self, path, hold=0, right=False):
        self.at(path[0], False)
        for p in path:
            self.at(p, not right, right)
        for _ in range(hold):
            self.at(path[-1], not right, right)
        for _ in range(5):
            self.at(path[-1], False)


@pytest.fixture
def pen():
    p = Pen(SIZE)
    p.freeze(np.full((1080, 1920, 3), 90, np.uint8))
    p.past.clear()
    return p


def line(a, b, n=20):
    return np.linspace(a, b, n)


def test_pinch_draws_and_opening_ends(pen):
    h = Hand(pen)
    h.draw(line((300, 300), (900, 300)))
    h.draw(line((300, 500), (900, 500)))
    assert len(pen.strokes) == 2 and not pen.live
    p = pen.strokes[0].points
    assert np.allclose(p[0, :2], (300, 300), atol=1) and np.allclose(p[-1, :2], (900, 300), atol=1)


def test_already_pinched_or_busy_hand_does_not_draw(pen):
    h = Hand(pen)
    for x in range(300, 600, 30):                       # 붙인 채 나타난 손
        h.at((x, 300))
    h.at((600, 300), False)
    for x in range(300, 600, 30):                       # 버튼을 누르고 있는 손
        h.at((x, 300), busy={1})
    h.at((600, 300), False)
    for x in range(300, 600, 30):                       # 내려놓은 손
        h.at((x, 300), ready=False)
    assert pen.empty


def test_short_dropout_keeps_one_stroke(pen):
    h = Hand(pen)
    path = line((300, 300), (900, 300), 30)
    h.at(path[0], False)
    for i, p in enumerate(path):
        h.at(p, down=i not in (12, 13), visible=i not in (20, 21, 22))
    for _ in range(5):
        h.at(path[-1], False)
    assert len(pen.strokes) == 1


def test_jump_to_other_hand_cuts_the_stroke(pen):
    h = Hand(pen)
    h.at((300, 300), False)
    for p in line((300, 300), (500, 300)):
        h.at(p)
    for p in line((1500, 300), (1600, 300)):            # 다른 손의 자리로 튐
        h.at(p)
    h.at((1600, 300), False)
    assert len(pen.strokes) == 1 and pen.strokes[0].points[:, 0].max() < 520


def test_tail_while_opening_is_dropped(pen):
    h = Hand(pen)
    h.at((300, 300), False)
    for p in line((300, 300), (900, 300)):
        h.at(p)
    h.at((905, 330), gap=0.2)                           # 떼는 동안 손이 흔들린다
    h.at((910, 370), gap=0.24)
    for _ in range(5):
        h.at((915, 420), False)
    assert pen.strokes[0].points[:, 1].max() < 312


def test_tap_makes_a_dot_and_blink_does_not(pen):
    h = Hand(pen)
    h.at((400, 400), False)
    h.at((400, 400))
    for _ in range(6):
        h.at((400, 400), False)
    assert pen.empty                                    # 한 장면만 붙은 것
    for _ in range(4):
        h.at((400, 400))
    for _ in range(6):
        h.at((400, 400), False)
    assert len(pen.strokes) == 1 and len(pen.strokes[0].points) == 1


def test_smoothing_reduces_shake_and_keeps_ends(pen):
    rng = np.random.default_rng(1)
    raw = np.c_[line((300, 300), (900, 300), 60) + rng.normal(0, 3, (60, 2)), np.full(60, 4)]
    out = smooth(raw, 1.0, 0.012 * 1920)
    assert np.allclose(out[[0, -1], :2], raw[[0, -1], :2], atol=.01)
    assert np.abs(out[:, 1] - 300)[30:-30].mean() < 0.6 * np.abs(raw[:, 1] - 300).mean()


@pytest.mark.parametrize("path, corners", [
    (line((300, 300), (900, 320), 40), 2), (RING, 73),
    (np.concatenate([line(a, b, 12) for a, b in (((300, 300), (700, 310)), ((700, 310), (690, 600)), ((690, 600), (305, 595)), ((305, 595), (302, 304)))]), 5),
    (np.concatenate([line(a, b, 14) for a, b in (((300, 700), (500, 300)), ((500, 300), (700, 700)), ((700, 700), (305, 702)))]), 4)])
def test_holding_still_tidies_the_shape(pen, path, corners):
    noisy = path + np.random.default_rng(2).normal(0, 2, path.shape)
    ring = shape(noisy)
    assert len(ring) == corners
    Hand(pen, 1.0).draw(path, hold=25)
    ideal = Pen(SIZE)
    Hand(ideal).draw(path)
    assert len(pen.strokes) == 1
    p = pen.strokes[0].points[:, :2]
    far = np.linalg.norm(p[:, None] - path[None], axis=-1).min(1)
    assert far.max() < 30                               # 그린 자리에 그대로 있다


def test_writing_is_not_turned_into_a_shape(pen):
    x = np.linspace(0, 1, 60)
    assert shape(np.stack([300 + 600 * x, 500 + 80 * np.sin(20 * x)], 1)) is None
    assert shape(np.stack([300 + 200 * x, 500 + 200 * x ** 3], 1)) is None      # 굽은 획
    assert shape(np.concatenate([RING, RING])) is None                          # 여러 바퀴


def test_eraser_takes_only_what_it_touches(pen):
    h = Hand(pen)
    h.draw(line((300, 300), (900, 300)))
    pen.refresh()
    full = pen.picture.copy()
    pen.act("pen:rub")
    h.draw(line((600, 200), (600, 400)))
    pen.refresh()
    row = np.abs(pen.picture[300, 300:900].astype(int) - 90).max(1) > 20
    gap = np.flatnonzero(~row[20:-20])
    assert len(pen.strokes) == 1 and 45 < len(gap) < 80 and abs(gap.mean() + 320 - 600) < 6      # 지우개 지름(61화소)만큼만 끊긴다
    now, pen.dirty = pen.picture.copy(), (0, 0, *SIZE)
    pen.refresh()
    assert np.array_equal(now, pen.picture)                      # 지운 자리만 다시 칠해도 같다
    pen.undo()                                                   # 한 번 문지른 것은 한 번에 돌아온다
    pen.refresh()
    assert np.array_equal(full, pen.picture)
    h.draw(line((250, 300), (950, 300)))                         # 따라 문지르면 남는 부스러기가 없다
    assert pen.empty


def test_stroke_eraser_takes_the_touched_piece(pen):
    h = Hand(pen)
    h.draw(line((300, 300), (900, 300)))
    pen.act("pen:rub")
    h.draw(line((600, 200), (600, 400)))
    pen.act("pen:whole")
    h.draw(line((400, 250), (400, 350)))
    pen.refresh()
    row = np.abs(pen.picture[300].astype(int) - 90).max(1) > 20
    assert not row[:600].any() and row[660:880].all()            # 앞서 가운데를 지워 나뉘었으면 닿은 쪽만


def test_eraser_sizes_tools_and_jump(pen):
    h = Hand(pen)
    names = lambda: {k: n for k, n, _ in pen.buttons()}
    assert names()["pen:size"] == "굵기 보통" and {"pen:draw", "pen:rub", "pen:whole"} <= set(names())
    pen.act("pen:rub")
    pen.act("pen:size")
    assert names()["pen:size"] == "크기 굵게" and pen.thick == "보통"       # 지우개 크기와 펜 굵기는 따로
    f = Finger(1, "Right", np.zeros(2), False)
    assert pen.rings([f])[1] == pytest.approx(0.035 * 1920)
    pen.act("pen:rub")
    assert pen.tool == "draw" and pen.rings([f]) == {}
    h.draw(line((600, 300), (600, 800)))
    pen.act("pen:rub")
    h.draw([(200, 500), (200, 500), (1200, 500), (1200, 500)])   # 추적이 튄 것이지 사이를 문지른 것이 아니다
    assert len(pen.strokes) == 1 and pen.strokes[0].mask.any(1)[4:-4].all()


def test_eraser_undo_and_clear(pen):
    h = Hand(pen)
    for y in (300, 400, 700):
        h.draw(line((300, y), (900, y)))
    pen.act("pen:whole")
    h.draw(line((500, 250), (500, 450)), right=True)    # 엄지와 새끼로 두 줄을 문지름
    assert [int(s.points[0, 1]) for s in pen.strokes] == [700]
    pen.undo()                                          # 한 번 문지른 것은 한 번에 돌아온다
    assert len(pen.strokes) == 3
    h.draw(line((500, 650), (500, 750)))                # 지우개를 고르면 엄지와 검지로도 지운다
    assert len(pen.strokes) == 2
    pen.clear()
    assert pen.empty
    pen.undo()
    pen.undo()
    assert len(pen.strokes) == 3


def test_picture_matches_the_strokes_after_every_change(pen):
    """바뀐 곳만 다시 칠해도 처음부터 모두 칠한 것과 같아야 한다."""
    h = Hand(pen, 1.0)
    for y in (300, 330, 360):
        pen.act(f"pen:pick:{y // 30}")
        h.at((300, y), False)
        for p in line((300, y), (900, y + 60)):
            h.at(p)
            pen.refresh()
        for _ in range(5):
            h.at((900, y + 60), False)
            pen.refresh()
    h.draw(line((500, 280), (500, 320)), right=True)
    pen.refresh()
    now = pen.picture.copy()
    pen.dirty = (0, 0, *SIZE)
    pen.refresh()
    assert np.array_equal(now, pen.picture) and len(np.unique(now.reshape(-1, 3), axis=0)) > 3


def test_ink_only_where_drawn_and_background_stays(pen):
    Hand(pen).draw(line((300, 300), (900, 300)))
    pen.refresh()
    assert np.allclose(pen.view[300, 600], bgr(RED), atol=2) and (pen.view[400] == 90).all()
    pen.clear()
    pen.refresh()
    assert (pen.view == 90).all()


def test_new_screen_starts_clean_but_undo_brings_it_back(pen):
    Hand(pen).draw(line((300, 300), (900, 300)))
    pen.freeze(np.full((1080, 1920, 3), 200, np.uint8))
    pen.refresh()
    assert pen.empty and (pen.view == 200).all()
    pen.undo()
    pen.refresh()
    assert len(pen.strokes) == 1 and np.allclose(pen.view[300, 600], bgr(RED), atol=2)


def test_real_mouse_draws_as_fast_as_it_likes(pen):
    t = 0.0
    for x, down in [(300, False)] + [(300 + 250 * i, True) for i in range(5)] + [(1300, False)] * 5:
        t += DT
        pen.update([SimpleNamespace(id=MOUSE, cursor=np.array([x, 400.0]), pinching=down, right=False, visible=True, gap=0.0)], t)
    assert len(pen.strokes) == 1 and np.ptp(pen.strokes[0].points[:, 0]) > 990


def click(pen, *names):
    for n in names:
        pen.act(n)


def test_color_table_and_saturation_value_steps(pen):
    assert np.allclose(bgr(RED), (40, 40, 235), atol=2)          # 처음은 빨강
    colors = [bgr(c) for c in table()]
    assert len(colors) == 6 * HUES and len(set(colors)) == len(colors)
    assert colors[2 * HUES] == (0, 0, 255) and colors[2 * HUES + 4] == (0, 255, 0) and colors[-1] == (0, 0, 0)
    click(pen, f"pen:pick:{2 * HUES + 4}")
    click(pen, "pen:sat-", "pen:sat-", "pen:val-")
    assert pen.hsv == pytest.approx((4 / HUES, 0.8, 0.9))
    click(pen, *["pen:val+"] * 5, *["pen:sat-"] * 20)
    assert pen.now == (255, 255, 255)                            # 끝에서 멈춘다
    click(pen, *["pen:sat+"] * 10)
    assert pen.now == (0, 255, 0)                                # 하양까지 갔다 와도 색상을 기억한다


def test_table_opens_by_button_and_closes_when_drawing(pen):
    panel = Panel(*SIZE)
    panel.use(pen.buttons())
    assert pen.palette() == []
    pen.act("pen:color")
    panel.add(pen.floating())
    keys = [b.key for b in panel.buttons]
    assert "pen:pick:0" in keys and {"pen:sat+", "pen:sat-", "pen:val+", "pen:val-"} <= set(keys)
    assert next(b.label for b in panel.buttons if b.key == "pen:now") == "R 235  G 40  B 40"
    boxes = np.array([(x, y, x + w, y + h) for x, y, w, h in (b.rect for b in panel.buttons)])
    assert (boxes[:, :2] >= 0).all() and (boxes[:, 2:] <= SIZE).all()
    for i, a in enumerate(boxes):                                # 서로 겹치지 않는다
        others = np.delete(boxes, i, 0)
        assert not ((a[0] < others[:, 2] - .01) & (others[:, 0] < a[2] - .01) & (a[1] < others[:, 3] - .01) & (others[:, 1] < a[3] - .01)).any()
    Hand(pen).draw(line((300, 900), (900, 900)))
    panel.add(pen.floating())
    assert "pen" in [b.key for b in panel.buttons] and "pen:pick:0" not in [b.key for b in panel.buttons]


# ---- 스크린샷 범위 고르기 ----

def drag(crop, a, b, t=[0.0]):
    for p, down in [(a, False)] + [(q, True) for q in line(a, b, 12)] + [(b, False)]:
        t[0] += DT
        crop.update([Finger(1, "Right", np.array(p, float), down, gap=0.05 if down else 0.9)], t[0])


@pytest.fixture
def crop():
    picture = np.zeros((1080, 1920, 3), np.uint8)
    picture[..., 0], picture[..., 1] = np.arange(1920) % 256, (np.arange(1080) % 256)[:, None]
    return Crop(picture)


def test_drag_picks_a_range_then_resize_and_move(crop):
    assert crop.rect == (0, 0, 1920, 1080)                       # 처음에는 전체
    drag(crop, (400, 300), (1200, 800))
    assert crop.rect == (400, 300, 1200, 800)
    drag(crop, (1200, 800), (1300, 900))                         # 모서리
    assert crop.rect == (400, 300, 1300, 900)
    drag(crop, (400, 600), (500, 200))                           # 왼쪽 변은 옆으로만
    assert crop.rect == (500, 300, 1300, 900)
    drag(crop, (900, 600), (1000, 500))                          # 안쪽
    assert crop.rect == (600, 200, 1400, 800)
    drag(crop, (900, 500), (5000, 5000))                         # 화면 밖으로는 나가지 않는다
    assert crop.rect == (1120, 480, 1920, 1080)
    drag(crop, (300, 100), (700, 400))                           # 바깥에서 끌면 새로
    assert crop.rect == (300, 100, 700, 400)
    assert np.array_equal(crop.result, crop.picture[100:400, 300:700])
    crop.whole()
    assert crop.result.shape == (1080, 1920, 3)


def test_range_never_collapses_or_flips(crop):
    drag(crop, (400, 300), (1200, 800))
    drag(crop, (1200, 800), (100, 100))
    x0, y0, x1, y1 = crop.rect
    assert (x0, y0) == (400, 300) and x1 - x0 >= 38 and y1 - y0 >= 38
    before = crop.rect
    drag(crop, (1500, 900), (1505, 903))                         # 살짝 닿은 것은 새로 고른 것이 아니다
    assert crop.rect == before


def test_view_dims_outside_and_keeps_the_picture_clean(crop):
    clean = crop.picture.copy()
    for a, b in (((400, 300), (1200, 800)), ((1200, 800), (1000, 700)), ((700, 500), (800, 600))):
        drag(crop, a, b)
        crop.refresh()
    x0, y0, x1, y1 = crop.rect
    now, crop._drawn = crop.view.copy(), None
    crop.refresh()
    assert np.array_equal(now, crop.view)                        # 바뀐 곳만 그려도 같다
    assert np.array_equal(crop.view[y0 + 30, x0 + 60:x1 - 60], clean[y0 + 30, x0 + 60:x1 - 60])
    assert crop.view[50, 50:1800].max() < 100 and np.array_equal(crop.picture, clean)


def test_end_button_stays_at_the_same_place_in_both_screens(pen):
    panel, places = Panel(*SIZE), []
    for name in ("pen:color", "pen:shot"):
        pen.act(name)
        panel.use(pen.buttons())
        panel.add(pen.floating())
        b = next(b for b in panel.buttons if b.key == "pen")
        x, y, w, h = b.rect
        assert b.label == "펜 종료" and panel.at((x + w / 2, y + h / 2)) is b
        places.append(b.rect)
    assert places[0] == places[1]


def test_shot_contains_background_and_ink(pen):
    h = Hand(pen)
    h.draw(line((300, 300), (900, 300)))
    pen.act("pen:shot")
    assert pen.crop and "crop:save" in [k for k, *_ in pen.buttons()]
    drag(pen.crop, (250, 250), (950, 350))
    got = pen.crop.result
    assert got.shape == (100, 700, 3) and (got[5] == 90).all() and np.allclose(got[50, 350], bgr(RED), atol=2)
    h.draw(line((300, 600), (900, 600)))                         # 범위를 고르는 동안에는 그려지지 않는다
    assert len(pen.strokes) == 1
    pen.act("crop:back")
    pen.refresh()
    assert pen.crop is None and pen.view is pen.picture and len(pen.strokes) == 1


def test_pointer_follows_the_hand_evenly_while_drawing():
    """천천히 그리든 빨리 그리든 손이 움직인 만큼 똑같이 움직여야 모양이 찌그러지지 않는다."""
    def go(pen, speed):
        f, x, out = Fingers(SIZE), 500.0, []
        f.pen = pen
        for i in range(80):
            if i > 20:
                x += speed
            p = np.zeros((21, 3))
            p[0], p[5], p[9], p[17] = (x, 460, 0), (x - 15, 360, 0), (x + 15, 360, 0), (x + 55, 375, 0)
            hand = SimpleNamespace(id=1, side="Right", points=p, pinching=i > 10, right=False, drag=False, pinch_ratio=.05, little=.9, middle=.9, visible=True, near=1.0)
            out.append(f([hand], (1280, 720), i * DT)[0].cursor[0])
        return (out[-1] - out[25]) / (speed * 54)
    slow, fast = go(True, 0.6), go(True, 5.0)
    assert abs(slow / fast - 1) < 0.12
    assert go(False, 0.6) < 0.6 * slow                  # 마우스로 쓸 때는 천천히 움직이면 더 천천히 간다
