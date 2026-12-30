import numpy as np
import pytest

from handdesk.panel import Panel
from handdesk.scene import Scene

from test_core import H, W, hand


def center(p, key):
    x, y, w, h = next(b.rect for b in p.buttons if b.key == key)
    return (x + w / 2, y + h / 2)


def opened(w=W, h=H):
    p = Panel(w, h)
    p.toggle()
    return p


def test_pinch_on_button_clicks_once():
    p = opened()
    c = center(p, "record")
    got = [p.update([hand(1, c, k)], t)[0] for k, t in
           [(False, 0), (True, .1), (True, .2), (True, 1.5), (False, 1.6), (True, 1.7)]]
    assert got == [[], ["record"], [], [], [], ["record"]]


def test_flicker_does_not_double_click():
    p = opened()
    c = center(p, "record")
    got = [p.update([hand(1, c, k)], i / 30)[0] for i, k in enumerate([False, True, False, True, False, True])]
    assert sum(map(len, got)) == 1


def test_dragging_in_or_appearing_pinched_does_not_click():
    p = opened()
    p.update([hand(1, (640, 400), False)], 0)
    p.update([hand(1, (640, 400), True)], .1)
    assert p.update([hand(1, center(p, "body"), True)], .2) == ([], set())
    assert p.update([hand(2, center(p, "body"), True)], .3)[0] == []


def test_quit_needs_hold_and_cancels_outside():
    p = opened()
    c = center(p, "quit")
    p.update([hand(1, c, False)], 0)
    assert p.update([hand(1, c, True)], .1)[0] == []
    p.update([hand(1, (640, 400), True)], .5)
    assert p.update([hand(1, c, True)], 1.3)[0] == []       # 나갔다 돌아오면 다시 모아야 한다
    p.update([hand(1, c, False)], 1.4)
    p.update([hand(1, c, True)], 1.5)
    assert p.update([hand(1, c, True)], 2.0)[0] == []
    assert p.update([hand(1, c, True)], 2.6)[0] == ["quit"]


def test_button_pinch_does_not_grab_item_below():
    p, s = opened(), Scene(W, H)
    c = center(p, "reset")
    s.items[0].center = np.array(c)
    for k, t in [(False, 0), (True, .1), (True, .2)]:
        _, busy = p.update([hand(1, c, k)], t)
        s.update([hand(1, c, k)], busy)
    assert not s.grabs


def apart(rects):
    return all(a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1]
               for i, a in enumerate(rects) for b in rects[i + 1:])


def test_buttons_fit_and_do_not_overlap():
    corners = [(0, 0), (0.95, 0), (0, 0.95), (0.95, 0.95), (0.45, 0.4)]
    for w, h in [(1280, 720), (1920, 1080), (640, 480)]:
        for x, y in corners:
            for scale in (0.4, 1.0, 1.6):
                p = Panel(w, h, dict(x=x, y=y, scale=scale))
                p.toggle()
                p.open_menu([f"물체{i}" for i in range(12)])
                r = [b.rect for b in p.buttons]
                assert len(r) == 2 + len(p.home) + 6
                assert all(a >= 0 and b >= 0 and a + c <= w + 1 and b + d <= h + 1 for a, b, c, d in r), (w, h, x, y, scale)
                assert apart([b.rect for b in p.buttons if b is not p.size]), (w, h, x, y, scale)


def test_folded_by_default_and_arrow_opens_and_closes():
    p = Panel(W, H)
    assert [b.key for b in p.buttons] == ["fold"]
    q = opened()
    spot = [center(q, b.key) for b in q.home]
    arrow, t = center(p, "fold"), 0
    for c in spot:                              # 접혀 있으면 버튼이 있던 자리에서 손가락을 모아도 아무 일이 없다
        for k in (False, True, True):
            t += 1.1
            assert p.update([hand(1, c, k)], t) == ([], set())
    got = [p.update([hand(1, arrow, k)], t + 1 + i)[0] for i, k in enumerate([False, True, False])]
    assert got == [[], [], ["fold"]]            # 옮기려는 것인지 알 수 있게 손을 뗄 때 눌린다
    p.toggle()
    assert [b.key for b in p.buttons] == ["fold", "size"] + [b.key for b in p.home] and center(p, "fold") == arrow
    p.open_menu(["가", "나"])
    p.toggle()
    assert [b.key for b in p.buttons] == ["fold"] and not p.menu_open


def pull(p, key, by, t=0.0):
    c = np.array(center(p, key))
    got = []
    for i, (q, k) in enumerate([(c, False), (c, True), (c + np.array(by) / 2, True), (c + by, True), (c + by, False)]):
        got += p.update([hand(1, tuple(q), k)], t + i / 30)[0]
    return got


def test_arrow_moves_when_dragged_and_stays_on_screen():
    p = Panel(W, H)
    x, y, side, _ = p.arrow.rect
    assert pull(p, "fold", (300, 200)) == [] and p.folded and p.moved
    assert np.allclose(p.arrow.rect[:2], (x + 300, y + 200), atol=1)
    pull(p, "fold", (5000, 5000), 1)
    assert np.allclose(p.arrow.rect[:2], (W - side, H - side), atol=1)
    again = Panel(W, H, p.place)                # 껐다 켜도 그 자리
    assert np.allclose(again.arrow.rect, p.arrow.rect, atol=1)


def test_arrow_size_follows_drag_within_limits():
    p = opened()
    side = p.arrow.rect[2]
    assert pull(p, "size", (-40, -20)) == [] and p.arrow.rect[2] < side and not p.folded
    pull(p, "size", (-900, 0), 1)
    assert np.isclose(p.scale, p.SMALL)
    pull(p, "size", (900, 0), 2)
    assert np.isclose(p.scale, p.LARGE)
    p.folded or p.toggle()
    assert [b.key for b in p.buttons] == ["fold"]


def test_menu_and_special_rows_show_while_folded():
    p = Panel(W, H)
    p.open_menu(["가", "나"])                   # 키보드로 메뉴를 연 경우
    assert [b.key for b in p.buttons] == ["fold", "add:0", "add:1"]
    p.close_menu()
    p.use([("scan:cancel", "취소", 0)])
    assert [b.key for b in p.buttons] == ["scan:cancel"]
    p.use(None)
    assert [b.key for b in p.buttons] == ["fold"]


def test_looks_are_switched_off_everywhere(monkeypatch):
    """얼굴 변환과 몸 변환은 꺼 두었다. 스위치를 켜면 돌아온다."""
    from handdesk import app, settings
    keys = {"face", "facepick", "suit", "suitpick"}
    assert not settings.LOOKS and not keys & {b.key for b in opened().buttons}
    with pytest.raises(SystemExit):
        app.parse(["--face", "사진.jpg"])
    off = app.Off()
    assert off.submit(None, 0) is None and not (off.on or off.wide or off.masked or off.state or off.hint)
    monkeypatch.setattr(settings, "LOOKS", True)
    assert keys <= {b.key for b in opened().buttons} and app.parse(["--face", "사진.jpg"]).face == "사진.jpg"


def test_character_is_switched_off_everywhere(monkeypatch):
    """캐릭터도 꺼 두었다(가까이 오면 깨짐). 버튼, 옵션, 손동작, 도움말에 나오지 않고 모듈도 열지 않는다."""
    import subprocess
    import sys

    from handdesk import app, settings, signs
    assert not settings.DOLL and "doll" not in {b.key for b in opened().buttons} and "doll" not in signs.APP.values()
    with pytest.raises(SystemExit):
        app.parse(["--character"])
    assert app.parse([]).character is False
    assert subprocess.run([sys.executable, "-c", "import sys, handdesk.app; sys.exit('handdesk.avatar' in sys.modules)"]).returncode == 0
    monkeypatch.setattr(settings, "DOLL", True)
    assert "doll" in {b.key for b in opened().buttons} and app.parse(["--character"]).character is True
