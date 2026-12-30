"""윈도우용 바탕화면 조작. 앞의 것은 어디서나(윈도우를 흉내 내서), 뒤의 것은 진짜 윈도우에서만 돈다."""
import ctypes
import importlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
real = pytest.mark.skipif(os.name != "nt", reason="윈도우에서만")


class Lib:
    """무엇을 불러도 1이라고 답하고 적어 두는 가짜 라이브러리."""
    calls = []

    def __init__(self, *_):
        self.made = {}

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        class Call:
            def __call__(self, *a):
                Lib.calls.append((name, a))
                return 1920 if name == "GetSystemMetrics" and a == (0,) else 1080 if name == "GetSystemMetrics" and a == (1,) else 0 if name == "GetSystemMetrics" else 1
        return self.made.setdefault(name, Call())


@pytest.fixture
def win(monkeypatch):
    if os.name == "nt":
        from handdesk import win as w
        yield w
        return
    monkeypatch.setattr(ctypes, "WinDLL", Lib, raising=False)
    monkeypatch.setattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE, raising=False)
    monkeypatch.delitem(sys.modules, "handdesk.win", raising=False)
    w = importlib.import_module("handdesk.win")
    yield w
    sys.modules.pop("handdesk.win", None)


def test_sizes_match_what_windows_expects(win):
    sizes = {n: ctypes.sizeof(getattr(win, n)) for n in ("Input", "Message", "Class", "Bitmap", "Blend", "Update", "Monitor")}
    assert sizes == {"Input": 40, "Message": 48, "Class": 80, "Bitmap": 40, "Blend": 4, "Update": 80, "Monitor": 40}


def test_buttons_and_keys_become_windows_input(win, monkeypatch):
    sent = []
    monkeypatch.setattr(win, "_send", lambda x: sent.append([(i.kind, i.one.key.key, i.one.key.flags) if i.kind else (0, i.one.mouse.flags, ctypes.c_int32(i.one.mouse.data).value) for i in x]))
    m = win.Mouse(win.Screen())
    m.button(True), m.button(False), m.button(True, 3), m.button(False, 3), m.button(True, 4), m.button(False, 4), m.button(True, 5), m.button(True, 6), m.button(True, 7)
    assert sent == [[(0, 2, 0)], [(0, 4, 0)], [(0, 8, 0)], [(0, 16, 0)], [(0, 0x800, 120)], [(0, 0x800, -120)], [(0, 0x1000, -120)], [(0, 0x1000, 120)]]
    sent.clear()
    m.key("Control_L", "c")
    m.key("Super_L")
    m.key("Control_L", between=[4, 4])
    assert sent[0] == [(1, 0xA2, 0), (1, 67, 0), (1, 67, 2), (1, 0xA2, 2)]
    assert sent[1] == [(1, 0x5B, 1), (1, 9, 0), (1, 9, 2), (1, 0x5B, 3)]
    assert sent[2] == [(1, 0xA2, 0), (0, 0x800, 120), (0, 0x800, 120), (1, 0xA2, 2)]


def test_wheel_turns_without_x11(win, monkeypatch):
    """휠은 X11의 Mouse에서 물려받은 것을 쓸 수 있다. 윈도우에 없는 것을 부르면 처음 스크롤할 때 앱이 끝난다."""
    from handdesk.desktop import Wheel
    sent = []
    monkeypatch.setattr(win, "_send", lambda x: sent.extend(ctypes.c_int32(i.one.mouse.data).value for i in x))
    wheel = Wheel(win.Mouse(win.Screen()))
    wheel.push(np.array([0, 2.0]), now=True)
    wheel.push(np.array([0, -1.0]), now=True)
    assert sent == [120, 120, -120]


def test_every_key_we_use_is_known(win):
    from handdesk.signs import KEYS
    for what in KEYS.values():
        for n in what.split("+"):
            assert n in win.KEYS or len(n) == 1, n


def test_app_runs_on_the_windows_path(tmp_path):
    """윈도우 갈래에서만 드러나는 이름 틀림이나 서로 물린 import를 리눅스에서도 찾는다. 윈도우의 함수는 흉내만 낸다."""
    code = f"""
import ctypes, os, subprocess, sys
import cv2, numpy as np
sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'tests')!r}]
from test_win import Lib
if os.name != 'nt':
    ctypes.WinDLL, ctypes.WINFUNCTYPE = Lib, ctypes.CFUNCTYPE
    subprocess.CREATE_NO_WINDOW, subprocess.BELOW_NORMAL_PRIORITY_CLASS = 0, 0
    from handdesk import places
    places.WIN = True
    from handdesk import hud, stage, win
    hud.FONT, hud.FACE = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', 1

    class Picture:
        def __init__(self, w, h):
            self.dc, self.pixels = 1, np.zeros((h, w, 4), np.uint8)
        def close(self):
            pass
    win._Picture = Picture
    win.user.made['PeekMessageW'] = lambda *a: 0
    win.user.made['GetForegroundWindow'] = lambda: 1
from handdesk import app, desktop, launch
assert desktop.Screen.__module__ == 'handdesk.win' and launch.WIN
film = {str(tmp_path / 'film.mp4')!r}
out = cv2.VideoWriter(film, cv2.VideoWriter_fourcc(*'mp4v'), 30, (640, 360))
for _ in range(8):
    out.write(np.full((360, 640, 3), 90, np.uint8))
out.release()
app.main(['--input', film, '--headless', '--hands-only', '--max-frames', '6'])
if os.name != 'nt':
    from types import SimpleNamespace
    from handdesk.panel import Panel
    from handdesk.scene import Scene
    d = desktop.Desk()
    p, s = Panel(*d.size), Scene(*d.size)
    s.resize(*d.size, widgets=False)
    p.toggle()
    d.show(p, s, [], '시험')
    assert d.layer.pic.pixels.any() and d.shot(s).shape[:2] == d.size[::-1]
    d.draw(SimpleNamespace(view=np.full((*d.size[::-1], 3), 70, np.uint8), refresh=lambda: (0, 0, *d.size)))
    d.show(p, s, [])
    assert d.layer.pic.pixels[-1, -1].tolist() == [70, 70, 70, 255]
    d.draw(None)
    d.close()
"""
    done = subprocess.run([sys.executable, "-c", code], env=os.environ | {"HANDDESK_HOME": str(tmp_path), "HANDDESK_CPU": "1", "PYTHONUTF8": "1"}, capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0 and "장면 6개" in done.stdout, done.stdout[-500:] + done.stderr[-2500:]


@real
def test_mouse_goes_where_it_is_sent():
    from handdesk.desktop import Mouse, Screen
    m = Mouse(Screen())
    assert type(m).__module__ == "handdesk.win"
    for p in ((300, 200), (1, 1), (511, 377)):
        assert np.allclose(m.move(p), p) and np.allclose(m.where(), p)


def pump(layer, seconds=0.3):
    out, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end:
        out += layer.clicks()
        time.sleep(0.01)
    return out


@real
def test_layer_shows_pictures_and_catches_only_its_buttons():
    from handdesk.desktop import Mouse, Overlay, Screen
    s = Screen()
    m, layer = Mouse(s), Overlay(s)
    try:
        layer.begin()
        layer.img[100:160, 100:260] = 40, 200, 90
        layer.cover[100:160, 100:260] = 255
        layer.catch([(100, 100, 260, 160)])
        layer.show([(100, 100, 260, 160)])
        pump(layer)
        shot = s.grab()
        assert shot.shape == (s.h, s.w, 3) and np.abs(shot[130, 180].astype(int) - (40, 200, 90)).max() <= 3
        m.move((180, 130))
        m.button(True), m.button(False)
        assert pump(layer) == [(180, 130)] and layer.drag == (180, 130, False)
        m.move((400, 400))
        m.button(True), m.button(False)
        assert pump(layer) == []                    # 버튼 밖은 아래의 프로그램으로 지나간다
        layer.begin()
        layer.show([])
        pump(layer, 0.2)
        assert np.abs(s.grab()[130, 180].astype(int) - (40, 200, 90)).max() > 3
    finally:
        layer.close()


@real
def test_desk_can_be_opened_drawn_on_and_closed_twice():
    from types import SimpleNamespace

    from handdesk.desktop import Desk
    from handdesk.panel import Panel
    from handdesk.scene import Scene
    for _ in range(2):
        d = Desk()
        try:
            scene = Scene(*d.size)
            scene.resize(*d.size, widgets=False)
            d.show(Panel(*d.size), scene, [], "시험")
            pump(d.layer, 0.1)
            assert d.shot(scene).shape[:2] == d.size[::-1]
            pen = SimpleNamespace(view=np.full((*d.size[::-1], 3), 70, np.uint8), refresh=lambda: (0, 0, *d.size))
            d.draw(pen)
            d.show(Panel(*d.size), scene, [])
            pump(d.layer, 0.2)
            assert np.abs(d.screen.grab()[d.size[1] // 2, d.size[0] - 40].astype(int) - 70).max() <= 3
            d.mouse.key("z")
            pump(d.layer, 0.2)
            d.draw(None)
        finally:
            d.close()


@real
def test_only_one_switch_at_a_time(win):
    import threading
    got = []

    def other():
        with win.Alone() as mine:
            got.append(mine)
    for held in (True, False):
        if held:
            with win.Alone() as mine:
                assert mine
                th = threading.Thread(target=other)
                th.start(), th.join()
        else:
            other()
    assert got == [False, True]


@real
def test_quit_reaches_the_app(win):
    assert not win.running()
    asked = win.quitting()
    assert win.running() and not asked()
    assert win.running(stop=True) and asked()


@real
def test_font_and_monitors(win):
    from handdesk.hud import FONT
    assert os.path.exists(FONT) and any(m[4] for m in win.monitors())
