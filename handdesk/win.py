"""윈도우에서 하는 바탕화면 조작. x11.py의 Screen, Mouse, Overlay와 이름과 쓰임이 같다.

투명한 층은 창 둘로 나눈다. 그림 창은 마우스를 모두 아래로 흘려보내고, 유리 창은 거의 안 보이는 채로 버튼 자리에서만 마우스를 받는다.
창 하나로 하면 손 표시가 그려진 자리에서 다른 프로그램을 누를 수 없다.
"""
import base64
import contextlib
import ctypes as C
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .pen import join
from .x11 import Mouse as Hand
from .x11 import Overlay as Layer

I, U, L, P, S = C.c_int32, C.c_uint32, C.c_ssize_t, C.c_void_p, C.c_wchar_p
user, gdi, kernel, dwm, shell = (C.WinDLL(n) for n in ("user32", "gdi32", "kernel32", "dwmapi", "shell32"))
PROC = C.WINFUNCTYPE(L, P, U, C.c_size_t, L)
EACH = C.WINFUNCTYPE(I, P, L)
EACH_MONITOR = C.WINFUNCTYPE(I, P, P, P, L)




def _struct(name, *fields):
    return type(name, (C.Structure,), {"_fields_": list(fields)})


Point, Rect = _struct("Point", ("x", I), ("y", I)), _struct("Rect", ("x0", I), ("y0", I), ("x1", I), ("y1", I))
Message = _struct("Message", ("win", P), ("message", U), ("w", C.c_size_t), ("l", L), ("time", U), ("at", Point), ("more", U))
Class = _struct("Class", ("size", U), ("style", U), ("proc", PROC), ("a", I), ("b", I), ("app", P), ("icon", P), ("cursor", P), ("brush", P), ("menu", S), ("name", S), ("small", P))
Bitmap = _struct("Bitmap", ("size", U), ("w", I), ("h", I), ("planes", C.c_uint16), ("bits", C.c_uint16), ("kind", U), ("bytes", U), ("a", I), ("b", I), ("c", U), ("d", U))
Blend = _struct("Blend", ("op", C.c_uint8), ("flags", C.c_uint8), ("alpha", C.c_uint8), ("format", C.c_uint8))
Update = _struct("Update", ("size", U), ("to", P), ("at", C.POINTER(Point)), ("wide", C.POINTER(Point)), ("dc", P), ("src", C.POINTER(Point)), ("key", U),
                 ("blend", C.POINTER(Blend)), ("flags", U), ("dirty", C.POINTER(Rect)))
MouseIn = _struct("MouseIn", ("x", I), ("y", I), ("data", U), ("flags", U), ("time", U), ("more", C.c_size_t))
KeyIn = _struct("KeyIn", ("key", C.c_uint16), ("scan", C.c_uint16), ("flags", U), ("time", U), ("more", C.c_size_t))
Input = _struct("Input", ("kind", U), ("one", type("Either", (C.Union,), {"_fields_": [("mouse", MouseIn), ("key", KeyIn)]})))
Monitor = _struct("Monitor", ("size", U), ("all", Rect), ("work", Rect), ("flags", U))

for lib, back, table in (
        (user, I, dict(GetSystemMetrics=[I], GetCursorPos=[P], SetCursorPos=[I, I], SendInput=[U, P, I], EnumWindows=[EACH, L], IsWindowVisible=[P], IsIconic=[P],
                       GetWindowRect=[P, P], GetWindowThreadProcessId=[P, P], GetClassNameW=[P, C.c_wchar_p, I], SetForegroundWindow=[P], PeekMessageW=[P, P, U, U, U],
                       TranslateMessage=[P], SetLayeredWindowAttributes=[P, U, C.c_uint8, U], ShowWindow=[P, I], SetWindowRgn=[P, P, I], DestroyWindow=[P],
                       SetWindowPos=[P, P, I, I, I, I, U], UpdateLayeredWindowIndirect=[P, P], ReleaseDC=[P, P], ReleaseCapture=[], UnregisterClassW=[S, P],
                       EnumDisplayMonitors=[P, P, EACH_MONITOR, L], GetMonitorInfoW=[P, P], MessageBoxW=[P, S, S, U])),
        (user, P, dict(GetForegroundWindow=[], CreateWindowExW=[U, S, S, U, I, I, I, I, P, P, P, P], GetDC=[P], LoadCursorW=[P, P], SetCapture=[P], FindWindowW=[S, S])),
        (user, L, dict(DefWindowProcW=[P, U, C.c_size_t, L], DispatchMessageW=[P], SendMessageW=[P, U, C.c_size_t, L], SendMessageTimeoutW=[P, U, C.c_size_t, L, U, U, P])),
        (user, C.c_uint16, dict(RegisterClassExW=[P])),
        (gdi, P, dict(CreateCompatibleDC=[P], CreateDIBSection=[P, P, U, P, P, U], SelectObject=[P, P], CreateRectRgn=[I, I, I, I], GetStockObject=[I])),
        (gdi, I, dict(DeleteObject=[P], DeleteDC=[P], CombineRgn=[P, P, P, I], BitBlt=[P, I, I, I, I, P, I, I, U], GdiFlush=[])),
        (kernel, P, dict(GetModuleHandleW=[S], OpenProcess=[U, I, U], CreateEventW=[P, I, I, S], OpenEventW=[U, I, S], CreateMutexW=[P, I, S])),
        (kernel, I, dict(CloseHandle=[P], QueryFullProcessImageNameW=[P, U, C.c_wchar_p, P], SetEvent=[P], ReleaseMutex=[P])),
        (kernel, U, dict(WaitForSingleObject=[P, U])),
        (dwm, I, dict(DwmGetWindowAttribute=[P, U, P, U])),
        (shell, P, dict(ExtractIconW=[P, S, U])),
        (shell, I, dict(SetCurrentProcessExplicitAppUserModelID=[S]))):
    for name, args in table.items():
        f = getattr(lib, name)
        f.restype, f.argtypes = back, args

LAYERED, TRANSPARENT, TOPMOST, TOOL, QUIET = 0x80000, 0x20, 0x8, 0x80, 0x08000000
KEYS = {"Control_L": 0xA2, "Shift_L": 0xA0, "Alt_L": 0xA4, "Super_L": 0x5B, "Tab": 0x09, "Escape": 0x1B, "Left": 0x25, "Right": 0x27, "F11": 0x7A, "equal": 0xBB, "minus": 0xBD,
        "XF86AudioPlay": 0xB3, "XF86AudioRaiseVolume": 0xAF, "XF86AudioLowerVolume": 0xAE, "XF86AudioMute": 0xAD}
WIDE = {0x25, 0x27, 0x5B, 0xAD, 0xAE, 0xAF, 0xB3}        # 숫자판의 것과 가르는 표시가 있어야 하는 자판
QUIT = "Local\\HandDeskQuit"


def aware():
    """배율이 100%가 아닌 화면에서도 진짜 화소로 센다. 창을 만들기 전에 불러야 한다."""
    try:
        user.SetProcessDpiAwarenessContext.argtypes = [P]
        user.SetProcessDpiAwarenessContext(P(-4))
    except (AttributeError, OSError):       # 윈도우 10의 옛 판
        user.SetProcessDPIAware()


aware()         # 카메라 창(OpenCV)이 먼저 뜰 수 있으므로 읽자마자 부른다


def monitors():
    """연결된 화면 [(폭, 높이, x, y, 주 화면인지)]."""
    out = []

    def one(handle, *_):
        m = Monitor(size=C.sizeof(Monitor))
        if user.GetMonitorInfoW(handle, C.byref(m)):
            out.append((m.all.x1 - m.all.x0, m.all.y1 - m.all.y0, m.all.x0, m.all.y0, bool(m.flags & 1)))
        return 1
    user.EnumDisplayMonitors(None, None, EACH_MONITOR(one), 0)
    return out


class _Picture:
    """화면과 주고받는 그림. pixels(높이, 폭, 4)를 고치면 그대로 바뀐다."""

    def __init__(self, w, h):
        info, bits = Bitmap(size=C.sizeof(Bitmap), w=w, h=-h, planes=1, bits=32), P()
        self.dc = gdi.CreateCompatibleDC(None)
        self.bitmap = gdi.CreateDIBSection(self.dc, C.byref(info), 0, C.byref(bits), None, 0)
        if not self.bitmap:
            raise RuntimeError("화면에 띄울 그림을 만들지 못했습니다")
        self._old = gdi.SelectObject(self.dc, self.bitmap)
        self.pixels = np.ctypeslib.as_array(C.cast(bits, C.POINTER(C.c_uint8)), (h, w, 4))

    def close(self):
        self.pixels = None
        gdi.SelectObject(self.dc, self._old)
        gdi.DeleteObject(self.bitmap)
        gdi.DeleteDC(self.dc)


class Screen:
    """주 모니터 하나만 쓴다. 주 모니터의 왼쪽 위가 늘 (0, 0)이다."""

    def __init__(self):
        self.w, self.h, self.left, self.top = user.GetSystemMetrics(0), user.GetSystemMetrics(1), 0, 0

    def close(self):
        pass

    def tops(self):
        """화면에 보이는 프로그램 창들. 위에 있는 것부터."""
        out, name, hidden = [], C.create_unicode_buffer(64), U()

        def one(win, _):
            if user.IsWindowVisible(win) and not user.IsIconic(win):
                user.GetClassNameW(win, name, 64)
                hidden.value = 0
                dwm.DwmGetWindowAttribute(win, 14, C.byref(hidden), 4)          # 다른 가상 데스크톱의 창이나 잠든 앱
                if not hidden.value and not name.value.startswith("HandDeskLayer"):
                    out.append(win)
            return 1
        user.EnumWindows(EACH(one), 0)
        return out

    def under(self, p):
        """화면의 p에 보이는 프로그램 창. 없으면 0."""
        r = Rect()
        for w in self.tops():
            if dwm.DwmGetWindowAttribute(w, 9, C.byref(r), C.sizeof(r)):        # 그림자를 뺀 테두리. 못 얻으면 창 전체
                user.GetWindowRect(w, C.byref(r))
            if r.x0 <= p[0] < r.x1 and r.y0 <= p[1] < r.y1:
                return w
        return 0

    def title(self, p):
        """p가 창의 제목 줄인지. 창에게 직접 물어보므로 제목 줄을 스스로 그리는 프로그램도 맞게 답한다."""
        win, said = self.under(p), C.c_size_t()
        at = (int(p[1]) & 0xFFFF) << 16 | int(p[0]) & 0xFFFF
        return bool(win and user.SendMessageTimeoutW(win, 0x84, 0, at, 2, 50, C.byref(said))) and said.value == 2

    def activate(self, win, wait=0.15):
        """창을 앞으로 가져와 자판을 받게 한다. 됐으면 True."""
        end, tries = time.perf_counter() + wait, 0
        while user.GetForegroundWindow() != win:
            if time.perf_counter() > end:
                return False
            if tries:                           # 방금 자판을 쓴 프로그램만 앞의 창을 바꿀 수 있어서, 막히면 Alt를 한 번 누른다
                _send([Input(1, _key(0xA4, True)), Input(1, _key(0xA4, False))])
            user.SetForegroundWindow(win)
            tries += 1
            time.sleep(0.01)
        return True

    def wants_keys(self, win):
        """Ctrl+휠이 아니라 Ctrl과 더하기·빼기로 확대하는 프로그램인지. Electron으로 만든 것(Claude, Slack, VS Code)이 그렇다."""
        pid, size, name = U(), U(1024), C.create_unicode_buffer(1024)
        user.GetWindowThreadProcessId(win, C.byref(pid))
        handle = kernel.OpenProcess(0x1000, 0, pid.value)
        if not handle:
            return False
        ok = kernel.QueryFullProcessImageNameW(handle, 0, name, C.byref(size))
        kernel.CloseHandle(handle)
        return bool(ok) and any((Path(name.value).parent / "resources" / n).exists() for n in ("app.asar", "app"))

    def grab(self):
        """지금 화면(BGR)."""
        pic, dc = _Picture(self.w, self.h), user.GetDC(None)
        try:
            if not gdi.BitBlt(pic.dc, 0, 0, self.w, self.h, dc, 0, 0, 0x00CC0020 | 0x40000000):
                raise RuntimeError("화면을 찍지 못했습니다")
            gdi.GdiFlush()
            return pic.pixels[..., :3].copy()
        finally:
            user.ReleaseDC(None, dc)
            pic.close()


def _key(code, down):
    one = Input()
    one.one.key = KeyIn(code, 0, (0 if down else 2) | (code in WIDE), 0, 0)
    return one.one


def _send(inputs):
    user.SendInput(len(inputs), C.byref((Input * len(inputs))(*inputs)), C.sizeof(Input))


class Mouse(Hand):
    """실제 마우스와 자판."""

    hold = contextlib.nullcontext       # key와 휠 한 칸이 저마다 SendInput 한 번이라 끼어들 틈이 없다. 물려받은 것은 X11을 부른다

    def where(self):
        p = Point()
        user.GetCursorPos(C.byref(p))
        return np.array([p.x, p.y], float)

    def move(self, p):
        x, y = (int(round(min(max(v, 0), m - 1))) for v, m in zip(p, (self.s.w, self.s.h)))
        user.SetCursorPos(x, y)
        return np.array([x, y], float)

    def _press(self, down, which):
        if which >= 4:                          # 휠은 한 칸에 한 번. 4 위, 5 아래, 6 왼쪽, 7 오른쪽
            return [self._mouse(0x800 if which < 6 else 0x1000, 120 if which in (4, 7) else -120)] if down else []
        if user.GetSystemMetrics(23):           # 왼손잡이로 바꿔 둔 마우스
            which = {1: 3, 3: 1}.get(which, which)
        return [self._mouse({1: 0x2, 2: 0x20, 3: 0x8}[which] << (not down))]

    @staticmethod
    def _mouse(flags, data=0):
        one = Input(0)
        one.one.mouse = MouseIn(0, 0, data & 0xFFFFFFFF, flags, 0, 0)
        return one

    def button(self, down, which=1):
        if self.log:
            self.log("button", down, which)
        if what := self._press(down, which):
            _send(what)

    def key(self, *names, between=()):
        """자판을 함께 눌렀다 뗀다. between: 누르고 있는 동안 누를 마우스 버튼들."""
        if self.log:
            self.log("key", *names)
        if names == ("Super_L",):               # GNOME에서 열린 창을 모두 보는 자판. 윈도우에서는 시작 메뉴가 열린다
            names = "Super_L", "Tab"
        codes = [KEYS.get(n) or ord(n.upper()) for n in names]
        wheel = [x for b in between for x in self._press(True, b) + self._press(False, b)]
        _send([Input(1, _key(c, True)) for c in codes] + wheel + [Input(1, _key(c, False)) for c in reversed(codes)])


class Overlay(Layer):
    """투명한 층."""

    def __init__(self, screen):
        self.s, self.solid, self._new, self._keys, self._dirty, self._zones = screen, False, [], [], None, {}
        self.name, self._app, self._proc = f"HandDeskLayer{id(self)}", kernel.GetModuleHandleW(None), PROC(self._event)
        kind = Class(size=C.sizeof(Class), proc=self._proc, app=self._app, cursor=user.LoadCursorW(None, P(32512)), brush=gdi.GetStockObject(4), name=self.name)
        if not user.RegisterClassExW(C.byref(kind)):
            raise RuntimeError("투명한 창을 만들지 못했습니다")
        self.win, self.glass = (user.CreateWindowExW(LAYERED | TOPMOST | TOOL | QUIET | more, self.name, "HandDesk overlay", 0x80000000, 0, 0, screen.w, screen.h, None, None, self._app, None)
                                for more in (TRANSPARENT, 0))
        if not self.win or not self.glass:
            raise RuntimeError("투명한 창을 만들지 못했습니다")
        user.SetLayeredWindowAttributes(self.glass, 0, 1, 2)            # 0이면 마우스도 지나가 버린다
        self.pic = _Picture(screen.w, screen.h)
        self._blank()
        self.catch([])
        self._dirty = 0, 0, screen.w, screen.h
        self._flush()
        user.ShowWindow(self.win, 4)

    def _event(self, win, message, w, l):
        if win == getattr(self, "glass", None):
            at = C.c_int16(l & 0xFFFF).value, C.c_int16(l >> 16 & 0xFFFF).value
            if message == 0x201:                # 왼쪽을 누름
                user.SetCapture(win)
                self._new.append(at)
                self.drag = *at, True
                return 0
            if message == 0x200 and w & 1:      # 누른 채 움직임
                self.drag = *at, True
                return 0
            if message == 0x202:                # 놓음
                user.ReleaseCapture()
                self.drag = *at, False
                return 0
            if message == 0x100:                # 자판. X11의 번호로 바꾼다(글자는 소문자)
                self._keys.append({0x1B: 0xFF1B, 0x0D: 0xFF0D, 0x09: 0xFF09}.get(w, w + 32 if 65 <= w <= 90 else w))
                return 0
            if message == 0x21:                 # 버튼을 눌러도 쓰던 창이 자판을 계속 받게
                return 3
            if message == 0x10:
                return 0
        return user.DefWindowProcW(win, message, w, l)

    def _shape(self, kind, boxes):
        if self._zones.get(kind) == boxes:
            return
        self._zones[kind] = list(boxes)
        zone = gdi.CreateRectRgn(0, 0, 0, 0)
        for box in boxes:
            one = gdi.CreateRectRgn(*(int(v) for v in box))
            gdi.CombineRgn(zone, zone, one, 2)
            gdi.DeleteObject(one)
        user.SetWindowRgn(self.glass, zone, 0)                          # zone은 이제 윈도우의 것이라 지우지 않는다
        user.ShowWindow(self.glass, 4 if boxes else 0)

    def clicks(self):
        """진짜 마우스로 누른 곳들. 끌고 있는 자리는 drag(x, y, 누르고 있는지)에, 누른 자판은 typed에 둔다."""
        e = Message()
        while user.PeekMessageW(C.byref(e), None, 0, 0, 1):
            user.TranslateMessage(C.byref(e))
            user.DispatchMessageW(C.byref(e))
        out, self.typed, self._new, self._keys = self._new, self._keys, [], []
        return out

    def take(self):
        self._focus = user.GetForegroundWindow()
        self.s.activate(self.glass)

    def give(self):
        if self._focus and user.GetForegroundWindow() == self.glass:
            self.s.activate(self._focus)

    def _raise(self):
        for w in (self.glass, self.win):
            user.SetWindowPos(w, P(-1), 0, 0, 0, 0, 0x1 | 0x2 | 0x10)

    def _put(self, x, y, part):
        h, w = part.shape[:2]
        self.pic.pixels[y:y + h, x:x + w] = part
        self._dirty = join(self._dirty, (x, y, x + w, y + h))

    def _flush(self):
        if self._dirty:
            zero, wide, dirty = Point(0, 0), Point(self.s.w, self.s.h), Rect(*(int(v) for v in self._dirty))
            how = Update(C.sizeof(Update), None, C.pointer(zero), C.pointer(wide), self.pic.dc, C.pointer(zero), 0, C.pointer(Blend(0, 0, 255, 1)), 2, C.pointer(dirty))
            user.UpdateLayeredWindowIndirect(self.win, C.byref(how))
            self._dirty = None

    def close(self):
        for w in (self.glass, self.win):
            user.DestroyWindow(w)
        user.UnregisterClassW(self.name, self._app)
        self.pic.close()


def tag(name="HandDesk"):
    """카메라 창에 우리 아이콘을 붙인다. 붙였으면 True."""
    shell.SetCurrentProcessExplicitAppUserModelID(name)
    win = user.FindWindowW(None, name)
    icon = shell.ExtractIconW(kernel.GetModuleHandleW(None), sys.executable, 0)
    if win and icon and icon != 1:
        for size in (0, 1):
            user.SendMessageW(win, 0x80, size, icon)
    return bool(win)


# ---- 켜고 끄기, 알림 ----

def quitting():
    """끄라고 했는지 답하는 함수. 만들어 둔 동안은 켜져 있는 것으로 친다. 윈도우에는 정리하고 끝내라는 신호가 없어 이름표로 알린다."""
    handle = kernel.CreateEventW(None, 1, 0, QUIT)

    def asked():
        return kernel.WaitForSingleObject(handle, 0) == 0
    asked.close = lambda: kernel.CloseHandle(handle)
    return asked


def running(stop=False):
    """앱이 켜져 있는지. stop이면 끄라고도 한다."""
    handle = kernel.OpenEventW(0x100000 | 2, 0, QUIT)
    if handle:
        if stop:
            kernel.SetEvent(handle)
        kernel.CloseHandle(handle)
    return bool(handle)


class Alone:
    """with로 감싼 동안 이 일을 하는 것은 하나뿐이다. 다른 것이 하고 있으면 기다리지 않고 False."""

    def __enter__(self):
        self.handle = kernel.CreateMutexW(None, 0, "Local\\HandDeskLaunch")
        self.mine = kernel.WaitForSingleObject(self.handle, 0) in (0, 0x80)         # 0x80: 쥐고 있던 프로그램이 놓지 않고 끝났다
        return self.mine

    def __exit__(self, *_):
        if self.mine:
            kernel.ReleaseMutex(self.handle)
        kernel.CloseHandle(self.handle)


TOAST = """
$ErrorActionPreference = 'Stop'
$null = [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime]
$null = [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom, ContentType = WindowsRuntime]
$x = New-Object Windows.Data.Xml.Dom.XmlDocument
$x.LoadXml('<toast><visual><binding template="ToastGeneric"><text/><text/></binding></visual></toast>')
$t = $x.GetElementsByTagName('text'); $t.Item(0).InnerText = $env:HD_TITLE; $t.Item(1).InnerText = $env:HD_BODY
if ($env:HD_OPEN) { $x.DocumentElement.SetAttribute('activationType', 'protocol'); $x.DocumentElement.SetAttribute('launch', $env:HD_OPEN) }
$id = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($id).Show([Windows.UI.Notifications.ToastNotification]::new($x))
"""


def toast(title, body="", folder=None):
    """화면 구석의 알림. folder를 주면 알림을 눌렀을 때 그 폴더가 열린다."""
    more = dict(HD_TITLE=title, HD_BODY=body, HD_OPEN=Path(folder).resolve().as_uri() if folder else "")
    return subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", base64.b64encode(TOAST.encode("utf-16-le")).decode()],
                          env=os.environ | more, capture_output=True, timeout=20, creationflags=0x08000000).returncode == 0


def warn(title, body):
    """확인을 눌러야 사라지는 상자."""
    user.MessageBoxW(None, body, title, 0x30 | 0x10000)
