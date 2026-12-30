"""X11에서 하는 바탕화면 조작: 화면과 창(Screen), 실제 마우스와 자판(Mouse, XTest), 투명한 층(Overlay).

Overlay는 모든 창 위에 뜨며, 버튼이 있는 자리만 마우스를 받고 나머지는 아래 창으로 지나간다. 윈도우용(win.py)이 이것을 물려받아 창을 다루는 부분만 바꾼다.
"""
import contextlib
import ctypes as C
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .pen import cross, join
from .stage import monitors


class _Visual(C.Structure):
    _fields_ = [("visual", C.c_void_p), ("id", C.c_ulong), ("screen", C.c_int), ("depth", C.c_int), ("kind", C.c_int),
                ("red", C.c_ulong), ("green", C.c_ulong), ("blue", C.c_ulong), ("size", C.c_int), ("bits", C.c_int)]


class _Attributes(C.Structure):
    _fields_ = [("back_pixmap", C.c_ulong), ("back_pixel", C.c_ulong), ("border_pixmap", C.c_ulong), ("border_pixel", C.c_ulong),
                ("bit_gravity", C.c_int), ("win_gravity", C.c_int), ("backing_store", C.c_int), ("backing_planes", C.c_ulong),
                ("backing_pixel", C.c_ulong), ("save_under", C.c_int), ("event_mask", C.c_long), ("no_propagate", C.c_long),
                ("override", C.c_int), ("colormap", C.c_ulong), ("cursor", C.c_ulong)]


class _Button(C.Structure):
    _fields_ = [("type", C.c_int), ("serial", C.c_ulong), ("send", C.c_int), ("display", C.c_void_p), ("window", C.c_ulong),
                ("root", C.c_ulong), ("child", C.c_ulong), ("time", C.c_ulong), ("x", C.c_int), ("y", C.c_int),
                ("xr", C.c_int), ("yr", C.c_int), ("state", C.c_uint), ("button", C.c_uint), ("same", C.c_int)]


class _Message(C.Structure):
    _fields_ = [("type", C.c_int), ("serial", C.c_ulong), ("send", C.c_int), ("display", C.c_void_p), ("window", C.c_ulong),
                ("kind", C.c_ulong), ("format", C.c_int), ("data", C.c_long * 5)]


class _Event(C.Union):
    _fields_ = [("type", C.c_int), ("button", _Button), ("message", _Message), ("pad", C.c_long * 24)]


class _Image(C.Structure):
    _fields_ = [("width", C.c_int), ("height", C.c_int), ("shift", C.c_int), ("format", C.c_int), ("data", C.c_void_p),
                ("order", C.c_int), ("unit", C.c_int), ("bit_order", C.c_int), ("pad", C.c_int), ("depth", C.c_int), ("stride", C.c_int)]


class _Rect(C.Structure):
    _fields_ = [("x", C.c_short), ("y", C.c_short), ("w", C.c_ushort), ("h", C.c_ushort)]


_quiet = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p)(lambda *_: 0)      # 사라진 창에 대한 오류로 앱이 꺼지지 않게


class Screen:
    """X 서버와의 연결. 주 모니터 하나만 쓴다."""

    def __init__(self):
        if os.environ.get("XDG_SESSION_TYPE") == "wayland":
            raise RuntimeError("Wayland에서는 다른 프로그램의 마우스를 움직일 수 없습니다. 로그인 화면에서 Xorg를 고르세요")
        try:
            self.x, self.ext, self.fix, self.tst = (C.CDLL(n) for n in ("libX11.so.6", "libXext.so.6", "libXfixes.so.3", "libXtst.so.6"))
        except OSError as e:
            raise RuntimeError(f"X11 파일이 없습니다: {e}")
        P, L, I, U = C.c_void_p, C.c_ulong, C.c_int, C.c_uint
        for lib, name, back, args in (
                (self.x, "XOpenDisplay", P, [C.c_char_p]), (self.x, "XDefaultRootWindow", L, [P]), (self.x, "XDefaultScreen", I, [P]),
                (self.x, "XDisplayWidth", I, [P, I]), (self.x, "XDisplayHeight", I, [P, I]), (self.x, "XFlush", I, [P]), (self.x, "XSync", I, [P, I]),
                (self.x, "XCloseDisplay", I, [P]), (self.x, "XPending", I, [P]), (self.x, "XNextEvent", I, [P, P]), (self.x, "XRaiseWindow", I, [P, L]),
                (self.x, "XMapRaised", I, [P, L]), (self.x, "XDestroyWindow", I, [P, L]), (self.x, "XStoreName", I, [P, L, C.c_char_p]), (self.x, "XFree", I, [P]),
                (self.x, "XMatchVisualInfo", I, [P, I, I, I, P]), (self.x, "XCreateColormap", L, [P, L, P, I]), (self.x, "XCreateGC", P, [P, L, L, P]),
                (self.x, "XCreateWindow", L, [P, L, I, I, U, U, U, I, U, P, L, P]), (self.x, "XSetErrorHandler", P, [P]),
                (self.x, "XCreateImage", P, [P, P, U, I, I, P, U, U, I, I]), (self.x, "XPutImage", I, [P, L, P, P, I, I, I, I, U, U]),
                (self.x, "XGetInputFocus", I, [P, P, P]), (self.x, "XSetInputFocus", I, [P, L, I, L]), (self.x, "XKeycodeToKeysym", L, [P, C.c_ubyte, I]),
                (self.x, "XGetImage", C.POINTER(_Image), [P, L, I, I, U, U, L, I]),
                (self.x, "XQueryPointer", I, [P, L] + [P] * 7), (self.x, "XTranslateCoordinates", I, [P, L, L, I, I, P, P, P]),
                (self.x, "XGetGeometry", I, [P, L] + [P] * 7), (self.x, "XSendEvent", I, [P, L, I, C.c_long, P]), (self.x, "XInternAtom", L, [P, C.c_char_p, I]), (self.x, "XGetSelectionOwner", L, [P, L]),
                (self.x, "XGetWindowProperty", I, [P, L, L, C.c_long, C.c_long, I, L] + [P] * 5),
                (self.fix, "XFixesCreateRegion", L, [P, P, I]), (self.fix, "XFixesDestroyRegion", None, [P, L]),
                (self.fix, "XFixesSetWindowShapeRegion", None, [P, L, I, I, I, L]),
                (self.tst, "XTestFakeMotionEvent", I, [P, I, I, I, L]), (self.tst, "XTestFakeButtonEvent", I, [P, U, I, L]),
                (self.tst, "XTestFakeKeyEvent", I, [P, U, I, L]), (self.x, "XSetClassHint", I, [P, L, P]), (self.x, "XStringToKeysym", L, [C.c_char_p]), (self.x, "XKeysymToKeycode", C.c_ubyte, [P, L])):
            f = getattr(lib, name)
            f.restype, f.argtypes = back, args
        self.x.XInitThreads()
        self.d = self.x.XOpenDisplay(None)
        if not self.d:
            raise RuntimeError("화면에 연결할 수 없습니다")
        self.x.XSetErrorHandler(_quiet)
        self.root, self.n = self.x.XDefaultRootWindow(self.d), self.x.XDefaultScreen(self.d)
        main = next((m for m in monitors() if m[4]), None) or (self.x.XDisplayWidth(self.d, self.n), self.x.XDisplayHeight(self.d, self.n), 0, 0, True)
        self.w, self.h, self.left, self.top = main[:4]

    def numbers(self, win, name):
        """창에 적힌 숫자들. 없으면 빈 목록."""
        kind, bits, n, rest, data = C.c_ulong(), C.c_int(), C.c_ulong(), C.c_ulong(), C.POINTER(C.c_ulong)()
        out = [C.byref(v) for v in (kind, bits, n, rest, data)]
        bad = self.x.XGetWindowProperty(self.d, win, self.x.XInternAtom(self.d, name, 0), 0, 4096, 0, 0, *out)
        got = data[:n.value] if not bad and data and bits.value == 32 else []
        if data:
            self.x.XFree(data)
        return got

    def tops(self):
        """화면에 보이는 프로그램 창들. 위에 있는 것부터(최소화한 것과 다른 작업 공간의 것은 뺀다)."""
        here, hidden = self.numbers(self.root, b"_NET_CURRENT_DESKTOP"), self.x.XInternAtom(self.d, b"_NET_WM_STATE_HIDDEN", 0)
        return [w for w in reversed(self.numbers(self.root, b"_NET_CLIENT_LIST_STACKING"))
                if hidden not in self.numbers(w, b"_NET_WM_STATE") and self.numbers(w, b"_NET_WM_DESKTOP") in (here, [0xFFFFFFFF])]

    def _at(self, p):
        """화면의 p에 보이는 프로그램 창과 창 테두리 위쪽에서 p까지의 거리. 없으면 (0, 0)."""
        x, y, child = C.c_int(), C.c_int(), C.c_ulong()
        for w in self.tops():
            box = [C.c_ulong(), C.c_int(), C.c_int()] + [C.c_uint() for _ in range(4)]
            if (self.x.XTranslateCoordinates(self.d, self.root, w, int(p[0]) + self.left, int(p[1]) + self.top, C.byref(x), C.byref(y), C.byref(child))
                    and self.x.XGetGeometry(self.d, w, *(C.byref(v) for v in box))):
                add, cut = (([int(v) for v in self.numbers(w, n)] + [0] * 4)[:4] for n in (b"_NET_FRAME_EXTENTS", b"_GTK_FRAME_EXTENTS"))      # 창 관리자가 붙인 테두리, 프로그램이 그린 그림자(왼, 오른, 위, 아래)
                left, right, top, bottom = (a - c for a, c in zip(add, cut))
                if -left <= x.value < box[3].value + right and -top <= y.value < box[4].value + bottom:
                    return w, y.value + top
        return 0, 0

    def under(self, p):
        """화면의 p에 보이는 프로그램 창. 없으면 0."""
        return self._at(p)[0]

    def title(self, p, high=38):
        """p가 창의 제목 줄(맨 위 high픽셀)인지. 전체 화면인 창에는 제목 줄이 없다."""
        w, down = self._at(p)
        return bool(w) and down < high and self.x.XInternAtom(self.d, b"_NET_WM_STATE_FULLSCREEN", 0) not in self.numbers(w, b"_NET_WM_STATE")

    def activate(self, win, wait=0.15):
        """창을 앞으로 가져와 자판을 받게 한다. 됐으면 True."""
        if list(self.numbers(self.root, b"_NET_ACTIVE_WINDOW"))[:1] == [win]:
            return True
        e = _Event(message=_Message(33, 0, 1, self.d, win, self.x.XInternAtom(self.d, b"_NET_ACTIVE_WINDOW", 0), 32, (C.c_long * 5)(2)))
        self.x.XSendEvent(self.d, self.root, 0, 1 << 19 | 1 << 20, C.byref(e))
        end = time.perf_counter() + wait
        while time.perf_counter() < end:
            self.x.XSync(self.d, 0)
            if list(self.numbers(self.root, b"_NET_ACTIVE_WINDOW"))[:1] == [win]:
                return True
            time.sleep(0.005)
        return False

    def wants_keys(self, win):
        """Ctrl+휠이 아니라 Ctrl과 더하기·빼기로 확대하는 프로그램인지. Electron으로 만든 것(Claude, Slack, VS Code)과 터미널이 그렇다."""
        try:
            exe = Path(os.readlink(f"/proc/{self.numbers(win, b'_NET_WM_PID')[0]}/exe").removesuffix(" (deleted)"))
        except (OSError, IndexError):
            return False
        return any((exe.parent / "resources" / n).exists() for n in ("app.asar", "app")) or "terminal" in exe.name

    def grab(self):
        """지금 화면(BGR)."""
        self.x.XSync(self.d, 0)
        im = self.x.XGetImage(self.d, self.root, self.left, self.top, self.w, self.h, 0xFFFFFFFF, 2)
        if not im:
            raise RuntimeError("화면을 찍지 못했습니다")
        w, h, data, stride = im.contents.width, im.contents.height, im.contents.data, im.contents.stride
        raw = np.ctypeslib.as_array(C.cast(data, C.POINTER(C.c_ubyte)), (h, stride))[:, :w * 4].reshape(h, w, 4)[..., :3].copy()
        self.x.XFree(data)
        self.x.XFree(im)
        return raw

    def close(self):
        if self.d:
            self.x.XCloseDisplay(self.d)
            self.d = None


def tag(name="HandDesk"):
    """이 프로그램의 창에 이름표(WM_CLASS)를 붙인다. OpenCV가 만든 창에는 없어서 작업 표시줄에 우리 아이콘이 나오지 않는다. 붙였으면 True."""
    try:
        s = Screen()
    except RuntimeError:
        return False
    try:
        mine = [w for w in s.numbers(s.root, b"_NET_CLIENT_LIST") if list(s.numbers(w, b"_NET_WM_PID"))[:1] == [os.getpid()]]
        for w in mine:
            s.x.XSetClassHint(s.d, w, (C.c_char_p * 2)(name.lower().encode(), name.encode()))
        s.x.XSync(s.d, 0)
        return bool(mine)
    finally:
        s.close()


class Mouse:
    """실제 마우스. 좌표는 주 모니터의 왼쪽 위가 (0, 0)."""

    log = None                  # 한 일을 적을 곳(moment.Last.did)
    turn = threading.RLock()    # 모든 마우스가 함께 쓴다

    def __init__(self, screen):
        self.s = screen

    @contextlib.contextmanager
    def hold(self):
        """이 안에서 보낸 것 사이에 다른 마우스가 보낸 것이 끼어들지 않는다. 뒤에서 도는 휠은 연결을 따로 쓰므로, 자판을 누르고 있는 사이에 들어오면 스크롤이 확대가 된다.
        연결이 다르면 보낸 차례대로 처리된다는 보장이 없어, 놓기 전에 화면 서버가 다 처리할 때까지 기다린다."""
        with self.turn:
            yield
            self.s.x.XSync(self.s.d, 0)

    def where(self):
        v = [C.c_long() for _ in range(2)] + [C.c_int() for _ in range(4)] + [C.c_uint()]
        self.s.x.XQueryPointer(self.s.d, self.s.root, *(C.byref(i) for i in v))
        return np.array([v[2].value - self.s.left, v[3].value - self.s.top], float)

    def move(self, p):
        x, y = (int(round(min(max(v, 0), m - 1))) for v, m in zip(p, (self.s.w, self.s.h)))
        self.s.tst.XTestFakeMotionEvent(self.s.d, self.s.n, x + self.s.left, y + self.s.top, 0)
        self.s.x.XFlush(self.s.d)
        return np.array([x, y], float)

    def button(self, down, which=1):
        if self.log:
            self.log("button", down, which)
        self.s.tst.XTestFakeButtonEvent(self.s.d, which, int(down), 0)
        self.s.x.XFlush(self.s.d)

    def key(self, *names, between=()):
        """자판을 함께 눌렀다 뗀다. between: 누르고 있는 동안 누를 마우스 버튼들."""
        if self.log:
            self.log("key", *names)
        codes = [self.s.x.XKeysymToKeycode(self.s.d, self.s.x.XStringToKeysym(n.encode())) for n in names]
        with self.hold():
            for c in codes:
                self.s.tst.XTestFakeKeyEvent(self.s.d, c, 1, 0)
            for b in between:
                self.button(True, b)
                self.button(False, b)
            for c in reversed(codes):
                self.s.tst.XTestFakeKeyEvent(self.s.d, c, 0, 0)

    def zoom(self, steps):
        """포인터 아래의 창을 확대(양수)하거나 축소한다. 대개는 Ctrl을 누른 채 휠, 휠로 커지지 않는 프로그램은 자판으로."""
        win = self.s.under(self.where())
        if win and self.s.wants_keys(win) and self.s.activate(win):
            for _ in range(abs(steps)):
                self.key(*(("Control_L", "Shift_L", "equal") if steps > 0 else ("Control_L", "minus")))
        else:
            self.key("Control_L", between=[4 if steps > 0 else 5] * abs(steps))


class Overlay:
    """투명한 층. 바뀐 상자만 화면으로 보낸다."""

    def __init__(self, screen):
        s = self.s = screen
        info = _Visual()
        if not s.x.XMatchVisualInfo(s.d, s.n, 32, 4, C.byref(info)):
            raise RuntimeError("이 화면은 투명한 창을 지원하지 않습니다")
        self.visual = info.visual
        a = _Attributes(back_pixel=0, border_pixel=0, event_mask=1 << 0 | 1 << 2 | 1 << 3 | 1 << 8, override=1, colormap=s.x.XCreateColormap(s.d, s.root, info.visual, 0))
        self.win = s.x.XCreateWindow(s.d, s.root, s.left, s.top, s.w, s.h, 0, 32, 1, info.visual,
                                     (1 << 1) | (1 << 3) | (1 << 9) | (1 << 11) | (1 << 13), C.byref(a))
        s.x.XStoreName(s.d, self.win, b"HandDesk overlay")
        # 화면 합성기가 없으면 투명하게 그릴 수 없으므로 창 모양 자체를 버튼 모양으로 오린다
        self.solid = not s.x.XGetSelectionOwner(s.d, s.x.XInternAtom(s.d, f"_NET_WM_CM_S{s.n}".encode(), 0))
        self._zones = {}
        self.catch([])
        if self.solid:
            self._shape(0, [])
        s.x.XMapRaised(s.d, self.win)
        self.gc = s.x.XCreateGC(s.d, self.win, 0, None)
        self._blank()

    def _blank(self):
        self.img, self.cover = np.zeros((self.s.h, self.s.w, 3), np.uint8), np.zeros((self.s.h, self.s.w), np.uint8)
        self._shown, self._old, self._n, self.drag, self.typed = {}, [], 0, None, []
        self.under, self._fresh = None, None        # 밑에 깔아 화면 전체를 덮는 그림(BGR), 그 가운데 새로 보낼 상자

    def _shape(self, kind, boxes):
        if self._zones.get(kind) == boxes:
            return
        self._zones[kind] = list(boxes)
        r = (_Rect * max(len(boxes), 1))(*[_Rect(int(x0), int(y0), int(x1 - x0), int(y1 - y0)) for x0, y0, x1, y1 in boxes])
        region = self.s.fix.XFixesCreateRegion(self.s.d, r, len(boxes))
        self.s.fix.XFixesSetWindowShapeRegion(self.s.d, self.win, kind, 0, 0, region)
        self.s.fix.XFixesDestroyRegion(self.s.d, region)

    def catch(self, boxes):
        """마우스를 받을 자리. 나머지는 아래 창으로 지나간다."""
        self._shape(2, boxes)

    def clicks(self):
        """진짜 마우스로 누른 곳들. 끌고 있는 자리는 drag(x, y, 누르고 있는지)에, 누른 자판은 typed에 둔다."""
        out, e, self.typed = [], _Event(), []
        while self.s.x.XPending(self.s.d):
            self.s.x.XNextEvent(self.s.d, C.byref(e))
            if e.type == 4 and e.button.button == 1:
                out.append((e.button.x, e.button.y))
            if e.type in (4, 5, 6) and (e.type == 6 or e.button.button == 1):
                self.drag = e.button.x, e.button.y, e.type != 5
            elif e.type == 2:
                self.typed.append(self.s.x.XKeycodeToKeysym(self.s.d, e.button.button, 0))
        return out

    def begin(self):
        for x0, y0, x1, y1 in self._old:
            self.img[y0:y1, x0:x1] = 0
            self.cover[y0:y1, x0:x1] = 0

    def lay(self, picture, box=None):
        """밑에 불투명한 그림을 깐다. box는 앞서 깐 것에서 바뀐 곳. None이면 걷어 다시 투명해진다. 다음 show에서 보인다."""
        full = 0, 0, *self.cover.shape[::-1]
        if (picture is None) != (self.under is None):
            box = full
        self.under, self._fresh = picture, join(self._fresh, box)
        self.catch([full] if picture is not None else [])

    def _mix(self, box):
        """상자 안의 버튼과 손 표시를 밑그림과 합친 것(색에 덮임을 곱한 BGRA)."""
        x0, y0, x1, y1 = box
        a = self.cover[y0:y1, x0:x1]
        front = cv2.multiply(self.img[y0:y1, x0:x1], cv2.merge([a, a, a]), scale=1 / 255)
        if self.under is None:
            return np.dstack([front, a])
        back = cv2.multiply(self.under[y0:y1, x0:x1], cv2.merge([255 - a] * 3), scale=1 / 255)
        return cv2.cvtColor(cv2.add(front, back), cv2.COLOR_BGR2BGRA)

    def show(self, boxes):
        """그린 상자들을 화면에 보낸다. 앞 장면에만 있던 상자는 지운다."""
        H, W = self.cover.shape
        now = [(max(int(a), 0), max(int(b), 0), min(int(c), W), min(int(d), H)) for a, b, c, d in boxes]
        now = [b for b in now if b[0] < b[2] and b[1] < b[3]]
        if self.solid:
            self._shape(0, now if self.under is None else [(0, 0, W, H)])
        if self._fresh:                             # 밑그림이 바뀐 곳. 그 위의 버튼까지 합쳐 한 번에 보내야 깜빡이지 않는다
            x0, y0, x1, y1 = self._fresh
            part = np.zeros((y1 - y0, x1 - x0, 4), np.uint8) if self.under is None else cv2.cvtColor(self.under[y0:y1, x0:x1], cv2.COLOR_BGR2BGRA)
            for c in filter(None, (cross(self._fresh, b) for b in now)):
                part[c[1] - y0:c[3] - y0, c[0] - x0:c[2] - x0] = self._mix(c)
            self._put(x0, y0, part)
            self._fresh = None
        for box in dict.fromkeys(self._old + now):
            part = self._mix(box)
            if box in self._shown and np.array_equal(self._shown[box], part):
                continue
            self._shown[box] = part
            self._put(*box[:2], part)
        self._shown = {k: v for k, v in self._shown.items() if k in now}
        self._old = now
        self._n += 1
        if self._n % 30 == 0:
            self._raise()       # 나중에 뜬 창에 가려지지 않게
        self._flush()

    def _raise(self):
        self.s.x.XRaiseWindow(self.s.d, self.win)

    def _flush(self):
        self.s.x.XFlush(self.s.d)

    def take(self):
        """자판을 이 창이 받는다. 받던 창은 적어 둔다."""
        x, d = self.s.x, self.s.d
        self._focus = C.c_ulong()
        x.XGetInputFocus(d, C.byref(self._focus), C.byref(C.c_int()))
        x.XSetInputFocus(d, self.win, 2, 0)

    def give(self):
        """자판을 쓰던 창에 돌려준다. 그 창이 닫혔으면 맨 위의 창에, 그것도 없으면 마우스가 있는 창(1)에 준다. GNOME은 스스로 고르지 않는다."""
        x, d, now = self.s.x, self.s.d, C.c_ulong()
        for w in [self._focus.value] * (self._focus.value > 1) + self.s.tops() + [1]:
            x.XSync(d, 0)
            x.XGetInputFocus(d, C.byref(now), C.byref(C.c_int()))
            if now.value != self.win:                   # 돌아갔거나, 그동안 다른 창이 가져갔다
                break
            x.XSetInputFocus(d, w, 2, 0)
        x.XSync(d, 0)

    def _put(self, x, y, part):
        part = np.ascontiguousarray(part)
        h, w = part.shape[:2]
        im = self.s.x.XCreateImage(self.s.d, self.visual, 32, 2, 0, part.ctypes.data, w, h, 32, 4 * w)
        if im:
            self.s.x.XPutImage(self.s.d, self.win, self.gc, im, 0, 0, x, y, w, h)
            self.s.x.XFlush(self.s.d)
            self.s.x.XFree(im)          # 그림은 numpy의 것이라 껍데기만 지운다

    def close(self):
        self.s.x.XDestroyWindow(self.s.d, self.win)
        self.s.x.XSync(self.s.d, 0)
