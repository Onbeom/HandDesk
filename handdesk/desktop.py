"""바탕화면 조작. 카메라 창 없이 손으로 마우스를 움직이고, 엄지와 검지를 모아 다른 프로그램을 누른다.

- Pointer: 손을 마우스 움직임, 누르기, 끌기로 바꾸는 순수 로직
- Mouse:   실제 마우스. Overlay: 모든 창 위에 뜨는 투명한 층(X11의 것은 x11.py, 윈도우의 것은 win.py)
- Desk:    위의 것들을 묶어 앱이 쓰는 부분
"""
import contextlib
import threading
import time
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np

from .filters import OneEuro
from .hud import AMBER, CYAN, GREEN, RED, WHITE, _mesh, _panel, _picture, card, text
from .places import WIN
from .tracker import palm_size

if WIN:
    from .win import Mouse, Overlay, Screen, tag        # noqa: F401
else:
    from .x11 import Mouse, Overlay, Screen, tag        # noqa: F401

# 카메라 화면에서 이 안의 손 위치(손마디)가 바탕화면 전체가 된다. 손이 카메라를 벗어나기 전에 포인터가 화면 끝에 닿아야 하고, 손이 편하게 움직이는 폭보다 좁으면 안 된다(사용자 2026-12-30).
# 바탕화면을 쓸 때 손은 가로로 27~36 cm를 움직였고, 앉는 거리에 따라 카메라에는 40~68 cm가 담긴다. 그래서 64%(26~44 cm)로 둔다.
# 가로와 세로의 비율이 비슷해야 펜으로 그린 동그라미가 찌그러지지 않는다. 이 폭을 바꾸면 Pointer의 손 움직임 기준(SAME부터 REST까지)도 같은 비율로 바꿀 것
AREA = (0.18, 0.16, 0.82, 0.79)


@dataclass
class Finger:
    """바탕화면 좌표로 옮긴 손."""
    id: int
    side: str
    cursor: np.ndarray
    pinching: bool
    ready: bool = True          # 손을 세우고 있는지. 자판을 치거나 내려놓은 손은 마우스를 잡지 못한다
    visible: bool = True
    right: bool = False         # 엄지와 새끼를 붙임
    gap: float = 1.0            # 엄지와 검지의 간격
    little: float = 1.0         # 엄지와 새끼의 간격
    hand: np.ndarray = None     # 늦추지 않은 손의 자리. 밀기(스크롤)와 벌리기(확대)에 쓴다
    near: float = 0.0
    drag: bool = False          # 엄지와 중지를 붙임
    middle: float = 1.0         # 엄지와 중지의 간격

    def __post_init__(self):
        self.hand = self.cursor if self.hand is None else self.hand


class Fingers:
    """카메라 화면의 손을 바탕화면의 손으로 바꾼다.

    - 손끝이 아니라 손마디(검지와 중지가 시작하는 곳)로 가리킨다. 손가락을 모아도 거의 움직이지 않는다.
    - 천천히 움직이면 포인터는 더 천천히 움직여 작은 것도 맞힐 수 있고, 빨리 움직이면 그대로 따라간다(PRISM, Adaptive Pointing의 방식).
    - 손가락을 모으거나 떼는 동안에는 포인터를 거의 세운다. 손을 옮기는 중에는 세우지 않는다. 움직이는 손은 모양이 흔들려 보여서,
      그때도 세우면 포인터가 손을 따라가지 못한다(2026-12-30 녹화에서 옮기는 장면의 절반이 0.2배에 묶여 있었다).
    - 손이 조작 구역의 가장자리에서 바깥쪽으로 움직이면, 손이 구역 끝에 닿을 때 포인터도 화면 끝에 닿도록 더 많이 움직인다.
      천천히 움직이면 포인터가 손보다 뒤처져, 그대로 두면 손이 카메라 끝까지 가도 화면 끝에 닿지 못한다.
      손이 멈추면 포인터도 멈춘다. 저절로 움직이면 가장자리의 작은 버튼을 겨눌 수 없다.
    """

    PEN = 0.8                           # 펜으로 그리는 동안의 비율. 늘 같아야 손이 그린 모양 그대로 그려진다
    SLOW, SLOWER = 0.3, 0.2             # 천천히 움직일 때, 손가락을 모으거나 떼는 동안의 비율
    STEADY, FAST = 0.08, 0.3            # 이보다 느리면 SLOW, 빠르면 그대로(1초에 화면 폭의 몇 배)
    TIED = 0.08, 0.20                   # 손가락을 모으거나 떼느라 포인터를 세우는 것은 손이 앞의 빠르기보다 느릴 때만. 뒤의 빠르기부터는 세우지 않는다
    EDGE, END, MOST = 0.12, 0.98, 5.0   # 가장자리로 보는 폭, 손이 여기까지 오면 포인터는 화면 끝(화면의 비율), 가장 크게 키우는 배율
    PLAY = 0.006                        # 이보다 작게 오가는 것은 떨림으로 보고 키우지 않는다. 바깥쪽 떨림만 커지면 포인터가 조금씩 밀려난다

    def __init__(self, size):
        self.size, self._hands, self.pen = np.array(size, float), {}, False       # pen: 펜으로 그리는 중

    def put(self, i, p):
        """포인터를 p에 놓는다. 손은 거기서부터 이어서 움직인다."""
        if i in self._hands:
            self._hands[i]["at"] = np.array(p, float)

    def __call__(self, hands, view, t):
        out, lo, hi, wide = [], np.array(AREA[:2]), np.array(AREA[2:]), self.size[0]
        for h in hands:
            palm = palm_size(h.points)
            s = self._hands.setdefault(h.id, dict(calm=OneEuro(1.0, 7.0), hand=None, at=None, gap=h.pinch_ratio, little=h.little, middle=h.middle, t=t, pace=0.0, turn=0.0, play=None))
            q = s["calm"]((h.points[[5, 9], :2].mean(0) / view)[None], t)[0]
            q = (q - lo) / (hi - lo) * (self.size - 1)
            dt, u = t - s["t"], q / (self.size - 1)
            was = u if s["play"] is None else s["play"]
            s["play"] = np.clip(was, u - self.PLAY, u + self.PLAY)      # 떨림을 뺀 손의 자리
            if s["hand"] is None:
                s["at"] = np.clip(q, 0, self.size - 1)
            elif dt > 0:
                step = q - s["hand"]
                far = np.linalg.norm(step) / wide
                s["pace"] += min(dt / 0.08, 1) * (far / dt - s["pace"])
                s["turn"] = 0.5 * s["turn"] + 0.5 * max(abs(h.pinch_ratio - s["gap"]), abs(h.little - s["little"]), abs(h.middle - s["middle"]) * h.drag) / dt
                k = np.clip((s["pace"] - self.STEADY) / (self.FAST - self.STEADY), 0, 1)
                gain = self.SLOW + (1 - self.SLOW) * k
                if self.pen and (h.pinching or h.right):
                    gain = self.PEN
                elif h.right:
                    gain = 0.0
                elif s["turn"] > 0.8 and min(h.pinch_ratio, h.little, h.middle if h.drag else 1.0) < 0.7:
                    gain += (min(gain, self.SLOWER) - gain) * float(np.clip((self.TIED[1] - s["pace"]) / (self.TIED[1] - self.TIED[0]), 0, 1))
                move, at = s["play"] - was, s["at"] / (self.size - 1)
                s["at"] = s["at"] + gain * step
                if not (h.pinching or h.right) and gain > self.SLOWER:       # 누르는 자리가 밀리지 않게 손가락을 모으는 동안에는 하지 않는다
                    # 가는 쪽으로 손이 이미 온 만큼과 포인터가 화면 끝까지 남은 만큼(화면의 비율)
                    gone, left = np.where(move > 0, (was, 1 - at), (1 - was, at))
                    need = np.clip(left / np.maximum(self.END - self.PLAY - gone, 0.02), 0, self.MOST)
                    s["at"] += np.where(gone > 1 - self.EDGE, np.maximum(need - gain, 0), 0) * move * (self.size - 1)
                if gain > 0.9 and not (self.pen and h.pinching):       # 늦춘 만큼 벌어진 거리는 빨리 움직일 때 표 나지 않게 되찾는다
                    s["at"] += (q - s["at"]) * (1 - np.exp(-4 * far))
                s["at"] = np.clip(s["at"], 0, self.size - 1)
            s.update(hand=q, t=t, gap=h.pinch_ratio, little=h.little, middle=h.middle)
            up = h.points[0, 1] - h.points[9, 1] > 0.25 * palm
            out.append(Finger(h.id, h.side, s["at"].copy(), h.pinching, bool(up), h.visible, h.right, h.pinch_ratio, h.little, q.copy(), h.near, h.drag, h.middle))
        self._hands = {h.id: self._hands[h.id] for h in hands}
        return out


class Wheel:
    """휠 칸을 고르게 내보낸다. 손의 자리는 카메라 장면마다(약 0.04초) 뭉텅이로 오므로, 그 사이에 나누어 보내야 화면이 매끄럽게 흐른다."""

    SLIDE, SLOW, FAST = 0.45, 5.0, 90.0         # 미끄러짐이 줄어드는 시간(초), 멈추는 빠르기와 가장 빠른 빠르기(칸/초)

    def __init__(self, mouse):
        self.mouse, self.lock, self.live = mouse, threading.Lock(), False
        self.hold = getattr(mouse, "hold", contextlib.nullcontext)
        self.stop()

    def stop(self):
        with self.lock:
            self.want, self.at, self.rate, self.pace, self.sent = np.zeros(2), np.zeros(2), np.zeros(2), None, np.zeros(2)

    @property
    def gliding(self):
        return self.pace is not None

    def push(self, step, over=0.04, now=False):
        """step(칸 수, 가로와 세로)만큼 over초에 걸쳐 민다. now: 기다리지 않고 바로."""
        with self.lock:
            self.want = self.at + np.clip(self.want + step - self.at, -8, 8)
            if now:
                self.at = self.want.copy()
            self.rate = np.abs(self.want - self.at) / max(over, 1e-3)
            self._send()

    def glide(self, pace):
        """손을 뗀 빠르기(칸/초)로 미끄러지기 시작한다."""
        with self.lock:
            self.pace = np.clip(pace, -self.FAST, self.FAST)

    def tick(self, dt):
        with self.lock:
            if self.pace is not None:
                self.want = self.want + self.pace * dt
                self.rate = np.maximum(self.rate, np.abs(self.pace) * 1.5)
                self.pace = self.pace * np.exp(-dt / self.SLIDE)
                if np.abs(self.pace).max() < self.SLOW:
                    self.pace = None
            self.at = self.at + np.clip(self.want - self.at, -self.rate * dt, self.rate * dt)
            self._send()

    def _send(self):
        for k, (less, more) in enumerate(((7, 6), (5, 4))):             # X11의 휠 버튼. 4 위, 5 아래, 6 왼쪽, 7 오른쪽
            left = self.at[k] - self.sent[k]
            n = int(left + np.sign(left) * 1e-6)
            self.sent[k] += n
            for _ in range(abs(n)):
                with self.hold():
                    self.mouse.button(True, more if n > 0 else less)
                    self.mouse.button(False, more if n > 0 else less)

    def start(self):
        """카메라와 따로 1초에 120번 움직인다."""
        self.live = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        last = time.perf_counter()
        while self.live:
            time.sleep(1 / 120)
            now = time.perf_counter()
            self.tick(min(now - last, 0.05))
            last = now

    def close(self):
        if self.live:
            self.live = False
            self._thread.join(1)


class Pointer:
    """한 손이 마우스를 잡는다. 엄지와 검지를 붙인 것을 아이패드 화면에 손가락을 댄 것으로 본다.

    붙였다 떼기: 누르기(두 번이면 두 번 누르기) · 붙이고 밀기: 스크롤. 빠르게 밀고 떼면 미끄러지고, 다시 붙이면 멈춘다
    밀기와 끌기는 빠르기로 가른다. 천천히 흐르는 손(DRIFT)은 멈춘 것으로 본다
    엄지와 중지 붙이기: 붙인 동안 바로 끌기. 검지로 붙이고 HOLD초 머문 뒤 움직이기: 이것도 끌기(창의 제목 줄에서는 머물지 않아도 된다) · 두 손을 붙이고 벌리기: 확대, 모으기: 축소 · 엄지와 새끼 붙이기: 오른쪽 누르기
    화면 맨 아래에 붙이고 위로 밀기: 바탕화면 보기(위에서 멈추면 열린 창 모두 보기), 옆으로 밀기: 앞서 쓰던 창
    """

    BACK = 0.35, 0.1    # 손가락을 모으기 시작한 때를 찾아 거기서 가리키던 곳을 누른다. 이보다 더 거슬러 가지는 않는다(초. 뒤는 중지로 끌 때. 목표로 다가가면서 모으므로 더 거슬러 가면 목표 밖을 잡는다)
    DROP = 0.1          # 중지로 끌다 놓을 때는 손가락을 벌리기 시작한 자리에 놓는다. 벌리면서 손이 지나간 만큼 밀리지 않게. 이보다 더 거슬러 가지는 않는다(초)
    TWICE = 0.5         # 이 안에 다시 모으면 같은 자리를 한 번 더 누른다(두 번 누르기)
    AGAIN = 0.35        # 그보다 빨리 다시 모으면 바로 누른다. 두 번 톡톡 하고 붙인 채 움직이면 글자를 이어서 고른다
    SAME = 0.034, 0.017 # 다시 누르는 것으로 볼 손의 움직임(화면 폭의 비율). AGAIN초 안, 그 뒤. 포인터는 손보다 느려서 포인터로 재면 옮겨 가 누른 것도 앞 자리로 되돌아간다
    QUIET = 1.0         # 진짜 마우스를 움직이면 이만큼 손을 쉰다
    # 붙이고 멈춘 손도 0.4초에 화면 폭의 3~5%는 흐른다(2026-12-30 점검에서 잰 값). 그래서 움직인 거리가 아니라 빠르기로 가른다
    HOLD, SLOP = 0.3, 0.025             # 이만큼 머물면 끌기. 흐르는 것을 빼고 화면 폭의 이만큼 앞서 나가면 밀기
    DRIFT, FAR = 0.045, 0.050           # 이보다 느린 것은 흐르는 것(1초에 화면 폭의 몇 배). 느려도 이만큼 가면 밀기(화면 폭의 비율)
    REST = 0.2, 0.028, 0.20             # 첫째 시간 동안 둘째 거리보다 적게 움직였고 지금 셋째 빠르기보다 느리면 멈춘 것. 막 끌기 시작한 손도 들어가게 넉넉히 둔다
    LOW = 0.965, 0.15, 1.2              # 화면 끝 동작: 포인터가 화면 높이의 이 아래에, 이만큼 머문 뒤에 붙였을 때만. 밀기를 마친 지 셋째 시간이 안 됐으면 이어 미는 것이다
                                        # 길게 위로 밀려는 손은 먼저 내려가서 붙이므로 포인터가 맨 아래에 닿아 있다(2026-12-30 점검의 밀기 차례에서 37번 중 8번)
    LOOSE = 0.010                       # 끌기에서 포인터가 이만큼 움직이기 전에는 누른 자리에 둔다. 길게 누른 것이 끌기가 되지 않게
    BLINK = 0.05                        # 이보다 짧게 붙은 것은 빠르게 움직이다 잘못 본 것이라 누르지 않는다(초)
    NOTCH = 32.0                        # 휠 한 칸에 해당하는 픽셀
    OPENING, PART = 0.1, 0.15           # 손가락 사이가 뒤의 시간(초) 안에 앞의 값만큼 벌어지면 떼는 중이다. 그때 손이 흔들리는 것은 밀기로 보지 않는다. 벌어진 채 머물면 번져 보인 것이라 그동안 간 거리를 마저 민다
    ONWARD = 0.15                       # 떼는 중으로 보여도 밀던 쪽으로 이보다 빠르게(1초에 화면 폭의 몇 배) 가는 손은 아직 미는 것이다
    TURN = 0.5, 0.08, 3.0               # 밀면서 첫째 시간 동안 다른 쪽으로 둘째 거리(화면 폭의 비율) 넘게, 밀던 쪽의 셋째 배 넘게 가면 그쪽으로 바꿔 민다
    ZOOM = 0.13, 0.05   # 두 손 사이가 앞의 비율만큼, 또는 화면 폭의 뒤 비율만큼 변할 때마다 한 칸 확대·축소. 카메라에 가까이 앉으면 손끝을 맞대도 손마디 사이가 화면 폭의 3/4이라 비율로는 거의 변하지 않는다
    AJAR = 0.5          # 두 손으로 확대하는 동안에는 간격이 이보다 좁으면 SKIP초까지 붙어 있는 것으로 본다. 빨리 벌리는 손은 손끝이 번져 떨어져 보인다
    BOTH = 0.8          # 다른 손도 세우고 있으면 끌기로 넘어가기 전에 이만큼 기다린다. 확대하려는 두 손은 조금 어긋나게 붙는다
    SKIP, PAIR = 0.3, 1.5       # 확대하는 동안 한 손이 앞의 시간만큼 떨어져 보인 것은 봐주고, 뒤의 시간 안에 다시 붙으면 이어서 확대한다

    def __init__(self, mouse, width, put=lambda i, p: None, height=None, wheel=None, grip=lambda p: False):
        """grip(p): p가 창의 제목 줄처럼 밀어 볼 것이 없고 끌기만 하는 자리인지."""
        self.mouse, self.width, self.put, self.height, self.wheel, self.grip = mouse, width, put, height, wheel or Wheel(mouse), grip
        self.id, self.mode = None, None         # mode: None, 댐, 스크롤, 끌기, 두 손, 확대, 아래 끝, 끝남
        self._path, self._was, self._let, self._last, self._quiet = deque(maxlen=60), {}, None, None, -1e9
        self._t, self._clicked, self._held = 0.0, False, False
        self._since, self._sent = {}, 0         # 손마다 붙인 때, 이번에 붙인 동안 보낸 칸 수
        self._joined, self._before = -1e9, None # 두 손이 된 때, 그 전에 하던 일
        self._middle, self._dragged = False, {} # 중지로 끄는 중인지, 앞 장면에서 손마다 중지를 붙이고 있었는지
        self._slid, self._low = -1e9, False     # 밀기를 마친 때, 화면 끝 동작을 할 수 있게 붙였는지
        self._pair, self._both, self._zoomed = set(), -1e9, -1e9        # 함께 붙인 두 손, 마지막으로 함께 붙어 있던 때, 그때가 확대하는 중이었으면 그때

    @property
    def down(self):
        """손가락을 붙이고 있는지."""
        return self.mode is not None

    @property
    def label(self):
        """손 옆에 보일 말."""
        return {"스크롤": "스크롤" if self._sent else "", "끌기": "끌기", "확대": "확대·축소", "아래 끝": "위로: 바탕화면"}.get(self.mode, "")

    def _move(self, p):
        self._last = self.mouse.move(p)         # 화면 끝에서 잘린 자리를 기억해야 사람이 움직인 것으로 착각하지 않는다
        self.place = np.array(p, float)

    def release(self):
        if self._held:
            self.mouse.button(False)
        if self.mode == "스크롤" and self._sent:
            self._slid = self._t
        self._held, self.mode, self._middle = False, None, False

    def _aimed(self, t, k=2):
        """손가락을 모으기 시작했을 때 가리키던 곳. k: 2는 검지, 3은 새끼, 4는 중지."""
        path = list(self._path)
        i = len(path) - 1
        while i > 0 and t - path[i - 1][0] <= self.BACK[k == 4] and path[i - 1][k] > path[i][k] - 0.03:
            i -= 1
        first = path[i][1]
        if np.linalg.norm(first - path[-1][1]) > 0.04 * self.width:     # 움직이면서 모았다. 너무 옛날 자리는 쓰지 않는다
            return next((p for s, p, *_ in reversed(path) if t - s >= 0.08), first)
        return first

    def _opened(self, t):
        """중지로 끌던 손가락을 벌리기 시작했을 때 가리키던 곳."""
        path = [(s, p, min(gap, middle)) for s, p, gap, _, middle in self._path]
        i = len(path) - 1
        while i > 0 and t - path[i - 1][0] <= self.DROP and path[i - 1][2] < path[i][2]:
            i -= 1
        return path[i][1]

    def update(self, fingers, t, busy=()):
        """busy: 버튼이나 물체를 잡고 있는 손 id."""
        by_id = {f.id: f for f in fingers}
        squeezed = [f for f in fingers if f.pinching and self._was.get(f.id) is False and f.id not in busy]
        self._was = {f.id: f.pinching for f in fingers}
        gripped = [f for f in fingers if f.drag and self._dragged.get(f.id) is False and f.id not in busy]
        self._dragged = {f.id: f.drag for f in fingers}
        self._since = {f.id: t if f in squeezed else self._since.get(f.id, -1e9) for f in fingers}
        self._dt, self._t = min(max(t - self._t, 0.0), 0.1), t
        if not self.wheel.live:                 # 따로 도는 휠이 없으면 여기서 움직인다
            self.wheel.tick(self._dt)
        if self.id not in by_id or (self.id in busy and not self.down):
            self.release()
            self.id = None
        if not self.down:
            new = next((f for f in squeezed + gripped if f.ready and f.id != self.id), None)      # 다른 손이 누르면 그 손이 마우스를 잡는다
            if new is None and self.id is None:
                new = next((f for f in fingers if f.ready and not f.pinching and not f.drag and f.id not in busy), None)
            if new is not None:
                self.id, self._clicked = new.id, new.right      # 이미 새끼를 붙이고 있던 손은 누르려는 것이 아니다
                self._path.clear()
        if self.id is None:
            return
        f = by_id[self.id]
        self._path.append((t, f.cursor, f.gap, f.little, f.middle))
        if self.down:
            self._touching(f, by_id, busy, t)
            return
        here = self.mouse.where()
        if self._last is not None and np.abs(here - self._last).max() > 3:
            self._quiet, self._last = t + self.QUIET, here          # 사람이 진짜 마우스를 움직였다
            self.wheel.stop()
        if t < self._quiet:
            return
        near = (self._let is not None and t - self._let[0] < self.TWICE
                and np.linalg.norm(f.hand - self._let[2]) < self.SAME[t - self._let[0] >= self.AGAIN] * self.width)
        if f in gripped:
            self.wheel.stop()
            self._from, self._let, self._middle = np.array(self._aimed(t, 4), float), None, True
            self._move(self._from)
            self._grab(f)
        elif f in squeezed:
            stopped = self.wheel.gliding or t - self._zoomed < self.SKIP        # 미끄러짐을 멈추거나 확대를 이어 가려고 붙인 것
            self.wheel.stop()
            self._from = np.array(self._let[1] if near else self._aimed(t), float)
            deep, rest, after = self.LOW
            self._low = bool(self.height) and t - self._slid > after and self._from[1] > deep * self.height and all(p[1][1] > deep * self.height for p in list(self._path)[:-1] if t - p[0] <= rest)
            self._first = self._let[2] if near else f.hand.copy()        # 이어서 누르는 동안 손이 조금씩 옮겨 간 것도 처음 자리부터 잰다
            self._move(self._from)
            self.put(f.id, self._from)          # 원과 마우스가 같은 자리에서 이어서 움직이게
            self.mode, self._pressed, self._start, self._stopped, self._sent = "댐", t, f.hand.copy(), stopped, 0
            if near and not stopped and t - self._let[0] < self.AGAIN:      # 두 번째는 닿자마자 누른다. 뗄 때까지 기다리면 두 번 누르기로 치지 않는 프로그램이 많다
                self.mouse.button(True)
                self.mode, self._held, self._moving = "끌기", True, False
            self._trail, self._axis, self._drift = deque([(t, f.hand.copy())], maxlen=30), np.zeros(2), f.hand.copy()
        elif self.wheel.gliding:           # 미끄러지는 동안에는 마우스를 그 창 위에 둔다
            pass
        elif f.right:
            if not self._clicked:
                self._move(self._aimed(t, 3))
                self.put(f.id, self.place)
                self.mouse.button(True, 3)
                self.mouse.button(False, 3)
        elif not near and not f.pinching and not f.drag:
            self._move(f.cursor)
        self._clicked = f.right

    def _span(self, a, b):
        """두 손 사이를 확대 칸 수로. 가까우면 비율로, 멀면 거리로 잰다."""
        wide, turn = max(np.linalg.norm(a.hand - b.hand), 1.0), self.ZOOM[1] / self.ZOOM[0] * self.width
        return np.log(wide / turn) / self.ZOOM[0] if wide < turn else (wide - turn) / (self.ZOOM[1] * self.width)

    def _ajar(self, f, t):
        """확대하던 두 손 가운데 하나가 잠깐 떨어져 보이는 것인지."""
        return self.mode in ("두 손", "확대") and f.id in self._pair and f.gap < self.AJAR and t - self._both < self.SKIP and self._both - self._joined >= self.BLINK

    def _parting(self, f, t):
        """미는 손이 손가락을 떼는 중인지."""
        if f.gap <= min(p[2] for p in self._path if t - p[0] <= self.PART) + self.OPENING:
            return False
        end = self._trail[-1]
        old = next((v for v in self._trail if end[0] - v[0] <= 0.12), end)
        going, step = (end[1] - old[1]) @ self._axis, (f.hand - end[1]) @ self._axis
        fast = self.ONWARD * self.width             # 밀던 빠르기도 이만큼은 되어야 한다. 다 밀고 되돌아오며 떼는 손은 막 방향이 바뀌어 느리다
        return not (going * step > 0 and abs(step) > fast * (t - end[0]) and abs(going) > fast * (end[0] - old[0]))

    def _turned(self, f, t):
        """미는 방향을 바꿨으면 새 방향으로 간 거리."""
        gone = f.hand - next((p for s, p in self._trail if t - s <= self.TURN[0]), f.hand)
        across = self._axis[::-1]
        if abs(gone @ across) > max(self.TURN[1] * self.width, self.TURN[2] * abs(gone @ self._axis)):
            self._axis = across
            return gone
        return None

    def _grab(self, f):
        """마우스 버튼을 누른 채 끌기 시작한다."""
        self.put(f.id, self._from)
        self.mouse.button(True)
        self.mode, self._held, self._moving = "끌기", True, False

    def _pull(self, f):
        """누른 채 옮긴다."""
        self._moving = self._moving or np.linalg.norm(f.cursor - self._from) > self.LOOSE * self.width
        if self._moving:
            self._move(f.cursor)

    def _touching(self, f, by_id, busy, t):
        """붙이고 있는 동안."""
        if f.drag and not self._middle and (self.mode in ("댐", "끌기") or self.mode == "스크롤" and not self._sent):       # 검지인 줄 알았는데 중지였다
            self._middle = True
            if not self._held:
                self._grab(f)
        if self._middle:
            if f.drag:
                self._pull(f)
            else:
                if self._moving:
                    self._move(self._opened(t))
                self.release()
            return
        moved, last = f.hand - self._start, self._trail[-1][1]
        firm = f.pinching and not (self.mode == "스크롤" and self._parting(f, t))
        if firm:
            self._trail.append((t, f.hand.copy()))
        if not f.pinching and not self._ajar(f, t):
            end = self._trail[-1]               # 손가락을 떼기 시작하기 전까지의 빠르기
            old = next((v for v in self._trail if end[0] - v[0] <= 0.12), end)
            pace = (end[1] - old[1]) * self._axis / (end[0] - old[0]) if end[0] - old[0] > 0.02 and t - end[0] < 0.2 else np.zeros(2)
            flick = self.mode == "스크롤" and np.abs(pace).max() > 0.28 * self.width and pace @ moved > 0       # 다 밀고 되돌아오며 떼는 손이 화면을 거꾸로 미끄러뜨리지 않게
            short = self._sent == 0 and t - self._pressed < self.HOLD + 0.1         # 짧게 누르다 손이 조금 밀린 것
            if (self.mode == "댐" or self.mode in ("스크롤", "두 손") and short) and not flick:
                if not self._stopped and t - self._pressed >= self.BLINK:           # 멈추거나 이어 가려고 붙인 것은 누르기가 아니다
                    self.mouse.button(True)
                    self.mouse.button(False)
                    self._let = t, self.place, self._first
            elif self.mode == "끌기":
                self._let = t, self.place, f.hand.copy() if self._moving else self._first
            elif flick:
                self.wheel.glide(pace / self.NOTCH)
            elif self.mode == "아래 끝" and -moved[1] > 0.06 * self.width:
                self.mouse.key("Super_L", "d")
            self.release()
            return
        # 다른 손도 비슷한 때에 새로 붙였을 때만 두 손 동작이다. 우연히 모아 쥐고 있는 손 때문에 누르기가 막히지 않게
        others = [o for o in by_id.values() if o.id != f.id and o.visible and o.id not in busy]
        shut = [o for o in others if f.visible and (o.pinching or self._ajar(o, t))]          # 한 손의 번호가 바뀔 때는 둘 가운데 하나만 보인다. 그것을 두 손으로 보지 않는다
        again = [o for o in shut if {f.id, o.id} == self._pair and t - self._zoomed < self.PAIR]
        other = next(iter(again), None) or next((o for o in shut if o.ready and self._since[o.id] > self._pressed - 0.6), None)
        if other is not None and (self.mode in ("댐", "스크롤") or self.mode == "끝남" and again):
            self._before, self._joined = self.mode, t       # 두 손이 되기 전에 하던 일과 두 손이 된 때
            self.mode, self._pair, self._both = "확대" if again else "두 손", {f.id, other.id}, t
            self._wide = self._span(f, other)
            if again:                           # 다시 붙이면서 마우스가 한 손 쪽으로 갔다. 확대하던 두 손 사이로 되돌린다
                self._move((other.cursor + f.cursor) / 2)
        elif self.mode in ("두 손", "확대"):
            if other is None or other.id not in self._pair:
                if self.mode == "두 손" and self._both - self._joined < self.BLINK and any(o.id in self._pair and not o.pinching for o in others):
                    self.mode = self._before        # 한두 장면만 붙어 보인 것은 잘못 본 것이다. 하던 일을 이어 간다
                elif t - self._both > self.SKIP:
                    self.mode = "끝남" if self.mode == "확대" or t - self._pressed > self.HOLD else "댐"
                return
            if f.pinching and other.pinching:
                self._both = t
            steps = int(self._span(f, other) - self._wide)
            if steps:
                if self.mode == "두 손":
                    self.mode = "확대"
                    self._move((other.cursor + f.cursor) / 2)
                self._wide += steps
                self._sent += 1
                self.mouse.zoom(int(np.clip(steps, -3, 3)))
            self._zoomed = self._both if self.mode == "확대" else self._zoomed
        elif self.mode == "댐":
            gone, ahead, low = np.linalg.norm(moved), f.hand - self._drift, self._low
            self._drift = self._drift + ahead * min(self.DRIFT * self.width * self._dt / max(np.linalg.norm(ahead), 1e-6), 1)
            swing = max(np.linalg.norm(f.hand - p) for s, p in self._trail if t - s <= self.REST[0])        # 되돌아온 손을 멈춘 것으로 보지 않게 가장 멀었던 자리로 잰다
            slid = np.linalg.norm(f.hand - self._drift) > self.SLOP * self.width or gone > (self.SLOP if low else self.FAR) * self.width
            if slid and not low and self.grip(self._from):
                self._grab(f)
            elif slid:
                self._axis = np.array([1.0, 0.0] if abs(moved[0]) > 1.3 * abs(moved[1]) else [0.0, 1.0])
                self.mode = "아래 끝" if low else "스크롤"
                if self.mode == "스크롤":       # 밀기로 알아본 때 바로 한 칸. 여기까지 온 거리를 버리면 늦게 따라오는 것처럼 느껴진다
                    self._sent += 1
                    self.wheel.push(np.sign(moved) * self._axis, now=True)
                    self.wheel.push(moved * self._axis / self.NOTCH - np.sign(moved) * self._axis, over=0.08)      # 알아보기까지 온 거리도 마저 보낸다
            elif t - self._pressed >= (self.BOTH if any(o.ready and not o.pinching for o in others) else self.HOLD) and swing < self.REST[1] * self.width and np.linalg.norm(f.hand - last) < self.REST[2] * self.width * max(self._dt, 1e-3):
                self._grab(f)
        elif self.mode == "스크롤":
            if firm:
                gone = self._turned(f, t)
                self.wheel.push((f.hand - last if gone is None else gone) * self._axis / self.NOTCH, over=self._dt if gone is None else 0.08)
        elif self.mode == "아래 끝":
            still = next((v for v in self._trail if t - v[0] <= 0.35), self._trail[-1])
            if abs(moved[0]) > 0.1 * self.width and abs(moved[0]) > 1.5 * abs(moved[1]):
                self.mouse.key("Alt_L", "Tab")
                self.mode = "끝남"
            elif -moved[1] > 0.1 * self.width and t - still[0] > 0.3 and np.linalg.norm(f.hand - still[1]) < 0.015 * self.width:
                self.mouse.key("Super_L")
                self.mode = "끝남"
        elif self.mode == "끌기":
            self._pull(f)


# ---- 그리기 ----

def paint(img, cover, panel, scene, fingers, note="", recording=False, doing=(None, ""), rings={}, told=None):
    """투명한 층에 버튼, 물체, 손 표시를 그린다. doing: (손 id, 하고 있는 일). rings: 지우개로 보일 손 {id: 반지름}. told: 알림 상자에 적을 (제목, 내용). 그린 상자들을 돌려준다."""
    H, W = cover.shape
    u, boxes = H / 720, []
    held = {id(i) for i in scene.grabs.values()}
    for item in scene.items:
        color = AMBER if id(item) in held else CYAN
        if item.kind == "mesh":
            _mesh(img, item, color, cover)
            r = 0.75 * item.size[0] * item.scale + 4            # 구르면 모서리가 원 밖으로 나온다
            boxes.append((*(item.center - r), *(item.center + r)))
        else:
            _picture(img, item, color, cover)
            r = np.linalg.norm(item.size * item.scale) / 2 + 5
            boxes.append((*(item.center - r), *(item.center + r)))
    if scene.holding_mesh():
        x, y, w, h = (int(v) for v in scene.trash)
        near = any(scene.in_trash(f.cursor) for f in fingers if f.id in scene.grabs)
        cv2.rectangle(img, (x, y), (x + w, y + h), RED if near else (40, 30, 20), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), RED, 2)
        cv2.rectangle(cover, (x, y), (x + w, y + h), 220, -1)
        text(img, "여기에 놓으면 치우기", (x + w / 2, y + h / 2), int(20 * u), WHITE, True)
        boxes.append((x - 2, y - 2, x + w + 3, y + h + 3))
    if panel.buttons:
        _panel(img, panel, cover)
        boxes += [(int(x) - 3, int(y) - 3, int(x + w) + 4, int(y + h) + 4) for x, y, w, h in (b.rect for b in panel.buttons)]
    if note or recording:
        s = "● 녹화 중" + (f" · {note}" if note else "") if recording else note
        px = int(16 * u)
        w, y = int(len(s) * px * 1.02 + 24), int(H - 60 * u)
        x = (W - w) // 2
        cv2.rectangle(img, (x, y), (x + w, y + int(30 * u)), (40, 30, 20), -1)
        cv2.rectangle(cover, (x, y), (x + w, y + int(30 * u)), 215, -1)
        text(img, s, (W / 2, y + 15 * u), px, AMBER if note else WHITE, True)
        boxes.append((x - 1, y - 1, x + w + 2, y + int(30 * u) + 2))
    if told:
        boxes.append(card(img, told, cover))
    for f in fingers:
        if not f.visible:
            continue
        x, y = (int(v) for v in f.cursor)
        held = f.pinching or f.right or f.drag
        ring = f.id in rings
        r, color = int(rings[f.id] if ring else (9 if held else 23 - 12 * f.near) * u), AMBER if held else WHITE if ring else CYAN if f.ready else (150, 150, 150)
        cv2.circle(img, (x, y), r + 3 * (not ring), color, max(int(9 * u), 6) if ring else -1)       # 큰 지우개 밑의 버튼은 그대로 보이게
        cv2.circle(cover, (x, y), r, 230, -1 if held and not ring else max(int(3 * u), 2), cv2.LINE_AA)
        boxes.append((x - r - 5, y - r - 5, x + r + 6, y + r + 6))
        s = (doing[1] if f.id == doing[0] else "") or ("오른쪽" if f.right and f.ready else "")
        if s:
            w, tall = int((18 * len(s) + 10) * u), int(26 * u)
            x0, y0 = min(x + r + 8, W - w - 2), min(max(y - tall // 2, 0), H - tall - 1)
            cv2.rectangle(img, (x0, y0), (x0 + w, y0 + tall), (40, 30, 20), -1)
            cv2.rectangle(cover, (x0, y0), (x0 + w, y0 + tall), 215, -1)
            text(img, s, (x0 + w / 2, y0 + tall / 2), int(17 * u), WHITE, True)
            boxes.append((x0 - 1, y0 - 1, x0 + w + 2, y0 + tall + 2))
    return boxes


class Desk:
    """바탕화면 조작 한 벌."""

    def __init__(self):
        self.screen = Screen()
        try:
            self.layer, self.mouse = Overlay(self.screen), Mouse(self.screen)
        except Exception:
            self.screen.close()
            raise
        self.size = self.screen.w, self.screen.h
        self.fingers = Fingers(self.size)
        self.wires = Screen()           # 휠은 따로 도는 쪽에서 보내므로 연결도 따로 쓴다
        self.wheel = Wheel(Mouse(self.wires))
        self.wheel.start()
        self.pointer = Pointer(self.mouse, self.screen.w, self.fingers.put, self.screen.h, self.wheel, self.screen.title)

    def draw(self, pen):
        """펜이 찍은 화면과 그림으로 화면 전체를 덮는다(다음 show에서 보인다). None이면 걷는다.
        마우스와 자판도 이 창이 받아 뒤의 프로그램에는 가지 않는다. 창을 따로 하나 더 띄우면 GNOME이 앞뒤를 바꿔 합쳐 버튼이 가려진다."""
        self.fingers.pen = pen is not None
        layer = self.layer
        if pen is None:
            if layer.under is not None:
                layer.lay(None)
                layer.drag = None                       # 누른 채 걷으면 떼는 신호가 오지 않는다
                layer.give()
            return
        box = pen.refresh()
        if layer.under is None:
            self.pointer.release()              # 펜을 쓰는 동안 손은 마우스를 움직이지 않는다
            self.wheel.stop()
            layer.drag = 0, 0, False            # 아직 안 눌린 것을 먼저 알려야 처음 누를 때부터 그려진다
            layer.take()
        layer.lay(pen.view, box)

    def shot(self, scene):
        """버튼과 손 표시를 뺀 지금 화면(BGR). 띄워 둔 물체와 작은 화면은 나온다."""
        self.layer.begin()
        self.layer.show(paint(self.layer.img, self.layer.cover, SimpleNamespace(buttons=[]), scene, []))
        time.sleep(0.08)                        # 화면 합성기가 다시 그릴 때까지
        return self.screen.grab()

    def show(self, panel, scene, fingers, note="", recording=False, doing=None, rings={}, told=None):
        """doing: 손 옆에 보일 말 (손 id, 말). 비우면 마우스로 하고 있는 일."""
        self.layer.begin()
        boxes = paint(self.layer.img, self.layer.cover, panel, scene, fingers, note, recording, doing or (self.pointer.id, self.pointer.label), rings, told)
        if self.layer.under is None:
            self.layer.catch([(b.rect[0], b.rect[1], b.rect[0] + b.rect[2], b.rect[1] + b.rect[3]) for b in panel.buttons])
        self.layer.show(boxes)

    def close(self):
        self.pointer.release()          # 누른 채로 끝내면 마우스가 눌린 채 남는다
        self.wheel.close()
        self.draw(None)
        self.wires.close()
        self.layer.close()
        self.screen.close()
