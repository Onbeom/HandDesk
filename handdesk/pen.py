"""화면에 펜으로 그리기. 엄지와 검지를 붙인 것을 펜 끝이 화면에 닿은 것으로 본다.

- 붙이고 움직이기: 그리기 · 엄지와 새끼를 붙이고 문지르기: 지우기(닿은 획을 통째로 지운다)
- 다 그리고 떼지 않은 채 잠깐 멈추기: 곧은 선, 동그라미, 네모, 세모로 다듬기(아이패드의 '그린 뒤 누르고 있기')

펜을 들면 그때의 화면을 찍어 그 위에 그린다(freeze). 그리는 동안 뒤의 화면은 멈춰 있고 아무 영향도 받지 않는다.
획은 그리는 동안 이어서 칠하고, 떼면 떨림을 한 번 더 고른다. 손가락을 떼는 동안 손이 흔들린 꼬리는 버린다.
"""
import colorsys
from dataclasses import dataclass, field

import cv2
import numpy as np

from .crop import Crop
from .panel import Button

RED = (0.0, 0.83, 0.92)         # 색은 (색상, 채도, 명도), 모두 0~1
HUES, SHADES = 12, ((0.35, 1.0), (0.65, 1.0), (1.0, 1.0), (1.0, 0.75), (1.0, 0.5))         # 색 표: 가로는 색상, 세로는 (채도, 명도). 맨 아래 줄은 회색
MOUSE = -1                      # 진짜 마우스를 손처럼 넣을 때의 손 id
STEP = 0.1                      # 채도와 명도를 한 번에 바꾸는 만큼
SIZES = {"가늘게": 0.0026, "보통": 0.0045, "굵게": 0.009}       # 화면 폭에 대한 굵기
RUBS = {"가늘게": 0.008, "보통": 0.016, "굵게": 0.035}             # 지우개의 반지름(화면 폭의 비율)


def table():
    """색 표의 색들. 줄마다 HUES개."""
    return [(i / HUES, s, v) for s, v in SHADES for i in range(HUES)] + [(None, 0.0, 1 - i / (HUES - 1)) for i in range(HUES)]


def bgr(hsv):
    r, g, b = colorsys.hsv_to_rgb(hsv[0] or 0.0, *hsv[1:])
    return tuple(int(round(255 * c)) for c in (b, g, r))


def even(p, step):
    """점들을 step 간격으로 다시 찍는다. p: (N, 2 이상)"""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    if d[-1] < 1e-6:
        return p[:1]
    s = np.linspace(0, d[-1], max(int(np.ceil(d[-1] / step)) + 1, 2))
    return np.stack([np.interp(s, d, c) for c in p.T], 1)


def smooth(p, step, wide):
    """길이 wide만큼을 섞어 떨림을 고른다. 두 끝은 움직이지 않는다."""
    q = even(np.asarray(p, float), step)
    r = min(int(round(1.5 * wide / step)), (len(q) - 1) // 2)
    if r < 1:
        return q
    k = np.exp(-0.5 * (np.arange(-r, r + 1) * step / (wide / 2)) ** 2)
    long = np.concatenate([2 * q[0] - q[r:0:-1], q, 2 * q[-1] - q[-2:-r - 2:-1]])        # 끝을 점대칭으로 이어 끝점이 안으로 줄지 않게 한다
    out = np.stack([np.convolve(c, k / k.sum(), "valid") for c in long.T], 1)
    out[:, 2:] = q[:, 2:]
    return out


def shape(p):
    """그린 것이 곧은 선, 동그라미, 네모, 세모에 가까우면 그 모양의 점들. 아니면 None. p: (N, 2)"""
    p = np.asarray(p, float)
    q = even(p, max(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / 120, 1e-3))
    if len(q) < 12:
        return None
    long, way = np.linalg.norm(np.diff(q, axis=0), axis=1).sum(), q[-1] - q[0]
    chord = np.linalg.norm(way)
    if chord > 0.85 * long:
        side = np.abs(way[0] * (q - q[0])[:, 1] - way[1] * (q - q[0])[:, 0]) / chord
        return np.stack([q[0], q[-1]]) if side.max() < 0.09 * chord else None
    size = np.ptp(q, 0).max()
    if chord > 0.3 * size or long > 4.6 * size:        # 닫히지 않았거나 여러 바퀴 돈 것
        return None
    best = []
    (cx, cy), (a, b), turn = cv2.fitEllipse(q.astype(np.float32))
    if min(a, b) > 0.25 * max(a, b) and max(a, b) < 1.6 * size:
        if max(a, b) < 1.18 * min(a, b):               # 거의 둥글면 동그라미로
            a = b = (a + b) / 2
        s, c = np.sin(np.radians(turn)), np.cos(np.radians(turn))
        u = np.linspace(0, 2 * np.pi, 73)
        ring = np.stack([a / 2 * np.cos(u), b / 2 * np.sin(u)], 1) @ np.array([[c, s], [-s, c]]) + (cx, cy)
        best.append((_apart(q, ring), ring))
    hull = cv2.convexHull(q.astype(np.float32))
    for n in (3, 4):
        corner = next((v for v in (cv2.approxPolyDP(hull, e * long, True)[:, 0] for e in np.arange(0.02, 0.14, 0.01)) if len(v) <= n), None)
        if corner is None or len(corner) != n:
            continue
        corner = corner.astype(float)
        if n == 4:                                     # 기울기가 작으면 반듯한 네모로
            box = cv2.boxPoints(cv2.minAreaRect(q.astype(np.float32))).astype(float)
            edge = box[1] - box[0]
            lean = np.degrees(np.arctan2(edge[1], edge[0])) % 90
            if min(lean, 90 - lean) < 12:
                x0, y0 = np.percentile(q, 4, 0)
                x1, y1 = np.percentile(q, 96, 0)
                corner = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
            else:
                corner = box
        ring = np.concatenate([corner, corner[:1]])
        best.append((_apart(q, ring), ring))
    off, ring = min(best, key=lambda v: v[0], default=(1.0, None))
    return ring if off < 0.045 * size else None


def _apart(q, ring):
    """점들이 꺾은선에서 평균 얼마나 떨어졌는지."""
    a, b = ring[:-1], ring[1:]
    d = b - a
    k = np.clip(((q[:, None] - a) * d).sum(-1) / np.maximum((d ** 2).sum(-1), 1e-9), 0, 1)
    return float(np.linalg.norm(q[:, None] - a - k[..., None] * d, axis=-1).min(1).mean())


def brush(mask, p, shift=(0, 0)):
    """점마다 굵기가 있는 선을 mask(한 채널)에 칠한다. p: (N, 3) x, y, 반지름. 점 사이가 촘촘해야 한다."""
    for x, y, r in ((np.asarray(p, float) - (*shift, 0)) * 16).round().astype(int).tolist():
        cv2.circle(mask, (x, y), max(r, 8), 255, -1, cv2.LINE_AA, 4)


def around(p, size, more=3):
    """점들(x, y, 반지름)이 차지하는 상자. 화면 밖은 자른다."""
    r = p[:, 2].max() + more
    x0, y0 = np.floor(np.maximum(p[:, :2].min(0) - r, 0)).astype(int)
    x1, y1 = np.ceil(np.minimum(p[:, :2].max(0) + r, size)).astype(int)
    return int(x0), int(y0), int(max(x1, x0)), int(max(y1, y0))


def cross(a, b):
    """두 상자가 겹치는 곳. 없으면 None."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def join(*boxes):
    boxes = [b for b in boxes if b is not None and b[0] < b[2] and b[1] < b[3]]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)) if boxes else None


@dataclass(eq=False)
class Stroke:
    """다 그린 획."""
    points: np.ndarray          # (N, 3) x, y, 반지름
    color: tuple
    box: tuple
    mask: np.ndarray            # 상자 안에서 칠한 만큼


@dataclass(eq=False)
class Live:
    """그리고 있는 획."""
    color: tuple
    size: float
    raw: list = field(default_factory=list)     # (시각, x, y, 간격)
    path: list = field(default_factory=list)    # 칠한 점들 (x, y, 반지름)
    mask: np.ndarray = None                     # 굳은 부분(화면 크기)
    tail: np.ndarray = None                     # 아직 바뀔 끝부분
    low: float = 1.0
    still: tuple = None                         # (멈춘 시각, 자리)
    fixed: np.ndarray = None                    # 모양으로 다듬은 점들
    lost: float = None                          # 손가락이 떨어진 것으로 보이기 시작한 때


class Pen:
    """찍은 화면 한 장과 그 위의 그림. view가 보일 화면이다."""

    REJOIN = 0.12               # 이보다 짧게 떨어졌다 붙으면 추적이 잠깐 놓친 것으로 보고 이어 그린다(초)
    OPENING = 0.08              # 가장 붙었을 때보다 손가락이 이만큼 벌어졌으면 떼는 중이다
    PAUSE, SPOT = 0.6, 0.008    # 이만큼 멈춰 있으면 모양을 다듬는다. SPOT: 멈춘 것으로 보는 폭(화면 폭의 비율)
    CALM = 0.012                # 다 그린 획을 고르는 길이(화면 폭의 비율)
    JUMP = 3.0                  # 이보다 빨리 움직였으면 추적이 다른 손으로 튄 것으로 보고 거기서 끊는다(1초에 화면 폭의 몇 배)
    BLINK = 0.06                # 이보다 짧게 닿은 것은 잘못 읽은 것으로 보고 버린다(초)
    CRUMB = 48                  # 지우고 남은 것이 이보다 옅으면 부스러기로 보고 치운다(0~255)

    def __init__(self, size, hsv=RED, thick="보통"):
        self.size, self.hsv, self.thick, self.wide = (int(size[0]), int(size[1])), tuple(hsv), thick, "보통"
        self.tool = "draw"      # draw: 펜, rub: 지우개(문지른 자리만), whole: 획 지우개(닿은 획을 통째로)
        self.back = self.picture = self.crop = None                             # 찍은 화면, 그림까지 얹은 것, 범위 고르기
        self.strokes, self.past, self.live, self.rubbing = [], [], {}, {}       # past: 되돌릴 획 목록들
        self.dirty, self._was, self.choosing = None, {}, False                  # choosing: 색 표를 열어 둠

    @property
    def empty(self):
        return not self.strokes and not self.live

    @property
    def now(self):
        """지금 고른 색(BGR)."""
        return bgr(self.hsv)

    @property
    def view(self):
        return self.crop.view if self.crop else self.picture

    def freeze(self, picture):
        """이 화면 위에 그리기 시작한다. 앞서 그리던 것은 치우되 되돌리기로 다시 꺼낼 수 있다."""
        self.lift()
        self.clear()
        self.back, self.picture, self.crop, self.choosing = picture, picture.copy(), None, False
        self.dirty = (0, 0, *self.size)

    def shoot(self):
        """그림까지 찍어 범위 고르기로 넘어간다."""
        self.lift()
        self.refresh()
        self.crop, self.choosing = Crop(self.picture.copy()), False

    def resume(self):
        """범위 고르기에서 그리기로 돌아온다."""
        self.crop, self._was, self.dirty = None, {}, (0, 0, *self.size)

    # ---- 손 ----

    def update(self, fingers, t, busy=()):
        """busy: 버튼을 누르고 있는 손 id."""
        if self.crop:
            self.crop.update(fingers, t, busy)
            return
        ids = {f.id for f in fingers}
        for i in [i for i in self.live if i not in ids]:
            self._finish(i)
        for i in [i for i in self.rubbing if i not in ids]:
            del self.rubbing[i]
        for f in fingers:
            was_pen, was_rub = self._was.get(f.id, (True, True))        # 처음 보인 손이 붙어 있는 것은 그리려는 것이 아니다
            right, open_hand = getattr(f, "right", False), getattr(f, "ready", True) and f.id not in busy
            if f.id in self.live:
                self._draw(f, t)
            elif f.id in self.rubbing:
                if right or f.pinching and self.tool != "draw":
                    if f.visible:
                        self._rub(f, t)
                else:
                    del self.rubbing[f.id]
            elif open_hand and (f.pinching and not was_pen and self.tool != "draw" or right and not was_rub):
                self.choosing = False
                self.rubbing[f.id] = (np.array(f.cursor, float)[:2], t, False)
                self._rub(f, t)
            elif open_hand and f.pinching and not was_pen:
                self.choosing = False
                self.live[f.id] = Live(bgr(self.hsv), SIZES[self.thick] * self.size[0] / 2, low=self._gap(f))
                self._draw(f, t)
        self._was = {f.id: (f.pinching, getattr(f, "right", False)) for f in fingers}

    @staticmethod
    def _gap(f):
        return getattr(f, "gap", getattr(f, "pinch_ratio", 0.0))

    def _draw(self, f, t):
        s = self.live[f.id]
        if not f.pinching:
            s.lost = t if s.lost is None else s.lost
            if t - s.lost >= self.REJOIN:
                self._finish(f.id)
            return
        s.lost = None
        if not f.visible:
            return
        gap, p = self._gap(f), np.array(f.cursor, float)[:2]
        if s.raw and f.id != MOUSE and np.linalg.norm(p - s.raw[-1][1:3]) > self.size[0] * (self.JUMP * (t - s.raw[-1][0]) + 0.02):
            self._finish(f.id)
            return
        s.low = min(s.low, gap)
        s.raw.append((t, *p, gap))
        if s.fixed is not None:
            return
        self._extend(s, p, t)
        near = self.SPOT * self.size[0]
        if s.still is None or np.linalg.norm(p - s.still[1]) > near:
            s.still = t, p
        elif t - s.still[0] > self.PAUSE and len(s.path) > 6:
            ring = shape(np.array(s.path)[:, :2]) if np.ptp(np.array(s.path)[:, :2], 0).max() > 5 * near else None
            if ring is not None:
                old = around(np.array(s.path), self.size)
                s.fixed = even(np.c_[ring, np.full(len(ring), s.size)], 1.0)
                s.mask[:] = 0
                brush(s.mask, s.fixed)
                s.tail, s.path = None, s.fixed.tolist()
                self._mark(old, around(s.fixed, self.size))
            else:
                s.still = t + 1e9, p            # 다듬을 모양이 아니다. 다시 움직일 때까지 묻지 않는다

    def _extend(self, s, p, t):
        """새 점까지 매끄럽게 잇는다. 점들의 가운데를 지나는 곡선으로 굳히고, 마지막 반 토막은 다음 점이 오면 다시 그린다."""
        if s.mask is None:
            s.mask = np.zeros(self.size[::-1], np.uint8)
        pts = [np.array(r[1:3]) for r in s.raw[-3:]]
        old = s.tail
        if len(pts) == 1:
            s.tail = np.array([(*p, s.size)])
            s.path.append((*p, s.size))
        else:
            dt = max(s.raw[-1][0] - s.raw[-2][0], 1e-3)
            pace = np.linalg.norm(pts[-1] - pts[-2]) / dt / self.size[0]
            r0 = s.path[-1][2]
            r1 = r0 + 0.35 * (s.size * float(np.clip(1.12 - 0.35 * pace, 0.7, 1.12)) - r0)      # 빠르게 그으면 조금 가늘게
            mid = (pts[-2] + pts[-1]) / 2
            a = np.array(s.path[-1][:2])
            u = np.linspace(0, 1, max(int(np.linalg.norm(mid - a)) + 1, 2))[:, None]
            curve = (1 - u) ** 2 * a + 2 * u * (1 - u) * pts[-2] + u ** 2 * mid if len(pts) == 3 else a + u * (mid - a)
            done = np.c_[curve, r0 + (r1 - r0) * u]
            brush(s.mask, done)
            s.path += done[1:].tolist()
            u = np.linspace(0, 1, max(int(np.linalg.norm(p - mid)) + 1, 2))[:, None]
            s.tail = np.c_[mid + u * (p - mid), np.full(len(u), r1)]
            self._mark(around(done, self.size))
        self._mark(around(s.tail, self.size), None if old is None else around(old, self.size))

    def _finish(self, i):
        s = self.live.pop(i)
        self._mark(around(np.array(s.path), self.size), None if s.tail is None else around(s.tail, self.size))
        if s.raw[-1][0] - s.raw[0][0] < self.BLINK:
            return
        if s.fixed is not None:
            p = s.fixed
        else:
            raw = np.array(s.raw)
            end = len(raw)                      # 손가락을 떼기 시작한 뒤의 꼬리는 버린다
            while end > 1 and raw[end - 1, 3] > s.low + self.OPENING and raw[-1, 0] - raw[end - 2, 0] < 0.15:
                end -= 1
            raw = raw[:end]
            path = np.array(s.path)
            if end < len(s.raw):
                path = path[:1 + int(np.linalg.norm(path[:, :2] - raw[-1, 1:3], axis=1)[len(path) // 2:].argmin()) + len(path) // 2]
            if np.ptp(raw[:, 1:3], 0).max() < 1.2 * s.size:         # 콕 찍은 점
                p = np.array([(*raw[:, 1:3].mean(0), 1.35 * s.size)])
            else:
                path = np.r_[path, [(*raw[-1, 1:3], path[-1, 2])]]
                p = smooth(path, 1.0, self.CALM * self.size[0])
        box = around(p, self.size)
        mask = np.zeros((box[3] - box[1], box[2] - box[0]), np.uint8)
        if mask.size:
            brush(mask, p, box[:2])
            self._change(self.strokes + [Stroke(p, s.color, box, mask)])

    def rings(self, fingers):
        """지우개로 보일 손들. {손 id: 반지름(화소)}"""
        if self.crop:
            return {}
        return {f.id: RUBS[self.wide] * self.size[0] for f in fingers if self.tool != "draw" or f.id in self.rubbing}

    def _rub(self, f, t):
        """앞 자리에서 지금 자리까지 지우개가 지나간 곳을 지운다."""
        old, before, begun = self.rubbing[f.id]
        now, r = np.array(f.cursor, float)[:2], RUBS[self.wide] * self.size[0]
        far = np.linalg.norm(now - old)
        if f.id != MOUSE and far > self.size[0] * (self.JUMP * (t - before) + 0.02):
            old, far = now, 0.0                 # 추적이 튀었다. 그 사이를 지우지 않는다
        way = np.c_[old + np.linspace(0, 1, int(far / max(r / 6, 1)) + 2)[:, None] * (now - old), np.full(int(far / max(r / 6, 1)) + 2, r)]
        box = around(way, self.size)
        gone, left, hit = np.zeros((box[3] - box[1], box[2] - box[0]), np.uint8), [], False
        brush(gone, way, box[:2])
        for s in self.strokes:
            c = cross(box, s.box)
            part = c and s.mask[c[1] - s.box[1]:c[3] - s.box[1], c[0] - s.box[0]:c[2] - s.box[0]]
            rub = c and gone[c[1] - box[1]:c[3] - box[1], c[0] - box[0]:c[2] - box[0]]
            if not c or not cv2.min(part, rub).any():
                left.append(s)
                continue
            hit = True
            if self.tool == "whole":            # 앞서 가운데를 지워 나뉜 획이면 닿은 토막만
                _, piece = cv2.connectedComponents((s.mask > 0).view(np.uint8), connectivity=8)
                at = piece[c[1] - s.box[1]:c[3] - s.box[1], c[0] - s.box[0]:c[2] - s.box[0]][cv2.min(part, rub) > 0]
                mask = np.where(np.isin(piece, np.unique(at)), 0, s.mask).astype(np.uint8)
            else:
                mask = s.mask.copy()
                mask[c[1] - s.box[1]:c[3] - s.box[1], c[0] - s.box[0]:c[2] - s.box[0]] = cv2.multiply(part, 255 - rub, scale=1 / 255)
            if mask.max() > self.CRUMB:
                left.append(Stroke(s.points, s.color, s.box, mask))
        if hit:                                 # 한 번 문지른 것은 한 번에 되돌린다
            whole = self.tool == "whole" or len(left) < len(self.strokes)
            self._change(left, begun, None if whole else box)
        self.rubbing[f.id] = now, t, begun or hit

    # ---- 고치기 ----

    def _change(self, strokes, again=False, box=None):
        """box: 바뀐 곳. 비우면 달라진 획이 차지하는 곳 모두."""
        if not again:
            self.past.append(self.strokes)
            del self.past[:-100]
        self._swap(strokes, box)

    def _swap(self, strokes, box=None):
        self._mark(*([box] if box else [s.box for s in set(self.strokes) ^ set(strokes)]))
        self.strokes = strokes

    def undo(self):
        if self.past:
            self._swap(self.past.pop())

    def clear(self):
        for i in list(self.live):
            self._finish(i)
        if self.strokes:
            self._change([])

    def lift(self):
        """그리던 획을 끝낸다(펜을 끌 때)."""
        for i in list(self.live):
            self._finish(i)
        self.rubbing, self._was = {}, {}

    # ---- 그림 ----

    def _mark(self, *boxes):
        self.dirty = join(self.dirty, *boxes)

    def refresh(self):
        """바뀐 곳을 다시 칠하고 그 상자를 돌려준다. 바뀐 것이 없으면 None."""
        if self.crop:
            return self.crop.refresh()
        box, self.dirty = self.dirty, None
        if box is None:
            return None
        x0, y0, x1, y1 = box
        out = self.back[y0:y1, x0:x1].copy()
        for s in self.strokes:
            c = cross(box, s.box)
            if c:
                self._over(out[c[1] - y0:c[3] - y0, c[0] - x0:c[2] - x0],
                           s.mask[c[1] - s.box[1]:c[3] - s.box[1], c[0] - s.box[0]:c[2] - s.box[0]], s.color)
        for s in self.live.values():
            if s.mask is None:
                continue
            m = s.mask[y0:y1, x0:x1]
            if s.tail is not None:
                m = m.copy()
                brush(m, s.tail, (x0, y0))
            self._over(out, m, s.color)
        self.picture[y0:y1, x0:x1] = out
        return box

    @staticmethod
    def _over(out, mask, color):
        """mask만큼 color를 덮는다. 칠한 화소만 계산한다."""
        y, x = np.nonzero(mask)
        if len(y):
            a = mask[y, x].astype(np.uint16)[:, None]
            out[y, x] = (out[y, x] * (255 - a) + np.array(color, np.uint16) * a + 127) // 255

    # ---- 버튼 ----

    def buttons(self):
        if self.crop:
            return [("crop:save", "저장", 0), ("crop:all", "전체 화면", 0), ("crop:back", "그리기로", 0)]
        return [("pen:draw", "펜", 0), ("pen:rub", "지우개", 0), ("pen:whole", "획 지우개", 0), ("pen:color", "색", 0),
                ("pen:size", f"굵기 {self.thick}" if self.tool == "draw" else f"크기 {self.wide}", 0),
                ("pen:undo", "되돌리기", 0), ("pen:clear", "모두 지우기", 0.6), ("pen:shot", "스크린샷", 0)]

    def floating(self):
        """줄과 따로 떠 있는 버튼들. "펜 종료"는 그릴 때나 범위를 고를 때나 늘 같은 자리(오른쪽 위)에 있다."""
        w, u = self.size[0], self.size[1] / 720
        return [Button("pen", "펜 종료", rect=(0.97 * w - 130 * u, 84 * u, 130 * u, 54 * u), fill=(45, 45, 185))] + self.palette()

    def palette(self):
        """열어 둔 색 표의 버튼들: 색 칸, 지금 색의 RGB, 채도와 명도 올리고 내리기."""
        if not self.choosing or self.crop:
            return []
        w, u = self.size[0], self.size[1] / 720
        wide, tall, gap, top = 52 * u, 38 * u, 4 * u, 84 * u
        left, out = (w - HUES * (wide + gap) + gap) / 2, []
        for i, c in enumerate(table()):
            at = (left + i % HUES * (wide + gap), top + i // HUES * (tall + gap), wide, tall)
            out.append(Button(f"pen:pick:{i}", "", rect=at, fill=bgr(c)))
        y, full = top + (len(SHADES) + 1) * (tall + gap) + 4 * u, HUES * (wide + gap) - gap
        b, g, r = bgr(self.hsv)
        parts = [("pen:now", f"R {r}  G {g}  B {b}", .3), ("pen:sat-", "채도 －", .14), ("pen:sat+", "채도 ＋", .14),
                 ("pen:val-", "명도 －", .14), ("pen:val+", "명도 ＋", .14), ("pen:shut", "닫기", .14)]
        x = left
        for key, label, k in parts:
            out.append(Button(key, label, rect=(x, y, k * full - gap, 50 * u), fill=(b, g, r) if key == "pen:now" else None))
            x += k * full
        return out

    def act(self, name):
        h, s, v = self.hsv
        if name == "pen:color":
            self.choosing = not self.choosing
        elif name == "pen:shut":
            self.choosing = False
        elif name.startswith("pen:pick:"):
            hue, s, v = table()[int(name[9:])]
            self.hsv, self.tool = (h if hue is None else hue, s, v), "draw"         # 회색을 골라도 색상은 기억해 채도를 올리면 돌아온다
        elif name[:7] in ("pen:sat", "pen:val") and name[7:] in ("-", "+"):
            d = STEP if name.endswith("+") else -STEP
            s, v = (s + d, v) if name.startswith("pen:sat") else (s, v + d)
            self.hsv = h, min(max(round(s, 3), 0.0), 1.0), min(max(round(v, 3), 0.0), 1.0)
        elif name == "pen:size":
            names = list(SIZES)
            if self.tool == "draw":
                self.thick = names[(names.index(self.thick) + 1) % len(names)]
            else:
                self.wide = names[(names.index(self.wide) + 1) % len(names)]
        elif name in ("pen:draw", "pen:rub", "pen:whole"):
            self.tool = "draw" if name[4:] == self.tool else name[4:]              # 켜 둔 지우개를 다시 누르면 펜으로
        elif name == "pen:undo":
            self.undo()
        elif name == "pen:clear":
            self.clear()
        elif name == "pen:shot":
            self.shoot()
        elif name == "crop:all" and self.crop:
            self.crop.whole()
        elif name == "crop:back" and self.crop:
            self.resume()
