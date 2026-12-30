"""손 검출(MediaPipe)과 장면 사이의 손 이어 붙이기.

뒤에서 다른 추정기(깊이 카메라, 전신)로 바꿀 수 있도록 바깥에는
Detection / TrackedHand만 내보낸다.
"""
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .filters import OneEuro

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
         (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, LITTLE_TIP = 4, 8, 12, 16, 20


@dataclass
class Detection:
    side: str            # 사용자 기준 "Left" / "Right"
    score: float
    points: np.ndarray   # (21, 3) 화면 픽셀 x, y와 손목 기준 상대 깊이
    world: np.ndarray    # (21, 3) 손 중심 기준 추정 좌표, 미터
    person: int = 0      # 손 주인의 번호. 모르면 0


def shrink(bgr, most):
    """긴 쪽이 most픽셀을 넘으면 줄인다. (그림, 배율)"""
    k = most / max(bgr.shape[:2])
    if k >= 1:
        return np.ascontiguousarray(bgr), 1.0
    return cv2.resize(bgr, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), k


class MediaPipeHands:
    def __init__(self, max_hands=2, complexity=1, mirrored=True):
        from . import gpu
        self.mirrored, self._hands, self._fast = mirrored, None, None
        if gpu.available():
            self._fast = gpu.Landmarker("hand", max_hands, 0.6, 0.5)
            return
        import mediapipe as mp
        self._hands = mp.solutions.hands.Hands(
            max_num_hands=max_hands, model_complexity=complexity,
            min_detection_confidence=0.6, min_tracking_confidence=0.5)

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self._fast:
            res = self._fast(rgb)
            # Tasks API는 구형 API와 좌우 이름이 반대다
            found = [(lm, wl, "Left" if hd[0].category_name == "Right" else "Right", hd[0].score)
                     for lm, wl, hd in zip(res.hand_landmarks, res.hand_world_landmarks, res.handedness)]
        else:
            res = self._hands.process(rgb)
            found = [(lm.landmark, wl.landmark, hd.classification[0].label, hd.classification[0].score)
                     for lm, wl, hd in zip(res.multi_hand_landmarks or [], res.multi_hand_world_landmarks or [],
                                           res.multi_handedness or [])]
        out = []
        for lm, wl, side, score in found:
            if not self.mirrored:  # 모델은 거울 영상을 전제로 좌우를 말한다
                side = "Left" if side == "Right" else "Right"
            pts = np.array([(p.x * w, p.y * h, p.z * w) for p in lm])
            world = np.array([(p.x, p.y, p.z) for p in wl])
            if self.mirrored:       # 3D 좌표는 실제 손 방향으로 되돌린다
                world[:, 0] *= -1
            out.append(Detection(side, score, pts, world))
        return out

    def close(self):
        (self._fast or self._hands).close()


def palm_size(points):
    """손가락을 굽혀도 거의 변하지 않는 손 크기(픽셀)."""
    p = points[:, :2]
    return max(np.linalg.norm(p[9] - p[0]), 1.3 * np.linalg.norm(p[17] - p[5]), 1e-6)


def gap(points, world, tip):
    """엄지 끝과 손가락 끝(tip)이 얼마나 떨어졌는지. 손 크기가 1이다. 실제로 닿았을 때 0.02~0.25로 나온다(녹화에서 잰 값).

    화면에서 겹쳐 보이기만 하고 앞뒤로 떨어진 것은 추정한 3D 거리로 조금 더한다. 3D는 부정확해서 많이 믿지 않는다.
    """
    size = max(np.linalg.norm(world[9] - world[0]), 1.3 * np.linalg.norm(world[17] - world[5]), 1e-6)
    deep = np.linalg.norm(world[THUMB_TIP] - world[tip]) / size
    return float(np.linalg.norm(points[THUMB_TIP, :2] - points[tip, :2]) / palm_size(points) + 0.25 * max(0.0, deep - 0.2))


def draw_hand(m, points, thick, wrist=True):
    """손 모양을 칠한다. thick: 손가락 굵기(손바닥 크기가 1). wrist가 False면 손목 둘레는 뺀다."""
    q, thick = points[:, :2].astype(int), max(int(thick * palm_size(points)), 3)
    cv2.fillConvexPoly(m, cv2.convexHull(q[[0, 1, 5, 9, 13, 17]]), 255)
    for a, b in BONES if wrist else [(a, b) for a, b in BONES if min(a, b) > 1]:
        cv2.line(m, tuple(q[a].tolist()), tuple(q[b].tolist()), 255, thick)


def straight(world, tip):
    """손가락이 곧은 정도. 1은 쭉 폄, 0은 직각, 음수는 접음."""
    a, b = world[tip - 2] - world[tip - 3], world[tip] - world[tip - 2]
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9))


@dataclass
class TrackedHand:
    id: int
    side: str
    points: np.ndarray           # 떨림을 줄인 좌표
    raw: Detection
    t: float
    pinching: bool = False       # 엄지와 검지가 닿음
    right: bool = False          # 엄지와 새끼가 닿음
    drag: bool = False           # 엄지와 중지가 닿음
    pinch_ratio: float = 1.0     # 엄지와 검지의 간격(gap)
    little: float = 1.0          # 엄지와 새끼의 간격
    middle: float = 1.0          # 엄지와 중지의 간격
    near: float = 0.0            # 닿기까지 얼마나 가까운지(0~1). 화면에 원 크기로 보인다
    cursor: np.ndarray = None    # 엄지와 검지의 가운데. 손가락을 모으는 동안에는 모으기 전에 가리키던 곳에 머문다
    _since: dict = field(default_factory=dict, repr=False)
    _past: deque = field(default_factory=lambda: deque(maxlen=60), repr=False)       # (시각, 검지 간격, 새끼 간격, 손마디에서 본 포인터 자리, 중지 간격)
    _hold: tuple = field(default=None, repr=False)      # 모으기 시작한 때의 (시각, 간격, 포인터 자리)
    _aim: np.ndarray = field(default=None, repr=False)
    _low: float = field(default=1.0, repr=False)        # 닿은 동안 가장 가까웠던 간격
    _shut: float = field(default=-1e9, repr=False)      # 검지가 닿은 때
    _way: deque = field(default_factory=deque, repr=False)      # (시각, 손마디 자리). 손이 움직이는 빠르기를 잰다
    visible: bool = True
    _filter: OneEuro = field(default=None, repr=False)


TOUCH = {"꼭 붙이기": 0.12, "보통": 0.15, "가볍게": 0.20}     # 가만히 있어도 이보다 가까우면 닿은 것으로 본다


class HandTracks:
    """검출 결과를 장면 사이에서 같은 손끼리 잇는다.

    잠깐(hold초) 놓친 손은 집은 상태를 유지해 물체가 떨어지지 않게 한다.

    닿아도 간격이 0.25까지 나오고, 늘어뜨린 손은 닿지 않아도 0.15까지 나와서 간격만으로는 가를 수 없다.
    그래서 벌렸던 손가락을 빠르게 모으면 조금 떨어져 보여도 누른 것으로 보고, 천천히 가까워진 것은 엄하게 본다.
    """

    LET_GO = 0.13                     # 닿은 뒤에는 이만큼 더 벌어져야 뗀 것으로 본다
    REACH, DROP, QUICK = 0.10, 0.30, 0.35       # QUICK초 안에 DROP 넘게 모았으면 기준을 REACH만큼 늦춘다
    FAR, DEEP = 0.14, 0.42            # DEEP 넘게 모았으면 FAR만큼. 카메라에 가까운 손은 손끝을 붙여도 간격이 0.3까지 나온다(2026-12-30 점검)
    TWIN = 0.6                        # 손마디 사이가 큰 쪽 손바닥의 이 배보다 가까운 두 검출은 한 손을 두 번 본 것이다. 손끝을 맞댄 두 손도 1.3배는 떨어져 있다
    OVER = 0.2                        # 작은 쪽의 점들이 큰 손의 뼈대에서 큰 손바닥의 이 배 안에 있으면 손가락을 손으로 본 것이다. 잰 값: 가짜는 0.04~0.21, 겹쳐 보인 진짜 두 손은 0.28부터(두 손바닥을 딱 붙였을 때 한 장면만 0.17)
    APART = 0.35, 0.25                # 새끼를 단숨에 모았으면 검지는 이만큼, 그리고 새끼보다 이만큼 더 떨어져 있으면 된다. 멀리 앉아 손을 오므린 사람은 검지가 0.3~0.5에 있다(2026-12-30 점검에서 17번을 놓침)
    MIDDLE = 0.35, 0.20, 0.6, 0.4     # 중지로 끌기: 검지가 첫째보다 그리고 중지보다 둘째만큼, 약지가 셋째보다 그리고 중지보다 넷째만큼 더 떨어져 있을 때
    BEHIND = -0.1, 0.8, 1.2           # 검지가 중지 뒤에 겹쳐 함께 가까워 보일 때: 검지가 중지보다 이만큼 넘게 가깝지는 않고, 약지와 새끼가 이보다 멀 때
    MOVING = 0.85, 1.2                # 손을 옮기면서 붙일 때: 약지와 새끼가 이보다 멀어야 한다. 빨리 움직이는 손은 검지와 중지가 뒤바뀌어 보인다
    GRIP, HELD = 0.17, 0.13           # 단숨에 모은 중지와 붙이고 있는 중지의 기준을 늦추는 만큼
    PACE = 0.2                        # 이보다 빠르면(1초에 화면 폭의 몇 배) 옮기면서 붙이는 것으로 본다
    MIND = 0.15                       # 검지로 잡힌 지 이만큼 안에는 중지로 바꿔 본다
    WIDE, AJAR = 0.27, 0.25           # 중지로 끌 때는 이만큼 더 벌어져야 뗀 것이다. 옮기는 동안 붙인 채로도 0.38까지 벌어져 보이고, 떼면 0.1초 안에 0.42를 넘는다(2026-12-30 점검). 덜 벌어졌어도 멈춘 손이 AJAR초 그대로면 뗀 것이다
    SLOWLY = 0.1                      # 천천히 모은 중지는 이만큼(초) 붙이고 있으면 끌기로 받는다
    FAST, WAIT = 0.22, 0.07           # 손이 이보다 빠르면(1초에 화면 폭의 몇 배) 손끝이 번져 다른 손가락과 섞인다. 그동안은 WAIT초 넘게 떨어져 보여야 뗀 것으로 본다

    def __init__(self, hold=0.25, touch="보통"):
        self.hold, self.touch = hold, touch
        self.hands = []
        self._next = 1

    def _single(self, detections):
        """한 손을 두 번 본 검출을 하나로 줄인다. 이미 따라가던 손과 모양과 자리가 가까운 것을 남긴다."""
        if len(detections) < 2:
            return detections
        def odd(d):
            return min([np.linalg.norm(d.points[:, :2] - h.raw.points[:, :2], axis=1).mean() / palm_size(h.raw.points) for h in self.hands], default=0.0), -d.score
        kept = []
        for d in sorted(detections, key=odd):
            if not any(self._twin(d.points, o.points) for o in kept):
                kept.append(d)
        return kept

    def _twin(self, a, b):
        """두 자리가 한 손인지."""
        a, b = sorted((a, b), key=palm_size, reverse=True)
        big, a, b = palm_size(a), a[:, :2], b[:, :2]
        if np.linalg.norm(a[[5, 9]].mean(0) - b[[5, 9]].mean(0)) < self.TWIN * big:
            return True
        root = a[[i for i, _ in BONES]]                                 # 큰 손의 손가락 위에 작은 손이 하나 더 잡힌 것도 한 손이다
        bone, way = a[[k for _, k in BONES]] - root, b[:, None] - root
        near = np.linalg.norm(way - np.clip((way * bone).sum(-1) / np.maximum((bone * bone).sum(-1), 1e-6), 0, 1)[..., None] * bone, axis=-1).min(1)
        return np.sort(near)[16] < self.OVER * big                      # 21점 가운데 17점이 큰 손의 뼈대에 붙어 있다

    def update(self, detections, t, frame_width):
        detections = self._single(detections)
        for h in self.hands:
            h.visible = False
        pairs = []
        for i, d in enumerate(detections):
            for h in self.hands:
                dist = np.linalg.norm(d.points[0, :2] - h.raw.points[0, :2])
                limit = max(0.25 * frame_width, 2 * palm_size(d.points))
                if dist < limit:
                    other = (d.side != h.side) + (0 < d.person != h.raw.person > 0)
                    pairs.append((dist + other * palm_size(d.points), i, h))
        used = set()
        for _, i, h in sorted(pairs, key=lambda p: p[0]):
            if i in used or h.visible:
                continue
            used.add(i)
            self._apply(h, detections[i], t, frame_width)
        for i, d in enumerate(detections):
            if i not in used:
                h = TrackedHand(self._next, d.side, d.points, d, t, _filter=OneEuro())
                self._next += 1
                self._apply(h, d, t, frame_width)
                self.hands.append(h)
        seen = [h for h in self.hands if h.visible]
        # 놓친 손의 자리에 다른 손이 보이면 번호만 바뀐 같은 손이다. 남겨 두면 한 손에 포인터가 둘이 된다. 집고 있던 손은 가려진 것일 수 있어 남긴다
        self.hands = [h for h in self.hands if h.visible or t - h.t <= self.hold and (h.pinching or h.drag or not any(self._twin(h.raw.points, o.raw.points) for o in seen))]
        return self.hands

    def _apply(self, h, d, t, width):
        h.raw, h.t, h.visible = d, t, True
        # 해상도와 무관하게 같은 느낌이 나도록 화면 폭으로 나눠 거른다
        h.points = h._filter(d.points / width, t) * width
        index, on = straight(d.world, INDEX_TIP), TOUCH[self.touch]
        g, little, middle = (gap(d.points, d.world, tip) for tip in (INDEX_TIP, LITTLE_TIP, MIDDLE_TIP))
        ring = gap(d.points, d.world, RING_TIP)
        h.pinch_ratio, h.little, h.middle, h.near = g, little, middle, float(np.clip((0.6 - min(g, little, middle)) / (0.6 - on), 0, 1))
        while h._past and t - h._past[0][0] > self.QUICK:
            h._past.popleft()
        top, top_little, top_middle = (max([p[i] for p in h._past], default=0.0) for i in (1, 2, 4))
        h._way.append((t, d.points[[5, 9], :2].mean(0) / width))
        while t - h._way[0][0] > 0.12:
            h._way.popleft()
        pace = np.linalg.norm(h._way[-1][1] - h._way[0][1]) / (t - h._way[0][0]) if t > h._way[0][0] else 0.0
        fast = pace > self.FAST
        palm, y = palm_size(d.points), d.points[:, 1]
        up = y[0] - y[9] > 0.5 * palm                                       # 손을 세우고 있는지
        hanging = y[[8, 12]].mean() - y[[5, 9]].mean() > 0.6 * palm         # 손끝이 아래로 늘어졌는지. 손을 내려놓을 때도 간격이 빨리 준다
        if h.drag:
            h._low = min(h._low, middle)
            open_at, apart = max(on + self.LET_GO, h._low + 0.15), min(g, middle)       # 천천히 끌 때도 검지와 중지가 뒤바뀌어 보인다. 둘 다 벌어져야 뗀 것이다
            wide = max(open_at, on + self.WIDE)
            ajar = self._lasts(h, "ajar", apart > open_at and pace < self.PACE / 2, t, self.AJAR)
            h.drag = not (self._lasts(h, "part", apart > wide, t, self.WAIT if fast else 0.02, sure=apart > open_at + (3 if fast else 1) * self.LET_GO and apart > wide) or ajar)
        elif not h.right and (not h.pinching or t - h._shut < self.MIND):
            far = g > max(self.MIDDLE[0], middle + self.MIDDLE[1])
            if pace > self.PACE:
                alone = far and ring > self.MOVING[0] and little > self.MOVING[1]
            else:
                alone = ring > max(self.MIDDLE[2], middle + self.MIDDLE[3]) and little > middle + 0.15 and (far or g > middle + self.BEHIND[0] and ring > self.BEHIND[1] and little > self.BEHIND[2])
            alone = alone and up and not hanging
            quick = self._lasts(h, "grip", alone and middle < on + self.GRIP and top_middle - middle > self.DROP, t, sure=bool(h._past) and h._past[-1][4] < top_middle - 0.1)
            h.drag = self._lasts(h, "drag", alone and middle < on + self.HELD, t, self.SLOWLY) or quick          # 끌려고 조심스럽게 붙이는 손은 천천히 모은다
            if h.drag:
                h._low, h.pinching = middle, False
                h._since.pop("ajar", None)      # 앞서 끌 때 재던 시간을 이어 세지 않는다
        if h.pinching:
            h._low = min(h._low, g)
            open_at = max(on + self.LET_GO, h._low + 0.15)      # 닿은 채로도 간격이 크게 나오는 자세에서는 더 벌려야 뗀 것이다
            g_open = min(g, middle) if fast else g      # 빠를 때는 검지와 중지가 뒤바뀌어 보인다
            h.pinching = not self._lasts(h, "open", g_open > open_at, t, self.WAIT if fast else 0.02, sure=g_open > open_at + (3 if fast else 1) * self.LET_GO)
        elif not h.right and not h.drag:        # 손을 쫙 편 채 엄지를 검지 옆에 붙인 것은 누르기가 아니다
            quick = self._lasts(h, "quick", not hanging and (g < on + self.REACH and top - g > self.DROP or g < on + self.FAR and top - g > self.DEEP), t,
                                sure=bool(h._past) and h._past[-1][1] < top - 0.1)      # 모으는 도중이 보였으면 바로 누른다. 갑자기 튄 값이면 한 장면 더 본다
            still = self._lasts(h, "still", up and g < on + 0.05, t, 0.12)          # 천천히 모아 붙이고 있는 것
            near = self._lasts(h, "touch", g < on, t, sure=g < 0.6 * on)
            h.pinching, h._low, h._shut = index < 0.93 and g < little + 0.05 and (quick or still or near), g, t
        if h.right:
            h.right = little < 0.45
        else:                                   # 새끼 끝은 덜 정확하게 잡혀서 넉넉히 받고, 대신 검지와 중지가 떨어져 있어야 한다
            quick = little < on + 0.2 and top_little - little > self.DROP and not hanging
            clear, over = self.APART
            alone = (g > 0.5 or quick and g > max(clear, little + over)) and middle > little + 0.1
            # 손을 옮기는 동안에는 새끼가 저절로 엄지에 가까워 보인다. 겨누고 멈췄을 때만 받는다
            h.right = self._lasts(h, "right", not fast and not h.pinching and not h.drag and alone and (quick or little < on + 0.05), t, 0.04 if quick else 0.12)
        self._point(h, g, little, middle, t)

    def _point(self, h, g, little, middle, t):
        """포인터 자리. 손가락을 모으면 엄지와 검지의 가운데가 버튼 높이의 절반쯤 밀리므로, 모으는 동안에는 손마디만 따라간다."""
        knuckle = h.points[[5, 9], :2].mean(0)
        now = (h.points[THUMB_TIP, :2] + h.points[INDEX_TIP, :2]) / 2 - knuckle
        if h._aim is None:
            h._aim = now
        start = max(h._past, key=lambda p: p[1], default=None)
        if h._hold is None and start and start[1] - g > 0.1:
            h._hold = start[0], start[1], start[3]
        if h._hold and not h.pinching and (g > h._hold[1] - 0.1 or t - h._hold[0] > 0.8):
            h._hold = None
        dt = t - h._past[-1][0] if h._past else 0.0
        h._aim = h._hold[2] if h._hold else h._aim + (now - h._aim) * min(dt / 0.1, 1)
        h._past.append((t, g, little, h._aim, middle))
        h.cursor = knuckle + h._aim

    @staticmethod
    def _lasts(h, name, now, t, least=0.02, sure=False):
        """now가 least초 넘게(적어도 두 장면) 이어졌는지. 한 장면만 튄 값에 눌리지 않게 한다. sure면 기다리지 않는다."""
        if not now:
            h._since.pop(name, None)
            return False
        return sure or t - h._since.setdefault(name, t) >= least
