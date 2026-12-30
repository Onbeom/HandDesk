"""전신 33점 추적과, 손목 주변을 잘라 보는 손 추적의 결합.

손 검출기는 입력 전체를 192픽셀로 줄여 보기 때문에 멀리 있는 손을 놓친다.
몸에서 손목을 먼저 찾고 그 주변만 원본 해상도로 잘라 주면 더 멀리서도 잡힌다.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .filters import OneEuro
from .tracker import MediaPipeHands, palm_size, shrink

# 좌우를 맞바꿀 짝 (거울 영상에서 사용자 기준 좌우로 되돌릴 때 사용)
_SWAP = np.arange(33)
for _a, _b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(i, i + 1) for i in range(11, 32, 2)]:
    _SWAP[_a], _SWAP[_b] = _b, _a

BODY_BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
              (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31),
              (28, 30), (30, 32), (28, 32), (7, 8)]
ARMS = {"Left": (11, 13, 15, 17, 19), "Right": (12, 14, 16, 18, 20)}  # 어깨 팔꿈치 손목 새끼 검지
VISIBLE = 0.5


@dataclass
class BodyDetection:
    points: np.ndarray      # (33, 3) 픽셀 x, y와 골반 기준 상대 깊이
    world: np.ndarray       # (33, 3) 골반 중심 기준 추정 좌표(미터)
    visibility: np.ndarray  # (33,)
    id: int = 1             # 사람 번호
    chosen: bool = True     # 추적하기로 고른 사람인지


class MediaPipePose:
    def __init__(self, mirrored=True):
        from . import gpu
        self.mirrored, self._pose, self._fast = mirrored, None, None
        if gpu.available():
            self._fast = gpu.Landmarker("pose", 1, 0.6, 0.5)
            return
        import mediapipe as mp
        self._pose = mp.solutions.pose.Pose(model_complexity=1, smooth_landmarks=False,
                                            min_detection_confidence=0.6, min_tracking_confidence=0.5)

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = self._fast(rgb) if self._fast else self._pose.process(rgb)
        if not res.pose_landmarks:
            return None
        lm, wl = ((res.pose_landmarks[0], res.pose_world_landmarks[0]) if self._fast
                  else (res.pose_landmarks.landmark, res.pose_world_landmarks.landmark))
        pts = np.array([(p.x * w, p.y * h, p.z * w) for p in lm])
        world = np.array([(p.x, p.y, p.z) for p in wl])
        vis = np.array([p.visibility for p in lm])
        if self.mirrored:
            pts, world, vis = pts[_SWAP], world[_SWAP] * (-1, 1, 1), vis[_SWAP]
        return BodyDetection(pts, world, vis)

    def close(self):
        (self._fast or self._pose).close()


def hand_region(body, side, shape):
    """손이 들어갈 정사각형 (x, y, 한 변). 손목이 안 보이면 None."""
    s, e, w, pinky, index = ARMS[side]
    p, v = body.points[:, :2], body.visibility
    H, W = shape[:2]
    if v[w] < VISIBLE or not (0 <= p[w][0] < W and 0 <= p[w][1] < H):
        return None
    forearm = np.linalg.norm(p[w] - p[e])
    upper = np.linalg.norm(p[e] - p[s])
    shoulders = np.linalg.norm(p[11] - p[12])
    # 팔이 카메라를 향하면 짧게 보이므로 셋 중 가장 긴 것을 쓴다
    unit = max(forearm, upper, 0.7 * shoulders)
    center = (p[w] + p[pinky] + p[index]) / 3
    return (*center, float(np.clip(2.0 * unit, 96, max(H, W))))


class _HandCrop:
    """한쪽 손목 주변만 보는 손 추적기. 손이 가운데 있는 동안은 자르는 틀을 고정한다."""

    def __init__(self, complexity, mirrored):
        self.hands = MediaPipeHands(2, complexity, mirrored)
        self.box = None

    def __call__(self, bgr, region):
        cx, cy, side = region
        b = self.box
        if (b is None or np.hypot(cx - b[0], cy - b[1]) > 0.15 * b[2]
                or not 0.8 < side / b[2] < 1.25):
            self.box = b = region
        H, W = bgr.shape[:2]
        x0, y0 = int(max(b[0] - b[2] / 2, 0)), int(max(b[1] - b[2] / 2, 0))
        x1, y1 = int(min(b[0] + b[2] / 2, W)), int(min(b[1] + b[2] / 2, H))
        if x1 - x0 < 48 or y1 - y0 < 48:
            return []
        part, k = shrink(bgr[y0:y1, x0:x1], 480)
        found = self.hands(part)
        for d in found:
            d.points /= k
            d.points[:, :2] += (x0, y0)
        return found


def same_hand(a, b):
    gap = np.linalg.norm(a.points[:, :2] - b.points[:, :2], axis=1).mean()
    return gap < 0.35 * max(palm_size(a.points), palm_size(b.points))


def merge_hands(crops, whole, body):
    """잘라 본 결과와 전체 화면 결과를 합쳐 손마다 하나씩만 남긴다.

    crops: {"Left"/"Right": [Detection]}. 몸의 손목에 가장 가까운 손을 그쪽 손으로 정한다.
    """
    pairs = []
    for side, found in crops.items():
        arm = ARMS[side]
        wrist = body.points[arm[2], :2]
        reach = 0.6 * max(np.linalg.norm(body.points[arm[2], :2] - body.points[arm[1], :2]),
                          0.7 * np.linalg.norm(body.points[11, :2] - body.points[12, :2]))
        for d in found:
            dist = np.linalg.norm(d.points[0, :2] - wrist)
            if dist < max(reach, palm_size(d.points)):
                pairs.append((dist, side, d))
    out, taken = [], set()
    for _, side, d in sorted(pairs, key=lambda p: p[0]):
        if side in taken or any(same_hand(d, o) for o in out):
            continue
        d.side = side
        taken.add(side)
        out.append(d)
    for d in whole:
        if len(out) < 2 and not any(same_hand(d, o) for o in out):
            if d.side in taken:
                d.side = "Left" if d.side == "Right" else "Right"
            taken.add(d.side)
            out.append(d)
    return out


@dataclass
class TrackedBody:
    points: np.ndarray
    raw: BodyDetection
    t: float
    visible: bool = True
    id: int = 1
    chosen: bool = True


class BodyTrack:
    def __init__(self, hold=0.3):
        self.hold, self.body, self._filter = hold, None, None

    def update(self, det, t, width):
        if det is None:
            if self.body and t - self.body.t > self.hold:
                self.body = None
            elif self.body:
                self.body.visible = False
            return self.body
        if self.body is None:
            self._filter = OneEuro()
        self.body = TrackedBody(self._filter(det.points / width, t) * width, det, t)
        return self.body
