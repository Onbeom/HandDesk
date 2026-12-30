"""SAM 2.1 tiny로 물체 오려 내기 (이 PC에서만 실행, Apache-2.0).

모델: huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX 를 models/sam2.1-tiny/ 에 둔다.
"""
from pathlib import Path

import cv2
import numpy as np

FOLDER = Path(__file__).resolve().parent.parent / "models" / "sam2.1-tiny"
SIZE = 1024
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])


def available():
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return all((FOLDER / f"{n}.onnx{x}").exists() for n in ("vision_encoder", "prompt_encoder_mask_decoder")
               for x in ("", "_data"))


class Sam:
    def __init__(self, threads=4):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.log_severity_level = threads, 3
        self.enc, self.dec = (ort.InferenceSession(str(FOLDER / f"{n}.onnx"), o, providers=["CPUExecutionProvider"])
                              for n in ("vision_encoder", "prompt_encoder_mask_decoder"))

    def look(self, bgr):
        """영상 한 장을 읽어 둔다. 같은 영상에 여러 번 물어볼 때 다시 읽지 않는다."""
        x = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        x = ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        self.shape = bgr.shape[:2]
        self.seen = dict(zip([o.name for o in self.enc.get_outputs()], self.enc.run(None, {"pixel_values": x})))

    def ask(self, box=None, inside=(), outside=()):
        """상자와 안쪽/바깥쪽 점으로 물체를 가리킨다. [(점수, 마스크 0/255)] 를 점수순으로 준다."""
        h, w = self.shape
        k = np.float32([SIZE / w, SIZE / h])
        pts = np.float32([*inside, *outside]).reshape(-1, 2) * k
        lab = np.int64([1] * len(inside) + [0] * len(outside))
        boxes = np.zeros((1, 0, 4), np.float32) if box is None else (np.float32(box).reshape(2, 2) * k).reshape(1, 1, 4)
        iou, masks, _ = self.dec.run(None, {**self.seen, "input_points": pts[None, None], "input_labels": lab[None, None],
                                            "input_boxes": boxes})
        out = [(float(s), np.where(cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR) > 0, 255, 0).astype(np.uint8))
               for s, m in zip(iou[0, 0], masks[0, 0])]
        return sorted(out, key=lambda a: -a[0])


def overlap(a, b):
    return np.count_nonzero(a & b) / max(np.count_nonzero(a | b), 1)


def extent(m, pad=0.0):
    ys, xs = np.nonzero(m)
    p = pad * max(np.ptp(xs), np.ptp(ys))
    return xs.min() - p, ys.min() - p, xs.max() + 1 + p, ys.max() + 1 + p


def tidy(m):
    size = np.sqrt(max(np.count_nonzero(m), 1))
    r = max(int(0.012 * size), 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    if n < 2:
        return m
    big = 1 + int(np.argmax(st[1:, 4]))
    near = cv2.dilate(np.where(lab == big, 255, 0).astype(np.uint8), np.ones((int(0.35 * size) | 1,) * 2, np.uint8))
    # 손가락에 끊긴 손잡이 조각은 남기고 부스러기는 버린다
    keep = [i for i in range(1, n) if i == big or (st[i, 4] >= 0.015 * st[big, 4] and near[lab == i].any())]
    return np.where(np.isin(lab, keep), 255, 0).astype(np.uint8)


def cut(sam, bgr, box, tight=None):
    """box 안의 물체를 오려 낸다. tight(앞 장면에서 아는 꼭 맞는 상자)가 없으면 전체에서 먼저 찾는다.

    그다음 물체 주변을 확대해서 다시 오려 가는 손잡이도 살린다. (점수, 마스크)
    """
    h, w = bgr.shape[:2]
    first = None
    if tight is None:
        sam.look(bgr)
        x0, y0, x1, y1 = (float(v) for v in box)
        score, first = sam.ask(box, [((x0 + x1) / 2, (y0 + y1) / 2)])[0]
        first = tidy(first)
        if not first.any():
            return 0.0, first
        tight = extent(first, 0.02)
    x0, y0, x1, y1 = tight
    half = min(0.9 * max(x1 - x0, y1 - y0), w / 2, h / 2)
    ox = int(np.clip((x0 + x1) / 2 - half, 0, w - 2 * half))
    oy = int(np.clip((y0 + y1) / 2 - half, 0, h - 2 * half))
    part = bgr[oy:oy + int(2 * half), ox:ox + int(2 * half)]
    sam.look(part)
    b = np.clip([x0 - ox, y0 - oy, x1 - ox, y1 - oy], 0, 2 * half - 1)
    best = None
    for s, m in sam.ask(b, [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)]):
        full = np.zeros((h, w), np.uint8)
        full[oy:oy + m.shape[0], ox:ox + m.shape[1]] = m
        full = tidy(full)
        rank = s + (overlap(full, first) if first is not None else 0)
        if best is None or rank > best[0]:
            best = rank, s, full
    if first is not None and overlap(best[2], first) < 0.8:
        return score, first
    return best[1:]


def skin(bgr):
    """살색 영역. 추적에서 놓친 손이 물체를 가린 곳도 '모르는 곳'으로 두기 위해 쓴다."""
    c = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2YCrCb)
    m = cv2.inRange(c, (40, 137, 80), (255, 175, 127))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def without_hand(bgr, mask):
    """물체에 딸려 들어온 손을 뗀 마스크. 물체 자체가 살색이면(절반 넘게) 그대로 둔다."""
    s = cv2.bitwise_and(cv2.morphologyEx(skin(bgr), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), mask)
    s = cv2.morphologyEx(s, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    area = np.count_nonzero(mask)
    if not 0.004 * area < np.count_nonzero(s) < 0.5 * area:
        return mask
    left = cv2.bitwise_and(mask, 255 - cv2.dilate(s, np.ones((7, 7), np.uint8)))
    left = cv2.morphologyEx(left, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))      # 손톱, 그림자 같은 자투리
    n, lab, stat, _ = cv2.connectedComponentsWithStats(left)
    if n < 2:
        return mask
    big = np.where(lab == 1 + stat[1:, 4].argmax(), 255, 0).astype(np.uint8)
    # 손잡이처럼 가는 부분은 원래 마스크에서 되살린다
    near = cv2.dilate(big, np.ones((9, 9), np.uint8))
    return np.where((near > 0) & (mask > 0) & (cv2.dilate(s, np.ones((5, 5), np.uint8)) == 0), 255, 0).astype(np.uint8)
