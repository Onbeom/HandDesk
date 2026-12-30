"""물체 오려 내기. 색 모델(GrabCut)로 물체와 배경을 나누고, 추적한 손은 '모르는 곳'으로 뺀다."""
import cv2
import numpy as np

from .tracker import BONES, palm_size

WORK = 420          # 오려 낼 때 쓰는 영상의 긴 변


def hand_mask(shape, hands, grow=1.0, arm=True):
    """손 21점 목록에서 손과 손목 뒤쪽 팔이 덮는 영역을 만든다."""
    m = np.zeros(shape[:2], np.uint8)
    for pts in hands:
        p = np.asarray(pts, float)[:, :2]
        s = palm_size(p)
        q = lambda v: tuple(int(x) for x in np.round(v))
        for a, b in BONES:
            cv2.line(m, q(p[a]), q(p[b]), 255, max(int(0.30 * s * grow), 2))
        cv2.fillConvexPoly(m, cv2.convexHull(p[[0, 1, 5, 9, 13, 17]].astype(np.int32)), 255)
        if not arm:
            continue
        back = p[0] - p[9]
        back /= max(np.linalg.norm(back), 1e-6)
        cv2.line(m, q(p[0]), q(p[0] + back * 5 * s), 255, max(int(0.75 * s * grow), 2))
    return m


def _largest(mask, near):
    """near와 가장 많이 겹치는 덩어리만 남기고 작은 구멍을 메운다."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    if n < 2:
        return np.zeros_like(mask)
    hit = np.bincount(lab[near > 0], minlength=n).astype(float)
    hit[0] = 0
    k = int(np.argmax(hit)) if hit.max() > 0 else 1 + int(np.argmax(stats[1:, 4]))
    out = np.where(lab == k, 255, 0).astype(np.uint8)
    inv, il, st, _ = cv2.connectedComponentsWithStats(255 - out, connectivity=4)
    for i in range(1, inv):
        if st[i, 4] < 0.004 * stats[k, 4]:
            out[il == i] = 255
    return out


def segment(bgr, box=None, prior=None, hand=None):
    """물체 영역(0/255). 처음에는 box(x0, y0, x1, y1), 그다음부터는 앞 장면 결과 prior를 쓴다."""
    H, W = bgr.shape[:2]
    if prior is not None:
        ys, xs = np.nonzero(prior)
        if len(xs) == 0:
            return np.zeros((H, W), np.uint8)
        box = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    x0, y0, x1, y1 = (float(v) for v in box)
    pad = 0.3 * max(x1 - x0, y1 - y0)
    cx0, cy0 = int(max(x0 - pad, 0)), int(max(y0 - pad, 0))
    cx1, cy1 = int(min(x1 + pad, W)), int(min(y1 + pad, H))
    out = np.zeros((H, W), np.uint8)
    if cx1 - cx0 < 16 or cy1 - cy0 < 16:
        return out
    k = min(1.0, WORK / max(cx1 - cx0, cy1 - cy0))
    size = max(int((cx1 - cx0) * k), 8), max(int((cy1 - cy0) * k), 8)
    small = lambda im, mode: cv2.resize(im[cy0:cy1, cx0:cx1], size, interpolation=mode)
    img = small(bgr, cv2.INTER_AREA)
    lab = np.full(size[::-1], cv2.GC_BGD, np.uint8)
    if prior is None:
        a, b, c, d = (int((v - o) * k) for v, o in ((x0, cx0), (y0, cy0), (x1, cx0), (y1, cy0)))
        lab[max(b, 1):d - 1, max(a, 1):c - 1] = cv2.GC_PR_FGD
        near = np.zeros_like(lab)
        cv2.ellipse(near, ((a + c) // 2, (b + d) // 2), (max((c - a) // 6, 1), max((d - b) // 6, 1)), 0, 0, 360, 255, -1)
        lab[near > 0] = cv2.GC_FGD
        rounds = 5
    else:
        near = small(prior, cv2.INTER_NEAREST)
        r = max(int(0.06 * max(x1 - x0, y1 - y0) * k), 2)
        el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        edge = cv2.copyMakeBorder(near, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        lab[cv2.dilate(near, el) > 0] = cv2.GC_PR_BGD
        lab[near > 0] = cv2.GC_PR_FGD
        lab[cv2.erode(edge, el)[1:-1, 1:-1] > 0] = cv2.GC_FGD
        rounds = 2
    if hand is not None:
        lab[small(hand, cv2.INTER_NEAREST) > 0] = cv2.GC_BGD
    if not ((lab == cv2.GC_FGD).any() and (lab == cv2.GC_BGD).any()):
        return out
    try:
        cv2.setRNGSeed(1)
        cv2.grabCut(img, lab, None, np.zeros((1, 65)), np.zeros((1, 65)), rounds, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return out
    m = np.where((lab == cv2.GC_FGD) | (lab == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = _largest(m, near)
    big = cv2.resize(m, (cx1 - cx0, cy1 - cy0), interpolation=cv2.INTER_LINEAR)
    out[cy0:cy1, cx0:cx1] = np.where(big > 127, 255, 0)
    return out
