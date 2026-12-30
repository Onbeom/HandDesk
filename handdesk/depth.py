"""깊이 카메라의 거리 영상에서 물체까지의 거리, 책상 면의 기울기를 구한다. 거리는 미터, 못 잰 곳은 0."""
import math

import cv2
import numpy as np


def body_distance(depth, mask, focal):
    """카메라에서 물체 중심축까지의 거리. 몸통 앞면까지의 거리에 몸통 반지름을 더한다. 못 구하면 nan."""
    col = (mask > 0).sum(0)
    xs = np.nonzero(col > 0.6 * max(col.max(), 1))[0]
    if len(xs) < 4:
        return math.nan
    mid, half = (xs[0] + xs[-1]) / 2, (xs[-1] - xs[0] + 1) / 2
    ys = np.nonzero(mask.any(1))[0]
    y0, y1 = ys[0] + 0.45 * len(ys), ys[0] + 0.8 * len(ys)      # 뚫린 윗부분을 피해 몸통 아래쪽을 본다
    part = np.s_[int(y0):int(y1) + 1, int(mid - 0.25 * half):int(mid + 0.25 * half) + 1]
    z = depth[part][(mask[part] > 0) & (depth[part] > 0)]
    if len(z) < 10:
        return math.nan
    z = float(np.median(z))
    return z + half * z / max(focal - half, 1)


def desk_tilt(depth, mask, focal, center):
    """책상 면에서 구한, 카메라가 내려다보는 각도(라디안). 책상이 안 보이면 None."""
    h, w = depth.shape
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None
    x0, x1, y1, tall = xs.min(), xs.max(), ys.max(), np.ptp(ys)
    zone = np.zeros_like(mask)
    zone[int(max(y1 - 0.35 * tall, 0)):int(min(y1 + 0.8 * tall, h)), int(max(x0 - 1.5 * tall, 0)):int(min(x1 + 1.5 * tall, w))] = 1
    zone[cv2.dilate(mask, np.ones((15, 15), np.uint8)) > 0] = 0
    near = np.median(depth[(mask > 0) & (depth > 0)]) if ((mask > 0) & (depth > 0)).any() else 0
    v, u = np.nonzero((zone > 0) & (depth > 0) & (np.abs(depth - near) < 0.6 * near))
    if len(u) < 300:
        return None
    r = np.random.default_rng(0)
    k = r.choice(len(u), min(len(u), 6000), replace=False)
    z = depth[v[k], u[k]]
    p = np.column_stack([(u[k] - center[0]) / focal * z, -(v[k] - center[1]) / focal * z, -z])   # y 위, z 카메라 쪽
    tri = p[r.integers(0, len(p), (300, 3))]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(n, axis=1)
    n, a = n[size > 1e-9] / size[size > 1e-9][:, None], tri[size > 1e-9, 0]
    n *= np.where(n[:, 1:2] < 0, -1, 1)
    good = n[:, 1] > 0.3                    # 벽이 아니라 바닥에 가까운 면만
    if not good.any():
        return None
    n, a = n[good], a[good]
    off = np.abs(p @ n.T - (a * n).sum(1)) < 0.006 + 0.004 * near
    best = off.sum(0).argmax()
    use = p[off[:, best]]
    if len(use) < 0.35 * len(p):
        return None
    n = np.linalg.svd(use - use.mean(0), full_matrices=False)[2][2]
    n = n if n[1] > 0 else -n
    return float(math.atan2(n[2], n[1]))
