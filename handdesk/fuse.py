"""깊이 카메라로 찍은 책상 방식 촬영을 3D로 만든다.

카메라가 고정돼 있으므로 책상 면을 한 번 구해 책상 좌표(x 오른쪽, y 책상 위 높이, z 카메라 쪽, 미터)를 쓴다.
물체는 책상 위에서 밀리고 돌기만 하므로 장면마다 위치(x, z)와 각도 하나만 구하면 된다.
"""
import math
import warnings
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Desk:
    """책상 좌표와 카메라의 관계."""
    axes: np.ndarray        # 행이 책상 좌표의 x, y, z 축(카메라 좌표로 표현)
    off: float              # 카메라에서 책상 면까지의 거리(위쪽이 +이므로 보통 음수)
    focal: float
    center: tuple

    def points(self, depth):
        """거리 영상 -> 화소마다 책상 좌표 (H, W, 3)."""
        h, w = depth.shape
        u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        p = np.stack([(u - self.center[0]) / self.focal * depth, -(v - self.center[1]) / self.focal * depth, -depth], -1)
        q = p @ self.axes.T.astype(np.float32)
        q[..., 1] -= self.off
        return q

    def project(self, q):
        """책상 좌표 -> (화면 x, y, 카메라까지의 거리)."""
        p = (q + (0, self.off, 0)) @ self.axes
        d = np.maximum(-p[:, 2], 1e-3)
        return np.column_stack([self.center[0] + self.focal * p[:, 0] / d, self.center[1] - self.focal * p[:, 1] / d, d])


def find_desk(depths, mask, focal, center):
    """물체 둘레의 책상 면. 못 찾으면 None. mask: 첫 장면의 물체."""
    ys, xs = np.nonzero(mask)
    near = np.median(depths[0][(mask > 0) & (depths[0] > 0)])
    stack = np.sort(np.stack([d[::2, ::2] for d in depths[::max(len(depths) // 9, 1)]]), 0)
    back = stack[int(0.7 * len(stack))]         # 물체와 손이 지나가지 않은 때의 거리
    tall = np.ptp(ys)
    v, u = np.nonzero((back > 0) & (np.abs(back - near) < 0.5 * near))
    v, u = 2 * v, 2 * u
    keep = (v > ys.min() + 0.5 * tall) & (np.abs(u - xs.mean()) < 2.5 * tall)
    v, u = v[keep], u[keep]
    if len(v) < 500:
        return None
    r = np.random.default_rng(0)
    k = r.choice(len(v), min(len(v), 5000), replace=False)
    z = back[v[k] // 2, u[k] // 2]
    p = np.column_stack([(u[k] - center[0]) / focal * z, -(v[k] - center[1]) / focal * z, -z])
    t = p[r.integers(0, len(p), (400, 3))]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    size = np.linalg.norm(n, axis=1)
    n, a = n[size > 1e-9] / size[size > 1e-9][:, None], t[size > 1e-9, 0]
    n *= np.where(n[:, 1:2] < 0, -1, 1)
    n, a = n[n[:, 1] > 0.6], a[n[:, 1] > 0.6]
    if not len(n):
        return None
    # 물체 바닥 높이에 있는 수평에 가까운 면
    fit = (np.abs(p @ n.T - (a * n).sum(1)) < 0.006).sum(0)
    best = fit.argmax()
    if fit[best] < 0.12 * len(p):
        return None
    for tol in (0.008, 0.005):
        use = p[np.abs(p @ n[best] - a[best] @ n[best]) < tol] if tol == 0.008 else use[np.abs((use - mid) @ up) < tol]
        mid = use.mean(0)
        up = np.linalg.svd(use - mid, full_matrices=False)[2][2]
        up = up if up[1] > 0 else -up
    z = np.array([0, 0, 1.0]) - up[2] * up
    z /= np.linalg.norm(z)
    return Desk(np.stack([np.cross(up, z), up, z]), float(mid @ up), focal, center)


def circle(p, radius=None):
    """(x, z) 점들에 맞는 원의 중심과 반지름. 손잡이처럼 벗어난 점은 뺀다."""
    keep = np.ones(len(p), bool)
    c = p.mean(0) - (0, radius or 0.03)
    r = radius or 0.03
    for i in range(12):
        q = p[keep]
        d = q - c
        n = np.linalg.norm(d, axis=1)
        e = n - r
        J = np.column_stack([-d / np.maximum(n, 1e-6)[:, None], -np.ones(len(q))])
        if radius:
            J = J[:, :2]
        step = np.linalg.lstsq(J, -e, rcond=None)[0]
        c = c + np.clip(step[:2], -0.03, 0.03)
        r = r if radius else float(np.clip(r + step[2], 0.01, 0.3))
        e = np.abs(np.linalg.norm(p - c, axis=1) - r)
        keep = e < max(2.5 * np.median(e), 0.003)
    return c, r, float(np.median(e))


@dataclass
class Poses:
    """장면마다의 물체 위치와 각도."""
    at: np.ndarray          # (T, 2) 책상 위 x, z
    angle: np.ndarray       # (T,) 라디안. 못 구했으면 None
    radius: float
    top: float              # 물체 높이


def around(q, depth, at, reach, low, high):
    """at에서 reach 안, 높이 low~high인 점들의 (x, z, 높이)."""
    ok = (depth > 0) & (np.abs(q[..., 0] - at[0]) < reach) & (np.abs(q[..., 2] - at[1]) < reach) & (q[..., 1] > low) & (q[..., 1] < high)
    p = q[ok]
    return p[np.hypot(p[:, 0] - at[0], p[:, 2] - at[1]) < reach]


def still(depths):
    """촬영 내내 거의 그대로인 화소의 거리(나머지는 0). 옆에 놓인 다른 물건을 손잡이로 착각하지 않으려고 쓴다."""
    some = np.stack([d[::2, ::2] for d in depths[::max(len(depths) // 40, 1)]])
    some = np.where(some > 0, some, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)         # 한 번도 거리가 안 잡힌 화소
        usual = np.nanmedian(some, 0)
        same = np.nanmean(np.where(np.isfinite(some), np.abs(some - usual) < 0.012, np.nan), 0) > 0.7
    # 물건 가장자리는 거리가 흔들리므로 가까운 쪽 값을 조금 넓혀 덮는다
    usual = cv2.erode(np.where(same, usual, 99).astype(np.float32), np.ones((5, 5), np.uint8))
    usual[usual > 90] = 0
    return cv2.resize(usual, depths[0].shape[1::-1], interpolation=cv2.INTER_NEAREST)


def follow_object(depths, mask, desk):
    """물체를 책상 위에서 따라간다. 첫 장면에는 손이 없다고 본다."""
    q = desk.points(depths[0])
    seed = q[(mask > 0) & (depths[0] > 0)]
    mid = np.median(seed, 0)
    # 첫 장면에서 물체 높이: 물체 앞면과 이어진 점들이 끊기는 곳
    col = around(q, depths[0], (mid[0], mid[2]), 0.12, 0.008, 0.6)
    near = col[np.abs(col[:, 2] - mid[2]) < 0.08]
    hist = np.histogram(near[:, 1], np.arange(0, 0.605, 0.005))[0]
    full = hist > 0.08 * np.percentile(hist[hist > 0], 80)
    k = int(np.percentile(seed[:, 1], 50) / 0.005)
    while k + 1 < len(full) and (full[k + 1] or full[k + 2:k + 4].any()):
        k += 1
    top = (k + 1) * 0.005
    body = around(q, depths[0], (mid[0], mid[2]), 0.12, 0.15 * top, 0.7 * top)
    c, r, _ = circle(body[:, [0, 2]])
    at, ang = [], np.full(len(depths), np.nan)
    fixed = still(depths)
    for t, d in enumerate(depths):
        q = desk.points(d)
        p = around(q, d, c, r + 0.05, 0.12 * top, 0.75 * top)
        if len(p) > 200:
            c, _, _ = circle(p[:, [0, 2]][:: max(len(p) // 4000, 1)], r)
        at.append(c)
        p = around(q, np.where((np.abs(d - fixed) < 0.02) & (np.hypot(q[..., 0] - c[0], q[..., 2] - c[1]) > 1.15 * r), 0, d), c, 2.6 * r, 0.12 * top, 0.9 * top)
        x, z = p[:, 0] - c[0], p[:, 2] - c[1]
        far = np.hypot(x, z)
        out = (far > 1.25 * r) & (z > -0.9 * r)
        if out.sum() > 0.008 * len(p):
            ang[t] = math.atan2(np.median(x[out]), np.median(z[out]))
    return Poses(np.array(at), ang, r, top)


def turned(angle):
    """잰 각도를 한 방향으로 이어 붙인다. 안 보인 장면은 사이를 잇는다. 뚜렷하지 않으면 None."""
    T = len(angle)
    ok = np.nonzero(np.isfinite(angle))[0]
    if len(ok) < max(10, 0.3 * T):
        return None
    a = angle[ok]
    # 이웃과 동떨어진 값 하나는 잘못 잰 것이다
    off = lambda x, y: np.abs((x - y + math.pi) % (2 * math.pi) - math.pi)
    lone = np.array([min(off(a[i], a[max(i - 1, 0)]) if i else 9, off(a[i], a[min(i + 1, len(a) - 1)]) if i + 1 < len(a) else 9)
                     for i in range(len(a))]) > math.radians(25)
    ok, a = ok[~lone], np.unwrap(a[~lone])
    if len(ok) < 10:
        return None
    way = 1 if a[-1] > a[0] else -1
    total = abs(a[-1] - a[0])
    if total < math.radians(200) or np.maximum(-way * np.diff(a), 0).sum() > 0.15 * total:
        return None                 # 상자 모서리처럼 여러 곳이 번갈아 튀어나오면 믿지 않는다
    a = way * (np.maximum.accumulate(way * a) + np.minimum.accumulate((way * a)[::-1])[::-1]) / 2
    return np.interp(np.arange(T), ok, a)


def choose(angle, most=36):
    """각도가 고르게 퍼지도록 장면을 고른다. 손이 없는 처음과 끝은 꼭 넣는다."""
    T = len(angle)
    want = np.linspace(angle.min(), angle.max(), most)
    pick = {0, T - 1, *(int(np.abs(angle - w).argmin()) for w in want)}
    return sorted(pick)


def frame_box(desk, at, reach, top, shape):
    """물체가 들어갈 화면 상자 (x0, y0, x1, y1)."""
    x, z = np.meshgrid([-reach, reach], [-reach, reach])
    q = np.array([[at[0] + a, y, at[1] + b] for a, b in zip(x.ravel(), z.ravel()) for y in (-0.004, top)])
    p = desk.project(q)
    return (max(p[:, 0].min(), 0), max(p[:, 1].min(), 0), min(p[:, 0].max(), shape[1] - 1), min(p[:, 1].max(), shape[0] - 1))


def view(v, desk, at, a):
    """물체 좌표의 점들을 한 장면의 (화면 x, y, 거리)로."""
    c, s = math.cos(a), math.sin(a)
    return desk.project(np.column_stack([c * v[:, 0] + s * v[:, 2] + at[0], v[:, 1], -s * v[:, 0] + c * v[:, 2] + at[1]]))


def model(masks, depths, hands, desk, at, angle, radius, top, grid=150):
    """윤곽과 거리로 깎는다. (격자 값, 시작점, 칸 크기).

    화소마다 세 가지로 본다. 물체 화소이고 잰 면보다 뒤 -> 물체일 수 있음. 물체 밖이거나 잰 면보다 앞 -> 비었음.
    손이나 더 가까운 것이 가림 -> 모름.
    """
    reach = 2.3 * radius
    cell = max(2 * reach, top) / grid
    n, ny = int(2 * reach / cell) + 2, int((top + 0.02) / cell) + 2
    start = np.array([-reach, 0.0, -reach])
    g = np.stack(np.meshgrid(np.arange(n), np.arange(ny), np.arange(n), indexing="ij"), -1).reshape(-1, 3)
    p = (start + g * cell).astype(np.float32)
    turn = np.floor(np.degrees(angle) / 5).astype(int) % 72         # 같은 각도의 장면이 많아도 표는 하나
    vote = 1 / np.bincount(turn, minlength=72)[turn]
    inn, out = np.zeros(len(p), np.float32), np.zeros(len(p), np.float32)
    for m, d, b, c, a, w in zip(masks, depths, hands, at, angle, vote):
        q = view(p, desk, c, a)
        i = np.round(q[:, :2]).astype(int)
        ok = (i[:, 0] >= 0) & (i[:, 0] < m.shape[1]) & (i[:, 1] >= 0) & (i[:, 1] < m.shape[0])
        k = np.where(ok, i[:, 1] * m.shape[1] + i[:, 0], 0)
        inside, far, hand = m.ravel()[k] > 0, d.ravel()[k], b.ravel()[k] > 0
        front = (far > 0) & (q[:, 2] < far - 0.006)                 # 잰 면보다 카메라 쪽이면 빈 곳
        cover = ~inside & (hand | ((far > 0) & (far < q[:, 2] - 0.015)))
        inn += w * (ok & inside & ~front)
        out += w * (ok & (front | (~inside & ~cover)))
    share = inn / np.maximum(inn + out, 1e-6)
    # 몸통은 엄격하게, 손잡이는 각도가 조금 틀려도 남도록 너그럽게
    need = np.where(np.hypot(p[:, 0], p[:, 2]) < 1.15 * radius, 0.82, 0.66)
    solid = np.clip(0.5 + 5 * (share - need), 0, 1) * (inn + out > 1.0)
    return solid.reshape(n, ny, n), start, cell


def colour(v, normals, images, masks, depths, hands, desk, at, angle):
    """점마다 정면으로 본 장면의 색을 모은다."""
    from .shape import fill_unseen, sample
    acc, wt = np.zeros((len(v), 3)), np.zeros(len(v))
    eye = -(np.array([0, desk.off, 0]))                             # 카메라 위치(책상 좌표)
    for img, m, d, b, c, a in zip(images, masks, depths, hands, at, angle):
        q = view(v, desk, c, a)
        i = np.round(q[:, :2]).astype(int)
        co, si = math.cos(a), math.sin(a)
        ray = np.column_stack([co * v[:, 0] + si * v[:, 2] + c[0], v[:, 1], -si * v[:, 0] + co * v[:, 2] + c[1]])
        ray = eye - ray
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        face = (np.column_stack([co * normals[:, 0] + si * normals[:, 2], normals[:, 1],
                                 -si * normals[:, 0] + co * normals[:, 2]]) * ray).sum(1)
        ok = (face > 0.25) & (i[:, 0] >= 0) & (i[:, 0] < m.shape[1]) & (i[:, 1] >= 0) & (i[:, 1] < m.shape[0])
        clean = cv2.erode(np.where(b > 0, 0, m).astype(np.uint8), np.ones((5, 5), np.uint8))
        k = i[ok]
        far = d[k[:, 1], k[:, 0]]
        ok[ok] &= (clean[k[:, 1], k[:, 0]] > 0) & ((far == 0) | (np.abs(far - q[ok, 2]) < 0.012))
        w = face[ok] ** 4
        acc[ok] += sample(img, q[ok, :2]) * w[:, None]
        wt[ok] += w
    return fill_unseen(v, acc / np.maximum(wt, 1e-12)[:, None], wt)
