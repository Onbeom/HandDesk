"""무늬가 없는 물체의 회전 각도 추정.

지금까지의 각도로 거친 색 입힌 모형을 만들고, 모형을 여러 각도로 그려 각 장면과 가장 닮은 각도와 위치를 찾는다.
각도가 한 방향으로 이어지도록 전체 장면을 함께 고르고(동적 계획법), 모형 만들기와 각도 찾기를 되풀이한다.
"""
import math

import cv2
import numpy as np

from .depth import body_distance
from .shape import carve, normals, paint, to_mesh
from .turntable import Motion, project

ANGLES = 90
TALL = 56                       # 비교할 때 물체 높이(픽셀)


def feature(img, mask):
    """물체 안은 색, 밖은 0. 윤곽도 함께 비교한다."""
    m = (mask > 0).astype(np.float32)[..., None]
    return np.concatenate([m * 0.7, m * (img.astype(np.float32) / 255 - 0.5)], -1)


def relief(ahead, half):
    """물체 중심보다 카메라 쪽으로 나온 정도. 손잡이가 앞에 있는지 뒤에 있는지는 색보다 거리가 분명하다."""
    return 0.3 * np.clip(ahead / half, -1.6, 1.6).astype(np.float32)


def templates(v, n, c, tilt, focal, center, size, window, half=None):
    """모형을 ANGLES가지 각도로 그린 그림들. half(물체 반폭)를 주면 튀어나온 정도도 그린다."""
    out = []
    ct, st = math.cos(tilt), math.sin(tilt)
    x0, y0, x1, y1 = window
    for a in np.arange(ANGLES) * 2 * math.pi / ANGLES:
        co, si = math.cos(a), math.sin(a)
        zz = -si * v[:, 0] + co * v[:, 2]
        face = n[:, 1] * st + (-si * n[:, 0] + co * n[:, 2]) * ct
        k = np.nonzero(face > -0.05)[0]
        k = k[np.argsort(v[k, 1] * st + zz[k] * ct)]
        q = np.round(project(v[k], a, np.zeros(2), tilt, focal, center)).astype(int) - (x0, y0)
        img, m = np.zeros((y1 - y0, x1 - x0, 3), np.uint8), np.zeros((y1 - y0, x1 - x0), np.uint8)
        col = np.clip(c[k], 0, 255).astype(np.uint8)
        near, rise = v[k, 1] * st + zz[k] * ct, np.zeros((y1 - y0, x1 - x0), np.float32)
        for d in ((1, 0), (0, 1), (0, 0)):
            i = q + d
            ok = (i[:, 0] >= 0) & (i[:, 0] < x1 - x0) & (i[:, 1] >= 0) & (i[:, 1] < y1 - y0)
            img[i[ok, 1], i[ok, 0]], m[i[ok, 1], i[ok, 0]] = col[ok], 255
            rise[i[ok, 1], i[ok, 0]] = near[ok]
        full = feature(img, cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
        out.append(full if half is None else np.concatenate([full, relief(rise, half)[..., None]], -1))
    return np.stack(out)


def path(cost, prior, way, band, most=8, smooth=0.08):
    """각도가 way 방향으로만(조금의 되돌림은 허용) 이어지고 어림값 prior에서 band 안에 있는 가장 싼 길.

    각도를 감지 않고 펼쳐 둬서 '거의 돌지 않았다'는 엉뚱한 답으로 빠지지 않게 한다.
    """
    T, A = cost.shape
    unit = np.median(cost) - np.median(cost.min(1)) + 1e-9
    want = way * prior * A / (2 * math.pi)              # 도는 방향을 +로 놓은 칸 번호
    low = int(np.floor(want.min() - band)) - 1
    n = int(np.ceil(want.max() + band)) + 2 - low
    state = np.arange(low, low + n)
    c = cost[:, (way * state) % A] / unit
    off = np.abs(state[None] - want[:, None]) / band
    c = c + 0.3 * off ** 2 + np.where(off > 1, 1e3, 0)
    total, back = c[0].copy(), np.zeros((T, n), int)
    for t in range(1, T):
        opts = np.full((most + 2, n), np.inf)
        for r, s in enumerate(range(-1, most + 1)):
            w = smooth * abs(s) / most + (0.05 if s < 0 else 0)
            if s > 0:
                opts[r, s:] = total[:-s] + w
            elif s < 0:
                opts[r, :s] = total[-s:] + w
            else:
                opts[r] = total
        k = opts.argmin(0)
        back[t] = k - 1
        total = opts.min(0) + c[t]
    at, out = int(total.argmin()), np.zeros(T, int)
    for t in range(T - 1, -1, -1):
        out[t] = state[at]
        at -= back[t][at]
    idx = (way * out) % A
    return way * out * 2 * math.pi / A, float(cost[np.arange(T), idx].mean())


def returned(F, V):
    """처음 모습 그대로인 마지막 장면, 다시 돌아온 첫 장면, 돌아온 모습으로 머문 마지막 장면. 없으면 None."""
    d = np.full(len(F), np.nan)
    for t in range(len(F)):
        v = V[0] & V[t]
        if v.mean() > 0.5:
            d[t] = ((F[t] - F[0]) ** 2).sum(-1)[v].mean()
    ok = np.isfinite(d)
    if ok.sum() < 10:
        return None
    d = np.interp(np.arange(len(F)), np.nonzero(ok)[0], d[ok])
    top, low = np.percentile(d, 85), np.percentile(d, 5)
    line = low + 0.3 * (top - low)
    away = np.nonzero(d > low + 0.7 * (top - low))[0]
    if top < 2 * low or len(away) < 3:
        return None
    # 돌아온 뒤 한동안 머무는 곳만 친다. 뒤쪽에서 잠깐 비슷해 보이는 것과 가린다.
    for t in range(away[len(away) // 2], len(F) - 2):
        if (d[t:t + 3] < line).all():
            end = t
            while end + 1 < len(F) and d[end + 1] < line:
                end += 1
            # 비슷해 보이기 시작한 때가 아니라 거의 같아진 때를 한 바퀴의 시작과 끝으로 본다
            close = 0.1 * (top - low)
            go = 0
            while d[go + 1] < low + close:
                go += 1
            return go, t + int(np.nonzero(d[t:end + 1] <= d[t:end + 1].min() + close)[0][0]), end
    return None


def spread(small, masks, blocked):
    """겉모습이 바뀐 만큼 돌았다고 본 첫 어림. 멈춰 있던 시간은 돌지 않은 것으로 친다."""
    T, step = len(small), np.zeros(len(small))
    f = [feature(a, m) for a, m in zip(small, masks)]
    for t in range(1, T):
        ok = (blocked[t] == 0) & (blocked[t - 1] == 0)
        step[t] = np.abs(f[t] - f[t - 1])[ok].sum() / max(ok.sum(), 1)
    step = np.maximum(step - np.percentile(step[1:], 15), 0)
    step = np.minimum(step, np.percentile(step, 90))
    # 손잡이가 뒤로 가면 돌아도 겉모습이 그대로이므로 어느 정도는 늘 돈다고 본다
    step[1:] += 0.35 * step.max() + 1e-6
    return np.cumsum(step) / step.sum()


def warp(img, pose, k, size, center, mode=cv2.INTER_LINEAR):
    """pose(가로 이동, 세로 이동, 크기)를 없애고 k배로 줄인 그림."""
    dx, dy, sc = pose
    a = k / sc
    m = np.float32([[a, 0, size[0] / 2 - a * (center[0] + dx)], [0, a, size[1] / 2 - a * (center[1] + dy)]])
    return cv2.warpAffine(img, m, size, flags=mode)


def steady(frames, masks, blocked, k, size, center):
    """책상 위에서 밀린 만큼을 없애려고 모든 장면을 평균 모습에 맞춘다. 장면별 (dx, dy, 크기)."""
    T, pose = len(frames), []
    for m in masks:                 # 손잡이보다 몸통이 크므로 세로로 꽉 찬 열의 가운데를 몸통으로 본다
        col = (m > 0).sum(0)
        xs = np.nonzero(col > 0.6 * col.max())[0]
        ys = np.nonzero(m.any(1))[0]
        pose.append([(xs[0] + xs[-1]) / 2 - center[0], (ys[0] + ys[-1]) / 2 - center[1], 1.0])
    pose = np.array(pose)

    def one(t, q):
        a, m, b = (warp(x[t], q, k, size, center, cv2.INTER_LINEAR) for x in (frames, masks, blocked))
        return feature(a, np.where(m > 127, 255, 0)), b < 20

    for size_step in ((0, 1.0), (0.02, 0.5), (0.01, 0.25)):
        both = [one(t, pose[t]) for t in range(T)]
        w = np.stack([b for _, b in both])[..., None].astype(np.float32)
        ref = (np.stack([a for a, _ in both]) * w).sum(0) / np.maximum(w.sum(0), 1)
        sc, px = size_step
        for t in range(T):
            def err(q):
                a, ok = one(t, q)
                return float(((a - ref) ** 2).sum(-1)[ok].mean()) if ok.any() else 9.0
            best = err(pose[t])
            for _ in range(6):
                old = best
                for d in ((px / k, 0, 0), (-px / k, 0, 0), (0, px / k, 0), (0, -px / k, 0), (0, 0, sc), (0, 0, -sc)):
                    if any(d):
                        q = pose[t] + d
                        e = err(q)
                        if e < best:
                            best, pose[t] = e, q
                if old - best < 1e-6:
                    break
    return pose


def gain(frames, masks):
    """자동 노출로 달라진 밝기를 맞춘다."""
    mid = np.array([np.median(f[m > 0], 0) if (m > 0).any() else (128,) * 3 for f, m in zip(frames, masks)]) + 1
    return [np.clip(f * (np.median(mid, 0) / v), 0, 255).astype(np.uint8) for f, v in zip(frames, mid)]


def small_size(masks, px):
    tall = np.median([np.ptp(np.nonzero(m)[0]) for m in masks])
    wide = np.median([np.ptp(np.nonzero(m)[1]) for m in masks])
    k = px / tall
    return k, (int(k * max(wide, tall) * 1.7) // 2 * 2, int(px * 1.3) // 2 * 2)


def one_turn(frames, masks, blocked):
    """(돌리기 시작한 장면, 한 바퀴 돌아온 장면). 확인하지 못하면 None."""
    k, size = small_size(masks, TALL)
    center = masks[0].shape[1] / 2, masks[0].shape[0] / 2
    frames = gain(frames, masks)
    pose = steady(frames, masks, blocked, k, size, center)
    F, V = [], []
    for a, m, b, q in zip(frames, masks, blocked, pose):
        a, m, b = (warp(x, q, k, size, center, cv2.INTER_AREA) for x in (a, m, b))
        F.append(feature(a, np.where(m > 127, 255, 0)))
        V.append(b <= 20)
    r = returned(np.stack(F), np.stack(V))
    return None if r is None else (max(r[0] - 1, 0), min(r[1] + 1, len(frames) - 1))


def pointing(near, masks, blocked, tilt, focal, center):
    """손잡이처럼 몸통 밖으로 튀어나온 부분이 가리키는 방향을 거리로 재서 장면별 각도를 구한다. 뚜렷하지 않으면 None.

    near: 물체 중심까지를 1로 본 거리. 튀어나온 부분이 뒤로 숨은 장면은 앞뒤 장면 사이를 잇는다.
    """
    T, ang = len(near), np.full(len(near), np.nan)
    ct, st = math.cos(tilt), math.sin(tilt)
    for t, (d, m, b) in enumerate(zip(near, masks, blocked)):
        inner = cv2.erode(m, np.ones((3, 3), np.uint8))         # 가장자리에서는 앞뒤 거리가 섞인다
        col = (m > 0).sum(0)
        xs, ys = np.nonzero(col > 0.6 * max(col.max(), 1))[0], np.nonzero(m.any(1))[0]
        if len(xs) < 4:
            continue
        R = (xs[-1] - xs[0]) / 2 / focal
        v, u = np.nonzero((inner > 0) & (d > 0) & (b == 0))
        keep = (v > ys[0] + 0.3 * len(ys)) & (v < ys[0] + 0.85 * len(ys))     # 뚫린 입구와 바닥은 뺀다
        v, u = v[keep], u[keep]
        z = d[v, u]
        x, y = (u - center[0]) / focal * z, (center[1] - v) / focal * z
        z = (1 - z) * ct - y * st
        far = np.hypot(x, z)
        out = (far > 1.22 * R) & (far < 3 * R) & (z > -0.7 * R)
        if out.sum() > 0.01 * (m > 0).sum():
            ang[t] = math.atan2(np.median(x[out]), np.median(z[out]))
    ok = np.nonzero(np.isfinite(ang))[0]
    if len(ok) < max(8, 0.35 * T):
        return None
    a = np.unwrap(ang[ok])
    way = 1 if a[-1] > a[0] else -1
    turned, back = abs(a[-1] - a[0]), np.maximum(-way * np.diff(a), 0).sum()
    if not math.radians(200) < turned < math.radians(500) or back > 0.15 * turned:
        return None                 # 상자 모서리처럼 여러 곳이 번갈아 튀어나오면 믿지 않는다
    a = way * np.maximum.accumulate(way * a)
    phi = np.interp(np.arange(T), ok, a)
    if ok[0] > 0 or ok[-1] < T - 1:         # 처음과 끝에서 안 보였으면 평균 빠르기로 잇는다
        rate = (a[-1] - a[0]) / (ok[-1] - ok[0])
        t = np.arange(T)
        phi = np.where(t < ok[0], a[0] + rate * (t - ok[0]), np.where(t > ok[-1], a[-1] + rate * (t - ok[-1]), phi))
    return phi, way


def solve(frames, masks, blocked, focal, tilts=(0.15, 0.25, 0.35, 0.45, 0.6), guesses=None, log=None, whole=False,
          depths=None):
    """장면을 같은 자리로 맞추고 각도를 찾는다. (맞춘 장면, 마스크, 가림, Motion, 거리, 실제 배율).

    depths(미터)를 주면 거리도 물체 중심까지를 1로 맞춰 주고, 실제 배율은 길이 1에 해당하는 미터다.
    """
    H, W = masks[0].shape
    center = W / 2, H / 2
    frames = gain(frames, masks)
    tall = np.median([np.ptp(np.nonzero(m)[0]) for m in masks])
    wide = np.median([np.ptp(np.nonzero(m)[1]) for m in masks])
    T = len(frames)

    def level(px):
        k = px / tall
        return k, (int(k * max(wide, tall) * 1.7) // 2 * 2, int(px * 1.3) // 2 * 2)

    k, size = level(TALL)
    pose = steady(frames, masks, blocked, k, size, center)

    def ranges(pose, k, size):
        """맞춘 장면에 겹치는 거리(물체 중심까지 = 1)."""
        if real is None:
            return None
        return [warp(d, q, k, size, center, cv2.INTER_NEAREST) * (q[2] / real) for d, q in zip(depths, pose)]

    def prepare(pose, k, size):
        a, m, b = ([warp(x, q, k, size, center, cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR) for x, q in zip(xs, pose)]
                   for xs in (frames, masks, blocked))
        m = [np.where(x > 127, 255, 0).astype(np.uint8) for x in m]
        b = [np.where(x > 20, 255, 0).astype(np.uint8) for x in b]
        return a, m, b

    def run(phi, pose, tilt, way, bands, px=TALL, cells=46, reach=(2, 1), loose=(0.45, 0.65)):
        k, size = level(px)
        mid, f = (size[0] / 2, size[1] / 2), focal * k
        prior, still = phi, np.zeros((T, 2))
        dxs = [(x, y) for y in range(-reach[1], reach[1] + 1) for x in range(-reach[0], reach[0] + 1)]
        for r, band in enumerate(bands):
            sm = prepare(pose, k, size)
            F = np.stack([feature(a, m) for a, m in zip(sm[0], sm[1])])
            V = np.stack([b == 0 for b in sm[2]]).astype(np.float32)
            far, half = ranges(pose, k, size), None
            if far is not None:
                half, far, seen = 0.5 * wide / focal, np.stack(far), np.stack(sm[1]) > 0
                known = seen & (far > 0)
                z = np.where(known, relief(1 - far, half), 0)
                usual = z.sum(0) / np.maximum(known.sum(0), 1)      # 못 잰 곳은 늘 보이던 값으로 채워 판단에서 뺀다
                F = np.concatenate([F, np.where(seen & ~known, usual, z)[..., None]], -1)
            # 돌아도 변하지 않는 몸통보다 손잡이나 글자처럼 변하는 자리를 크게 친다
            n_ = np.maximum(V.sum(0), 1)[..., None]
            var = (((F - (F * V[..., None]).sum(0) / n_) ** 2 * V[..., None]).sum(0) / n_).sum(-1)
            W = np.sqrt(0.05 + var / (var + 0.5 * np.percentile(var, 97) + 1e-9)).astype(np.float32)
            V = V * W ** 2
            vv = V.reshape(T, -1)
            vf = (F * V[..., None]).reshape(T, -1)
            ff = ((F ** 2).sum(-1) * V).reshape(T, -1).sum(1)
            mo = Motion(phi, still, tilt, f, mid, 0, "look", False)
            v, tris = to_mesh(*carve(sm[1], sm[2], mo, grid=cells,
                                      loose=loose[0] + (loose[1] - loose[0]) * r / max(len(bands) - 1, 1)))
            n = normals(v, tris)
            c = paint(v, n, *sm, mo)
            pts, nn, cc = (np.concatenate([a, a[tris].mean(1)]) for a in (v, n, c))
            tm = templates(pts, nn, cc, tilt, f, mid, None, (0, 0, *size), half)
            best = np.full((T, ANGLES), np.inf, np.float32)
            where = np.zeros((T, ANGLES), int)
            for i, (dx, dy) in enumerate(dxs):
                t = np.roll(tm, (dy, dx), (1, 2)).reshape(ANGLES, -1, F.shape[-1])
                e = vv @ (t ** 2).sum(2).T - 2 * vf @ t.reshape(ANGLES, -1).T + ff[:, None]
                hit = e < best
                best[hit], where[hit] = e[hit], i
            best /= np.maximum(vv.sum(1, keepdims=True), 1)
            phi, score = path(best, prior, way, band)
            prior = phi
            at = np.round(phi * ANGLES / (2 * math.pi)).astype(int) % ANGLES
            d = np.array(dxs)[where[np.arange(T), at]].astype(float)
            pose = pose.copy()
            pose[:, :2] += 0.7 * (d - np.median(d, 0)) / k
        return score, phi, pose, tilt, way

    sm = prepare(pose, k, size)
    F = np.stack([feature(a, m) for a, m in zip(sm[0], sm[1])])
    V = np.stack([b == 0 for b in sm[2]])
    loop, first = returned(F, V), spread(*sm)
    used = np.arange(T)
    if whole:                       # 이미 정확히 한 바퀴만 골라 온 장면들
        loop, go, back_ = (0, T - 1, T - 1), 0, T - 1
    if loop and guesses is None and not whole:    # 정확히 한 바퀴만 쓴다. 멈춰 있던 앞뒤는 세 장씩만 남긴다
        go, back_, stay = loop
        used = np.arange(max(go - 2, 0), min(max(back_ + 2, back_), stay) + 1)
        frames, masks, blocked = ([a[i] for i in used] for a in (frames, masks, blocked))
        pose, T = pose[used], len(used)
        depths = None if depths is None else [depths[i] for i in used]
        go, back_ = go - used[0], back_ - used[0]
    real = None
    if depths is not None:
        real = [body_distance(d, m, focal) * q[2] for d, m, q in zip(depths, masks, pose)]
        real = float(np.nanmedian(real)) if np.isfinite(real).sum() >= 3 else None
    starts = []
    if guesses is not None:
        starts = [(np.asarray(g, float), 1 if g[-1] >= g[0] else -1) for g in guesses]
    else:       # 도는 방향, 빠르기의 들쭉날쭉함을 여러 가지로 시작해 가장 잘 맞는 것을 고른다
        u = np.arange(T, dtype=float)
        if loop:
            base = [np.interp(u, [go, back_], [0, 1])]
            bends = (0, -0.1, 0.1)
        else:
            base, bends = [u / (T - 1), 1.2 * u / (T - 1), 1.1 * first], (0, 0.1)
        for b in base:
            for bend in bends:
                g = b + bend * np.sin(2 * math.pi * np.clip(b, 0, 1))
                starts += [(way * 2 * math.pi * g, way) for way in (1, -1)]
    whole_size = int(1.7 * max(wide, tall)) // 2 * 2, int(1.3 * tall) // 2 * 2
    middle = whole_size[0] / 2, whole_size[1] / 2

    def finish(phi, pose, tilt, score):
        closed = np.ptp(phi) > math.radians(330)
        return (*prepare(pose, 1.0, whole_size), Motion(phi, np.zeros((T, 2)), tilt, focal, middle, score, "look", closed),
                ranges(pose, 1.0, whole_size), real)

    handle = None
    if real is not None and guesses is None:
        full = prepare(pose, 1.0, whole_size)
        handle = pointing(ranges(pose, 1.0, whole_size), full[1], full[2], tilts[len(tilts) // 2], focal, middle)
    if handle is not None:      # 직접 잰 각도(가상 컵에서 중앙값 3도)가 겉모습으로 맞춘 것보다 정확하므로 그대로 쓴다
        return finish(handle[0], pose, tilts[len(tilts) // 2], 0.0)
    tries = []
    for g, way in starts:
        try:
            tries.append(run(g, pose, 0.25, way, (14, 12, 10, 8, 8)))
        except ValueError:
            pass
    if not tries:
        raise ValueError("물체 윤곽을 얻지 못했습니다.")
    tries.sort(key=lambda a: a[0])
    done = [run(*tries[0][1:3], tilt, tries[0][4], (8, 6), loose=(0.6, 0.65)) for tilt in tilts]
    done.sort(key=lambda a: a[0])
    # 내려다보는 각도는 자세히 그려 봐야 가려지므로 가까운 둘을 끝까지 맞춰 비교한다
    fine = [run(*a[1:3], a[3], a[4], (6, 5, 5, 4, 4), 100, 64, loose=(0.6, 0.8)) for a in done[:2]]
    s = min(fine, key=lambda a: a[0])
    if log is not None:
        log += [loop, [(round(a[0], 5), a[4], a[3], round(math.degrees(np.ptp(a[1])))) for a in tries + done + fine]]
    return finish(s[1], s[2], s[3], s[0])
