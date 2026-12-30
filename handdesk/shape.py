"""여러 방향의 윤곽에서 3D 모양을 만들고, 사진 색을 입히고, 2D 도면을 그린다."""
import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from .hud import text
from .turntable import project

GRID = 120        # 가장 긴 변의 칸 수. 생성은 뒤에서 하므로 품질을 우선한다


def surface(field, iso=0.5):
    """격자 값이 iso를 넘는 부분의 겉면(점, 사각형 면). 점 좌표는 격자 단위."""
    f = np.pad(field, 1) - iso
    inside = f > 0
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    n = np.array(f.shape) - 1
    cut = lambda a, c: a[c[0]:c[0] + n[0], c[1]:c[1] + n[1], c[2]:c[2] + n[2]]
    total = sum(cut(inside, c).astype(np.int8) for c in corners)
    active = (total > 0) & (total < 8)
    where = np.argwhere(active)
    if len(where) == 0:
        return np.zeros((0, 3)), np.zeros((0, 4), int)
    index = np.full(active.shape, -1)
    index[active] = np.arange(len(where))
    acc, cnt = np.zeros((len(where), 3)), np.zeros(len(where))
    for a in corners:           # 칸의 모서리 12개에서 경계가 지나는 곳을 평균한다
        for ax in range(3):
            if a[ax]:
                continue
            b = tuple(1 if i == ax else a[i] for i in range(3))
            va, vb = cut(f, a)[active], cut(f, b)[active]
            hit = (va > 0) != (vb > 0)
            t = np.where(hit, va / np.where(hit, va - vb, 1), 0)
            p = np.tile(np.array(a, float), (len(where), 1))
            p[:, ax] += t
            acc[hit] += p[hit]
            cnt += hit
    verts = where + acc / cnt[:, None] - 1
    quads = []
    for ax in range(3):         # 경계를 지나는 격자 선마다 둘레의 칸 네 개를 잇는다
        u, v = (ax + 1) % 3, (ax + 2) % 3
        a = inside[tuple(slice(0, -1) if i == ax else slice(1, -1) for i in range(3))]
        b = inside[tuple(slice(1, None) if i == ax else slice(1, -1) for i in range(3))]
        for flip, sel in ((False, a & ~b), (True, ~a & b)):
            q = np.argwhere(sel)
            q[:, u] += 1
            q[:, v] += 1
            ring = []
            for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
                c = q.copy()
                c[:, u] += du
                c[:, v] += dv
                ring.append(index[c[:, 0], c[:, 1], c[:, 2]])
            r = np.stack(ring, 1)
            quads.append(r[:, ::-1] if flip else r)
    return verts, np.concatenate(quads)


def normals(verts, tris):
    n = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    out = np.stack([np.bincount(tris.ravel(), np.repeat(n[:, k], 3), len(verts)) for k in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def triangles(quads):
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def flatten_ends(solid, ys, tilt):
    """비스듬히 내려다본 윤곽만으로는 평평한 위아래에 원뿔 모양 혹이 남는다. 그 높이를 계산해 잘라 낸다."""
    # 카메라와의 거리가 1이므로 높이 y를 내려다보는 각도는 대략 tilt - y이다
    # 혹의 높이는 그 층에서 가장 좁은 쪽 반폭으로 정해진다
    cell = ys[1] - ys[0]
    inner = np.array([distance_transform_edt(np.pad(solid[:, j] > 0.5, 1)).max() * cell for j in range(len(ys))])
    r = inner * np.tan(np.clip(tilt - ys, 0, 1.3))
    full = np.nonzero(inner > 0)[0]
    if len(full) < 4:
        return solid
    lo, hi = full[0], full[-1]

    def end(order, tip):
        # 혹 안에서는 끝에서 잰 높이가 r과 같다. 그보다 뚜렷이 높아지는 곳이 원래 물체이고, 평면은 높이 r에 있다.
        for i in order:
            h = abs(ys[i] - ys[tip])
            if h >= 1.2 * r[i] and h >= 2 * cell:
                return int(round(min(r[i], h) / cell))
        return 0

    a, b = lo + end(full, lo), hi - end(full[::-1], hi)
    if b - a < 3:
        return solid
    out = solid.copy()
    out[:, :a], out[:, b + 1:] = 0, 0
    return out


def carve(masks, blocked, motion, grid=GRID, loose=None, depths=None):
    """돌려 찍은 윤곽으로 깎는다. 손이 가린 곳은 판단에서 뺀다. (격자 값, 시작점, 칸 크기).

    loose(0~1)를 주면 몸통 밖에서 물체로 보인 비율이 그보다 큰 곳을 남긴다. 각도가 아직 부정확할 때
    손잡이처럼 가는 부분이 사라지지 않게 한다.
    depths(카메라에서 물체 중심까지를 1로 본 거리, 모르면 0)를 주면 보이는 면보다 앞쪽을 비운다. 컵 안쪽도 파인다.
    """
    f, (cx, cy) = motion.focal, motion.center
    half, tops, lows = 0, [], []
    for t, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        if len(xs) < 20:
            continue
        x = (xs - cx) / f - motion.shift[t, 0]
        half = max(half, np.percentile(np.abs(x), 99.5))
        tops.append((cy - ys.min()) / f)
        lows.append((cy - ys.max()) / f)
    if not tops:
        raise ValueError("물체 윤곽을 얻지 못했습니다.")
    half *= 1.25
    lean = half * math.sin(max(motion.tilt, 0))
    ct = math.cos(motion.tilt)
    y0, y1 = (np.median(lows) - lean) / ct - 0.1 * half, (np.median(tops) + lean) / ct + 0.1 * half
    cell = max(2 * half, y1 - y0) / grid
    nx, ny = int(math.ceil(2 * half / cell)) + 1, int(math.ceil((y1 - y0) / cell)) + 1
    start = np.array([-half, y0, -half])
    g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nx), indexing="ij"), -1).reshape(-1, 3)
    p = (start + g * cell).astype(np.float32)
    # 가만히 둔 동안 찍힌 같은 각도의 장면이 많아도 표가 쏠리지 않도록, 5도마다 한 표씩 나눠 갖는다
    vote = np.floor(np.degrees(motion.phi) / 5).astype(int) % 72
    vote = (1 / np.bincount(vote, minlength=72)[vote]).astype(np.float32)
    T = float(vote.sum())
    where, inn, blk, free = [], *(np.zeros(len(p), np.float32) for _ in range(3))
    for t, m in enumerate(masks):
        q = np.round(project(p, motion.phi[t], motion.shift[t], motion.tilt, f, (cx, cy))).astype(np.int32)
        ok = (q[:, 0] >= 0) & (q[:, 0] < m.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < m.shape[0])
        at = np.where(ok, q[:, 1] * m.shape[1] + q[:, 0], -1)
        a = ok & (m.ravel()[at] > 0)
        b = ok & ~a & (blocked[t].ravel()[at] > 0)
        where.append(at)
        inn += a * vote[t]
        blk += b * vote[t]
        free += (ok & ~b) * vote[t]
    out = free - inn
    # 한두 장의 윤곽이 틀려도 깎여 나가지 않게 봐준다. 많이 봐주면 납작한 물체가 두꺼워진다.
    allow = np.maximum(0.07 * free, 1.5) if motion.method == "uniform" else max(1.5, 0.05 * T if motion.method == "look" else 0)
    solid = np.where(free >= 1.5, np.clip(1 - out / (2 * allow), 0, 1), 0)
    if blk.any() or loose is not None:
        # 손이 늘 옆을 가리면 그 자리가 빈 곳인지 알 수 없다. 몸통(어느 장면에서나 물체 안인 곳) 밖은
        # 실제로 물체로 보인 장면이 가려진 장면보다 많을 때만 남긴다.
        core = inn >= 0.85 * T
        if core.sum() > 50:
            r = max(int(math.ceil(cell * f)), 1)
            seen, hid, gone = (np.zeros(len(p), np.float32) for _ in range(3))
            for t, m in enumerate(masks):
                body, at = np.zeros(m.size, np.uint8), where[t]
                c = at[core]
                body[c[c >= 0]] = 255
                body = cv2.morphologyEx(body.reshape(m.shape), cv2.MORPH_CLOSE, np.ones((2 * r + 1,) * 2, np.uint8))
                beyond = (at >= 0) & (body.ravel()[at] == 0)
                a = beyond & (m.ravel()[at] > 0)
                seen += a * vote[t]
                b = beyond & ~a & (blocked[t].ravel()[at] > 0)
                hid += b * vote[t]
                gone += (beyond & ~a & ~b) * vote[t]
            if loose is not None:
                solid = np.where(core, 1.0, np.clip(0.5 + 4 * (seen / np.maximum(seen + gone, 1e-6) - loose), 0, 1) * (seen > 1.5))
            solid = np.where(core | (seen >= (hid if loose is None else 0.5 * hid)), solid, 0)
    solid = solid.reshape(nx, ny, nx)
    solid = flatten_ends(solid, start[1] + np.arange(ny) * cell, motion.tilt)
    if depths is not None:
        front, ct, st = np.zeros(len(p), np.float32), math.cos(motion.tilt), math.sin(motion.tilt)
        for t, d in enumerate(depths):
            c, s = math.cos(motion.phi[t]), math.sin(motion.phi[t])
            z = 1 - (p[:, 1] * st + (-s * p[:, 0] + c * p[:, 2] + motion.shift[t, 1]) * ct)
            at = where[t]
            far = d.ravel()[at]
            use = (at >= 0) & (masks[t].ravel()[at] > 0) & (far > 0)
            front += (use & (z < far - 0.02)) * vote[t]     # 0.02: 거리 잡음 여유(50cm에서 1cm)
        solid = solid * np.clip(1.5 - front / max(1.5, (0.15 if motion.method == "look" else 0.06) * T), 0, 1).reshape(solid.shape)
    return solid, start, cell


def largest(solid):
    from scipy.ndimage import label
    lab, n = label(solid > 0.5)
    if n > 1:
        size = np.bincount(lab.ravel())
        size[0] = 0
        solid = np.where((lab == size.argmax()) | (solid <= 0.5), solid, 0)
    return solid


def to_mesh(solid, start, cell):
    v, q = surface(gaussian_filter(largest(solid), 0.8))
    if len(q) < 20:
        raise ValueError("모양을 만들지 못했습니다. 물체와 배경의 색이 더 다르면 도움이 됩니다.")
    return start + v * cell, triangles(q)


def sample(img, q):
    return np.stack([map_coordinates(img[..., c].astype(np.float32), [q[:, 1], q[:, 0]], order=1, mode="nearest")
                     for c in range(3)], 1)


def fill_unseen(v, color, weight):
    ok = weight > 1e-6
    if not ok.any():
        return np.full((len(v), 3), 170.0)
    if not ok.all():
        _, i = cKDTree(v[ok]).query(v[~ok], k=min(4, int(ok.sum())))
        color[~ok] = color[ok][i].mean(1) if i.ndim > 1 else color[ok][i]
    return color


def unhidden(q, depth, near):
    """다른 면에 가리지 않은 점. q는 화면 위치, depth는 카메라 쪽이 큰 값, near는 같은 면으로 볼 깊이 차이."""
    lo = q.min(0)
    step = max(np.ptp(q, axis=0).max() / 70, 1e-6)          # 점 간격보다 넉넉한 칸으로 나눠 가장 앞 깊이를 구한다
    i = ((q - lo) / step).astype(int)
    w, h = i.max(0) + 1
    front = np.full(w * h, -np.inf)
    np.maximum.at(front, i[:, 1] * w + i[:, 0], depth)
    return depth > front[i[:, 1] * w + i[:, 0]] - near


def paint(v, n, frames, masks, blocked, motion):
    """겉면의 점마다 가장 정면으로 본 장면들의 색(BGR)을 섞는다."""
    acc, wt = np.zeros((len(v), 3)), np.zeros(len(v))
    ct, st = math.cos(motion.tilt), math.sin(motion.tilt)
    near = 0.08 * np.ptp(v[:, 1])
    for t, img in enumerate(frames):
        c, s = math.cos(motion.phi[t]), math.sin(motion.phi[t])
        face = n[:, 1] * st + (-s * n[:, 0] + c * n[:, 2]) * ct
        q = project(v, motion.phi[t], motion.shift[t], motion.tilt, motion.focal, motion.center)
        i = np.round(q).astype(int)
        ok = (face > 0.1) & (i[:, 0] >= 0) & (i[:, 0] < img.shape[1]) & (i[:, 1] >= 0) & (i[:, 1] < img.shape[0])
        clean = cv2.erode(cv2.bitwise_and(masks[t], 255 - blocked[t]), np.ones((3, 3), np.uint8))
        ok[ok] &= clean[i[ok, 1], i[ok, 0]] > 0
        if ok.any():
            toward = v[ok, 1] * st + (-s * v[ok, 0] + c * v[ok, 2]) * ct
            ok[ok] &= unhidden(q[ok], toward, near)
        w = face[ok] ** 8        # 정면일수록 크게 쳐서 글자가 번지지 않게 한다
        acc[ok] += sample(img, q[ok]) * w[:, None]
        wt[ok] += w
    return fill_unseen(v, acc / np.maximum(wt, 1e-12)[:, None], wt)


# ---- 6면 ----
FACES = ["앞", "오른쪽", "뒤", "왼쪽", "위", "아래"]
# 면마다 사진의 오른쪽과 위쪽이 가리키는 물체 방향, 보는 쪽 방향
AXES = {"앞": ((1, 0, 0), (0, 1, 0), (0, 0, 1)), "뒤": ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
        "오른쪽": ((0, 0, -1), (0, 1, 0), (1, 0, 0)), "왼쪽": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
        "위": ((1, 0, 0), (0, 0, -1), (0, 1, 0)), "아래": ((1, 0, 0), (0, 0, 1), (0, -1, 0))}


def bounds(m):
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        raise ValueError("물체를 찾지 못한 면이 있습니다.")
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def norm_mask(m, size=256):
    x0, y0, x1, y1 = bounds(m)
    return cv2.resize(m[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA) > 127


def fill_hidden(m, blocked):
    """손가락에 가려 윤곽이 움푹 파인 곳을 메운다. 볼록 껍질 안이면서 손이 가린 곳만 물체로 본다."""
    pts = cv2.findNonZero(m)
    hull = np.zeros_like(m)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 255)
    return cv2.bitwise_or(m, cv2.bitwise_and(hull, blocked))


def thick(m, axis):
    """몸통(손잡이를 뺀 두꺼운 부분)의 가운데가 전체 폭의 어디인지(0~1)."""
    n = m.sum(axis)
    k = np.nonzero(n > 0.6 * n.max())[0]
    return (k[0] + k[-1]) / 2 / (len(n) - 1)


def body_only(m, tall):
    """손잡이처럼 가는 부분을 뗀 윤곽. m은 256x256으로 늘인 것이고 tall은 실제 높이/폭."""
    k = 0.42 * 256 * min(1, tall)
    e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(k) | 1, int(k / tall) | 1))
    big = cv2.copyMakeBorder(np.uint8(m), 128, 128, 128, 128, cv2.BORDER_CONSTANT)
    out = cv2.morphologyEx(big, cv2.MORPH_OPEN, e)[128:-128, 128:-128] > 0
    return out if out.sum() > 0.4 * m.sum() else m


def turn_top(images, masks, bare, name, wide, cx, cz):
    """윗면, 아랫면 사진을 옆면들과 맞는 방향으로 돌린다. 손잡이를 어느 쪽으로 두고 찍어도 되게 한다.

    wide: 폭/깊이, cx, cz: 몸통 가운데의 폭 방향, 깊이(뒤 -> 앞) 방향 위치.
    """
    best = None
    for k in range(4):
        m = norm_mask(np.ascontiguousarray(np.rot90(masks[name], k)))
        x0, y0, x1, y1 = bounds(np.ascontiguousarray(np.rot90(masks[name], k)))
        z = thick(m, 1)
        miss = abs(math.log((x1 - x0) / (y1 - y0) / wide)) + 2 * abs(thick(m, 0) - cx) + 2 * abs((z if name == "위" else 1 - z) - cz)
        if best is None or miss < best[0] - 0.08:       # 비슷하면 찍은 그대로 둔다
            best = miss, k
    for d in (images, masks, *([bare] if bare is not None else [])):
        d[name] = np.ascontiguousarray(np.rot90(d[name], best[1]))
    return best[0]


def six_faces(images, masks, bare=None):
    """6면 사진에서 모양을 만든다. bare는 색을 가져와도 되는(손이 없는) 부분. 면마다 거리가 달라도 되도록 맞닿는 길이로 배율을 맞춘다."""
    images, masks, bare = dict(images), dict(masks), None if bare is None else dict(bare)
    side = {k: norm_mask(masks[k]) for k in FACES[:4]}
    cx = (thick(side["앞"], 0) + 1 - thick(side["뒤"], 0)) / 2
    cz = (1 - thick(side["오른쪽"], 0) + thick(side["왼쪽"], 0)) / 2
    size = {k: bounds(masks[k]) for k in FACES[:4]}
    size = {k: (b[2] - b[0]) / (b[3] - b[1]) for k, b in size.items()}
    wide = math.sqrt(size["앞"] * size["뒤"] / (size["오른쪽"] * size["왼쪽"]))
    miss = {name: turn_top(images, masks, bare, name, wide, cx, cz) for name in ("위", "아래")}
    wh = {k: (b[2] - b[0], b[3] - b[1]) for k, b in ((k, bounds(m)) for k, m in masks.items())}
    ratio = lambda a, b: math.exp(np.mean([math.log(wh[k][0] / wh[k][1]) for k in (a, b)]))
    H = 1.0
    W, D = ratio("앞", "뒤") * H, ratio("오른쪽", "왼쪽") * H
    M = {k: norm_mask(m) for k, m in masks.items()}
    front = M["앞"] | M["뒤"][:, ::-1]      # 마주 보는 면은 좌우가 뒤집힌 같은 윤곽이라 손에 가린 곳을 서로 메운다
    side = M["오른쪽"] | M["왼쪽"][:, ::-1]
    a, b = M["위"], M["아래"][::-1]
    # 손잡이가 손에 가린 쪽이 있으면 합칠 때 뭉개지므로 옆면과 더 잘 맞는 하나만 쓴다
    good = "위" if miss["위"] <= miss["아래"] else "아래"
    alike = (a & b).sum() / (a | b).sum() > 0.88 and abs(miss["위"] - miss["아래"]) < 0.15
    top = a | b if alike else a if good == "위" else b
    fix = math.sqrt((ratio("위", "아래") if alike else wh[good][0] / wh[good][1]) / (W / D))     # 폭:깊이는 윗면에서도 보인다. 어긋나면 나눠 맞춘다
    W, D = W * fix ** 0.5, D / fix ** 0.5
    dims = np.array([W, H, D])
    cell = dims.max() / 90
    n = np.ceil(dims / cell).astype(int) + 1
    u = [np.linspace(0, 1, k) for k in n]
    pick = lambda t: np.clip((t * 256).astype(int), 0, 255)
    F = front[pick(1 - u[1])][:, pick(u[0])]           # [y, x]
    S = side[pick(1 - u[1])][:, pick(1 - u[2])]        # [y, z]
    T = top[pick(u[2])][:, pick(u[0])]             # [z, x], 사진 아래쪽이 앞(+z)
    solid = F.T[:, :, None] & S[None] & T.T[:, None, :]
    core = body_only(top, dims[2] / dims[0])
    x0, z0, x1, z1 = bounds(np.uint8(core))
    yy, xx = np.mgrid[0:256, 0:256]
    disc = ((xx - (x0 + x1 - 1) / 2) / ((x1 - x0) / 2)) ** 2 + ((yy - (z0 + z1 - 1) / 2) / ((z1 - z0) / 2)) ** 2 <= 1
    if (core & disc).sum() / (core | disc).sum() > 0.9:
        # (몸통과 조금 겹쳐야 손잡이가 떨어지지 않는다)
        # 위에서 본 몸통이 둥글면 높이마다 폭에 맞춘 타원을 쌓고, 손잡이만 윤곽으로 붙인다. 세 윤곽만 겹치면 각지게 나온다.
        grip = np.uint8(top & ~cv2.dilate(np.uint8(core), np.ones((9, 9), np.uint8)).astype(bool))
        grip = cv2.dilate(cv2.morphologyEx(grip, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), np.ones((45, 45), np.uint8)) > 0
        grip = T & grip[pick(u[2])][:, pick(u[0])]
        solid = solid & grip.T[:, None, :]
        fb = body_only(front, dims[1] / dims[0])[pick(1 - u[1])][:, pick(u[0])]
        sb = body_only(side, dims[1] / dims[2])[pick(1 - u[1])][:, pick(1 - u[2])]
        X, Z = np.meshgrid(u[0], u[2], indexing="ij")
        for j in range(n[1]):
            a, b = np.nonzero(fb[j])[0], np.nonzero(sb[j])[0]
            if len(a) and len(b):
                ca, cb = (u[0][a[0]] + u[0][a[-1]]) / 2, (u[2][b[0]] + u[2][b[-1]]) / 2
                ra, rb = (len(a) + 1) / 2 / n[0], (len(b) + 1) / 2 / n[2]
                solid[:, j] |= ((X - ca) / ra) ** 2 + ((Z - cb) / rb) ** 2 <= 1.05
    solid = solid.astype(float)
    v, tris = to_mesh(solid, -dims / 2, cell)
    nrm = normals(v, tris)
    acc, wt = np.zeros((len(v), 3)), np.zeros(len(v))
    for k, img in images.items():
        right, up, out = (np.array(a, float) for a in AXES[k])
        x0, y0, x1, y1 = bounds(masks[k])
        a, b = v @ right / (dims @ np.abs(right)) + 0.5, 0.5 - v @ up / (dims @ np.abs(up))
        q = np.column_stack([x0 + a * (x1 - x0 - 1), y0 + b * (y1 - y0 - 1)])
        i = np.round(q).astype(int)
        face = nrm @ out
        ok = (face > 0.15) & (i[:, 0] >= 0) & (i[:, 0] < img.shape[1]) & (i[:, 1] >= 0) & (i[:, 1] < img.shape[0])
        inner = cv2.erode(masks[k] if bare is None else bare[k], np.ones((5, 5), np.uint8))
        ok[ok] &= inner[i[ok, 1], i[ok, 0]] > 0
        if ok.any():
            ok[ok] &= unhidden(q[ok], v[ok] @ out, 0.06)
        w = face[ok] ** 4
        acc[ok] += sample(img, q[ok]) * w[:, None]
        wt[ok] += w
    return v, tris, fill_unseen(v, acc / np.maximum(wt, 1e-12)[:, None], wt)


# ---- 저장 ----
def save_obj(path, v, tris, bgr):
    """점마다 색이 있는 OBJ. Blender도 점 색을 읽는다."""
    rgb = np.clip(bgr[:, ::-1] / 255, 0, 1)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# HandDesk scan\n")
        f.writelines("v %.5f %.5f %.5f %.3f %.3f %.3f\n" % tuple(r) for r in np.column_stack([v, rgb]))
        f.writelines("f %d %d %d\n" % tuple(r) for r in tris + 1)


def drawing(v, tris, height_mm=None, source="실제 높이를 넣은 치수"):
    """정면, 측면, 윗면을 치수와 함께 그린 2D 도면(BGR). 높이를 모르면 높이를 100으로 본 비율."""
    lo, hi = v.min(0), v.max(0)
    size = hi - lo
    k = (height_mm or 100) / size[1]
    unit = "mm" if height_mm else ""
    px = 300 / size.max()
    img = np.full((800, 900, 3), (92, 58, 22), np.uint8)
    for i in range(0, 900, 25):
        cv2.line(img, (i, 0), (i, 799), (104, 70, 32), 1)
        if i < 800:
            cv2.line(img, (0, i), (899, i), (104, 70, 32), 1)
    mid = (lo + hi) / 2
    white, soft = (245, 240, 235), (200, 170, 130)
    views = [("정면", v[:, 0] - mid[0], v[:, 1] - mid[1], (240, 220), size[0], size[1], "폭", "높이"),
             ("오른쪽 면", mid[2] - v[:, 2], v[:, 1] - mid[1], (660, 220), size[2], size[1], "깊이", "높이"),
             ("윗면", v[:, 0] - mid[0], mid[2] - v[:, 2], (240, 600), size[0], size[2], "폭", "깊이")]
    for name, a, b, (cx, cy), w, h, wn, hn in views:
        shadow = np.zeros(img.shape[:2], np.uint8)
        p = np.round(np.column_stack([cx + a * px, cy - b * px])).astype(np.int32)
        for t in p[tris]:
            cv2.fillConvexPoly(shadow, t, 255)
        lines, _ = cv2.findContours(shadow, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, lines, -1, white, 2, cv2.LINE_AA)
        hw, hh = int(w * px / 2), int(h * px / 2)
        for y in range(cy - hh - 12, cy + hh + 12, 14):     # 중심선
            cv2.line(img, (cx, y), (cx, y + 7), soft, 1)
        cv2.arrowedLine(img, (cx, cy + hh + 18), (cx - hw, cy + hh + 18), soft, 1, cv2.LINE_AA, tipLength=0.05)
        cv2.arrowedLine(img, (cx, cy + hh + 18), (cx + hw, cy + hh + 18), soft, 1, cv2.LINE_AA, tipLength=0.05)
        cv2.arrowedLine(img, (cx - hw - 18, cy), (cx - hw - 18, cy - hh), soft, 1, cv2.LINE_AA, tipLength=0.05)
        cv2.arrowedLine(img, (cx - hw - 18, cy), (cx - hw - 18, cy + hh), soft, 1, cv2.LINE_AA, tipLength=0.05)
        text(img, f"{wn} {w * k:.0f}{unit}", (cx, cy + hh + 34), 17, white, True)
        text(img, f"{h * k:.0f}{unit}", (max(cx - hw - 48, 26), cy), 17, white, True)
        text(img, name, (cx, cy - hh - 26), 20, white, True)
    note = ["2D 도면", f"폭 {size[0] * k:.0f}  높이 {size[1] * k:.0f}  깊이 {size[2] * k:.0f} {unit}".strip(),
            source if height_mm else "실제 크기가 아니라", "" if height_mm else "높이를 100으로 본 비율"]
    for i, s in enumerate(note):
        if s:
            text(img, s, (660, 540 + i * 34), 24 if i == 0 else 19, white, True)
    return img
