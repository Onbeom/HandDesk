"""고정된 바닥 위에서 손으로 돌린 물체의 회전 각도 추정 (마커 없음).

카메라와 바닥이 고정이므로 물체는 수직축으로 돌고 바닥 위에서 조금 미끄러질 뿐이다.
표면 무늬를 추적해 원통으로 어림한 각도에서 시작하고, 한 바퀴 돌아온 장면을 찾아 누적 오차를 없앤 뒤
각도, 미끄러짐, 카메라 기울기, 무늬의 3D 위치를 한꺼번에 맞춘다(묶음 조정).

좌표: x 오른쪽, y 위, z 카메라 쪽. 길이 단위는 카메라에서 물체까지의 거리.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix


@dataclass
class Motion:
    phi: np.ndarray       # 장면별 회전(라디안)
    shift: np.ndarray     # 장면별 바닥 위 위치 (T, 2): x, z
    tilt: float           # 카메라가 내려다보는 각도(라디안)
    focal: float
    center: tuple
    error: float          # 무늬 위치 오차의 중앙값(픽셀)
    method: str           # "tracked" | "uniform"
    closed: bool          # 한 바퀴를 확인했는지


def project(p, phi, shift, tilt, focal, center):
    """물체 좌표 p (..., 3)를 화면 픽셀로. phi와 shift는 p와 함께 펼쳐지는 모양이어야 한다."""
    c, s = np.cos(phi), np.sin(phi)
    x = c * p[..., 0] + s * p[..., 2] + shift[..., 0]
    z = -s * p[..., 0] + c * p[..., 2] + shift[..., 1]
    y = p[..., 1]
    ct, st = math.cos(tilt), math.sin(tilt)
    depth = 1 - (y * st + z * ct)
    return np.stack([center[0] + focal * x / depth, center[1] - focal * (y * ct - z * st) / depth], -1)


def track(grays, masks, blocked, limit=350):
    """무늬 추적. (장면, 무늬 번호, x, y) 배열을 준다."""
    lk = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    rows, pts, ids, nxt = [], np.zeros((0, 2), np.float32), np.zeros(0, int), 0
    for t, g in enumerate(grays):
        inside = cv2.erode(cv2.bitwise_and(masks[t], 255 - blocked[t]), np.ones((7, 7), np.uint8))
        if t and len(pts):
            new, ok, _ = cv2.calcOpticalFlowPyrLK(grays[t - 1], g, pts[:, None], None, **lk)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(g, grays[t - 1], new, None, **lk)
            new = new[:, 0]
            good = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm(back[:, 0] - pts, axis=1) < 0.7)
            q = np.round(new).astype(int)
            good &= (q[:, 0] >= 0) & (q[:, 0] < g.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < g.shape[0])
            good[good] &= inside[q[good, 1], q[good, 0]] > 0
            pts, ids = new[good], ids[good]
        if len(pts) < limit * 0.8:
            free = inside.copy()
            for x, y in pts:
                cv2.circle(free, (int(x), int(y)), 7, 0, -1)
            add = cv2.goodFeaturesToTrack(g, limit - len(pts), 0.01, 7, mask=free)
            if add is not None:
                pts = np.concatenate([pts, add[:, 0].astype(np.float32)])
                ids = np.concatenate([ids, np.arange(nxt, nxt + len(add))])
                nxt += len(add)
        rows.append(np.column_stack([np.full(len(pts), t), ids, pts]))
    return np.concatenate(rows) if rows else np.zeros((0, 4))


def outline_center(masks, blocked):
    """물체의 화면 중심 x와 반폭. 손에 가린 장면은 가까운 깨끗한 장면에서 잇는다."""
    T = len(masks)
    c, r, w = np.zeros(T), np.zeros(T), np.zeros(T)
    for t in range(T):
        cols = np.nonzero((masks[t] > 0).sum(0) > 2)[0]
        if len(cols) < 4:
            continue
        c[t], r[t] = (cols[0] + cols[-1]) / 2, (cols[-1] - cols[0] + 1) / 2
        near = cv2.dilate(masks[t], np.ones((9, 9), np.uint8))
        w[t] = 1.0 if not cv2.bitwise_and(near, blocked[t]).any() else 0.0
    use = w > 0 if (w > 0).sum() >= 2 else r > 0
    if not use.any():
        raise ValueError("물체를 찾지 못했습니다.")
    k = np.arange(T)
    return np.interp(k, k[use], c[use]), np.interp(k, k[use], r[use])


def rough_angles(obs, cx, radius):
    """물체를 원통으로 보고 무늬의 좌우 이동에서 어림한 누적 각도와 장면쌍별 무늬 수."""
    T = len(cx)
    step, count = np.zeros(T), np.zeros(T, int)
    split = [obs[obs[:, 0] == t] for t in range(T)]
    for t in range(1, T):
        a, b = split[t - 1], split[t]
        _, i, j = np.intersect1d(a[:, 1], b[:, 1], return_indices=True)
        if len(i) < 6:
            step[t] = np.nan
            continue
        s1, s2 = (a[i, 2] - cx[t - 1]) / radius[t - 1], (b[j, 2] - cx[t]) / radius[t]
        ok = (np.abs(s1) < 0.75) & (np.abs(s2) < 0.75)
        count[t] = ok.sum()
        step[t] = np.median(np.arcsin(s2[ok]) - np.arcsin(s1[ok])) if ok.sum() >= 5 else np.nan
    bad = np.isnan(step)
    if (~bad[1:]).any():        # 손이 완전히 가린 순간은 앞뒤 속도로 잇는다
        k = np.arange(T)
        step[bad] = np.interp(k[bad], k[~bad], step[~bad])
    step[0] = 0
    return np.cumsum(step), count, bad


def find_loop(grays, masks, blocked, phi, radius):
    """처음 모습으로 돌아온 장면 쌍 (a, b, a의 무늬, b의 무늬). 없으면 None."""
    way = 1 if phi[-1] >= phi[0] else -1
    turn = way * (phi - phi[0])
    sift = cv2.SIFT_create(500)
    cache = {}

    def feat(t):
        if t not in cache:
            cache[t] = sift.detectAndCompute(grays[t], cv2.bitwise_and(masks[t], 255 - blocked[t]))
        return cache[t]

    start = [t for t in np.nonzero(turn < math.radians(40))[0]][::3][:6]
    best = None
    for a in start:
        ka, da = feat(a)
        if da is None or len(ka) < 12:
            continue
        for b in np.nonzero(turn > turn[a] + math.radians(200))[0]:
            kb, db = feat(int(b))
            if db is None or len(kb) < 12:
                continue
            m = [x[0] for x in cv2.BFMatcher().knnMatch(da, db, k=2)
                 if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
            if len(m) < 10:
                continue
            p = np.array([ka[x.queryIdx].pt for x in m])
            q = np.array([kb[x.trainIdx].pt for x in m])
            d = q - p
            d = d - np.median(d, 0)
            ok = np.linalg.norm(d, axis=1) < 0.12 * radius[a]
            # 같은 각도에 가까울수록 많은 무늬가 거의 그대로 겹친다
            score = ok.sum() * math.exp(-np.median(np.linalg.norm(d[ok], axis=1)) / (0.05 * radius[a])) if ok.sum() >= 10 else 0
            if score > 0 and (best is None or score > best[0]):
                best = score, int(a), int(b), p[ok], q[ok]
    return None if best is None or best[0] < 8 else best[1:]


def refine(obs, loop, phi, cx, radius, focal, center, tilt=0.25, rounds=2):
    """묶음 조정. obs는 고른 장면만 0부터 번호를 다시 붙인 것."""
    T = len(phi)
    if loop is not None:        # 한 바퀴 떨어진 두 장면에서 같은 무늬
        a, b, p, q = loop
        new = obs[:, 1].max() + 1 + np.arange(len(p))
        obs = np.concatenate([obs, np.column_stack([np.full(len(p), a), new, p]),
                              np.column_stack([np.full(len(q), b), new, q])])
    ids, k, n = np.unique(obs[:, 1], return_inverse=True, return_counts=True)
    first_loop = len(ids) - (len(loop[2]) if loop is not None else 0)
    order = np.argsort(-n[:first_loop])
    keep = np.zeros(len(ids), bool)
    keep[order[:700]] = True
    keep &= n >= 4
    keep[first_loop:] = True
    use = keep[k]
    obs = obs[use]
    _, k = np.unique(obs[:, 1], return_inverse=True)
    N, t = k.max() + 1, obs[:, 0].astype(int)
    if N < 12:
        raise ValueError("추적한 무늬가 부족합니다.")
    first = np.unique(k, return_index=True)[1]
    ft, fx, fy = t[first], obs[first, 2], obs[first, 3]
    R = radius[ft] / focal
    th = np.arcsin(np.clip((fx - cx[ft]) / radius[ft], -0.95, 0.95))
    zr = R * np.cos(th)
    yr = (-(fy - center[1]) / focal + zr * math.sin(tilt)) / math.cos(tilt)
    X = np.column_stack([R * np.sin(th - phi[ft]), yr, R * np.cos(th - phi[ft])])
    ax = (cx - center[0]) / focal
    base = np.concatenate([[tilt], phi, ax, np.zeros(T), X.ravel()])
    P0 = 1 + 3 * T
    size = float(np.median(radius)) / focal
    M = len(obs)
    row = np.arange(M)
    cols = np.stack([np.zeros(M, int), 1 + t, 1 + T + t, 1 + 2 * T + t, P0 + 3 * k, P0 + 3 * k + 1, P0 + 3 * k + 2], 1)
    er = np.concatenate([np.repeat(row, 7), np.repeat(row + M, 7), 2 * M + np.arange(2 * T + 2)])
    ec = np.concatenate([cols.ravel(), cols.ravel(), np.arange(1 + T, 1 + 3 * T), [0, 1]])
    pattern = coo_matrix((np.ones(len(er)), (er, ec)), (2 * M + 2 * T + 2, len(base))).tocsr()
    weight = np.ones(M)

    def residual(v):
        X = v[P0:].reshape(-1, 3)
        sh = np.column_stack([v[1 + T:1 + 2 * T], v[1 + 2 * T:P0]])
        e = (project(X[k], v[1 + t], sh[t], v[0], focal, center) - obs[:, 2:4]) * weight[:, None]
        # 약한 사전 지식: 물체는 크게 미끄러지지 않고, 카메라는 조금 내려다본다
        return np.concatenate([e[:, 0], e[:, 1], (v[1 + T:1 + 2 * T] - ax) / size * 1.0,
                               v[1 + 2 * T:P0] / size * 2.0, [(v[0] - 0.25) / 0.3, (v[1] - phi[0]) * 1e3]])

    scale = np.concatenate([[0.1], np.full(T, 0.1), np.full(2 * T, 0.1 * size), np.full(3 * N, 0.2 * size)])
    low, high = np.full(len(base), -np.inf), np.full(len(base), np.inf)
    low[0], high[0] = -0.1, 1.3
    v = base
    for _ in range(rounds):
        v = least_squares(residual, v, jac_sparsity=pattern, x_scale=scale, loss="soft_l1", f_scale=1.0,
                          bounds=(low, high), max_nfev=40, tr_solver="lsmr").x
        weight[:] = 1
        e = np.linalg.norm(residual(v)[:2 * M].reshape(2, M), axis=0)
        weight[:] = e < max(3.0, 4 * np.median(e))      # 잘못 추적한 무늬는 뺀다
    sh = np.column_stack([v[1 + T:1 + 2 * T], v[1 + 2 * T:P0]])
    # 남은 무늬가 적거나 오차가 큰 장면은 각도를 믿을 수 없다
    count = np.bincount(t, weight, T)
    worst = np.array([np.median(e[t == i]) if (t == i).any() else np.inf for i in range(T)])
    trust = (count >= 8) & (worst < max(2.0, 4 * np.median(e)))
    return v[1:1 + T], sh, float(v[0]), float(np.median(e)), trust & steady(v[1:1 + T], phi)


def steady(phi, guess):
    """어림한 각도와의 차이가 앞뒤 장면과 동떨어진 장면을 찾아낸다."""
    d = phi - guess
    k = np.arange(len(d))
    around = np.array([np.median(d[max(i - 4, 0):i + 5]) for i in k])
    return np.abs(d - around) < math.radians(12)


def choose(phi, blocked_amount, sharp, step=math.radians(2.5)):
    """각도마다 손이 덜 가리고 선명한 장면 하나씩."""
    bins, out = np.floor((phi - phi.min()) / step).astype(int), []
    for b in np.unique(bins):
        i = np.nonzero(bins == b)[0]
        score = sharp[i] / max(sharp.max(), 1e-9) - 3 * blocked_amount[i]
        out.append(int(i[np.argmax(score)]))
    return np.array(sorted(out))


def estimate(grays, masks, blocked, focal):
    """(고른 장면 번호, Motion)."""
    T = len(grays)
    center = (grays[0].shape[1] / 2, grays[0].shape[0] / 2)
    cx, radius = outline_center(masks, blocked)
    obs = track(grays, masks, blocked)
    phi, count, bad = rough_angles(obs, cx, radius)
    amount = np.array([np.count_nonzero(cv2.bitwise_and(cv2.dilate(m, np.ones((9, 9), np.uint8)), b)) / max(np.count_nonzero(m), 1)
                       for m, b in zip(masks, blocked)])
    sharp = np.array([cv2.Laplacian(g, cv2.CV_32F)[m > 0].var() if m.any() else 0 for g, m in zip(grays, masks)])
    enough = bad[1:].mean() < 0.4 and np.median(count[1:]) >= 8 and np.ptp(phi) > math.radians(60)
    loop = find_loop(grays, masks, blocked, phi, radius) if enough else None
    if loop is not None:
        a, b = loop[0], loop[1]
        phi = phi * (2 * math.pi / abs(phi[b] - phi[a]))
    if enough:
        pick = choose(phi, amount, sharp)
        if loop is not None:
            pick = np.unique(np.concatenate([pick, loop[:2]]))
        index = np.full(T, -1)
        index[pick] = np.arange(len(pick))
        sub = obs[index[obs[:, 0].astype(int)] >= 0].copy()
        sub[:, 0] = index[sub[:, 0].astype(int)]
        lp = None if loop is None else (index[loop[0]], index[loop[1]], loop[2], loop[3])
        try:
            p, sh, tilt, err, trust = refine(sub, lp, phi[pick], cx[pick], radius[pick], focal, center)
            if err < 3 and trust.sum() >= 8:
                return pick[trust], Motion(p[trust], sh[trust], tilt, focal, center, err, "tracked", loop is not None)
        except ValueError:
            pass
    # 무늬가 없는 물체: 일정한 속도로 한 바퀴 돌렸다고 본다. 둥근 물체는 각도가 틀려도 모양이 같다.
    pick = choose(np.linspace(0, 2 * math.pi, T, endpoint=False), amount, sharp)
    sh = np.column_stack([(cx[pick] - center[0]) / focal, np.zeros(len(pick))])
    return pick, Motion(2 * math.pi * pick / T, sh, 0.25, focal, center, float("nan"), "uniform", False)
