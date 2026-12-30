"""실시간 3D 창. 추적한 사람을 나무 관절 인형으로 그린다.

추적을 늦추지 않도록 다른 프로세스에서 그린다. 좌표는 미터이고 카메라가 원점,
x는 화면 오른쪽(카메라를 보는 사람의 왼쪽), y는 위, z는 카메라 쪽이다.
"""
import math
import multiprocessing as mp
import queue
import re
import subprocess

import cv2
import numpy as np

from .body import VISIBLE
from .filters import OneEuro
from .places import WIN
from .tracker import BONES

WINDOW = "HandDesk 3D"
FLIP = np.array([1, -1, -1.0])           # MediaPipe(y 아래, z 앞쪽이 음수) -> 이 창
FOV_X = math.radians(66)
WOODS = [(120, 175, 222), (190, 170, 120), (130, 190, 140), (150, 140, 215), (90, 190, 215), (200, 150, 180)]   # BGR


# ---- 추적 결과를 공간에 놓기 (추적 프로세스에서 실행) ----

def locate(points, world, weight, size, fov, mirrored):
    """3D 점들이 화면 위치에 맞게 보이는 중심 위치. 못 구하면 None."""
    w, h = size
    f = w / 2 / math.tan(fov / 2)
    u, v = points[:, 0] - w / 2, h / 2 - points[:, 1]
    if mirrored:
        u = -u
    o, z = np.ones(len(u)), np.zeros(len(u))
    a = np.concatenate([np.stack([f * o, z, -u], 1), np.stack([z, f * o, -v], 1)])
    b = np.concatenate([-u * world[:, 2] - f * world[:, 0], -v * world[:, 2] - f * world[:, 1]])
    wt = np.sqrt(np.tile(weight, 2))
    t = np.linalg.lstsq(a * wt[:, None], b * wt, rcond=None)[0]
    return np.array([t[0], t[1], -t[2]]) if 0.1 < t[2] < 20 else None


def measured(depth, points, size, mirrored):
    """화면 점들 둘레에서 잰 거리의 중앙값(미터). 못 재면 None."""
    H, W = depth.shape
    x = points[:, 0] / size[0] * W
    x = (W - 1 - x if mirrored else x).astype(int)
    y = (points[:, 1] / size[1] * H).astype(int)
    got = [depth[max(b - 4, 0):b + 5:2, max(a - 4, 0):a + 5:2].ravel() for a, b in zip(x, y) if 0 <= a < W and 0 <= b < H]
    z = np.concatenate(got) if got else np.zeros(0)
    z = z[z > 0.15]
    return float(np.median(z)) if len(z) >= 10 else None


ARM_CHAINS = ((11, 13, 15, 17, 19, 21), (12, 14, 16, 18, 20, 22))


def arms_by_depth(world, points, visible, depth, size, fov, mirrored, memory=None, dt=1.0):
    """깊이 카메라로 잰 위치로 어깨와 팔의 방향을 바로잡는다. 길이가 맞지 않으면(가려짐) 원래 값을 둔다.

    memory(dict)를 주면 바로잡은 양을 기억해 서서히 바꾼다. 거리가 잡혔다 안 잡혔다 해도 팔이 튀지 않는다.
    """
    memory = {} if memory is None else memory
    H, W = depth.shape
    f = size[0] / 2 / math.tan(fov / 2)

    def spot(j):
        if not visible[j]:
            return None
        x, y = points[j, 0] / size[0] * W, points[j, 1] / size[1] * H
        a, b = int(W - 1 - x if mirrored else x), int(y)
        if not (0 <= a < W and 0 <= b < H):
            return None
        z = depth[max(b - 3, 0):b + 4, max(a - 3, 0):a + 4]
        z = z[z > 0.15]
        if len(z) < 8:
            return None
        z = float(np.percentile(z, 30))
        u = points[j, 0] - size[0] / 2
        return np.array([(-u if mirrored else u) * z / f, (size[1] / 2 - points[j, 1]) * z / f, -z])

    seen, out = {j: spot(j) for j in range(11, 17)}, world.copy()

    def fixed(a, b):
        """a에서 b로 가는 뼈를 잰 방향으로 돌린 것."""
        bone = world[b] - world[a]
        long = max(np.linalg.norm(bone), 1e-6)
        way, want, wait = bone / long, np.zeros(3), 0.5
        if seen[a] is not None and seen[b] is not None:
            got = seen[b] - seen[a]
            if 0.7 * long < np.linalg.norm(got) < 1.4 * long:
                want, wait = 0.8 * (got / np.linalg.norm(got) - way), 0.12
        old = memory.get((a, b))
        fix = memory[a, b] = want if old is None else old + min(dt / wait, 1.0) * (want - old)
        way = way + fix
        return way / max(np.linalg.norm(way), 1e-6) * long

    middle, half = (world[11] + world[12]) / 2, fixed(12, 11) / 2
    for start, (s, e, w, *rest) in zip((middle + half, middle - half), ARM_CHAINS):
        out[s] = start
        out[e] = out[s] + fixed(s, e)
        out[w] = out[e] + fixed(e, w)
        for j in rest:
            out[j] = world[j] + out[w] - world[w]
    return out


class Placer:
    """떨림을 줄이면서 사람과 손을 3D 공간에 놓는다."""

    def __init__(self, size, fov=FOV_X, mirrored=True):
        self.size, self.fov, self.mirrored = size, fov, mirrored
        self._filters, self._people, self._grips = {}, {}, {}
        self._fixes = {}                    # 사람 번호 -> (깊이로 바로잡은 양, 시각)

    def _smooth(self, key, x, t, cutoff=1.5, beta=4.0):
        f = self._filters.get(key)
        if f is None or t - f[1] > 0.6:
            f = self._filters[key] = [OneEuro(cutoff, beta), t]
        f[1] = t
        return f[0](x, t)

    def _root(self, key, points, world, weight, t, depth, front):
        at = locate(points, world, weight, self.size, self.fov, self.mirrored)
        if at is None:
            return None
        if depth is not None:
            far = measured(depth, points[front], self.size, self.mirrored)
            if far is not None:             # 잰 거리로 바꾸되 화면에서 보이는 방향은 그대로 둔다
                far = far - float(np.mean(-world[front, 2]))
                if far > 0.1:
                    at = at * (far / -at[2])
        return self._smooth(key, at[None], t, 0.8, 1.5)[0]

    def __call__(self, bodies, hands, t, depth=None, kept=()):
        """kept: 지금 안 보이지만 마지막 자세로 남겨 둘 사람 번호. 결과의 old가 True다."""
        people, free = [], []
        shown = [h for h in hands if h.visible]
        for b in bodies:
            if not b.visible:
                continue
            world, vis = b.raw.world * FLIP, b.raw.visibility
            use = vis >= VISIBLE
            if use.sum() < 6:
                continue
            front = np.array([j for j in (11, 12, 23, 24) if use[j]] or [0])
            raw = b.raw.points[:, :2]
            root = self._root(("root", b.id), raw[use], world[use], vis[use], t, depth,
                              np.nonzero(np.isin(np.nonzero(use)[0], front))[0])
            if root is None:
                continue
            if depth is not None:
                memory, last = self._fixes.get(b.id, ({}, t))
                world = arms_by_depth(world, raw, use, depth, self.size, self.fov, self.mirrored, memory, t - last)
                self._fixes[b.id] = memory, t
            joints = self._smooth(("body", b.id), world, t) + root
            mine = {}
            for h in shown:
                if h.raw.person == b.id:
                    wrist = joints[15 if h.side == "Left" else 16]
                    p = self._smooth(("hand", b.id, h.side), h.raw.world * FLIP, t)
                    mine[h.side] = (p - p[0] + wrist).astype(np.float32)
                    self._grips[b.id, h.side] = p - p[0]
            found = sorted(mine)
            for side, wrist in (("Left", 15), ("Right", 16)):       # 놓친 손은 마지막 모양 그대로 손목에 둔다
                if side not in mine and (b.id, side) in self._grips:
                    mine[side] = (self._grips[b.id, side] + joints[wrist]).astype(np.float32)
            people.append(dict(id=b.id, joints=joints.astype(np.float32), seen=vis >= VISIBLE, vis=vis.astype(np.float32),
                               hands=mine, fresh=found, old=False))
            self._people[b.id] = people[-1]
        here = {p["id"] for p in people}
        people += [dict(self._people[i], old=True, fresh=[]) for i in kept if i in self._people and i not in here]
        alive = here | set(kept)
        self._people = {i: p for i, p in self._people.items() if i in alive}
        self._grips = {k: g for k, g in self._grips.items() if k[0] in alive}
        self._fixes = {i: f for i, f in self._fixes.items() if i in alive}
        for h in shown:
            if any(h.raw.person == p["id"] for p in people):
                continue
            p = h.raw.world * FLIP
            root = self._root(("root", -h.id), h.raw.points[:, :2], p, np.ones(21), t, depth, np.array([0, 5, 9, 13, 17]))
            if root is not None:
                free.append((self._smooth(("hand", -h.id), p, t) + root).astype(np.float32))
        self._filters = {k: f for k, f in self._filters.items() if t - f[1] < 5}
        return dict(people=people, hands=free, measured=depth is not None)


# ---- 그리기 ----

class View:
    def __init__(self, mirror=True):
        self.mirror, self.target, self.floor = mirror, np.array([0, -0.2, -1.5]), None
        self.reset()

    def reset(self):
        self.yaw, self.pitch, self.dist, self.follow = 0.0, 0.18, 2.6, True

    def drag(self, dx, dy):
        self.yaw += (dx if self.mirror else -dx) * 0.008
        self.pitch = float(np.clip(self.pitch + dy * 0.006, -0.3, 1.5))

    def zoom(self, k):
        self.dist = float(np.clip(self.dist * k, 0.4, 15))

    def watch(self, data):
        """사람들이 화면에 들어오도록 천천히 따라간다."""
        spots = [p["joints"][p["seen"]].mean(0) for p in data["people"]] or [h.mean(0) for h in data["hands"]]
        feet = [p["joints"][j, 1] for p in data["people"] for j in (29, 30, 31, 32) if p["seen"][j]]
        if feet:
            low = min(feet)
            self.floor = low if self.floor is None else self.floor + (0.2 if low < self.floor else 0.02) * (low - self.floor)
        if spots and self.follow:
            self.target = self.target + 0.08 * (np.mean(spots, 0) - self.target)

    def project(self, p, size):
        """(화면 x, y, 카메라까지의 거리, 1미터의 픽셀 수)."""
        p = np.atleast_2d(p) - self.target
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        x, z = c * p[:, 0] - s * p[:, 2], s * p[:, 0] + c * p[:, 2]
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        y, z = p[:, 1] * cp - z * sp, p[:, 1] * sp + z * cp
        d = np.maximum(self.dist - z, 0.05)
        k = 1.1 * size[1] / d
        return np.column_stack([size[0] / 2 + (-x if self.mirror else x) * k, size[1] / 2 - y * k, d, k])


_ring = np.column_stack([np.cos(np.linspace(0, 2 * math.pi, 14, endpoint=False)),
                         np.sin(np.linspace(0, 2 * math.pi, 14, endpoint=False))])


def _blob(img, xy, radius, color):
    """공 여러 개를 감싼 덩어리를 왼쪽 위에서 빛을 받은 나무처럼 칠한다."""
    if max(radius) < 0.4 or np.abs(xy).max() > 1e4:
        return
    layers = 7 if max(radius) > 5 else 3
    for i in range(layers):
        a = i / layers
        r = radius * (1 - a)
        p = (xy[:, None] + r[:, None, None] * _ring + (radius * a)[:, None, None] * np.array([-0.38, -0.45])).reshape(-1, 2)
        hull = cv2.convexHull(np.round(p * 8).astype(np.int32))
        tone = np.array(color) * (0.42 + 0.68 * a) + 55 * max(a - 0.6, 0)
        cv2.fillConvexPoly(img, hull, tuple(np.clip(tone, 0, 255).tolist()), cv2.LINE_AA, 3)


def _person(p):
    """인형을 이루는 덩어리 [(점들, 반지름들, 짙은 나무인지)]. 안 보이는 부분은 만들지 않는다."""
    j, ok = p["joints"].astype(float), p["seen"]
    out = []

    def limb(a, b, ra, rb):
        if ok[a] and ok[b]:
            v = j[b] - j[a]
            out.append((np.array([j[a] + 0.12 * v, j[b] - 0.12 * v]), [ra, rb], False))

    def ball(i, r):
        if ok[i]:
            out.append((j[i:i + 1], [r], True))

    if ok[11] and ok[12]:
        l, r, hip = j[11], j[12], (j[23] + j[24]) / 2
        neck = (l + r) / 2
        down = hip - neck
        out.append((np.array([l + 0.16 * (r - l), r + 0.16 * (l - r), neck + 0.42 * down + 0.2 * (l - r), neck + 0.42 * down - 0.2 * (l - r)]),
                    [0.07, 0.07, 0.075, 0.075], False))                                  # 가슴
        out.append(((neck + 0.62 * down)[None], [0.085], True))                            # 허리
        if ok[23] and ok[24]:
            out.append((np.array([j[23], j[24], hip - 0.12 * down]), [0.075, 0.075, 0.08], False))   # 골반
        if ok[[0, 7, 8]].any():
            head = (j[7] + j[8]) / 2
            up = head - neck
            up = up / max(np.linalg.norm(up), 1e-6)
            out.append((np.array([neck + 0.02 * up, head - 0.05 * up]), [0.045, 0.04], True))
            out.append((np.array([head + 0.05 * up, head - 0.05 * up + 0.25 * (j[0] - head)]), [0.095, 0.07], False))
            nose = j[0] - head
            out.append(((head + nose * 0.95)[None], [0.018], True))                        # 보는 방향을 알 수 있게
    for a, b, c in ((11, 13, 15), (12, 14, 16)):
        limb(a, b, 0.047, 0.038), limb(b, c, 0.038, 0.028)
        ball(a, 0.055), ball(b, 0.04), ball(c, 0.028)
    for a, b, c, heel, toe in ((23, 25, 27, 29, 31), (24, 26, 28, 30, 32)):
        limb(a, b, 0.072, 0.052), limb(b, c, 0.052, 0.036), limb(heel, toe, 0.036, 0.032)
        ball(b, 0.054), ball(c, 0.038)
    for side, wrist, knuckle in (("Left", 15, 19), ("Right", 16, 20)):
        if side in p["hands"]:
            out.extend(_hand(p["hands"][side]))
        else:
            limb(wrist, knuckle, 0.032, 0.026)      # 손가락을 못 본 손은 벙어리장갑으로
    return out


def _hand(h):
    h = h.astype(float)
    out = [(h[[0, 1, 5, 9, 13, 17]], [0.02, 0.014, 0.011, 0.011, 0.011, 0.011], False)]
    for a, b in BONES:
        if b not in (1, 5, 9, 13, 17) and (a, b) != (0, 17):
            out.append((h[[a, b]], [0.0095, 0.008], b % 4 == 0))
    return out


def _floor(img, view, data):
    y = view.floor
    if y is None:
        hips = [p["joints"][[23, 24], 1].mean() for p in data["people"]]
        y = min(hips) - 0.9 if hips else view.target[1] - 0.9
    H, W = img.shape[:2]
    cx, cz = round(view.target[0] * 2) / 2, round(view.target[2] * 2) / 2
    for n, i in enumerate(np.arange(-3, 3.01, 0.5)):
        for a, b in (((cx + i, y, cz - 3), (cx + i, y, cz + 3)), ((cx - 3, y, cz + i), (cx + 3, y, cz + i))):
            q = view.project(np.linspace(a, b, 25), (W, H))
            for u, v in zip(q, q[1:]):
                if min(u[2], v[2]) > 0.15:
                    fade = float(np.clip(1.6 - (u[2] - view.dist) / 4, 0.25, 1))
                    cv2.line(img, tuple(u[:2].astype(int).tolist()), tuple(v[:2].astype(int).tolist()),
                             tuple((np.array((74, 66, 60)) * fade + np.array((44, 38, 34)) * (1 - fade)).tolist()),
                             2 if n % 2 == 0 else 1, cv2.LINE_AA)
    return y


def paint(data, view, size=(960, 720), note=""):
    from .hud import text
    W, H = size
    img = np.empty((H, W, 3), np.uint8)
    img[:] = np.linspace((58, 48, 42), (34, 29, 27), H)[:, None]
    y = _floor(img, view, data)
    parts = []
    for p in data["people"]:
        parts += [(*s, WOODS[(p["id"] - 1) % len(WOODS)]) for s in _person(p)]
    for h in data["hands"]:
        parts += [(*s, WOODS[0]) for s in _hand(h)]
    shade = img.copy()
    for pts, radii, _, _ in parts:
        flat = pts.copy()
        flat[:, 1] = y
        q = view.project(flat, size)
        if q[:, 2].min() > 0.15:
            ring = (q[:, None, :2] + (np.array(radii) * q[:, 3])[:, None, None] * _ring * (1, max(abs(math.sin(view.pitch)), 0.15))).reshape(-1, 2)
            if np.abs(ring).max() < 1e4:
                cv2.fillConvexPoly(shade, cv2.convexHull(ring.astype(np.int32)), (20, 17, 16), cv2.LINE_AA)
    cv2.addWeighted(shade, 0.6, img, 0.4, 0, img)
    drawn = []
    for pts, radii, dark, color in parts:
        q = view.project(pts, size)
        if q[:, 2].min() > 0.12:
            drawn.append((q[:, 2].mean() - max(radii) * 0.5, q[:, :2], np.array(radii) * q[:, 3], np.array(color) * (0.72 if dark else 1)))
    for _, xy, r, color in sorted(drawn, key=lambda d: -d[0]):
        _blob(img, xy, r, color)
    for p in data["people"]:
        top = p["joints"][p["seen"]]
        q = view.project(top[top[:, 1].argmax()] + (0, 0.24, 0), size)[0]
        if q[2] > 0.15:
            text(img, f"사람 {p['id']} · {np.linalg.norm(p['joints'][[11, 12]].mean(0)):.1f}m{'' if data['measured'] else ' 추정'}", q[:2], 20, center=True)
    text(img, note or "왼쪽 끌기: 돌려 보기 · 휠: 확대 · 오른쪽 끌기: 옮기기 · 0: 처음 위치 · V: 닫기", (W / 2, H - 22), 16, (190, 190, 190), True)
    return img


# ---- 따로 도는 창 ----

def monitors():
    """연결된 화면 [(폭, 높이, x, y, 주 화면인지)]."""
    if WIN:
        from .win import monitors as found
        return found()
    try:
        out = subprocess.run(["xrandr", "--query"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [(*map(int, m.groups()[1:]), bool(m.group(1)))
            for m in re.finditer(r" connected (primary )?(\d+)x(\d+)\+(\d+)\+(\d+)", out)]


def _run(inbox, closed, mirror):
    view, held = View(mirror), {}

    def mouse(event, x, y, flags, _):
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            held.update(at=(x, y), move=event == cv2.EVENT_RBUTTONDOWN)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            held.clear()
        elif event == cv2.EVENT_MOUSEMOVE and held:
            dx, dy = x - held["at"][0], y - held["at"][1]
            held["at"] = x, y
            if held["move"]:
                k = view.dist / (1.1 * size[1])
                side = -dx * k if not mirror else dx * k
                view.target = view.target + np.array([math.cos(view.yaw) * side, dy * k, -math.sin(view.yaw) * side])
                view.follow = False
            else:
                view.drag(dx, dy)
        elif event == cv2.EVENT_MOUSEWHEEL:
            view.zoom(0.9 if flags > 0 else 1 / 0.9)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL | cv2.WINDOW_KEEPRATIO)
    screens = monitors()
    other = [m for m in screens if not m[4]] if len(screens) > 1 else []
    if other:                                   # 모니터가 하나 더 있으면 그 화면에 띄운다
        w, h, x, y, _ = other[0]
        cv2.resizeWindow(WINDOW, int(w * .9), int(h * .85))
        cv2.moveWindow(WINDOW, x + int(w * .05), y + int(h * .05))
    else:
        cv2.resizeWindow(WINDOW, 800, 450)
        if screens:                             # 화면이 하나면 웹캠 창을 덜 가리게 오른쪽 아래에
            w, h, x, y, _ = screens[0]
            cv2.moveWindow(WINDOW, x + max(w - 820, 0), y + max(h - 530, 0))
    cv2.setMouseCallback(WINDOW, mouse)
    data, size = dict(people=[], hands=[], measured=False), (1280, 720)
    try:
        while True:
            try:
                new = inbox.get(timeout=0.03)
                if new is None:
                    return
                data = new
            except queue.Empty:
                pass
            view.watch(data)
            cv2.imshow(WINDOW, paint(data, view, size))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("0"):
                view.reset()
            if key in (27, ord("v"), ord("V"), ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
    except (KeyboardInterrupt, EOFError, OSError):
        pass
    finally:
        closed.set()


class Stage:
    """3D 창을 켜고 결과를 보낸다. 창이 느리면 오래된 장면을 버린다."""

    def __init__(self, mirror=True, run=_run):
        ctx = mp.get_context("spawn")
        self.inbox, self.closed = ctx.Queue(maxsize=2), ctx.Event()
        self.process = ctx.Process(target=run, args=(self.inbox, self.closed, mirror), daemon=True)
        self.process.start()

    @property
    def open(self):
        return self.process.is_alive() and not self.closed.is_set()

    def send(self, data):
        try:
            self.inbox.put_nowait(data)
        except queue.Full:
            pass

    def close(self):
        self.inbox.cancel_join_thread()
        try:
            self.inbox.put(None, timeout=0.3)
        except queue.Full:
            pass
        self.process.join(timeout=1.5)
        if self.process.is_alive():
            self.process.terminate()
