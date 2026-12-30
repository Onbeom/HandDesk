"""가상 로봇 창. OpenArm 양팔이 사람의 팔을 따라 움직인다. 추적을 늦추지 않도록 다른 프로세스에서 계산하고 그린다.

관절 계산(초당 100번)과 그리기는 스레드를 나눈다. 그리기가 느려도 로봇으로 보내는 명령은 고르게 나간다.
"""
import math
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np

from .arm import HOME, OPEN, SIDES, URDF, Robot
from .stage import Stage, View, monitors

WINDOW = "HandDesk Robot"
LOW = HOME.parent / "openarm_v10_low2.npz"
TO_VIEW = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0.0]])        # 로봇 좌표 -> 창 좌표. 뒤에서 본 모습이 기본이다
COLORS = {"left": (214, 178, 96), "right": (92, 164, 232)}      # BGR
LIGHT = np.array([-0.35, 0.8, 0.5]) / np.linalg.norm([-0.35, 0.8, 0.5])


def _stl(path):
    data = path.read_bytes()
    n = int.from_bytes(data[80:84], "little")
    rows = np.frombuffer(data[84:84 + 50 * n], np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return rows["v"].reshape(-1, 3, 3).astype(float)


def simplify(tris, cell):
    """가까운 꼭짓점을 하나로 모아 삼각형 수를 줄인다. (점, 삼각형)."""
    p = tris.reshape(-1, 3)
    _, index = np.unique(np.floor(p / cell).astype(int), axis=0, return_inverse=True)
    index = index.ravel()
    count = np.bincount(index).astype(float)
    v = np.column_stack([np.bincount(index, p[:, k]) / count for k in range(3)])
    f = index.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, first = np.unique(np.sort(f, 1), axis=0, return_index=True)
    return v, f[np.sort(first)]


def shapes(robot):
    """그릴 부품 [(link 이름, 점(부품 좌표, 미터), 삼각형, 색)]. 원본은 매우 촘촘해서 처음 한 번 줄여 저장해 둔다."""
    parts = {}
    if LOW.exists():
        with np.load(LOW) as z:
            parts = {k: z[k] for k in z.files}
    out, new = [], False
    for link, origin, mesh, scale in robot.visuals:
        path = HOME / mesh.split("openarm_description/")[1]
        name = path.stem
        folder = path.parent.parent / "collision"
        source = next(p for p in (folder / f"{name}_symp.stl", folder / f"{name}.stl") if p.exists())
        if name + "_v" not in parts:
            parts[name + "_v"], parts[name + "_f"] = simplify(_stl(source), 20.0 if name == "body_link0" else 9.0)
            new = True
        v, f = parts[name + "_v"] * scale, parts[name + "_f"]
        if np.prod(scale) < 0:                  # 왼팔은 오른팔을 뒤집은 모양이다
            f = f[:, ::-1]
        side = next((s for s in SIDES if s in link.split("_")[1]), None)
        color = np.array(COLORS[side] if side and ("finger" in link or link.endswith(("link2", "link4", "link6"))) else (196, 196, 200), float)
        out.append((link, v @ origin[:3, :3].T + origin[:3, 3], f, color))
    if new:
        np.savez(LOW, **parts)
    return out


def _view():
    v = View(mirror=False)
    v.reset()
    v.follow, v.target, v.dist, v.pitch, v.yaw = False, np.array([0, 0.52, -0.12]), 1.75, 0.28, 0.0
    return v


def paint(parts, links, view, size=(960, 720)):
    """로봇만 그린 그림."""
    W, H = size
    img = np.empty((H, W, 3), np.uint8)
    img[:] = np.linspace((58, 48, 42), (34, 29, 27), H)[:, None]
    for i in np.arange(-1, 1.01, 0.25):         # 바닥 눈금
        for a, b in (((i, 0, -1), (i, 0, 1)), ((-1, 0, i), (1, 0, i))):
            q = view.project(np.array([a, b], float), size)
            if q[:, 2].min() > 0.1:
                cv2.line(img, *[tuple(int(x) for x in k[:2]) for k in q], (72, 63, 57), 1, cv2.LINE_AA)
    c, s, cp, sp = math.cos(view.yaw), math.sin(view.yaw), math.cos(view.pitch), math.sin(view.pitch)
    eye = view.target + view.dist * np.array([s * cp, sp, c * cp])       # View.project와 같은 카메라 위치
    polys, depth, tone = [], [], []
    for link, v, f, color in parts:
        m = links[link]
        p = (v @ m[:3, :3].T + m[:3, 3]) @ TO_VIEW.T
        tri = p[f]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        mid = tri.mean(1)
        front = ((eye - mid) * n).sum(1) > 0
        if not front.any():
            continue
        q = view.project(p, size)
        polys.append(q[f[front], :2])
        depth.append(q[f[front], 2].mean(1))
        light = 0.38 + 0.62 * np.clip(n[front] @ LIGHT, 0, 1)
        tone.append(np.clip(color * light[:, None], 0, 255))
    polys, depth, tone = np.concatenate(polys), np.concatenate(depth), np.concatenate(tone)
    polys = np.round(np.clip(polys, -1e4, 1e4) * 8).astype(np.int32)
    for i in np.argsort(-depth):
        if depth[i] > 0.1:
            cv2.fillConvexPoly(img, polys[i], tone[i].tolist(), cv2.LINE_8, 3)
    return img


def describe(m):
    """창 위쪽에 쓸 상태."""
    if m.who is None:
        return "사람을 기다리는 중"
    names = [n for s, n in (("left", "왼팔"), ("right", "오른팔")) if m.state[s]]
    if not names:
        return f"사람 {m.who}을(를) 기다리는 중 · 로봇은 멈춤"
    stop = "" if len(names) == 2 else " · 안 보이는 팔은 멈춤"
    return f"사람 {m.who}의 {'과 '.join(names)} 따라 하는 중{stop}" + (" · 부딪힘 방지로 멈춤" if m.body.blocked else "")


def _write(img, state, m, size, link=None):
    from .hud import text
    text(img, state, (size[0] / 2, 24), 22, (255, 255, 255), True)
    text(img, "  ".join(f"{n} 집게 {100 * m.body.grip[s] / OPEN:.0f}%" for s, n in (("left", "왼쪽"), ("right", "오른쪽"))),
         (size[0] / 2, 54), 17, (200, 200, 200), True)
    if link:
        text(img, f"보내는 곳 {link.where} · {link.state}", (size[0] / 2, 82), 17, (120, 220, 120) if link.live else (90, 170, 255), True)
    text(img, ("" if link else "가상 로봇(실제 팔은 움직이지 않음) · ") + "왼쪽 끌기: 돌려 보기 · 휠: 확대 · F: 앞뒤 바꾸기 · 0: 처음 위치 · G: 닫기",
         (size[0] / 2, size[1] - 20), 15, (190, 190, 190), True)


def _drive(inbox, mimic, link, lock, stop):
    """초당 100번 관절을 계산하고 로봇으로 보낸다."""
    last = due = time.monotonic()
    try:
        while not stop.is_set():
            due = max(due + 0.01, time.monotonic() - 0.02)
            data = None
            while True:                         # 다음 계산 때까지 기다리며 가장 새 추적 결과만 남긴다
                try:
                    data = inbox.get(timeout=max(due - time.monotonic(), 0)) if due > time.monotonic() else inbox.get_nowait()
                    if data is None:
                        return
                except queue.Empty:
                    break
            now = time.monotonic()
            with lock:
                if data is not None:
                    mimic.update(data, now)
                mimic.step(now, min(now - last, 0.05))
                if link:
                    link.tick(mimic, now)
            last = now
    except (EOFError, OSError):
        pass
    finally:
        stop.set()


def _run(inbox, closed, options):
    speed, send = options
    sys.setswitchinterval(0.001)
    from .mimic import Mimic
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL | cv2.WINDOW_KEEPRATIO)
    size, view, held = (960, 720), _view(), {}
    screens = monitors()
    other = [s for s in screens if not s[4]] if len(screens) > 1 else []
    if other:
        w, h, x, y, _ = other[0]
        cv2.resizeWindow(WINDOW, int(w * .5), int(h * .7))
        cv2.moveWindow(WINDOW, x + int(w * .48), y + int(h * .05))
    else:
        cv2.resizeWindow(WINDOW, 640, 480)
        if screens:
            w, h, x, y, _ = screens[0]
            cv2.moveWindow(WINDOW, x + max(w - 650, 0), y + 10)       # 3D 창은 오른쪽 아래에 뜬다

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
                view.target = view.target + np.array([-math.cos(view.yaw) * dx * k, dy * k, math.sin(view.yaw) * dx * k])
            else:
                view.drag(dx, dy)
        elif event == cv2.EVENT_MOUSEWHEEL:
            view.zoom(0.9 if flags > 0 else 1 / 0.9)

    cv2.setMouseCallback(WINDOW, mouse)
    stop, mimic, link = threading.Event(), None, None
    try:
        robot = Robot()
        parts, mimic, lock, drawn = shapes(robot), Mimic(robot, speed), threading.Lock(), None
        if send:
            from .robot_link import Link
            link = Link(send)
        worker = threading.Thread(target=_drive, args=(inbox, mimic, link, lock, stop), daemon=True)
        worker.start()
        while not stop.is_set():
            with lock:
                q, grip, state = {s: v.copy() for s, v in mimic.body.q.items()}, dict(mimic.body.grip), describe(mimic)
            look = (state, link and link.state, *view.target, view.yaw, view.pitch, view.dist, *(round(g, 4) for g in grip.values()),
                    *q["left"].round(3), *q["right"].round(3))
            if look == drawn:                   # 움직이지 않으면 다시 그리지 않는다
                key = cv2.waitKey(15) & 0xFF
            else:
                drawn = look
                img = paint(parts, robot.links(q, grip), view, size)
                _write(img, state, mimic, size, link)
                cv2.imshow(WINDOW, img)
                key = cv2.waitKey(1) & 0xFF
            if key == ord("0"):
                view = _view()
            elif key in (ord("f"), ord("F")):
                view.yaw += math.pi
            elif key in (27, ord("g"), ord("G"), ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
    except (KeyboardInterrupt, EOFError, OSError):
        pass
    finally:
        stop.set()
        closed.set()
        if mimic and mimic.count["time"] > 1:
            c = mimic.count
            print(f"로봇: {c['time']:.0f}초 동안 따라 할 사람을 {c['people']}번 정함, 왼팔 놓침 {c['left']}번, 오른팔 놓침 {c['right']}번, "
                  f"부딪힘 방지 {100 * c['blocked'] / c['time']:.0f}%", flush=True)


class RobotStage(Stage):
    def __init__(self, speed=4.0, send=None):
        # 작은 행렬 계산이라 스레드를 나누면 서로 기다리느라 오히려 느려진다
        old = os.environ.get("OPENBLAS_NUM_THREADS")
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        try:
            super().__init__((speed, send), _run)
        finally:
            if old is None:
                del os.environ["OPENBLAS_NUM_THREADS"]
            else:
                os.environ["OPENBLAS_NUM_THREADS"] = old

    @staticmethod
    def ready():
        return URDF.exists()
