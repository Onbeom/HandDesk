"""물체 스캔: 촬영 안내(ScanSession)와 3D 생성(build).

scans/날짜_시각/
  scan.json     방식, 손 위치, 화각
  first.png     처음 오려 낸 물체 (책상 방식)
  0000.png ...  깊이 카메라면 같은 장면의 거리(0.1mm 단위 16비트, 컬러에 맞춤)
  0000.jpg ...  촬영 장면 (6면이면 0~5가 앞, 오른쪽, 뒤, 왼쪽, 위, 아래)
  drawing.png   만들어진 2D 도면
결과 물체는 objects/스캔_날짜_시각.obj로 저장돼 물체 메뉴에 나타난다.
"""
import argparse
import json
import math
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .export import FOV_X
from .mesh import OBJECTS
from . import fuse, look, sam
from .places import HOME, apart, env, read_image, write_image
from .depth import body_distance, desk_tilt
from .segment import hand_mask, segment
from .shape import FACES, carve, drawing, fill_hidden, normals, paint, save_obj, six_faces, to_mesh
from .turntable import estimate

ROOT = Path(__file__).resolve().parent.parent
WIDTH = 960                 # 저장하고 처리하는 영상 폭
MAX_SECONDS, INTERVAL, MAX_FRAMES = 60, 0.1, 320
COARSE, DENSE = 48, 96      # 책상 방식에서 먼저 훑는 장면 수, 한 바퀴 안에서 쓰는 장면 수
PREVIEW_GAP = 1.0           # 미리보기를 쉬는 시간(초). 손 추적이 느려지지 않게 한다


class ScanSession:
    """촬영 진행 상태. 좌표는 화면(view) 기준이고 저장은 거울 반전 없는 원본으로 한다."""

    def __init__(self, mode, width, height, mirror, root=HOME / "scans", fov=FOV_X):
        self.mode, self.w, self.h, self.mirror, self.root = mode, width, height, mirror, Path(root)
        self.state = "place"                 # place -> turn(책상) -> build -> done | failed
        self.box = [width * .34, height * .28, width * .66, height * .9]
        self.outline, self.good = None, None  # 미리보기 윤곽, 손이 없을 때 오려 낸 물체
        self.frames, self.hands, self.shots = [], [], []
        self.t0 = self.last = 0.0
        self.countdown = None
        self.message, self.result = "", None
        self._corner, self._was = {}, {}
        self._pool, self._job, self._proc = ThreadPoolExecutor(1), None, None
        self._sam, self._seen = None, 0.0
        self.fov, self.depth, self.depths, self.far = fov, None, [], None

    # ---- 화면에 보일 것 ----
    def buttons(self):
        if self.state == "turn":
            return [("scan:finish", "촬영 끝", 0), ("scan:cancel", "취소", 0)]
        if self.state == "place" and self.mode == "desk":
            return [("scan:start", "촬영 시작", 0), ("scan:cancel", "취소", 0)]
        if self.state == "place":
            return [("scan:shot", "찍기 (3초)", 0), ("scan:redo", "이전 면 다시", 0), ("scan:cancel", "취소", 0)]
        return [("scan:cancel", "취소", 0)]

    def hint(self, t):
        if self.message:
            return self.message
        return self._step(t) + self._range()

    def _range(self):
        """깊이 카메라가 잘 재는 거리로 안내한다."""
        if self.state != "place" or self.countdown is not None or self.far is None:
            return ""
        way = "" if 0.3 <= self.far <= 0.75 else " (30~75cm로)"
        return f" · 거리 {self.far * 100:.0f}cm{way}"

    def _step(self, t):
        if self.state == "turn":
            return f"물체를 제자리에서 천천히 한 바퀴 넘게 돌리세요 · {t - self.t0:.0f}초 · 다 돌리면 촬영 끝"
        if self.mode == "desk":
            return "상자 안에 물체를 놓고 손을 뗀 뒤, 초록 윤곽이 맞으면 촬영 시작 (상자 모서리는 집어서 조절)"
        k = len(self.shots)
        if self.countdown is not None:
            return f"{FACES[k]} 면 · {max(math.ceil(self.countdown - t), 1)}"
        side = "왼쪽" if self.mirror else "오른쪽"       # 거울 화면에서는 좌우가 바뀌어 보인다
        turn = f"세운 채 90도 돌려, 화면 {side}에 있던 옆면이 정면으로 오게"
        how = ["앞으로 정한 면을 정면으로 (손잡이는 옆으로)", turn, turn, turn,
               "처음 앞면이 바닥을 보게 눕혀, 윗면이 정면으로 오게", "처음 앞면이 천장을 보게 눕혀, 바닥면이 정면으로 오게"][k]
        return f"{k + 1}/6 · {how} 들고 찍기"

    # ---- 진행 ----
    def raw_hands(self, hands, width):
        """화면 좌표의 손을 원본 영상 좌표로."""
        k, out = width / self.w, []
        for h in hands:
            p = np.array(h.points[:, :2] if hasattr(h, "points") else h, float)
            if self.mirror:
                p[:, 0] = self.w - p[:, 0]
            out.append(p * k)
        return out

    def raw_box(self, width):
        k, (x0, y0, x1, y1) = width / self.w, self.box
        if self.mirror:
            x0, x1 = self.w - x1, self.w - x0
        return x0 * k, y0 * k, x1 * k, y1 * k

    def update(self, raw, hands, t, busy=(), depth=None):
        """depth: 깊이 카메라의 거리(미터, raw와 같은 화면). 없으면 None."""
        if self.state not in ("place", "turn"):
            return
        k = WIDTH / raw.shape[1]
        img = cv2.resize(raw, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else raw
        self.depth = None if depth is None else cv2.resize(depth, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        pts = self.raw_hands([h for h in hands if h.visible], img.shape[1])
        if self.state == "place":
            self._drag(hands, busy)
        self._preview(img, pts)
        if self.state == "turn" and t - self.last >= INTERVAL:
            self.last = t
            self._keep(img, pts)
            if t - self.t0 > MAX_SECONDS:
                self.press("scan:finish", t)
        if self.countdown is not None and t >= self.countdown:
            self.countdown = None
            self.shots.append((img.copy(), pts, self.raw_box(img.shape[1])))
            self.depths[len(self.shots) - 1:] = [pack(self.depth)]
            if len(self.shots) == 6:
                self._finish()

    def _keep(self, img, pts):
        self.frames.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
        self.hands.append([p.round(1).tolist() for p in pts])
        self.depths.append(pack(self.depth))

    def _drag(self, hands, busy):
        """상자 모서리를 집어 크기를 바꾼다."""
        for h in hands:
            c = h.cursor
            if not h.pinching:
                self._corner.pop(h.id, None)
            elif h.id not in self._corner and not self._was.get(h.id, True) and h.id not in busy:
                for ix in (0, 2):
                    for iy in (1, 3):
                        if math.hypot(c[0] - self.box[ix], c[1] - self.box[iy]) < 0.05 * self.w:
                            self._corner[h.id] = ix, iy
            if h.id in self._corner:
                ix, iy = self._corner[h.id]
                gap = 0.08 * self.w
                x, y = float(c[0]), float(c[1])
                self.box[ix] = min(max(x, 0), self.box[2] - gap) if ix == 0 else max(min(x, self.w), self.box[0] + gap)
                self.box[iy] = min(max(y, 0), self.box[3] - gap) if iy == 1 else max(min(y, self.h), self.box[1] + gap)
        self._was = {h.id: h.pinching for h in hands}

    def _preview(self, img, pts):
        """가장 최근 장면만 뒤에서 오려 내 윤곽을 보여 준다."""
        if self._job is not None:
            if not self._job.done():
                return
            if self._job.exception() is None:
                mask, clean, state = self._job.result()
                if mask.any():
                    lines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    self.outline = []
                    for c in lines:
                        c = c[:, 0].astype(float) * self.w / mask.shape[1]
                        if self.mirror:
                            c[:, 0] = self.w - c[:, 0]
                        self.outline.append(c.astype(np.int32))
                    if clean or state == "turn":
                        self.good = mask
                else:
                    self.outline = None
        smart = sam.available()
        if smart and (self.state == "turn" or time.monotonic() - self._seen < PREVIEW_GAP):
            return                          # 돌리는 동안에는 손 추적과 촬영에 힘을 쓴다
        box, state, depth = self.raw_box(img.shape[1]), self.state, self.depth
        prior = self.good if state == "turn" else None

        def work():
            hand = hand_mask(img.shape, pts)
            if smart:
                if self._sam is None:
                    self._sam = sam.Sam(2)
                mask = sam.cut(self._sam, img, box)[1]
                self._seen = time.monotonic()
            else:
                mask = segment(img, box, prior, hand)
            if prior is not None:           # 손에 가린 부분은 앞 장면을 그대로 둔다
                mask = cv2.bitwise_or(mask, cv2.bitwise_and(prior, hand))
            if depth is not None:
                z = depth[(mask > 0) & (depth > 0)]
                self.far = float(np.median(z)) if len(z) > 50 else None
            x0, y0, x1, y1 = (int(max(v, 0)) for v in box)
            return mask, not hand[y0:y1, x0:x1].any(), state

        self._job = self._pool.submit(work)

    def press(self, name, t):
        self.message = ""
        if name == "scan:start":
            if self.good is None:
                self.message = "물체를 찾지 못했습니다. 상자 안에 놓고 손을 떼 주세요"
                return
            self.first, self.state, self.t0, self.last = self.good.copy(), "turn", t, 0.0
            self.outline = None if sam.available() else self.outline
        elif name == "scan:finish" and self.state == "turn":
            if len(self.frames) < 20:
                self.message = "너무 짧습니다. 한 바퀴 돌린 뒤 끝내 주세요"
                return
            self._finish()
        elif name == "scan:shot" and self.countdown is None and len(self.shots) < 6:
            self.countdown = t + 3
        elif name == "scan:redo":
            self.countdown = None
            if self.shots:
                self.shots.pop()

    def _finish(self):
        self.state, self.outline = "build", None
        self.message = "3D로 만드는 중입니다. " + ("1분 이내" if self.mode != "desk" else "2분 안팎" if self.depth is not None else "5분 안팎") + " 걸립니다. 그동안 다른 조작을 해도 됩니다"
        self.folder = self.root / time.strftime("%Y%m%d_%H%M%S")
        self._work = threading.Thread(target=self._save_and_build, daemon=True)
        self._work.start()

    def _save_and_build(self):
        try:
            self.folder.mkdir(parents=True)
            info = dict(version=2, mode=self.mode, fov_x=self.fov)
            if self.depths and all(d is not None for d in self.depths):
                info["depth"] = True
                for i, png in enumerate(self.depths):
                    (self.folder / f"{i:04d}.png").write_bytes(png.tobytes())
            if self.mode == "desk":
                for i, jpg in enumerate(self.frames):
                    (self.folder / f"{i:04d}.jpg").write_bytes(jpg.tobytes())
                write_image(self.folder / "first.png", self.first)
                info["hands"] = self.hands
            else:
                for i, (img, _, _) in enumerate(self.shots):
                    write_image(self.folder / f"{i:04d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                info.update(hands=[[p.round(1).tolist() for p in pts] for _, pts, _ in self.shots],
                            boxes=[[float(v) for v in b] for _, _, b in self.shots])
            (self.folder / "scan.json").write_text(json.dumps(info))
            self.frames, self.shots, self.depths = [], [], []
            # 화면 조작이 끊기지 않도록 우선순위를 낮춘 별도 프로세스에서 만든다
            # 앱이나 터미널을 닫아도 끝까지 만들도록 떼어 놓고, 결과는 파일로 받는다
            done, log = self.folder / "result.json", self.folder / "build.log"
            with open(done, "w", encoding="utf-8") as out, open(log, "w", encoding="utf-8") as err:
                self._proc = subprocess.Popen([sys.executable, "-m", "handdesk.scan", str(self.folder)], cwd=ROOT, env=env(OPENBLAS_NUM_THREADS="2"),
                                              stdin=subprocess.DEVNULL, stdout=out, stderr=err, **apart(slow=True))
            if self._proc.wait():
                raise RuntimeError((log.read_text(encoding="utf-8", errors="replace").strip().splitlines() or ["알 수 없는 오류"])[-1])
            self.result = json.loads(done.read_text(encoding="utf-8").strip().splitlines()[-1])
            self.state = "done"
        except Exception as e:
            self.message, self.state = f"스캔 실패: {e}", "failed"

    def close(self, keep=False):
        """keep: 앱을 닫는 경우. 만들던 것은 멈추지 않고 뒤에서 마저 만들게 둔다. 계속 만들고 있으면 True."""
        going = False
        if keep and self.state == "build":
            until = time.monotonic() + 20           # 촬영본을 저장하는 중이면 생성이 시작될 때까지 기다린다
            while self._proc is None and self._work.is_alive() and time.monotonic() < until:
                time.sleep(0.05)
            going = self._proc is not None and self._proc.poll() is None
        elif self._proc and self._proc.poll() is None:
            self._proc.terminate()
        self._pool.shutdown(wait=False, cancel_futures=True)
        return going


def follow_colour(folder, info):
    paths = sorted(folder.glob("[0-9]*.jpg"))
    pick = np.unique(np.linspace(0, len(paths) - 1, min(len(paths), MAX_FRAMES)).astype(int))
    frames = [read_image(paths[i]) for i in pick]
    blocked = [hand_mask(f.shape, info["hands"][i]) for f, i in zip(frames, pick)]
    prior = read_image(folder / "first.png", cv2.IMREAD_GRAYSCALE)
    masks = []
    for f, h in zip(frames, blocked):
        m = segment(f, None, prior, h)
        both = cv2.bitwise_or(m, cv2.bitwise_and(prior, h))
        area, old = np.count_nonzero(both), np.count_nonzero(prior)
        if 0.6 * old < area < 1.6 * old:
            prior = both
        else:                   # 갑자기 크게 달라진 장면은 잘못 오린 것이므로 쓰지 않는다
            m, h[:] = np.zeros_like(m), 255
        masks.append(m)
    return frames, masks, blocked


def pack(depth):
    return None if depth is None else cv2.imencode(".png", np.clip(depth * 10000, 0, 65535).astype(np.uint16))[1]


def unpack(path):
    return read_image(path, cv2.IMREAD_UNCHANGED).astype(np.float32) / 10000


def around(img, mask, points):
    """물체 밖에서 손이 가려 알 수 없는 곳."""
    b = cv2.bitwise_or(sam.skin(img), hand_mask(img.shape, points, arm=False))
    return cv2.bitwise_and(cv2.dilate(b, np.ones((5, 5), np.uint8)), 255 - mask)


def follow(folder, info):
    """책상 방식의 장면마다 물체를 오려 낸다. 성기게 훑어 한 바퀴 구간을 찾고 그 안을 촘촘히 채운다."""
    paths = sorted(folder.glob("[0-9]*.jpg"))
    first = read_image(folder / "first.png", cv2.IMREAD_GRAYSCALE)
    x0, y0, x1, y1 = sam.extent(first)
    # 손잡이가 어느 쪽으로 돌아가도 들어오도록 몸통 가운데에서 좌우로 넓게 잡는다
    col = (first > 0).sum(0)
    mid = np.nonzero(col > 0.6 * col.max())[0].mean()
    reach = 1.2 * max(mid - x0, x1 - mid, 0.4 * (y1 - y0))
    box = mid - reach, y0 - 0.12 * (y1 - y0), mid + reach, y1 + 0.12 * (y1 - y0)
    models = queue.Queue()
    for _ in range(3):
        models.put(sam.Sam(2))
    done = {}

    def one(i):
        img = read_image(paths[i])
        m = models.get()
        try:
            near = min(done, key=lambda k: abs(k - i), default=None)
            _, mask = sam.cut(m, img, box, sam.extent(done[near][1], 0.12) if near is not None else None)
        finally:
            models.put(m)
        hide = around(img, mask, info["hands"][i])
        d = unpack(paths[i].with_suffix(".png")) if info.get("depth") else None
        if d is not None:           # 물체보다 뒤에 있는 손은 물체를 가리지 않는다
            z = d[(mask > 0) & (d > 0)]
            if len(z) > 50:
                hide[d > np.median(z) + 0.05] = 0
        done[i] = img, mask, hide, d

    def run(index):
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(one, [int(i) for i in index if int(i) not in done]))

    def usable():
        area = np.median([np.count_nonzero(d[1]) for d in done.values()])
        return [i for i in sorted(done) if 0.6 * area < np.count_nonzero(done[i][1]) < 1.6 * area]

    run(np.linspace(0, len(paths) - 1, min(COARSE, len(paths))))
    keep = usable()
    if len(keep) < 15:
        raise ValueError("물체 윤곽을 따라가지 못했습니다. 물체가 더 크게 보이게 찍어 보세요")
    turn = look.one_turn(*([done[i][k] for i in keep] for k in range(3)))
    a, b = (keep[turn[0]], keep[turn[1]]) if turn else (0, len(paths) - 1)
    run(np.linspace(a, b, min(DENSE, b - a + 1)))
    keep = [i for i in usable() if a <= i <= b] if turn else usable()
    return *([done[i][k] for i in keep] for k in range(4)), turn is not None


def build_depth(folder, info):
    """깊이 카메라로 찍은 책상 방식. 자리와 각도를 거리로 직접 재서 만든다. 재지 못하면 None."""
    paths = sorted(folder.glob("[0-9]*.jpg"))
    first = read_image(folder / "first.png", cv2.IMREAD_GRAYSCALE)
    depths = [unpack(p.with_suffix(".png")) for p in paths]
    h, w = depths[0].shape
    focal, middle = w / 2 / math.tan(info["fov_x"] / 2), (w / 2, h / 2)
    try:
        desk = fuse.find_desk(depths, first, focal, middle)
        pose = fuse.follow_object(depths, first, desk) if desk is not None else None
    except (ValueError, IndexError, np.linalg.LinAlgError):
        return None
    angle = fuse.turned(pose.angle) if pose is not None else None
    if angle is None:
        return None
    pick = fuse.choose(angle)
    models = queue.Queue()
    for _ in range(4):
        models.put(sam.Sam(2))

    def one(i):
        img = read_image(paths[i])
        box = fuse.frame_box(desk, pose.at[i], 2.2 * pose.radius, pose.top + 0.01, img.shape)
        m = models.get()
        try:
            _, mask = sam.cut(m, img, box, box)
        finally:
            models.put(m)
        return img, mask, around(img, mask, info["hands"][i])

    with ThreadPoolExecutor(4) as pool:
        found = dict(zip(pick, pool.map(one, pick)))
    area = np.median([np.count_nonzero(f[1]) for f in found.values()])
    pick = [i for i in pick if 0.6 * area < np.count_nonzero(found[i][1]) < 1.6 * area]
    if len(pick) < 12:
        return None
    frames, masks, hands = ([found[i][k] for i in pick] for k in range(3))
    near = [depths[i] for i in pick]
    v, tris = to_mesh(*fuse.model(masks, near, hands, desk, pose.at[pick], angle[pick], pose.radius, pose.top))
    if len(v) < 100:
        return None
    color = fuse.colour(v, normals(v, tris), frames, masks, near, hands, desk, pose.at[pick], angle[pick])
    turned = math.degrees(np.ptp(angle))
    note = f"{turned:.0f}도만 돌아가서 안 보인 쪽은 부정확합니다" if turned < 330 else ""
    v = v - (v.max(0) + v.min(0)) / 2
    return v, tris, color, note, 1.0      # 이미 미터 단위


def build_desk(folder, info):
    smart = sam.available()
    if smart and info.get("depth"):
        made = build_depth(folder, info)
        if made is not None:
            return made
    frames, masks, blocked, depths, round_ = follow(folder, info) if smart else (*follow_colour(folder, info), None, False)
    focal = frames[0].shape[1] / 2 / math.tan(info["fov_x"] / 2)
    depths = depths if info.get("depth") and depths else None
    tilt = metre = None
    if depths:
        middle = frames[0].shape[1] / 2, frames[0].shape[0] / 2
        found = [a for a in (desk_tilt(depths[i], masks[i], focal, middle) for i in range(0, len(depths), 6)) if a is not None]
        tilt = float(np.median(found)) if len(found) >= 3 else None
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    sel, motion = estimate(grays, masks, blocked, focal)
    if smart and not (motion.method == "tracked" and motion.closed):
        # 무늬로 한 바퀴를 확인하지 못하면 겉모습 전체로 각도를 찾는다
        known = {} if tilt is None else dict(tilts=(max(tilt, 0.02),))
        frames, masks, blocked, motion, near, metre = look.solve(frames, masks, blocked, focal, whole=round_, depths=depths, **known)
        solid = carve(masks, blocked, motion, loose=0.7, depths=near)
    else:
        frames, masks, blocked = ([a[i] for i in sel] for a in (frames, masks, blocked))
        near = None
        if depths:
            depths = [depths[i] for i in sel]
            metre = float(np.nanmedian([body_distance(d, m, focal) for d, m in zip(depths, masks)]))
            near = [d / metre for d in depths] if metre > 0 else None
        solid = carve(masks, blocked, motion, depths=near)
    v, tris = to_mesh(*solid)
    color = paint(v, normals(v, tris), frames, masks, blocked, motion)
    turned = math.degrees(np.ptp(motion.phi))
    note = ""
    if motion.method == "uniform":
        note = "무늬가 적어 일정하게 한 바퀴 돌렸다고 보고 만들었습니다"
    elif motion.method == "look" and not round_:
        note = "한 바퀴 돌아온 장면을 찾지 못해 부정확할 수 있습니다"
    elif turned < 330:
        note = f"{turned:.0f}도만 돌아가서 안 보인 쪽은 부정확합니다"
    elif not motion.closed:
        note = "한 바퀴 돌아온 장면을 찾지 못해 조금 부정확할 수 있습니다"
    return v, tris, color, note, metre if metre and metre > 0 else None


def build_six(folder, info):
    images, masks, bare = {}, {}, {}
    model = sam.Sam(4) if sam.available() else None
    for i, name in enumerate(FACES):
        img, points, box = read_image(folder / f"{i:04d}.jpg"), info["hands"][i], info["boxes"][i]
        m = sam.cut(model, img, box)[1] if model else segment(img, box, None, hand_mask(img.shape, points))
        m = sam.without_hand(img, m)
        if np.count_nonzero(m) < 200:
            raise ValueError(f"{name} 면에서 물체를 찾지 못했습니다")
        images[name] = img
        hand = cv2.dilate(hand_mask(img.shape, points, arm=False), np.ones((25, 25), np.uint8))
        bare[name] = np.where((hand > 0) & (cv2.dilate(sam.skin(img), np.ones((7, 7), np.uint8)) > 0), 0, m).astype(np.uint8)  # 손가락 색이 묻지 않게
        masks[name] = fill_hidden(m, around(img, m, points))
    metre = None
    if info.get("depth"):           # 옆면 네 장에서 실제 높이를 잰다
        focal = images[FACES[0]].shape[1] / 2 / math.tan(info["fov_x"] / 2)
        tall = []
        for i, n in enumerate(FACES[:4]):
            d = unpack(folder / f"{i:04d}.png")
            far = body_distance(d, bare[n], focal)
            if not np.isfinite(far):
                continue
            tall.append(np.ptp(np.nonzero(masks[n])[0]) * far / focal)
        metre = float(np.median(tall)) if tall else None
    return *six_faces(images, masks, bare), "", metre


def build(folder, height_mm=None, objects=OBJECTS):
    folder = Path(folder)
    info = json.loads((folder / "scan.json").read_text())
    v, tris, color, note, metre = (build_desk if info["mode"] == "desk" else build_six)(folder, info)
    if height_mm:
        v = v * height_mm / np.ptp(v[:, 1])
    elif metre:
        v = v * metre * 1000
    title = "스캔_" + folder.name[4:]
    path = Path(objects) / f"{title}.obj"
    path.parent.mkdir(exist_ok=True)
    save_obj(path, v, tris, color)
    write_image(folder / "drawing.png", drawing(v, tris, height_mm or (np.ptp(v[:, 1]) if metre else None),
                                                          "실제 높이를 넣은 치수" if height_mm else "깊이 카메라로 잰 치수"))
    return dict(title=title, obj=str(path), drawing=str(folder / "drawing.png"), note=note)


def main():
    p = argparse.ArgumentParser(description="촬영해 둔 스캔을 3D 물체와 2D 도면으로 만듭니다.")
    p.add_argument("folder", nargs="?", help="scans 안의 폴더. 비우면 가장 최근 촬영")
    p.add_argument("--height-mm", type=float, help="직접 잰 물체 높이(mm). 넣으면 실제 치수로 만든다")
    a = p.parse_args()
    folder = a.folder or max((str(x.parent) for x in (HOME / "scans").glob("*/scan.json")), default=None)
    if not folder:
        sys.exit("촬영한 스캔이 없습니다.")
    try:
        print(json.dumps(build(folder, a.height_mm), ensure_ascii=False))
    except (ValueError, OSError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
