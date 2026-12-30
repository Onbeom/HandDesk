"""여러 사람과 여러 손을 동시에 추적한다.

MediaPipe의 몸 추적기는 한 번에 한 명만 따라간다. 같은 패키지에 든 사람 검출기는 여러 명을 찾아 주므로,
검출기로 사람마다 자리를 잡고 한 명당 추적기를 하나씩 붙인다. 각 추적기는 그 사람 주변만 잘라 본다.
사람 주변에서 못 찾은 손(화면에 손만 나온 경우 등)은 전체 화면 손 추적기가 채운다.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .choose import Choice, shoulder
from .body import ARMS, VISIBLE, BodyTrack, MediaPipePose, _HandCrop, hand_region, merge_hands, same_hand
from .tracker import MediaPipeHands, palm_size, shrink

LOST = 1.5            # 이만큼 못 찾으면 자리를 비운다(초). 느린 PC에서도 같게 장면 수로 세지 않는다
REMEMBER = 60.0       # 나간 사람의 옷 색을 기억하는 시간(초)


class PersonFinder:
    """화면의 모든 사람. [(골반 x, y, 몸 반지름, 얼굴 x, y, 얼굴 폭)], 픽셀."""

    def __init__(self):
        from . import gpu
        self._fast = gpu.Landmarker("pose", 4, 0.5, 0.5, single=True) if gpu.available() else None
        if self._fast:
            return
        from google.protobuf import text_format
        from mediapipe.framework import calculator_pb2
        from mediapipe.python.solution_base import SolutionBase
        self._graph = SolutionBase(outputs=["detections"], graph_config=text_format.Parse(
            'input_stream:"image" output_stream:"detections" node{calculator:"PoseDetectionCpu" '
            'input_stream:"IMAGE:image" output_stream:"DETECTIONS:detections"}',
            calculator_pb2.CalculatorGraphConfig()))

    def __call__(self, bgr):
        """전체와, 가로로 나눈 정사각형을 모두 본다. 검출기가 224픽셀로 줄여 보므로 나눠 봐야 작게 나온 사람을 찾는다."""
        h, w = bgr.shape[:2]
        n = int(np.ceil(2 * (w - h) / h)) + 1 if w > 1.1 * h else 0
        out = []
        for x0 in [None, *np.linspace(0, w - h, n).astype(int)] if n else [None]:
            part = bgr if x0 is None else np.ascontiguousarray(bgr[:, x0:x0 + h])
            for x, y, r, fx, fy, fw in self._look(part):
                x, fx = x + (x0 or 0), fx + (x0 or 0)
                if not any(np.hypot(fx - o[3], fy - o[4]) < 0.7 * max(fw, o[5]) for o in out):
                    out.append((x, y, r, fx, fy, fw))
        return out

    def _look(self, bgr):
        h, w = bgr.shape[:2]
        out = []
        if self._fast:
            for lm in self._fast(cv2.cvtColor(shrink(bgr, 640)[0], cv2.COLOR_BGR2RGB)).pose_landmarks:
                p = np.array([(q.x * w, q.y * h) for q in lm])
                hip, neck, head = (p[23] + p[24]) / 2, (p[11] + p[12]) / 2, p[:11].mean(0)
                # 옆모습이면 귀 사이나 어깨 폭이 좁게 보이므로 여러 길이 가운데 가장 긴 것으로 얼굴 폭을 어림한다
                face = max(1.3 * np.linalg.norm(p[7] - p[8]), 0.45 * np.linalg.norm(p[11] - p[12]), 0.6 * np.linalg.norm(head - neck))
                out.append((*hip, float(1.3 * np.linalg.norm(head - hip)), *head, float(face)))
            return out
        for d in self._graph.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).detections or []:
            loc = d.location_data
            hip, rim = (np.array([k.x * w, k.y * h]) for k in loc.relative_keypoints[:2])
            b = loc.relative_bounding_box
            out.append((*hip, float(np.linalg.norm(rim - hip)),
                        (b.xmin + b.width / 2) * w, (b.ymin + b.height / 2) * h, b.width * w))
        return out

    def close(self):
        (self._fast or self._graph).close()


def seen_box(body, shape, margin):
    """보이는 관절과 머리, 어깨를 넉넉히 감싸는 상자 (x0, y0, x1, y1)."""
    ok = body.visibility >= VISIBLE
    ok[[0, 11, 12]] = True          # 손만 보인다고 틀이 손으로 쪼그라들지 않게 한다
    p = body.points[ok, :2]
    lo, hi = p.min(0), p.max(0)
    pad = margin * max(*(hi - lo), 60)
    return clip_box((*(lo - pad), *(hi + pad)), shape)


def clip_box(b, shape):
    H, W = shape[:2]
    return int(np.clip(b[0], 0, W)), int(np.clip(b[1], 0, H)), int(np.clip(b[2], 0, W)), int(np.clip(b[3], 0, H))


def start_box(found, shape):
    """검출 결과로 잡는 첫 틀. 옆 사람이 들어오지 않게 폭은 얼굴 크기로, 아래쪽은 발까지로 잡는다."""
    x, y, r, fx, fy, fw = found
    return clip_box((fx - 1.8 * fw, fy - 1.3 * fw, fx + 1.8 * fw, max(y + 1.1 * r, fy + 3 * fw)), shape)


def matches(found, body):
    """검출된 사람이 이미 따라가는 몸인지. 상반신만 보이면 골반 추정이 부정확해 얼굴도 본다."""
    hx, hy, r, fx, fy, fw = found
    p = body.points[:, :2]
    return bool(np.hypot(*(p[[23, 24]].mean(0) - (hx, hy))) < 0.3 * r
                or np.hypot(*(p[0] - (fx, fy))) < 0.8 * max(fw, 1))


def jumped(before, now):
    """머리와 어깨가 앞 장면의 자리에서 어깨 폭 넘게 옮겨 갔는지."""
    p, q = before.points[[0, 11, 12], :2], now.points[[0, 11, 12], :2]
    size = max(np.linalg.norm(p[1] - p[2]), np.linalg.norm(p[0] - p[1:].mean(0)), 20)
    return bool(np.linalg.norm(p - q, axis=1).mean() > size)


def same_body(a, b):
    """두 추적기가 같은 사람에 붙었는지."""
    ok = (a.visibility >= VISIBLE) & (b.visibility >= VISIBLE)
    if ok.sum() < 5:
        return False
    size = max(np.ptp(a.points[ok, :2], axis=0).max(), np.ptp(b.points[ok, :2], axis=0).max(), 1)
    return bool(np.linalg.norm(a.points[ok, :2] - b.points[ok, :2], axis=1).mean() < 0.12 * size)


def clothes(bgr, body):
    """윗옷 색 분포. 나갔다 돌아온 사람을 알아보는 데 쓴다. 몸통이 안 보이면 None."""
    p, v = body.points[:, :2], body.visibility
    if min(v[11], v[12]) < VISIBLE:
        return None
    a, b = p[11], p[12]
    low = p[[23, 24]].mean(0) if min(v[23], v[24]) >= VISIBLE else (a + b) / 2 + (0, 0.8 * np.linalg.norm(a - b))
    x0, y0, x1, y1 = clip_box((min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), low[1]), bgr.shape)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None
    hsv = cv2.cvtColor(cv2.resize(bgr[y0:y1, x0:x1], (48, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    # 색이 옅으면 색상 값이 의미가 없으므로 밝기로 나눈다
    color = cv2.calcHist([hsv], [0, 1], (hsv[..., 1] > 50).astype(np.uint8), [12, 3], [0, 180, 50, 256]).ravel()
    gray = cv2.calcHist([hsv], [2], (hsv[..., 1] <= 50).astype(np.uint8), [8], [0, 256]).ravel()
    h = np.concatenate([color, gray])
    return h / max(h.sum(), 1)


def alike(a, b):
    """두 색 분포의 겹치는 정도(0~1)."""
    return float(np.minimum(a, b).sum())


def spot(body):
    """몸이 있는 자리 (어깨 가운데 x, y, 크기)."""
    return (*body.points[[11, 12], :2].mean(0), shoulder(body))


def stranger(before, look, now, bgr, scale=None, wait=0.0):
    """추적기가 다른 사람에게 옮겨 붙었는지. 크기, 옮겨 간 거리, 윗옷 색을 합쳐서 본다.

    하나가 크게 다르거나, 조금씩 모두 다르면 다른 사람이다. scale: 평소 어깨 크기, wait: 놓친 시간(초).
    """
    scale = scale or shoulder(before)
    size = abs(np.log(shoulder(now) / scale)) / np.log(1.8)
    move = np.linalg.norm((now.points[[11, 12], :2] - before.points[[11, 12], :2]).mean(0)) / scale / (1.5 + 4.5 * min(wait, 1.0))
    color = clothes(bgr, now)
    dress = 0.3 if look is None or color is None else max((0.75 - alike(look, color)) / 0.4, 0.0)
    return bool(max(size, dress) > 1 or size + move + dress > 1.6)


def same_place(a, b):
    """두 자리(spot)가 같은 사람의 것인지."""
    return bool(0.6 < b[2] / a[2] < 1.7 and np.hypot(b[0] - a[0], b[1] - a[1]) < 1.2 * max(a[2], b[2]))


class Names:
    """사람 번호. 잠깐 놓친 사람이 같은 자리에서 다시 잡히거나, 나간 사람과 옷 색이 뚜렷이 같으면 같은 번호를 준다."""

    BLINK = 8.0             # 같은 자리에서 다시 잡히면 같은 사람으로 보는 시간(초)

    def __init__(self):
        self.next, self.gone = 1, {}          # 번호 -> (옷 색, 나간 시각, 자리)

    def leave(self, number, look, now, place=None):
        if look is not None or place is not None:
            self.gone[number] = look, now, place

    def _here(self, look, now, place):
        for n, (color, left, was) in sorted(self.gone.items(), key=lambda g: -g[1][1]):
            if (was is not None and now - left < self.BLINK and same_place(was, place)
                    and (look is None or color is None or alike(look, color) > 0.2)):      # 옷이 전혀 다르면 다른 사람이다
                return n
        return None

    def give(self, look, now, place=None):
        self.gone = {n: g for n, g in self.gone.items() if now - g[1] < REMEMBER}
        if place is not None and (n := self._here(look, now, place)) is not None:
            del self.gone[n]
            return n
        score = sorted(((alike(look, g[0]), n) for n, g in self.gone.items() if g[0] is not None), reverse=True) if look is not None else []
        if score:
            if score[0][0] > 0.6 and (len(score) == 1 or score[0][0] - score[1][0] > 0.15):
                del self.gone[score[0][1]]
                return score[0][1]
        self.next += 1
        return self.next - 1


class _Slot:
    """한 사람을 따라가는 추적기 묶음. 만드는 데 시간이 걸려 떠난 뒤에도 다시 쓴다."""

    def __init__(self, complexity, mirrored):
        self.pose = MediaPipePose(mirrored)
        self.crop = {s: _HandCrop(complexity, mirrored) for s in ARMS}
        self.clear()

    def clear(self):
        self.id, self.body, self.box, self.missed, self.look, self.age = 0, None, None, 0, None, 0
        self.seen, self.odd, self.wrong, self.scale, self.other = None, 0, 0, None, None       # wrong: 다른 사람을 잡아 버린 횟수, scale: 평소 어깨 크기, other: 그 사람의 자리

    def track(self, bgr):
        x0, y0, x1, y1 = self.box
        if x1 - x0 < 32 or y1 - y0 < 32:
            return None
        part, k = shrink(bgr[y0:y1, x0:x1], 640)
        body = self.pose(part)
        if body is not None:
            body.points[:, :2] = body.points[:, :2] / k + (x0, y0)
        return body

    def frame(self, shape):
        """자르는 틀. 추적이 이어지도록 사람이 틀에 잘 들어 있는 동안은 바꾸지 않는다."""
        need, wide = seen_box(self.body, shape, 0.1), seen_box(self.body, shape, 0.35)
        b = self.box
        fits = b is not None and all((need[0] >= b[0], need[1] >= b[1], need[2] <= b[2], need[3] <= b[3]))
        if not fits or (b[2] - b[0]) * (b[3] - b[1]) > 2.5 * (wide[2] - wide[0]) * (wide[3] - wide[1]):
            self.box = wide

    def close(self):
        self.pose.close()
        for c in self.crop.values():
            c.hands.close()


def join_hands(per_person, whole, limit, bodies=()):
    """사람별 손과 전체 화면에서 찾은 손을 합친다. 같은 손은 하나만 남긴다."""
    out = []
    for number, hands in per_person:
        for d in hands:
            if not any(same_hand(d, o) for o in out):
                d.person = number
                out.append(d)
    for d in whole:
        if len(out) < limit and not any(same_hand(d, o) for o in out):
            d.person = 0
            near = []
            for b in bodies:                # 손목이 가까우면 그 사람의 손이다
                for side, arm in ARMS.items():
                    gap = np.linalg.norm(b.points[arm[2], :2] - d.points[0, :2])
                    if (b.visibility[arm[2]] >= VISIBLE and gap < palm_size(d.points)
                            and not any(o.person == b.id and o.side == side for o in out)):
                        near.append((gap, b.id, side))
            if near:
                _, d.person, d.side = min(near)
            out.append(d)
    return out


class PeopleAndHands:
    """장면 하나에서 (손 목록, 몸 목록)을 구한다. 추적기들을 동시에 돌린다."""

    def __init__(self, complexity=1, mirrored=True, body=True, people=4, limit=None):
        self.use_body, self.people, self.max_hands = body, people, max(2 * people, 2)
        self._args = complexity, mirrored
        self._whole = MediaPipeHands(self.max_hands, complexity, mirrored)
        self._finder = PersonFinder()
        self._slots, self._spare = [], [_Slot(*self._args)]
        self._pool = ThreadPoolExecutor(12)
        self._search, self._waiting, self._making, self._n = None, [], None, 0
        self._names, self._free = Names(), False
        self.choice, self._ids = Choice(limit), set()

    def _drop(self, slot, t, twin=False):
        if slot.id and not twin:            # 같은 사람에게 둘이 붙었던 것이면 기억할 사람이 없다
            self._names.leave(slot.id, slot.look, t, spot(slot.body) if slot.body is not None else None)
        self._slots.remove(slot)
        slot.clear()
        self._spare.append(slot)

    def _enter(self, bgr, t):
        """검출기가 잇달아 두 번 본 새 사람에게 추적기를 붙인다."""
        if self._making and self._making.done():
            self._spare.append(self._making.result())
            self._making = None
        if self._search and self._search.done():
            new = [f for f in self._search.result() if not any(not s.missed and (s.body is None or matches(f, s.body)) for s in self._slots)]
            for s in [s for s in self._slots if s.missed]:      # 놓친 사람은 가장 가까운 검출 자리에서 이어 간다
                size = shoulder(s.body) if s.body is not None else 0
                near = [f for f in new if s.body is None or np.hypot(*(s.body.points[0, :2] - f[3:5])) < 3 * size + f[5]]
                if near and s.wrong < 3:        # 그 자리에 있는 것이 다른 사람이면 새 번호를 받게 둔다
                    f = min(near, key=lambda f: 0 if s.body is None else np.hypot(*(s.body.points[0, :2] - f[3:5])))
                    s.box = start_box(f, bgr.shape)
                    new.remove(f)
            again = [f for f in new if any(np.hypot(f[3] - g[3], f[4] - g[4]) < max(f[5], g[5]) for g in self._waiting)]
            self._search, self._waiting = None, new
            if again and len(self._slots) < self.people:
                if self._spare:
                    slot = self._spare.pop()
                    slot.box = start_box(max(again, key=lambda f: f[2]), bgr.shape)
                    self._slots.append(slot)
                elif self._making is None:
                    self._making = self._pool.submit(_Slot, *self._args)
        lost = any(s.missed for s in self._slots)
        if self._search is None and (lost or not self._slots or (self._n % 10 == 0 and len(self._slots) < self.people)):
            self._search = self._pool.submit(self._finder, bgr)

    def __call__(self, bgr, t=0.0):
        self._n += 1
        if not self.use_body:
            for s in list(self._slots):
                self._drop(s, t)
            return join_hands([], self._whole(bgr), self.max_hands), []
        self._enter(bgr, t)
        everyone = self.choice.picking              # 고르는 동안은 누구나 손으로 고를 수 있다
        wanted = {s for s in self._slots if everyone or s.id in self._ids or not s.id}
        # 고르지 않은 사람은 위치만 알면 되므로 가끔 보고, 손은 찾지 않는다
        slots = [s for s in self._slots if s in wanted or self._n % 3 == 0]
        poses = [self._pool.submit(s.track, bgr) for s in slots]
        # 손 주변을 자를 위치는 바로 앞 장면의 몸에서 얻는다. 그래야 몸과 손을 동시에 계산할 수 있다.
        jobs = [{side: self._pool.submit(s.crop[side], bgr, region) for side in ARMS
                 if s in wanted and s.body is not None and (region := hand_region(s.body, side, bgr.shape))} for s in slots]
        # 모든 손목 주변을 이미 보고 있으면 전체 화면은 가끔만 훑는다. 주인 없는 손이 있는 동안은 매번 본다.
        every = not slots or sum(map(len, jobs)) < 2 * len(wanted) or self._free or self._n % 4 == 0
        whole = []
        if every:
            part, k = shrink(bgr, 1280)
            whole = self._whole(part)
            for d in whole:
                d.points /= k
        per_person = []
        for s, pose, job in zip(slots, poses, jobs):
            crops, before, now = {k: j.result() for k, j in job.items()}, s.body, pose.result()
            stuck = False
            # 빨리 움직인 것인지 옆 사람에게 옮겨 붙은 것인지는, 그 자리에 이미 다른 사람이 있는지로 가린다
            if now is not None and before is not None and (moved := jumped(before, now)) and any(
                    o is not s and o.body is not None and same_body(o.body, now) for o in self._slots):
                now, stuck = None, True
            elif now is not None and before is not None and (moved or s.missed) and (s.wrong >= 3 and same_place(s.other, spot(now)) or stranger(
                    before, s.look, now, bgr, s.scale, t - s.seen if s.seen is not None else 0.0)):
                s.wrong, s.other = s.wrong + 1, spot(now)       # 시간이 지나 기준이 느슨해져도 그 사람은 계속 아니다
                now = None                  # 놓친 사이에 옆 사람을 잡았다. 번호를 넘기지 않고 원래 사람을 기다린다
            s.missed = 0 if now is not None else s.missed + 1
            if now is not None or s.seen is None:
                s.seen = t
            if stuck:                       # 옆 사람에게 붙었으면 원래 자리로 좁혀 떼어 낸다
                s.frame(bgr.shape)
            elif now is None and s.box is not None and s.body is not None:
                x0, y0, x1, y1 = s.box      # 틀 밖으로 빠르게 나간 것이므로 넓혀서 다시 본다
                more = 0.2 * max(x1 - x0, 0.5 * (y1 - y0))
                s.box = clip_box((x0 - more, y0 - more / 2, x1 + more, y1 + more / 2), bgr.shape)
            if now is not None:
                s.body, s.age, s.wrong = now, s.age + 1, 0
                s.scale = shoulder(now) if s.scale is None else s.scale + 0.1 * (shoulder(now) - s.scale)
                s.frame(bgr.shape)
                if s.look is None or s.age % 15 == 0:
                    look = clothes(bgr, now)
                    if look is not None and s.look is not None and alike(look, s.look) < 0.3:
                        s.odd += 1          # 조금씩 미끄러져 다른 사람에게 갔는지 1.5초쯤 지켜본다
                    else:
                        s.odd = 0
                        s.look = s.look if look is None else look if s.look is None else 0.7 * s.look + 0.3 * look
                if not s.id:
                    s.id = self._names.give(s.look, t, spot(now))
            if s in wanted and (now or before) is not None and s.id:
                per_person.append((s.id, merge_hands(crops, [], now or before)))
        for s in slots:
            twin = any(o is not s and o in self._slots and o.body is not None and s.body is not None
                       and (o.age, -o.id) > (s.age, -s.id) and same_body(o.body, s.body) for o in slots)
            if (s.missed and t - s.seen > LOST) or twin or s.odd >= 3:
                per_person = [p for p in per_person if p[0] != s.id]
                self._drop(s, t, twin)
        bodies = []
        for s in self._slots:
            if s.id and s.body is not None and s.missed == 0:
                s.body.id = s.id
                bodies.append(s.body)
        bodies.sort(key=lambda b: b.id)
        self._ids = self.choice.update(bodies, t, bgr.shape[1])
        for b in bodies:
            b.chosen = b.id in self._ids
        hands = join_hands(per_person, whole, self.max_hands, bodies)
        if len(self._ids) < len(bodies) and not everyone:       # 고르지 않은 사람의 손과 주인 모를 손은 버린다
            hands = [d for d in hands if d.person in self._ids]
        if every:
            self._free = any(d.person == 0 for d in hands)
        return hands, bodies

    def close(self):
        self._pool.shutdown()
        slots = self._slots + self._spare + ([self._making.result()] if self._making else [])
        for m in (self._whole, self._finder, *slots):
            m.close()


class BodyTracks:
    """사람 번호별 떨림 보정."""

    def __init__(self):
        self.tracks = {}

    def update(self, bodies, t, width):
        by_id = {b.id: b for b in bodies}
        for n in by_id:
            self.tracks.setdefault(n, BodyTrack())
        out = []
        for n, track in sorted(self.tracks.items()):
            b = track.update(by_id.get(n), t, width)
            if b is not None:
                b.id = n
                if n in by_id:
                    track.chosen = by_id[n].chosen
                b.chosen = track.chosen
                out.append(b)
        self.tracks = {n: tr for n, tr in self.tracks.items() if tr.body is not None}
        return out
