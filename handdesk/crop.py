"""찍은 화면에서 저장할 범위를 고른다. 고른 곳은 밝게, 나머지는 어둡게 보인다.

모서리나 변을 잡고 끌기: 늘리고 줄이기 · 안쪽을 잡고 끌기: 옮기기 · 바깥(처음에는 아무 데나)에서 끌기: 새로 고르기
"""
import cv2
import numpy as np

from .hud import CYAN, WHITE, text


class Crop:
    GRIP, LEAST = 0.026, 0.02       # 변을 잡는 폭, 가장 작은 범위(화면 폭의 비율)
    OPENING = 0.08                  # 손가락을 떼기 시작하면 더 움직이지 않는다(pen.Pen과 같은 뜻)

    def __init__(self, picture):
        self.picture, self.dark = picture, cv2.convertScaleAbs(picture, alpha=0.35)
        h, w = picture.shape[:2]
        self.size, self.box, self.view = (w, h), np.array([0, 0, w, h], float), picture.copy()
        self._held, self._was, self._drawn = None, {}, None

    @property
    def rect(self):
        """고른 범위 (x0, y0, x1, y1), 화소."""
        return tuple(int(round(v)) for v in self.box)

    @property
    def result(self):
        x0, y0, x1, y1 = self.rect
        return self.picture[y0:y1, x0:x1].copy()

    def whole(self):
        self.box, self._held = np.array([0, 0, *self.size], float), None

    def _grip(self, p):
        """p를 잡으면 움직일 변들 (왼, 위, 오른, 아래). 안쪽이면 모두, 새로 그릴 자리면 None."""
        near, (x0, y0, x1, y1) = self.GRIP * self.size[0], self.box
        if not (x0 - near < p[0] < x1 + near and y0 - near < p[1] < y1 + near):
            return None
        side = np.array([abs(p[0] - x0), abs(p[1] - y0), abs(p[0] - x1), abs(p[1] - y1)])
        on = side < near
        for a, b in ((0, 2), (1, 3)):               # 범위가 작아 양쪽이 다 가까우면 더 가까운 쪽
            if on[a] and on[b]:
                on[b if side[a] <= side[b] else a] = False
        if on.any():
            return on
        return None if self.rect == (0, 0, *self.size) else np.ones(4, bool)

    def update(self, fingers, t, busy=()):
        by_id = {f.id: f for f in fingers}
        if self._held:
            i, sides, start, box, low = self._held
            f = by_id.get(i)
            if f is None or not f.pinching:
                self._held = None
            else:
                gap = getattr(f, "gap", getattr(f, "pinch_ratio", 0.0))
                self._held[4] = low = min(low, gap)
                if f.visible and gap <= low + self.OPENING:
                    self._drag(np.array(f.cursor, float)[:2], sides, start, box)
        else:
            for f in fingers:
                if f.pinching and self._was.get(f.id) is False and f.id not in busy and getattr(f, "ready", True):
                    p = np.clip(np.array(f.cursor, float)[:2], 0, self.size)
                    self._held = [f.id, self._grip(p), p, self.box.copy(), 1.0]
                    break
        self._was = {f.id: f.pinching for f in fingers}

    def _drag(self, p, sides, start, box):
        size, least = np.array(self.size, float), self.LEAST * self.size[0]
        p = np.clip(p, 0, size)
        if sides is None:                           # 새로 고르기
            if np.abs(p - start).max() > least:
                lo, hi = np.minimum(p, start), np.maximum(p, start)
                hi = np.maximum(hi, np.minimum(lo + least, size))
                self.box = np.r_[np.minimum(lo, hi - least), hi]
        elif sides.all():                           # 옮기기
            move = np.clip(p - start, -box[:2], size - box[2:])
            self.box = box + np.r_[move, move]
        else:
            new = box + np.where(sides, np.r_[p - start, p - start], 0)
            for a, b, most in ((0, 2, size[0]), (1, 3, size[1])):
                if sides[a]:
                    new[a] = np.clip(new[a], 0, box[b] - least)
                if sides[b]:
                    new[b] = np.clip(new[b], box[a] + least, most)
            self.box = new

    def refresh(self):
        """범위가 바뀌었으면 view를 다시 그리고 바뀐 상자를 돌려준다."""
        now = self.rect
        if now == self._drawn:
            return None
        w, h = self.size
        m = int(0.02 * w) + 4
        x0, y0, x1, y1 = now
        if self._drawn is None:
            box = (0, 0, w, h)
        else:
            o = self._drawn
            box = (max(min(x0, o[0]) - m, 0), max(min(y0, o[1]) - m, 0), min(max(x1, o[2]) + m, w), min(max(y1, o[3]) + m, h))
        a, b, c, d = box
        self.view[b:d, a:c] = self.dark[b:d, a:c]
        self.view[y0:y1, x0:x1] = self.picture[y0:y1, x0:x1]
        thick = max(int(w / 640), 2)
        cv2.rectangle(self.view, (x0, y0), (x1 - 1, y1 - 1), WHITE, thick)
        for x in (x0, (x0 + x1) // 2, x1 - 1):
            for y in (y0, (y0 + y1) // 2, y1 - 1):
                if (x, y) != ((x0 + x1) // 2, (y0 + y1) // 2):
                    cv2.circle(self.view, (x, y), 4 * thick, CYAN, -1, cv2.LINE_AA)
        px, cx, cy = max(int(w / 75), 12), (x0 + x1) // 2, int(max(y1 - 0.022 * w, y0 + 0.012 * w))
        half = int(3.2 * px)
        if x1 - x0 > 2 * half + 4 * thick and y1 - y0 > 4 * px:         # 아주 작게 고르면 글씨가 그림을 가리므로 뺀다
            cv2.rectangle(self.view, (cx - half, cy - int(0.8 * px)), (cx + half, cy + int(0.8 * px)), (40, 30, 20), -1)
            text(self.view, f"{x1 - x0} × {y1 - y0}", (cx, cy), px, CYAN, True)
        self._drawn = now
        return box
