"""놓친 손과 몸을 마지막 자리에 남겨 둔다. 화면에 그리기만 하고, 집기나 누르기에는 쓰지 않는다."""
from dataclasses import replace

import numpy as np

from .body import ARMS, VISIBLE
from .choose import shoulder
from .tracker import palm_size


class Keep:
    LONG = 10.0         # 몸까지 안 보이면 이만큼(초) 남긴다. 몸이 보이는 동안 놓친 손은 계속 남긴다
    LEFT = 1.0          # 화면 옆으로 나간 사람은 이만큼만

    def __init__(self):
        self.clear()

    def clear(self):
        self._bodies, self._hands = {}, {}
        self.bodies, self.hands = [], []

    def update(self, hands, people, t, width):
        """이번 장면에서 놓친 것들을 self.bodies, self.hands에 둔다. 좌표는 화면 픽셀."""
        now = {b.id: b for b in people if b.visible}
        for i, b in now.items():
            self._bodies[i] = replace(b), t
        self.bodies = []
        for i, (b, seen) in list(self._bodies.items()):
            if i in now:
                continue
            x = b.points[[11, 12], 0].mean()
            out = not 0.06 * width < x < 0.94 * width
            other = any(np.linalg.norm(b.points[[11, 12], :2].mean(0) - o.points[[11, 12], :2].mean(0)) < shoulder(o.raw)
                        for o in now.values())          # 같은 사람이 다른 번호로 다시 잡힘
            if t - seen > (self.LEFT if out else self.LONG) or other:
                del self._bodies[i]
            else:
                self.bodies.append(b)
        self._keep_hands(hands, now, t)

    def _keep_hands(self, hands, now, t):
        here = [h for h in hands if h.visible]
        for h in here:
            who = h.raw.person
            self._hands[(who, h.side) if who else (0, h.id)] = replace(h), self._wrist(now.get(who), h.side), t
        fresh = {(h.raw.person, h.side) if h.raw.person else (0, h.id) for h in here}
        self.hands = []
        for key, (h, wrist, seen) in list(self._hands.items()):
            if key in fresh:
                continue
            who, points = key[0], h.points
            if who in now:
                moved = self._wrist(now[who], h.side)
                if wrist is not None and moved is not None:     # 몸이 움직이면 손도 손목을 따라간다
                    points = points + np.append(moved - wrist, 0)
            size, mid = palm_size(points), points[[0, 5, 17], :2].mean(0)
            again = any(np.linalg.norm(o.points[[0, 5, 17], :2].mean(0) - mid) < size
                        or (not who and o.side == h.side and o.id > h.id) for o in here)
            if again or (who not in now and (t - seen > self.LONG or (who and who not in self._bodies))):
                del self._hands[key]
            else:
                self.hands.append(replace(h, points=points))

    @staticmethod
    def _wrist(body, side):
        if body is None:
            return None
        i = ARMS[side][2]
        return body.points[i, :2].copy() if body.raw.visibility[i] >= VISIBLE else None
