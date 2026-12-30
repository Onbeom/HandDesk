"""여러 사람 가운데 누구를 추적할지 고른다. 그리기와 카메라를 모르는 순수 로직이다.

몇 명(limit)만 정하면 카메라에 가깝고 가운데 있는 사람부터 고른다. 한번 고른 사람은 나갈 때까지 바꾸지 않아
옆으로 누가 지나가도 넘어가지 않고, 나갔다 돌아오면 그사이 들어온 사람에게서 자리를 되찾는다. 고르지 않은 사람이 손을 머리 위로 1초 들면 들어온다.
직접 고르기(picking)에서는 화면 속 얼굴을 집거나 눌러 넣고 뺀다.
"""
import numpy as np

SEEN = 0.5                  # 관절이 보인다고 치는 기준(body.VISIBLE과 같음)


def shoulder(body):
    p = body.points[:, :2]
    return max(np.linalg.norm(p[11] - p[12]), np.linalg.norm(p[0] - (p[11] + p[12]) / 2), 1.0)


def raised(body):
    """한 손이라도 머리 위로 들었는지."""
    v, y = body.visibility, body.points[:, 1]
    top = y[0] - 0.25 * shoulder(body)
    return bool(any(v[w] >= SEEN and y[w] < top for w in (15, 16)))


class Choice:
    FRONT = 0.11                                   # 어깨 폭이 화면의 이만큼은 되어야 자리의 주인으로 본다(뒤에 앉은 사람 제외)
    LEAVE, RAISE, FORGET = 6.0, 1.0, 60.0          # 자리를 비우기까지, 손을 들고 있어야 하는, 고른 사람을 기다리는 시간(초)

    def __init__(self, limit=None):
        self.picking = False
        self.set(limit)

    def set(self, limit):
        """limit: 사람 수. None이면 모두."""
        self.limit, self.picked, self.picking = limit, None, False
        self.ids, self._seen, self._up = [], {}, {}
        self._own, self._big = set(), {}        # 자리의 주인(처음 고른 사람), 대신 앉은 사람보다 훨씬 크게 보이기 시작한 시각

    def pick(self, bodies):
        """직접 고르기를 시작한다. 지금 추적 중인 사람은 고른 상태로 둔다."""
        self.picked = {b.id for b in bodies if b.id in self.ids}
        self.picking = True

    def done(self):
        self.picking = False
        if not self.picked:                 # 아무도 안 골랐으면 모두로 돌아간다
            self.set(None)

    def tap(self, point, bodies):
        """화면의 한 점을 눌러 그 사람을 넣거나 뺀다. 바뀐 사람 번호 또는 None."""
        near = [(np.linalg.norm(b.points[0, :2] - point) / max(shoulder(b), 40), b.id) for b in bodies]
        if not self.picking or not near or min(near)[0] > 0.9:
            return None
        n = min(near)[1]
        self.picked ^= {n}
        return n

    @property
    def label(self):
        return "직접 고름" if self.picked is not None else "모두" if self.limit is None else f"{self.limit}명"

    def update(self, bodies, t, width):
        """지금 추적할 사람 번호. bodies는 화면에서 찾은 모든 사람."""
        here = {b.id: b for b in bodies}
        for n in here:
            self._seen[n] = t
        if self.picked is not None:
            if not self.picking and all(t - self._seen.get(n, t) > self.FORGET for n in self.picked):
                self.set(None)              # 고른 사람이 모두 떠난 지 오래면 모두로 돌아간다
            else:
                self.ids = sorted(self.picked)
                return set(self.ids)
        if self.limit is None:
            self.ids = sorted(here)
            return set(self.ids)
        self.ids = [n for n in self.ids if t - self._seen.get(n, -1e9) <= self.LEAVE]

        def near(n):                # 크게(가깝게) 보이고 가운데 있을수록 크다
            b = here.get(n)
            return -1.0 if b is None else shoulder(b) / width - 0.15 * abs(b.points[[0, 11, 12], 0].mean() / width - 0.5)

        self._up = {n: self._up.get(n, t) for n, b in here.items() if raised(b)}
        for n in [n for n, since in self._up.items() if n not in self.ids and t - since >= self.RAISE]:
            if len(self.ids) >= self.limit:
                # 지금 손을 들고 있지 않은 사람 가운데 가장 멀리 있는 사람과 바꾼다
                rest = [m for m in self.ids if m not in self._up]
                if not rest:
                    continue
                self.ids.remove(min(rest, key=near))
            self.ids.append(n)
            self._keep(n)

        def size(n):
            return shoulder(here[n]) / width if n in here else 0.0

        spare = sorted((m for m in self.ids if m not in self._own), key=size)      # 주인이 없는 동안 대신 앉은 사람
        self._big = {n: self._big.get(n, t) for n in here if n not in self.ids and spare and size(n) > 1.6 * max(size(spare[0]), 0.02)}
        for n in sorted((n for n in here if n not in self.ids), key=near, reverse=True):
            if len(self.ids) >= self.limit and spare and (n in self._own or t - self._big.get(n, t) >= self.RAISE):
                self.ids.remove(spare.pop(0))
                self._keep(n)
            if len(self.ids) < self.limit:
                self.ids.append(n)
                if len(self._own) < self.limit and size(n) >= self.FRONT:
                    self._own.add(n)
        return set(self.ids)

    def _keep(self, n):
        """n을 자리의 주인으로 삼는다. 넘치면 지금 앉아 있지 않은 옛 주인을 지운다."""
        self._own.add(n)
        for m in sorted(self._own - set(self.ids) - {n}, key=lambda m: self._seen.get(m, -1e9)):
            if len(self._own) > self.limit:
                self._own.discard(m)
        self._own &= set(self.ids) | {n} if len(self._own) > self.limit else self._own
