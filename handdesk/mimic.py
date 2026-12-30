"""사람 한 명의 두 팔을 로봇이 따라 하게 한다. 추적 결과가 들어올 때 목표를 정하고, 짧은 간격으로 조금씩 움직인다.

버튼 없이 항상 따라 한다. 왼팔은 왼팔이, 오른팔은 오른팔이.
안 보이는 팔은 마지막으로 본 자세에서 멈추고, 다시 보이면 속도 제한 안에서 천천히 따라붙는다.
"""
import math
from dataclasses import replace

import numpy as np

from .arm import OPEN, SIDES, Aim, Solver, cross, gaps, seed, slope, turned, unit
from .filters import OneEuro

JOINTS = {"left": (11, 13, 15), "right": (12, 14, 16)}
UPRIGHT = np.array([0, 1.0, 0])


class Reach:
    """사람 손끝의 자리를 로봇 집게 끝의 자리로 옮긴다.

    두 어깨의 가운데를 기준으로 두 팔에 같은 배율을 쓴다. 그래서 내 두 손끝이 만나면 두 집게도 만난다.
    """

    def __init__(self, robot):
        poses = {s: robot.arms[s].pose(np.zeros(7)) for s in SIDES}
        self.middle = (poses["left"].shoulder + poses["right"].shoulder) / 2
        self.shoulder = {s: p.shoulder for s, p in poses.items()}
        p = poses["left"]
        self.arm = np.linalg.norm(p.elbow - p.shoulder) + np.linalg.norm(p.wrist - p.elbow)
        self.hand = np.linalg.norm(p.tip - p.wrist)
        self.scale, self._n = 1.0, 0

    def learn(self, length, dt):
        """length: 어깨부터 손끝까지 잰 사람 팔 길이(미터). 처음 몇 장면은 평균, 그 뒤에는 천천히 고친다."""
        self._n += 1
        k = float(np.clip((self.arm + self.hand) / max(length, 1e-3), 0.7, 1.2))
        self.scale += max(1 / self._n, min(dt / 10, 1.0)) * (k - self.scale)

    def __call__(self, side, tip, way):
        """tip: 어깨 가운데에서 본 손끝(로봇 축, 미터). way: 손이 뻗은 방향. 팔이 닿는 데까지만 보낸다."""
        want = self.middle + self.scale * tip
        arm = want - self.hand * way - self.shoulder[side]
        long = np.linalg.norm(arm)
        return want - max(0.0, 1 - 0.985 * self.arm / max(long, 1e-6)) * arm


class Reader:
    """3D 창과 같은 좌표(x 사람의 왼쪽, y 위, z 카메라 쪽)의 사람을 로봇이 따라 할 방향과 집게 끝 자리로 바꾼다."""

    CALM = 0.8, 2.5         # 손끝 자리의 떨림을 줄이는 세기(OneEuro)

    def __init__(self, robot=None):
        """robot을 주지 않으면 방향만 구한다."""
        self.up, self._t, self._jaw, self._grip, self._on, self._calm, self._odd = UPRIGHT, None, {}, {}, {}, {}, {}
        self.reach, self._way = Reach(robot) if robot else None, {}

    def _frame(self, p, t):
        """몸통 기준 축. 행이 로봇의 앞, 왼쪽, 위."""
        j, ok = p["joints"].astype(float), p["seen"]
        neck = (j[11] + j[12]) / 2
        if ok[23] and ok[24]:           # 카메라가 기울어 있어도 되도록 몸통 방향을 천천히 익힌다
            way = unit(neck - (j[23] + j[24]) / 2)
            if way @ UPRIGHT > math.cos(math.radians(35)):
                dt = min(t - self._t, 0.2) if self._t is not None else 0.2
                self.up = unit(self.up + dt / 4 * (way - self.up))
        self._t = t
        left = unit(j[11] - j[12])
        front = unit(cross(left, self.up))
        return np.array([front, left, cross(front, left)])

    def _steady(self, key, way, t):
        """방향의 떨림을 줄인다. 천천히 움직일 때만 세게 걸려 빠른 동작은 늦어지지 않는다."""
        f = self._calm.get(key)
        if f is None or t - f.t > 0.5:
            f = self._calm[key] = OneEuro(0.8, 1.6)
        elif f.x[0] @ way < 0.7:                    # 한순간에 45도 넘게 튀면 0.2초 이어질 때만 믿는다
            if t - self._odd.setdefault(key, t) < 0.2:
                return unit(f.x[0])
        else:
            self._odd.pop(key, None)
        return unit(f(way[None], t)[0])

    def _tip(self, side, h, wrist, middle, frame, t):
        """떨림을 줄인 손끝 자리(어깨 가운데 기준, 로봇 축). 손을 놓쳤으면 마지막 손 모양을 손목에 붙인 자리다."""
        x = frame @ (wrist + (h[4] + h[8]).astype(float) / 2 - h[0] - middle)
        key = side, "tip"
        f = self._calm.get(key)
        if f is None or t - f.t > 0.5:
            f = self._calm[key] = OneEuro(*self.CALM)
        elif np.linalg.norm(f.x[0] - x) > 0.25:     # 한순간에 크게 튀면 0.2초 이어질 때만 믿는다
            if t - self._odd.setdefault(key, t) < 0.2:
                return f.x[0]
        else:
            self._odd.pop(key, None)
        return f(x[None], t)[0]

    def _hand(self, side, h, frame, t):
        """(손이 뻗은 방향, 집게가 벌어지는 방향, 벌어진 정도 0~1)."""
        h = h.astype(float)
        ahead, across = unit(h[9] - h[0]), h[5] - h[17]
        palm = unit(cross(ahead, across) if side == "left" else cross(across, ahead))      # 손바닥이 보는 쪽
        thumb = cross(palm, ahead)
        mine = np.array([ahead, thumb, palm])
        size = np.linalg.norm(h[9] - h[0])
        tips = h[8] - h[4]
        wide = min(np.linalg.norm(tips), np.linalg.norm(h[12] - h[4])) / max(size, 1e-6)
        reach = unit(ahead + unit((h[4] + h[8]) / 2 - h[0]))
        # 손가락을 모으면 벌어지는 방향을 알 수 없으므로, 벌리고 있을 때의 방향을 손바닥 기준으로 기억한다
        jaw = self._jaw.get(side, np.array([0.3, 0, -1.0]))
        if wide > 0.5:
            jaw = self._jaw[side] = jaw + 0.15 * (mine @ unit(tips) - jaw)
        jaw = jaw @ mine
        jaw = unit(jaw - (jaw @ reach) * reach)
        f = self._grip.setdefault(side, OneEuro(2.0, 1.0))
        grip = float(f(np.array([np.clip((wide - 0.3) / 0.7, 0, 1)]), t)[0])
        return frame @ reach, frame @ jaw, grip

    def _visible(self, p, side, e, w, hand):
        """팔을 따라 해도 되는지. 기준값 근처에서 켜졌다 꺼졌다 하지 않게, 한 번 보이면 더 낮은 값까지 믿는다."""
        vis = p.get("vis")
        if vis is None:
            vis = p["seen"].astype(float)
        elbow, wrist = vis[e], 1.0 if hand else vis[w]
        low = 0.25 if self._on.get(side) else 0.5
        self._on[side] = bool(wrist >= low and elbow >= (0.1 if hand else low))     # 손이 보이면 팔꿈치는 추정값도 쓸 만하다
        return self._on[side]

    def __call__(self, p, t):
        """({side: Aim 또는 None}, {side: 벌어진 정도})."""
        aims, grips = dict.fromkeys(SIDES), {}
        j, ok = p["joints"].astype(float), p["seen"]
        if p.get("old") or not (ok[11] and ok[12]):
            return aims, grips
        dt = min(t - self._t, 0.2) if self._t is not None else 0.0
        frame, middle = self._frame(p, t), (j[11] + j[12]) / 2
        for side, (s, e, w) in JOINTS.items():
            name = side.capitalize()
            hand = name in p.get("fresh", p["hands"])
            if not self._visible(p, side, e, w, hand):
                continue
            aim = aims[side] = Aim(self._steady((side, "upper"), frame @ unit(j[e] - j[s]), t),
                                   self._steady((side, "fore"), frame @ unit(j[w] - j[e]), t))
            if hand:
                reach, jaw, grips[side] = self._hand(side, p["hands"][name], frame, t)
                aim.reach = self._steady((side, "reach"), reach, t)
                jaw = self._steady((side, "jaw"), jaw, t)
                aim.jaw = unit(jaw - (jaw @ aim.reach) * aim.reach)
                self._way[side] = aim.reach
            h = p["hands"].get(name)
            if self.reach and h is not None and side in self._way:
                if hand:
                    self.reach.learn(np.linalg.norm(j[e] - j[s]) + np.linalg.norm(j[w] - j[e]) + np.linalg.norm((h[4] + h[8]) / 2 - h[0]), dt)
                aim.tip = self.reach(side, self._tip(side, h, j[w], middle, frame, t), self._way[side])
        return aims, grips


class Follower:
    """목표를 속도와 가속도 제한 안에서 매끄럽게 따라간다. 서로 가까워질수록 느려지고, 닿기 전에 멈춘다."""

    STOP, SLOW = 0.01, 0.06         # 이보다 가까워지지 않는다 / 이때부터 다가가는 속도를 줄인다(미터)
    SNAP = 15.0                     # 클수록 빨리 따라붙는다(1/초)

    def __init__(self, robot, speed=4.0):
        self.arms = robot.arms
        self.limit(speed)
        self.lower = np.concatenate([robot.arms[s].lower for s in SIDES])
        self.upper = np.concatenate([robot.arms[s].upper for s in SIDES])
        self.grip = dict.fromkeys(SIDES, 0.0)
        self.put({s: np.zeros(7) for s in SIDES})

    def limit(self, speed):
        self.speed, self.push = speed, 8 * speed

    def put(self, q):
        """이 자세에서 멈춘 상태로 시작한다."""
        self.x, self.dx = np.clip(np.concatenate([q[s] for s in SIDES]), self.lower, self.upper), np.zeros(14)
        self.blocked, self._near = False, None

    @property
    def q(self):
        return {"left": self.x[:7], "right": self.x[7:]}

    @property
    def v(self):
        return {"left": self.dx[:7], "right": self.dx[7:]}

    def _look(self, x):
        poses = {"left": self.arms["left"].pose(x[:7]), "right": self.arms["right"].pose(x[7:])}
        pairs = gaps(poses)
        return min(g[0] for g in pairs), poses, pairs

    def step(self, goal, rate, grip, dt, ease):
        """goal, rate: 관절 14개의 목표와 목표가 움직이는 속도. ease: 관절마다 속도 비율(0~1)."""
        top = self.speed * ease
        a = self.SNAP ** 2 * (goal - self.x) + 2 * self.SNAP * (rate - self.dx)
        v = np.clip(self.dx + np.clip(a, -self.push, self.push) * dt, -top, top)
        move = np.clip(self.x + v * dt, self.lower, self.upper) - self.x
        now, poses, pairs = self._near or self._look(self.x)
        close, wanted = [g for g in pairs if g[0] < self.SLOW], move
        for _ in range(2 if close else 0):          # 다가가는 성분만 줄이고 옆으로 비켜 가는 움직임은 남긴다
            for g in close:
                way = slope(poses, g)
                most = -(g[0] - self.STOP) * min(dt / 0.12, 1.0)
                if way @ move < most:
                    move = move + (most - way @ move) / max(way @ way, 1e-6) * way
        if close:
            move = move * min(1.0, float((top * dt / np.maximum(np.abs(move), 1e-12)).min()))
            move = np.clip(self.x + move, self.lower, self.upper) - self.x
        self.blocked = bool(np.abs(wanted - move).max() > 0.1 * dt)
        after = self._look(self.x + move)
        if after[0] < self.STOP and after[0] < now - 1e-6:          # 그래도 닿을 것 같으면 선다
            move, after, self.blocked = np.zeros(14), (now, poses, pairs), True
        self.x, self.dx, self._near = self.x + move, move / dt, after
        for s in SIDES:
            self.grip[s] += float(np.clip(grip[s] - self.grip[s], -0.15 * dt, 0.15 * dt))


class Mimic:
    WAIT = 6.0              # 따라 하던 사람이 사라지면 다른 사람을 따라 하기 전에 기다리는 시간(초)
    CLOSER = 0.6, 1.5       # 거리가 이 비율보다 가까운 사람이 이 시간(초) 넘게 보이면 그 사람으로 바꾼다

    def __init__(self, robot, speed=4.0):
        self.robot, self.read, self.solver = robot, Reader(robot), Solver(robot)
        self.body = Follower(robot, speed)
        self.goal = {s: np.zeros(7) for s in SIDES}
        self.grip = dict.fromkeys(SIDES, 0.0)
        self.who, self.state = None, dict.fromkeys(SIDES, False)      # 따라 하는 사람, 팔마다 지금 보이는지
        self._seen, self._ease = dict.fromkeys(SIDES, -1e9), dict.fromkeys(SIDES, 0.3)
        self._data, self._retry, self._settled, self.miss = -1e9, -1e9, -1e9, 0.0
        self._well = -1e9                   # 마지막으로 잘 맞은 시각
        self._far, self._spot, self._met = {}, None, -1e9
        self._tips = dict.fromkeys(SIDES, False)        # 집게 끝 자리까지 따라 하는 중인지
        self._hand, self._turn = dict.fromkeys(SIDES, -1e9), dict.fromkeys(SIDES, 0.3)      # 손을 본 시각, 손목의 속도 비율
        self._from, self._to, self._part, self._gap = np.zeros(14), np.zeros(14), 1.0, 0.04      # 목표를 잇는 구간
        self.count = dict(people=0, left=0, right=0, blocked=0.0, time=0.0)                    # 끝날 때 알려 줄 통계

    def put(self, q, ease=0.3):
        """실제 로봇의 지금 자세에서 다시 시작한다."""
        self.body.put(q)
        self._from, self._to, self._part = self.body.x.copy(), self.body.x.copy(), 1.0
        self.goal = {s: self.body.q[s].copy() for s in SIDES}
        self._ease = dict.fromkeys(SIDES, ease)

    @staticmethod
    def _front(p):
        """따라 하기 시작할 만한 사람인지. 카메라를 향해 있고 한 팔이라도 보여야 한다(멀리 옆모습으로 앉은 사람 제외)."""
        j = p["joints"]
        wide = np.linalg.norm(j[11, :2] - j[12, :2]) / max(np.linalg.norm(j[[11, 12]].mean(0)), 1e-6)
        return wide > 0.1 and any(p["seen"][e] and (p["seen"][w] or s.capitalize() in p.get("fresh", ())) for s, (_, e, w) in JOINTS.items())

    def _pick(self, people, t, picked=False):
        """한 사람에게 고정한다. 놓치면 같은 자리에 다시 나타날 때까지 기다린다."""
        ids = {p["id"]: p for p in people if not p.get("old")}
        at = {i: p["joints"][[11, 12]].mean(0) for i, p in ids.items()}
        self._far = {i: self._far.get(i, d) + 0.1 * (d - self._far.get(i, d)) for i, x in at.items() for d in [np.linalg.norm(x)]}
        if self.who is not None and self.who not in ids:
            for i, x in at.items():             # 번호만 바뀐 같은 사람
                a, b = np.linalg.norm(x), np.linalg.norm(self._spot)
                if x @ self._spot > 0.97 * a * b and 0.65 < a / b < 1.5:
                    self.who = i
                    break
            else:
                self._settled = t
                if t - self._met < self.WAIT:
                    return None
        front = ids if picked else {i: p for i, p in ids.items() if i == self.who or self._front(p)}
        if self.who in ids:
            near = min(front, key=self._far.get)
            if self._far[near] > self.CLOSER[0] * self._far[self.who]:
                self._settled = t
            if t - self._settled <= self.CLOSER[1]:
                self._spot, self._met = at[self.who], t
                return ids[self.who]
        best = min(front, key=self._far.get) if front else None
        if best is not None:
            self.count["people"] += 1
            self._spot, self._met = at[best], t
            self.read, self._seen = Reader(self.robot), dict.fromkeys(SIDES, -1e9)       # 새 사람은 천천히 따라붙는다
        elif self.who is None:
            return None
        self.who, self._settled = best, t
        return ids.get(best)

    def update(self, data, t):
        """추적 결과(Placer의 출력)가 올 때마다 부른다."""
        if t - self._data < 0.3:
            self._gap += 0.1 * (t - self._data - self._gap)
        self._data = t
        p = self._pick(data["people"], t, data.get("picked", False))
        aims, grips = self.read(p, t) if p else (dict.fromkeys(SIDES), {})
        for s in SIDES:
            if aims[s] is not None:
                if t - self._seen[s] > 1.0:
                    self._ease[s] = 0.3         # 오래 놓쳤다가 다시 보이면 천천히 시작한다
                if (aims[s].tip is not None) != self._tips[s]:
                    self._tips[s], self._ease[s] = aims[s].tip is not None, min(self._ease[s], 0.3)      # 손을 처음 봤을 때도
                self._seen[s], self.state[s] = t, True
            elif self.state[s] and t - self._seen[s] > 0.3:     # 안 보이면 마지막으로 본 자세까지만 가서 멈춘다
                self.state[s] = False
                self.count[s] += 1
        for s, g in grips.items():
            self.grip[s] = g * OPEN
            if t - self._hand[s] > 0.4:
                self._turn[s] = 0.25            # 손이 새로 보이면 손목만 천천히 돌려 맞춘다
            self._hand[s] = t
        if any(a is not None for a in aims.values()):
            self._solve(aims, t)

    def _solve(self, aims, t):
        goal, self.miss = self.solver.solve(self.goal, aims, 4)
        if self.miss <= 0.35:
            self._well = t
        if t - self._well > 0.15 and t - self._retry > 0.4:     # 막다른 자세에 걸렸으면 다른 출발점에서도 풀어 본다
            self._retry = t
            plain = {s: a and replace(a, tip=None) for s, a in aims.items()}       # 팔이 뒤집힌 자세로 자리만 맞추지 않게 방향부터 맞춘다
            off = [s for s in SIDES if aims[s] is not None and self.solver.left[s] > 0.4 * self.miss]       # 잘 맞은 팔은 건드리지 않는다
            for k in range(2):
                start = {s: seed(self.robot.arms[s], aims[s])[k] if s in off else goal[s] for s in SIDES}
                other, miss = self.solver.solve(self.solver.solve(start, plain, 12)[0], aims, 6)
                if miss < 0.5 * self.miss:
                    goal, self.miss = other, miss
        flip = {s: turned(self.robot.arms[s], goal[s], aims[s]) for s in SIDES}
        if any(q is not None for q in flip.values()):
            goal, self.miss = self.solver.solve({s: goal[s] if flip[s] is None else flip[s] for s in SIDES}, aims, 8)
            for s in SIDES:
                if flip[s] is not None:
                    self._turn[s] = 0.25        # 갑자기 확 돌지 않게
        self.goal = goal
        self._from, self._part = self._target()[0], 0.0
        self._to = np.concatenate([goal[s] for s in SIDES])

    def _target(self):
        """지금 순간의 목표와 그 속도. 장면 사이를 곧게 이어 장면마다 멈칫하지 않게 한다."""
        long = float(np.clip(1.25 * self._gap, 0.02, 0.2))
        k = min(self._part / long, 1.0)
        return self._from + k * (self._to - self._from), (self._to - self._from) / long if k < 1 else np.zeros(14)

    def step(self, t, dt):
        """시간을 dt만큼 흘린다."""
        if t - self._data > 0.5:                # 추적 결과가 끊기면 마지막 목표에서 멈춘다
            self.state = dict.fromkeys(SIDES, False)
        while dt > 1e-6:
            d = min(dt, 0.0125)
            for s in SIDES:
                self._ease[s], self._turn[s] = min(self._ease[s] + d / 2, 1.0), min(self._turn[s] + d, 1.0)
            goal, rate = self._target()
            self.body.step(goal, rate, self.grip, d, np.concatenate(
                [np.r_[np.full(4, self._ease[s]), np.full(3, min(self._ease[s], self._turn[s]))] for s in SIDES]))
            self._part += d
            self.count["time"] += d
            self.count["blocked"] += d * self.body.blocked
            dt -= d
