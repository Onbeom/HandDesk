"""사람 팔 동작을 OpenArm v1.0 양팔(한 팔 7축 + 집게)의 관절 각도로 옮긴다.

로봇 좌표는 URDF와 같이 x 앞, y 왼쪽, z 위(미터)다. 사람의 왼팔은 로봇의 왼팔이 따라 한다.
손끝(엄지와 검지 가운데)을 알면 집게 끝을 그 자리로 보내고, 팔 모양은 위팔과 아래팔의 방향을 참고만 한다.
손끝을 모르면 위팔, 아래팔, 손의 "방향"만 옮긴다. 화면이나 ROS는 모른다.
"""
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .filters import OneEuro

HOME = Path(__file__).resolve().parent.parent / "models" / "openarm_description"
URDF = HOME / "assets/robot/openarm_v1.0/urdf/example/v1.urdf"
SIDES = "left", "right"
OPEN = 0.044                # 집게 손가락 하나가 벌어지는 최대 길이


def rotation(axis, angle):
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    k = 1 - c
    return np.array([[c + x * x * k, x * y * k - z * s, x * z * k + y * s],
                     [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
                     [z * x * k - y * s, z * y * k + x * s, c + z * z * k]])


def cross(a, b):            # np.cross는 작은 벡터에서 느리다
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def _origin(e):
    o = e.find("origin")
    m = np.eye(4)
    if o is not None:
        r, p, y = map(float, o.get("rpy", "0 0 0").split())
        m[:3, :3] = rotation((0, 0, 1), y) @ rotation((0, 1, 0), p) @ rotation((1, 0, 0), r)
        m[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return m


@dataclass
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float = 0.0
    upper: float = 0.0


class Robot:
    """URDF에서 읽은 관절 구조."""

    def __init__(self, urdf=URDF):
        text = Path(urdf).read_text() if "<robot" not in str(urdf) else urdf
        root = ET.fromstring(text)
        self.joints, self.visuals = [], []
        for j in root.findall("joint"):
            axis, limit = j.find("axis"), j.find("limit")
            self.joints.append(Joint(
                j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"), _origin(j),
                np.array([float(v) for v in axis.get("xyz").split()]) if axis is not None else np.zeros(3),
                *((float(limit.get("lower")), float(limit.get("upper"))) if limit is not None else ())))
        for link in root.findall("link"):
            for v in link.findall("visual"):
                mesh = v.find("geometry/mesh")
                if mesh is not None:
                    self.visuals.append((link.get("name"), _origin(v), mesh.get("filename"),
                                         np.array([float(k) for k in mesh.get("scale", "1 1 1").split()])))
        self.arms = {s: Arm(self, s) for s in SIDES}

    def chain(self, tip):
        by_child, out = {j.child: j for j in self.joints}, []
        while tip in by_child:
            out.append(by_child[tip])
            tip = by_child[tip].parent
        return out[::-1]

    def links(self, q, grip):
        """모든 부품의 자세 {이름: 4x4}. q, grip: {"left"/"right": 관절 7개 / 벌어진 길이}."""
        value = {}
        for s in SIDES:
            value.update({f"openarm_{s}_joint{i + 1}": q[s][i] for i in range(7)})
            value.update({f"openarm_{s}_finger_joint{i}": grip[s] for i in (1, 2)})
        out = {"world": np.eye(4)}
        for j in self.joints:                   # URDF는 부모가 먼저 나온다
            m = out[j.parent] @ j.origin
            v = value.get(j.name, 0.0)
            if j.kind == "revolute":
                m = m.copy()
                m[:3, :3] = m[:3, :3] @ rotation(j.axis, v)
            elif j.kind == "prismatic":
                m = m.copy()
                m[:3, 3] += m[:3, :3] @ (j.axis * v)
            out[j.child] = m
        return out


@dataclass
class Pose:
    """한 팔의 지금 모양. 위치는 미터, 방향은 단위 벡터."""
    shoulder: np.ndarray
    elbow: np.ndarray
    wrist: np.ndarray
    tip: np.ndarray             # 집게 끝
    reach: np.ndarray           # 손이 뻗은 방향
    jaw: np.ndarray             # 집게가 벌어지는 방향
    axes: np.ndarray            # (7, 3) 관절 축
    at: np.ndarray              # (7, 3) 관절 위치


class Arm:
    def __init__(self, robot, side):
        self.side = side
        chain = robot.chain(f"openarm_{side}_hand_tcp")
        turning = [j for j in chain if j.kind == "revolute"]
        assert [j.name for j in turning] == [f"openarm_{side}_joint{i}" for i in range(1, 8)]
        self.lower, self.upper = (np.array([getattr(j, k) for j in turning]) for k in ("lower", "upper"))
        self._steps, rest = [], np.eye(4)
        for j in chain:                         # 고정된 부분은 미리 곱해 둔다
            rest = rest @ j.origin
            if j.kind == "revolute":
                self._steps.append((rest[:3, :3], rest[:3, 3], j.axis))
                rest = np.eye(4)
        self._end = rest[:3, :3], rest[:3, 3]

    def pose(self, q):
        r, p = np.eye(3), np.zeros(3)
        axes, at = np.empty((7, 3)), np.empty((7, 3))
        for i, (ro, po, axis) in enumerate(self._steps):
            p = p + r @ po
            r = r @ ro
            axes[i], at[i] = r @ axis, p
            r = r @ rotation(axis, q[i])
        return Pose(at[1], at[3], at[5], p + r @ self._end[1], r[:, 2], r[:, 1], axes, at)

    def ready(self):
        """팔을 내린 자세에서 팔꿈치만 90도 굽힌 자세."""
        q = np.zeros(7)
        q[3] = math.pi / 2
        return np.clip(q, self.lower, self.upper)


# ---- 부딪힘 ----

# 부품을 양 끝이 둥근 막대로 본다. (이름, 반지름). 반지름은 3D 모양의 폭에서 정했다.
THICK = {"upper": 0.05, "fore": 0.045, "hand": 0.05}
POST = np.array([[-0.02, 0, 0.03], [-0.02, 0, 0.72]]), 0.09     # 몸통 기둥과 가슴 덮개


def sticks(pose):
    return [(pose.shoulder + 0.35 * (pose.elbow - pose.shoulder), pose.elbow, THICK["upper"]),
            (pose.elbow, pose.wrist, THICK["fore"]), (pose.wrist, pose.tip, THICK["hand"])]


def nearest(a, b, c, d):
    """선분 ab, cd에서 서로 가장 가까운 점."""
    u, v, w = b - a, d - c, a - c
    uu, uv, vv, uw, vw = u @ u, u @ v, v @ v, u @ w, v @ w
    det = uu * vv - uv * uv
    s = min(max((uv * vw - vv * uw) / det, 0), 1) if det > 1e-9 else 0.0
    t = (uv * s + vw) / vv
    if not 0 <= t <= 1:
        t = min(max(t, 0), 1)
        s = min(max((uv * t - uw) / uu, 0), 1)
    return a + s * u, c + t * v


def gaps(poses):
    """가까워지면 안 되는 쌍마다 (빈틈, 방향, 왼팔 점, 오른팔 점, 막대 번호들). 몸통은 점이 None."""
    left, right = sticks(poses["left"]), sticks(poses["right"])
    out = []
    for i, (a, b, ra) in enumerate(left):
        for j, (c, d, rc) in enumerate(right):
            p, q = nearest(a, b, c, d)
            out.append((np.linalg.norm(p - q) - ra - rc, unit(p - q), p, q, i, j))
    for i in (1, 2):                            # 위팔은 원래 몸통 옆에 붙어 있다
        for mine, k in ((left, 0), (right, 1)):
            a, b, r = mine[i]
            p, q = nearest(a, b, *POST[0])
            gap = np.linalg.norm(p - q) - r - POST[1]
            out.append((gap, unit(p - q), p, None, i, None) if k == 0 else (gap, unit(q - p), None, p, None, i))
    return out


def slope(poses, g, still=()):
    """빈틈 하나가 관절 14개(왼팔, 오른팔)에 따라 넓어지는 기울기. still에 든 팔은 움직이지 않는다고 본다."""
    out = np.zeros(14)
    _, way, p, r, i, j = g
    for k, (s, x, n, sign) in enumerate((("left", p, i, 1), ("right", r, j, -1))):
        if x is not None and s not in still:
            for m in range(NEAR[n]):
                out[7 * k + m] = sign * way @ cross(poses[s].axes[m], x - poses[s].at[m])
    return out


def clearance(poses):
    return min(g[0] for g in gaps(poses))


# ---- 관절 각도 구하기 ----

@dataclass
class Aim:
    """한 팔이 따라 할 방향(로봇 좌표의 단위 벡터)과 집게 끝이 갈 자리(미터). 손을 모르면 reach, jaw가 None."""
    upper: np.ndarray
    fore: np.ndarray
    reach: np.ndarray = None
    jaw: np.ndarray = None
    tip: np.ndarray = None      # None이면 방향만 따라 한다


NEAR = [3, 5, 7]            # 막대 번호 -> 그 막대를 움직이는 관절 수


class Solver:
    """감쇠 최소제곱으로 두 팔을 함께 푼다. 관절 범위를 지키고 서로 가까워지면 밀어낸다.

    손 방향은 손목(5~7번)만 맞추고, 팔(1~4번)은 손을 통째로 옮겨 집게 끝을 제자리에 놓는다. 손목이 모자란다고 팔을 돌리지
    않는다. 집게 끝의 자리만으로 정해지지 않는 팔꿈치 높이는 위팔과 아래팔 방향을 따른다. 자리를 모르면 방향으로만 정한다.
    팔꿈치가 펴지면 위팔 돌리기(3번)와 아래팔 돌리기(5번)가 같은 축이 되어 둘을 구별할 수 없다. 그때 3번은
    굽혀 있을 때의 각도를 지킨다. 돌려 두면 팔꿈치를 다시 굽힐 때 팔 전체가 크게 휘둘린다.
    """

    MARGIN = 0.04
    STRAIGHT = math.sin(math.radians(35))       # 이보다 덜 굽으면 펴진 것으로 보기 시작한다
    HOLD = 0.3                                  # 펴졌을 때 3번이 제자리를 지키는 세기
    PLACE = 6.0                                 # 집게 끝이 1m 어긋난 것을 방향 오차 몇으로 볼지
    POSTURE = 0.5                               # 집게 끝 자리를 알 때 팔 방향을 참고하는 세기

    def __init__(self, robot):
        self.arms = robot.arms
        self.roll = {}                          # 팔마다 마지막으로 굽혀 있을 때의 3번 각도
        self.left = dict.fromkeys(SIDES, 0.0)   # 마지막으로 푼 뒤 팔마다 남은 오차

    def _loose(self, aim):
        """팔꿈치가 펴진 정도(1이면 곧게 펴짐)."""
        return 0.0 if aim.upper @ aim.fore < 0 else max(0.0, 1 - np.linalg.norm(cross(aim.upper, aim.fore)) / self.STRAIGHT)

    def _aim_rows(self, side, pose, aim, q, rows):
        """방향 오차와 그 미분. (팔의 오차, 손의 오차)."""
        up, low = pose.elbow - pose.shoulder, pose.wrist - pose.elbow
        lu, ll = np.linalg.norm(up), np.linalg.norm(low)
        w = 1.0 if aim.tip is None else self.POSTURE
        parts, cost = [(up / lu, aim.upper, w, 3), (low / ll, aim.fore, w, 5)], [0.0, 0.0]
        loose = self._loose(aim)
        if aim.reach is not None:
            jaw = aim.jaw if aim.jaw @ pose.jaw >= 0 else -aim.jaw       # 집게는 반 바퀴 돌려도 같다
            parts += [(pose.reach, aim.reach, 0.6, 7), (pose.jaw, jaw, 0.4, 7)]
        for k, (now, want, w, n) in enumerate(parts):
            j = np.zeros((3, 7))
            for i in range(n):
                j[:, i] = cross(pose.axes[i], now)
            e = want - now
            cost[k > 1] += w * w * (e @ e)
            rows.append((w * j, w * e, k > 1))
        if aim.tip is not None:                 # 손의 방향은 손목이 지킨다고 보고 손목째로 옮긴다
            j = np.zeros((3, 7))
            for i in range(4):
                j[:, i] = cross(pose.axes[i], pose.wrist - pose.at[i])
            e = self.PLACE * (aim.tip - pose.tip)
            cost[0] += e @ e
            rows.append((self.PLACE * j, e, False))
        if loose:
            j = np.zeros((1, 7))
            j[0, 2] = loose * (self.HOLD if aim.tip is None else 1.0)       # 자리를 맞추려고 팔을 비틀지 않게 더 세게
            rows.append((j, j[0, 2:3] * (self.roll.get(side, 0.0) - q[2]), False))
        else:
            self.roll[side] = q[2]
        return cost

    def _step(self, q, aims, calm):
        poses = {s: self.arms[s].pose(q[s]) for s in SIDES}
        a, b, cost = np.zeros((14, 14)), np.zeros(14), np.zeros(4)      # 오차는 (왼팔, 오른팔, 부딪힘, 손)
        for k, s in enumerate(SIDES):
            part = np.s_[7 * k:7 * k + 7]
            if aims.get(s) is not None:
                rows = []
                cost[k], hand = self._aim_rows(s, poses[s], aims[s], q[s], rows)
                cost[3] += hand
                for j, e, hand in rows:         # 손의 오차는 손목만 고친다. 팔이 움직여 손이 돌아갈 만큼은 미리 셈한다
                    own = j.copy()
                    if hand:
                        own[:, :4] = 0
                    a[part, part] += own.T @ j
                    b[part] += own.T @ e
        still = [s for s in SIDES if aims.get(s) is None]      # 멈춰 있는 팔은 밀지 않고 움직이는 팔이 비킨다
        for pair in gaps(poses):
            gap = pair[0]
            if gap < self.MARGIN:
                g = slope(poses, pair, still)
                for k, s in enumerate(SIDES):   # 피할 때도 펴진 팔을 제자리에서 돌리지 않는다
                    if aims.get(s) is not None:
                        g[7 * k + 2] *= 1 - self._loose(aims[s])
                w = 12.0
                e = w * (self.MARGIN - gap)
                a += w * w * np.outer(g, g)
                b += w * g * e
                cost[2] += e * e
        return a + calm * np.eye(14), b, cost

    def solve(self, start, aims, rounds=8, calm=0.01):
        """start에서 시작해 aims에 가장 가까운 관절 각도. ({side: q}, 팔에 남은 오차)."""
        lower = np.concatenate([self.arms[s].lower for s in SIDES])
        upper = np.concatenate([self.arms[s].upper for s in SIDES])
        x = np.clip(np.concatenate([start[s] for s in SIDES]), lower, upper)
        split = lambda v: {"left": v[:7], "right": v[7:]}
        best = None
        for _ in range(rounds + 1):
            a, b, cost = self._step(split(x), aims, calm)
            if best is None or cost.sum() < best[1].sum():
                best = x, cost
            free = np.ones(14, bool)
            for _ in range(3):                  # 끝까지 간 관절은 빼고 나머지로 다시 푼다
                d = np.zeros(14)
                d[free] = np.linalg.solve(a[np.ix_(free, free)], b[free])
                stuck = free & (((x <= lower + 1e-9) & (d < 0)) | ((x >= upper - 1e-9) & (d > 0)))
                if not stuck.any():
                    break
                free &= ~stuck
            d *= min(1.0, 0.6 / max(np.abs(d).max(), 1e-9))
            if np.abs(d).max() < 1e-4:
                break
            x = np.clip(x + d, lower, upper)
        self.left = dict(zip(SIDES, best[1]))
        return split(best[0]), float(best[1][:3].sum())


def turned(arm, q, aim):
    """아래팔 돌리기(5번)가 끝에 닿아 집게를 못 맞추면 손목을 반대쪽으로 돌린 출발점. 집게는 반 바퀴 돌려도 같다. 필요 없으면 None."""
    if aim is None or aim.jaw is None or arm.lower[4] + 0.02 < q[4] < arm.upper[4] - 0.02 or abs(arm.pose(q).jaw @ aim.jaw) > math.cos(math.radians(50)):
        return None
    out = q.copy()
    out[4] -= math.copysign(math.pi, q[4])
    out[5:] *= -1
    return np.clip(out, arm.lower, arm.upper)


def seed(arm, aim):
    """앞 자세에서 못 벗어날 때 쓸 다른 출발점. 어깨 두 관절을 위팔 방향에 맞춘 자세들."""
    out = []
    for lift in np.linspace(arm.lower[1] + 0.1, arm.upper[1] - 0.1, 5):
        for swing in np.linspace(arm.lower[0] + 0.2, arm.upper[0] - 0.2, 6):
            q = arm.ready()
            q[0], q[1] = swing, lift
            p = arm.pose(q)
            out.append((0.03 * abs(lift) - unit(p.elbow - p.shoulder) @ aim.upper, q))      # 비슷하면 어깨가 뒤집히지 않은 쪽
    return [q for _, q in sorted(out, key=lambda v: v[0])[:2]]
