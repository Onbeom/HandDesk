"""녹화한 모션을 BVH(뼈대 애니메이션)로 내보낸다. Blender와 대부분의 게임 엔진 도구가 읽는다.

좌표계: x는 화면 오른쪽(카메라를 보는 사람의 왼쪽), y는 위, z는 카메라 쪽. 단위는 기본 미터.
촬영이 끝난 뒤 처리하므로 앞뒤 장면을 모두 써서 지연 없이 떨림을 줄이고 놓친 구간을 메운다.
"""
import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation as R

from .places import HOME

FOV_X = math.radians(66)     # 노트북 웹캠의 대략적인 가로 화각. 이동 거리 추정에만 쓴다.
VISIBLE = 0.5
FINGERS = {"Thumb": (1, 2, 3, 4), "Index": (5, 6, 7, 8), "Middle": (9, 10, 11, 12),
           "Ring": (13, 14, 15, 16), "Pinky": (17, 18, 19, 20)}
X, Y, Z = np.eye(3)


@dataclass
class Joint:
    name: str
    parent: int
    offset: np.ndarray
    rot: np.ndarray          # (T, 3, 3) 전역 회전
    end: np.ndarray = None   # 끝 뼈의 길이와 방향
    children: list = field(default_factory=list)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frame(a, b):
    """a를 첫 축, b를 되도록 둘째 축으로 하는 직교 좌표계 (…, 3, 3)."""
    a = unit(a)
    b = unit(b - np.sum(a * b, -1, keepdims=True) * a)
    return np.stack([a, b, np.cross(a, b)], -1)


def swing(u, v):
    """방향 u를 v로 옮기는 가장 작은 회전."""
    u, v = unit(u), unit(v)
    axis = np.cross(u, v)
    s, c = np.linalg.norm(axis, axis=-1), np.sum(u * v, -1)
    other = np.cross(u, np.where(np.abs(u[..., :1]) < .9, X, Y))
    axis = np.where((s < 1e-7)[..., None], other, axis)
    return R.from_rotvec(unit(axis) * np.arctan2(s, c)[..., None]).as_matrix()


def load(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    with open(folder / "motion.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) < 2:
        raise ValueError("녹화가 너무 짧습니다.")
    return meta, rows


def people_in(rows):
    """녹화에 나온 사람 번호. 오래 나온 사람부터. 형식 2까지는 한 명뿐이라 [None]."""
    if not any("bodies" in r for r in rows):
        return [None]
    count = {}
    for r in rows:
        for b in r.get("bodies", ()):
            count[b["id"]] = count.get(b["id"], 0) + 1
    return sorted(count, key=lambda n: (-count[n], n)) or [None]


def only(rows, person, alone):
    """한 사람의 몸과 손만 남긴 장면들. 혼자면 주인을 모르는 손도 그 사람 것으로 본다."""
    if not any("bodies" in r for r in rows):
        return rows
    return [dict(t=r["t"], body=next((b for b in r["bodies"] if b["id"] == person), None),
                 hands=[h for h in r["hands"] if person is None or h.get("person", 0) == person
                        or (alone and not h.get("person", 0))]) for r in rows]


def fill(times, values, valid, grid, sigma):
    """보인 장면만으로 고른 간격의 값을 만들고 떨림을 줄인다. 거의 안 보였으면 None."""
    if valid.sum() < max(3, 0.03 * len(times)):
        return None
    flat = values[valid].reshape(valid.sum(), -1)
    out = np.stack([np.interp(grid, times[valid], c) for c in flat.T], -1)
    if len(out) >= 3:
        out = median_filter(out, (3, 1), mode="nearest")
    if sigma > 0:
        out = gaussian_filter1d(out, sigma, axis=0, mode="nearest")
    return out.reshape(len(grid), *values.shape[1:])


def flip_world(meta):
    # 형식 1은 거울 화면 기준으로 3D 좌표를 저장했다
    return np.array([-1 if meta["version"] == 1 and meta["landmarks_mirrored"] else 1, -1, -1.0])


def read_body(meta, rows, times, grid, sigma):
    n = len(rows)
    world, image, vis = np.zeros((n, 33, 3)), np.zeros((n, 33, 2)), np.zeros((n, 33))
    for i, r in enumerate(rows):
        b = r.get("body")
        if b:
            world[i] = b["world"]
            image[i] = np.array(b["image"])[:, :2]
            vis[i] = b["visibility"]
    world = world * flip_world(meta)
    pts = {}
    for j in range(33):
        p = fill(times, world[:, j], vis[:, j] >= VISIBLE, grid, sigma)
        if p is not None:
            pts[j] = p
    seen = vis.max(1) > 0
    for j in (23, 24):       # 골반은 가려져도 몸통 방향을 정하는 데 필요해 추정값을 쓴다
        if j not in pts and (p := fill(times, world[:, j], seen, grid, 3 * sigma)) is not None:
            pts[j] = p
    return pts, root_path(meta, times, world, image, vis, grid, sigma)


def root_path(meta, times, world, image, vis, grid, sigma):
    """3D 관절이 화면 위치에 맞게 투영되도록 몸 중심의 위치를 장면마다 구한다."""
    w, h = meta.get("landmark_size") or (meta["width"], meta["height"])
    f = w / 2 / math.tan(meta.get("fov_x", FOV_X) / 2)
    out, ok = np.zeros((len(times), 3)), np.zeros(len(times), bool)
    for i in range(len(times)):
        use = vis[i] >= VISIBLE
        if use.sum() < 6:
            continue
        u, v = image[i, use, 0] - w / 2, h / 2 - image[i, use, 1]
        if meta["landmarks_mirrored"]:
            u = -u
        p, o, z = world[i, use], np.ones(use.sum()), np.zeros(use.sum())
        # u = f (X + tx) / (D - Z), v = f (Y + ty) / (D - Z)
        a = np.concatenate([np.stack([f * o, z, -u], 1), np.stack([z, f * o, -v], 1)])
        b = np.concatenate([-u * p[:, 2] - f * p[:, 0], -v * p[:, 2] - f * p[:, 1]])
        wt = np.sqrt(np.tile(vis[i, use], 2))
        t = np.linalg.lstsq(a * wt[:, None], b * wt, rcond=None)[0]
        if 0.2 < t[2] < 20:
            out[i], ok[i] = (t[0], t[1], -t[2]), True
    path = fill(times, out, ok, grid, 1.5 * sigma)
    if path is None:
        return None
    path[:, 2] = gaussian_filter1d(path[:, 2], 4 * sigma, mode="nearest") if sigma > 0 else path[:, 2]
    return path


def read_hand(meta, rows, times, grid, side, sigma):
    world, ok = np.zeros((len(rows), 21, 3)), np.zeros(len(rows), bool)
    for i, r in enumerate(rows):
        found = [h for h in r["hands"] if h["side"] == side]
        if found:
            world[i], ok[i] = max(found, key=lambda h: h["score"])["world"], True
    return fill(times, world * flip_world(meta), ok, grid, sigma)


def length(a, b, default):
    return default if a is None or b is None else float(np.median(np.linalg.norm(a - b, axis=-1)))


def build(meta, rows, fps=30.0, smooth=1.0, tilt=0.0):
    """(관절 목록, 뿌리 위치 (T, 3))를 만든다."""
    times = np.array([r["t"] for r in rows], float)
    grid = np.arange(times[0], times[-1] + 1e-9, 1 / fps)
    T = len(grid)
    body_sigma, hand_sigma = 0.045 * smooth * fps, 0.03 * smooth * fps
    pts, path = read_body(meta, rows, times, grid, body_sigma)
    hands = {s: read_hand(meta, rows, times, grid, s, hand_sigma) for s in ("Left", "Right")}
    if not pts and all(h is None for h in hands.values()):
        raise ValueError("녹화에 몸이나 손이 거의 없습니다.")
    if tilt:                 # 카메라가 위를 향한 각도만큼 되돌린다
        m = R.from_euler("x", tilt, degrees=True).as_matrix().T
        pts = {k: v @ m for k, v in pts.items()}
        path = None if path is None else path @ m
        hands = {k: None if v is None else v @ m for k, v in hands.items()}
    get = pts.get
    mid = lambda a, b: None if get(a) is None or get(b) is None else (get(a) + get(b)) / 2
    still = np.broadcast_to(np.eye(3), (T, 3, 3))
    joints = []

    def add(name, parent, offset, rot, end=None):
        joints.append(Joint(name, parent, np.asarray(offset, float), rot, end))
        if parent >= 0:
            joints[parent].children.append(len(joints) - 1)
        return len(joints) - 1

    hip, chest = mid(23, 24), mid(11, 12)
    torso = length(hip, chest, 0.5)
    hip_rot = spine_rot = still
    if hip is not None and chest is not None:
        up = chest - hip
        rest = frame(Y, X)
        hip_rot = frame(up, get(23) - get(24)) @ rest.T
        spine_rot = frame(up, get(11) - get(12)) @ rest.T
    hips = add("Hips", -1, (0, 0, 0), hip_rot)
    spine = add("Spine", hips, 0.4 * torso * Y, spine_rot)
    neck = add("Neck", spine, 0.6 * torso * Y, spine_rot)
    head_rot = spine_rot
    if all(get(i) is not None for i in (0, 7, 8)):
        nose = unit(np.array([0, -0.25, 1.0]))   # 정면을 볼 때 귀에서 코로 가는 방향
        head_rot = frame(get(7) - get(8), get(0) - mid(7, 8)) @ frame(X, nose).T
    add("Head", neck, 0.2 * torso * Y, head_rot, 0.4 * torso * Y)

    def limb(name, parent, offset, a, b, rest, default, end=False):
        """점 a에서 b로 가는 뼈. 안 보였으면 부모와 함께 기본 자세로 둔다."""
        rest, rot = unit(np.asarray(rest, float)), joints[parent].rot
        size = length(get(a), get(b), default)
        if get(a) is not None and get(b) is not None:
            rot = swing(rot @ rest, get(b) - get(a)) @ rot
        return add(name, parent, offset, rot, rest * size if end else None), rest * size

    shoulder = length(get(11), get(12), 0.72 * torso) / 2
    pelvis = length(get(23), get(24), 0.5 * torso) / 2
    for side, sx, s in (("Left", 1, 0), ("Right", -1, 1)):
        out = sx * X
        arm, off = limb(side + "Arm", spine, 0.6 * torso * Y + shoulder * out, 11 + s, 13 + s, out, 0.55 * torso)
        fore, off = limb(side + "ForeArm", arm, off, 13 + s, 15 + s, out, 0.5 * torso)
        add_hand(joints, add, side, fore, off, out, hands[side])
    for side, sx, s in (("Left", 1, 0), ("Right", -1, 1)):
        up_leg, off = limb(side + "UpLeg", hips, sx * pelvis * X, 23 + s, 25 + s, -Y, 0.85 * torso)
        leg, off = limb(side + "Leg", up_leg, off, 25 + s, 27 + s, -Y, 0.8 * torso)
        limb(side + "Foot", leg, off, 27 + s, 31 + s, (0, -0.35, 1), 0.3 * torso, end=True)

    pos = np.zeros((T, 3)) if path is None else path - [np.median(path[:, 0]), 0, np.median(path[:, 2])]
    feet = [i for i, j in enumerate(joints) if j.name.endswith("Foot")]
    pos[:, 1] -= 0 if path is None else np.median(pos[:, 1])
    where = positions(joints, pos)
    low = np.min([where[i][:, 1] + np.minimum((joints[i].rot @ joints[i].end)[:, 1], 0) for i in feet], 0)
    pos[:, 1] -= np.percentile(low, 5)           # 가장 낮은 발을 바닥에 놓는다
    return joints, pos


def add_hand(joints, add, side, fore, offset, out, p):
    rot = joints[fore].rot
    if p is None:            # 손이 안 보였으면 손목까지만 만든다
        add(side + "Hand", fore, offset, rot, 0.08 * out)
        return
    rest = frame(out, Z)     # 손바닥이 아래, 엄지가 앞을 향하는 기본 자세
    rot = frame(p[:, 9] - p[:, 0], p[:, 5] - p[:, 17]) @ rest.T
    # 손목 비틀림의 절반을 아래팔에 나눠 주어 캐릭터의 손목이 꼬이지 않게 한다
    q = R.from_matrix(np.swapaxes(joints[fore].rot, 1, 2) @ rot).as_quat()
    angle = np.unwrap(2 * np.arctan2(q[:, :3] @ out, q[:, 3]))
    angle -= 2 * np.pi * np.round(np.median(angle) / (2 * np.pi))
    joints[fore].rot = joints[fore].rot @ R.from_rotvec(angle[:, None] / 2 * out).as_matrix()
    hand = add(side + "Hand", fore, offset, rot)
    local = np.einsum("tji,tkj->tki", rot, p - p[:, :1])   # 손 좌표계에서 본 관절
    for finger, ids in FINGERS.items():
        parent, off = hand, np.median(local[:, ids[0]], 0)
        d = unit(out + 1.2 * Z) if finger == "Thumb" else out
        for n in range(3):
            v = p[:, ids[n + 1]] - p[:, ids[n]]
            size = float(np.median(np.linalg.norm(v, axis=-1)))
            pr = joints[parent].rot
            parent = add(f"{side}Hand{finger}{n + 1}", parent, off, swing(pr @ d, v) @ pr,
                         d * size if n == 2 else None)
            off = d * size


def positions(joints, root):
    out = []
    for j in joints:
        out.append(root if j.parent < 0 else out[j.parent] + joints[j.parent].rot @ j.offset)
    return out


def to_bvh(joints, root, fps, scale=1.0):
    lines, order = ["HIERARCHY"], []
    num = lambda v: " ".join(f"{x * scale:.6f}" for x in v)

    def visit(i, depth):
        j, tab = joints[i], "\t" * depth
        order.append(i)
        lines.append(f"{tab}{'ROOT' if j.parent < 0 else 'JOINT'} {j.name}")
        lines.append(tab + "{")
        lines.append(f"{tab}\tOFFSET {num(j.offset)}")
        place = "6 Xposition Yposition Zposition" if j.parent < 0 else "3"
        lines.append(f"{tab}\tCHANNELS {place} Zrotation Xrotation Yrotation")
        for c in j.children:
            visit(c, depth + 1)
        if j.end is not None:
            lines.extend([f"{tab}\tEnd Site", tab + "\t{", f"{tab}\t\tOFFSET {num(j.end)}", tab + "\t}"])
        lines.append(tab + "}")

    visit(0, 0)
    cols = [root * scale]
    for i in order:
        j = joints[i]
        m = j.rot if j.parent < 0 else np.swapaxes(joints[j.parent].rot, 1, 2) @ j.rot
        cols.append(np.degrees(np.unwrap(R.from_matrix(m).as_euler("ZXY"), axis=0)))
    data = np.concatenate(cols, 1)
    lines += ["MOTION", f"Frames: {len(data)}", f"Frame Time: {1 / fps:.8f}"]
    lines += [" ".join(f"{x:.5f}" for x in row) for row in data]
    return "\n".join(lines) + "\n"


def export(folder, fps=30.0, smooth=1.0, tilt=0.0, scale=1.0, out=None, person=None):
    """person: 사람 번호. 비우면 가장 오래 나온 사람."""
    meta, rows = load(folder)
    found = people_in(rows)
    if person is not None and person not in found:
        raise ValueError(f"사람 {person}은(는) 녹화에 없습니다. 있는 번호: {found}")
    rows = only(rows, person or found[0], len(found) == 1)
    joints, root = build(meta, rows, fps, smooth, tilt)
    out = Path(out) if out else Path(folder) / "motion.bvh"
    out.write_text(to_bvh(joints, root, fps, scale), encoding="utf-8")
    return out, len(root), len(joints)


def main():
    p = argparse.ArgumentParser(description="녹화 폴더를 Blender용 BVH로 내보냅니다.")
    p.add_argument("folder", nargs="?", help="녹화 폴더. 비우면 가장 최근 녹화")
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--smooth", type=float, default=1, help="떨림 보정 세기. 0은 끔, 기본 1")
    p.add_argument("--tilt", type=float, default=0, help="카메라가 위를 향한 각도(도). 캐릭터가 기울면 조정")
    p.add_argument("--scale", type=float, default=1, help="1은 미터(Blender), 100은 센티미터")
    p.add_argument("--out", help="저장할 파일. 기본은 녹화 폴더의 motion.bvh")
    p.add_argument("--person", type=int, help="내보낼 사람 번호. 비우면 1초 넘게 나온 모든 사람")
    a = p.parse_args()
    folder = a.folder
    if not folder:
        found = sorted(x.parent for x in (HOME / "recordings").glob("*/motion.jsonl"))
        if not found:
            sys.exit("녹화가 없습니다. ./run.sh에서 R을 눌러 먼저 녹화하세요.")
        folder = found[-1]
    try:
        _, rows = load(folder)
        everyone = people_in(rows)
        if a.person is None and not a.out:      # 나머지 사람은 motion_사람N.bvh로 따로 저장
            many = [n for n in everyone[1:] if sum(any(b["id"] == n for b in r["bodies"]) for r in rows) >= 30]
        else:
            many = []
        for n in [a.person, *many]:
            to = a.out or (Path(folder) / f"motion_사람{n}.bvh" if n is not None else None)
            out, frames, joints = export(folder, a.fps, a.smooth, a.tilt, a.scale, to, n)
            print(f"저장: {out} ({frames / a.fps:.1f}초, 관절 {joints}개)")
    except (ValueError, OSError) as e:
        sys.exit(f"내보내지 못했습니다: {e}")


if __name__ == "__main__":
    main()
