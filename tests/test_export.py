"""정답을 아는 가상 동작을 녹화 형식으로 만들고, 내보낸 BVH를 따로 읽어 비교한다."""
import json
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from handdesk.export import FINGERS, FOV_X, export

W, H, N = 1280, 720, 90


def rot(axis, deg):
    return R.from_euler(axis, deg, degrees=True).as_matrix()


def hand_points(s, curl, turn):
    p = np.zeros((21, 3))
    for k, (name, ids) in enumerate(FINGERS.items()):
        base = np.array([s * .03, 0, .03]) if name == "Thumb" else np.array([s * .09, 0, .035 - .022 * (k - 1)])
        d = np.array([s * .6, 0, .8]) if name == "Thumb" else np.array([s, 0, 0.])
        p[ids[0]] = base
        for n in range(3):
            d = rot("z", -s * curl) @ d
            p[ids[n + 1]] = p[ids[n]] + d * .03
    return p @ turn.T


def truth(i):
    """바닥 위를 걷듯 이동하며 팔다리와 손가락을 움직이는 사람. x 왼쪽, y 위, z 카메라 쪽."""
    a = i / N * 2 * math.pi
    p = np.zeros((33, 3))
    body = rot("y", 25 * math.sin(a))
    p[23], p[24], p[11], p[12] = (.1, 0, 0), (-.1, 0, 0), (.18, .5, 0), (-.18, .5, 0)
    p[7], p[8], p[0] = (.07, .68, 0), (-.07, .68, 0), (0, .655, .1)
    hands = {}
    for side, s, o in (("Left", 1, 0), ("Right", -1, 1)):
        up = rot("z", s * 40 * math.sin(a + o)) @ rot("y", -s * 30)
        p[13 + o] = p[11 + o] + up @ [s * .28, 0, 0]
        fore = up @ rot("y", -s * (45 + 35 * math.cos(a)))
        p[15 + o] = p[13 + o] + fore @ [s * .25, 0, 0]
        p[17 + o] = p[19 + o] = p[21 + o] = p[15 + o] + fore @ [s * .08, 0, 0]
        hands[side] = hand_points(s, 25 + 25 * math.sin(a), body @ fore @ rot("x", 50 * math.sin(a)))
        leg = rot("x", s * 25 * math.sin(a))
        p[25 + o] = p[23 + o] + leg @ [0, -.42, 0]
        shin = leg @ rot("x", 15 + 15 * math.cos(a))
        p[27 + o] = p[25 + o] + shin @ [0, -.4, 0]
        p[29 + o] = p[27 + o] + shin @ [0, -.05, -.04]
        p[31 + o] = p[27 + o] + shin @ [0, -.05, .15]
    return p @ body.T, hands, np.array([.4 * math.sin(a), 0, .3 * math.cos(a)])


def make(folder, mirrored=True, version=2, body=True, hide_legs=False, hide_hand=()):
    folder.mkdir(exist_ok=True)
    f = W / 2 / math.tan(FOV_X / 2)
    (folder / "meta.json").write_text(json.dumps(dict(
        version=version, width=1920, height=1080, landmark_size=[W, H], landmarks_mirrored=mirrored)))
    back = np.array([-1 if version == 1 and mirrored else 1, -1, -1])
    with open(folder / "motion.jsonl", "w") as out:
        for i in range(N):
            p, hands, move = truth(i)
            q = p + move - [0, 0, 3.0]
            img = np.stack([W / 2 + (-1 if mirrored else 1) * f * q[:, 0] / -q[:, 2],
                            H / 2 - f * q[:, 1] / -q[:, 2], 0 * q[:, 0]], 1)
            vis = np.ones(33)
            if hide_legs:
                vis[23:] = 0
            out.write(json.dumps(dict(frame=i, t=i / 30, body=dict(
                image=img.tolist(), world=(p * back).tolist(), visibility=vis.tolist()) if body else None,
                hands=[dict(id=1, side=s, score=.9, world=(h * back).tolist())
                       for s, h in hands.items() if i not in hide_hand])) + "\n")
    return folder


def read_bvh(path):
    """handdesk 코드를 쓰지 않는 BVH 해석기. 관절마다 전역 위치 (T, 3)."""
    tok = path.read_text().split()
    names, parents, offs, chans, stack, i = [], [], [], [], [], 1
    while tok[i] != "MOTION":
        w = tok[i]
        if w in ("ROOT", "JOINT", "End"):
            parents.append(stack[-1] if stack else -1)
            names.append(tok[i + 1] if w != "End" else names[stack[-1]] + "_end")
            chans.append([])
            cur, i = len(names) - 1, i + 2
        elif w == "{":
            stack.append(cur); i += 1
        elif w == "}":
            stack.pop(); i += 1
        elif w == "OFFSET":
            offs.append(np.array(tok[i + 1:i + 4], float)); i += 4
        elif w == "CHANNELS":
            n = int(tok[i + 1]); chans[-1] = tok[i + 2:i + 2 + n]; i += 2 + n
        else:
            raise AssertionError(w)
    frames, dt = int(tok[i + 2]), float(tok[i + 5])
    data = np.array(tok[i + 6:], float).reshape(frames, sum(map(len, chans)))
    pos, rots, c = {}, [], 0
    for k, name in enumerate(names):
        t, m = np.tile(offs[k], (frames, 1)), np.tile(np.eye(3), (frames, 1, 1))
        for ch in chans[k]:
            v = data[:, c]; c += 1
            if ch.endswith("position"):
                t[:, "XYZ".index(ch[0])] += v
            else:
                m = m @ R.from_euler(ch[0].lower(), v[:, None], degrees=True).as_matrix()
        if parents[k] >= 0:
            pr = rots[parents[k]]
            t = pos[names[parents[k]]] + np.einsum("tij,tj->ti", pr, t)
            m = pr @ m
        pos[name] = t
        rots.append(m)
    return pos, dt


def angle(a, b):
    c = np.sum(a * b, -1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def check(pos, limit=3.0, legs=True):
    want = [truth(i) for i in range(N)]
    P = np.array([w[0] for w in want])
    bones = []
    for side, o in (("Left", 0), ("Right", 1)):
        bones += [(side + "Arm", side + "ForeArm", 11 + o, 13 + o), (side + "ForeArm", side + "Hand", 13 + o, 15 + o)]
        if legs:
            bones += [(side + "UpLeg", side + "Leg", 23 + o, 25 + o), (side + "Leg", side + "Foot", 25 + o, 27 + o),
                      (side + "Foot", side + "Foot_end", 27 + o, 31 + o)]
        Q = np.array([w[1][side] for w in want])
        for f, ids in FINGERS.items():
            chain = [f"{side}Hand{f}{n}" for n in (1, 2, 3)] + [f"{side}Hand{f}3_end"]
            for n in range(3):
                err = angle(pos[chain[n + 1]] - pos[chain[n]], Q[:, ids[n + 1]] - Q[:, ids[n]])
                assert err.max() < limit, (chain[n], err.max())
    for a, b, i, j in bones:
        err = angle(pos[b] - pos[a], P[:, j] - P[:, i])
        assert err.max() < limit, (a, err.max())


@pytest.mark.parametrize("mirrored,version", [(True, 2), (False, 2), (True, 1)])
def test_bones_match_truth(tmp_path, mirrored, version):
    out, frames, _ = export(make(tmp_path / "r", mirrored, version), smooth=0)
    pos, dt = read_bvh(out)
    assert frames == N and abs(dt - 1 / 30) < 1e-6
    check(pos)


def test_smoothing_keeps_motion(tmp_path):
    pos, _ = read_bvh(export(make(tmp_path / "r"))[0])
    check(pos, limit=8)


def test_root_moves_like_the_person_and_feet_touch_ground(tmp_path):
    pos, _ = read_bvh(export(make(tmp_path / "r"), smooth=.3)[0])
    move = np.array([truth(i)[2] for i in range(N)])
    err = pos["Hips"][:, [0, 2]] - move[:, [0, 2]]
    assert np.abs(err - np.median(err, 0)).max() < .04
    low = np.minimum(pos["LeftFoot_end"][:, 1], pos["RightFoot_end"][:, 1])
    assert abs(np.percentile(low, 5)) < .02
    assert pos["Head"][:, 1].min() > 1.2 and np.all(pos["LeftArm"][:, 0] > pos["RightArm"][:, 0])


def test_hidden_legs_stand_and_missing_hand_frames_are_filled(tmp_path):
    pos, _ = read_bvh(export(make(tmp_path / "r", hide_legs=True, hide_hand=range(40, 44)), smooth=0)[0])
    check(pos, limit=12, legs=False)
    down = pos["LeftLeg"] - pos["LeftUpLeg"]
    assert angle(down, np.array([0, -1.0, 0])).max() < 5


def test_hands_only_and_scale_and_empty(tmp_path):
    pos, _ = read_bvh(export(make(tmp_path / "r", body=False), smooth=0, scale=100)[0])
    assert 1 < np.linalg.norm(pos["LeftHandIndex2"][0] - pos["LeftHandIndex1"][0]) < 5
    make(tmp_path / "e", body=False, hide_hand=range(N))
    with pytest.raises(ValueError):
        export(tmp_path / "e")
