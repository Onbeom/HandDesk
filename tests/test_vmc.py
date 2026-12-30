"""VMC 보내기. 규격대로 묶이는지, 뼈를 다시 쌓으면 원래 자세가 나오는지 본다."""
import socket
import struct
import threading

import numpy as np
from scipy.spatial.transform import Rotation as R

from handdesk import vmc
from handdesk.export import Joint, positions

UNITY = set("Hips Spine Neck Head".split()) | {s + b for s in ("Left", "Right") for b in
    ["UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot"]
    + [f + k for f in ("Thumb", "Index", "Middle", "Ring", "Little") for k in ("Proximal", "Intermediate", "Distal")]}


def test_osc_bytes_match_the_standard():
    """OSC 1.0 규격의 예: 글자와 형식은 0으로 끝나고 4바이트에 맞춘다."""
    assert vmc.message("/oscillator/4/frequency", 440.0) == b"/oscillator/4/frequency\0,f\0\0\x43\xdc\0\0"
    m = vmc.message("/VMC/Ext/Bone/Pos", "Head", *[0.5] * 7)
    assert m.startswith(b"/VMC/Ext/Bone/Pos\0\0\0,sfffffff\0\0\0Head\0\0\0\0") and len(m) == 20 + 12 + 8 + 28


def test_bundles_are_small_and_read_back():
    sent = [vmc.message("/a" * n, "이름", n, n / 4) for n in range(1, 60)]
    packs = list(vmc.bundles(sent, 300))
    assert len(packs) > 5 and all(len(p) <= 300 and len(p) % 4 == 0 for p in packs)
    assert [x for p in packs for x in vmc.parse(p)] == [("/a" * n, ["이름", n, n / 4]) for n in range(1, 60)]


def test_broken_packets_are_ignored():
    m = vmc.message("/VMC/Ext/T", 1.0)
    for bad in (b"", b"x", m[:-2], b"#bundle\0" + b"\0" * 8 + struct.pack(">i", 999) + m, b"#bundle\0" + b"\0" * 8 + struct.pack(">i", 0)):
        assert list(vmc.parse(bad)) == []


def skeleton(T=5):
    dice = R.random(3 * T, random_state=3).as_matrix().reshape(3, T, 3, 3)
    names = ["Hips", "LeftArm", "LeftHandPinky2"]
    return [Joint(n, i - 1, np.array([0.1 * i, 0.2, -0.3 * i]), dice[i]) for i, n in enumerate(names)], np.random.default_rng(0).normal(size=(T, 3))


def rebuild(bones):
    """받는 쪽처럼 부모부터 쌓아 올린 자리와 회전. Unity 좌표에서 원래 좌표로 되돌린다."""
    flip, at, turn, out = np.diag([-1.0, 1, 1]), 0, np.eye(3), []
    for _, p, q in bones:
        at = at + (turn @ p[..., None])[..., 0]
        turn = turn @ R.from_quat(q).as_matrix()
        out.append((at @ flip, flip @ turn @ flip))
    return out


def test_bones_stack_up_to_the_same_pose():
    joints, root = skeleton()
    bones = vmc.local(joints, root)
    assert [b[0] for b in bones] == ["Hips", "LeftUpperArm", "LeftLittleIntermediate"]
    for (at, turn), want, j in zip(rebuild(bones), positions(joints, root), joints):
        assert np.allclose(at, want) and np.allclose(turn, j.rot)
    places = [np.random.default_rng(i).normal(size=(5, 3)) for i in range(3)]
    for (at, _), want in zip(rebuild(vmc.local(joints, root, places)), places):
        assert np.allclose(at, want)


def test_every_joint_has_a_unity_name():
    sides = [s + b for s in ("Left", "Right") for b in ["Arm", "ForeArm", "Hand", "UpLeg", "Leg", "Foot"]
             + [f"Hand{f}{n}" for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") for n in (1, 2, 3)]]
    assert {vmc.bone(n) for n in ["Hips", "Spine", "Neck", "Head", *sides]} == UNITY


def test_frames_arrive_over_the_network():
    joints, root = skeleton()
    got = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        s.settimeout(2)
        job = threading.Thread(target=vmc.play, args=(vmc.local(joints, root), 100, s.getsockname()))
        job.start()
        while sum(a == "/VMC/Ext/Bone/Pos" for a, _ in got) < 15:
            got += vmc.parse(s.recv(65536))
        job.join()
    assert np.allclose([v[0] for a, v in got if a == "/VMC/Ext/T"], np.arange(5) / 100)
    assert {v[0] for a, v in got if a == "/VMC/Ext/Bone/Pos"} == {"Hips", "LeftUpperArm", "LeftLittleIntermediate"}


def test_blender_side_reads_the_same_packets():
    """tools/vmc_blender.py는 Blender 파이썬이라 handdesk를 못 불러 vmc.py에서 푸는 부분만 떼어 쓴다. 떼는 자리가 살아 있는지 본다."""
    from pathlib import Path
    text = Path(vmc.__file__).read_text(encoding="utf-8")
    here = {}
    exec("import struct\n" + text[text.index("def parse("):text.index("# ---------------------------------------------------------------- 뼈대")], here)
    assert list(here["parse"](next(vmc.bundles([vmc.message("/a", "머리", 1, .5)])))) == [("/a", ["머리", 1, .5])]
