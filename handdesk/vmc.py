"""녹화한 움직임을 VMC 규격으로 보낸다. VMC를 받는 프로그램(Blender, 방송용 캐릭터 프로그램)의 캐릭터가 따라 움직인다.

VMC(https://protocol.vmc.info/english)는 뼈 이름, 위치, 회전을 OSC로 UDP에 실어 계속 보내는 규격이다.
뼈 이름은 Unity의 HumanBodyBones를 쓰고, 회전은 두 팔을 벌리고 선 자세(T자)에서 돌아간 만큼이다.
좌표계는 규격에 적혀 있지 않다. Unity(왼손 좌표, y가 위, 캐릭터가 +z를 봄)로 보고 x를 뒤집어 보낸다.
"""
import argparse
import re
import socket
import struct
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation as R

from . import export

PORT = 39539            # 받는 프로그램이 보통 듣는 번호
PACKET = 1400           # 이보다 크면 네트워크에서 쪼개진다(바이트)
BODY = {"Hips": "Hips", "Spine": "Spine", "Neck": "Neck", "Head": "Head", "Arm": "UpperArm", "ForeArm": "LowerArm",
        "Hand": "Hand", "UpLeg": "UpperLeg", "Leg": "LowerLeg", "Foot": "Foot"}
FINGER = {"Thumb": "Thumb", "Index": "Index", "Middle": "Middle", "Ring": "Ring", "Pinky": "Little"}
KNUCKLE = ("Proximal", "Intermediate", "Distal")


def bone(name):
    """BVH의 관절 이름을 VMC의 뼈 이름으로."""
    side, rest = re.fullmatch(r"(Left|Right)?(.+)", name).groups("")
    if m := re.fullmatch(r"Hand(\D+)(\d)", rest):
        return side + FINGER[m[1]] + KNUCKLE[int(m[2]) - 1]
    return side + BODY[rest]


# ---------------------------------------------------------------- OSC
def _text(s):
    b = s.encode() + b"\0"
    return b + b"\0" * (-len(b) % 4)


def message(address, *args):
    tags = "".join({str: "s", int: "i", float: "f"}[type(a)] for a in args)
    data = b"".join(_text(a) if type(a) is str else struct.pack(">i" if type(a) is int else ">f", a) for a in args)
    return _text(address) + _text("," + tags) + data


def bundles(messages, limit=PACKET):
    """메시지들을 limit 바이트가 넘지 않는 묶음으로 나눈다."""
    head = b"#bundle\0" + struct.pack(">Q", 1)
    out = head
    for m in messages:
        part = struct.pack(">i", len(m)) + m
        if len(out) + len(part) > limit and len(out) > len(head):
            yield out
            out = head
        out += part
    yield out


def parse(data):
    """받은 묶음이나 메시지를 (주소, 값들)로. 모르는 형식의 값이 있으면 그 메시지는 건너뛴다."""
    if data.startswith(b"#bundle\0"):
        i = 16
        while i + 4 <= len(data):
            n = struct.unpack_from(">i", data, i)[0]
            if n <= 0 or i + 4 + n > len(data):
                return
            yield from parse(data[i + 4:i + 4 + n])
            i += 4 + n
        return

    def text(i):
        end = data.index(b"\0", i)
        return data[i:end].decode(), i + (end - i) // 4 * 4 + 4

    try:
        address, i = text(0)
        tags, i = text(i)
        args = []
        for c in tags[1:]:
            if c == "s":
                v, i = text(i)
            elif c in "if":
                v = struct.unpack_from(">" + c, data, i)[0]
                i += 4
            else:
                return
            args.append(v)
    except (ValueError, struct.error):
        return
    yield address, args


# ---------------------------------------------------------------- 뼈대
def local(joints, root, places=None):
    """관절마다 (뼈 이름, 부모에서 본 위치 (T, 3), 회전 xyzw (T, 4)). Unity 좌표.

    places: 관절마다의 자리 (T, 3)들. 주면 뼈 길이가 장면마다 그 자리에 맞는다(캐릭터를 몸에 씌울 때).
    """
    out = []
    for i, j in enumerate(joints):
        if j.parent < 0:
            m, p = j.rot, root if places is None else places[i]
        else:
            back = np.swapaxes(joints[j.parent].rot, 1, 2)
            m = back @ j.rot
            p = np.broadcast_to(j.offset, root.shape) if places is None else \
                np.einsum("tij,tj->ti", back, places[i] - places[j.parent])
        out.append((bone(j.name), p * (-1, 1, 1), R.from_matrix(m).as_quat() * (1, -1, -1, 1)))
    return out


def packets(bones, k, t):
    """k번째 장면을 보낼 묶음들."""
    nums = lambda v: [float(x) for x in v]
    yield from bundles([message("/VMC/Ext/OK", 1), message("/VMC/Ext/T", float(t)),
                        message("/VMC/Ext/Root/Pos", "root", *nums((0, 0, 0, 0, 0, 0, 1))),
                        *(message("/VMC/Ext/Bone/Pos", name, *nums(p[k]), *nums(q[k])) for name, p, q in bones)])


def play(bones, fps, to=("127.0.0.1", PORT), loop=False):
    """실제 빠르기로 보낸다. 보낸 장면 수."""
    n, sent = len(bones[0][1]), 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        start = time.perf_counter()
        while loop or sent < n:
            time.sleep(max(start + sent / fps - time.perf_counter(), 0))
            for data in packets(bones, sent % n, sent / fps):
                s.sendto(data, to)
            sent += 1
    return sent


def main():
    p = argparse.ArgumentParser(description="녹화를 VMC로 보내 다른 프로그램의 캐릭터를 움직입니다.")
    p.add_argument("folder", help="녹화 폴더")
    p.add_argument("--host", default="127.0.0.1", help="받는 컴퓨터의 주소")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--fps", type=float, default=60)
    p.add_argument("--smooth", type=float, default=1)
    p.add_argument("--loop", action="store_true", help="Ctrl+C를 누를 때까지 되풀이")
    a = p.parse_args()
    try:
        meta, rows = export.load(a.folder)
        found = export.people_in(rows)
        joints, root = export.build(meta, export.only(rows, found[0], len(found) == 1), a.fps, a.smooth)
        bones = local(joints, root)
        print(f"{a.host}:{a.port}로 보냅니다. 뼈 {len(bones)}개, {len(root) / a.fps:.1f}초", flush=True)
        play(bones, a.fps, (a.host, a.port), a.loop)
    except (ValueError, OSError) as e:
        sys.exit(f"보내지 못했습니다: {e}")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
