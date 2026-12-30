"""컴퓨터에 연결된 카메라를 찾고, 고른 것을 연다. 회사나 종류를 가리지 않는다(컴퓨터가 카메라로 알아보는 것이면 된다)."""
import struct
from pathlib import Path

from .places import WIN
from .realsense import RealSense, ready
from .source import Webcam

AUTO = "자동"
DEPTH = "RealSense"
COLORS = {b"YUYV", b"UYVY", b"MJPG", b"JPEG", b"NV12", b"YU12", b"RGB3", b"BGR3", b"H264"}      # 적외선이나 거리만 주는 것은 뺀다


def _colorful(path):
    """이 자리가 색이 있는 영상을 주는지. 카메라 하나가 자리를 여럿 만들고, 그중에는 영상이 아닌 것도 있다."""
    import fcntl
    try:
        with open(path, "rb", buffering=0) as f:
            for i in range(32):
                one = bytearray(struct.pack("II56x", i, 1))
                fcntl.ioctl(f, 0xC0405602, one)             # VIDIOC_ENUM_FMT
                if bytes(one[44:48]) in COLORS:
                    return True
    except OSError:                                         # 더 없음, 또는 열 수 없음
        pass
    return False


def _linux():
    nodes = sorted(Path("/sys/class/video4linux").glob("video*"), key=lambda p: int(p.name[5:]))
    for p in nodes:
        if _colorful(f"/dev/{p.name}"):
            whole, _, part = (p / "name").read_text().strip().partition(": ")      # "Integrated Camera: Integrated C"처럼 되풀이한 이름
            yield (whole if part and whole.startswith(part[:8]) else f"{whole} {part}".strip()), int(p.name[5:])


def _windows():
    import cv2
    try:
        from cv2_enumerate_cameras import enumerate_cameras
        yield from ((c.name, c.index % 100) for c in enumerate_cameras(cv2.CAP_DSHOW))
    except ImportError:                                     # 이름을 알 수 없으면 번호로
        for i in range(5):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                yield f"카메라 {i}", i
            cap.release()


def connected(using=None):
    """{이름: 번호}. 거리까지 재는 RealSense는 맨 앞에 두고 번호 대신 None. using: 지금 쓰는 카메라. RealSense를 쓰는 중에는 라이브러리에 또 묻지 않는다."""
    out, deep, eyes = {}, {}, []
    for name, i in (_windows() if WIN else _linux()):
        if DEPTH.lower() in name.lower():
            eyes.append((name.lower().rstrip().endswith("rgb"), len(eyes), i))      # 자리가 여럿이면 이름이 RGB로 끝나는 것, 없으면 마지막 것이 색 영상이다
            deep = {DEPTH: max(eyes)[2]}
            continue
        same, n = name, 2
        while name in out:
            name, n = f"{same} {n}", n + 1
        out[name] = i
    if using == DEPTH or ready():
        deep = {DEPTH: None}
    return deep | out


def turn_on(name, number):
    """connected가 알려 준 카메라를 켠다. 열리지 않거나, 열리기만 하고 영상이 오지 않으면 RuntimeError(그대로 쓰면 앱이 끝난다)."""
    cam = RealSense() if number is None else Webcam(number)
    if cam.read() is None:
        cam.close()
        raise RuntimeError(f"{name}에서 영상이 오지 않습니다")
    return cam


def start(want=AUTO):
    """(이름, 카메라). want가 없거나 켜지지 않으면 다른 것을 차례로 켜 본다. 하나도 안 되면 RuntimeError."""
    have, why = connected(), None
    for name in sorted(have, key=lambda n: n != want):      # 순서가 같은 것끼리는 그대로
        try:
            return name, turn_on(name, have[name])
        except (RuntimeError, OSError) as e:
            why = why or e
    raise RuntimeError(str(why) if why else "연결된 카메라가 없습니다. 카메라를 꽂고 다시 켜 주세요.")
