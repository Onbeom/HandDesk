"""RealSense 입력. ROS와 함께 설치된 librealsense2를 직접 부르므로 파이썬 패키지를 따로 받지 않는다."""
import ctypes as C
import ctypes.util
import glob
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .places import WIN

DEPTH, COLOR, Z16, BGR8 = 1, 2, 1, 6            # rs_sensor.h의 값
P = C.c_void_p


class _Intrinsics(C.Structure):
    _fields_ = [("width", C.c_int), ("height", C.c_int), ("ppx", C.c_float), ("ppy", C.c_float),
                ("fx", C.c_float), ("fy", C.c_float), ("model", C.c_int), ("coeffs", C.c_float * 5)]


@dataclass
class Lens:
    """컬러 영상의 화각 정보(픽셀)."""
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def fov_x(self):
        return 2 * math.atan(self.width / 2 / self.fx)


class _Api:
    def __init__(self):
        names = [ctypes.util.find_library("realsense2"), *sorted(glob.glob("/opt/ros/*/lib/*/librealsense2.so")),
                 *sorted(glob.glob("/usr/local/lib/librealsense2.so")), *glob.glob("C:/Program Files*/*RealSense SDK 2.0/bin/x64/realsense2.dll")]
        for n in filter(None, names):
            try:
                self.lib = C.CDLL(n)
                break
            except OSError:
                pass
        else:
            raise RuntimeError("librealsense2를 찾지 못했습니다. RealSense 드라이버를 설치해 주세요.")
        self.lib.rs2_get_api_version.restype = C.c_int
        for f, kind in dict(rs2_get_error_message=C.c_char_p).items():
            getattr(self.lib, f).restype, getattr(self.lib, f).argtypes = kind, [P]
        for f in ("rs2_release_frame", "rs2_free_error"):
            getattr(self.lib, f).restype, getattr(self.lib, f).argtypes = None, [P]

    def __call__(self, name, kinds, *args, ret=P):
        f, err = getattr(self.lib, name), P()
        f.restype, f.argtypes = ret, [*kinds, C.POINTER(P)]
        out = f(*args, C.byref(err))
        if err.value:
            text = (self.lib.rs2_get_error_message(err) or b"").decode(errors="replace")
            self.lib.rs2_free_error(err)
            raise RuntimeError(f"RealSense: {text}")
        return out


def ready():
    """RealSense가 꽂혀 있고 쓸 수 있는지."""
    if not WIN and not any("RealSense" in p.read_text(errors="replace") for p in Path("/sys/bus/usb/devices").glob("*/product")):
        return False                # 꽂혀 있지 않으면 라이브러리를 부르지 않는다
    try:
        a = _Api()
        context = a("rs2_create_context", [C.c_int], a("rs2_get_api_version", [], ret=C.c_int))
        return a("rs2_get_device_count", [P], a("rs2_query_devices", [P], context), ret=C.c_int) > 0
    except (RuntimeError, OSError):
        return False


class RealSense:
    live = True
    stuck = False           # 카메라를 끄다 멈췄는지

    def __init__(self, width=1920, height=1080, fps=30, depth_size=(848, 480)):
        a = self.api = _Api()
        self.context = a("rs2_create_context", [C.c_int], a("rs2_get_api_version", [], ret=C.c_int))
        found = a("rs2_query_devices", [P], self.context)
        if a("rs2_get_device_count", [P], found, ret=C.c_int) == 0:
            raise RuntimeError("RealSense 카메라가 연결돼 있지 않습니다.")
        self.pipe = a("rs2_create_pipeline", [P], self.context)
        config = a("rs2_create_config", [])
        for stream, w, h, form in ((DEPTH, *depth_size, Z16), (COLOR, width, height, BGR8)):
            a("rs2_config_enable_stream", [P, *[C.c_int] * 6], config, stream, -1, w, h, form, fps, ret=None)
        try:
            profile = a("rs2_pipeline_start_with_config", [P, P], self.pipe, config)
        except RuntimeError as e:
            raise RuntimeError(f"RealSense를 켤 수 없습니다. 다른 프로그램(realsense-viewer, ROS)이 쓰고 있거나 "
                               f"USB 3 단자가 아닐 수 있습니다. ({e})") from None
        self._steady_rate(a("rs2_pipeline_profile_get_device", [P], profile))
        self.align = a("rs2_create_align", [C.c_int], COLOR)
        self.queue = a("rs2_create_frame_queue", [C.c_int], 1)
        a("rs2_start_processing_queue", [P, P], self.align, self.queue, ret=None)
        self.fps, self.lens, self.error = fps, None, None
        self.want_depth, self.depth = False, None       # depth: 컬러 영상에 맞춘 거리(미터), 못 잰 곳은 0
        self._cond = threading.Condition()
        self._item, self._seq, self._read_seq, self._stop = None, 0, 0, False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _steady_rate(self, device):
        """어두울 때 노출을 늘리느라 초당 장면 수가 떨어지지 않게 한다."""
        a, option = self.api, 30                    # RS2_OPTION_AUTO_EXPOSURE_PRIORITY
        sensors = a("rs2_query_sensors", [P], device)
        for i in range(a("rs2_get_sensors_count", [P], sensors, ret=C.c_int)):
            s = a("rs2_create_sensor", [P, C.c_int], sensors, i)
            try:
                if a("rs2_supports_option", [P, C.c_int], s, option, ret=C.c_int):
                    a("rs2_set_option", [P, C.c_int, C.c_float], s, option, 0.0, ret=None)
            except RuntimeError:
                pass                                # 설정하지 못해도 촬영에는 지장이 없다

    def _split(self, frames, want):
        """묶음에서 (컬러, 거리)를 복사해 꺼낸다."""
        a, out = self.api, {}
        for i in range(a("rs2_embedded_frames_count", [P], frames, ret=C.c_int)):
            f = a("rs2_extract_frame", [P, C.c_int], frames, i)
            try:
                profile = a("rs2_get_frame_stream_profile", [P], f)
                v = [C.c_int() for _ in range(5)]
                a("rs2_get_stream_profile_data", [P, *[C.POINTER(C.c_int)] * 5], profile, *map(C.byref, v), ret=None)
                kind = v[0].value
                if kind not in want:
                    continue
                k = _Intrinsics()
                a("rs2_get_video_stream_intrinsics", [P, C.POINTER(_Intrinsics)], profile, C.byref(k), ret=None)
                data = a("rs2_get_frame_data", [P], f)
                if kind == COLOR:
                    self.lens = Lens(k.width, k.height, k.fx, k.fy, k.ppx, k.ppy)
                    out[kind] = np.ctypeslib.as_array(C.cast(data, C.POINTER(C.c_uint8)), (k.height, k.width, 3)).copy()
                else:
                    unit = a("rs2_depth_frame_get_units", [P], f, ret=C.c_float)
                    raw = np.ctypeslib.as_array(C.cast(data, C.POINTER(C.c_uint16)), (k.height, k.width))
                    out[kind] = raw.astype(np.float32) * unit
            finally:
                a.lib.rs2_release_frame(f)
        return out

    def _loop(self):
        a = self.api
        try:
            while not self._stop:
                frames = a("rs2_pipeline_wait_for_frames", [P, C.c_uint], self.pipe, 5000)
                t, want = time.monotonic(), self.want_depth
                if want:                # 거리를 컬러에 맞추는 계산은 필요할 때만 한다. process가 원래 묶음을 넘겨받는다
                    a("rs2_process_frame", [P, P], self.align, frames, ret=None)
                    frames = a("rs2_wait_for_frame", [P, C.c_uint], self.queue, 5000)
                try:
                    got = self._split(frames, (COLOR, DEPTH) if want else (COLOR,))
                finally:
                    a.lib.rs2_release_frame(frames)
                if COLOR in got:
                    self._put((got[COLOR], t, got.get(DEPTH)))
        except RuntimeError as e:
            self.error = str(e)
            self._put(None)

    def _put(self, item):
        with self._cond:
            self._item = item
            self._seq += 1
            self._cond.notify_all()

    def read(self):
        """가장 최근 장면 (컬러, 시각). 같은 순간의 거리는 self.depth에 있다."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._read_seq, timeout=8) or self._item is None:
                return None
            self._read_seq = self._seq
            frame, t, self.depth = self._item
            return frame, t

    def close(self):
        self._stop = True
        self._thread.join(timeout=6)
        # 라이브러리가 카메라를 놓지 못하고 영영 돌아오지 않을 때가 있다. 그래도 앱은 끝나야 한다
        end = threading.Thread(target=self._end, daemon=True)
        end.start()
        end.join(timeout=3)
        self.stuck = end.is_alive()

    def _end(self):
        try:
            self.api("rs2_pipeline_stop", [P], self.pipe, ret=None)
        except RuntimeError:
            pass


def small_depth(depth, size):
    """거리를 줄인다. 앞뒤 거리가 섞여 없는 면이 생기지 않게 평균하지 않고 하나를 고른다."""
    return cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
