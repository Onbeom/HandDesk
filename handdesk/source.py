"""영상 입력: 웹캠(항상 최신 장면), 동영상 파일, 녹화 폴더."""
import json
import threading
import time
from pathlib import Path

import cv2

from .places import WIN


class Webcam:
    live = True

    def __init__(self, index=0, width=1920, height=1080, fps=30):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if WIN else cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"웹캠 {index}번을 열 수 없습니다. 다른 프로그램이 쓰고 있는지 확인하세요.")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or fps
        self._cond = threading.Condition()
        self._item, self._seq, self._read_seq, self._stop = None, 0, 0, False
        self.gap, self._last = 0.1, None        # 카메라가 장면을 주는 간격(초). 처리 속도와는 상관없다
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop:
            ok, frame = self.cap.read()
            with self._cond:
                now = time.monotonic()
                self.gap = 0.95 * self.gap + 0.05 * min(now - (self._last or now), 0.5) if self._last else self.gap
                self._item, self._last = (frame, now) if ok else None, now
                self._seq += 1
                self._cond.notify_all()
            if not ok:
                return

    def read(self):
        """처리가 늦으면 밀린 장면을 건너뛰고 가장 최근 장면을 준다."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._read_seq, timeout=5):
                return None
            self._read_seq = self._seq
            return self._item

    def close(self):
        self._stop = True
        self._thread.join(timeout=2)
        self.cap.release()


class VideoFile:
    """동영상 또는 녹화 폴더. 녹화 폴더면 저장된 실제 촬영 시각을 쓴다."""
    live = False

    def __init__(self, path):
        path = Path(path)
        self.times = None
        if path.is_dir():
            with open(path / "motion.jsonl", encoding="utf-8") as f:
                self.times = [json.loads(line)["t"] for line in f]
            path = path / "video.mp4"
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"영상을 열 수 없습니다: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.i = 0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        t = self.times[self.i] if self.times and self.i < len(self.times) else self.i / self.fps
        self.i += 1
        return frame, t

    def close(self):
        self.cap.release()
