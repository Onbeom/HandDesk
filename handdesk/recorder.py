"""모션 녹화.

recordings/날짜_시각/
  video.mp4     거울 뒤집기와 화면 효과가 없는 원본 영상 (나중에 더 정밀한 모델로 재처리용)
  motion.jsonl  장면마다 한 줄: 촬영 시각 t(초), 손 목록(person은 주인 번호, 모르면 0), 몸 목록(id는 사람 번호)
  meta.json     해상도, 좌표 설명
  look.mp4      얼굴이나 몸을 바꾸거나 캐릭터를 씌우거나 펜으로 그린 화면(켜고 녹화했을 때만)
"""
import json
import queue
import threading
import time
from pathlib import Path

import cv2


class Recorder:
    def __init__(self, root, size, fps, mirrored, landmark_size=None, fov_x=None):
        base = Path(root) / time.strftime("%Y%m%d_%H%M%S")
        self.dir, n = base, 2
        while self.dir.exists():
            self.dir, n = Path(f"{base}_{n}"), n + 1
        self.dir.mkdir(parents=True)
        self.size, self.t0, self.count = size, None, 0
        self.video = cv2.VideoWriter(str(self.dir / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.video.isOpened():
            raise RuntimeError("녹화 파일을 만들 수 없습니다.")
        self.motion = open(self.dir / "motion.jsonl", "w", encoding="utf-8")
        meta = dict(version=3, width=size[0], height=size[1], nominal_fps=fps,
                    landmarks_mirrored=mirrored,
                    landmark_size=list(landmark_size or size),
                    image="x, y는 landmark_size 크기 화면의 픽셀(landmarks_mirrored면 좌우를 뒤집은 화면 기준), z는 손목 기준 상대 깊이",
                    world="손은 손 중심, 몸은 골반 중심 기준 추정 좌표(미터). 거울 반전 없는 실제 좌우. 카메라까지의 거리는 아님",
                    landmarks="손 MediaPipe Hands 21점, 몸 MediaPipe Pose 33점(사용자 기준 좌우). 떨림 보정 전 원값",
                    time="t가 실제 촬영 시각. video.mp4의 재생 속도는 근사값")
        if fov_x:
            meta["fov_x"] = fov_x
        (self.dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        # 고해상도 저장이 추적을 늦추지 않도록 따로 돌린다. 장면은 버리지 않는다.
        self._queue, self._fps, self._look = queue.Queue(maxsize=60), fps, None
        self._thread = threading.Thread(target=self._save, daemon=True)
        self._thread.start()

    def _save(self):
        while (item := self._queue.get()) is not None:
            frame, look = item
            self.video.write(frame)
            if look is not None:
                if self._look is None:
                    self._look = cv2.VideoWriter(str(self.dir / "look.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), self._fps, look.shape[1::-1])
                self._look.write(look)

    def write(self, raw_frame, t, hands, bodies=(), look=None):
        """look: 얼굴이나 몸을 바꾼 화면."""
        if self.t0 is None:
            self.t0 = t
        self._queue.put((raw_frame, look))
        rows = [dict(id=h.id, person=h.raw.person, side=h.side, score=round(h.raw.score, 3), pinch=h.pinching,
                     pinch_ratio=round(h.pinch_ratio, 3),
                     image=h.raw.points.round(2).tolist(), world=h.raw.world.round(5).tolist())
                for h in hands if h.visible]
        found = [dict(id=b.id, image=b.raw.points.round(2).tolist(), world=b.raw.world.round(5).tolist(),
                      visibility=b.raw.visibility.round(3).tolist()) for b in bodies if b.visible]
        self.motion.write(json.dumps(dict(frame=self.count, t=round(t - self.t0, 5), hands=rows, bodies=found)) + "\n")
        self.count += 1

    def close(self):
        self._queue.put(None)
        self._thread.join()
        self.video.release()
        if self._look:
            self._look.release()
        self.motion.close()
