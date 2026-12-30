"""손과 몸 추적 모델을 그래픽카드에서 돌린다.

구형 mp.solutions는 CPU에서만 돈다. 같은 패키지에 든 모델 파일로 새 Tasks API용 묶음(.task)을 만들어 쓴다.
따로 받는 파일은 없고, 묶음은 처음 한 번 models/mediapipe/에 만든다.
"""
import os
import threading
import zipfile
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parent.parent / "models" / "mediapipe"
_state = {}
# 모델마다 그래픽 문맥이 따로라서 한꺼번에 부르면 서로 기다리느라 오히려 느려진다
_turn = threading.BoundedSemaphore(int(os.environ.get("HANDDESK_GPU_JOBS", 2)))


def _described(path, mean, std):
    """입력 값 범위 설명이 빠진 모델에 설명을 붙인다. 붙이지 않으면 Tasks API가 거부한다."""
    import flatbuffers
    from mediapipe.tasks.metadata import metadata_schema_py_generated as M
    from mediapipe.tasks.metadata import schema_py_generated as T
    from mediapipe.tasks.python.metadata import metadata
    data = bytearray(Path(path).read_bytes())
    graph = T.ModelT.InitFromObj(T.Model.GetRootAsModel(data, 0)).subgraphs[0]
    image, unit, info = M.TensorMetadataT(), M.ProcessUnitT(), M.SubGraphMetadataT()
    image.name, image.content = "image", M.ContentT()
    image.content.contentPropertiesType = M.ContentProperties.ImageProperties
    image.content.contentProperties = M.ImagePropertiesT()
    image.content.contentProperties.colorSpace = M.ColorSpaceType.RGB
    unit.optionsType, unit.options = M.ProcessUnitOptions.NormalizationOptions, M.NormalizationOptionsT()
    unit.options.mean, unit.options.std = [mean], [std]
    image.processUnits = [unit]
    info.inputTensorMetadata, info.outputTensorMetadata = [image], [M.TensorMetadataT() for _ in graph.outputs]
    model = M.ModelMetadataT()
    model.subgraphMetadata = [info]
    b = flatbuffers.Builder(0)
    b.Finish(model.Pack(b), b"M001")
    p = metadata.MetadataPopulator.with_model_buffer(data)
    p.load_metadata_buffer(b.Output())
    p.populate()
    return bytes(p.get_model_buffer())


def _bundle(kind):
    import mediapipe as mp
    out = HOME / f"{kind}-{mp.__version__}.task"
    if out.exists():
        return out
    src = Path(mp.__file__).parent / "modules"
    if kind == "hand":
        parts = {"hand_detector.tflite": (src / "palm_detection/palm_detection_full.tflite").read_bytes(),
                 "hand_landmarks_detector.tflite": (src / "hand_landmark/hand_landmark_full.tflite").read_bytes()}
    else:
        parts = {"pose_detector.tflite": _described(src / "pose_detection/pose_detection.tflite", 127.5, 127.5),
                 "pose_landmarks_detector.tflite": _described(src / "pose_landmark/pose_landmark_full.tflite", 0.0, 255.0)}
    HOME.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(f".{os.getpid()}.part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        for name, data in parts.items():
            z.writestr(name, data)
    part.replace(out)
    return out


class Landmarker:
    """kind: "hand" 또는 "pose". 호출하면 Tasks API의 결과를 그대로 준다."""

    def __init__(self, kind, most, detect, track, single=False):
        """single: 앞 장면을 이어 보지 않고 그림마다 처음부터 찾는다."""
        from mediapipe.tasks import python as tasks
        from mediapipe.tasks.python import vision as v
        base = tasks.BaseOptions(model_asset_path=str(_bundle(kind)), delegate=tasks.BaseOptions.Delegate.GPU)
        same = dict(base_options=base, running_mode=v.RunningMode.IMAGE if single else v.RunningMode.VIDEO)
        if kind == "hand":
            self._m = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
                num_hands=most, min_hand_detection_confidence=detect, min_hand_presence_confidence=track,
                min_tracking_confidence=track, **same))
        else:
            self._m = v.PoseLandmarker.create_from_options(v.PoseLandmarkerOptions(
                num_poses=most, min_pose_detection_confidence=detect, min_pose_presence_confidence=track,
                min_tracking_confidence=track, **same))
        self._n, self._single = 0, single

    def __call__(self, rgb):
        import mediapipe as mp
        self._n += 33
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with _turn:
            return self._m.detect(image) if self._single else self._m.detect_for_video(image, self._n)

    def close(self):
        self._m.close()


def available():
    """그래픽카드에서 실제로 돌려 보고 답한다. HANDDESK_CPU=1이면 쓰지 않는다."""
    if "ok" not in _state:
        _state["ok"] = False
        if not os.environ.get("HANDDESK_CPU") and os.name != "nt":      # 윈도우용 mediapipe에는 그래픽카드 부분이 없다
            try:
                for kind in ("hand", "pose"):
                    m = Landmarker(kind, 1, 0.5, 0.5)
                    m(np.zeros((256, 256, 3), np.uint8))
                    m.close()
                _state["ok"] = True
            except Exception as e:
                print(f"그래픽카드를 쓰지 못해 CPU로 추적합니다: {str(e)[:200]}", flush=True)
    return _state["ok"]
