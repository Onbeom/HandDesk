# 함께 쓰는 다른 사람의 것

설치 파일에 든 꾸러미와 라이선스. 전체 글은 설치한 폴더의 `*.dist-info/`에 있다(우분투는 `/opt/handdesk/lib/`, 윈도우는 `_internal/`). onnxruntime은 `onnxruntime/` 폴더의 LICENSE와 ThirdPartyNotices.txt에 있다. 윈도우용에는 onnxruntime-gpu 대신 onnxruntime이 든다.

| 이름 | 판 | 라이선스 |
|---|---|---|
| absl-py | 2.5.1 | Apache-2.0 |
| attrs | 26.1.0 | MIT |
| contourpy | 1.3.3 | BSD License |
| cycler | 0.12.1 | BSD License |
| flatbuffers | 26.12.11 | Apache 2.0 |
| fonttools | 4.69.1 | MIT |
| kiwisolver | 1.5.1 | BSD License |
| matplotlib | 3.11.2 | Python Software Foundation License |
| mediapipe | 0.10.21 | Apache Software License |
| numpy | 1.26.4 | BSD License |
| onnxruntime-gpu | 1.26.0 | MIT License |
| opencv-contrib-python | 4.11.0.86 | Apache Software License |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| pillow | 13.0.0 | MIT-CMU |
| protobuf | 4.25.9 | 3-Clause BSD License |
| pyparsing | 3.3.4 | MIT |
| python-dateutil | 4.0.0 | BSD-3-Clause |
| scipy | 1.17.1 | BSD License |

opencv-contrib-python에는 FFmpeg(LGPL 2.1), Qt 5(LGPL 3), OpenSSL 1.1이, numpy와 scipy와 opencv에는 OpenBLAS(BSD), libgfortran(GPL 3, 실행 라이브러리 예외), libquadmath(LGPL 2.1)가 들어 있다. 라이브러리는 PyPI의 것을 고치지 않고 담았다.

소스를 받는 곳: https://github.com/opencv/opencv-python , https://ffmpeg.org/releases/ , https://download.qt.io/archive/qt/5.15/ , https://gcc.gnu.org/

모델

- 손과 몸 추적: MediaPipe에 든 모델(Google, Apache-2.0). 새 규격에 맞게 다시 묶었다.
- 물체 오려 내기: SAM 2.1 Hiera Tiny(Meta, Apache-2.0)를 ONNX로 바꾼 것. https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX
