"""파일을 두는 자리와 컴퓨터마다 다른 것들.

이 폴더에 쓸 수 있으면 여기에, 설치판이면 홈의 HandDesk 폴더에 녹화와 설정을 둔다.
"""
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

WIN = os.name == "nt"
EXE = getattr(sys, "frozen", False)                     # 윈도우 설치판
CODE = Path(__file__).resolve().parent.parent           # 프로그램과 모델
HOME = Path(os.environ.get("HANDDESK_HOME") or (CODE if os.access(CODE, os.W_OK) and not EXE else Path.home() / "HandDesk")).absolute()
HOME.mkdir(parents=True, exist_ok=True)


def env(**more):
    """따로 띄우는 우리 프로그램에 줄 환경. ROS처럼 다른 곳의 파이썬 꾸러미나 지금 폴더의 파일이 섞이지 않게 우리 것만 둔다."""
    if EXE:                     # exe는 파이썬 환경 값을 보지 않는다
        return os.environ | more
    ours = [s for s in os.environ.get("PYTHONPATH", "").split(os.pathsep) if s and Path(s).resolve().is_relative_to(CODE)]
    return os.environ | {"PYTHONPATH": os.pathsep.join(dict.fromkeys([str(CODE), *ours])), "PYTHONSAFEPATH": "1", "PYTHONUTF8": "1"} | more


def outside():
    """브라우저나 편집기처럼 남의 프로그램을 띄울 때 줄 환경. env()와 설치판의 시작 파일이 바꿔 둔 파이썬 설정을 넘기면 그 안에서 돌리는 파이썬이 깨진다."""
    if EXE:
        return dict(os.environ)
    rest = [s for s in os.environ.get("PYTHONPATH", "").split(os.pathsep) if s and not Path(s).resolve().is_relative_to(CODE)]
    clean = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONSAFEPATH", "PYTHONNOUSERSITE", "PYTHONUTF8")}
    return clean | ({"PYTHONPATH": os.pathsep.join(rest)} if rest else {})


def apart(slow=False):
    """앱을 꺼도 남아 있게 따로 띄우는 Popen의 옵션. slow: 화면 조작이 끊기지 않게 우선순위를 낮춘다."""
    if WIN:
        return dict(creationflags=subprocess.CREATE_NO_WINDOW | (subprocess.BELOW_NORMAL_PRIORITY_CLASS if slow else 0))
    return dict(start_new_session=True) | (dict(preexec_fn=lambda: os.nice(10)) if slow else {})


def show(path):
    """폴더나 파일을 컴퓨터에 정해 둔 프로그램으로 연다."""
    if WIN:
        os.startfile(path)
    else:
        subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=outside(), **apart())


def read_image(path, how=cv2.IMREAD_COLOR):
    """그림 파일. 없거나 못 읽으면 None. cv2.imread는 윈도우에서 한글이 든 자리를 못 읽는다."""
    try:
        return cv2.imdecode(np.fromfile(path, np.uint8), how)
    except (OSError, cv2.error):
        return None


def write_image(path, img, options=()):
    ok, data = cv2.imencode(Path(path).suffix, img, list(options))
    if ok:
        data.tofile(path)
    return ok
