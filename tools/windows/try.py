"""만든 HandDesk.exe를 진짜로 켜 본다: 영상을 처리하고, 창을 띄웠다가 아이콘으로 끄듯 끈다. 카메라 대신 지어낸 영상을 쓴다."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

exe, home = Path(sys.argv[1]).resolve(), Path(tempfile.mkdtemp()) / "한글 폴더"
home.mkdir()
film, env = home / "영상.mp4", os.environ | {"HANDDESK_HOME": str(home)}
out = cv2.VideoWriter(str(film), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
for i in range(2400):             # 80초. 켜 보고 끄기 전에 끝나지 않게
    out.write(cv2.circle(np.full((360, 640, 3), 90, np.uint8), (100 + i % 400, 180), 30, (120, 160, 220), -1))
out.release()


def run(*args, wait=120):
    with open(home / "기록.txt", "wb") as log:
        code = subprocess.run([str(exe), *args], env=env, stdout=log, stderr=log, timeout=wait).returncode
    said = (home / "기록.txt").read_text(encoding="utf-8", errors="replace")
    print(args, code, said[-1500:], flush=True)
    return code, said


code, said = run("-m", "handdesk.app", "--input", str(film), "--headless", "--render", str(home / "결과.mp4"), "--max-frames", "60")
assert code == 0 and "장면 60개" in said, "영상을 처리하지 못했습니다"
views = cv2.VideoCapture(str(home / "결과.mp4"))
assert views.read()[0], "결과 영상이 없습니다"

on = subprocess.Popen([str(exe), "--input", str(film)], env=env)
until = time.time() + 90
import ctypes                           # noqa: E402
while not ctypes.windll.user32.FindWindowW(None, "HandDesk") and time.time() < until:
    assert on.poll() is None, (home / "handdesk.log").read_text(encoding="utf-8", errors="replace")[-1500:]
    time.sleep(0.5)
assert time.time() < until, "창이 뜨지 않았습니다\n" + (home / "handdesk.log").read_text(encoding="utf-8", errors="replace")[-1500:]
time.sleep(7)
assert subprocess.run([str(exe)], env=env, timeout=60).returncode == 0
assert on.wait(30) == 0, "다시 눌러도 꺼지지 않았습니다"
print((home / "handdesk.log").read_text(encoding="utf-8", errors="replace")[-800:])
print("exe: 켜기, 영상 처리, 끄기 모두 됨")
