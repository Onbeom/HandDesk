"""설치 파일(.deb)과 공개용 소스 폴더를 dist/에 만든다. Ubuntu 24.04(파이썬 3.12)용.

실행: .venv/bin/python tools/release.py [--source-only]

지금 .venv에 있는 꾸러미를 그대로 담으므로 내려받는 것이 없다. 넣을 것만 골라 담는다(뺄 것을 고르면 새로 생긴 개인 자료가 딸려 갈 수 있다).
다 만든 뒤 이 PC의 이름이나 홈 폴더 경로가 들어갔는지 훑어보고, 있으면 만들지 않는다.
"""
import argparse
import getpass
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from importlib.metadata import distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from handdesk import __version__                 # noqa: E402
from handdesk.launch import entry               # noqa: E402

# 꺼 둔 기능. 얼굴 변환은 남에게 나눠 줄 수 없는 모델을 쓴다
OFF = {"face", "head", "costume", "turn", "puppet", "avatar", "paint3d"}
OFF_TESTS = {"face", "head", "costume", "turn", "puppet", "avatar", "look", "link"}
TOOLS = ["release.py", "usual_hands.py", "open_motion.py"]
SCRIPTS = ["run.sh", "desktop.sh", "icon.sh", "export.sh", "blender.sh", "scan.sh"]
OFF_README = ["## 캐릭터 (꺼 둠)", "## 얼굴 변환과 몸 변환 (꺼 둠)", "## 가상 로봇", "## VMC (다른 프로그램의 캐릭터 움직이기, 시험)"]

# 앱이 실제로 불러오는 꾸러미(파이썬에서 부르는 이름). 여기 없는 것은 담지 않는다
NEEDS = ["PIL", "absl", "attr", "attrs", "contourpy", "cv2", "cycler", "dateutil", "flatbuffers", "fontTools", "google", "kiwisolver", "matplotlib",
         "mediapipe", "mpl_toolkits", "numpy", "onnxruntime", "packaging", "pyparsing", "scipy", "six"]
HUGE = "libonnxruntime_providers_cuda.so", "libonnxruntime_providers_tensorrt.so"      # 그래픽카드용(400MB). 물체 오려 내기는 CPU로 돌린다
DEPENDS = ["python3.12", "libgl1", "libglib2.0-0t64", "libegl1", "libgles2", "libx11-6", "libxext6", "libxfixes3", "libxtst6", "libsm6", "libice6",
           "libstdc++6", "fonts-noto-cjk", "libnotify-bin", "xdg-utils", "xdg-user-dirs", "x11-xserver-utils", "libglib2.0-bin", "libgtk-3-bin"]


def source(out):
    """공개용 소스."""
    for folder, off, ends in (("handdesk", OFF, (".py", ".npz", ".svg")), ("tests", {f"test_{n}" for n in OFF_TESTS}, (".py",))):
        (out / folder).mkdir(parents=True)
        for f in sorted((ROOT / folder).iterdir()):
            if f.is_file() and f.suffix in ends and f.stem not in off:
                shutil.copy2(f, out / folder)
    (out / "tools").mkdir()
    for n in TOOLS:
        shutil.copy2(ROOT / "tools" / n, out / "tools")
    for n in [*SCRIPTS, "requirements.txt", ".gitignore", "LICENSE", "NOTICE", "SECURITY.md"]:
        shutil.copy2(ROOT / n, out)
    for n in (*(p.relative_to(ROOT) for p in sorted((ROOT / "tools/windows").iterdir()) if p.is_file()), ".github/workflows/windows.yml", ".github/VULNERABILITY_REPORT.yml", ".github/ISSUE_TEMPLATE/config.yml"):
        (out / n).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / n, out / n)
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    parts = [p for p in re.split(r"(?m)^(?=## )", text) if p.splitlines()[0] not in OFF_README]
    text = "".join(parts).replace("`--stage`(3D 창을 켠 채 시작), `--robot`(로봇 창을 켠 채 시작)", "`--stage`(3D 창을 켠 채 시작)")
    text = "\n".join(s for s in text.split("\n") if '"로봇" 버튼' not in s)
    (out / "README.md").write_text(text, encoding="utf-8")
    (out / "THIRD_PARTY.md").write_text(third_party(), encoding="utf-8")


def packed():
    """담을 꾸러미의 배포 정보 [(배포, 최상위 이름들)]."""
    out = []
    for d in distributions():
        tops = {f.parts[0] for f in d.files or [] if f.parts[0] != ".." and not f.parts[0].endswith((".dist-info", "__pycache__"))}
        if tops & ({*NEEDS} | {f"{n}.py" for n in NEEDS}):
            out.append((d, tops))
    return sorted(out, key=lambda x: x[0].metadata["Name"].lower())


def third_party():
    rows = []
    for d, _ in packed():
        m = d.metadata
        kind = m.get("License-Expression") or next((c.rsplit(" :: ", 1)[1] for c in m.get_all("Classifier") or [] if c.startswith("License ::")), "") \
            or (m.get("License") or "").strip().split("\n")[0][:60]
        rows.append(f"| {m['Name']} | {d.version} | {kind} |")
    return "\n".join(["# 함께 쓰는 다른 사람의 것", "", "설치 파일에 든 꾸러미와 라이선스. 전체 글은 설치한 폴더의 `*.dist-info/`에 있다(우분투는 `/opt/handdesk/lib/`, 윈도우는 `_internal/`). onnxruntime은 `onnxruntime/` 폴더의 LICENSE와 ThirdPartyNotices.txt에 있다. 윈도우용에는 onnxruntime-gpu 대신 onnxruntime이 든다.", "",
                      "| 이름 | 판 | 라이선스 |", "|---|---|---|", *rows, "",
                      "opencv-contrib-python에는 FFmpeg(LGPL 2.1), Qt 5(LGPL 3), OpenSSL 1.1이, numpy와 scipy와 opencv에는 OpenBLAS(BSD), libgfortran(GPL 3, 실행 라이브러리 예외), libquadmath(LGPL 2.1)가 들어 있다. 라이브러리는 PyPI의 것을 고치지 않고 담았다.", "",
                      "소스를 받는 곳: https://github.com/opencv/opencv-python , https://ffmpeg.org/releases/ , https://download.qt.io/archive/qt/5.15/ , https://gcc.gnu.org/", "",
                      "모델", "", "- 손과 몸 추적: MediaPipe에 든 모델(Google, Apache-2.0). 새 규격에 맞게 다시 묶었다.",
                      "- 물체 오려 내기: SAM 2.1 Hiera Tiny(Meta, Apache-2.0)를 ONNX로 바꾼 것. https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX", ""])


def libs(out):
    """앱이 쓰는 파이썬 꾸러미."""
    out.mkdir(parents=True)
    skip = shutil.ignore_patterns("__pycache__", "tests", *HUGE, "*.pyi", "*.pxd", "*.h", "*.a")
    for d, tops in packed():
        site = Path(d.locate_file(""))
        info = next(f.parts[0] for f in d.files if f.parts[0].endswith(".dist-info"))
        for n in sorted(tops | {info}):
            src, dst = site / n, out / n
            if src.is_dir():
                shutil.copytree(src, dst, ignore=skip, dirs_exist_ok=True, symlinks=True)
            elif src.is_file():
                shutil.copy2(src, dst)


def deb(src, stage, out):
    app = stage / "opt/handdesk"
    shutil.copytree(src / "handdesk", app / "handdesk")
    for n in ("README.md", "THIRD_PARTY.md", "LICENSE", "NOTICE"):
        shutil.copy2(src / n, app)
    for n in ("mediapipe/hand-0.10.21.task", "mediapipe/pose-0.10.21.task", *(f"sam2.1-tiny/{a}.onnx{b}" for a in ("vision_encoder", "prompt_encoder_mask_decoder") for b in ("", "_data"))):
        (app / "models" / n).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "models" / n, app / "models" / n)
    libs(app / "lib")
    # /opt에는 쓸 수 없으므로 미리 번역해 둔다. 번역한 파일에 이 PC의 경로가 남지 않게 한다
    subprocess.run([sys.executable, "-m", "compileall", "-q", "-j", "8", "-s", str(stage), "-p", "/", "--invalidation-mode", "unchecked-hash", str(app)], check=True, stdout=subprocess.DEVNULL)
    files = {"usr/bin/handdesk": '#!/bin/sh\n# 켜져 있으면 끄고, 꺼져 있으면 켠다\nexport PYTHONPATH=/opt/handdesk:/opt/handdesk/lib PYTHONNOUSERSITE=1 PYTHONSAFEPATH=1\nexec /usr/bin/python3.12 -m handdesk.launch "$@"\n',
             "usr/share/applications/handdesk.desktop": entry("handdesk", "handdesk"),
             "usr/share/doc/handdesk/copyright": f"HandDesk {__version__}\n\n{(ROOT / 'NOTICE').read_text(encoding='utf-8')}\n{(ROOT / 'LICENSE').read_text(encoding='utf-8')}\n{third_party()}\nApache-2.0 전문: /usr/share/common-licenses/Apache-2.0\nLGPL 전문: /usr/share/common-licenses/LGPL-2.1, LGPL-3\n"}
    for n, text in files.items():
        (stage / n).parent.mkdir(parents=True, exist_ok=True)
        (stage / n).write_text(text, encoding="utf-8")
    icon = stage / "usr/share/icons/hicolor/scalable/apps/handdesk.svg"
    icon.parent.mkdir(parents=True)
    shutil.copy2(src / "handdesk/handdesk.svg", icon)
    for p in stage.rglob("*"):
        if not p.is_symlink():
            p.chmod(0o755 if p.is_dir() or p == stage / "usr/bin/handdesk" else 0o644)
    stage.chmod(0o755)
    size = sum(p.lstat().st_size for p in stage.rglob("*") if p.is_file()) // 1024
    (stage / "DEBIAN").mkdir(mode=0o755)
    (stage / "DEBIAN/control").write_text(f"""Package: handdesk
Version: {__version__}
Architecture: amd64
Maintainer: HandDesk <noreply@users.noreply.github.com>
Installed-Size: {size}
Depends: {', '.join(DEPENDS)}
Section: utils
Priority: optional
Description: Control the desktop with your hands through a webcam
 카메라 앞의 손으로 마우스를 옮기고, 누르고, 끌고, 스크롤한다. 장치를 끼지 않는다.
""", encoding="utf-8")
    leaks(stage)
    subprocess.run(["dpkg-deb", "--root-owner-group", "-Zxz", "-z6", "--build", str(stage), str(out)], check=True, stdout=subprocess.DEVNULL)


def leaks(folder):
    """이 PC의 이름과 홈 경로가 든 파일이 있으면 멈춘다."""
    me = getpass.getuser()
    words = [str(Path.home()), f"/{me}/", socket.gethostname(), str(ROOT)]
    r = subprocess.run(["grep", "-rlaF", *(x for w in {*words} if len(w) > 3 for x in ("-e", w)), str(folder)], capture_output=True, text=True)
    if r.stdout.strip():
        sys.exit(f"이 PC의 정보가 든 파일이 있어 멈춥니다:\n{r.stdout}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-only", action="store_true", help="소스 폴더만 만든다")
    p.add_argument("--out", type=Path, default=ROOT / "dist")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    src = a.out / "source"
    if src.exists() and any(src.iterdir()) and not (src / "THIRD_PARTY.md").exists():
        sys.exit(f"{src}에 이 도구가 만들지 않은 것이 있어 멈춥니다")
    for old in src.iterdir() if src.exists() else ():       # 올릴 때 쓰는 .git은 남긴다
        if old.name != ".git":
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    source(src)
    leaks(src)
    print(f"소스: {src}")
    if not a.source_only:
        out = a.out / f"handdesk_{__version__}_ubuntu24.04_amd64.deb"
        with tempfile.TemporaryDirectory(dir=a.out) as t:
            deb(src, Path(t) / "deb", out)
        print(f"설치 파일: {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
