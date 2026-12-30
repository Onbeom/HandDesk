# HandDesk.exe를 만드는 설정:  pyinstaller tools/windows/handdesk.spec
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, copy_metadata

root = Path(SPECPATH).parent.parent
modules = [f"handdesk.{p.stem}" for p in (root / "handdesk").glob("*.py") if p.stem != "__init__"]
datas = [(str(root / "handdesk" / n), "handdesk") for n in ("usual_hands.npz", "handdesk.svg")] + collect_data_files("mediapipe")
datas += collect_data_files("onnxruntime", includes=["LICENSE", "ThirdPartyNotices.txt"]) + collect_data_files("cv2", includes=["LICENSE*"])
datas += [(str(p), "models/sam2.1-tiny") for p in (root / "models/sam2.1-tiny").glob("*")]
datas += [(str(root / n), ".") for n in ("LICENSE", "THIRD_PARTY.md", "README.md")]
for name in ("mediapipe", "opencv-contrib-python", "numpy", "scipy", "onnxruntime", "pillow", "protobuf", "absl-py", "flatbuffers", "attrs", "matplotlib"):
    datas += copy_metadata(name)            # 라이선스 글이 여기에 있다
binaries = collect_dynamic_libs("mediapipe")

a = Analysis([str(root / "tools/windows/start.py")], pathex=[str(root)], binaries=binaries, datas=datas, hiddenimports=[*modules, "cv2_enumerate_cameras"],
             excludes=["jax", "jaxlib", "torch", "tensorflow", "pytest", "IPython", "tkinter", "sounddevice"])
exe = EXE(PYZ(a.pure), a.scripts, [("X utf8", None, "OPTION")], exclude_binaries=True, name="HandDesk", console=False, icon=str(root / "build/handdesk.ico"))
COLLECT(exe, a.binaries, a.datas, name="HandDesk")
