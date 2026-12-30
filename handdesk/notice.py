"""저장한 파일이 어디 있는지 컴퓨터의 알림으로 알린다. 알림을 누르면 그 폴더가 열린다."""
import subprocess
import threading
from pathlib import Path

from .places import WIN, show


def short(path):
    """화면에 보일 자리. 홈 폴더는 ~로 줄인다."""
    path = Path(path).resolve()
    return f"~/{path.relative_to(Path.home())}" if path.is_relative_to(Path.home()) else str(path)


def reveal(path):
    """파일 관리자에서 그 파일을 고른 채 폴더를 연다. 안 되면 폴더만 연다."""
    if WIN:
        subprocess.Popen(f'explorer /select,"{Path(path).resolve()}"')
        return
    asked = ["gdbus", "call", "--session", "--dest", "org.freedesktop.FileManager1", "--object-path", "/org/freedesktop/FileManager1",
             "--method", "org.freedesktop.FileManager1.ShowItems", str([Path(path).resolve().as_uri()]), ""]
    try:
        if subprocess.run(asked, capture_output=True, timeout=10).returncode == 0:
            return
    except (OSError, subprocess.TimeoutExpired):
        pass
    show(Path(path).resolve().parent)


def tell(title, path):
    """알림을 띄운다. 기다리지 않으며, 알림을 띄우지 못해도 앱은 계속 돈다."""
    def run():
        try:
            if WIN:
                from .win import toast
                toast(title, short(path), Path(path).resolve().parent)
                return
            chosen = subprocess.run(["notify-send", "-a", "HandDesk", "-i", str(Path(path).resolve()), "-A", "default=열기", "-A", "open=폴더 열기", title, short(path)],
                                    capture_output=True, text=True).stdout.strip()
            if chosen:
                reveal(path)
        except (OSError, subprocess.TimeoutExpired) as e:
            print(f"알림을 띄우지 못했습니다: {e}", flush=True)
    threading.Thread(target=run, daemon=True).start()
