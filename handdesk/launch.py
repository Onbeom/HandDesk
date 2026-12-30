"""아이콘으로 켜고 끈다. 켜져 있을 때 다시 누르면 끈다.

    python -m handdesk.launch            켜기. 켜져 있으면 끄기 (뒤에 앱의 옵션을 붙일 수 있음)
    python -m handdesk.launch --off      끄기만
    python -m handdesk.launch --install  프로그램 목록과 바탕화면에 아이콘 놓기 (--uninstall 치우기)

터미널이 없으므로 켜지 못한 까닭은 컴퓨터 알림으로 보이고, 기록은 handdesk.log에 남긴다.
"""
import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from .places import CODE, HOME, WIN, env

if WIN:
    from . import win
else:
    import fcntl

LOG = HOME / "handdesk.log"
BEGAN = HOME / "handdesk.began"     # 윈도우에서 켠 때를 알려고 둔다
ICON = Path(__file__).resolve().parent / "handdesk.svg"
SOON = 6.0              # 켠 지 이만큼(초) 안에 또 누른 것은 끄려는 것이 아니라 켜지기를 기다리다 누른 것이다

AGAIN = 1.0             # 끈 뒤 이만큼(초)은 또 눌러도 켜지 않는다. 금방 꺼지면 겹쳐 누른 것이 도로 켜는 것으로 보이기 때문이다


def tell(words, more="", bad=False):
    """알림. bad: 켜지 못한 것처럼 놓치면 안 되는 것."""
    try:
        if WIN:
            win.warn(words, more) if bad else win.toast(words, more)
            return
        subprocess.run(["notify-send", "-a", "HandDesk", "-i", str(ICON), words, more], timeout=5, capture_output=True)
    except (OSError, subprocess.TimeoutExpired):
        pass
    print(words, more, flush=True)


def running():
    """이 화면에서 돌고 있는 앱 [(번호, 켠 지 몇 초)]. 창 없이 영상을 처리하는 것과 다른 화면의 것은 세지 않는다."""
    if WIN:
        return [(0, time.time() - BEGAN.stat().st_mtime if BEGAN.exists() else SOON)] if win.running() else []
    out, here = [], b"DISPLAY=" + os.environ.get("DISPLAY", "").encode()
    for p in Path("/proc").glob("[0-9]*"):
        try:
            words = (p / "cmdline").read_bytes().split(b"\0")
            if b"handdesk.app" not in words[1:] or words[words.index(b"handdesk.app") - 1] != b"-m" or b"--headless" in words:
                continue
            if p.stat().st_uid != os.getuid() or here not in (p / "environ").read_bytes().split(b"\0"):
                continue
            began = int((p / "stat").read_text().rpartition(")")[2].split()[19]) / os.sysconf("SC_CLK_TCK")
            out.append((int(p.name), time.clock_gettime(time.CLOCK_BOOTTIME) - began))
        except (OSError, ValueError):
            pass                # 보는 사이에 끝난 프로그램
    return out


def off(found, wait=20.0):
    """끝내라고 알리고 기다린다. 녹화를 저장하는 중일 수 있으므로 억지로 끝내지 않는다."""
    if WIN:
        win.running(stop=True)
    for pid, _ in found if not WIN else ():
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    until = time.monotonic() + wait
    while time.monotonic() < until:
        if not {pid for pid, _ in running()} & {pid for pid, _ in found}:
            return True
        time.sleep(0.1)
    return False


def why(log):
    """기록에서 켜지 못한 까닭. 라이브러리가 남긴 줄은 뺀다."""
    lines = [s.strip() for s in log.splitlines() if s.strip() and not s.startswith(("I0000", "W0000", "E0000", "INFO:", "WARNING:", "  "))]
    return lines[-1] if lines else ""


@contextlib.contextmanager
def alone():
    """두 번 누른 것이 함께 켜지지 않게 하나씩 한다. 먼저 누른 것이 아직 켜거나 끄는 중이면 False. 기다렸다가 하면 끄는 동안 또 누른 것이 도로 켠다."""
    if WIN:
        with win.Alone() as mine:
            yield mine
    else:
        with open(Path(os.environ.get("XDG_RUNTIME_DIR") or HOME) / "handdesk.lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                mine = True
            except BlockingIOError:
                mine = False
            yield mine


def switch(args):
    """켜져 있으면 끄고, 꺼져 있으면 켜서 끝날 때까지 지켜본다."""
    with alone() as mine:
        if not mine:
            tell("HandDesk를 켜거나 끄는 중입니다", "잠시만 기다려 주세요")
            return 0
        found = running()
        if "--off" in args or found and not args and min(age for _, age in found) >= SOON:
            if not found:
                tell("HandDesk가 켜져 있지 않습니다")
            elif off(found):
                tell("HandDesk를 껐습니다")
                time.sleep(AGAIN)       # 차례(alone)를 쥔 채 기다린다
            else:
                tell("HandDesk를 끝내는 중입니다", "녹화를 저장하고 있을 수 있습니다")
            return 0
        if found:
            if min(age for _, age in found) < SOON:
                tell("HandDesk를 켜는 중입니다", "잠시만 기다려 주세요")
            else:                       # "바탕화면 조작으로 켜기"처럼 켜라고 한 것이다. 끄지 않는다
                tell("HandDesk가 이미 켜져 있습니다", "다르게 켜려면 먼저 끄세요")
            return 0
        BEGAN.touch()
        held = win.quitting() if WIN else None      # noqa: F841  앱이 뜨기 전에 또 눌러도 켜져 있는 것으로 보이게 지켜보는 동안 쥐고 있는다
        with open(LOG, "w", encoding="utf-8") as log:
            app = subprocess.Popen([sys.executable, "-m", "handdesk.app", *args], stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env())
    tell("HandDesk를 켭니다", "끄려면 아이콘을 한 번 더 누르세요")
    code = app.wait()
    if held:                            # 까닭을 보이는 동안에도 다시 켤 수 있게 놓는다
        held.close()
    if code == -signal.SIGTERM:         # 켜지는 도중에 껐다
        return 0
    if code:
        tell("HandDesk가 꺼졌습니다", why(LOG.read_text(encoding="utf-8", errors="replace")) or f"까닭을 알 수 없습니다({code}). 기록: {LOG}", bad=True)
    return code


def entry(command, icon):
    """.desktop 파일의 내용."""
    text = ["[Desktop Entry]", "Type=Application", "Name=HandDesk", "Comment=Control the desktop with your hands",
            "Comment[ko]=손으로 바탕화면을 조작합니다. 켜져 있을 때 다시 누르면 꺼집니다", f"Exec={command}", f"Icon={icon}", "Terminal=false",
            "Categories=Utility;Accessibility;", "Keywords=hand;gesture;손;제스처;", "StartupNotify=false", "StartupWMClass=HandDesk", "Actions=desk;depth;off;"]
    for key, name, ko, option in (("desk", "Start on the desktop", "바탕화면 조작으로 켜기", "--desktop"),
                                  ("depth", "Start with RealSense", "RealSense로 켜기", "--realsense"), ("off", "Quit", "끄기", "--off")):
        text += ["", f"[Desktop Action {key}]", f"Name={name}", f"Name[ko]={ko}", f"Exec={command} {option}"]
    return "\n".join(text) + "\n"


def places():
    """아이콘을 두는 자리: 프로그램 목록, 바탕화면."""
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    try:
        desk = subprocess.run(["xdg-user-dir", "DESKTOP"], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        desk = ""
    return data / "applications" / "handdesk.desktop", Path(desk or Path.home() / "Desktop") / "HandDesk.desktop"


def install():
    if WIN:
        print("윈도우에서는 설치 파일(HandDesk-Setup.exe)이 아이콘을 놓습니다")
        return
    text = entry(f'env --chdir="{CODE}" "{sys.executable}" -m handdesk.launch', ICON)
    for path in places():
        if path.parent.is_dir() or path.parent.name == "applications":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            path.chmod(0o755)
            subprocess.run(["gio", "set", str(path), "metadata::trusted", "true"], capture_output=True)      # 바탕화면의 아이콘은 믿는다고 표시해야 눌린다
            print(f"아이콘을 놓았습니다: {path}")


def uninstall():
    for path in places():
        path.unlink(missing_ok=True)
    print("아이콘을 치웠습니다")


if __name__ == "__main__":
    given = sys.argv[1:]
    sys.exit(install() if given == ["--install"] else uninstall() if given == ["--uninstall"] else switch(given))
