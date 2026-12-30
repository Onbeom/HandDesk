"""아이콘으로 켜고 끄기. 진짜 앱 대신 이름만 같은 빈 프로그램을 띄우고, 없는 화면 번호를 써서 사용자의 앱을 건드리지 않는다."""
import os
import subprocess
import sys
import threading
import time

import pytest

from handdesk import launch, places

FAKE = "import signal, sys, time; signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); print('켜짐', flush=True); time.sleep(60)"


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """(알림들, 앱을 흉내 내는 것을 띄우는 함수)."""
    said, live = [], []
    monkeypatch.setenv("DISPLAY", ":7731")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(launch, "LOG", tmp_path / "handdesk.log")
    monkeypatch.setattr(launch, "BEGAN", tmp_path / "handdesk.began")
    monkeypatch.setattr(launch, "tell", lambda words, more="", bad=False: said.append((words, more)))

    def start(*more, display=":7731"):
        p = subprocess.Popen([sys.executable, "-c", FAKE, "-m", "handdesk.app", *more], stdout=subprocess.PIPE, env=os.environ | {"DISPLAY": display})
        p.stdout.readline()
        live.append(p)
        return p
    yield said, start
    for p in live:
        p.kill()
        p.wait()


def test_only_the_app_on_this_screen_counts(desk):
    _, start = desk
    assert launch.running() == []
    start("--headless")
    start(display=":7732")
    assert launch.running() == []
    p = start()
    assert [pid for pid, _ in launch.running()] == [p.pid] and launch.running()[0][1] < 5


def test_second_press_quits_but_not_while_starting(desk, monkeypatch):
    said, start = desk
    p = start()
    assert launch.switch([]) == 0 and p.poll() is None and "켜는 중" in said[-1][0]
    monkeypatch.setattr(launch, "SOON", 0.0)
    monkeypatch.setattr(launch, "running", lambda real=launch.running: [x for x in real() if p.poll() is None])     # 부모가 거둬야 목록에서 사라진다
    assert launch.switch([]) == 0 and p.wait(5) == 0 and "껐습니다" in said[-1][0]
    assert launch.switch(["--off"]) == 0 and "켜져 있지 않습니다" in said[-1][0]


@pytest.mark.skipif(os.name == "nt", reason="윈도우의 것은 test_win.py")
def test_press_while_quitting_does_not_start_it_again(desk):
    import fcntl
    said, start = desk
    start()
    with open(os.path.join(os.environ["XDG_RUNTIME_DIR"], "handdesk.lock"), "w") as lock:       # 먼저 누른 것이 끄는 중
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert launch.switch([]) == 0 and "끄는 중" in said[-1][0] and len(said) == 1


def test_press_right_after_quitting_does_not_start_it_again(desk, monkeypatch):
    said, start = desk
    p = start()
    monkeypatch.setattr(launch, "SOON", 0.0)
    monkeypatch.setattr(launch, "running", lambda real=launch.running: [x for x in real() if p.poll() is None])
    first = threading.Thread(target=launch.switch, args=([],))
    first.start()
    p.wait(5)
    until = time.monotonic() + 5
    while not said and time.monotonic() < until:
        time.sleep(0.02)
    monkeypatch.setattr(launch.subprocess, "Popen", lambda *a, **k: pytest.fail("도로 켰다"))
    assert "껐습니다" in said[-1][0] and launch.switch([]) == 0 and "끄는 중" in said[-1][0]
    first.join(5)


def test_asking_to_start_another_way_does_not_quit(desk, monkeypatch):
    said, start = desk
    p = start()
    monkeypatch.setattr(launch, "SOON", 0.0)
    assert launch.switch(["--desktop"]) == 0 and p.poll() is None and "이미 켜져" in said[-1][0]


def test_other_programs_do_not_get_our_python_settings(monkeypatch):
    for k, v in launch.env(PYTHONNOUSERSITE="1").items():
        monkeypatch.setenv(k, v)
    assert not {"PYTHONPATH", "PYTHONSAFEPATH", "PYTHONNOUSERSITE", "PYTHONUTF8"} & set(places.outside()) and "HOME" in places.outside()
    given = []
    monkeypatch.setattr(places.subprocess, "Popen", lambda args, **k: given.append(k["env"]))
    from handdesk import signs
    places.show("/"), signs.launch("org.gnome.Calculator")
    assert len(given) == 2 and not any("PYTHONSAFEPATH" in e for e in given)
    monkeypatch.setenv("PYTHONPATH", f"{launch.CODE}{os.pathsep}/opt/ros/lib")
    assert places.outside()["PYTHONPATH"] == "/opt/ros/lib"


def test_reason_is_told_when_it_does_not_start(desk, monkeypatch):
    said, _ = desk
    begin = subprocess.Popen
    code = "import sys; print('I0000 00:00 gl_context'); sys.exit('웹캠을 열 수 없습니다.')"
    monkeypatch.setattr(launch.subprocess, "Popen", lambda args, **k: begin([sys.executable, "-c", code], **k))
    assert launch.switch([]) == 1
    assert "켭니다" in said[0][0] and said[-1] == ("HandDesk가 꺼졌습니다", "웹캠을 열 수 없습니다.")
    code = "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"         # 켜지는 도중에 끈 것은 알리지 않는다
    assert launch.switch([]) == 0 and "켭니다" in said[-1][0]


def test_only_our_own_packages_are_passed_on(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", f"/opt/ros/lyrical/lib/python{os.pathsep}{launch.CODE / 'lib'}")
    got = launch.env(OPENBLAS_NUM_THREADS="2")
    assert got["PYTHONPATH"].split(os.pathsep) == [str(launch.CODE), str(launch.CODE / "lib")] and got["OPENBLAS_NUM_THREADS"] == "2" and "HOME" in got


def test_icons_are_placed_and_removed(tmp_path, monkeypatch):
    files = tmp_path / "applications" / "handdesk.desktop", tmp_path / "Desktop" / "HandDesk.desktop"
    files[1].parent.mkdir()
    monkeypatch.setattr(launch, "places", lambda: files)
    launch.install()
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert os.access(f, os.X_OK) and "--off" in text and str(launch.ICON) in text and launch.ICON.exists()
        try:
            r = subprocess.run(["desktop-file-validate", str(f)], capture_output=True, text=True)
            assert "error" not in r.stdout + r.stderr, r.stdout
        except FileNotFoundError:
            pass
    launch.uninstall()
    assert not any(f.exists() for f in files)
