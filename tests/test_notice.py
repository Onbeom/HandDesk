"""저장한 곳 알림. 진짜 알림은 띄우지 않는다."""
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from handdesk import notice


@pytest.fixture
def ran(monkeypatch):
    """돌린 명령들. answer[0]: 알림에서 고른 것."""
    log, answer = [], ["open"]

    def run(cmd, **_):
        log.append(cmd)
        return SimpleNamespace(stdout=answer[0] + "\n" if cmd[0] == "notify-send" else "", returncode=0)
    monkeypatch.setattr(notice.subprocess, "run", run)
    monkeypatch.setattr(notice.subprocess, "Popen", lambda cmd, **_: log.append(cmd))
    return log, answer


def finish():
    for t in threading.enumerate():
        if t is not threading.current_thread() and t.daemon and "run" in t.name:
            t.join(2)


def test_tells_where_the_file_is_and_opens_the_folder_when_asked(ran, tmp_path):
    log, answer = ran
    file = tmp_path / "그림 1.png"
    notice.tell("스크린샷을 저장했습니다", file)
    finish()
    assert [c[0] for c in log] == ["notify-send", "gdbus"] and log[0][-2:] == ["스크린샷을 저장했습니다", notice.short(file)]
    assert file.resolve().as_uri() in log[1][-2]
    answer[0] = ""                                      # 누르지 않고 닫았다
    notice.tell("저장", file)
    finish()
    assert [c[0] for c in log] == ["notify-send", "gdbus", "notify-send"]


def test_no_notifier_is_not_fatal(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(notice.subprocess, "run", lambda *_, **__: (_ for _ in ()).throw(FileNotFoundError("notify-send")))
    notice.tell("저장", tmp_path / "a.png")
    finish()
    assert "알림을 띄우지 못했습니다" in capsys.readouterr().out


def test_home_is_shortened():
    assert notice.short(Path.home() / "가" / "나.png") == "~/가/나.png" and notice.short("/tmp/x.png").startswith("/")
