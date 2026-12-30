"""카메라 고르기. 진짜 카메라는 열지 않는다."""
import numpy as np
import pytest

from handdesk import cameras


class Cam:
    live = True

    def __init__(self, i=None):
        if i == 9:
            raise RuntimeError("다른 프로그램이 쓰고 있습니다")
        self.i, self.closed = i, False

    def read(self):
        return None if self.i == 7 else ("장면", 0.0)

    def close(self):
        self.closed = True


@pytest.fixture
def plugged(monkeypatch):
    def put(found, deep=False):
        monkeypatch.setattr(cameras, "_linux", lambda: iter(found))
        monkeypatch.setattr(cameras, "WIN", False)
        monkeypatch.setattr(cameras, "ready", lambda: deep)
        monkeypatch.setattr(cameras, "Webcam", Cam)
        monkeypatch.setattr(cameras, "RealSense", Cam)
    return put


def test_every_connected_camera_is_listed_by_name(plugged):
    plugged([("Integrated Camera", 0), ("Intel(R) RealSense(TM) Depth", 4), ("Intel(R) RealSense(TM) Depth", 6), ("C920", 8), ("C920", 10)], deep=True)
    assert cameras.connected() == {"RealSense": None, "Integrated Camera": 0, "C920": 8, "C920 2": 10}
    plugged([("Intel(R) RealSense(TM) Depth", 4), ("Intel(R) RealSense(TM) Depth", 6), ("C920", 8)])       # 드라이버가 없으면 웹캠으로 쓴다
    assert cameras.connected() == {"RealSense": 6, "C920": 8}
    plugged([("Intel(R) RealSense(TM) 435 with RGB Module RGB", 0), ("Intel(R) RealSense(TM) 435 with RGB Module Depth", 1), ("C920", 2)])
    assert cameras.connected() == {"RealSense": 0, "C920": 2}


def test_the_chosen_one_is_used_and_others_stand_in(plugged):
    plugged([("A", 0), ("B", 2)], deep=True)
    assert cameras.start()[0] == "RealSense"
    name, cam = cameras.start("B")
    assert (name, cam.i) == ("B", 2)
    assert cameras.start("뽑은 카메라")[0] == "RealSense"
    plugged([("A", 9), ("B", 2)])
    assert cameras.start("A")[0] == "B"
    plugged([("A", 9)])
    with pytest.raises(RuntimeError, match="쓰고 있습니다"):
        cameras.start()
    plugged([("A", 7), ("B", 2)])                                   # 열리기만 하고 영상이 없는 것은 건너뛴다
    assert cameras.start("A")[0] == "B"
    plugged([("A", 7)])
    with pytest.raises(RuntimeError, match="영상이 오지 않습니다"):
        cameras.start()
    plugged([])
    with pytest.raises(RuntimeError, match="연결된 카메라가 없습니다"):
        cameras.start()


def test_realsense_in_use_is_not_asked_again(plugged, monkeypatch):
    plugged([("A", 0)])
    monkeypatch.setattr(cameras, "ready", lambda: pytest.fail("쓰고 있는 동안에는 묻지 않는다"))
    assert cameras.connected("RealSense") == {"RealSense": None, "A": 0}


def test_another_picture_size_is_fitted():
    from handdesk.app import fit
    out = fit(np.full((480, 640, 3), 200, np.uint8), (1920, 1080))
    assert out.shape == (1080, 1920, 3) and out[540, 960].tolist() == [200] * 3 and out[540, 100].tolist() == [0] * 3
