"""방금 이상했던 때 남기기."""
import json
import gzip
import threading

import numpy as np

from handdesk.check import again, load
from handdesk.desktop import Finger, Mouse
from handdesk.moment import Last, story
from handdesk.tracker import Detection, HandTracks


def hand(x):
    p = np.random.default_rng(3).uniform(0, 100, (21, 3)) + (x, 200, 0)
    return Detection("Right", 0.9, p, p / 1000)


def finger(x, **on):
    return Finger(1, "Right", np.array([x, 400.0]), **({"pinching": False} | on))


def test_last_thirty_seconds_can_be_read_like_a_check(tmp_path):
    last = Last()
    for i in range(1200):                                   # 40초
        last.add(100 + i / 30, [hand(i / 10)], [finger(i, drag=i > 1190)], "바탕화면")
        if i in (10, 1191):
            last.did("button", True, 1)
    last.did("app", "odd")
    path = last.save((1280, 720), (1920, 1080), "보통", tmp_path)
    d, frames, trials = load(path)
    assert trials == [] and 29.9 < frames[-1][0] <= 30.01 and len(frames) in (900, 901)
    assert np.allclose(frames[-1][1][0].points, hand(119.9).points, atol=0.06)
    assert len(d["did"]) == 2 and d["touch"] == "보통"      # 30초보다 앞의 일은 남지 않는다
    HandTracks().update(frames[0][1], 0.0, 1280)
    assert again(frames, trials, d["view"], d["size"], "보통") == []
    told = [s for _, s in story(d)]
    assert any("중지 붙임" in s for s in told) and "누름" in told and told[-1] == "버튼 odd"


def test_wheel_turns_are_told_together(tmp_path):
    last = Last()
    for i in range(30):
        last.add(i / 30, [hand(0)], [finger(5)], "스크롤")
        last.did("button", True, 5)
        last.did("button", False, 5)
    with gzip.open(last.save((1280, 720), (1920, 1080), "보통", tmp_path), "rt", encoding="utf-8") as f:
        assert [s for _, s in story(json.load(f))] == ["휠 아래 30"]


def test_nothing_is_saved_without_a_hand(tmp_path):
    last = Last()
    assert last.save((1280, 720), (1920, 1080), "보통", tmp_path) is None
    last.add(0.0, [], [], "카메라 창")
    assert last.save((1280, 720), (1920, 1080), "보통", tmp_path) is None and list(tmp_path.iterdir()) == []


def test_mouse_tells_what_it_did():
    class Screen:                                           # 부르는 것을 모두 받아 주는 빈 화면
        d = 0
        def __getattr__(self, name):
            return Screen()
        def __call__(self, *a):
            return 1
    log, m = [], Mouse(Screen())
    m.button(True)                                          # 적을 곳이 없으면 적지 않는다
    m.log = lambda *w: log.append(w)
    m.button(True, 5)
    m.key("Super_L", "d")
    assert log == [("button", True, 5), ("key", "Super_L", "d")]


def test_saving_while_new_frames_come(tmp_path):
    last, stop = Last(), threading.Event()
    last.add(0.0, [hand(0)], [], "바탕화면")

    def wheel():
        while not stop.is_set():
            last.did("button", True, 4)
    th = threading.Thread(target=wheel)
    th.start()
    try:
        for _ in range(20):
            assert last.save((1280, 720), (1920, 1080), "보통", tmp_path)
    finally:
        stop.set()
        th.join()
