import json

import numpy as np

from handdesk.body import BodyDetection, BodyTrack, hand_region, merge_hands
from handdesk.recorder import Recorder
from handdesk.source import VideoFile
from handdesk.tracker import HandTracks

from test_core import det


def body(left=(400, 400), right=(800, 400)):
    p = np.zeros((33, 3))
    p[11, :2], p[12, :2] = (500, 200), (700, 200)
    p[13, :2], p[14, :2] = (450, 300), (750, 300)
    for i in (15, 17, 19):
        p[i, :2], p[i + 1, :2] = left, right
    return BodyDetection(p, np.zeros((33, 3)), np.ones(33))


def test_region_surrounds_wrist_and_needs_visible_wrist():
    b = body()
    x, y, s = hand_region(b, "Left", (720, 1280))
    assert (x, y) == (400, 400) and s >= 200
    b.visibility[15] = .1
    assert hand_region(b, "Left", (720, 1280)) is None
    assert hand_region(body(right=(1400, 400)), "Right", (720, 1280)) is None


def test_side_comes_from_body_and_duplicates_are_removed():
    # 두 틀에 두 손이 모두 들어왔고 모델이 좌우를 반대로 말한 경우
    both = lambda: [det(402, 400, 90, "Right"), det(798, 400, 90, "Left")]
    out = merge_hands({"Left": both(), "Right": both()}, [], body())
    assert {d.side: d.points[0, 0] for d in out} == {"Left": 402, "Right": 798}


def test_one_front_hand_is_not_reported_twice_when_hands_overlap():
    b = body(left=(600, 400), right=(620, 400))
    out = merge_hands({"Left": [det(602, 400, 90)], "Right": [det(603, 401, 90)]}, [], b)
    assert len(out) == 1 and out[0].side == "Left"


def test_whole_frame_fills_missing_hand_and_works_without_body():
    out = merge_hands({"Left": [det(400, 400, 90)]}, [det(401, 400, 90), det(900, 400, 90, "Left")], body())
    assert sorted((d.side, d.points[0, 0]) for d in out) == [("Left", 400), ("Right", 900)]
    assert len(merge_hands({}, [det(1, 1, 90)], None)) == 1


def test_body_track_holds_briefly():
    t = BodyTrack()
    assert t.update(body(), 0, 1280).visible
    assert not t.update(None, .1, 1280).visible
    assert t.update(None, 1, 1280) is None


def test_body_is_recorded(tmp_path):
    r = Recorder(tmp_path, (320, 240), 30, True, (160, 120))
    bt = BodyTrack()
    for i in range(100):    # 저장 대기열보다 많은 장면도 빠지지 않는다
        r.write(np.zeros((240, 320, 3), np.uint8), i / 30, HandTracks().update([], 0, 160),
                [b for b in [bt.update(body() if i == 0 else None, i / 30, 160)] if b])
    r.close()
    rows = [json.loads(x) for x in open(r.dir / "motion.jsonl")]
    assert len(rows[0]["bodies"][0]["world"]) == 33 and rows[1]["bodies"] == []
    v, n = VideoFile(r.dir), 0
    while v.read():
        n += 1
    assert n == 100
