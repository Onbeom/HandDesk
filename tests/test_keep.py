from types import SimpleNamespace as N

import numpy as np

from handdesk.keep import Keep
from handdesk.tracker import Detection, TrackedHand
from handdesk.body import BodyDetection, TrackedBody


def body(x, n=1, visible=True):
    p = np.zeros((33, 3))
    p[:, 0], p[:, 1] = x, 300
    p[11], p[12] = (x - 60, 250, 0), (x + 60, 250, 0)
    p[15], p[16] = (x - 90, 400, 0), (x + 90, 400, 0)
    return TrackedBody(p, BodyDetection(p, p, np.ones(33), n), 0.0, visible, n)


def hand(x, y=400, person=1, side="Left", n=1, visible=True):
    p = np.zeros((21, 3))
    p[:, 0], p[:, 1] = x, y
    p[9, 1], p[5], p[17] = y - 40, (x - 15, y - 35, 0), (x + 15, y - 35, 0)
    d = Detection(side, 1.0, p, p)
    d.person = person
    return TrackedHand(n, side, p, d, 0.0, visible=visible)


def test_missed_hand_stays_and_follows_the_wrist():
    k = Keep()
    k.update([hand(550)], [body(640)], 0.0, 1280)
    assert not k.hands and not k.bodies
    k.update([], [body(640)], 5.0, 1280)
    assert len(k.hands) == 1 and np.allclose(k.hands[0].points[0, :2], (550, 400))
    k.update([], [body(700)], 60.0, 1280)              # 몸이 보이는 동안은 계속 남고 손목을 따라간다
    assert np.allclose(k.hands[0].points[0, :2], (610, 400))
    k.update([hand(300, 200)], [body(700)], 60.1, 1280)     # 다시 잡히면 바로 그 자리로
    assert not k.hands


def test_missed_body_stays_ten_seconds_but_not_after_leaving():
    k = Keep()
    k.update([hand(550)], [body(640)], 0.0, 1280)
    k.update([], [], 9.0, 1280)
    assert [b.id for b in k.bodies] == [1] and len(k.hands) == 1
    k.update([], [], 11.0, 1280)
    assert not k.bodies and not k.hands
    k.update([], [body(1230)], 12.0, 1280)              # 화면 끝에서 사라짐
    k.update([], [], 13.5, 1280)
    assert not k.bodies


def test_same_person_with_a_new_number_leaves_no_ghost():
    k = Keep()
    k.update([], [body(640, 1)], 0.0, 1280)
    k.update([], [body(660, 2)], 0.5, 1280)
    assert not k.bodies


def test_mannequin_is_kept_with_its_last_hand():
    from handdesk.stage import Placer
    r = np.random.default_rng(1)
    b = body(640)
    world = r.normal(0, 0.3, (33, 3))                    # 2m 앞에 있는 몸을 화면에 비춘다
    f = 640 / np.tan(np.radians(33))
    points = np.column_stack([640 - f * world[:, 0] / (2 + world[:, 2]), 360 + f * world[:, 1] / (2 + world[:, 2]), world[:, 2]])
    b.raw = BodyDetection(points, world, np.ones(33), 1)
    p = Placer((1280, 720))
    h = hand(550)
    first = p([b], [h], 0.0)["people"][0]
    assert first["fresh"] == ["Left"] and not first["old"]
    again = p([b], [], 0.1)["people"][0]
    assert again["fresh"] == [] and "Left" in again["hands"]
    held = p([], [], 0.2, None, [1])["people"][0]
    assert held["old"] and np.allclose(held["joints"], again["joints"])
    assert not p([], [], 0.3)["people"]
