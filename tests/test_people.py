"""여러 사람 구분, 손 주인, 녹화·내보내기, 3D 창 그리기."""
import json
import math

import numpy as np
import pytest

from handdesk.body import BodyDetection, TrackedBody
from handdesk.choose import Choice
from handdesk.export import only, people_in
from handdesk.people import BodyTracks, Names, clothes, join_hands, jumped, matches, same_body, seen_box
from handdesk.stage import FOV_X, Placer, View, paint
from handdesk.tracker import Detection, HandTracks, TrackedHand

# 카메라를 보고 선 사람(MediaPipe 좌표: x 화면 오른쪽, y 아래, z 앞쪽이 음수, 골반 중심)
POSE = np.zeros((33, 3))
POSE[0] = 0, -0.65, -0.12
POSE[7], POSE[8] = (0.07, -0.66, 0), (-0.07, -0.66, 0)
for i, (x, y) in {11: (.18, -.48), 13: (.3, -.25), 15: (.35, 0), 17: (.36, .07), 19: (.36, .08), 21: (.33, .05),
                  23: (.1, 0), 25: (.11, .42), 27: (.11, .82), 29: (.11, .86), 31: (.12, .87)}.items():
    POSE[i], POSE[i + 1] = (x, y, -.12 if i == 31 else 0), (-x, y, -.12 if i == 31 else 0)


def body(at=(0, 0, 2.5), number=1, size=(1280, 720)):
    f = size[0] / 2 / math.tan(FOV_X / 2)
    p = POSE + at
    px = np.column_stack([size[0] / 2 + f * p[:, 0] / p[:, 2], size[1] / 2 + f * p[:, 1] / p[:, 2], p[:, 2]])
    return BodyDetection(px, POSE.copy(), np.ones(33), number)


def hand(x, y, side="Left", size=60, person=0):
    p = np.zeros((21, 3))
    p[:, 0], p[:, 1] = x + np.linspace(-.4, .4, 21) * size, y - np.linspace(0, 1.6, 21) * size
    p[0, :2], p[9, :2] = (x, y), (x, y - size)
    return Detection(side, .9, p, np.zeros((21, 3)), person)


def test_detector_result_matches_followed_person():
    b = body()
    hip, nose = b.points[[23, 24], :2].mean(0), b.points[0, :2]
    assert matches((*hip, 300, *nose, 60), b)
    assert not matches((*(hip + (400, 0)), 300, *(nose + (400, 0)), 60), b)


def test_two_trackers_on_one_person_are_noticed():
    assert same_body(body(), body((0.02, 0, 2.5)))
    assert not same_body(body(), body((0.8, 0, 2.5)))
    assert jumped(body(), body((0.8, 0, 2.5))) and not jumped(body(), body((0.1, 0, 2.5)))


def test_frame_does_not_shrink_to_a_hand():
    b = body()
    b.visibility[:] = 0
    b.visibility[[15, 17, 19, 21]] = 1
    x0, y0, x1, y1 = seen_box(b, (720, 1280), 0.1)
    assert x0 < b.points[12, 0] and y0 < b.points[0, 1]


def test_more_than_two_hands_with_owners():
    a, b = body((-.7, 0, 2.5), 1), body((.7, 0, 2.5), 2)
    wrist = b.points[15, :2]
    out = join_hands([(1, [hand(100, 300), hand(300, 300, "Right")])],
                     [hand(102, 301), hand(*wrist, "Right", 40), hand(1200, 100)], 8, [a, b])
    assert [(d.person, d.side) for d in out] == [(1, "Left"), (1, "Right"), (2, "Left"), (0, "Left")]


def test_hands_of_two_people_keep_their_ids():
    t = HandTracks()
    first = {h.raw.person: h.id for h in t.update([hand(400, 400, person=1), hand(440, 400, person=2)], 0, 1280)}
    then = {h.raw.person: h.id for h in t.update([hand(430, 400, person=2), hand(410, 400, person=1)], .03, 1280)}
    assert first == then


def test_person_who_returns_keeps_number():
    red, blue = np.eye(44)[3], np.eye(44)[20]
    n = Names()
    assert (n.give(red, 0), n.give(blue, 0)) == (1, 2)
    n.leave(1, red, 5), n.leave(2, blue, 5)
    assert n.give(blue, 8) == 2
    assert n.give(np.eye(44)[30], 9) == 3
    assert n.give(red, 100) == 4            # 오래 지나면 새 사람으로 본다


def test_clothes_tell_people_apart():
    img = np.full((720, 1280, 3), 200, np.uint8)
    img[:, :640], img[:, 640:] = (30, 30, 180), (170, 60, 30)
    a, b = clothes(img, body((-.7, 0, 2.5))), clothes(img, body((.7, 0, 2.5)))
    assert np.minimum(a, b).sum() < 0.2


def test_tracks_hold_each_person():
    t = BodyTracks()
    assert [b.id for b in t.update([body(number=1), body((.8, 0, 2.5), 2)], 0, 1280)] == [1, 2]
    assert [(b.id, b.visible) for b in t.update([body((.8, 0, 2.5), 2)], .1, 1280)] == [(1, False), (2, True)]
    assert [b.id for b in t.update([body((.8, 0, 2.5), 2)], .6, 1280)] == [2]


def test_export_separates_people():
    rows = [dict(t=i / 30, hands=[dict(side="Left", person=2), dict(side="Right", person=0)],
                 bodies=[dict(id=2)] + ([dict(id=1)] if i < 5 else [])) for i in range(10)]
    assert people_in(rows) == [2, 1]
    one = only(rows, 1, False)
    assert one[0]["body"]["id"] == 1 and one[9]["body"] is None and not one[0]["hands"]
    assert len(only(rows, 2, True)[0]["hands"]) == 2
    old = [dict(t=0, body=None, hands=[])]
    assert people_in(old) == [None] and only(old, None, True) is old


@pytest.mark.parametrize("mirrored", [False, True])
def test_people_are_placed_in_space(mirrored):
    d = body((0.5, 0.1, 2.0))
    if mirrored:
        d.points[:, 0] = 1280 - d.points[:, 0]
    p = Placer((1280, 720), mirrored=mirrored)
    out = p([TrackedBody(d.points, d, 0)], [], 0)
    hips = out["people"][0]["joints"][[23, 24]].mean(0)
    assert hips == pytest.approx([0.5, -0.1, -2.0], abs=0.02) and not out["measured"]


def test_depth_camera_replaces_guessed_distance():
    d = body((0.4, 0, 2.0))
    d.world *= 1.3                      # 키를 잘못 짐작하면 거리도 틀린다
    out = Placer((1280, 720), mirrored=False)([TrackedBody(d.points, d, 0)], [], 0, np.full((1080, 1920), 2.0, np.float32))
    hips = out["people"][0]["joints"][[23, 24]].mean(0)
    assert hips[2] == pytest.approx(-2.0, abs=0.05) and hips[0] == pytest.approx(0.4, abs=0.04)


def test_mannequins_are_drawn_where_people_are():
    place, view = Placer((1280, 720), mirrored=False), View(mirror=False)
    data = place([TrackedBody(b.points, b, 0, id=b.id) for b in (body((-.6, 0, 2.5), 1), body((.6, 0, 2.5), 2))], [], 0)
    for _ in range(80):
        view.watch(data)
    empty = paint(dict(people=[], hands=[], measured=False), view)
    diff = np.abs(paint(data, view).astype(int) - empty).sum(-1) > 60
    assert diff[:, :430].sum() > 5000 and diff[:, 530:].sum() > 5000
    view.drag(200, 50), view.zoom(3)
    assert paint(data, view).shape == (720, 960, 3)
    view.dist = 0.4                     # 카메라가 몸 안에 들어가도 멈추지 않는다
    view.target = data["people"][0]["joints"][11].astype(float)
    paint(data, view)


def test_free_hand_is_shown():
    h = hand(640, 360)
    h.world[:] = np.random.default_rng(0).normal(0, .05, (21, 3))
    h.points[:, :2] = h.world[:, :2] * 1500 + (640, 360)
    out = Placer((1280, 720), mirrored=False)([], [TrackedHand(7, "Left", h.points, h, 0)], 0)
    assert len(out["hands"]) == 1 and json.dumps(out["hands"][0].tolist())


def crowd(*xs, z=(2.0, 2.5, 3.0, 3.5)):
    return [body((x, 0, d), i + 1) for i, (x, d) in enumerate(zip(xs, z))]


def raise_hand(b):
    b.points[15, 1] = b.points[0, 1] - 200
    return b


def test_limit_takes_nearest_and_does_not_switch():
    c = Choice(2)
    assert c.update(crowd(-.8, 0, .8), 0, 1280) == {1, 2}
    assert c.update(crowd(-.8, 0, .8, z=(3, 3, 1.5)), .5, 1280) == {1, 2}      # 더 가까이 와도 빼앗지 않는다
    assert c.update(crowd(-.8, 0, .8)[1:], 1.0, 1280) == {1, 2}                # 잠깐 놓친 사람은 기다린다
    assert c.update(crowd(-.8, 0, .8)[1:], 7.5, 1280) == {2, 3}                 # 6초 넘게 안 오면 다음 사람
    c.set(None)
    assert c.update(crowd(-.8, 0, .8), 3, 1280) == {1, 2, 3}


def test_raising_hand_joins():
    c, people = Choice(1), crowd(0, .8)
    assert c.update(people, 0, 1280) == {1}
    raise_hand(people[1])
    assert c.update(people, 1, 1280) == {1} and c.update(people, 1.5, 1280) == {1}
    assert c.update(people, 2.1, 1280) == {2}
    assert c.update(crowd(0, .8), 5, 1280) == {2}


def test_direct_choice_of_several_people():
    c, people = Choice(), crowd(-.9, 0, .9)
    c.update(people, 0, 1280)
    c.pick(people)
    assert c.tap(people[1].points[0, :2], people) == 2 and c.tap((5, 700), people) is None
    c.done()
    assert c.update(people, 1, 1280) == {1, 3} and c.label == "직접 고름"
    assert c.update(people[1:2], 30, 1280) == {1, 3}         # 고른 사람이 잠시 없어도 남을 추적하지 않는다
    assert c.update(people[1:2], 90, 1280) == {2} and c.label == "모두"
    c.pick([])
    c.done()
    assert c.label == "모두"


def test_gpu_and_cpu_hands_use_the_same_left_and_right(monkeypatch):
    """새 API와 구형 API는 좌우 이름이 반대라서, 감싼 뒤에는 같아야 한다."""
    from types import SimpleNamespace as N
    from handdesk.tracker import MediaPipeHands
    p = [N(x=0.5, y=0.5, z=0.0)] * 21
    new, old = MediaPipeHands.__new__(MediaPipeHands), MediaPipeHands.__new__(MediaPipeHands)
    for h in (new, old):
        h.mirrored, h._fast, h._hands = True, None, None
    new._fast = lambda rgb: N(hand_landmarks=[p], hand_world_landmarks=[p], handedness=[[N(category_name="Right", score=0.9)]])
    old._hands = N(process=lambda rgb: N(multi_hand_landmarks=[N(landmark=p)], multi_hand_world_landmarks=[N(landmark=p)],
                                         multi_handedness=[N(classification=[N(label="Left", score=0.9)])]))
    img = np.zeros((90, 160, 3), np.uint8)
    assert new(img)[0].side == old(img)[0].side


def test_blinking_person_keeps_the_number_even_with_other_colors():
    from handdesk.people import Names
    a, b = np.array([.6, .4, 0]), np.array([.25, .25, .5])
    n = Names()
    assert n.give(a, 0.0, (600, 300, 100)) == 1
    n.leave(1, a, 2.0, (600, 300, 100))
    assert n.give(b, 4.0, (640, 310, 90)) == 1             # 같은 자리, 색은 조금 달라 보임
    n.leave(1, b, 5.0, (640, 310, 90))
    assert n.give(None, 6.0, (1000, 310, 90)) == 2         # 다른 자리의 다른 사람
    assert n.give(a * 0 + (0, 0, 1), 6.0, (640, 310, 30)) == 3     # 같은 방향이지만 훨씬 멀리 있는 사람


def test_chosen_person_takes_the_seat_back():
    """1명으로 정해 두고 잠깐 나갔다 오면, 그사이 잡힌 뒤쪽 사람 대신 다시 나를 추적한다."""
    c = Choice(1)
    me, behind = crowd(0, .8, z=(1.2, 3))
    assert c.update([me, behind], 0, 1280) == {1}
    for t in (1, 3, 5, 7):
        got = c.update([behind], t, 1280)
    assert got == {2}
    assert c.update([me, behind], 8, 1280) == {1}
    c = Choice(1)                                       # 내가 없을 때 켠 경우: 뒤쪽 사람은 자리의 주인이 되지 않는다
    assert c.update([behind], 0, 1280) == {2}
    c.update([me, behind], 1, 1280)
    assert c.update([me, behind], 2.1, 1280) == {1}
    assert c.update([me, behind], 9, 1280) == {1}


def test_a_tracker_that_lands_on_someone_else_is_noticed():
    from handdesk.people import clothes, stranger
    img = np.full((720, 1280, 3), 128, np.uint8)
    me, near, far = crowd(-.3, .5, .9, z=(2, 2, 6))
    for b, color in ((me, (150, 150, 150)), (near, (30, 30, 160))):
        p = b.points[[11, 12, 23, 24], :2].astype(int)
        img[p[:, 1].min():p[:, 1].max(), p[:, 0].min():p[:, 0].max()] = color
    look = clothes(img, me)
    assert not stranger(me, look, me, img)
    assert stranger(me, look, near, img) and stranger(me, look, far, img)
