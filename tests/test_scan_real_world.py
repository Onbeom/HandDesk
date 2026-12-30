"""실제 머그컵 촬영에서 드러난 문제들이 다시 생기지 않는지 확인한다."""
import math

import cv2
import numpy as np
import pytest

from handdesk import look, sam
from handdesk.scan import ScanSession
from handdesk.shape import carve, fill_hidden, to_mesh, unhidden
from handdesk.turntable import Motion
from test_scan import CENTER, F, box_masks


def test_long_still_part_does_not_hide_rare_views():
    """멈춰 있던 장면이 대부분이어도 드물게 찍힌 방향의 윤곽을 무시하지 않는다."""
    size = (0.26, 0.18, 0.12)
    phi = np.concatenate([np.zeros(150), np.linspace(0, 2 * math.pi, 40, endpoint=False)])
    masks = box_masks(phi, size, 0.3)
    motion = Motion(phi, np.zeros((len(phi), 2)), 0.3, F, CENTER, 0, "look", True)
    v, _ = to_mesh(*carve(masks, [np.zeros_like(m) for m in masks], motion))
    assert np.ptp(v, axis=0) == pytest.approx(size, abs=0.035)


def test_path_keeps_direction_and_full_turn():
    true = np.linspace(0, 2 * math.pi, 40)
    grid = np.arange(look.ANGLES) * 2 * math.pi / look.ANGLES
    cost = 1 - np.cos(true[:, None] - grid[None]) + np.random.default_rng(0).normal(0, 0.02, (40, look.ANGLES))
    phi, _ = look.path(cost, np.linspace(0.3, 2 * math.pi + 0.3, 40), 1, 14)
    assert np.abs(phi - true).max() < math.radians(18)


def test_returned_finds_one_turn_and_ignores_no_turn():
    t = np.concatenate([np.zeros(5), np.linspace(0, 2 * math.pi, 30), np.zeros(6)])
    f = np.stack([np.full((8, 8, 4), 1 - math.cos(a)) for a in t]) + np.random.default_rng(0).normal(0, .01, (41, 8, 8, 4))
    ok = np.ones((41, 8, 8), bool)
    go, back, stay = look.returned(f, ok)
    assert 4 <= go <= 11 and 28 <= back <= 35 and 17 <= back - go and stay == 40
    assert look.returned(f[:18], ok[:18]) is None


def test_hidden_point_is_not_painted():
    q = np.array([[10.0, 10], [10, 10], [40, 40]])
    assert unhidden(q, np.array([1.0, 0.0, 0.0]), 0.2).tolist() == [True, False, True]


def test_finger_notch_is_filled_only_where_hand_is():
    m = np.zeros((100, 100), np.uint8)
    m[20:80, 20:80] = 255
    hand = np.zeros_like(m)
    hand[60:100, 40:50] = 255
    cut, hole = m.copy(), m.copy()
    cut[60:80, 40:50] = 0
    hole[60:80, 60:70] = 0
    assert (fill_hidden(cut, cv2.subtract(hand, cut)) == m).all()
    assert (fill_hidden(hole, cv2.subtract(hand, hole)) == hole).all()


@pytest.mark.parametrize("mirror,side", [(True, "왼쪽"), (False, "오른쪽")])
def test_six_guide_matches_mirrored_screen(mirror, side):
    s = ScanSession("six", 1280, 720, mirror)
    s.shots.append(None)
    assert f"화면 {side}" in s.hint(0)
    s.close()


@pytest.mark.skipif(not sam.available(), reason="models/sam2.1-tiny 없음")
def test_sam_cuts_white_object_on_white_desk():
    r = np.random.default_rng(0)
    img = np.full((360, 480, 3), 205, np.uint8)
    img[:170] = (70, 72, 75)
    true = np.zeros((360, 480), np.uint8)
    cv2.rectangle(true, (190, 90), (290, 270), 255, -1)
    img[true > 0] = (222, 220, 224)
    cv2.rectangle(img, (190, 90), (290, 270), (180, 178, 180), 1)
    img = np.clip(img + r.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    _, m = sam.cut(sam.Sam(2), img, (150, 60, 330, 300))
    assert sam.overlap(m, true) > 0.93
