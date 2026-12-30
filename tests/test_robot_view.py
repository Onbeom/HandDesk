import time

import numpy as np
import pytest

from handdesk import arm as A
from handdesk.stage import FOV_X, arms_by_depth

needs_robot = pytest.mark.skipif(not A.URDF.exists(), reason="OpenArm 설명 파일이 없음")
SIZE = 1280, 720


def scene(mirrored):
    """팔을 카메라 쪽으로 뻗은 사람의 진짜 관절과, 앞뒤를 덜 뻗은 것으로 본 추정값, 깊이 그림."""
    f = SIZE[0] / 2 / np.tan(FOV_X / 2)
    true = np.zeros((33, 3))
    true[11], true[12] = (0.18, 0.2, -1.8), (-0.18, 0.2, -1.8)
    true[13], true[15] = (0.22, -0.05, -1.7), (0.2, 0.0, -1.46)     # 왼팔: 아래팔이 카메라를 향함
    true[14], true[16] = (-0.22, -0.08, -1.8), (-0.24, -0.33, -1.8)
    true[[17, 19, 21]], true[[18, 20, 22]] = true[15], true[16]
    guess = true.copy()
    guess[15] = true[13] + 0.246 * A.unit(np.array([-0.15, 0.2, 0.12]))      # 아래팔을 위로 든 것으로 잘못 봄
    points, depth = np.zeros((33, 2)), np.zeros((480, 640), np.float32)
    for j in range(11, 17):
        x, y, z = true[j]
        u, v = SIZE[0] / 2 + f * x / -z, SIZE[1] / 2 - f * y / -z
        points[j] = SIZE[0] - 1 - u if mirrored else u, v           # 깊이 그림은 뒤집지 않는다
        a, b = int(u / 2), int(v / 1.5)
        depth[b - 6:b + 7, a - 6:a + 7] = -z
    return true, guess, points, depth


@pytest.mark.parametrize("mirrored", [False, True])
def test_measured_depth_corrects_an_arm_pointing_at_the_camera(mirrored):
    true, guess, points, depth = scene(mirrored)
    out = arms_by_depth(guess, points, np.ones(33, bool), depth, SIZE, FOV_X, mirrored)
    want, before, after = (A.unit(p[15] - p[13]) for p in (true, guess, out))
    assert before @ want < 0.75 and after @ want > 0.97
    assert np.isclose(np.linalg.norm(out[15] - out[13]), np.linalg.norm(guess[15] - guess[13]))


def test_missing_or_wrong_depth_leaves_the_estimate():
    _, guess, points, depth = scene(False)
    assert np.allclose(arms_by_depth(guess, points, np.ones(33, bool), depth * 0, SIZE, FOV_X, False), guess)
    blocked = np.where(depth > 0, depth, 0)
    blocked[:] = 0.5                # 모두 앞에 있는 물건에 가려짐
    out = arms_by_depth(guess, points, np.ones(33, bool), blocked, SIZE, FOV_X, False)
    assert np.allclose(out[15] - out[13], guess[15] - guess[13])


@needs_robot
def test_robot_is_drawn_quickly_and_moves():
    from handdesk.robot_view import _view, paint, shapes
    robot = A.Robot()
    parts, view = shapes(robot), _view()
    assert {p[0] for p in parts} >= {f"openarm_{s}_link{i}" for s in A.SIDES for i in range(1, 8)}
    grip = dict(left=0.0, right=0.0)
    a = paint(parts, robot.links({s: np.zeros(7) for s in A.SIDES}, grip), view)
    t = time.perf_counter()
    b = paint(parts, robot.links({"left": robot.arms["left"].ready(), "right": np.zeros(7)}, grip), view)
    assert time.perf_counter() - t < 0.5
    change = np.abs(a.astype(int) - b).sum(2) > 30
    assert change[:, :480].sum() > 2000 and change[:, 480:].sum() < 200     # 왼팔만, 화면 왼쪽에서 움직인다


def test_flickering_depth_does_not_shake_the_arm():
    _, guess, points, depth = scene(True)
    memory, ways = {}, []
    for i in range(60):
        out = arms_by_depth(guess, points, np.ones(33, bool), depth if i % 3 else depth * 0, SIZE, FOV_X, True, memory, 1 / 30)
        ways.append(A.unit(out[15] - out[13]))
    ways = np.array(ways[20:])
    raw = [A.unit((out := arms_by_depth(guess, points, np.ones(33, bool), d, SIZE, FOV_X, True))[15] - out[13]) for d in (depth, depth * 0)]
    assert np.linalg.norm(np.diff(ways, axis=0), axis=1).max() < 0.3 * np.linalg.norm(raw[0] - raw[1])
