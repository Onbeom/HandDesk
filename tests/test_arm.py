import time

import numpy as np
import pytest

from handdesk import arm as A

pytestmark = pytest.mark.skipif(not A.URDF.exists(), reason="OpenArm 설명 파일이 없음")


@pytest.fixture(scope="module")
def robot():
    return A.Robot()


def random_q(robot, r, side, k=0.8):
    a = robot.arms[side]
    m, h = (a.lower + a.upper) / 2, (a.upper - a.lower) / 2
    return m + k * h * r.uniform(-1, 1, 7)


def test_arm_hangs_down_at_zero(robot):
    for side, y in (("left", 0.1525), ("right", -0.1525)):
        p = robot.arms[side].pose(np.zeros(7))
        assert np.allclose(p.shoulder, (0, y, 0.697), atol=1e-3)
        assert np.allclose(p.elbow, (0, y, 0.697 - 0.22), atol=1e-3)
        assert np.allclose(p.wrist, (0, y, 0.697 - 0.436), atol=1e-3)
        assert np.allclose(p.reach, (0, 0, -1), atol=1e-3)
        bent = robot.arms[side].pose(robot.arms[side].ready())
        assert (bent.wrist - bent.elbow)[0] > 0.2           # 팔꿈치는 앞으로 굽는다


def test_fast_pose_matches_the_full_link_tree(robot):
    r = np.random.default_rng(0)
    q = {s: random_q(robot, r, s) for s in A.SIDES}
    links = robot.links(q, dict(left=0.0, right=0.0))
    for s in A.SIDES:
        p = robot.arms[s].pose(q[s])
        assert np.allclose(links[f"openarm_{s}_hand_tcp"][:3, 3], p.tip, atol=1e-6)
        assert np.allclose(links[f"openarm_{s}_link4"][:3, 3], p.elbow, atol=1e-6)


def test_solver_reaches_poses_the_robot_can_make(robot):
    """로봇이 실제로 할 수 있는 자세의 방향을 주면 그 방향이 그대로 나와야 한다."""
    r, solver, far = np.random.default_rng(1), A.Solver(robot), []
    for _ in range(40):
        while True:
            q = {s: random_q(robot, r, s) for s in A.SIDES}
            poses = {s: robot.arms[s].pose(q[s]) for s in A.SIDES}
            if A.clearance(poses) > 0.06:
                break
        aims = {s: A.Aim(A.unit(p.elbow - p.shoulder), A.unit(p.wrist - p.elbow), p.reach, p.jaw) for s, p in poses.items()}
        near = {s: q[s] + r.normal(0, 0.15, 7) for s in A.SIDES}
        got, cost = solver.solve(near, aims, 15)
        far.append(cost)
        for s in A.SIDES:
            assert (got[s] >= robot.arms[s].lower - 1e-9).all() and (got[s] <= robot.arms[s].upper + 1e-9).all()
    assert np.median(far) < 1e-4 and np.mean(np.array(far) < 0.02) > 0.9


def test_solver_puts_the_gripper_tip_where_it_is_told(robot):
    """로봇이 할 수 있는 자세의 집게 끝과 손 방향을 주면, 팔 방향이 15도쯤 달라도 그 자리에 놓는다."""
    r, solver, far = np.random.default_rng(2), A.Solver(robot), []
    for _ in range(40):
        while True:
            q = {s: random_q(robot, r, s, 0.6) for s in A.SIDES}
            poses = {s: robot.arms[s].pose(q[s]) for s in A.SIDES}
            if A.clearance(poses) > 0.06:
                break
        aims = {s: A.Aim(A.unit(A.unit(p.elbow - p.shoulder) + r.normal(0, 0.15, 3)), A.unit(A.unit(p.wrist - p.elbow) + r.normal(0, 0.15, 3)),
                         p.reach, p.jaw, p.tip) for s, p in poses.items()}
        got, _ = solver.solve({s: np.clip(q[s] + r.normal(0, 0.15, 7), robot.arms[s].lower, robot.arms[s].upper) for s in A.SIDES}, aims, 15)
        far += [np.linalg.norm(robot.arms[s].pose(got[s]).tip - aims[s].tip) for s in A.SIDES]
    assert np.median(far) < 0.015 and np.mean(np.array(far) < 0.03) > 0.9


def test_solver_keeps_the_arms_apart(robot):
    solver = A.Solver(robot)
    q = {s: robot.arms[s].ready() for s in A.SIDES}
    aims = {s: A.Aim(np.array([0, 0, -1.0]), A.unit(np.array([0.3, -1.0 if s == "left" else 1.0, 0.0]))) for s in A.SIDES}
    for _ in range(20):
        q, _ = solver.solve(q, aims, 4)
    assert A.clearance({s: robot.arms[s].pose(q[s]) for s in A.SIDES}) > 0.0


def test_solver_is_fast_enough(robot):
    solver = A.Solver(robot)
    q = {s: robot.arms[s].ready() for s in A.SIDES}
    aims = {s: A.Aim(A.unit(np.array([0.5, 0, -1.0])), np.array([1.0, 0, 0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0])) for s in A.SIDES}
    cost = []
    for _ in range(20):
        t = time.perf_counter()
        solver.solve(q, aims, 4)
        cost.append(time.perf_counter() - t)
    assert np.median(cost) < 0.05
