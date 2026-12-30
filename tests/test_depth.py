"""깊이 카메라 경로를 정답을 아는 가상의 손잡이 컵과 책상으로 확인한다."""
import json
import math

import cv2
import numpy as np
import pytest

from handdesk import scan
from handdesk.depth import body_distance, desk_tilt
from handdesk.scan import ScanSession, pack, unpack
from handdesk.shape import carve, to_mesh
from handdesk.turntable import Motion

W, H, F, DIST, TILT = 640, 360, 545.0, 0.5, 0.4
R, TALL = 0.04, 0.10                       # 미터


def cup_points():
    a, y = np.meshgrid(np.linspace(0, 2 * math.pi, 500), np.linspace(-TALL / 2, TALL / 2, 220))
    out = [np.column_stack([r * np.cos(a).ravel(), y.ravel(), r * np.sin(a).ravel()]) for r in (R, R - 0.004)]
    r, a = np.meshgrid(np.linspace(0, R, 90), np.linspace(0, 2 * math.pi, 400))
    out.append(np.column_stack([(r * np.cos(a)).ravel(), np.full(r.size, -TALL / 2 + 0.004), (r * np.sin(a)).ravel()]))
    a, b = np.meshgrid(np.linspace(-1.5, 1.5, 200), np.linspace(0, 2 * math.pi, 40))
    ring = 0.025 + 0.005 * np.cos(b)
    out.append(np.column_stack([(R + ring * np.cos(a)).ravel(), (ring * np.sin(a)).ravel(), (0.005 * np.sin(b)).ravel()]))
    return np.concatenate(out)


def look_at(p, phi):
    c, s = math.cos(phi), math.sin(phi)
    x, z = c * p[:, 0] + s * p[:, 2], -s * p[:, 0] + c * p[:, 2]
    ct, st = math.cos(TILT), math.sin(TILT)
    return x, p[:, 1] * ct - z * st, DIST - (p[:, 1] * st + z * ct)


def shoot(p, phi, noise):
    x, y, d = look_at(p, phi)
    u, v = np.round(W / 2 + F * x / d).astype(int), np.round(H / 2 - F * y / d).astype(int)
    img = np.full((H, W), np.inf)
    np.minimum.at(img, (v, u), d)
    mask = np.where(np.isfinite(img), 255, 0).astype(np.uint8)
    img[mask == 0] = 0
    # 책상: 컵 바닥 높이의 수평면
    vv, uu = np.mgrid[0:H, 0:W]
    down = (vv - H / 2) / F
    desk = (TALL / 2 + DIST * math.sin(TILT)) / np.maximum(down * math.cos(TILT) + math.sin(TILT), 1e-3)
    img = np.where(mask > 0, img, np.where(desk < 1.5, desk, 0))
    return (img + noise.normal(0, 0.0015, img.shape) * (img > 0)).astype(np.float32), mask


@pytest.fixture(scope="module")
def shots():
    p, r = cup_points(), np.random.default_rng(0)
    phi = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    return phi, *zip(*(shoot(p, a, r) for a in phi))


def test_desk_tilt_and_distance(shots):
    _, depth, masks = shots
    tilt = np.median([desk_tilt(d, m, F, (W / 2, H / 2)) for d, m in zip(depth[::8], masks[::8])])
    assert math.degrees(abs(tilt - TILT)) < 2
    far = np.nanmedian([body_distance(d, m, F) for d, m in zip(depth, masks)])
    assert far == pytest.approx(DIST, rel=0.05)


def test_depth_gives_real_size_and_hollow_cup(shots):
    phi, depth, masks = shots
    real = float(np.nanmedian([body_distance(d, m, F) for d, m in zip(depth, masks)]))
    motion = Motion(phi, np.zeros((len(phi), 2)), TILT, F, (W / 2, H / 2), 0, "look", True)
    none = [np.zeros_like(m) for m in masks]

    def well(depths):
        """컵 한가운데가 윗면에서 파인 깊이의 비율."""
        solid, start, cell = carve(masks, none, motion, depths=depths)
        v, _ = to_mesh(solid, start, cell)
        i = int(round(-start[0] / cell))
        col = np.nonzero(solid[i - 1:i + 2, :, i - 1:i + 2].mean((0, 2)) > 0.5)[0]
        top, low = v[:, 1].max(), v[:, 1].min()
        return v, (top - (start[1] + col.max() * cell if len(col) else low)) / (top - low)

    v, deep = well([d / real for d in depth])
    seen = R * math.tan(TILT) / TALL         # 이 각도에서 컵 한가운데가 입구로 들여다보이는 깊이(약 17%)
    flat = well(None)[1]
    assert 0.5 * seen < deep < 1.3 * seen and flat < 0.4 * deep, (deep, flat)
    assert np.ptp(v[:, 1]) * real == pytest.approx(TALL, rel=0.08)


def test_depth_is_saved_with_the_frames(tmp_path):
    d = np.random.default_rng(0).uniform(0.2, 1.0, (90, 160)).astype(np.float32)
    (tmp_path / "a.png").write_bytes(pack(d).tobytes())
    assert np.abs(unpack(tmp_path / "a.png") - d).max() < 0.0002


def test_session_writes_depth(tmp_path, monkeypatch):
    s = ScanSession("six", 1280, 720, True, root=tmp_path, fov=1.2)
    img, d = np.full((720, 1280, 3), 90, np.uint8), np.full((720, 1280), 0.5, np.float32)
    monkeypatch.setattr(scan, "ROOT", tmp_path)
    s.update(img, [], 0.0, (), d)
    assert s.depth is not None and s.depth.shape == s.depth.shape[:2]
    s.close()


def test_handle_direction_gives_angles(shots):
    """거리만으로 손잡이 방향을 재서, 무늬가 없고 빠르기가 들쭉날쭉해도 각도를 구한다."""
    from handdesk.look import pointing
    phi, depth, masks = shots
    real = float(np.nanmedian([body_distance(d, m, F) for d, m in zip(depth, masks)]))
    none = [np.zeros_like(m) for m in masks]
    pick = np.sort(np.random.default_rng(1).choice(len(phi), 30, replace=False))
    got, way = pointing([depth[i] / real for i in pick], [masks[i] for i in pick], [none[i] for i in pick], TILT, F, (W / 2, H / 2))
    e = np.degrees(got * way - phi[pick])
    assert np.abs(e - np.median(e)).max() < 20 and np.median(np.abs(e - np.median(e))) < 8
    same = [depth[0] / real] * 30           # 돌리지 않았으면 답하지 않는다
    assert pointing(same, [masks[0]] * 30, none[:30], TILT, F, (W / 2, H / 2)) is None


def test_handle_angles_are_joined_into_one_turn():
    from handdesk import fuse
    true = np.linspace(-1.5, -1.5 + 2 * np.pi, 80)
    seen = (true + np.pi) % (2 * np.pi) - np.pi
    seen[20:35] = np.nan                    # 손잡이가 손에 가린 동안
    seen[50] += 2.0                         # 잘못 잰 장면 하나
    got = fuse.turned(seen)
    assert np.abs(got - got[0] - (true - true[0])).max() < np.radians(6)
    assert np.allclose(fuse.turned(-seen), -got, atol=1e-6) or np.abs(np.ptp(fuse.turned(-seen)) - 2 * np.pi) < 0.1
    back_and_forth = np.tile([0.0, 0.8, 1.6, 0.8], 20)
    assert fuse.turned(back_and_forth) is None
    pick = fuse.choose(got)
    assert pick[0] == 0 and pick[-1] == 79 and len(pick) <= 38


def test_things_that_never_move_are_not_taken_for_a_handle():
    from handdesk import fuse
    depths = [np.full((60, 80), 0.9, np.float32) for _ in range(40)]
    for t, d in enumerate(depths):
        d[20:40, 60:70] = 0.45              # 옆에 놓인 컵
        if 10 <= t < 20:
            d[20:40, 40:50] = 0.42          # 잠깐 지나간 손잡이
    fixed = fuse.still(depths)
    assert np.allclose(fixed[25:35, 62:68], 0.45)
    assert not (np.abs(depths[15] - fixed) < 0.02)[22:38, 42:48].any()


def test_closing_returns_even_if_the_camera_library_never_does():
    import threading
    import time

    from handdesk.realsense import RealSense
    never, cam = threading.Event(), RealSense.__new__(RealSense)
    cam._stop, cam._thread, cam.pipe = False, threading.Thread(target=lambda: None), None
    cam._thread.start()
    cam.api = lambda *a, **k: never.wait(30)
    t = time.monotonic()
    cam.close()
    assert cam.stuck and time.monotonic() - t < 5
    never.set()
    cam._thread, cam.api = threading.Thread(target=lambda: None), lambda *a, **k: None
    cam._thread.start()
    cam.close()
    assert not cam.stuck
