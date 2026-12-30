"""스캔: 정답을 아는 가상 물체로 각도, 모양, 저장, 버튼을 확인한다."""
import math

import cv2
import numpy as np
import pytest

from handdesk.mesh import Mesh, load_obj
from handdesk.panel import Panel
from handdesk.scan import ScanSession
from handdesk.scene import Scene
from handdesk.segment import segment
from handdesk.shape import FACES, carve, drawing, save_obj, six_faces, surface, to_mesh, triangles
from handdesk.turntable import Motion, project, refine

W, H, F = 480, 270, 370.0
CENTER = (W / 2, H / 2)


def box_masks(phis, size, tilt):
    half = np.array(size) / 2
    corner = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    out = []
    for p in phis:
        q = project(corner, p, np.zeros(2), tilt, F, CENTER)
        m = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(q).astype(np.int32)), 255)
        out.append(m)
    return out


def test_surface_is_closed_and_faces_outward():
    g = np.zeros((12, 12, 12))
    g[3:9, 3:9, 3:9] = 1
    v, q = surface(g)
    t = triangles(q)
    volume = np.einsum("ij,ij->i", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])).sum() / 6
    assert 150 < volume < 220
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()


def test_carve_recovers_box_size():
    size = (0.26, 0.18, 0.12)
    phi = np.linspace(0, 2 * math.pi, 60, endpoint=False)
    masks = box_masks(phi, size, 0.3)
    motion = Motion(phi, np.zeros((60, 2)), 0.3, F, CENTER, 0.3, "tracked", True)
    v, _ = to_mesh(*carve(masks, [np.zeros_like(m) for m in masks], motion))
    assert np.ptp(v, axis=0) == pytest.approx(size, abs=0.03)


def test_refine_finds_angles_from_tracked_points():
    r = np.random.default_rng(0)
    true = np.cumsum(r.uniform(0.05, 0.15, 60))
    true -= true[0]
    a, y = r.uniform(0, 2 * math.pi, 250), r.uniform(-0.09, 0.09, 250)
    pts = np.column_stack([0.12 * np.sin(a), y, 0.12 * np.cos(a)])
    rows = []
    for t, p in enumerate(true):
        q = project(pts, p, np.zeros(2), 0.3, F, CENTER) + r.normal(0, 0.2, (250, 2))
        seen = np.cos(a + p) > 0.3
        turn = np.floor((a + p + math.pi) / (2 * math.pi)).astype(int)   # 다시 나타난 무늬는 새 번호
        rows.append(np.column_stack([np.full(seen.sum(), t), (np.arange(250) + 250 * turn)[seen], q[seen]]))
    guess = true * 1.15
    phi, _, tilt, err, trust = refine(np.concatenate(rows), None, guess, np.full(60, W / 2),
                                      np.full(60, 0.12 * F), F, CENTER)
    assert trust.mean() > 0.8 and err < 1
    assert np.degrees(np.abs(phi - phi[0] - true)).max() < 6
    assert tilt == pytest.approx(0.3, abs=0.1)


def six(w, h, d):
    shapes = [(w, h), (d, h), (w, h), (d, h), (w, d), (w, d)]
    images, masks = {}, {}
    for i, (name, (a, b)) in enumerate(zip(FACES, shapes)):
        k = 1 + 0.2 * (i % 3)                     # 면마다 카메라와의 거리가 다르다
        m = np.zeros((400, 400), np.uint8)
        cv2.rectangle(m, (200 - int(a * k / 2), 200 - int(b * k / 2)), (200 + int(a * k / 2), 200 + int(b * k / 2)), 255, -1)
        masks[name], images[name] = m, np.full((400, 400, 3), 40 * i + 20, np.uint8)
    return images, masks


def test_six_faces_ratio_and_colour_side():
    v, t, c = six_faces(*six(180, 120, 80))
    size = np.ptp(v, axis=0)
    assert size[0] / size[1] == pytest.approx(1.5, abs=0.06)
    assert size[2] / size[1] == pytest.approx(0.667, abs=0.06)
    for name, axis, side in (("앞", 2, 1), ("오른쪽", 0, 1), ("위", 1, 1), ("아래", 1, -1)):
        at = v[:, axis] * side > size[axis] / 2 - 0.02
        assert np.median(c[at]) == pytest.approx(40 * FACES.index(name) + 20, abs=8)


def test_segment_finds_object_and_leaves_out_hand():
    r = np.random.default_rng(1)
    img = np.clip(r.normal((90, 110, 100), 6, (270, 480, 3)), 0, 255).astype(np.uint8)
    img[80:200, 180:300] = np.clip(r.normal((30, 60, 210), 8, (120, 120, 3)), 0, 255)
    hand = np.zeros((270, 480), np.uint8)
    hand[150:270, 280:340] = 255
    m = segment(img, (165, 65, 315, 215), None, hand) > 0
    true = np.zeros_like(m)
    true[80:200, 180:300] = True
    true &= hand == 0
    assert (m & true).sum() / (m | true).sum() > 0.95


def test_scan_obj_keeps_point_colours(tmp_path):
    g = np.zeros((10, 10, 10))
    g[2:8, 2:8, 2:8] = 1
    v, q = surface(g)
    save_obj(tmp_path / "a.obj", v, triangles(q), np.tile([10.0, 20.0, 250.0], (len(v), 1)))
    m = load_obj(tmp_path / "a.obj")
    img, mask = m.sprite(np.eye(3), 60)
    b, _, red = img[mask > 0].mean(0)
    assert m.dots is not None and mask.any() and red > 4 * b


def test_drawing_can_be_put_in_scene_and_removed():
    g = np.zeros((10, 10, 10))
    g[2:8, 2:8, 2:8] = 1
    v, q = surface(g)
    s = Scene(1280, 720)
    n = len(s.items)
    s.add("도면", drawing(v, triangles(q), 100))
    assert s.items[-1].kind == "image" and len(s.items) == n + 1


def test_scan_buttons_replace_and_restore():
    p = Panel(1280, 720)
    home = [b.key for b in p.main]
    assert "scan" in home
    s = ScanSession("six", 1280, 720, True)
    p.use(s.buttons())
    assert [b.key for b in p.main] == ["scan:shot", "scan:redo", "scan:cancel"]
    p.use(None)
    assert [b.key for b in p.main] == home
    s.close()


def test_desk_scan_needs_object_first():
    s = ScanSession("desk", 1280, 720, False)
    s.press("scan:start", 0.0)
    assert s.state == "place" and s.message
    s.close()


def test_build_goes_on_after_the_app_is_closed(tmp_path, monkeypatch):
    import subprocess
    import sys
    import time
    from handdesk import scan
    real, made = subprocess.Popen, tmp_path / "made"
    code = f"import time, json; time.sleep(1.5); open({str(made)!r}, 'w').write('ok'); print(json.dumps(dict(title='t')))"
    monkeypatch.setattr(scan.subprocess, "Popen", lambda cmd, **k: real([sys.executable, "-c", code], **k))

    def building():
        s = ScanSession("six", 1280, 720, True)
        s.root = tmp_path / f"scans{time.monotonic()}"
        s._finish()
        return s

    s = building()
    assert s.close(keep=True) is True           # 앱을 닫음
    assert s._proc.poll() is None and not made.exists()
    assert s._proc.wait(10) == 0 and made.exists()
    made.unlink()
    s = building()                              # 취소를 누름
    while s._proc is None:
        time.sleep(0.01)
    assert not s.close()
    assert s._proc.wait(10) != 0 and not made.exists()
