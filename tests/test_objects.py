import numpy as np
import pytest

from handdesk.mesh import MAX_FACES, Mesh, available, cube, load_obj
from handdesk.panel import Panel
from handdesk.scene import Scene

from test_core import H, W, hand


def test_starts_without_objects():
    assert all(i.kind != "mesh" for i in Scene(W, H).items)


def test_obj_forms_colors_and_listing(tmp_path):
    (tmp_path / "m.mtl").write_text("newmtl 빨강\nKd 1 0 0\n", encoding="utf-8")
    (tmp_path / "네모.obj").write_text(
        "mtllib m.mtl\nv 0 0 0\nv 2 0 0\nv 2 2 0\nv 0 2 0\nvt 0 0\nusemtl 빨강\nf 1/1 2/1 3/1 4/1\nusemtl 없음\nf -4//1 -3//1 -2//1\n",
        encoding="utf-8")
    m = load_obj(tmp_path / "네모.obj")
    assert len(m.f) == 3 and m.c[0].tolist() == [1, 0, 0] and m.c[2].tolist() != [1, 0, 0]
    assert np.isclose(np.linalg.norm(m.v, axis=1).max(), 1)
    assert [n for n, _ in available(tmp_path)] == ["큐브", "네모"]


@pytest.mark.parametrize("body", ["", "v 0 0 0\n", "v 0 0 0\nf 1 2 3\n", "v a b c\n", "v nan 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"])
def test_bad_obj_is_reported(tmp_path, body):
    p = tmp_path / "x.obj"
    p.write_text(body)
    with pytest.raises(ValueError):
        load_obj(p)


def test_big_mesh_is_simplified_but_keeps_shape():
    n = 150
    a, b = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, n), indexing="ij")
    v = np.stack([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)], -1).reshape(-1, 3)
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    m = Mesh(v, np.concatenate([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)]))
    assert 300 < len(m.f) <= MAX_FACES
    _, mask = m.sprite(np.eye(3), 100)
    assert .8 < (mask > 0).sum() / (np.pi * 86 ** 2) < 1.2


def test_menu_pages_and_closes():
    p = Panel(W, H)
    p.toggle()
    p.open_menu([f"물체{i}" for i in range(12)])
    seen = []
    for _ in range(3):
        row = p.buttons[2 + len(p.main):]
        assert row[-1].key == "more" and row[-1].rect[0] + row[-1].rect[2] <= W
        assert row[0].rect[1] >= p.main[-1].rect[1] + p.main[-1].rect[3]
        seen += [b.key for b in row[:-1]]
        p.next_page()
    assert seen == [f"add:{i}" for i in range(12)] and p.page == 0
    p.close_menu()
    assert p.buttons == [p.arrow, p.size] + p.main


def drag_to(s, end, release=True):
    s.update([hand(1, s.items[-1].center, False)])
    s.update([hand(1, s.items[-1].center, True)])
    s.update([hand(1, end, True)])
    s.update([hand(1, end, False)] if release else [])


def test_trash_removes_only_when_released_there():
    for release, left in ((True, 0), (False, 1)):
        s = Scene(W, H)
        s.add("큐브", cube())
        x, y, w, h = s.trash
        drag_to(s, (x + w / 2, y + h / 2), release)
        assert sum(i.kind == "mesh" for i in s.items) == left
    s = Scene(W, H)
    drag_to(s, (x + w / 2, y + h / 2))          # 상태 창은 치워지지 않는다
    assert len(s.items) == 2


def test_reset_keeps_objects():
    s = Scene(W, H)
    s.add("a", cube())
    s.add("b", cube())
    drag_to(s, (200, 500))
    s.reset()
    assert [i.title for i in s.items if i.kind == "mesh"] == ["a", "b"] and s.items[-1].center[1] == H / 2
