"""화면 속 물체와 집기 조작. 그리기와 카메라를 모르는 순수 로직이다."""
import math
from dataclasses import dataclass, field

import numpy as np


PICKED = ("mesh", "image")     # 메뉴나 스캔으로 꺼낸 것. 치울 수 있다.


@dataclass
class Item:
    kind: str                    # "clock" | "status" | "mesh" | "image"
    center: np.ndarray
    size: np.ndarray             # 배율 1일 때 폭, 높이
    title: str = ""
    scale: float = 1.0
    angle: float = 0.0           # 라디안
    spin: np.ndarray = field(default_factory=lambda: np.zeros(2))
    mesh: object = None          # kind가 image면 그림(BGR)

    def contains(self, p, margin=0.0):
        d = np.asarray(p, float) - self.center
        c, s = math.cos(-self.angle), math.sin(-self.angle)
        local = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
        return bool(np.all(np.abs(local) <= self.size * self.scale / 2 + margin))


class Scene:
    MIN_SCALE, MAX_SCALE = 0.4, 3.0

    def __init__(self, width, height):
        self.items, self.widgets = [], True
        self._size(width, height)
        self.reset()

    def _size(self, width, height):
        self.w, self.h = width, height
        self.trash = (width * .5 - 130 * height / 720, height * .82, 260 * height / 720, height * .11)

    def resize(self, width, height, widgets=True):
        """다른 크기의 화면으로 옮긴다. widgets: 시계와 추적 상태도 띄울지(바탕화면에서는 다른 창을 가리므로 띄우지 않는다)."""
        k, old = np.array([width / self.w, height / self.h]), [i for i in self.items if i.kind in PICKED]
        self._size(width, height)
        for i in old:
            i.center, i.size = i.center * k, i.size * k[1]
        self.widgets, self.items = widgets, (self._widgets() if widgets else []) + old
        self.grabs, self._anchor = {}, {}       # _was는 둔다. 비우면 버튼을 누르느라 붙이고 있던 손이 새 화면에서 물체를 집는다

    def _widgets(self):
        w, h = self.w, self.h
        u = h / 720
        return [Item("clock", np.array([w * .16, h * .3]), np.array([240, 120]) * u, "시계"),
                Item("status", np.array([w * .84, h * .3]), np.array([260, 150]) * u, "추적 상태")]

    def add(self, title, mesh):
        n = sum(i.kind in PICKED for i in self.items)
        kind = "image" if isinstance(mesh, np.ndarray) else "mesh"
        self.items.append(self._place(Item(kind, None, None, title, mesh=mesh), n))

    def _place(self, item, n):
        """꺼낸 순서대로 가운데부터 조금씩 비켜 놓는다."""
        shift = [0, -1, 1, -2, 2][n % 5]
        item.center = np.array([self.w * (.5 + .13 * shift), self.h * (.5 + .04 * (n // 5 % 4))])
        item.size = np.array([200.0, 200.0]) * self.h / 720
        if item.kind == "image":
            item.size = np.array([1.0, item.mesh.shape[0] / item.mesh.shape[1]]) * 330 * self.h / 720
            item.center = np.array([self.w * .8, self.h * .56])      # 도면은 물체를 가리지 않게 오른쪽에
        item.scale, item.angle, item.spin = 1.0, 0.0, np.zeros(2)
        return item

    def holding_mesh(self):
        return any(i.kind in PICKED for i in self.grabs.values())

    def in_trash(self, p):
        x, y, w, h = self.trash
        return x <= p[0] <= x + w and y <= p[1] <= y + h

    def reset(self):
        """물체는 남기고 모든 것의 위치와 크기를 처음으로 돌린다."""
        meshes = [i for i in self.items if i.kind in PICKED]
        self.items = (self._widgets() if self.widgets else []) + [self._place(m, n) for n, m in enumerate(meshes)]
        self.grabs = {}      # 손 id -> Item
        self._anchor = {}    # id(Item) -> 집은 순간의 기준값
        self._was = {}       # 손 id -> 직전 집기 여부

    def item_at(self, p):
        margin = 0.02 * self.w
        for item in reversed(self.items):   # 위에 그려진 것부터
            if item.contains(p, margin):
                return item
        return None

    def update(self, hands, busy=()):
        """hands: id, cursor, pinching을 가진 손 목록. busy: 버튼을 누르는 중인 손 id."""
        by_id = {h.id: h for h in hands}
        for hid in [i for i in self.grabs if i not in by_id or not by_id[i].pinching]:
            item = self.grabs.pop(hid)
            self._changed(item)
            # 손을 펴서 놓은 경우만 치운다. 추적이 끊겨 놓친 것은 지우지 않는다.
            if (hid in by_id and item.kind in PICKED and self.in_trash(by_id[hid].cursor)
                    and all(g is not item for g in self.grabs.values())):
                self.items = [i for i in self.items if i is not item]
        for h in hands:
            # 집는 순간에 물체 위에 있어야 잡힌다. 집은 채 지나가면 잡히지 않는다.
            if h.id not in busy and h.pinching and not self._was.get(h.id, False) and h.id not in self.grabs:
                item = self.item_at(h.cursor)
                if item:
                    self.grabs[h.id] = item
                    self._changed(item)
                    self._raise(item)
        self._was = {h.id: h.pinching for h in hands}
        for item in {id(i): i for i in self.grabs.values()}.values():
            self._move(item, [by_id[i].cursor for i, g in self.grabs.items() if g is item])

    def _changed(self, item):
        self._anchor.pop(id(item), None)

    def _raise(self, item):
        self.items = [i for i in self.items if i is not item] + [item]

    def _move(self, item, cursors):
        two = len(cursors) >= 2
        mid = np.mean(cursors[:2], axis=0)
        span = cursors[1] - cursors[0] if two else np.array([1.0, 0.0])
        dist, ang = max(np.linalg.norm(span), 1.0), math.atan2(span[1], span[0])
        a = self._anchor.get(id(item))
        if a is None:
            self._anchor[id(item)] = dict(mid=mid, dist=dist, ang=ang, center=item.center.copy(),
                                          scale=item.scale, angle=item.angle, last=mid)
            return
        turn = 0.0
        ratio = 1.0
        if two:
            item.scale = float(np.clip(a["scale"] * dist / a["dist"], self.MIN_SCALE, self.MAX_SCALE))
            ratio = item.scale / a["scale"]
            turn = ang - a["ang"]
            item.angle = a["angle"] + turn
        c, s = math.cos(turn), math.sin(turn)
        off = (a["center"] - a["mid"]) * ratio
        item.center = mid + np.array([c * off[0] - s * off[1], s * off[0] + c * off[1]])
        item.center = np.clip(item.center, [0, 0], [self.w, self.h])
        item.spin = item.spin + (mid - a["last"]) * 0.01   # 3D 물체는 끌면 구른다
        a["last"] = mid
