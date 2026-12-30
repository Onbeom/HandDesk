"""버튼 패널. 버튼 위에서 엄지와 검지를 모으면 눌린다. 그리기를 모르는 순수 로직이다.

평소에는 화살표만 보인다. 화살표를 누르면 버튼이 펼쳐지고 다시 누르면 접힌다.
집게를 움직이려고 손가락을 모으다 버튼이 저절로 눌리는 것을 막기 위해서다.
화살표는 집어서 끌면 옮겨지고, 펼쳤을 때 나오는 "크기"를 집어서 끌면 커지거나 작아진다.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import settings


@dataclass
class Button:
    key: str
    label: str
    hold: float = 0.0      # 0보다 크면 이 시간(초)만큼 모으고 있어야 눌린다
    active: bool = False
    rect: tuple = (0, 0, 0, 0)
    fill: tuple = None     # 칸의 색(BGR). 색 표에 쓴다


class Panel:
    COOLDOWN = 0.6         # 손 떨림으로 두 번 눌리는 것을 막는다
    SMALL, LARGE = 0.4, 1.6

    def __init__(self, width, height, place=None):
        """place: 화살표의 자리와 크기 {"x", "y": 화면에서의 비율, "scale"}."""
        self.home = [Button("body", "전신"), Button("record", "녹화 시작"), Button("objects", "물체"), Button("scan", "스캔"),
                     Button("stage", "3D 창"), Button("doll", "캐릭터"), Button("pen", "펜"), Button("robot", "로봇"), Button("who", "인원"), Button("reset", "위치 초기화"),
                     Button("face", "얼굴 변환"), Button("facepick", "얼굴 선택"), Button("suit", "몸 변환"), Button("suitpick", "몸 선택"),
                     Button("desk", "바탕화면"), Button("view", "작은 화면"), Button("set", "설정"), Button("odd", "방금 이상했어"), Button("help", "도움말"),
                     Button("quit", "종료 (1초)", hold=1.0)]
        if not settings.LOOKS:
            self.home = [b for b in self.home if b.key not in ("face", "facepick", "suit", "suitpick")]
        if not settings.DOLL:
            self.home = [b for b in self.home if b.key != "doll"]
        self.main, self.entries, self.page, self.prefix = self.home, None, 0, "add"
        self.arrow, self.size, self.folded, self._menu, self.extra = Button("fold", "▶"), Button("size", "크기"), True, [], []
        self.hover, self.pressed = set(), {}    # 버튼 key / 버튼 key -> 눌린 정도(0~1)
        self._open = {}                         # 손 id -> 직전에 손가락이 벌어져 있었는지
        self._down = {}                         # 손 id -> (버튼, 모으기 시작한 시각)
        self._grab = {}                         # 손 id -> 화살표나 크기 버튼을 집은 순간의 기준값
        self._last = {}
        self.moved = False                      # 자리나 크기가 바뀌어 저장할 것이 있는지
        self.resize(width, height, place)

    def resize(self, width, height, place=None):
        """놓일 화면이 바뀌었다."""
        place = place or {}
        self.width, self.height, self.u = width, height, height / 720
        self.x, self.y = float(place.get("x", 0.03)), float(place.get("y", 12 / 720))
        self.scale = float(np.clip(place.get("scale", 1.0), self.SMALL, self.LARGE))
        self._down, self._grab = {}, {}
        self._show()

    @property
    def place(self):
        return dict(x=round(self.x, 4), y=round(self.y, 4), scale=round(self.scale, 3))

    def _show(self):
        """지금 보여야 하는 버튼만 self.buttons에 두고 자리를 정한다. 보이지 않는 버튼은 눌리지 않는다."""
        home, u = self.main is self.home, self.u    # 촬영, 직접 고르기처럼 바뀐 줄은 접지 않는다
        side = 54 * u * self.scale
        ax, ay = min(max(self.x * self.width, 0), self.width - side), min(max(self.y * self.height, 0), self.height - side)
        self.arrow.rect, self.arrow.label = (ax, ay, side, side), "▶" if self.folded else "◀"
        k = min(max(self.scale, 0.75), 1.3) * u     # 화살표를 아주 작게 해도 글자는 읽을 수 있어야 한다
        gap, tall, edge = 10 * k, 54 * k, 0.03 * self.width
        lines = [] if home and self.folded else [self.main]
        if home:
            room = max(self.width - edge - (ax + side + gap), ax - gap - edge)
            right = room == self.width - edge - (ax + side + gap)
            per = int(min(max((room + gap) // (92 * k + gap), 1), 9))
            lines = [line[i:i + per] for line in lines for i in range(0, len(line), per)]
            most = min(per, 9)
        else:
            room, right, most = 0.94 * self.width, None, max(6, len(self.main))
        if self._menu:
            lines.append(self._menu)
        high = len(lines) * (tall + gap) - gap
        top = min(ay, max(self.height - high - 8 * u, 8 * u)) if home else 12 * u
        for n, line in enumerate(lines):
            many = max(most, len(line)) if line is not self._menu else max(6, len(line))
            wide = min(150 * k, (room - gap * (many - 1)) / many)
            total = len(line) * (wide + gap) - gap
            left = (self.width - total) / 2 if right is None else ax + side + gap if right else ax - gap - total
            for i, b in enumerate(line):
                b.rect = (left + i * (wide + gap), top + n * (tall + gap), wide, tall)
        self.bottom = max([ay + side] * home + [top + high] * bool(lines)) if (ay < self.height / 2 or not home) else 0.0
        low = ay + side + 5 * u
        self.size.rect = (ax, low if low + 24 * u < self.height else ay - 29 * u, max(side, 34 * u), 24 * u)
        self.buttons = [self.arrow] * home + [self.size] * (home and not self.folded) + [b for line in lines for b in line] + self.extra

    def toggle(self):
        """화살표. 버튼을 펼치거나 접는다."""
        self.folded = not self.folded
        self.close_menu()

    def cycle(self):
        """마우스로 크기 버튼을 누르면 정해진 크기를 돌아가며 고른다."""
        self.scale = next((s for s in (0.7, 0.5, 1.4) if s < self.scale - 0.01), 1.4) if self.scale > 0.51 else 1.0
        self.moved = True
        self._show()

    @property
    def menu_open(self):
        return self.entries is not None

    def use(self, buttons=None):
        """첫 줄을 (key, 이름, 유지 시간) 목록으로 바꾼다. None이면 원래 버튼."""
        if buttons is not None and [(b.key, b.label, b.hold) for b in self.main] == list(buttons):
            return
        if buttons is None and self.main is self.home:
            return
        self.main = self.home if buttons is None else [Button(*b) for b in buttons]
        self._down.clear()
        self._grab.clear()
        self.close_menu()

    def add(self, extra):
        """자리를 이미 정한 버튼들(색 표)을 더 보인다."""
        if extra != self.extra:
            self.extra = extra
            self._show()

    def open_menu(self, names, page=0, prefix="add"):
        """버튼 아래 줄에 고를 것을 보인다. key는 "prefix:번호"."""
        self.prefix = prefix
        per = 6 if len(names) <= 6 else 5
        self.entries, self.page = list(names), page % max(1, math.ceil(len(names) / per))
        first = self.page * per
        row = [Button(f"{prefix}:{i}", n if len(n) <= 9 else n[:8] + "…")
               for i, n in list(enumerate(names))[first:first + per]]
        if len(names) > per:
            row.append(Button("more", "다음 ▶"))
        self._menu = row
        self._show()

    def next_page(self):
        self.open_menu(self.entries, self.page + 1, self.prefix)

    def close_menu(self):
        self.entries, self._menu = None, []
        self._show()

    def at(self, p):
        for b in self.buttons:
            x, y, w, h = b.rect
            m = max(5 * self.u, (40 * self.u - w) / 2 if b is self.arrow else 0)     # 작은 화살표도 집을 수 있게
            if b is self.size:
                m = 2 * self.u
            if x - m <= p[0] < x + w + m and y - m <= p[1] < y + h + m:
                return b
        return None

    def update(self, hands, t):
        """(이번에 눌린 버튼 key 목록, 버튼을 누르고 있어 물체를 잡으면 안 되는 손 id)."""
        clicked = []
        self.hover = set()
        ids = {h.id for h in hands}
        self._down = {i: d for i, d in self._down.items() if i in ids}
        self._grab = {i: g for i, g in self._grab.items() if i in ids}
        for h in hands:
            b = self.at(h.cursor)
            if b:
                self.hover.add(b.key)
            if h.id in self._grab:
                self._drag(h, t, clicked)
            elif not h.pinching:
                self._down.pop(h.id, None)
            elif b and self._open.get(h.id):
                # 벌린 손을 버튼 위에서 모은 순간만 누르기로 본다. 물체를 끌고 지나가면 눌리지 않는다.
                if b in (self.arrow, self.size):        # 화살표는 옮기려는 것일 수 있어 손을 뗄 때 정한다
                    self._grab[h.id] = dict(button=b, at=np.array(h.cursor, float), corner=np.array(self.arrow.rect[:2]), scale=self.scale, far=False)
                    continue
                self._down[h.id] = (b, t)
                if not b.hold:
                    self._click(b, t, clicked)
            elif h.id in self._down and self._down[h.id][0].hold:
                held, since = self._down[h.id]
                if b is not held:
                    del self._down[h.id]        # 버튼 밖으로 나가면 취소
                elif t - since >= held.hold:
                    self._click(held, t, clicked)
        self._open = {h.id: not h.pinching for h in hands}
        self.pressed = {b.key: min((t - since) / b.hold, 1) if b.hold else 1.0
                        for b, since in self._down.values()} | {g["button"].key: 1.0 for g in self._grab.values()}
        return clicked, set(self._down) | set(self._grab)

    def _drag(self, h, t, clicked):
        """화살표나 크기 버튼을 집은 손."""
        g = self._grab[h.id]
        if not h.pinching:
            del self._grab[h.id]
            if g["far"]:
                self.moved = True
            elif g["button"] is self.arrow:
                self._click(self.arrow, t, clicked)
            return
        c = np.array(h.cursor, float)
        g["far"] = g["far"] or np.linalg.norm(c - g["at"]) > 16 * self.u
        if not g["far"]:
            return
        if g["button"] is self.arrow:
            x, y = g["corner"] + c - g["at"]
            side = self.arrow.rect[2]
            self.x = min(max(x, 0), self.width - side) / self.width
            self.y = min(max(y, 0), self.height - side) / self.height
        else:                                   # 오른쪽 아래로 끌면 커지고 왼쪽 위로 끌면 작아진다
            self.scale = float(np.clip(g["scale"] + (c - g["at"]).sum() / (150 * self.u), self.SMALL, self.LARGE))
        self._show()

    def _click(self, b, t, clicked):
        if t - self._last.get(b.key, -1e9) >= self.COOLDOWN:
            self._last[b.key] = t
            clicked.append(b.key)
