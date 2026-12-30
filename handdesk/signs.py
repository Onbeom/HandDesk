"""나만의 손동작. 손 모양을 두 번 보여 등록하고, 그 모양으로 잠깐 멈추면 정해 둔 일을 한다.

학습하지 않고 손 관절의 자리를 비교한다. 손의 자리와 크기, 왼손·오른손 차이는 없애고, 손바닥이 향한 쪽은 남긴다(엄지 위와 엄지 아래는 다른 동작).
평소 손 움직임(usual_hands.npz)과 방금까지 앱을 쓰던 손 모양(Recent)에 대 보아 저절로 눌릴 모양이면 더 꼭 맞고 더 오래 멈춰야 되게 하고,
그래도 눌릴 모양이면 등록할지 사용자에게 묻는다. '손동작이 아닌 것'을 함께 견주는 생각은
Shahi 외, Vision-Based Hand Gesture Customization from a Single Demonstration(UIST 2024)에서 왔다. 방법은 그 논문과 다르다.
"""
import configparser
import json
import os
import subprocess
from collections import deque
from pathlib import Path

import numpy as np

from . import settings
from .places import HOME, WIN, outside, show
from .places import apart as aside
from .tracker import palm_size

FILE = HOME / "signs.json"
USUAL = Path(__file__).with_name("usual_hands.npz")
JOINTS = [4, 8, 12, 16, 20, 3, 6, 10, 14, 18]           # 손끝 다섯, 가운데 마디 다섯

APP = {"펜": "pen", "지우개": "pen:rub", "펜 되돌리기": "pen:undo", "그림 모두 지우기": "pen:clear", "스크린샷": "pen:shot",
       "녹화": "record", "방금 이상했어": "odd", "바탕화면·창": "desk", "3D 창": "stage"} | ({"캐릭터": "doll"} if settings.DOLL else {})
KEYS = {"다음 슬라이드": "Right", "이전 슬라이드": "Left", "재생·멈춤": "XF86AudioPlay", "소리 크게": "XF86AudioRaiseVolume",
        "소리 작게": "XF86AudioLowerVolume", "소리 끄기": "XF86AudioMute", "앞서 쓰던 창": "Alt_L+Tab", "전체 화면": "F11",
        "복사": "Control_L+c", "붙여넣기": "Control_L+v", "되돌리기": "Control_L+z", "Esc": "Escape"}


def programs():
    """왼쪽 막대(독)나 작업 표시줄에 고정해 둔 프로그램. {이름: launch에 줄 것}"""
    if WIN:
        pinned = Path(os.environ["APPDATA"]) / "Microsoft/Internet Explorer/Quick Launch/User Pinned/TaskBar"
        return {p.stem: str(p) for p in sorted(pinned.glob("*.lnk"))}
    try:
        said = subprocess.run(["gsettings", "get", "org.gnome.shell", "favorite-apps"], capture_output=True, text=True, timeout=3).stdout
        names = json.loads(said.strip().replace("'", '"').removeprefix("@as "))
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {}
    places = [Path.home() / ".local/share", *map(Path, os.environ.get("XDG_DATA_DIRS", "/usr/local/share:/usr/share").split(":")), Path("/var/lib/snapd/desktop")]
    out = {}
    for n in names:
        file = next((p / "applications" / n for p in places if (p / "applications" / n).exists()), None)
        if file:
            c = configparser.ConfigParser(interpolation=None, strict=False)
            try:
                c.read(file, encoding="utf-8")
                entry = c["Desktop Entry"]
                out[entry.get("Name[ko]") or entry["Name"]] = n
            except (configparser.Error, KeyError, UnicodeDecodeError):
                pass
    return out


def launch(what):
    """programs에서 고른 것을 켠다."""
    if WIN:
        show(what)
    else:
        subprocess.Popen(["gtk-launch", what], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=outside(), **aside())


def feature(world, side):
    """(손바닥에서 본 관절 자리 (10, 3), 손바닥이 향한 쪽 (3, 3)). 왼손은 뒤집어 오른손과 같게 만든다."""
    p = np.array(world, float) - world[0]
    if side == "Left":
        p = p * (-1, 1, 1)
    p /= max(np.linalg.norm(p[9]), 1.3 * np.linalg.norm(p[17] - p[5]), 1e-6)
    y = p[9] / max(np.linalg.norm(p[9]), 1e-9)
    x = p[5] - p[17]
    x = x - (x @ y) * y
    x /= max(np.linalg.norm(x), 1e-9)
    turn = np.stack([x, y, np.cross(x, y)])
    return p[JOINTS] @ turn.T, turn


def apart(a, b):
    """두 손 모양이 얼마나 다른지. 가장 다른 손가락의 차이다(손 크기가 1). 평균을 내면 손가락 하나만 다른 모양을 가르지 못한다."""
    d = np.linalg.norm(a - b, axis=-1)
    return (0.6 * d[..., :5] + 0.4 * d[..., 5:]).max(-1)


def tilt(a, b):
    """두 손바닥이 향한 쪽의 차이(도)."""
    return np.degrees(np.arccos(np.clip((np.sum(a * b, (-1, -2)) - 1) / 2, -1, 1)))


class Sign:
    """등록한 손동작 하나."""

    def __init__(self, name, do, shapes, turns, near, dwell=None):
        self.name, self.do, self.shapes, self.turns, self.near = name, do, np.asarray(shapes, float), np.asarray(turns, float), float(near)
        self.dwell = dwell or Signs.DWELL[do.split(":")[0] in ("key", "run") or do == "app:pen:clear"]

    def off(self, shape, turn):
        """얼마나 다른지. 1보다 작으면 이 동작이다. 여러 장면을 한꺼번에 주면 장면마다."""
        shape, turn = np.asarray(shape)[..., None, :, :], np.asarray(turn)[..., None, :, :]
        return np.maximum(apart(self.shapes, shape) / self.near, tilt(self.turns, turn) / Signs.TILT).min(-1)

    def data(self):
        return dict(name=self.name, do=self.do, near=round(self.near, 4), dwell=self.dwell, shapes=self.shapes.round(3).tolist(), turns=self.turns.round(3).tolist())


class Signs:
    """등록한 손동작들을 알아본다."""

    TILT = 40.0                     # 손바닥 방향이 이만큼 달라도 같은 동작으로 본다(도)
    DWELL = 0.6, 1.0                # 이만큼 멈춰 있으면 한다. 뒤는 다른 프로그램에 가거나 되돌리기 어려운 일(초)
    MISS = 0.12                     # 그 사이 이만큼은 놓쳐도 된다(초)
    GAP = 0.25                      # 장면이 이만큼 끊겼으면 멈춰 있던 것으로 치지 않고 처음부터 센다(초)
    LEAST = 0.03                    # 손바닥이 화면 폭의 이만큼은 되어야 모양을 믿는다

    def __init__(self, path=None):
        self.path, self.all = path or FILE, []
        try:
            self.all = [Sign(**d) for d in json.loads(self.path.read_text(encoding="utf-8"))]
        except (OSError, ValueError, TypeError):
            pass
        self.clear()

    def clear(self):
        self._held = {}             # 손 id -> [동작, 시작한 때, 마지막으로 맞은 때, 했는지]
        self.doing = None           # 화면에 보일 것 (손 id, 이름, 0~1)

    def save(self):
        self.path.write_text(json.dumps([s.data() for s in self.all], ensure_ascii=False), encoding="utf-8")
        self.clear()

    def which(self, shape, turn):
        """가장 비슷한 동작. 없으면 None."""
        off = [s.off(shape, turn) for s in self.all]
        return self.all[int(np.argmin(off))] if off and min(off) < 1 else None

    def update(self, hands, t, width, busy=()):
        """이번에 할 동작들. busy: 다른 일을 하고 있는 손 id."""
        out, self.doing = [], None
        for h in hands:
            free = self.all and h.visible and not (h.pinching or h.right or h.drag) and h.id not in busy and palm_size(h.raw.points) > self.LEAST * width
            now = self.which(*feature(h.raw.world, h.side)) if free else None
            held = self._held.get(h.id)
            if now is not None and (held is None or held[0] is not now or t - held[2] > self.GAP):
                held = self._held[h.id] = [now, t, t, held is not None and held[0] is now and held[3]]
            elif now is not None:
                held[2] = t
            elif held and t - held[2] > self.MISS:
                del self._held[h.id]
                continue
            if held and not held[3]:
                part = (t - held[1]) / held[0].dwell
                if part >= 1 and now is not None:
                    held[3] = True              # 손 모양을 풀었다가 다시 해야 또 한다
                    out.append(held[0])
                elif part > 0.3:
                    self.doing = h.id, held[0].name, min(part, 1.0)
        self._held = {i: v for i, v in self._held.items() if i in {h.id for h in hands}}
        return out


def usual():
    """평소 손 움직임 [(시각들, 모양들, 방향들)]. 손마다 하나."""
    try:
        z = np.load(USUAL)
    except OSError:
        return []
    return [(z["t"][z["who"] == i], z["shape"][z["who"] == i].astype(float), z["turn"][z["who"] == i].astype(float)) for i in np.unique(z["who"])]


class Recent:
    """앱을 쓰는 동안의 손 모양. 메모리에만 두고 파일로 남기지 않는다."""

    KEEP, EVERY = 300.0, 0.08       # 이만큼 기억하고, 이 간격으로 솎는다(초)
    TRY = 20.0                      # 등록하기 바로 앞에 그 모양을 연습했을 수 있어 이만큼은 뺀다(초)

    def __init__(self):
        self.rows, self._last, self.t = deque(), {}, 0.0
        self.tried = deque(maxlen=5)        # 등록해 보았지만 되지 않은 모양. 다시 하려고 연습하는 것을 자주 하는 모양으로 치지 않는다

    def add(self, hands, t, signs, width):
        self.t = t
        for h in hands:
            if h.visible and t - self._last.get(h.id, -1e9) >= self.EVERY and palm_size(h.raw.points) > Signs.LEAST * width:
                self._last[h.id] = t
                shape, turn = feature(h.raw.world, h.side)
                if signs.which(shape, turn) is None and all(s.off(shape, turn) >= 1 for s in self.tried):       # 등록한 동작은 일부러 한 것이다
                    self.rows.append((t, h.id, shape, turn))
        while self.rows and t - self.rows[0][0] > self.KEEP:
            self._last.pop(self.rows.popleft()[1], None)

    def seen(self):
        """usual()과 같은 꼴."""
        rows = [r for r in self.rows if self.t - r[0] > self.TRY]
        return [tuple(np.array(v) for v in zip(*((a, s, r) for a, k, s, r in rows if k == i))) for i in {k for _, k, _, _ in rows}]


def slips(sign, seen=None, dwell=Signs.DWELL[0]):
    """평소 손 움직임에서 이 동작으로 잘못 알아본 횟수."""
    n = 0
    for t, shape, turn in usual() if seen is None else seen:
        since = last = None
        done = False
        for at, off in zip(t, sign.off(shape, turn)):
            if off < 1:
                if since is None or at - last > Signs.MISS + 0.05:
                    since, done = at, False
                last = at
                if not done and at - since >= dwell:
                    n, done = n + 1, True
    return n


class Lesson:
    """손동작 등록. 손 모양을 두 번 보여 주면 끝난다."""

    READY, SHOW, REST, LATE = 3.0, 1.4, 0.8, 12.0      # 준비, 보여 주기, 두 번 사이에 손을 푸는 시간, 이만큼 기다려도 안 되면 그만둔다(초)
    NEAR = 0.22, 0.34                                   # 같은 모양으로 보는 거리의 아래와 위. 가만히 든 손도 0.1~0.3은 흔들리고, 손가락 하나가 다르면 0.45를 넘는다
    DIFFER = "두 번 보인 모양이 서로 많이 다릅니다. 같은 모양으로 다시 해 주세요"
    KEEP = 5                                            # 한 번에 남기는 본보기 수
    SAME = 0.28                                         # 이미 등록한 것과 이보다 비슷하면 가를 수 없다. 이보다 다르면 더 비슷한 쪽으로 알아본다
    LONGER = 1.0, 1.5                                   # 저절로 눌릴 수 있는 모양은 이만큼 멈춰야 한다(DWELL과 짝, 초)

    def __init__(self, name, do, others=(), seen=None):
        self.name, self.do, self.others, self.seen = name, do, list(others), seen
        self.state, self.since, self.took, self.takes, self.sign, self.why = "ready", None, [], [], None, ""
        self._wrong = False
        self.maybe, self.numbers = None, ""             # 두 번 보인 모양으로 만든 동작(등록하지 않았어도), 터미널에 남길 수치

    @property
    def done(self):
        return self.state in ("done", "failed", "unsure")

    def keep(self):
        """저절로 눌릴 수 있다고 알렸는데도 등록하겠다고 했다."""
        if self.state == "unsure":
            self._finish()

    def _finish(self):
        self.sign, self.state = self.maybe, "done"
        self.why = f"이 모양으로 {self.sign.dwell}초 멈추면 '{self.name}'"

    def words(self, t):
        """(큰 글씨, 작은 글씨, 진행 0~1)"""
        s = 0 if self.since is None else t - self.since
        if self.state == "ready":
            return f"{max(int(np.ceil(self.READY - s)), 1)}초 뒤 손 모양을 보여 주세요", "카메라에 손 전체가 보이게 들고, 정한 모양으로 멈춥니다", 0.0
        if self.state in ("first", "second"):
            part = min((self.took[-1][0] - self.took[0][0]) / self.SHOW, 1) if self.took else 0.0
            return "그대로 멈춰 주세요" if self.took else "손 모양을 보여 주세요", ("한 번 더 같은 모양" if self.state == "second" else "첫 번째"), part
        if self.state == "rest":
            return "손을 폈다가 다시 같은 모양", "두 번을 견주어 얼마나 비슷해야 하는지 정합니다", 0.0
        return {"done": "등록했습니다", "unsure": "저절로 눌릴 수 있는 모양입니다"}.get(self.state, "등록하지 못했습니다"), self.why, 1.0

    def update(self, hands, t, width):
        if self.done:
            return
        self.since = t if self.since is None else self.since
        shown = [h for h in hands if h.visible and palm_size(h.raw.points) > Signs.LEAST * width]
        h = min(shown, key=lambda h: h.raw.points[:, 1].mean(), default=None)          # 가장 높이 든 손
        if self.state == "ready":
            if t - self.since >= self.READY:
                self._go("first", t)
            return
        if self.state == "rest":
            now = feature(h.raw.world, h.side) if h else None
            if now is None or apart(np.array([s for _, s, _, _ in self.takes[0]]), now[0]).min() > 0.42:
                self._loose = t if self._loose is None else self._loose
                if t - self._loose >= 0.15:
                    self._go("second", t)
            elif t - self.since > 4 * self.REST:        # 손을 풀지 않아도 기다리다 넘어간다
                self._go("second", t)
            return
        if t - self.since > self.LATE:
            self._fail(self.DIFFER if self._wrong else "손이 잘 보이지 않거나 자꾸 움직입니다. 밝은 곳에서 손 전체가 보이게 들고 멈춰 주세요")
            return
        if h is None:
            if self.took and t - self.took[-1][0] > 0.3:
                self.took = []
            return
        shape, turn = feature(h.raw.world, h.side)
        if self.state == "second" and apart(np.array([s for _, s, _, _ in self.takes[0]]), shape).min() > 0.42:
            self.took, self._wrong = [], True           # 아직 그 모양이 아니다
            return
        if self.took and (apart(self.took[-1][1], shape) > 0.35 or t - self.took[-1][0] > 0.3):
            self.took = []                              # 움직이고 있거나 장면이 끊겼다
        self.took.append((t, shape, turn, h.pinching or h.right or h.drag))
        if t - self.took[0][0] >= self.SHOW:
            self.takes.append(self.took)
            if self.state == "first":
                self._go("rest", t)
            else:
                self._judge()

    def _go(self, state, t):
        self.state, self.since, self.took, self._loose, self._wrong = state, t, [], None, False

    def _fail(self, why):
        self.state, self.why = "failed", why

    def _judge(self):
        """두 번 보인 모양으로 동작을 만들고, 써도 되는지 본다."""
        if np.mean([p for take in self.takes for *_, p in take]) > 0.3:
            self._fail("엄지와 검지, 엄지와 새끼를 붙이는 모양은 누르기로 쓰고 있습니다. 다른 모양으로 해 주세요")
            return
        one, two = (np.array([s for _, s, _, _ in take]) for take in self.takes)
        across = np.array([apart(one, s).min() for s in two])
        turns = np.array([[tilt(np.array([r for *_, r, _ in self.takes[0]]), r).min()] for *_, r, _ in self.takes[1]])
        self.numbers = f"두 번의 차이 {np.median(across):.2f}(한도 {self.NEAR[1]}), 손바닥 방향 차이 {np.median(turns):.0f}도(한도 {Signs.TILT:.0f})"
        picked = [take[i] for take in self.takes for i in np.linspace(0, len(take) - 1, self.KEEP).astype(int)]
        shapes, facing = [s for _, s, _, _ in picked], [r for *_, r, _ in picked]
        near = float(np.clip(1.5 * np.percentile(across, 90) + 0.05, *self.NEAR))
        self.maybe = Sign(self.name, self.do, shapes, facing, near)
        if np.median(across) > self.NEAR[1] or np.median(turns) > Signs.TILT:
            self._fail(self.DIFFER)
            return
        for o in self.others:
            far = min((apart(o.shapes, s)[tilt(o.turns, r) < Signs.TILT].min(initial=9.0) for s, r in zip(shapes, facing)), default=9.0)
            if far < self.SAME:
                self.numbers += f", '{o.name}'과의 차이 {far:.2f}(한도 {self.SAME})"
                self._fail(f"이미 등록한 '{o.name}'과 너무 비슷합니다. 다른 모양으로 하거나 '{o.name}'을 먼저 지워 주세요")
                return
        # 저절로 눌릴 모양이면 더 꼭 맞아야 되게, 더 오래 멈춰야 되게 해 본다
        least = min(max(self.NEAR[0], 1.1 * float(np.percentile(across, 90))), near)
        short = self.maybe.dwell
        long = self.LONGER[short == Signs.DWELL[1]]
        found = []
        for n, d in (near, short), ((near + least) / 2, long), (least, long):
            one = Sign(self.name, self.do, shapes, facing, n, d)
            found.append((slips(one, self.seen, d), one))
            if not found[-1][0]:
                break
        n, self.maybe = min(found, key=lambda v: (v[0], -v[1].dwell))
        self.numbers += f", 저절로 눌린 횟수 {[k for k, _ in found]}, 비슷함 {self.maybe.near:.2f}, 멈추는 시간 {self.maybe.dwell}초"
        if n:
            self.state, self.why = "unsure", f"평소 손 움직임에서도 {n}번 나온 모양입니다. 그래도 등록하거나, 손가락을 다르게 편 모양으로 다시 하세요"
            return
        self._finish()
