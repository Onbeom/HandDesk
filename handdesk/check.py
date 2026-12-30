"""모션 점검. 손동작마다 여러 번 시켜 보고 얼마나 알아보는지 잰 뒤, 어떤 "누르기" 설정이 맞는지 알려 준다.

바탕화면 조작과 똑같은 판정(desktop.Fingers, desktop.Pointer)을 쓰되 진짜 마우스 대신 Sink에 적기만 하므로,
점검하는 동안 다른 프로그램은 눌리지 않는다.

- Judge:       손 → 한 일 → 시킨 일이 맞는지. 점검하는 동안에도, 찍어 둔 손을 다른 설정으로 다시 볼 때도 쓴다
- MotionCheck: 차례를 진행하고 결과를 낸다

끝나면 checks/날짜_시각.json.gz에 결과와 손 좌표를 남긴다(영상은 남기지 않는다). 기준을 바꾼 뒤 같은 손으로 다시 재려면:
    .venv/bin/python -m handdesk.check checks/파일.json.gz
"""
import gzip
import json
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .desktop import Fingers, Pointer
from .places import HOME
from .tracker import TOUCH, Detection, HandTracks

FOLDER = HOME / "checks"
DOUBLE = 0.4            # 두 번 누르기로 치는 간격(초). GNOME의 처음 값
APART, LYING = "안 붙은 것으로 봄", "손을 세우지 않음"


@dataclass
class Step:
    name: str
    how: str
    limit: float        # 한 번에 주는 시간(초)


STEPS = {
    "still": Step("손만 움직이기", "손가락을 뗀 채, 파란 원이 초록 원을 따라가게 손만 움직이세요", 12),
    "tap": Step("누르기", "파란 원을 초록 원에 올리고 엄지와 검지를 톡 붙였다 떼세요", 6),
    "double": Step("두 번 누르기", "파란 원을 초록 원에 올리고 엄지와 검지를 빠르게 톡톡 두 번 붙이세요", 6),
    "scroll": Step("밀기", "엄지와 검지를 붙이고 바로 화살표 쪽으로 미세요", 6),
    "drag": Step("끌기", "파란 원을 노란 원에 올리고 엄지와 중지를 붙여, 초록 원까지 끌어다 놓으세요", 10),
    "right": Step("오른쪽 누르기", "파란 원을 초록 원에 올리고 엄지와 새끼를 붙이세요. 검지는 떼고 있어야 합니다", 6),
    "zoom": Step("확대·축소", "두 손 모두 엄지와 검지를 붙이고", 8),
    "home": Step("바탕화면 보기", "맨 아래 막대에서 붙이고 위로 밀면서 떼세요", 9),
    "windows": Step("열린 창 모두", "맨 아래 막대에서 붙이고 위로 민 뒤 붙인 채 멈추세요", 9),
    "switch": Step("앞서 쓰던 창", "맨 아래 막대에서 붙이고 옆으로 미세요", 9),
}
SETS = {"기본 동작": ["still", "tap", "double", "scroll", "drag", "right"],
        "두 손·화면 끝": ["still", "zoom", "home", "windows", "switch"]}
SETS["모두"] = list(STEPS)
KEYS = {("Super_L", "d"): STEPS["home"].name, ("Super_L",): STEPS["windows"].name, ("Alt_L", "Tab"): STEPS["switch"].name}
TIPS = {
    APART: "손가락을 벌렸다가 빠르게 모으면 잘 눌립니다",
    LYING: "손끝이 위로 가게 손을 세우세요",
    "밀기": "붙인 채 손을 빠르게 움직이면 밀기가 됩니다. 멈춘 채 톡 붙이세요",
    "한 번만 눌림": "두 번째를 더 빨리 붙이세요",
    "두 번이 느림": "두 번째를 더 빨리 붙이세요",
    "원 밖을 누름": "손끝이 아니라 파란 원을 맞추세요. 천천히 움직이면 더 세밀하게 움직입니다",
}


@dataclass
class Trial:
    step: str
    want: list              # 원의 자리(끌기는 두 곳)나 방향
    start: float
    end: float = None
    ok: bool = False
    bad: list = field(default_factory=list)         # 잘못 알아본 것과 놓친 것
    false: int = 0          # 가만히 있으라고 했는데 붙인 것으로 본 횟수

    @property
    def first(self):
        """한 번에 됐는지."""
        return self.ok and not self.bad


class Sink:
    """진짜 마우스 대신 한 일을 적기만 한다."""

    def __init__(self, size):
        self.most, self.at, self.log = np.array(size, float) - 1, np.zeros(2), []

    def where(self):
        return self.at.copy()

    def move(self, p):
        self.at = np.clip(np.round(p), 0, self.most)
        return self.at.copy()

    def button(self, down, which=1):
        self.log.append(("button", down, which, self.at.copy()))

    def key(self, *names):
        self.log.append(("key", names))

    def zoom(self, steps):
        self.log.append(("zoom", steps))


class Judge:
    NEAR = 0.021            # 원의 반지름(화면 폭의 비율). 1920 화면에서 40픽셀

    def __init__(self, size):
        self.size, self.sink, self.fingers, self.trial = np.array(size, float), Sink(size), Fingers(size), None
        self.pointer = Pointer(self.sink, size[0], self.fingers.put, size[1])
        self._touch, self._told, self._slid = False, False, np.zeros(2)
        self._press, self._dips, self._open = (0.0, np.zeros(2)), {}, {}
        self._clear()

    def _clear(self):
        self._taps, self._zoom, self._missed = [], 0, -1e9

    def begin(self, trial):
        self.pointer.release()
        self.pointer.wheel.stop()
        self.sink.log.clear()
        self.trial, self._dips, self._touch = trial, {}, False
        self._clear()

    def point(self, hands, view, t):
        return self.fingers(hands, view, t)

    def feed(self, hands, fingers, t, busy=()):
        self.sink.log.clear()
        self.pointer.update(fingers, t, busy)
        did, tr = self._did(t), self.trial
        if tr is None:
            return
        if tr.step == "still":
            tr.false += self._new + sum(name == STEPS["right"].name for name, _ in did)
            return
        if not tr.ok:
            self._miss(hands, fingers, t, tr)
            for name, v in did:
                if not tr.ok:
                    self._mark(tr, name, v, t)
            if self._taps and t - self._taps[0][0] > 1.0:
                self._taps.clear()
                tr.bad.append("한 번만 눌림")

    def _did(self, t):
        """이번 장면에서 끝난 일 [(이름, 값)]."""
        out, down = [], self.pointer.down
        self._new = down and not self._touch
        for e in self.sink.log:
            if e[0] == "key":
                out.append((KEYS.get(e[1], "+".join(e[1])), None))
            elif e[0] == "zoom":
                out.append((STEPS["zoom"].name, e[1]))
            elif e[2] >= 4:
                self._slid += e[1] * np.array({4: (0, 1), 5: (0, -1), 6: (1, 0), 7: (-1, 0)}[e[2]])
            elif e[2] == 3:
                out += [(STEPS["right"].name, e[3])] * e[1]
            elif e[1]:
                self._press = t, e[3]
            else:                               # 붙인 채 머물다 그대로 떼도 프로그램에는 누르기다
                since, at = self._press
                far = np.linalg.norm(e[3] - at) > 0.012 * self.size[0]
                out.append((STEPS["drag" if far else "tap"].name, (since, e[3])))
        if self._new:
            self._slid[:], self._told = 0, False
        if not self._told and (np.abs(self._slid).max() >= 3 or not down and self._slid.any()):      # 떼고 나서 미끄러지는 것은 다시 세지 않는다
            self._told = True
            out.append((STEPS["scroll"].name, self._slid.copy()))
        self._touch = down
        return out

    def _miss(self, hands, fingers, t, tr):
        """손가락을 모았다 뗐는데 붙인 것으로 보지 않은 때를 찾는다."""
        little = tr.step == "right"
        close, far = (0.45, 0.6) if little else (0.35, 0.5)
        for h, f in zip(hands, fingers):
            if not h.visible:
                continue
            v, on, d = h.little if little else h.pinch_ratio, h.right if little else h.pinching or h.drag, self._dips.get(h.id)
            if d is None:
                if v < close and self._open.get(h.id):
                    self._dips[h.id] = dict(on=on, up=f.ready)
            elif v > far:
                del self._dips[h.id]
                if not (d["on"] and d["up"]) and t - self._missed > 0.4:        # 두 손이 함께 놓친 것은 한 번으로 센다
                    self._missed = t
                    tr.bad.append(APART if not d["on"] else LYING)
            else:
                d["on"], d["up"] = d["on"] or on, d["up"] or f.ready
            self._open[h.id] = v > far or self._open.get(h.id, False) and v >= close

    def _mark(self, tr, name, v, t):
        """한 일이 시킨 일이면 됐다고 적고, 아니면 무엇으로 알아봤는지 적는다."""
        near = self.NEAR * self.size[0]
        if name != STEPS[tr.step].name and not (tr.step == "double" and name == STEPS["tap"].name):
            tr.bad.append(name)
        elif tr.step in ("tap", "double", "right"):
            since, at = v if tr.step != "right" else (t, v)
            if np.linalg.norm(at - tr.want) > near:
                tr.bad.append("원 밖을 누름")
                self._taps.clear()
            elif tr.step == "double":
                self._taps.append((since, at))
                if len(self._taps) == 2:
                    a, b = self._taps
                    self._taps = []
                    tr.ok = bool(b[0] - a[0] <= DOUBLE + 1e-6 and np.linalg.norm(a[1] - b[1]) < 5)
                    tr.bad += [] if tr.ok else ["두 번이 느림"]
            else:
                tr.ok = True
        elif tr.step == "drag":
            held, put = (np.linalg.norm(at - goal) < 1.5 * near for at, goal in zip((self._press[1], v[1]), tr.want))
            tr.ok = bool(held and put)
            tr.bad += [] if tr.ok else ["원 밖에 놓음" if held else "원 밖을 잡음"]
        elif tr.step == "scroll":
            tr.ok = bool(v @ tr.want > 0)
            tr.bad += [] if tr.ok else ["반대로 밀림"]
        elif tr.step == "zoom":
            self._zoom += v * tr.want[0]
            tr.ok = bool(self._zoom >= 2)
            if self._zoom <= -2:
                self._zoom = 0
                tr.bad.append("반대로 됨")
        else:
            tr.ok = True


def again(frames, trials, view, size, touch):
    """찍어 둔 손을 다른 누르기 설정으로 다시 본다. 같은 차례의 새 결과."""
    tracks, judge, out = HandTracks(touch=touch), Judge(size), [replace(x, ok=False, bad=[], false=0) for x in trials]
    ahead, until = list(out), 0.0
    for t, found in frames:
        hands = tracks.update(found, t, view[0])
        judge.feed(hands, judge.point(hands, view, t), t)
        if judge.trial is not None and t > until:
            judge.trial = None
        while ahead and ahead[0].start <= t:
            tr = ahead.pop(0)
            judge.begin(tr)
            until = tr.end + (0.0 if tr.step == "still" else 0.6)       # 더 엄한 설정에서는 조금 늦게 알아볼 수 있다
    return out


def score(trials):
    """(한 번에 된 횟수, 저절로 붙은 횟수)."""
    return sum(x.first for x in trials if x.step != "still"), sum(x.false for x in trials)


def table(trials):
    """동작마다 [이름, 횟수, 한 번에, 다시 해서, 못함, 걸린 시간의 가운데값, 가장 많은 문제]."""
    out = []
    for key in dict.fromkeys(x.step for x in trials):
        rows = [x for x in trials if x.step == key]
        took = [x.end - x.start for x in rows if x.ok]
        first, ok = sum(x.first for x in rows), sum(x.ok for x in rows)
        if key == "still":
            out.append((STEPS[key].name, 0, 0, 0, sum(x.false for x in rows), None, ""))
            continue
        worst = Counter(b for x in rows for b in x.bad).most_common(1)
        out.append((STEPS[key].name, len(rows), first, ok - first, len(rows) - ok, float(np.median(took)) if took else None,
                    f"{worst[0][0]} {worst[0][1]}번" if worst else ""))
    return out


def choose(tried, now):
    """누르기 설정을 고른다. tried: {설정: (한 번에 된 횟수, 저절로 붙은 횟수)}. 한두 번 차이는 우연일 수 있어 바꾸지 않는다."""
    worth = {k: good - 2 * false for k, (good, false) in tried.items()}
    best = max(worth, key=lambda k: (worth[k], k == now, k == "보통"))
    return best if worth[best] >= worth[now] + 3 else now


class MotionCheck:
    INTRO, REST, TRIES = 4.0, 0.8, 10

    def __init__(self, steps, view, size=(1920, 1080), touch="보통", tries=TRIES, folder=FOLDER):
        self.steps, self.view, self.size, self.touch, self.tries, self.folder = list(steps), view, size, touch, tries, folder
        self.scale = np.array(view, float) / np.array(size, float)
        self.judge, self.trials, self.frames, self.delays = Judge(size), [], [], []
        self.i, self.n, self.state, self.since = 0, 0, "intro", None
        self.fingers, self.last, self.rows, self.advice, self.better, self.pace, self.file = [], "", [], [], None, "", None
        self._dice, self._t, self._spent = np.random.default_rng(7), None, 0.0
        self._plan()

    # ---- 차례 ----

    @property
    def step(self):
        return self.steps[self.i]

    @property
    def name(self):
        return STEPS[self.step].name

    @property
    def left(self):
        """설명을 보여 주는 동안 시작까지 남은 시간(초)."""
        return max(self.INTRO - ((self._t or 0.0) - (self.since if self.since is not None else self._t or 0.0)), 0.0)

    @property
    def running(self):
        return self.state in ("intro", "rest", "go")

    def _spot(self):
        return self._dice.uniform((0.18, 0.34), (0.82, 0.84)) * self.size

    def _plan(self):
        """다음에 시킬 것. 원은 포인터에서 어느 정도 떨어진 곳에 둔다."""
        turn = 1 if self.n % 2 else -1
        if self.step == "scroll":
            self.want = np.array([0.0, turn])
        elif self.step == "zoom":
            self.want = np.array([-turn, 0.0])
        elif self.step == "drag":
            a = b = self._spot()
            while not 0.2 * self.size[0] < np.linalg.norm(a - b) < 0.45 * self.size[0]:
                b = self._spot()
            self.want = np.array([a, b])
        elif self.step in ("tap", "double", "right"):
            self.want = self._spot()
        else:
            self.want = np.array([0.5, 0.985]) * self.size

    @property
    def dot(self):
        """손만 움직이기에서 따라갈 원."""
        s = self._spent if self.state == "go" else 0.0
        return np.array([0.5 + 0.3 * np.sin(0.9 * s), 0.58 + 0.22 * np.sin(1.4 * s)]) * self.size

    @property
    def how(self):
        """지금 할 일."""
        s = STEPS[self.step].how
        return s + (" 벌리세요" if self.want[0] > 0 else " 모으세요") if self.step == "zoom" else s

    def buttons(self):
        """지금 화면에 보일 버튼."""
        if self.running:
            return [("check:skip", "다음 동작", 0), ("check:stop", "그만하기 (1초)", 1.0)]
        if self.state == "work":
            return []
        return ([("check:apply", f"{self.better}로 바꾸기", 0)] if self.better else []) + [("check:again", "다시 점검", 0), ("check:end", "닫기", 0)]

    def hint(self):
        """시작하기 전에 해야 할 것. 없으면 빈 글."""
        if self.state == "go":
            return "" if any(f.visible for f in self.fingers) else "손이 보이지 않습니다. 카메라 앞에 손을 들어 주세요"
        if self.state not in ("intro", "rest"):
            return ""
        many = 2 if self.step == "zoom" else 1
        if sum(f.visible and f.ready for f in self.fingers) < many:
            return "두 손을 세워 보여 주세요" if many == 2 else "손끝이 위로 가게 손을 세워 보여 주세요"
        return "손가락을 벌려 주세요" if self.state == "rest" and any(f.pinching or f.right for f in self.fingers if f.visible) else ""

    def point(self, hands, t):
        """카메라 화면 좌표로 옮긴 포인터. 버튼을 누르고 그리는 데 쓴다."""
        self._real = self.judge.point(hands, self.view, t)
        self.fingers = [replace(f, cursor=f.cursor * self.scale, hand=None) for f in self._real]
        return self.fingers

    def update(self, found, hands, t, busy=(), delay=None):
        """장면마다 point 다음에 부른다."""
        if not self.running:
            return
        dt, self._t = t - self._t if self._t is not None else 0.0, t
        self.since = t if self.since is None else self.since
        self.frames.append((t, found))
        if delay is not None:
            self.delays.append(delay)
        self.judge.feed(hands, self._real, t, busy)
        if self.state == "go":
            tr, limit = self.judge.trial, STEPS[self.step].limit
            self._spent += min(dt, 0.2) * any(h.visible for h in hands)         # 손을 내려놓고 쉬는 동안은 세지 않는다
            if tr.ok or self._spent > limit:
                self._finish(tr, t)
        elif self.hint():
            self.since = max(self.since, t - (0.0 if self.state == "intro" else self.REST - 0.3))
        elif t - self.since >= (self.INTRO if self.state == "intro" else self.REST) and not self.judge.pointer.down:
            self.state, self.since, self._spent = "go", t, 0.0
            self.judge.begin(Trial(self.step, self.want, t))

    def _finish(self, tr, t):
        tr.end, self.judge.trial = t, None
        self.trials.append(tr)
        why = f" ({tr.bad[-1]})" if tr.bad else ""
        self.last = "" if tr.step == "still" else "좋아요" if tr.first else ("다시 해서 됐어요" if tr.ok else "못 알아봤어요") + why
        self.n += 1
        self.state, self.since = "rest", t
        if self.n >= (1 if self.step == "still" else self.tries):
            self.skip(t)
        else:
            self._plan()

    def skip(self, t):
        """다음 동작으로 넘어간다. 하던 한 번은 버린다."""
        self.judge.trial = None
        if self.i + 1 >= len(self.steps):
            self.stop()
            return
        self.i, self.n, self.state, self.since = self.i + 1, 0, "intro", t
        self._plan()

    def stop(self):
        """여기까지의 결과를 낸다. 한 것이 없으면 바로 끝난다."""
        if not self.running:
            self.state = "closed"
            return
        self.judge.trial, self.state = None, "work" if self.trials else "closed"
        if self.trials:
            threading.Thread(target=self._sum, daemon=True).start()

    # ---- 결과 ----

    def _sum(self):
        try:
            self.tried = {k: score(again(self.frames, self.trials, self.view, self.size, k)) for k in TOUCH}
            self.rows, self.advice = table(self.trials), self._advise()
            self.file = self.save()
            print("\n".join(report(self.rows, self.tried, self.touch) + self.advice + [f"저장: {self.file}"]), flush=True)
        except Exception as e:          # 계산이 실패해도 화면은 끝낼 수 있어야 한다
            self.advice = [f"결과를 내지 못했습니다: {e}"]
            print(self.advice[0], flush=True)
        self.state = "done"

    def _advise(self):
        gaps = np.diff([t for t, _ in self.frames])
        fps = 1 / max(float(np.median(gaps)), 1e-3) if len(gaps) else 0.0
        self.fps, self.delay = fps, float(np.median(self.delays)) if self.delays else None
        self.pace = f"초당 {fps:.0f}장" + (f" · 처리 지연 {self.delay:.0f} ms" if self.delay is not None else "")
        pick = choose(self.tried, self.touch)
        still, many = any(x.step == "still" for x in self.trials), sum(x.step != "still" for x in self.trials)
        out = []
        if not still or many < 10:
            out.append("누르기 설정을 고르기에는 자료가 모자랍니다. 동작을 더 하면 알려 드립니다")
        elif pick != self.touch:
            self.better = pick
            (a, x), (b, y) = self.tried[self.touch], self.tried[pick]
            out.append(f"누르기를 '{pick}'로 바꾸면 한 번에 되는 것이 {a} → {b}번, 저절로 붙는 것이 {x} → {y}번이 됩니다(같은 손을 다시 계산한 값)")
        else:
            out.append(f"누르기는 지금 '{self.touch}' 그대로가 좋습니다")
        worst = Counter(b for x in self.trials for b in x.bad if b in TIPS).most_common(1)
        if worst and worst[0][1] >= 3:
            out.append(f"가장 많은 문제: {worst[0][0]} {worst[0][1]}번. {TIPS[worst[0][0]]}")
        if fps < 20:
            out.append(f"카메라 장면이 초당 {fps:.0f}장뿐이라 빠른 동작을 놓칠 수 있습니다")
        return out

    def save(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / time.strftime("%Y%m%d_%H%M%S.json.gz")
        t0 = self.frames[0][0]
        data = dict(version=1, touch=self.touch, view=list(self.view), size=list(self.size), fps=round(self.fps, 1), delay_ms=self.delay and round(self.delay, 1),
                    tried=self.tried, table=self.rows, advice=self.advice,
                    trials=[dict(step=x.step, want=np.round(x.want, 1).tolist(), start=round(x.start - t0, 4), end=round(x.end - t0, 4), ok=bool(x.ok), bad=x.bad, false=int(x.false))
                            for x in self.trials],
                    frames=pack(self.frames))
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        return path


def pack(frames):
    """장면들을 파일에 적을 꼴로. 시각은 첫 장면부터 잰다."""
    return [[round(t - frames[0][0], 4), [[d.side, round(float(d.score), 3), int(d.person), d.points.round(1).tolist(), d.world.round(4).tolist()] for d in found]]
            for t, found in frames]


def load(path):
    """저장한 점검 (내용, 장면들, 차례들)."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    frames = [(t, [Detection(side, s, np.array(p), np.array(w), who) for side, s, who, p, w in found]) for t, found in d["frames"]]
    return d, frames, [Trial(x["step"], np.array(x["want"]), x["start"], x["end"]) for x in d["trials"]]


def report(rows, tried, touch):
    """터미널에 보일 줄들."""
    out = ["모션 점검 결과"]
    for name, n, first, later, fail, took, why in rows:
        out.append(f"  {name}: 저절로 붙은 것 {fail}번" if not n else
                   f"  {name}: {n}번 중 한 번에 {first}, 다시 해서 {later}, 못함 {fail}" + (f", 걸린 시간 {took:.1f}초" if took else "") + (f" ({why})" if why else ""))
    return out + ["  누르기 설정마다 한 번에 된 것 / 저절로 붙은 것: " + ", ".join(f"{k}{'(지금)' if k == touch else ''} {a}/{b}" for k, (a, b) in tried.items())]


def main():
    if len(sys.argv) != 2:
        sys.exit("쓰는 법: .venv/bin/python -m handdesk.check checks/파일.json.gz")
    d, frames, trials = load(sys.argv[1])
    done = {k: again(frames, trials, d["view"], d["size"], k) for k in TOUCH}
    print("\n".join(report(table(done[d["touch"]]), {k: score(x) for k, x in done.items()}, d["touch"])))


if __name__ == "__main__":
    main()
