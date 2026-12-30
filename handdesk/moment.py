"""방금 이상했던 때를 남긴다. 지난 30초의 손 자리와 앱이 알아본 것만 남기고 영상은 남기지 않는다.

모션 점검과 같은 꼴이라 check.load로 읽어 같은 손을 다시 돌려 볼 수 있다. 무슨 일이 있었는지 보려면:
    .venv/bin/python -m handdesk.moment moments/파일.json.gz
"""
import gzip
import json
import sys
import time
from collections import deque

from . import __version__
from .check import pack
from .places import HOME

FOLDER = HOME / "moments"
WHAT = {1: "누름", 2: "가운데 누름", 3: "오른쪽 누름", 4: "휠 위", 5: "휠 아래", 6: "휠 왼쪽", 7: "휠 오른쪽"}


class Last:
    """지난 SPAN초."""

    SPAN = 30.0

    def __init__(self):
        self.rows, self.done, self.t = deque(), deque(maxlen=20000), 0.0

    def add(self, t, found, fingers, doing):
        """found: 떨림을 줄이기 전의 손, fingers: 포인터, doing: 하던 일."""
        self.t = t
        self.rows.append((t, found, [(f.id, f.cursor.copy(), f.pinching, f.drag, f.right, f.visible) for f in fingers], doing))
        while t - self.rows[0][0] > self.SPAN:
            self.rows.popleft()

    def did(self, *what):
        """마우스와 자판, 앱의 버튼으로 한 일. 휠을 돌리는 쪽에서도 부른다."""
        self.done.append((self.t, *what))

    def seen(self):
        """손이 한 번이라도 보였는지."""
        return any(found for _, found, *_ in self.rows)

    def copy(self):
        """지금까지의 것만 든 사본. 앱이 계속 더하는 동안 뒤에서 파일로 쓰려고 둔다."""
        out = Last()
        out.rows, out.done, out.t = self.rows.copy(), self.done.copy(), self.t
        return out

    def save(self, view, size, touch, folder=None):
        """파일 자리를 돌려준다. 남길 것이 없으면 None."""
        rows, done = list(self.rows), list(self.done)
        if not self.seen():
            return None
        folder, t0 = folder or FOLDER, rows[0][0]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / time.strftime("%Y%m%d_%H%M%S.json.gz")
        data = dict(version=1, app=__version__, touch=touch, view=list(view), size=list(size), trials=[],
                    did=[[round(t - t0, 3), *what] for t, *what in done if t >= t0],
                    hands=[[round(t - t0, 3), doing, [[i, *at.round(1).tolist(), *(int(bool(x)) for x in on)] for i, at, *on in hands]] for t, _, hands, doing in rows],
                    frames=pack([(t, found) for t, found, *_ in rows]))
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        return path


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def story(data):
    """무슨 일이 있었는지 [(끝나기 몇 초 전, 말)]. 휠은 이어진 것끼리 묶는다."""
    end, out, was = data["hands"][-1][0], [], {}
    for t, doing, hands in data["hands"]:
        for i, x, y, *on, seen in hands:
            now = next((name for flag, name in zip(on, ("검지 붙임", "중지 붙임", "새끼 붙임")) if flag), "") if seen else was.get(i, "")
            if now != was.get(i, ""):
                out.append((t, f"손 {i} {now or was[i] + ' 뗌'} ({x:.0f}, {y:.0f}) · {doing}"))
            was[i] = now
    for t, kind, *v in data["did"]:
        if kind == "button":
            down, which = v
            if which >= 4 and not down:
                continue
            words = WHAT[which] if down else WHAT[which].replace("누름", "놓음")
            if which >= 4 and out and out[-1][1].startswith(words) and t - out[-1][0] < 0.3:
                out[-1] = (t, f"{words} {int(out[-1][1].rsplit(' ', 1)[1]) + 1}")
                continue
            out.append((t, words + " 1" * (which >= 4)))
        else:
            out.append((t, f"{'자판' if kind == 'key' else '버튼'} {'+'.join(map(str, v))}"))
    return [(round(t - end, 2), s) for t, s in sorted(out, key=lambda x: x[0])]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    d = read(sys.argv[1])
    print(f"{len(d['frames'])}장면, 누르기 설정 {d['touch']}, 화면 {d['size']}")
    print("\n".join(f"{t:7.2f}초  {s}" for t, s in story(d)))
