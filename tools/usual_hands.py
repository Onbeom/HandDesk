"""녹화들에서 평소 손 움직임을 모아 handdesk/usual_hands.npz를 만든다. 관절 자리만 담고 영상은 담지 않는다.

실행: .venv/bin/python tools/usual_hands.py [녹화 폴더 ...]   (비우면 recordings/ 전체)
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from handdesk.signs import USUAL, feature        # noqa: E402

EVERY = 0.08            # 이 간격으로 솎는다(초)


def main(folders):
    out, last, base = dict(t=[], who=[], shape=[], turn=[]), {}, 0
    for n, d in enumerate(folders):
        for line in open(d / "motion.jsonl", encoding="utf-8"):
            row = json.loads(line)
            for h in row["hands"]:
                who = 1000 * n + h["id"]
                if row["t"] - last.get(who, -1e9) < EVERY:
                    continue
                last[who] = row["t"]
                shape, turn = feature(np.array(h["world"]), h["side"])
                for k, v in zip(out, (row["t"], who, shape, turn)):
                    out[k].append(v)
    np.savez_compressed(USUAL, t=np.array(out["t"], np.float32), who=np.array(out["who"], np.int32),
                        shape=np.array(out["shape"], np.float16), turn=np.array(out["turn"], np.float16))
    print(f"{USUAL}: 손 모양 {len(out['t'])}개, {USUAL.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main([Path(a) for a in sys.argv[1:]] or sorted(d for d in (ROOT / "recordings").iterdir() if (d / "motion.jsonl").exists()))
