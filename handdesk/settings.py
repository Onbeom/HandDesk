"""껐다 켜도 남는 설정(버튼 자리와 크기, 고른 얼굴과 몸). settings.json에 둔다."""
import json

from .places import HOME

# 얼굴 변환과 몸 변환. 실험해 보니 오려 붙인 듯 부자연스러워 꺼 두었다(2026-12-29). 끄면 버튼, 키, 옵션이 사라지고 모델도 열지 않는다.
LOOKS = False
# 내 몸에 캐릭터 씌우기. 카메라에 가까이 오면 모습이 깨져 꺼 두었다(2026-12-30, 사용자). 끄면 버튼, 키, 옵션, 손동작이 사라진다.
DOLL = False

FILE = HOME / "settings.json"


def load(path=None):
    try:
        data = json.loads((path or FILE).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save(path=None, **changes):
    """바뀐 것만 고쳐 저장한다. 저장하지 못해도 앱은 계속 돈다."""
    data = load(path) | changes
    try:
        (path or FILE).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as e:
        print(f"설정을 저장하지 못했습니다: {e}", flush=True)
