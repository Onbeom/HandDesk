"""이상했던 때를 알리는 글."""
import json
import re

import numpy as np

from handdesk import report
from handdesk.moment import Last
from test_moment import finger, hand


def saved(tmp_path):
    last = Last()
    for i in range(300):
        on = 100 <= i < 160 or i == 200
        last.add(i / 30, [] if 250 <= i < 260 else [hand(i / 10)], [finger(i, pinching=on)], "바탕화면")
        if i in (100, 160):
            last.did("button", i == 100, 1)
    return last.save((1280, 720), (1920, 1080), "보통", tmp_path)


def test_words_are_counted_and_hold_nothing_personal(tmp_path):
    path = saved(tmp_path)
    title, text = report.words(report.read(path), {"운영체제": report.system(), "카메라": "C920 1920x1080"})
    assert title == "[이상 동작] 바탕화면"
    for s in ("1초에 30장면", "손이 보인 장면 96%", "놓친 것 1번", "왼쪽 누름 1번", "짧게 붙은 것 1번", "카메라: C920", "검지 붙임"):
        assert s in text, s
    assert "/home" not in text and str(tmp_path) not in text and len(text) < 20000


def test_page_waits_for_consent_and_opens_the_private_form(tmp_path):
    path = saved(tmp_path)
    picture = tmp_path / "x.png"
    picture.write_bytes(b"")
    text = report.make(path, {"카메라": "</script><b>"}, picture).read_text(encoding="utf-8")
    data = json.loads(re.search(r"const D=(\{.*?\}),\$=", text).group(1))
    assert data["where"].endswith("/security/advisories/new") and "</script><b>" in data["text"]
    assert text.count("</script>") == 1 and 'id="go" disabled' in text        # 넣은 글이 화면을 깨지 못하고, 동의하기 전에는 누를 수 없다
    assert path.name in text and "x.png" in text and "__" not in re.sub(r"const D=.*", "", text)
    assert "x.png" not in report.make(path, {}).read_text(encoding="utf-8")
