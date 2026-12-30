"""이상했던 때를 알리는 글."""
import base64
import json
import re
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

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


def opened(page):
    """화면에 넣은 자료."""
    return json.loads(re.search(r"const D=(\{.*?\}),\$=", page).group(1))


def test_page_waits_for_consent_and_opens_the_private_form(tmp_path):
    path = saved(tmp_path)
    page = report.make(path, {"카메라": "</script><b>"})
    data = opened(page)
    assert data["where"].endswith("/security/advisories/new") and "</script><b>" in data["text"]
    assert page.count("</script>") == 1 and 'id="go" disabled' in page        # 넣은 글이 화면을 깨지 못하고, 동의하기 전에는 누를 수 없다
    assert path.name in page and "__" not in re.sub(r"const D=.*", "", page) and "picture" not in data


def test_picture_is_shown_but_never_written(tmp_path):
    path = saved(tmp_path)
    shot = np.zeros((1440, 2560, 3), np.uint8)
    shot[:, 1280:] = 40, 200, 90
    page = report.make(path, {}, shot)
    img = cv2.imdecode(np.frombuffer(base64.b64decode(opened(page)["picture"]), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (1080, 1920, 3) and img[500, 1500].tolist() == [40, 200, 90]
    assert 'id="with">' in page and "저장하지 않았습니다" in page             # 넣겠다는 표시는 꺼진 채로 시작한다
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_page_opens_only_here_with_its_own_address():
    url = report.serve("<p>안녕</p>")
    assert url.startswith("http://127.0.0.1:")
    with urllib.request.urlopen(url, timeout=5) as r:
        mine = r.headers["Set-Cookie"].split(";")[0]
        assert "HttpOnly" in r.headers["Set-Cookie"] and r.read().decode() == "<p>안녕</p>" and r.headers["Cache-Control"] == "no-store" and "default-src 'none'" in r.headers["Content-Security-Policy"]
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Cookie": "a=b; " + mine}), timeout=5) as r:
        assert r.read().decode() == "<p>안녕</p>"                  # 연 브라우저에서 다시 읽는 것은 된다
    base = url.rsplit("/", 1)[0]
    for ask in (base + "/", url + "x", url, urllib.request.Request(url, headers={"Host": "example.com", "Cookie": mine}), urllib.request.Request(url, headers={"Cookie": mine + "x"})):
        with pytest.raises(urllib.error.HTTPError, match="404"):
            urllib.request.urlopen(ask, timeout=5)
    fresh = report.serve("x")                               # 주소가 틀린 물음은 처음 여는 것을 빼앗지 못한다
    with pytest.raises(urllib.error.HTTPError, match="404"):
        urllib.request.urlopen(fresh + "x", timeout=5)
    assert urllib.request.urlopen(fresh, timeout=5).status == 200
    short = report.serve("x", seconds=0.2)
    time.sleep(1.2)
    with pytest.raises(OSError):
        urllib.request.urlopen(short, timeout=5)
