"""앱 전체를 창 없이 돌린다. 카메라와 추적기 대신 정해 둔 손을 넣고, 버튼은 자판과 같은 길로 누른다."""
import base64
import threading
import time

import cv2
import numpy as np
import pytest

from handdesk import app, settings, signs
from handdesk.mesh import cube
from handdesk.tracker import Detection

from test_report import opened
from test_signs import FIST, UP, V, shape

W, H, FPS = 640, 360, 25


def seen(world, at, near=None):
    """세계 좌표의 손 모양을 화면의 at 자리에 놓은 검출. near: 엄지 끝을 검지 끝에서 이만큼 떨어뜨린다(손바닥이 1)."""
    p = world.copy()
    if near is not None:
        p[4] = p[8] + (near, 0, 0)
    p = p @ UP
    pix = p * 60
    pix[:, :2] += np.array(at, float) - pix[[5, 9], :2].mean(0)
    return Detection("Right", 0.95, pix, p * 0.09)


class Tracker:
    """추적기 자리에 넣는 것. script(장면 번호) → 손들"""

    def __init__(self, script):
        from handdesk.choose import Choice
        self.script, self.n, self.use_body, self.people, self.choice = script, 0, True, 4, Choice(4)

    def __call__(self, frame, t):
        self.n += 1
        return self.script(self.n - 1), []

    def close(self):
        pass


@pytest.fixture
def run(tmp_path, monkeypatch):
    film = str(tmp_path / "in.mp4")
    out = cv2.VideoWriter(film, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(400):
        out.write(np.full((H, W, 3), min(60 + i // 2, 250), np.uint8))        # 조금씩 밝아진다. 화면이 멈췄는지 알 수 있게
    out.release()
    monkeypatch.setattr(settings, "FILE", tmp_path / "settings.json")
    monkeypatch.setattr(signs, "FILE", tmp_path / "signs.json")
    monkeypatch.setattr(signs, "usual", lambda: [])
    monkeypatch.setattr(app, "SHOTS", tmp_path / "screenshots")
    monkeypatch.setattr(app, "tell", lambda *a: pytest.fail("창 없이 돌릴 때는 컴퓨터 알림을 띄우지 않는다"))

    def go(script, presses, frames, given=None):
        """presses: {장면 번호: 누를 버튼}. 그 장면에 보이는 버튼만 눌린다."""
        monkeypatch.setattr(app, "PeopleAndHands", lambda *a, **k: Tracker(script))
        update, n, shown = app.Panel.update, [0], []

        def pressed(self, hands, t):
            clicked, busy = update(self, hands, t)
            name = presses.get(n[0])
            n[0] += 1
            shown.append([b.key for b in self.buttons])
            if name:
                assert name in shown[-1], (name, shown[-1])
                clicked = clicked + [name]
            return clicked, busy

        monkeypatch.setattr(app.Panel, "update", pressed)
        app.main([*(["--input", film] if given is None else given), "--headless", "--render", str(tmp_path / "out.mp4"), "--max-frames", str(frames)])
        for th in threading.enumerate():
            if th.name == "moment":
                th.join(20)
        film_out, views = cv2.VideoCapture(str(tmp_path / "out.mp4")), []
        while (got := film_out.read())[0]:
            views.append(got[1])
        return views, shown
    return go


def red(view):
    """그린 자리의 붉은 화소. 위쪽의 "색" 버튼은 빼고 센다."""
    v = view[100:].astype(int)
    return int(((v[..., 2] > 180) & (v[..., 1] < 90) & (v[..., 0] < 90)).sum())


def test_pen_freezes_the_screen_and_saves_the_picked_range(run, tmp_path):
    def script(n):
        x = 200 + 6 * min(max(n - 20, 0), 40)
        down = 20 <= n < 60
        if n >= 80:                                                 # 범위 고르기: 가운데에서 오른쪽 아래로 끈다
            x, down = 200 + 6 * min(max(n - 85, 0), 40), 85 <= n < 128
        y = 200 + (3 * min(max(n - 85, 0), 40) if n >= 80 else 0)
        return [seen(shape(index=0.35), (x, y), 0.05 if down else 0.9)]        # 검지를 굽혀 엄지에 붙인다
    views, shown = run(script, {2: "fold", 5: "pen", 70: "pen:shot", 140: "crop:save", 150: "pen", 155: "fold", 160: "pen", 170: "pen:undo"}, 180)
    assert "pen:undo" in shown[10] and "record" not in shown[10]
    assert red(views[15]) < 30 and red(views[66]) > 400             # 그렸다
    corner = [int(views[i][300, 20].mean()) for i in (10, 66, 158)]
    assert abs(corner[0] - corner[1]) <= 1 and corner[2] > corner[1] + 8    # 그리는 동안 뒤의 화면은 멈춰 있고, 놓으면 다시 움직인다
    assert "crop:save" in shown[80] and views[78][300, 20].mean() > 40
    assert "pen:shot" in shown[145]                                 # 저장하면 그리기로 돌아온다
    saved = list((tmp_path / "screenshots").glob("*.png"))
    assert len(saved) == 1
    green = [int(((v[..., 1] > 170) & (v[..., 2] < 150))[int(H * .27):int(H * .45)].sum()) for v in (views[138], views[143])]
    assert green[1] > green[0] + 300                                # 저장한 곳을 알리는 상자
    got = cv2.imread(str(saved[0]))
    assert 150 < got.shape[1] < 330 and 60 < got.shape[0] < 200     # 고른 범위만
    assert abs(int(got[-5, -5].mean()) - corner[0]) <= 6            # 배경은 어둡게 하지 않은 그대로
    assert red(views[158]) < 30 and red(views[166]) < 30 and red(views[177]) > 400      # 새로 들면 깨끗하고, 되돌리면 앞 그림이 나온다
    assert settings.load()["pen"][3] == "보통"


def test_screenshot_without_the_pen_goes_straight_to_the_range(run):
    def press(n):
        return [seen(V, (320, 250))] if n > 10 else []
    from test_signs import teach
    s = signs.Signs()
    s.all = [teach(V, "스크린샷").sign]
    s.all[0].do = "app:pen:shot"
    s.save()
    views, shown = run(press, {}, 60)
    assert "crop:save" in shown[55]


def test_register_a_sign_then_use_it(run, tmp_path):
    def script(n):
        if n < 220:                                                 # 등록: 3초 준비, 브이, 주먹, 브이
            shape = V if n < 160 or n > 172 else FIST
        else:
            shape = V if n > 240 else FIST
        return [seen(shape, (320, 250))]
    views, shown = run(script, {2: "fold", 5: "set", 8: "set:2", 11: "sign:0", 14: "signkind:0", 17: "signdo:0", 215: "lesson:end"}, 290)
    made = signs.Signs(tmp_path / "signs.json").all
    assert [(s.name, s.do) for s in made] == [("펜", "app:pen")]
    assert "lesson:end" in shown[30] and "pen:undo" not in shown[235]
    assert "pen:undo" in shown[285]                                 # 등록한 손동작으로 펜을 들었다


def test_sign_can_be_deleted(run, tmp_path):
    from test_signs import teach
    s = signs.Signs(tmp_path / "signs.json")
    s.all = [teach(V).sign]
    s.save()
    run(lambda n: [], {2: "fold", 5: "set", 8: "set:2", 11: "sign:1", 14: "signedit:1"}, 20)
    assert signs.Signs(tmp_path / "signs.json").all == []


@pytest.mark.parametrize("holding", [True, False], ids=["집은 채", "벌린 채"])
@pytest.mark.parametrize("presses", [{17: "pen", 40: "pen"},
                                     {9: "set", 13: "set:0", 17: "checkset:0", 40: "check:stop"},
                                     {5: "set", 8: "set:2", 11: "sign:0", 14: "signkind:0", 17: "signdo:0", 40: "lesson:end"}],
                         ids=["펜", "점검", "손동작 등록"])
def test_objects_are_left_alone_across_other_modes(run, monkeypatch, presses, holding):
    """물체를 집은 채(또는 손을 벌린 채) 다른 일을 시작해도 지워지지 않고, 끝내느라 붙인 손이 물체를 집지도 않는다."""
    made, held = [], []

    class Scene(app.Scene):
        def __init__(self, *size):
            super().__init__(*size)
            made.append(self)
            self.add("큐브", cube())
            self.items = self.items[-1:]
            self.items[0].center, self.items[0].size = np.array([W / 2, H / 2]), np.array([W, H], float)
            self.trash = 0, 0, W, H             # 어디에 놓아도 치우는 자리

        def update(self, hands, busy=()):
            super().update(hands, busy)
            held.append((len(made[0].items), len(self.grabs)))

    monkeypatch.setattr(app, "Scene", Scene)
    pinched = lambda n: holding and 10 <= n < 22 or 40 <= n < 50        # 끝내는 순간 다시 붙인다
    run(lambda n: [seen(shape(index=0.35), (320, 250), 0.05 if pinched(n) else 0.9)], {2: "fold", **presses}, 60)
    assert held[16] == (1, holding)                          # 시작하기 전
    assert held[-9:] == [(1, 0)] * 9                         # 끝난 뒤: 물체는 그대로 있고 아무도 집지 않았다


def test_odd_moment_is_kept_without_pictures(run, tmp_path, monkeypatch):
    from handdesk import check, moment
    monkeypatch.setattr(moment, "FOLDER", tmp_path / "moments")
    run(lambda n: [seen(shape(index=0.35), (200 + n, 200), 0.05 if 20 <= n < 40 else 0.9)], {2: "fold", 50: "odd"}, 70)
    [path] = (tmp_path / "moments").iterdir()
    d, frames, _ = check.load(path)
    assert len(frames) == 51 and frames[25][1][0].points.shape == (21, 3)
    told = [s for _, s in moment.story(d)]
    assert told[-1] == "버튼 odd" and any("검지 붙임" in s and "카메라 창" in s for s in told)


def test_odd_moment_can_be_told_and_the_screen_is_never_saved(run, tmp_path, monkeypatch):
    from handdesk import moment
    pages = []
    monkeypatch.setattr(moment, "FOLDER", tmp_path / "moments")
    monkeypatch.setattr(app, "show", lambda p: pytest.fail("창 없이 돌릴 때는 브라우저를 띄우지 않는다"))
    monkeypatch.setattr(app.report, "serve", lambda page: pages.append(page) or "http://127.0.0.1/")
    hands = lambda n: [seen(shape(index=0.35), (200 + n, 200), 0.05 if 20 <= n < 40 else 0.9)]
    _, shown = run(hands, {2: "fold", 50: "odd", 55: "odd:1"}, 60)
    assert "odd:0" in shown[52] and "odd:0" not in shown[58] and not pages                           # 남기기만
    for p in (tmp_path / "moments").iterdir():
        p.unlink()
    run(hands, {2: "fold", 50: "odd", 55: "odd:0"}, 60)
    assert [p.name.split(".", 1)[1] for p in (tmp_path / "moments").iterdir()] == ["json.gz"]         # 화면도 알리는 글도 파일로 남지 않는다
    [page] = pages
    data = opened(page)
    assert "검지 붙임" in data["text"] and "카메라: 파일 640x360" in data["text"] and str(tmp_path) not in data["text"]
    assert cv2.imdecode(np.frombuffer(base64.b64decode(data["picture"]), np.uint8), cv2.IMREAD_COLOR).shape == (H, W, 3)


def test_holding_the_key_keeps_one_moment_and_never_stops_the_app(run, tmp_path, monkeypatch):
    from handdesk import moment
    monkeypatch.setattr(moment, "FOLDER", tmp_path / "moments")
    save, together, most, at = moment.Last.save, [0], [0], []

    def slow(self, *a):
        together[0] += 1
        most[0] = max(most[0], together[0])
        time.sleep(0.8)
        try:
            return save(self, *a)
        finally:
            together[0] -= 1
    monkeypatch.setattr(moment.Last, "save", slow)

    def hands(n):
        at.append(time.perf_counter())
        return [seen(shape(index=0.35), (200 + n, 200), 0.9)]
    _, shown = run(hands, {2: "fold"} | dict.fromkeys(range(50, 75), "odd"), 90)
    assert most[0] == 1 and len(list((tmp_path / "moments").iterdir())) == 1 and "odd:0" in shown[80]
    assert np.diff(at[45:]).max() < 0.6                         # 뒤에서 쓰는 동안에도 앱은 계속 돈다


def test_camera_can_be_changed_while_running(run, tmp_path, monkeypatch):
    closed = []

    class Cam:
        live, fps = True, 30

        def __init__(self, name, size, light):
            self.name, self.img, self.t = name, np.full((size[1], size[0], 3), light, np.uint8), 0.0

        def read(self):
            import time
            time.sleep(0.005)
            return self.img.copy(), time.monotonic()

        def close(self):
            closed.append(self.name)
    have = {"RealSense": Cam("RealSense", (W, H), 60), "C920": Cam("C920", (320, 240), 200)}

    def turn_on(name, number):
        if name == "고장":
            raise RuntimeError("다른 프로그램이 쓰고 있습니다")
        return have[name]
    monkeypatch.setattr(app.cameras, "start", lambda want: ("RealSense", have["RealSense"]))
    monkeypatch.setattr(app.cameras, "turn_on", turn_on)
    monkeypatch.setattr(app.cameras, "connected", lambda using=None: {"RealSense": None, "C920": 2, "고장": 4})
    views, shown = run(lambda n: [], {2: "fold", 5: "set", 8: "set:3", 12: "cam:2", 30: "set", 33: "set:3", 36: "cam:3"}, 50, [])
    assert "cam:3" in shown[10] and closed == ["RealSense", "C920"] and settings.load()["camera"] == "C920"      # 뒤의 것은 앱을 끝낼 때
    left, middle = (300, 30), (300, W // 2)
    assert views[10][middle].mean() < 90 and views[25][middle].mean() > 100 and views[25][left].mean() < 40       # 크기가 다른 카메라는 비율대로 가운데에
    assert views[45][middle].mean() > 100                       # 열리지 않으면 쓰던 카메라를 그대로 쓴다
