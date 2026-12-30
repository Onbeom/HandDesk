"""웨어러블 없는 손 추적 화면 조작. 실행: ./run.sh"""
import argparse
import copy
import os
import queue
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from . import __version__, cameras, gpu, report, settings
from .check import SETS, MotionCheck
from .people import BodyTracks, PeopleAndHands
from .export import export
from .keep import Keep
from .hud import _hands, card, draw, draw_check, draw_lesson, draw_pen, draw_scan, stamp
from .mesh import available, cube, load_obj
from .moment import Last
from .notice import short, tell
from .panel import Panel
from .pen import MOUSE, RED, SIZES, Pen
from .places import HOME, WIN, read_image, show, write_image
from .recorder import Recorder
from .robot_view import RobotStage
from .scan import ScanSession
from .scene import Scene
from .signs import APP, KEYS, Lesson, Recent, Signs, launch, programs, usual
from .source import VideoFile, Webcam
from .realsense import RealSense
from .stage import Placer, Stage, monitors
from .tracker import TOUCH, HandTracks

if settings.DOLL:
    from .avatar import Avatar, characters
if settings.LOOKS:
    from . import costume, face, head
    from .puppet import mark as mark_face

if WIN:
    from .win import quitting
else:
    quitting = None             # 끄라는 신호(SIGTERM)를 바로 받는다
WINDOW = "HandDesk"
SHOTS = HOME / "screenshots"
PEN = "화면을 멈췄습니다. 붙이고 움직이기: 그리기 · 그린 뒤 붙인 채 멈추기: 반듯하게 · 엄지+새끼로 문지르기: 지우기 · 끝내기: 빨간 \"펜 종료\" 버튼이나 Esc"
CROP = "저장할 범위를 고르세요. 모서리나 변을 집어 끌기 · 안쪽을 끌면 옮기기 · 바깥에서 끌면 새로 고르기"
GESTURES = "톡 붙이기: 누르기 · 붙이고 밀기: 스크롤 · 엄지+중지: 끌기 · 엄지+새끼: 오른쪽 · 두 손 붙이고 벌리기: 확대"
VIEW_WIDTH = 1280   # 화면과 조작 좌표의 최대 폭. 추적은 원본 해상도로 한다.


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--camera", type=int, metavar="번호", help="카메라를 번호로 고르기. 비우면 설정에서 고른 것, 없으면 꽂혀 있는 것")
    p.add_argument("--realsense", action="store_true", help="RealSense 깊이 카메라만 사용")
    p.add_argument("--input", help="웹캠 대신 쓸 동영상 파일이나 녹화 폴더")
    p.add_argument("--no-mirror", action="store_true", help="좌우를 뒤집지 않음")
    p.add_argument("--hands-only", action="store_true", help="전신 추적 없이 시작")
    p.add_argument("--fast", action="store_true", help="가벼운 모델 사용")
    p.add_argument("--record", action="store_true", help="시작하자마자 녹화")
    p.add_argument("--out", default=str(HOME / "recordings"), help="녹화 폴더 위치")
    p.add_argument("--headless", action="store_true", help="창 없이 처리(--input과 함께)")
    p.add_argument("--render", help="화면 효과를 입힌 영상을 저장할 파일")
    p.add_argument("--people", type=int, default=4, help="동시에 추적할 최대 사람 수")
    p.add_argument("--only", type=int, help="처음부터 이 인원만 추적. 비우면 모두")
    p.add_argument("--stage", action="store_true", help="실시간 3D 창을 켠 채 시작")
    p.add_argument("--robot", action="store_true", help="움직임을 따라 하는 가상 로봇 창을 켠 채 시작")
    p.add_argument("--robot-speed", type=float, default=4.0, help="로봇 관절의 최대 속도(초당 라디안)")
    p.add_argument("--robot-send", nargs="?", const="127.0.0.1", metavar="주소[:포트]",
                   help="관절 목표를 로봇 쪽 프로그램(./robot.sh)으로 보낸다. 주소를 비우면 이 PC")
    p.add_argument("--desktop", action="store_true", help="카메라 창 없이 바탕화면 조작으로 시작")
    if settings.DOLL:
        p.add_argument("--character", action="store_true", help="캐릭터를 씌운 채 시작")
    p.add_argument("--check", action="store_true", help="모션 점검(모든 동작)으로 시작")
    p.set_defaults(face=None, suit=None, mark=None, character=False)
    if settings.LOOKS:
        looks(p)
    p.add_argument("--max-frames", type=int, default=0)
    return p.parse_args(argv)


def looks(p):
    p.add_argument("--face", metavar="사진", help="얼굴 변환을 켠 채 시작할 얼굴 사진(또는 한 사람의 사진을 모은 폴더)")
    p.add_argument("--suit", metavar="사진", help="몸 변환을 켠 채 시작할 몸 사진")
    p.add_argument("--mark", metavar="사진", help="몸 사진의 머리가 표정을 따라 하도록 눈과 입의 자리를 찍고 끝낸다")


class Off:
    """얼굴 변환, 몸 변환, 캐릭터를 꺼 두었을 때 그 자리에 두는 빈 것. 아무 일도 하지 않는다."""

    on = wide = masked = False
    state = hint = ""

    def submit(self, *_):
        return None

    def close(self):
        pass


def main(argv=None):
    a = parse(argv)
    if a.mark:
        path = next((f for f in costume.photos() if f.stem == a.mark), Path(a.mark))
        if not path.exists():
            sys.exit(f"{a.mark}: 사진이 없습니다")
        sys.exit("눈과 입의 자리를 적었습니다" if mark_face(path) else "그만두었습니다")
    try:
        lens, src = "", None                # lens: 쓰고 있는 카메라의 이름
        if a.input:
            src = VideoFile(a.input)
        elif a.realsense:
            lens, src = cameras.DEPTH, RealSense()
        elif a.camera is not None:
            lens, src = f"카메라 {a.camera}", Webcam(a.camera)
        else:
            lens, src = cameras.start(settings.load().get("camera", cameras.AUTO))
            print(f"카메라: {lens}", flush=True)
    except (RuntimeError, OSError) as e:
        sys.exit(str(e))
    mirror = not a.no_mirror
    detect = PeopleAndHands(0 if a.fast else 1, mirror, body=not a.hands_only, people=max(a.people, 1),
                             limit=max(a.only, 1) if a.only else None)
    tracks, body_track, scene, panel, rec, render = HandTracks(), BodyTracks(), None, None, None, None
    show_help, n, seen, bodies = True, 0, 0, 0
    stamps, costs = deque(maxlen=60), deque(maxlen=3000)
    want_record, running = a.record, True
    stage, placer = Stage(mirror) if a.stage and not a.headless else None, None
    robot = RobotStage(a.robot_speed, a.robot_send) if (a.robot or a.robot_send) and not a.headless and RobotStage.ready() else None
    note = {"text": "", "until": 0.0}
    box, saved = {"words": None, "until": 0.0}, []      # 저장한 곳을 알리는 상자, 컴퓨터 알림으로 아직 알리지 않은 파일

    choices, loaded, scan, people, taps, was = [], queue.Queue(), None, [], [], {}
    keepers, swap, suit = settings.load(), Off(), Off()
    if settings.LOOKS:
        swap, suit = face.Face(), costume.Costume()
        swap.own_mouth, suit.head = bool(keepers.get("own_mouth")), bool(keepers.get("suit_head"))
        swap.whole = bool(keepers.get("whole", True)) and head.ready()
    tracks.touch = keepers.get("touch") if keepers.get("touch") in TOUCH else tracks.touch
    desk, faces, wears, screen = None, [], [], None        # screen: 작은 화면(바탕화면에 띄우는 카메라 모습)
    choice, keep = detect.choice, Keep()
    doll = Avatar() if settings.DOLL else Off()
    recent, last, odd, odd_pressed = Recent(), Last(), {}, [-9.0]       # odd: 이상했다고 남긴 파일(path)과 그때의 화면(picture), odd_pressed: X를 누른 때
    eyes, first, scene_shown = [], None, None       # 카메라 메뉴의 이름들, 처음 카메라의 영상 크기, 마지막에 보인 화면
    leaving = quitting() if quitting and not a.headless else lambda: False
    signs, lesson, picks = Signs(), None, []       # 등록한 손동작, 등록하는 중, 고르는 메뉴의 (이름, 할 일)
    pens, pen, shoot = {}, None, False  # 카메라 창과 바탕화면의 그림, 지금 쓰는 펜, 화면을 멈추자마자 찍을지
    mouse = [0, 0, False]               # 카메라 창에서 진짜 마우스의 자리와 누르고 있는지. 펜으로 그리거나 범위를 고를 때 쓴다
    check, back = None, False           # 모션 점검, 점검이 끝나면 바탕화면으로 돌아갈지

    def load(title, path):
        """큰 파일을 읽는 동안 화면이 멈추지 않게 따로 읽는다."""
        try:
            loaded.put((title, load_obj(path) if path else cube()))
        except Exception as e:
            note.update(text=f"물체를 불러오지 못했습니다: {e}", until=time.monotonic() + 6)

    def robot_off(why):
        """로봇이 멈춘 이유를 화면과 터미널에 남긴다."""
        nonlocal robot
        robot.close()
        robot = None
        print(f"{time.strftime('%H:%M:%S')} 로봇 끔({why})", flush=True)
        note.update(text=f"로봇을 껐습니다({why}). G 키나 로봇 버튼으로 다시 켭니다", until=time.monotonic() + 8)

    def say(words, seconds=6):
        note.update(text=words, until=time.monotonic() + seconds)

    def open_window():
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, 1280, 720)
        cv2.setMouseCallback(WINDOW, on_mouse)
        note["tag"] = 3                     # 창이 뜬 뒤 이만큼의 장면 안에 이름표를 붙인다

    def on_mouse(event, x, y, *_):
        mouse[:] = x, y, event == cv2.EVENT_LBUTTONDOWN or mouse[2] and event != cv2.EVENT_LBUTTONUP
        if event == cv2.EVENT_LBUTTONDOWN:
            taps.append((x, y))

    def go(outside):
        """카메라 창과 바탕화면을 오간다. 물체와 켜 둔 기능은 그대로 따라온다."""
        nonlocal desk, screen
        if outside == (desk is not None) or a.headless:
            return
        settings.save(**{"desk" if desk else "window": panel.place})
        hold_pen(False)
        if outside:
            from .desktop import Desk
            try:
                desk = Desk()
            except RuntimeError as e:
                say(str(e), 10)
                return
            desk.mouse.log = desk.wheel.mouse.log = last.did
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            panel.resize(*desk.size, settings.load().get("desk", {"x": 0.004, "y": 0.04, "scale": 0.7}))
            scene.resize(*desk.size, widgets=False)
            print("바탕화면 조작 시작", flush=True)
            say(GESTURES, 12)
        else:
            show_screen(False)
            desk.close()
            desk = None
            panel.resize(w, h, settings.load().get("window"))
            scene.resize(w, h)
            open_window()
        panel.toggle() if not panel.folded else panel.close_menu()

    def show_screen(on):
        """바탕화면에 띄우는 작은 카메라 화면."""
        nonlocal screen
        if screen is not None:
            scene.items = [i for i in scene.items if i is not screen]
            screen = None
        if on and desk:
            scene.add("작은 화면", np.zeros((h, w, 3), np.uint8))
            screen = scene.items[-1]
            screen.center = np.array([scene.w - 0.62 * screen.size[0], scene.h - 0.75 * screen.size[1]])

    def wear_face(path):
        swap.choose(path)
        settings.save(face=str(path))
        if desk and screen is None:
            show_screen(True)

    def wear_suit(path):
        suit.choose(path)
        detect.use_body = True              # 몸의 자세를 알아야 그릴 수 있다
        settings.save(suit=str(path))
        if desk and screen is None:
            show_screen(True)

    def face_menu():
        nonlocal faces
        faces = face.photos()
        panel.open_menu([f.stem for f in faces] + [f"머리: {'사진' if swap.whole else '내 것'}", f"내 입 {'켜짐' if swap.own_mouth else '꺼짐'}", "사진 폴더"], prefix="face")

    def suit_menu(page=0):
        nonlocal wears
        wears = costume.photos()
        panel.open_menu([f.stem for f in wears] + [f"머리: {'그림' if suit.head else '내 것'}", "사진 폴더"], page, "suit")

    def set_menu():
        panel.open_menu(["모션 점검", f"누르기 {tracks.touch}", f"손동작 {len(signs.all)}개" if signs.all else "손동작"] + ["카메라"] * bool(src.live), prefix="set")

    def sign_menu(name):
        """나만의 손동작 메뉴: 새로 만들기(종류 → 할 일 → 손 모양 보이기), 등록한 것을 골라 다시 등록하거나 지우기."""
        nonlocal picks
        key, i = name.split(":")[0], int(name.split(":")[1])
        if key == "set":
            panel.open_menu(["새 손동작"] + [s.name for s in signs.all], prefix="sign")
        elif key == "sign" and i == 0:
            panel.open_menu(["앱 기능", "단축키", "프로그램"], prefix="signkind")
        elif key == "sign":
            one = signs.all[i - 1]
            picks = [(one.name, one.do)]
            panel.open_menu(["다시 등록", "지우기"], prefix="signedit")
            say(f"손동작 '{one.name}'")
        elif key == "signedit" and i == 0:
            panel.close_menu()
            start_lesson(*picks[0])
        elif key == "signedit":
            signs.all = [s for s in signs.all if s.name != picks[0][0]]
            signs.save()
            say(f"손동작 '{picks[0][0]}'을 지웠습니다")
            sign_menu("set:2")
        elif key == "signkind":
            picks = [(n, f"{('app', 'key', 'run')[i]}:{v}") for n, v in (APP, KEYS, programs() if i == 2 else {})[i].items()]
            if picks:
                panel.open_menu([n for n, _ in picks], prefix="signdo")
            else:
                panel.close_menu()
                say("왼쪽 막대(독)에 고정한 프로그램이 없습니다", 8)
        elif key == "signdo":
            panel.close_menu()
            start_lesson(*picks[i])

    def start_lesson(name, do):
        """손 모양을 보여 등록한다. 카메라 화면을 보면서 해야 하므로 바탕화면에서는 창으로 돌아온다."""
        nonlocal lesson, back
        if scan is not None and scan.state in ("place", "turn") or choice.picking or check:
            say("촬영이나 점검을 끝낸 뒤에 등록하세요")
            return
        back = back or desk is not None
        hold_pen(False)
        go(False)
        lesson = Lesson(name, do, [s for s in signs.all if s.name != name], usual() + recent.seen())

    def act_lesson(name):
        nonlocal lesson, back
        if name == "lesson:keep":
            lesson.keep()
            return
        if lesson.maybe and not lesson.sign:
            recent.tried.append(lesson.maybe)
        if name == "lesson:again":
            lesson = Lesson(lesson.name, lesson.do, lesson.others, lesson.seen)
            return
        if name != "lesson:end":
            return
        lesson = None
        if back:
            back = False
            go(True)

    def do_sign(sign):
        """알아본 손동작이 할 일."""
        kind, what = sign.do.split(":", 1)
        if pen and not (kind == "app" and what.startswith("pen")):
            say("펜을 쓰는 동안에는 펜 손동작만 됩니다")
            return
        say(f"손동작: {sign.name}", 2)
        if kind == "app":
            act(what, f"손동작 {sign.name}")
        elif kind == "key" and desk:
            desk.mouse.key(*what.split("+"))
        elif kind == "key":
            say("단축키 손동작은 바탕화면에서 씁니다")
        elif kind == "run":
            launch(what)

    def wear_doll(path=None):
        """캐릭터를 켜고 끈다. 캐릭터가 여럿이면 고르는 메뉴를 연다."""
        nonlocal doll
        if doll.on:
            doll.stop()
            return
        have = characters()
        if path is None and len(have) > 1:
            panel.close_menu() if panel.menu_open else panel.open_menu([p.stem for p in have], prefix="doll")
            return
        if not have:
            say("characters/ 폴더에 캐릭터가 없습니다", 8)
            return
        path = path or have[0]
        if doll.painter and doll.path != path:
            doll.close()
            doll = Avatar()
        doll.path = path
        if not doll.start(path, (w, h), src.lens.fov_x if getattr(src, "lens", None) else None, mirror):
            say(doll.error, 10)
            return
        detect.use_body = True              # 몸의 자세를 알아야 그릴 수 있다
        if desk and screen is None:
            show_screen(True)

    def hold_pen(on):
        """펜을 들거나 놓는다. 들면 그때의 화면이 멈춘다(다음 장면에서 찍는다)."""
        nonlocal pen, shoot
        shoot = False
        if pen and not on:
            pen.lift()
            settings.save(pen=[*pen.hsv, pen.thick])
            pen = None
            if desk:
                desk.draw(None)
        elif on and not pen:
            place, size = ("desk", desk.size) if desk else ("window", (w, h))
            if place not in pens or pens[place].size != tuple(size):
                last = settings.load().get("pen") or []
                ok = len(last) == 4 and last[3] in SIZES and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in last[:3])
                pens[place] = Pen(size, last[:3], last[3]) if ok else Pen(size, RED)
            pen = pens[place]
            pen.back = None
            panel.close_menu() if panel.folded else panel.toggle()      # 펜을 놓으면 접힌 버튼으로 돌아간다
            if desk:
                say(PEN, 8)

    def freeze():
        """지금 화면을 찍어 펜 아래에 깐다. 버튼과 손 표시는 빼고 띄워 둔 물체는 넣는다."""
        if desk:
            try:
                pen.freeze(desk.shot(scene))
            except RuntimeError as e:
                say(str(e))
                hold_pen(False)
                return
        else:
            still, shown = view.copy(), copy.copy(scene)
            shown.items, shown.grabs = [i for i in scene.items if i.kind in ("mesh", "image")], {}
            draw(still, shown, [], [], show_help=False, doll=True)
            pen.freeze(still)
        if shoot:
            pen.act("pen:shot")
            say(CROP, 8)

    def save_shot():
        """고른 범위를 저장하고 그리기로 돌아간다."""
        picked = pen.crop.result
        SHOTS.mkdir(exist_ok=True)
        path, n = SHOTS / time.strftime("%Y%m%d_%H%M%S.png"), 2
        while path.exists():
            path, n = path.with_name(f"{path.stem.split('-')[0]}-{n}.png"), n + 1
        path.write_bytes(cv2.imencode(".png", picked, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes())
        pen.resume()
        print(f"스크린샷: {path}", flush=True)
        box.update(words=("스크린샷을 저장했습니다", short(path)), until=time.monotonic() + 6)
        saved.append(path)
        note["until"] = 0.0                 # "범위를 고르세요"가 남아 있지 않게

    def start_check(steps):
        """모션 점검을 시작한다. 카메라 화면을 보면서 해야 하므로 바탕화면에서는 창으로 돌아온다."""
        nonlocal check, back
        if robot:
            say("로봇이 점검 동작을 따라 하지 않게 로봇을 끈 뒤에 점검하세요", 8)
            return
        if scan is not None and scan.state in ("place", "turn") or choice.picking or lesson:
            say("촬영이나 직접 고르기, 손동작 등록을 끝낸 뒤에 점검하세요")
            return
        back = back or desk is not None
        hold_pen(False)
        go(False)
        size = next((m[:2] for m in monitors() if m[4]), (1920, 1080))
        check = MotionCheck(steps, (w, h), size, tracks.touch)

    def set_touch(name):
        tracks.touch = name
        settings.save(touch=name)
        say({"꼭 붙이기": "손가락 끝을 꼭 붙여야 눌립니다", "보통": "손가락 끝이 닿으면 눌립니다", "가볍게": "손가락 끝이 거의 닿으면 눌립니다"}[name])

    def act_check(name):
        nonlocal check, back
        if name == "check:skip" and check.running:
            check.skip(t)
        elif name == "check:stop" and check.running:
            check.stop()
        elif name == "check:apply" and check.better:
            set_touch(check.better)
            check.advice, check.better = [f"누르기를 '{check.better}'로 바꿨습니다. 다시 점검해 보세요"], None
        elif name == "check:again":
            start_check(check.steps)
        elif name == "check:end":
            check.state = "closed"
        if check.state == "closed":
            check = None
            if back:
                back = False
                go(True)

    def camera_menu():
        nonlocal eyes
        eyes = [cameras.AUTO, *cameras.connected(lens)]
        panel.open_menu([("● " if n == (settings.load().get("camera") or cameras.AUTO) else "") + n for n in eyes], prefix="cam")

    def change_camera(want):
        """쓰는 도중에 카메라를 바꾼다. 새것이 열린 다음에 쓰던 것을 놓으므로, 열리지 않으면 쓰던 것을 그대로 쓴다."""
        nonlocal src, lens, placer
        if rec or want_record or check or lesson or scan is not None:
            say("녹화나 점검, 스캔을 끝낸 뒤에 카메라를 바꾸세요")
            return
        have = cameras.connected(lens)
        name = next(iter(have), lens) if want == cameras.AUTO else want
        if name != lens:
            try:
                if name not in have:
                    raise RuntimeError("연결돼 있지 않습니다")
                new = cameras.turn_on(name, have[name])
            except (RuntimeError, OSError) as e:
                say(f"{name}: 바꾸지 못해 쓰던 카메라를 그대로 씁니다. {e}", 8)
                return
            threading.Thread(target=src.close, daemon=True).start()
            src, lens, placer = new, name, None
        settings.save(camera=want)
        say(f"카메라: {lens}", 6)

    def keep_moment():
        """방금 이상했던 때의 손 움직임을 남기고, 개발자에게 알릴지 묻는다. 그때의 화면은 함께 보내겠다고 할 때만 파일로 쓴다."""
        odd.clear()
        if not last.seen():
            say("지난 30초 동안 보인 손이 없습니다", 8)
            return
        try:
            odd["picture"] = desk.shot(scene) if desk else scene_shown
        except RuntimeError:
            odd["picture"] = None
        rows, view, size, touch = last.copy(), (w, h), desk.size if desk else (w, h), tracks.touch

        def work():                     # 두 손 30초면 1초쯤 걸리므로 화면 조작이 멈추지 않게 뒤에서 쓴다
            try:
                path = odd["path"] = rows.save(view, size, touch)
                print(f"방금 이상했어: {path}", flush=True)
                say(f"지난 30초의 손 움직임을 남겼습니다(영상 없음): {short(path)}. 개발자에게도 알릴까요?", 12)
            except OSError as e:
                say(f"남기지 못했습니다: {e}", 8)
        threading.Thread(target=work, name="moment").start()
        panel.open_menu(["알리기", "화면 사진도 함께", "남기기만"], prefix="odd")

    def tell_odd(i):
        """알리는 화면을 브라우저에 띄운다. 여기서 보내는 것은 없고, 사용자가 읽고 동의한 뒤 직접 올린다."""
        panel.close_menu()
        if i == 2 or not odd:
            say("이 컴퓨터에만 남겼습니다")
            return
        gaps = len(stamps) - 1
        info = {"HandDesk": __version__, "운영체제": report.system(), "카메라": f"{lens or '파일'} {first[0]}x{first[1]}",
                "빠르기": f"1초에 {gaps / max(stamps[-1] - stamps[0], 1e-6):.0f}장면, 장면당 처리 {np.median(costs) * 1000:.0f} ms" if gaps > 0 and costs else "모름",
                "추적": "그래픽카드" if gpu.available() else "CPU"}
        saving = [th for th in threading.enumerate() if th.name == "moment"]

        def work():
            for th in saving:
                th.join()               # 남기는 중에 바로 골랐으면 다 쓸 때까지 기다린다
            path, picture = odd.get("path"), None
            if not path:                # 남기지 못했다. 까닭은 이미 알렸다
                return
            try:
                if i == 1 and odd["picture"] is not None:
                    picture = path.with_name(path.name.removesuffix(".json.gz") + ".png")
                    write_image(picture, odd["picture"])
                page = report.make(path, info, picture)
            except OSError as e:
                say(f"알리는 글을 만들지 못했습니다: {e}", 8)
                return
            if not a.headless:
                show(page)
            say("브라우저에서 읽어 보고 직접 올려 주세요. 아직 아무것도 보내지 않았습니다", 10)
        threading.Thread(target=work, name="moment").start()

    def look_in(folder):
        show(folder)

    def act(name, by="키보드"):
        """키보드와 손 버튼이 함께 쓰는 동작."""
        nonlocal want_record, show_help, running, choices, scan, stage, robot, shoot
        if name == "desk":
            go(desk is None)
            return
        if name and (not settings.LOOKS and name.startswith(("face", "suit")) or not settings.DOLL and name.startswith("doll")):
            return
        if name and name.startswith("check:"):
            if check:
                act_check(name)
            return
        if name and name.startswith("lesson:"):
            if lesson:
                act_lesson(name)
            return
        if name and (name.startswith("sign") or name == "set:2"):
            sign_menu(name)
            return
        if name == "pen":
            hold_pen(pen is None)
            if not pen:
                say("펜을 끝냈습니다. 화면이 다시 움직입니다")
            return
        if name == "pen:shot" and not pen:      # 펜을 들지 않았어도 화면을 멈추고 바로 찍는다
            hold_pen(True)
            shoot = pen is not None
            return
        if name and name.startswith(("pen:", "crop:")):
            if pen and pen.back is not None:
                if name == "crop:save" and pen.crop:
                    save_shot()
                else:
                    pen.act(name)
                    if name == "pen:shot":
                        say(CROP, 8)
            return
        if name == "size":
            panel.cycle()
        elif name == "set":
            panel.close_menu() if panel.menu_open else set_menu()
        elif name == "set:0":
            panel.open_menu(list(SETS), prefix="checkset")
        elif name == "set:1":
            set_touch(list(TOUCH)[(list(TOUCH).index(tracks.touch) + 1) % len(TOUCH)])
            set_menu()
        elif name == "set:3":
            camera_menu()
        elif name and name.startswith("cam:"):
            panel.close_menu()
            change_camera(eyes[int(name[4:])])
        elif name and name.startswith("checkset:"):
            panel.close_menu()
            start_check(list(SETS.values())[int(name[9:])])
        elif name == "view":
            if desk:
                show_screen(screen is None)
            else:
                say("작은 화면은 바탕화면에서 씁니다")
        elif name in ("face", "facepick") and not face.ready():
            say("얼굴 변환 모델이 없습니다. README의 얼굴 변환 부분을 보세요", 8)
        elif name == "face":
            last = Path(settings.load().get("face", ""))
            found = [f for f in face.photos() if f == last] or face.photos()
            if swap.on:
                swap.stop()
            elif found:
                wear_face(found[0])
            else:
                say("faces 폴더에 얼굴 사진을 넣고 '얼굴 선택'을 누르세요", 8)
                face_menu()
        elif name in ("facepick", "suitpick") and panel.menu_open:
            panel.close_menu()
        elif name == "facepick":
            face_menu()
        elif name == "suit":
            last = Path(settings.load().get("suit", ""))
            found = [f for f in costume.photos() if f == last] or costume.photos()
            if suit.on:
                suit.stop()
            elif found:
                wear_suit(found[0])
            else:
                say("bodies 폴더에 몸 사진을 넣고 '몸 선택'을 누르세요", 8)
                suit_menu()
        elif name == "suitpick":
            suit_menu()
        elif name and name.startswith("face:"):
            i = int(name[5:])
            if i < len(faces):
                panel.close_menu()
                wear_face(faces[i])
            elif i == len(faces) and not head.ready():
                say("머리까지 바꾸는 모델이 없습니다. README의 얼굴 변환 부분을 보세요", 8)
            elif i == len(faces):
                swap.widen(not swap.whole)
                settings.save(whole=swap.whole)
                say("사진의 머리 모양과 윤곽까지 바꿉니다" if swap.whole else "얼굴만 바꾸고 머리는 내 것을 둡니다")
                face_menu()
            elif i == len(faces) + 1:
                swap.own_mouth = not swap.own_mouth
                settings.save(own_mouth=swap.own_mouth)
                if swap.own_mouth and swap.whole:
                    say("'내 입'은 머리를 '내 것'으로 두었을 때만 쓰입니다", 6)
                face_menu()
            else:
                panel.close_menu()
                look_in(face.FACES)
        elif name and name.startswith("suit:"):
            i = int(name[5:])
            if i == len(wears):
                suit.head = not suit.head
                settings.save(suit_head=suit.head)
                say("그림의 머리까지 입힙니다" if suit.head else "몸만 입히고 머리는 내 것을 둡니다")
                suit_menu(panel.page)
            else:
                panel.close_menu()
                wear_suit(wears[i]) if i < len(wears) else look_in(costume.BODIES)
        elif desk and name and (name.startswith("scanmode:") or name.startswith("who:") and int(name[4:]) == detect.people):
            go(False)               # 촬영과 직접 고르기는 카메라 화면을 보면서 해야 한다
        if name and name.startswith(("face", "suit", "view", "size", "set", "checkset", "cam")):
            return
        if name == "body":
            detect.use_body = not detect.use_body
            keep.clear()
        elif name == "doll":
            wear_doll()
        elif name and name.startswith("doll:"):
            panel.close_menu()
            wear_doll(characters()[int(name[5:])])
        elif name == "stage" and not a.headless:
            if stage:
                stage.close()
                stage = None
            else:
                stage = Stage(mirror)
        elif name == "robot" and not a.headless:
            if robot:
                robot_off(by)
            elif RobotStage.ready():
                robot = RobotStage(a.robot_speed, a.robot_send)
            else:
                note.update(text="로봇 설명 파일이 없습니다. README의 로봇 부분을 보세요", until=time.monotonic() + 8)
        elif name == "who":
            if panel.menu_open:
                panel.close_menu()
            else:
                panel.open_menu([f"{i}명" for i in range(1, detect.people)] + ["모두", "직접 고르기"], prefix="who")
        elif name == "who:done":
            choice.done()
        elif name and name.startswith("who:"):
            i = int(name[4:])
            panel.close_menu()
            if i < detect.people:
                choice.set(i + 1 if i + 1 < detect.people else None)
            else:
                choice.pick([b.raw for b in people])
        elif name == "record":
            want_record = not want_record
        elif name == "objects":
            if panel.menu_open:
                panel.close_menu()
            else:
                choices = available()       # 열 때마다 새로 넣은 파일을 찾는다
                panel.open_menu([c[0] for c in choices])
        elif name == "scan" and scan is None:
            if panel.menu_open:
                panel.close_menu()
            else:
                panel.open_menu(["책상에서 돌리기", "손에 들고 6면"], prefix="scanmode")
        elif name and name.startswith("scanmode:"):
            panel.close_menu()
            scan = ScanSession("desk" if name.endswith("0") else "six", w, h, mirror,
                               **(dict(fov=src.lens.fov_x) if getattr(src, "lens", None) else {}))
        elif name == "scan:cancel":
            if scan:
                scan.close()
            scan = None
        elif name and name.startswith("scan:"):
            if scan:
                scan.press(name, t)
        elif name == "fold":
            panel.toggle()
        elif name == "more":
            panel.next_page()
        elif name and name.startswith("add:"):
            panel.close_menu()
            threading.Thread(target=load, args=choices[int(name[4:])], daemon=True).start()
        elif name == "reset":
            scene.reset()
        elif name == "odd":
            now, was = time.monotonic(), odd_pressed[0]
            odd_pressed[0] = now
            if now - was < 0.7 or any(th.name == "moment" for th in threading.enumerate()):
                return                  # X를 누르고 있으면 되풀이해 불린다. 쓰는 중에 또 쓰지 않는다
            panel.close_menu() if panel.menu_open and panel.prefix == "odd" else keep_moment()
        elif name and name.startswith("odd:"):
            tell_odd(int(name[4:]))
        elif name == "help":
            show_help = not show_help
            if desk:
                say(GESTURES, 12)
        elif name == "quit":
            running = False

    def ended(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, ended)        # 마우스를 누른 채 꺼지지 않도록 끝낼 때 정리를 거친다
    if not a.headless:
        for part, name in ((suit, "suit"), (swap, "face")):
            if settings.LOOKS and keepers.get(name):
                part.ahead(keepers[name])
        if not a.desktop:
            open_window()
    try:
        while running and not leaving() and (not a.max_frames or n < a.max_frames):
            item = src.read()
            if item is None:
                break
            raw, t = item
            first = first or raw.shape[1::-1]
            whole = raw.shape[1::-1] == first
            if not whole:                       # 카메라를 바꿔 영상 크기가 달라졌다. 화면의 자리들이 그대로이게 맞춘다
                raw = fit(raw, first)
            start = time.perf_counter()
            full = cv2.flip(raw, 1) if mirror else raw.copy()
            k = min(1.0, VIEW_WIDTH / full.shape[1])
            view = cv2.resize(full, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else full.copy()
            h, w = view.shape[:2]
            if scene is None:
                scene, panel = Scene(w, h), Panel(w, h, keepers.get("window"))
                if not RobotStage.ready():          # 로봇 설명 파일이 없는 설치판
                    panel.home[:] = [b for b in panel.home if b.key != "robot"]
                if a.desktop:
                    go(True)
                    if desk is None and not a.headless:
                        sys.exit(note["text"])
                if a.check:
                    start_check(SETS["모두"])
                if a.character:
                    wear_doll(characters()[0] if characters() else None)
                if a.face:
                    swap.choose(a.face)
                if a.suit:
                    wear_suit(a.suit)
            swap.hurry = getattr(src, "gap", 1.0) < 0.045
            # 추적과 동시에 계산한다. 몸은 얼굴 계산이 끝나기 전에 그리기 시작하므로 얼굴에는 복사본을 준다
            wide = swap.wide                    # 머리 전체를 바꾸는 중. 그림의 머리를 쓰면 덮이므로 계산하지 않는다
            job, cut = None if wide and suit.masked else swap.submit(view.copy() if suit.on else view, t), suit.submit(view)
            dress = None if check or lesson or scan is not None and scan.state in ("place", "turn") else doll.submit(view)
            found, found_bodies = detect(full, t)
            # 추적기가 다음 장면에 쓰는 원본 좌표를 건드리지 않도록 새로 만든다
            found = [replace(d, points=d.points * k) for d in found]
            found_bodies = [replace(b, points=b.points * k) for b in found_bodies]
            hands = tracks.update(found, t, w)
            people = body_track.update(found_bodies, t, w)
            keep.update(hands, people, t, w)
            area = cut.result() if cut else None
            shooting = scan is not None and scan.state in ("place", "turn")
            mark = ""
            if shooting and job:
                job.result()
            elif not shooting and (job or cut):
                if area is None:
                    swap.put(view, job.result(), people, hands=hands)
                else:                           # 얼굴을 만드는 동안 몸을 먼저 그린다
                    suit.wear(view, area, [b for b in people if b.chosen], hands,
                              (lambda v, skip: swap.put(v, job.result(), people, skip, hands)) if job and not wide else None)
                    if job and wide:
                        swap.put(view, job.result(), people, hands=hands)
                mark = "·".join(["얼굴"] * bool(job) + ["몸"] * bool(cut)) + " 변환"
            dressed = dress is not None and not shooting and doll.wear(view, dress, people, hands, t, choice.picked is not None)
            for part in (swap, suit):
                if part.state and part.state != note["text"]:
                    say(part.state, 1.5 if part.on else 8)
                    if not part.on:
                        part.state = ""
                elif part.hint and not part.state:
                    say(part.hint, 8)
                    part.hint = ""
            if stage and not stage.open:        # 3D 창을 직접 닫은 경우
                stage.close()
                stage = None
            if robot and not robot.open:
                robot_off("로봇 창이 닫힘")
            if stage or robot:
                if placer is None:
                    placer = Placer((w, h), mirrored=mirror, **(dict(fov=src.lens.fov_x) if getattr(src, "lens", None) else {}))
                placed = placer([b for b in people if b.chosen], hands, t, getattr(src, "depth", None) if whole else None,
                                [b.id for b in keep.bodies if b.chosen])
                placed["picked"] = choice.picked is not None        # 직접 고른 사람이면 멀리 있어도 따라 한다
                for window in (stage, robot):
                    if window:
                        window.send(placed)
            fingers = check.point(hands, t) if check else desk.fingers(hands, (w, h), t) if desk else hands
            clicked, busy = panel.update(fingers, t)
            clicked = [(name, "손으로 버튼 누름") for name in clicked]
            if panel.moved:
                panel.moved = False
                settings.save(**{"desk" if desk else "window": panel.place})
            if hasattr(src, "want_depth"):
                src.want_depth = stage is not None or robot is not None or (scan is not None and scan.state in ("place", "turn"))
            everyone = {f.id for f in fingers}
            if check or lesson or shooting or pen and not choice.picking:
                # 물체를 쓰지 않는 동안에도 손이 붙어 있는지는 알려 둔다. 끝내는 버튼을 누른 손이 그 밑의 물체를 집거나, 전에 집은 물체를 지우지 않게
                scene.grabs.clear()
                scene.update(fingers, everyone)
            if check:
                check.update(found, hands, t, busy, (time.monotonic() - t) * 1000 if src.live else None)
            elif lesson:
                before = lesson.done
                lesson.update(hands, t, w)
                if lesson.done and not before:
                    print(f"손동작 등록 '{lesson.name}': {lesson.state} · {lesson.why} · {lesson.numbers}", flush=True)
                if lesson.sign and lesson.sign not in signs.all:
                    signs.all = [s for s in signs.all if s.name != lesson.name] + [lesson.sign]
                    signs.save()
            elif shooting:
                scan.update(raw, hands, t, busy, getattr(src, "depth", None) if whole else None)
            elif pen and not choice.picking:
                at = desk.layer.drag if desk else mouse
                hold = SimpleNamespace(id=MOUSE, cursor=np.array(at[:2], float), pinching=bool(at[2]), right=False, visible=True, gap=0.0) if at else None
                pen.update([*fingers, *([hold] if hold else [])], t, busy | ({MOUSE} if hold and panel.at(hold.cursor) else set()))
            else:
                scene.update(fingers, {h.id for h in hands} if choice.picking else busy)
            if desk:
                desk.pointer.update(fingers, t, everyone if pen else busy | set(scene.grabs))       # 펜을 쓰는 동안 모두 바쁜 손이라 마우스는 가만히 있다
                taps += desk.layer.clicks()
                clicked += [({0xff1b: "crop:back" if pen.crop else "pen", 0xff0d: "crop:save", 0x7a: "pen:undo", 0x77: "pen"}.get(k), "키보드") for k in desk.layer.typed if pen]
                if screen is not None and all(i is not screen for i in scene.items):
                    screen = None           # 작은 화면을 끌어다 치웠다
            tapped = [h.cursor for h in hands if h.pinching and not was.get(h.id, True)]
            was = {h.id: h.pinching for h in hands}
            while taps:                 # 마우스로도 버튼과 사람을 누를 수 있다
                p = taps.pop(0)
                b = panel.at(p)
                clicked += [(b.key, "마우스로 버튼 누름")] if b else []
                tapped += [] if b else [np.array(p, float)]
            for p in tapped:
                choice.tap(p, found_bodies)
            before = desk
            signs.doing = None
            if not (check or lesson or shooting):
                recent.add(hands, t, signs, w)
            if signs.all and not (check or lesson or shooting or choice.picking):
                for sign in signs.update(hands, t, w, busy | set(scene.grabs) | (set(pen.live) | set(pen.rubbing) if pen else set())):
                    do_sign(sign)
            doing = "점검" if check else "손동작 등록" if lesson else "촬영" if shooting else "펜" if pen else (desk.pointer.mode or "바탕화면") if desk else "카메라 창"
            last.add(t, found, fingers, doing)
            for name, by in clicked:
                if name:
                    last.did("app", name)
                act(name, by)
            if desk is not before and desk:     # 방금 바탕화면으로 넘어왔다
                fingers = desk.fingers(hands, (w, h), t)
            if scan and scan.state == "done":
                r = scan.result
                threading.Thread(target=load, args=(r["title"], Path(r["obj"])), daemon=True).start()
                loaded.put((r["title"] + " 도면", read_image(r["drawing"])))
                note.update(text="스캔 완료" + (f" · {r['note']}" if r["note"] else ""), until=time.monotonic() + 10)
                scan.close()
                scan = None
            elif scan and scan.state == "failed":
                print(scan.message, flush=True)
                note.update(text=scan.message, until=time.monotonic() + 12)
                scan.close()
                scan = None
            shooting = scan is not None and scan.state in ("place", "turn")
            panel.use(check.buttons() if check else [("lesson:keep", "그래도 등록", 0)] * (lesson.state == "unsure") + [("lesson:again", "다시 하기", 0)] * lesson.done + [("lesson:end", "끝내기" if lesson.done else "그만하기", 0)] if lesson else scan.buttons() if shooting else [("who:done", "고르기 끝", 0)] if choice.picking else pen.buttons() if pen else None)
            if pen and pen.back is None:
                freeze()
            panel.add(pen.floating() if pen and not (check or lesson or shooting or choice.picking) else [])
            for b in panel.main:
                b.fill = pen.now if pen and b.key == "pen:color" else None
                if pen:
                    b.active = b.key == "pen:" + pen.tool
            while not loaded.empty():
                scene.add(*loaded.get())
            n += 1
            seen += any(x.visible for x in hands)
            bodies += bool(found_bodies)

            if want_record and rec is None:
                rec = Recorder(a.out, (raw.shape[1], raw.shape[0]), src.fps, mirror, (w, h),
                               src.lens.fov_x if getattr(src, "lens", None) else None)
            elif not want_record and rec is not None:
                rec = stop(rec, note)
            if rec:
                look = None
                drawn = pen is not None and not desk
                if drawn:
                    pen.refresh()
                if mark or dressed or drawn:
                    look = (pen.picture if drawn else view).copy()
                    if mark:
                        stamp(look, mark)
                rec.write(raw, t, hands, [b for b in people if b.chosen], look)

            for b in panel.home:
                b.active = {"body": detect.use_body, "record": rec is not None, "help": show_help,
                            "scan": scan is not None, "stage": stage is not None, "robot": robot is not None, "who": choice.label != "모두",
                            "objects": panel.menu_open and panel.prefix == "add", "face": swap.on, "suit": suit.on,
                            "set": panel.menu_open and (panel.prefix in ("set", "checkset", "cam") or panel.prefix.startswith("sign")),
                            "facepick": panel.menu_open and panel.prefix == "face", "suitpick": panel.menu_open and panel.prefix == "suit",
                            "doll": doll.on, "desk": desk is not None, "view": screen is not None}.get(b.key, False)
            panel.home[0].label = "전신 켜짐" if detect.use_body else "전신 꺼짐"
            next(b for b in panel.home if b.key == "who").label = f"인원 {choice.label}"
            panel.home[1].label = "녹화 끝" if rec else "녹화 시작"
            next(b for b in panel.home if b.key == "desk").label = "창으로" if desk else "바탕화면"

            stamps.append(time.monotonic())
            fps = (len(stamps) - 1) / max(stamps[-1] - stamps[0], 1e-6)
            delay = (time.monotonic() - t) * 1000 if src.live else np.mean(costs or [0]) * 1000
            told = box["words"] if time.monotonic() < box["until"] else None
            if saved and not (desk and pen):            # 바탕화면에서 펜을 쓰는 동안에는 멈춘 화면이 알림을 덮으므로 펜을 끝낸 뒤에 띄운다
                if not a.headless:
                    tell("스크린샷을 저장했습니다" if len(saved) == 1 else f"스크린샷 {len(saved)}장을 저장했습니다", saved[-1])
                saved.clear()
            if desk:
                if screen is not None:
                    if mark:
                        stamp(view, mark, 2)        # 작게 줄여 보이므로 크게 적는다
                    _hands(view, [] if suit.on or dressed else hands)
                    screen.mesh = view
                text_now = note["text"] if time.monotonic() < note["until"] else scan.message if scan else ""
                desk.draw(pen)
                shown = scene
                if pen:                         # 물체는 멈춘 화면에 이미 찍혀 있다
                    shown = copy.copy(scene)
                    shown.items, shown.grabs = [], {}
                desk.show(panel, shown, fingers, text_now, rec is not None,
                          signs.doing[:2] if signs.doing else (next(iter(pen.rubbing), None), "지우개") if pen else None, pen.rings(fingers) if pen else {}, told)
                costs.append(time.perf_counter() - start)
                continue
            shooting = scan is not None and scan.state in ("place", "turn")
            if check and (not a.headless or a.render):
                draw_check(view, check, panel)
            elif lesson and (not a.headless or a.render):
                draw_lesson(view, lesson, hands, panel, t)
            elif pen and not shooting and not choice.picking and (not a.headless or a.render):
                draw_pen(view, pen, hands, panel, note["text"] if time.monotonic() < note["until"] else "", signs.doing)
            elif shooting and (not a.headless or a.render):
                draw_scan(view, scan, hands, panel, t, keep)
            elif not a.headless or a.render:
                draw(view, scene, hands, [f"초당 {fps:.0f}장", f"처리 지연 {delay:.0f} ms",
                                          f"손 {sum(x.visible for x in hands)}개 · "
                                          + ("전신 꺼짐" if not detect.use_body else f"사람 {len(found_bodies)}명" + (f" 중 {sum(b.chosen for b in found_bodies)}명 추적"
                                                                              if choice.label != "모두" else ""))],
                     rec is not None, show_help, people,
                     note["text"] if time.monotonic() < note["until"] else scan.message if scan else
                     "얼굴을 집거나 마우스로 눌러 넣고 빼세요. 초록 원이 추적할 사람입니다" if choice.picking else "", panel, choice.picking, keep, mark, dressed, signs.doing)
            if told and (not a.headless or a.render):
                card(view, told)
            scene_shown = view
            costs.append(time.perf_counter() - start)
            if a.render:
                if render is None:
                    render = cv2.VideoWriter(a.render, cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (w, h))
                render.write(view)
            if a.headless:
                continue
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if note.get("tag"):
                from .desktop import tag
                note["tag"] = 0 if tag() else note["tag"] - 1
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if check:                           # 점검하는 동안의 자판
                act({27: "check:stop" if check.running else "check:end", ord("q"): "check:stop" if check.running else "check:end",
                     ord(" "): "check:skip"}.get(ord(chr(key).lower())))
                continue
            if lesson:
                act({27: "lesson:end", ord("q"): "lesson:end", ord(" "): "lesson:again" if lesson.done else None}.get(ord(chr(key).lower())))
                continue
            if pen:                             # 그리는 동안에는 펜의 자판만 듣는다
                act({27: "crop:back" if pen.crop else "pen", 13: "crop:save", ord("z"): "pen:undo", ord("w"): "pen"}.get(ord(chr(key).lower())))
                continue
            act({27: "quit", 9: "fold", ord("q"): "quit", ord("r"): "record", ord("b"): "body", ord("h"): "help", ord("o"): "objects", ord("s"): "scan", ord("v"): "stage", ord("g"): "robot", ord("p"): "who", ord("d"): "desk", ord("w"): "pen", ord("e"): "set", ord("x"): "odd", ord("f"): "face", ord("c"): "suit" if settings.LOOKS else "doll",
                 ord("0"): "reset"}.get(ord(chr(key).lower())))
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)       # 정리하고 저장하는 동안 한 번 더 끄라고 해도 끊기지 않게
        if desk:
            desk.close()                # 누르고 있던 마우스부터 놓는다
        if rec:
            stop(rec, note)
        if render:
            render.release()
        if not a.headless:
            cv2.destroyAllWindows()     # 정리하는 몇 초 동안 멈춘 창이 남아 있지 않게 먼저 닫는다
            cv2.waitKey(1)
        signal.signal(signal.SIGINT, lambda *_: os._exit(1))        # 정리하는 동안 Ctrl+C를 누르면 바로 끝낸다
        if scan and scan.close(keep=True):
            print(f"스캔은 뒤에서 계속 만들고 있습니다. 끝나면 objects/스캔_{scan.folder.name[4:]}.obj 로 저장되고, "
                  "다음에 앱을 켜면 물체 메뉴에 나옵니다.", flush=True)
        for window in (stage, robot):
            if window:
                window.close()
        swap.close()
        suit.close()
        doll.close()
        src.close()
        detect.close()
    if costs:
        print(f"장면 {n}개, 손이 보인 장면 {seen}개, 몸이 보인 장면 {bodies}개, 장면당 처리 중앙값 {np.median(costs) * 1000:.1f} ms, "
              f"상위 5% {np.percentile(costs, 95) * 1000:.1f} ms", flush=True)
    if getattr(src, "stuck", False):    # 멈춘 카메라 라이브러리가 끝내기를 막지 않게 한다
        for th in threading.enumerate():
            if th is not threading.main_thread() and not th.daemon:
                th.join(60)             # 녹화를 내보내는 중이면 마저 쓴다
        os._exit(0)


def fit(img, size):
    """영상을 size(폭, 높이) 안에 비율 그대로 넣고 남는 곳은 검게 둔다."""
    k = min(size[0] / img.shape[1], size[1] / img.shape[0])
    small = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)))
    out = np.zeros((size[1], size[0], 3), np.uint8)
    x, y = (size[0] - small.shape[1]) // 2, (size[1] - small.shape[0]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def stop(rec, note):
    """녹화를 닫고 Blender용 파일을 만든다. 화면이 멈추지 않도록 따로 돌린다."""
    def say(s):
        print(s, flush=True)
        note.update(text=s, until=time.monotonic() + 6)

    def work():
        rec.close()
        try:
            out, _, _ = export(rec.dir)
            say(f"저장 완료: {out}")
        except Exception as e:      # 내보내기가 실패해도 녹화 원본은 남는다
            say(f"녹화는 저장됨({rec.dir}), BVH 내보내기 실패: {e}")

    threading.Thread(target=work).start()


if __name__ == "__main__":
    main()
