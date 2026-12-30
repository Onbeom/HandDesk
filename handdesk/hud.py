"""화면 그리기."""
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import settings
from .body import BODY_BONES, VISIBLE
from .choose import shoulder
from .mesh import orientation
from .places import WIN
from .stage import WOODS as PEOPLE
from .tracker import BONES, INDEX_TIP, THUMB_TIP

CYAN, AMBER, WHITE, GREEN, RED = (255, 220, 90), (60, 190, 255), (245, 245, 245), (150, 210, 90), (50, 50, 200)
GRAY = (150, 150, 150)
PEN_HELP = "엄지+검지를 붙이고 움직이면 그리기 · 다 그리고 붙인 채 멈추면 반듯하게 · 엄지+새끼로 문지르면 지우기 · Z 되돌리기 · Esc 펜 종료"
CROP_HELP = "모서리나 변을 집어 끌면 범위 바꾸기 · 안쪽을 끌면 옮기기 · 바깥에서 끌면 새로 고르기 · Enter 저장 · Esc 그리기로"
FONT, FACE = (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/malgunbd.ttf", 0) if WIN else ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1)
_cache = {}


def text(img, s, xy, px=22, color=WHITE, center=False):
    """한글이 되는 글자 그리기. 같은 글자는 다시 만들지 않는다."""
    key = (s, px)
    if key not in _cache:
        if len(_cache) > 400:
            _cache.clear()
        try:
            font = ImageFont.truetype(str(FONT), px, index=FACE)
        except OSError:
            font = ImageFont.load_default(px)
        l, t, r, b = font.getbbox(s)
        im = Image.new("L", (max(r, 1) + 2, max(b, 1) + 2))
        ImageDraw.Draw(im).text((0, 0), s, font=font, fill=255)
        _cache[key] = np.asarray(im, np.float32)[..., None] / 255
    m = _cache[key]
    x, y = int(xy[0]), int(xy[1])
    if center:
        x, y = x - m.shape[1] // 2, y - m.shape[0] // 2
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + m.shape[1], W), min(y + m.shape[0], H)
    if x0 >= x1 or y0 >= y1:
        return
    a = m[y0 - y:y1 - y, x0 - x:x1 - x]
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - a) + np.array(color) * a).astype(np.uint8)


def _corners(item):
    hw, hh = item.size * item.scale / 2
    c, s = math.cos(item.angle), math.sin(item.angle)
    p = np.array([(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)])
    return (p @ np.array([[c, s], [-s, c]]) + item.center).astype(np.int32)


def _mesh(img, item, color, cover=None):
    r = item.size[0] * item.scale / 2
    sprite, mask = item.mesh.sprite(orientation(item), r)
    n = len(mask)
    x, y = int(item.center[0] - n / 2), int(item.center[1] - n / 2)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + n, W), min(y + n, H)
    if x0 < x1 and y0 < y1:
        part = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]
        cv2.copyTo(sprite[part], mask[part], img[y0:y1, x0:x1])
        if cover is not None:
            cv2.copyTo(np.full_like(mask[part], 255), mask[part], cover[y0:y1, x0:x1])
    if color is not CYAN:
        for layer, c in ((img, color), (cover, 255)):
            if layer is not None:
                cv2.circle(layer, tuple(item.center.astype(int)), int(r), c, 2, cv2.LINE_AA)


def _picture(img, item, color, cover=None):
    """도면이나 작은 화면. 그림이 놓인 상자 안에서만 계산한다."""
    corners = _corners(item)
    H, W = img.shape[:2]
    x0, y0 = np.clip(corners.min(0) - 3, 0, (W, H))
    x1, y1 = np.clip(corners.max(0) + 4, 0, (W, H))
    if x0 >= x1 or y0 >= y1:
        return
    corners, part = corners - (x0, y0), img[y0:y1, x0:x1]
    ih, iw = item.mesh.shape[:2]
    m = cv2.getPerspectiveTransform(np.float32([(0, 0), (iw, 0), (iw, ih), (0, ih)]), np.float32(corners))
    warped = cv2.warpPerspective(item.mesh, m, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_AREA)
    mask = np.zeros(part.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, corners.astype(np.int32), 255)
    cv2.copyTo(warped, mask, part)
    cv2.polylines(part, [corners.astype(np.int32)], True, color, 2, cv2.LINE_AA)
    if cover is not None:
        cv2.polylines(mask, [corners.astype(np.int32)], True, 255, 3, cv2.LINE_AA)
        np.maximum(cover[y0:y1, x0:x1], mask, out=cover[y0:y1, x0:x1])


def _kept(img, keep):
    """놓친 손과 몸을 마지막 자리에 흐리게 그린다."""
    if keep is None or not (keep.hands or keep.bodies):
        return
    over = img.copy()
    for b in keep.bodies:
        _body(over, b)
    for h in keep.hands:
        p = h.points[:, :2].astype(int)
        for i, j in BONES:
            cv2.line(over, tuple(p[i]), tuple(p[j]), CYAN, 2, cv2.LINE_AA)
        for q in p:
            cv2.circle(over, tuple(q), 3, WHITE, -1, cv2.LINE_AA)
    cv2.addWeighted(over, .5, img, .5, 0, img)


def _hands(img, hands, point=True, bones=True):
    """point: 포인터도 그린다. bones: 손의 뼈대도 그린다."""
    for h in hands:
        if not h.visible:
            continue
        p = h.points[:, :2].astype(int)
        for a, b in BONES if bones else ():
            cv2.line(img, tuple(p[a]), tuple(p[b]), CYAN, 2, cv2.LINE_AA)
        for i, q in enumerate(p if bones else ()):
            cv2.circle(img, tuple(q), 5 if i in (THUMB_TIP, INDEX_TIP) else 3, WHITE, -1, cv2.LINE_AA)
        if not point:
            continue
        c = tuple(h.cursor.astype(int))
        cv2.circle(img, c, 10 if h.pinching else int(24 - 12 * h.near), AMBER if h.pinching else CYAN, -1 if h.pinching else 2, cv2.LINE_AA)
        text(img, "왼손" if h.side == "Left" else "오른손", p[0] + (8, 8), 20)


def draw_scan(img, scan, hands, panel, t, keep=None):
    """촬영 화면. 물체가 잘 보이도록 어둡게 하지 않는다."""
    x0, y0, x1, y1 = (int(v) for v in scan.box)
    if scan.state == "place":
        cv2.rectangle(img, (x0, y0), (x1, y1), CYAN, 2, cv2.LINE_AA)
        for x in (x0, x1):
            for y in (y0, y1):
                cv2.circle(img, (x, y), 9, WHITE, -1, cv2.LINE_AA)
    if scan.outline:
        cv2.polylines(img, scan.outline, True, GREEN, 3, cv2.LINE_AA)
    for i, (shot, _, box) in enumerate(scan.shots):
        a, b, c, d = (int(max(v, 0)) for v in box)
        small = cv2.resize(shot[b:d, a:c], (90, 90))
        y = int(panel.bottom) + 50 + i * 96
        if y + 90 <= img.shape[0]:
            img[y:y + 90, 12:102] = small
    _panel(img, panel)
    _hands(img, hands)
    if keep:
        _kept(img, keep)
    y = panel.bottom + 26
    cv2.rectangle(img, (0, int(y - 18)), (img.shape[1], int(y + 18)), (40, 30, 15), -1)
    text(img, scan.hint(t), (img.shape[1] / 2, y), 20, WHITE, True)


def _arrow(img, at, way, size, color):
    a, b = np.array(at) - np.array(way) * size, np.array(at) + np.array(way) * size
    cv2.arrowedLine(img, tuple(a.astype(int).tolist()), tuple(b.astype(int).tolist()), color, 8, cv2.LINE_AA, tipLength=0.35)


def draw_check(img, check, panel):
    """모션 점검 화면. 바탕화면에서처럼 포인터만 보인다.

    카메라 모습이나 손을 보여 주면 포인터 대신 손끝을 원에 대게 된다. 포인터는 손끝과 다른 자리에 있어 모두 빗나간다(2026-12-30 첫 점검이 그랬다)."""
    H, W = img.shape[:2]
    u, mid = H / 720, W / 2
    img[:] = (38, 30, 24)
    if check.running:
        _check_goal(img, check, u)
        done = [x for x in check.trials if x.step == check.step][-check.n:] if check.n else []
        many = 1 if check.step == "still" else check.tries
        text(img, f"{check.i + 1}/{len(check.steps)}  {check.name}", (mid, 100 * u), int(30 * u), WHITE, True)
        text(img, check.how, (mid, 138 * u), int(21 * u), CYAN, True)
        for i in range(many):
            c = (int(mid + (i - (many - 1) / 2) * 26 * u), int(168 * u))
            tr = done[i] if i < len(done) else None
            cv2.circle(img, c, int(8 * u), GRAY if tr is None else GREEN if tr.first else AMBER if tr.ok else RED, 2 if tr is None else -1, cv2.LINE_AA)
        line = check.hint() or check.last or (f"{math.ceil(check.left)}초 뒤에 시작합니다" if check.state == "intro" else "")
        if line:
            text(img, line, (mid, 198 * u), int(20 * u), AMBER, True)
        for f in check.fingers:
            if f.visible:
                on = f.pinching or f.right or f.drag
                cv2.circle(img, tuple(f.cursor.astype(int)), int((11 if on else 26 - 12 * f.near) * u), AMBER if on else CYAN if f.ready else GRAY, -1 if on else 4, cv2.LINE_AA)
                cv2.circle(img, tuple(f.cursor.astype(int)), int(3 * u), WHITE, -1, cv2.LINE_AA)
                if on and f.id == check.judge.pointer.id and check.judge.pointer.label:
                    text(img, check.judge.pointer.label, f.cursor + (18 * u, -14 * u), int(20 * u), WHITE)
    elif check.state == "work":
        text(img, "결과를 계산하고 있습니다", (mid, H / 2), int(26 * u), WHITE, True)
    else:
        _check_table(img, check, u)
    _panel(img, panel)


def _check_goal(img, check, u):
    """해야 할 자리나 방향. 쉬는 동안에는 흐리게 보인다."""
    go, r = check.state == "go", int(check.judge.NEAR * img.shape[1])
    color, spot = (GREEN if go else GRAY), lambda p: tuple((np.array(p) * check.scale).astype(int).tolist())
    middle = np.array([img.shape[1] / 2, img.shape[0] * 0.58])
    if check.step == "still":
        cv2.circle(img, spot(check.dot), r, color, 3, cv2.LINE_AA)
    elif check.step in ("tap", "double", "right"):
        cv2.circle(img, spot(check.want), r, color, -1 if go else 3, cv2.LINE_AA)
    elif check.step == "drag":
        a, b = spot(check.want[0]), spot(check.want[1])
        cv2.line(img, a, b, GRAY, 2, cv2.LINE_AA)
        cv2.circle(img, b, int(1.5 * r), color, 3, cv2.LINE_AA)
        cv2.circle(img, a, int(1.5 * r), AMBER if go else GRAY, 3, cv2.LINE_AA)
    elif check.step == "scroll":
        _arrow(img, middle, check.want, 90 * u, color)
    elif check.step == "zoom":
        for side in (-1, 1):
            _arrow(img, middle + (side * 130 * u, 0), (side * check.want[0], 0), 60 * u, color)
    else:
        H, W = img.shape[:2]
        cv2.rectangle(img, (int(0.2 * W), int(0.965 * H)), (int(0.8 * W), H - 1), color, -1)
        _arrow(img, (W / 2, 0.8 * H), (1, 0) if check.step == "switch" else (0, -1), 80 * u, color)


def _check_table(img, check, u):
    W = img.shape[1]
    left = [W * k for k in (0.12, 0.33, 0.44, 0.56, 0.65, 0.75)]
    y = 100 * u
    text(img, "모션 점검 결과" + (f"   {check.pace}" if check.pace else ""), (W / 2, y), int(28 * u), WHITE, True)
    y += 44 * u
    for x, s in zip(left, ("동작", "한 번에", "다시 해서", "못함", "시간", "가장 많은 문제")):
        text(img, s, (x, y), int(17 * u), GRAY)
    for name, n, first, later, fail, took, why in check.rows:
        y += 31 * u
        color = (GREEN if not fail else AMBER) if not n else GREEN if first >= 0.9 * n else AMBER if first >= 0.7 * n else (110, 110, 255)
        cells = (name, f"{first}/{n}", str(later), str(fail), f"{took:.1f}초" if took else "-", why) if n else (name, "-", "-", "-", "-", f"저절로 붙음 {fail}번")
        for x, s in zip(left, cells):
            text(img, s, (x, y), int(19 * u), color if x == left[1] or not n and x == left[-1] else WHITE)
    y += 50 * u
    for line in check.advice:
        text(img, line, (W / 2, y), int(19 * u), AMBER, True)
        y += 30 * u


def _sign(img, hands, sign):
    """손동작으로 알아보는 중. 고리가 다 차면 한다."""
    for h in hands:
        if sign and h.id == sign[0]:
            at = tuple(h.points[9, :2].astype(int).tolist())
            cv2.ellipse(img, at, (46, 46), -90, 0, 360 * sign[2], AMBER, 6, cv2.LINE_AA)
            text(img, sign[1], (at[0], at[1] + 66), 20, AMBER, True)


def card(img, words, cover=None):
    """화면 가운데 위쪽에 잠깐 띄우는 알림 상자. words: (제목, 내용). 그린 상자 (x0, y0, x1, y1)를 돌려준다."""
    H, W = img.shape[:2]
    u, (title, line) = H / 720, words
    px = int(min(18 * u, W * .8 / max(len(line), 1) * 1.5))
    w, h = int(min(max(len(line) * px * .62, len(title) * 26 * u) + 50 * u, W * .9)), int(100 * u)
    x, y = (W - w) // 2, int(H * .28)
    cv2.rectangle(img, (x, y), (x + w, y + h), (40, 30, 20), -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), GREEN, max(int(2 * u), 2))
    if cover is not None:
        cv2.rectangle(cover, (x, y), (x + w, y + h), 240, -1)
    text(img, title, (W / 2, y + 34 * u), int(24 * u), GREEN, True)
    text(img, line, (W / 2, y + 70 * u), px, WHITE, True)
    return x - 2, y - 2, x + w + 3, y + h + 3


def draw_pen(img, pen, hands, panel, note="", sign=None):
    """펜을 쓰는 화면. 펜을 들 때 찍은 화면이 그대로 멈춰 있고 손은 원으로만 보인다."""
    H, W = img.shape[:2]
    pen.refresh()
    img[:] = pen.view
    _panel(img, panel)
    rings = pen.rings(hands)
    for h in hands:
        if h.visible and h.id in rings:         # 지우개는 지워질 크기 그대로
            for color, thick in (((60, 60, 60), 5), (AMBER if h.id in pen.rubbing else WHITE, 2)):
                cv2.circle(img, tuple(h.cursor.astype(int).tolist()), int(rings[h.id]), color, thick, cv2.LINE_AA)
        elif h.visible:
            cv2.circle(img, tuple(h.cursor.astype(int).tolist()), 9 if h.pinching or h.right else int(23 - 12 * h.near), AMBER if h.pinching or h.right else CYAN,
                       -1 if h.pinching or h.right else 3, cv2.LINE_AA)
    _sign(img, hands, sign)
    words = note or (CROP_HELP if pen.crop else PEN_HELP)
    cv2.rectangle(img, (0, H - 34), (W, H), (40, 30, 20), -1)
    text(img, words, (W / 2, H - 17), 17, AMBER if note else WHITE, True)


def draw_lesson(img, lesson, hands, panel, t):
    """손동작을 등록하는 화면. 손이 잘 보이게 어둡게 하지 않는다."""
    H, W = img.shape[:2]
    u = H / 720
    _hands(img, hands, point=False)
    big, small, part = lesson.words(t)
    x0, y0, x1, y1 = int(W * .2), int(H - 170 * u), int(W * .8), int(H - 40 * u)
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * .25).astype(np.uint8)
    color = GREEN if lesson.state == "done" else AMBER if lesson.done else CYAN
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
    text(img, f"손동작 등록 · {lesson.name}", (W / 2, y0 + 20 * u), int(17 * u), color, True)
    text(img, big, (W / 2, y0 + 56 * u), int(30 * u), WHITE, True)
    text(img, small, (W / 2, y0 + 94 * u), int(min(17 * u, (x1 - x0 - 20) / max(len(small), 1) * 1.15)), WHITE, True)
    cv2.rectangle(img, (x0, int(y1 - 8 * u)), (x0 + int((x1 - x0) * part), y1), color, -1)
    _panel(img, panel)


def stamp(img, s, big=1.0, up=40):
    """오른쪽 아래에 바꾼 화면임을 적는다."""
    k = img.shape[0] / 720 * big
    text(img, s, (img.shape[1] - (len(s) * 21 + 18) * k, img.shape[0] - up * k), max(int(22 * k), 10), WHITE)


def panel_box(panel, size):
    """버튼들을 모두 감싸는 상자 (x0, y0, x1, y1)."""
    r = np.array([b.rect for b in panel.buttons], float).reshape(-1, 4)
    lo, hi = np.floor((r[:, :2]).min(0) - 3), np.ceil((r[:, :2] + r[:, 2:]).max(0) + 3)
    return tuple(int(v) for v in (*np.clip(lo, 0, size), *np.clip(hi, 0, size)))


def _panel(img, panel, cover=None):
    """cover(한 채널)를 주면 버튼이 있는 자리를 그만큼 불투명하게 표시한다."""
    if not panel.buttons:
        return
    x0, y0, x1, y1 = panel_box(panel, img.shape[1::-1])
    img = img[y0:y1, x0:x1]
    fills = img.copy()
    spots = [(b, *(int(v) for v in (b.rect[0] - x0, b.rect[1] - y0, *b.rect[2:]))) for b in panel.buttons]
    for b, x, y, w, h in spots:
        cv2.rectangle(fills, (x, y), (x + w, y + h), b.fill if b.fill else RED if b.active and b.key == "record" else
                      (120, 80, 20) if b.active else (70, 45, 15), -1)
        if b.key in panel.pressed:
            cv2.rectangle(fills, (x, y), (x + int(w * panel.pressed[b.key]), y + h), AMBER, -1)
        if cover is not None:
            cv2.rectangle(cover[y0:y1, x0:x1], (x - 1, y - 1), (x + w + 1, y + h + 1), 255 if b.fill else 235, -1)
    cv2.addWeighted(fills, .75 if cover is None else 1, img, .25 if cover is None else 0, 0, img)
    for b, x, y, w, h in spots:
        if b.fill:                              # 색은 비치지 않게 그대로 보인다
            cv2.rectangle(img, (x, y), (x + w, y + h), b.fill, -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), WHITE if b.key in panel.hover else CYAN,
                      3 if b.key in panel.hover else 1, cv2.LINE_AA)
        # 긴 이름은 버튼 폭에 맞게 줄인다
        text(img, b.label, (x + w / 2, y + h / 2), max(int(min(h * (.6 if b.key in ("fold", "size") else .36), w / max(len(b.label), 1) * 1.05)), 9),
             (30, 30, 30) if b.fill and np.dot(b.fill, (.11, .59, .3)) > 140 else WHITE, True)


def _body(img, body, named=False):
    color = PEOPLE[(body.id - 1) % len(PEOPLE)] if body.chosen else GRAY
    p, ok = body.points[:, :2].astype(int), body.raw.visibility >= VISIBLE
    for a, b in BODY_BONES:
        if ok[a] and ok[b]:
            cv2.line(img, tuple(p[a]), tuple(p[b]), color, 3, cv2.LINE_AA)
    for i in [0, *range(11, 17), *range(23, 33)]:
        if ok[i]:
            cv2.circle(img, tuple(p[i]), 5, WHITE, -1, cv2.LINE_AA)
    if named:
        top = p[ok] if ok.any() else p
        text(img, f"사람 {body.id}" + ("" if body.chosen else " (제외)"), top[top[:, 1].argmin()] - (0, 45), 24, color, True)


def draw(img, scene, hands, info, recording=False, show_help=True, bodies=(), note="", panel=None, picking=False, keep=None, mark="", doll=False, sign=None):
    """img를 직접 고친다. mark: 얼굴이나 몸을 바꾼 화면이라는 표시, doll: 캐릭터를 씌운 화면. 둘 다 바뀐 모습이 잘 보이게 어둡게 하지 않는다."""
    if doll:
        keep = None
    elif mark:
        stamp(img, mark, up=84 if show_help else 40)
    else:
        img[:] = cv2.convertScaleAbs(img, alpha=0.62)
    held = {id(i) for i in scene.grabs.values()}
    hover = {id(scene.item_at(h.cursor)) for h in hands if not h.pinching}
    fills = img.copy()
    for item in scene.items:
        if item.kind != "mesh":
            cv2.fillPoly(fills, [_corners(item)], (70, 45, 15))
    cv2.addWeighted(fills, .55, img, .45, 0, img)
    for item in scene.items:
        color = AMBER if id(item) in held else WHITE if id(item) in hover else CYAN
        if item.kind == "mesh":
            _mesh(img, item, color)
            continue
        if item.kind == "image":
            _picture(img, item, color)
            continue
        cv2.polylines(img, [_corners(item)], True, color, 2, cv2.LINE_AA)
        k = item.scale * scene.h / 720
        cx, cy = item.center
        if item.kind == "clock":
            text(img, time.strftime("%H:%M:%S"), (cx, cy - 8 * k), max(int(40 * k), 8), color, True)
            text(img, time.strftime("%Y-%m-%d"), (cx, cy + 32 * k), max(int(18 * k), 8), WHITE, True)
        else:
            for n, line in enumerate(info):
                text(img, line, (cx, cy + (n - (len(info) - 1) / 2) * 30 * k), max(int(19 * k), 8), WHITE, True)
    _kept(img, keep)
    for b in bodies:
        if b.visible and (not (mark or doll) or picking):
            _body(img, b, len(bodies) > 1 or picking)
            if picking:
                r = int(0.9 * max(shoulder(b.raw), 40))
                cv2.circle(img, tuple(b.points[0, :2].astype(int)), r, GREEN if b.chosen else WHITE, 4 if b.chosen else 2, cv2.LINE_AA)
    if scene.holding_mesh():
        x, y, tw, th = (int(v) for v in scene.trash)
        near = any(scene.in_trash(h.cursor) for h in hands if h.id in scene.grabs)
        cv2.rectangle(img, (x, y), (x + tw, y + th), RED, -1 if near else 2, cv2.LINE_AA)
        text(img, "여기에 놓으면 치우기", (x + tw / 2, y + th / 2), 20, WHITE, True)
    if panel:
        _panel(img, panel)
    _hands(img, hands, bones=not doll)
    _sign(img, hands, sign)
    if recording:
        y = int(panel.bottom if panel else 0) + 24
        cv2.circle(img, (28, y), 9, (50, 50, 240), -1, cv2.LINE_AA)
        text(img, "녹화 중", (46, y - 16), 22)
    if note:
        text(img, note, (img.shape[1] / 2, (panel.bottom if panel else 0) + 24), 20, AMBER, True)
    if show_help:
        for up, line in ((48, "화살표(Tab)로 버튼 펼치기, 접기 · 화살표를 집어 끌면 옮기기 · 엄지+검지로 누르기, 옮기기 · 두 손으로 확대, 회전"),
                         (22, "E 설정 · D 바탕화면 · " + "F 얼굴 변환 · C 몸 변환 · " * settings.LOOKS + "C 캐릭터 · " * (settings.DOLL and not settings.LOOKS) + "W 펜 · X 방금 이상했어 · B 전신 · V 3D 창 · G 로봇 · P 인원 · R 녹화 · O 물체 · S 스캔 · 0 초기화 · H 도움말 · Q 종료")):
            text(img, line, (img.shape[1] / 2, img.shape[0] - up), 17, WHITE, True)
