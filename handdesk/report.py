"""이상했던 때를 개발자에게 알리는 글을 만든다. 규칙으로만 쓰며 인공지능을 쓰지 않는다.

앱은 아무것도 보내지 않는다. 보낼 글과 그때 찍은 화면을 브라우저에 보여 주고, 사용자가 읽고 고친 뒤 동의하면 GitHub의 비공개 신고 화면을 연다.
찍은 화면은 파일로 쓰지 않는다. 이 컴퓨터에서만 열리는 주소로 메모리에서 바로 보여 주고, 사용자가 넣겠다고 할 때만 복사하거나 받게 한다.
일반 이슈는 누구나 볼 수 있어서 쓰지 않는다. 비공개 신고의 글은 올린 사람과 저장소 주인만 본다. 공개 저장소에 붙인 파일은 주소를 알면 로그인하지 않아도 열린다(GitHub 문서).
"""
import base64
import html
import json
import platform
import secrets
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2

from .moment import read, story
from .notice import short

REPO = "Onbeom/HandDesk"
WHERE = f"https://github.com/{REPO}/security/advisories/new"
OPEN = 600.0            # 알리는 화면을 이만큼(초) 열어 둔다. 이미 뜬 화면은 그 뒤에도 그대로 쓸 수 있다
KINDS = ["저절로 눌렸다", "눌러도 안 눌렸다", "끌기가 끊겼다", "스크롤이 이상했다", "포인터가 튀거나 여럿이었다", "손을 못 알아봤다", "느리거나 끊겼다", "그 밖"]


def noticed(data):
    """기록에서 눈에 띄는 것들. 짐작이 아니라 센 것만 적는다."""
    rows = data["hands"]
    span, out = max(rows[-1][0] - rows[0][0], 1e-6), []
    seen = [sum(bool(x[-1]) for x in hands) for _, _, hands in rows]
    found = [len(f) for _, f in data["frames"]]
    out.append(f"{span:.0f}초 동안 {len(rows)}장면(1초에 {len(rows) / span:.0f}장면), 손이 보인 장면 {100 * sum(n > 0 for n in found) // len(found)}%")
    gone = sum(a > 0 and b == 0 for a, b in zip(found, found[1:]))
    if gone:
        out.append(f"보이던 손을 놓친 것 {gone}번")
    if any(n > 1 for n in seen):
        out.append(f"포인터가 둘 이상이던 장면 {100 * sum(n > 1 for n in seen) // len(seen)}%")
    did = Counter(v[1] for _, kind, *v in data["did"] if kind == "button" and v[0])
    words = {1: "왼쪽 누름", 3: "오른쪽 누름", 4: "휠 위", 5: "휠 아래"}
    if did:
        out.append("한 일: " + ", ".join(f"{words.get(k, f'버튼 {k}')} {n}번" for k, n in sorted(did.items())))
    short, since = 0, {}
    for t, _, hands in rows:
        for i, _, _, *on, _ in hands:
            if any(on):
                since.setdefault(i, t)
            elif i in since:
                short += t - since.pop(i) < 0.08
    if short:
        out.append(f"0.08초보다 짧게 붙은 것 {short}번(잘못 알아본 것일 수 있음)")
    if len(rows) / span < 15:
        out.append("장면이 1초에 15번보다 적음(컴퓨터가 바쁘거나 카메라가 느림)")
    return out


def words(data, info):
    """(제목, 본문). 폴더 이름이나 사용자 이름은 넣지 않는다."""
    lines = [s for s in story(data) if s[0] > -12][-60:]
    doing = data["hands"][-1][1]
    text = ["### 컴퓨터와 설정", *(f"- {k}: {v}" for k, v in info.items()), f"- 하던 것: {doing}", f"- 누르기 설정: {data['touch']}, 화면 {data['size'][0]}x{data['size'][1]}", "",
            "### 자동으로 센 것 (지난 30초)", *(f"- {s}" for s in noticed(data)), "",
            "### 마지막 12초", "```", *(f"{t:7.2f}초  {s}" for t, s in lines), "```"]
    return f"[이상 동작] {doing}", "\n".join(text)


def system():
    return f"{platform.system()} {platform.release()}" if platform.system() != "Linux" else platform.freedesktop_os_release().get("PRETTY_NAME", "Linux")


PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>HandDesk 이상 동작 알리기</title>
<style>body{font:16px/1.6 system-ui,sans-serif;max-width:820px;margin:32px auto;padding:0 20px;color:#1c2733;background:#f7f9fb}
h1{font-size:24px}textarea{width:100%;box-sizing:border-box;font:13px/1.5 monospace;padding:10px;border:1px solid #b8c4d0;border-radius:8px}
label{display:inline-block;margin:4px 14px 4px 0}section{background:#fff;border:1px solid #dbe3ea;border-radius:10px;padding:16px 20px;margin:16px 0}
button{font:inherit;font-weight:600;padding:12px 22px;border:0;border-radius:8px;background:#0b6bcb;color:#fff}button:disabled{background:#a9b6c2}
img{max-width:100%;border:1px solid #b8c4d0;border-radius:8px}</style>
<h1>이상했던 일 알리기</h1>
<p><b>아직 아무것도 보내지 않았습니다.</b> 아래를 읽고 고친 뒤, 동의하면 GitHub의 비공개 신고 화면이 열립니다. 거기서 직접 올려야 전해집니다. GitHub 계정이 필요합니다.</p>
<section><h2>무엇이 이상했나요?</h2><div id="kinds"></div><textarea id="own" rows="3" placeholder="하려던 것과 실제로 일어난 일을 적어 주세요"></textarea></section>
<section><h2>함께 보낼 글 (고치거나 지울 수 있습니다)</h2><textarea id="body" rows="18"></textarea></section>
<section id="shot" hidden><h2>그때의 화면도 넣을까요?</h2>
<p>X를 누른 순간의 화면을 한 장 찍었습니다. <b>이 사진은 저장하지 않았습니다.</b> 넣지 않으면 그대로 사라집니다. 얼굴이나 다른 창의 내용이 담겨 있을 수 있으니 보고 정하세요.</p>
<img id="picture" alt="X를 누른 순간의 화면"><br><label><input type="checkbox" id="with"> <b>이 사진도 넣겠습니다</b></label></section>
<section><h2>더 보여 줄 사진이나 영상이 있나요?</h2>
<p>있으면 함께 보내 주세요. 이상한 모습이 담긴 30초 안쪽의 짧은 영상이면 까닭을 찾기 좋습니다. 다음에 열리는 신고 화면의 내용 칸에 파일을 끌어다 놓으면 됩니다(사진과 영상 하나에 10MB까지. PNG, JPG, GIF, MP4, MOV, WebM). 신고 화면이 받지 않으면 글만 보내도 됩니다.</p>
<p>손 움직임 기록도 붙일 수 있습니다: <code>__MOMENT__</code> (지난 30초의 손 관절 자리와 앱이 한 일. 영상은 없습니다)</p>
<p><b>붙인 사진과 파일은 글과 달리, 그 파일의 주소를 아는 사람이면 누구나 볼 수 있습니다.</b></p></section>
<section><label><input type="checkbox" id="yes"> 위의 글과 내가 고른 사진, 파일을 <b>저장소 주인에게</b> 보내는 데 동의합니다. 올린 글은 나와 저장소 주인만 볼 수 있고, GitHub에 저장됩니다.</label><br><br>
<button id="go" disabled>글을 복사하고 비공개 신고 화면 열기</button>
<div id="next" hidden><p>글을 복사했습니다. 열린 화면에서 이어서 해 주세요.</p><ol>
<li>제목 칸: <code id="title"></code></li><li>내용 칸: 붙여넣기(Ctrl+V)</li>
<li id="paste" hidden>이 화면으로 돌아와 <button id="copy">사진 복사하기</button> 를 누르고, 내용 칸에 다시 붙여넣기(Ctrl+V). 안 되면 <a id="get" download="handdesk.png">사진을 파일로 받아</a> 끌어다 놓으세요. <span id="said"></span></li>
<li>더 보여 줄 사진이나 영상이 있으면 내용 칸에 끌어다 놓기</li><li>맨 아래의 <b>Submit report</b> 누르기. 꼭 적어야 하는 칸이 더 있으면 "위와 같음"이라고 적으면 됩니다.</li></ol></div></section>
<script>const D=__DATA__,$=i=>document.getElementById(i);
$("body").value=D.text;$("title").textContent=D.title;
for(const k of D.kinds){const l=document.createElement("label"),c=document.createElement("input");c.type="checkbox";c.value=k;l.append(c," "+k);$("kinds").append(l)}
$("yes").onchange=e=>$("go").disabled=!e.target.checked;
$("go").onclick=()=>{const k=[...document.querySelectorAll("#kinds input:checked")].map(c=>c.value).join(", ");
const t=document.createElement("textarea");t.value="### 이상했던 것\\n"+(k?"- "+k+"\\n":"")+$("own").value+"\\n\\n"+$("body").value;document.body.append(t);t.select();document.execCommand("copy");t.remove();
$("paste").hidden=!$("with").checked;$("next").hidden=false;window.open(D.where,"_blank","noopener")};
const shot=()=>new Blob([Uint8Array.from(atob(D.picture),c=>c.charCodeAt(0))],{type:"image/png"});
if(D.picture){$("picture").src="data:image/png;base64,"+D.picture;$("get").href=URL.createObjectURL(shot());$("shot").hidden=false}
$("with").onchange=e=>$("paste").hidden=!e.target.checked;
$("copy").onclick=async()=>{try{await navigator.clipboard.write([new ClipboardItem({"image/png":shot()})]);$("said").textContent="복사했습니다."}
catch(e){$("said").textContent="이 브라우저에서는 복사가 안 됩니다. 파일로 받아 주세요."}};</script></html>
"""


def make(path, info, picture=None):
    """저장한 순간(path)을 알리는 화면의 글(HTML). picture: 그때의 화면(BGR). 파일로 쓰지 않고 이 글 안에만 담는다."""
    title, text = words(read(path), info)
    data = dict(title=title, text=text, kinds=KINDS, where=WHERE)
    if picture is not None:
        if picture.shape[1] > 1920:             # 큰 화면은 GitHub가 받는 크기(10MB)를 넘을 수 있다
            picture = cv2.resize(picture, (1920, round(picture.shape[0] * 1920 / picture.shape[1])), interpolation=cv2.INTER_AREA)
        ok, png = cv2.imencode(".png", picture)
        if ok:
            data["picture"] = base64.b64encode(png).decode()
    return PAGE.replace("__MOMENT__", html.escape(short(path))).replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))


def serve(page, seconds=OPEN):
    """알리는 화면을 이 컴퓨터에서만 열리는 주소로 잠시 보여 준다. 파일로 쓰면 찍은 화면이 디스크에 남기 때문이다. 주소는 짐작할 수 없게 매번 새로 만든다.
    그래도 이 컴퓨터의 다른 사용자가 브라우저를 띄운 명령줄에서 주소를 볼 수 있으므로, 처음 연 브라우저에만 쿠키를 주고 그 뒤로는 그 쿠키가 있어야 보여 준다."""
    way, key, body, first = f"/{secrets.token_urlsafe(24)}", f"handdesk={secrets.token_urlsafe(24)}", page.encode("utf-8"), threading.Lock()
    gone = '<!doctype html><meta charset="utf-8"><p>이 화면은 닫혔습니다. 앱에서 "방금 이상했어"(X)를 다시 눌러 주세요.</p>'.encode("utf-8")

    class Answer(BaseHTTPRequestHandler):
        def do_GET(self):
            mine = self.path == way and self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}" \
                and (key in self.headers.get("Cookie", "").split("; ") or first.acquire(blocking=False))
            said = body if mine else gone
            self.send_response(200 if mine else 404)
            for k, v in {"Content-Type": "text/html; charset=utf-8", "Content-Length": str(len(said)), "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
                         "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
                         "Content-Security-Policy": "default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'"}.items():
                self.send_header(k, v)
            if mine:
                self.send_header("Set-Cookie", f"{key}; Path={way}; HttpOnly; SameSite=Strict")
            self.end_headers()
            self.wfile.write(said)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    server.daemon_threads = True

    def run():
        timer = threading.Timer(seconds, server.shutdown)
        timer.daemon = True
        timer.start()
        with server:
            server.serve_forever()
    threading.Thread(target=run, name="report", daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}{way}"
