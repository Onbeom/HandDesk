"""이상했던 때를 개발자에게 알리는 글을 만든다. 규칙으로만 쓰며 인공지능을 쓰지 않는다.

앱은 아무것도 보내지 않는다. 보낼 글을 브라우저에 보여 주고, 사용자가 읽고 고친 뒤 동의하면 GitHub의 비공개 신고 화면을 연다.
일반 이슈는 누구나 볼 수 있어서 쓰지 않는다. 비공개 신고의 글은 올린 사람과 저장소 주인만 본다. 공개 저장소에 붙인 파일은 주소를 알면 로그인하지 않아도 열린다(GitHub 문서).
"""
import html
import json
import platform
from collections import Counter

from .moment import read, story

REPO = "Onbeom/HandDesk"
WHERE = f"https://github.com/{REPO}/security/advisories/new"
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
<section><h2>붙이고 싶을 때만: 파일</h2>
<p>글만 보내도 됩니다. 신고 화면에 끌어다 놓아 붙일 수 있고(받지 않을 수도 있습니다), 이 화면과 같은 폴더에 있습니다. <b>붙인 파일은 글과 달리, 그 파일의 주소를 아는 사람이면 누구나 볼 수 있습니다.</b></p>
<ul><li><code>__MOMENT__</code>: 지난 30초의 손 관절 자리와 앱이 한 일. 영상은 없습니다.</li>__PICTURE__</ul></section>
<section><label><input type="checkbox" id="yes"> 위 글을 <b>저장소 주인에게</b> 보내는 데 동의합니다. 올린 글은 나와 저장소 주인만 볼 수 있고, GitHub에 저장됩니다.</label><br><br>
<button id="go" disabled>글을 복사하고 비공개 신고 화면 열기</button><p id="next" hidden>글을 복사했습니다. 열린 화면의 제목 칸에는 <code id="title"></code>, 내용 칸에는 붙여넣기(Ctrl+V)를 하고 맨 아래의 <b>Submit report</b>를 누르세요. 꼭 적어야 하는 칸이 더 있으면 "위와 같음"이라고 적으면 됩니다.</p></section>
<script>const D=__DATA__,$=i=>document.getElementById(i);
$("body").value=D.text;$("title").textContent=D.title;
for(const k of D.kinds){const l=document.createElement("label"),c=document.createElement("input");c.type="checkbox";c.value=k;l.append(c," "+k);$("kinds").append(l)}
$("yes").onchange=e=>$("go").disabled=!e.target.checked;
$("go").onclick=()=>{const k=[...document.querySelectorAll("#kinds input:checked")].map(c=>c.value).join(", ");
const t=document.createElement("textarea");t.value="### 이상했던 것\\n"+(k?"- "+k+"\\n":"")+$("own").value+"\\n\\n"+$("body").value;document.body.append(t);t.select();document.execCommand("copy");t.remove();
$("next").hidden=false;window.open(D.where,"_blank","noopener")};</script></html>
"""


def make(path, info, picture=None):
    """저장한 순간(path)을 알리는 화면을 그 옆에 만들고 자리를 돌려준다. picture: 함께 붙일 수 있는 화면 사진."""
    title, text = words(read(path), info)
    data = json.dumps(dict(title=title, text=text, kinds=KINDS, where=WHERE), ensure_ascii=False).replace("<", "\\u003c")
    shown = f"<li><code>{html.escape(picture.name)}</code>: 그때의 화면. <b>얼굴이나 다른 창의 내용이 담겨 있을 수 있으니 보고 정하세요.</b><br><img src=\"{html.escape(picture.name)}\" alt=\"그때의 화면\"></li>" if picture else ""
    out = path.with_name(path.name.removesuffix(".json.gz") + ".html")
    out.write_text(PAGE.replace("__MOMENT__", html.escape(path.name)).replace("__PICTURE__", shown).replace("__DATA__", data), encoding="utf-8")
    return out
