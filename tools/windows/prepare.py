"""exe를 만들기 전에 준비할 것: 아이콘(.ico)과 물체를 오려 내는 모델. GitHub의 윈도우 컴퓨터에서 돈다."""
import hashlib
import sys
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent.parent
BUILD, MODEL = ROOT / "build", ROOT / "models/sam2.1-tiny"
FROM = "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/b9034919d2d898944252ac8984061e0efa48ed21/onnx/"
FILES = {"prompt_encoder_mask_decoder.onnx": "874414704c5d686db7d206a35f6e15d26563d50c8c4468fccc6739bd7e491dcf",
         "prompt_encoder_mask_decoder.onnx_data": "e9874d900dd4134ed60eab1e97910327c2419e0b2954485d8fd6e7f1a1470f47",
         "vision_encoder.onnx": "4f30aacd3aaefbca81a0b7fe4c1fc96345570ea0a6f80ced599493d1b3be2e8c",
         "vision_encoder.onnx_data": "e83df9866a5afe68ea7f0f721f18f65137fc3acbf0da1c74e946d363e09c69cc"}


def icon():
    """handdesk.svg와 같은 그림. 크게 그려 줄인다."""
    k, img = 4, Image.new("RGBA", (1024, 1024))
    d, skin, blue = ImageDraw.Draw(img), "#f3e9dc", "#38d6e8"
    d.rounded_rectangle([8 * k, 8 * k, 248 * k, 248 * k], 54 * k, fill="#17294a")
    for wide, *at in ((25, 132, 134, 128, 58), (24, 160, 136, 166, 66), (21, 186, 146, 200, 90), (24, 108, 142, 92, 104, 70, 100), (25, 116, 192, 78, 160, 62, 126)):
        at = [(x * k, y * k) for x, y in zip(at[::2], at[1::2])]
        d.line(at, fill=skin, width=wide * k, joint="curve")
        for x, y in at:
            d.ellipse([x - wide * k / 2, y - wide * k / 2, x + wide * k / 2, y + wide * k / 2], fill=skin)
    d.polygon([(x * k, y * k) for x, y in ((97, 126), (114, 122), (184, 128), (197, 134), (197, 150), (188, 194), (176, 214), (156, 220), (138, 220), (118, 214), (108, 202), (92, 176))], fill=skin)
    d.ellipse([35 * k, 85 * k, 85 * k, 135 * k], outline=blue, width=9 * k)
    d.ellipse([52 * k, 102 * k, 68 * k, 118 * k], fill=blue)
    img.resize((256, 256), Image.LANCZOS).save(BUILD / "handdesk.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])


def model():
    MODEL.mkdir(parents=True, exist_ok=True)
    for name, want in FILES.items():
        if not (MODEL / name).exists():
            (MODEL / name).write_bytes(urllib.request.urlopen(FROM + name, timeout=300).read())
        got = hashlib.sha256((MODEL / name).read_bytes()).hexdigest()
        if got != want:
            sys.exit(f"{name}: 받은 파일이 다릅니다({got})")


if __name__ == "__main__":
    BUILD.mkdir(exist_ok=True)
    icon()
    if "--icon" not in sys.argv:
        model()
