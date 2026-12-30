"""3D 물체: OBJ 읽기, 단순화, 음영을 넣어 그리기."""
import math
from pathlib import Path

import cv2
import numpy as np

from .places import HOME

MAX_FACES = 3000             # 이보다 복잡하면 실시간으로 그리도록 단순화한다
DEFAULT_COLOR = (0.35, 0.75, 1.0)
OBJECTS = HOME / "objects"


class Mesh:
    """반지름 1인 공 안에 들어가도록 맞춘 삼각형 물체. y가 위쪽."""

    def __init__(self, vertices, faces, colors=None, point_colors=None):
        """point_colors가 있으면(스캔) 면 대신 촘촘한 점으로 그려 사진 색을 살린다."""
        v, f = np.asarray(vertices, float), np.asarray(faces, int).reshape(-1, 3)
        if len(f) == 0 or not np.isfinite(v[f]).all():
            raise ValueError("그릴 수 있는 면이 없습니다.")
        c = np.tile(DEFAULT_COLOR, (len(f), 1)) if colors is None else np.asarray(colors, float)
        used = v[np.unique(f)]
        v = v - (used.min(0) + used.max(0)) / 2
        v = v / max(np.linalg.norm(v[np.unique(f)], axis=1).max(), 1e-12)
        self.dots = None
        if point_colors is not None:
            pc, tri = np.asarray(point_colors, float), v[f]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            vn = np.stack([np.bincount(f.ravel(), np.repeat(n[:, k], 3), len(v)) for k in range(3)], 1)
            n, vn = (a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12) for a in (n, vn))
            self.dots = (np.concatenate([v, tri.mean(1)]), np.concatenate([vn, n]),
                         np.concatenate([pc, pc[f].mean(1)]))
        self.v, self.f, self.c = simplify(v, f, c)
        self._cache = None

    def sprite(self, m, radius):
        """회전 m, 픽셀 반지름으로 그린 (색 그림, 가림막). 자세가 그대로면 다시 그리지 않는다."""
        radius = max(int(radius), 4)
        key = (radius, m.round(4).tobytes())
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        if self.dots:
            self._cache = (key, self._splat(m, radius))
            return self._cache[1]
        n = 2 * radius + 3
        img, mask = np.zeros((n, n, 3), np.uint8), np.zeros((n, n), np.uint8)
        p = self.v @ m.T                          # x 오른쪽, y 위, z 보는 사람 쪽
        k = 1 / (1 - 0.15 * p[:, 2:])             # 약한 원근
        s = (p[:, :2] * k * (1, -1) * radius * 0.86 + n / 2)
        tri = p[self.f]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        # 면의 방향이 뒤집힌 파일도 있으므로 뒷면을 지우지 않고 양면으로 밝힌다
        light = 0.35 + 0.65 * np.abs(normal @ (np.array([0.35, 0.55, 0.76])))
        shade = np.clip(self.c * light[:, None] * 255, 0, 255)[:, ::-1]
        pix = np.round(s[self.f] * 16).astype(np.int32)
        for i in np.argsort(tri[:, :, 2].mean(1)):   # 먼 면부터 덮어 그린다
            color = shade[i].tolist()
            cv2.fillConvexPoly(img, pix[i], color, cv2.LINE_8, 4)
            cv2.fillConvexPoly(mask, pix[i], 255, cv2.LINE_8, 4)
        self._cache = (key, (img, mask))
        return img, mask


    def _splat(self, m, radius):
        r = min(radius, 120)                      # 점 간격에 맞는 크기로 그린 뒤 늘린다
        n = 2 * r + 3
        p, nr, c = self.dots
        q, z = p @ m.T, nr @ m[2]
        front = z > 0
        q, z, c = q[front], z[front], c[front]
        k = 1 / (1 - 0.15 * q[:, 2:])
        i = np.round(q[:, :2] * k * (1, -1) * r * 0.86 + n / 2).astype(int)
        order = np.argsort(q[:, 2])
        i = i[order]
        col = np.clip(c[order] * (0.6 + 0.4 * z[order, None]) * 255, 0, 255).astype(np.uint8)[:, ::-1]
        img, mask = np.zeros((n, n, 3), np.uint8), np.zeros((n, n), np.uint8)
        for d in ((1, 1), (1, 0), (0, 1), (0, 0)):
            a = np.clip(i + d, 0, n - 1)
            img[a[:, 1], a[:, 0]], mask[a[:, 1], a[:, 0]] = col, 255
        if r < radius:
            big = (2 * radius + 3,) * 2
            img = cv2.resize(img, big, interpolation=cv2.INTER_LINEAR)
            mask = np.where(cv2.resize(mask, big, interpolation=cv2.INTER_LINEAR) > 200, 255, 0).astype(np.uint8)
        return img, mask


def simplify(v, f, c):
    """가까운 점을 격자로 묶어 면 수를 줄인다."""
    grid = 64
    out = v, f, c
    while len(out[1]) > MAX_FACES and grid >= 4:
        cell = np.floor((v + 1) / 2 * grid).astype(int)
        _, idx = np.unique(cell, axis=0, return_inverse=True)
        idx = idx.reshape(-1)
        count = np.bincount(idx)
        nv = np.stack([np.bincount(idx, v[:, k]) / count for k in range(3)], 1)
        nf = idx[f]
        ok = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
        _, first = np.unique(np.sort(nf[ok], 1), axis=0, return_index=True)
        if len(first):
            out = nv, nf[ok][first], c[ok][first]
        grid = int(grid * 0.75)
    return out


def cube():
    v = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return Mesh(v, [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def _materials(path):
    colors, name = {}, None
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            w = line.split()
            if len(w) > 1 and w[0] == "newmtl":
                name = line.split(None, 1)[1].strip()
            elif len(w) >= 4 and w[0] == "Kd" and name:
                colors[name] = tuple(float(x) for x in w[1:4])
    except (OSError, ValueError):
        pass
    return colors


def load_obj(path):
    path = Path(path)
    v, f, c, colors, color, points = [], [], [], {}, DEFAULT_COLOR, []
    with open(path, encoding="utf-8", errors="replace") as file:
        for n, line in enumerate(file, 1):
            w = line.split()
            if not w:
                continue
            try:
                if w[0] == "v":
                    v.append((float(w[1]), float(w[2]), float(w[3])))
                    if len(w) >= 7:         # 점마다 색이 있는 파일(스캔 결과)
                        points.append((float(w[4]), float(w[5]), float(w[6])))
                elif w[0] == "f":
                    ids = [int(x.split("/")[0]) for x in w[1:]]
                    ids = [i - 1 if i > 0 else len(v) + i for i in ids]
                    if any(not 0 <= i < len(v) for i in ids):
                        raise ValueError
                    for k in range(1, len(ids) - 1):
                        f.append((ids[0], ids[k], ids[k + 1]))
                        c.append(color)
                elif w[0] == "mtllib":
                    # 물체 폴더 안의 파일만 읽는다
                    colors.update(_materials(path.parent / Path(line.split(None, 1)[1].strip()).name))
                elif w[0] == "usemtl":
                    color = colors.get(line.split(None, 1)[1].strip(), DEFAULT_COLOR)
            except (ValueError, IndexError):
                raise ValueError(f"{path.name} {n}번째 줄을 읽을 수 없습니다.") from None
    if not f:
        raise ValueError(f"{path.name}에 면이 없습니다.")
    return Mesh(v, f, c, points if len(points) == len(v) else None)


def available(folder=OBJECTS):
    """메뉴에 보일 (이름, 파일). 기본 큐브의 파일은 None."""
    found = sorted((p for p in Path(folder).glob("*") if p.suffix.lower() == ".obj"), key=lambda p: p.name.lower())
    return [("큐브", None)] + [(p.stem, p) for p in found]


def orientation(item):
    """끌어서 굴린 정도와 두 손 회전을 합친 자세."""
    ay, ax, az = item.spin[0] + .6, item.spin[1] + .5, -item.angle
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return rz @ rx @ ry
