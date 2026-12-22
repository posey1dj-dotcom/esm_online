"""Evidence for a stop: the camera pictures at the moment of the alarm, marked, with the numbers that caused it and the seconds before it.

<log_dir>/<episode>_evidence/<nn>_<cause>/
  alarm.jpg        left: the camera picture as it was; right: the same picture with what was expected and what was measured
  second_look.jpg  the same after the pen has been lifted (missing ink only)
  raw_<camera>.png the full pictures of that moment, unmarked
  before.mp4       the last seconds before the alarm
  evidence.json    time, cause, numbers, file names"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import cv2
import numpy as np

FONT = Path(__file__).resolve().parents[1] / "executor" / "franka_cost_layers" / "data" / "fonts" / "LXGWWenKai-Regular.ttf"
CAUSE = {"no_ink": "笔碰着纸，但没有墨", "no_contact": "笔没有碰到纸", "misplaced": "墨写在了别处", "paper_moved": "纸动了", "pen_moved": "笔在手里动了", "pen_tilted": "笔抓歪了",
         "not_visible": "相机看不见"}
RED, GREEN, BLUE, YELLOW = (40, 40, 230), (60, 190, 60), (230, 140, 40), (0, 210, 255)      # BGR


def text(img, lines, size=26):
    """Text band above the picture (Chinese if the font file is there)."""
    h = int((size + 10) * len(lines) + 14); band = np.full((h, img.shape[1], 3), 30, np.uint8)
    try:
        from PIL import Image, ImageDraw, ImageFont
        f = ImageFont.truetype(str(FONT), size); im = Image.fromarray(band[:, :, ::-1]); d = ImageDraw.Draw(im)
        for i, s in enumerate(lines):
            d.text((14, 7 + i * (size + 10)), s, font=f, fill=(255, 255, 255))
        band = np.asarray(im)[:, :, ::-1].copy()
    except (ImportError, OSError):
        for i, s in enumerate(lines):
            cv2.putText(band, s.encode("ascii", "replace").decode(), (14, 30 + i * (size + 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def crop_box(uv, shape, pad, min_w=420, aspect=1.35):
    """A box around image points, with some surroundings, inside the picture."""
    lo, hi = uv.min(0) - pad, uv.max(0) + pad; c = (lo + hi) / 2; w = max(hi[0] - lo[0], (hi[1] - lo[1]) * aspect, min_w); h = w / aspect
    H, W = shape[:2]; w, h = min(w, W), min(h, H)
    x0, y0 = int(np.clip(c[0] - w / 2, 0, W - w)), int(np.clip(c[1] - h / 2, 0, H - h))
    return x0, y0, x0 + int(w), y0 + int(h)


def side_by_side(rgb, box, draw, lines, width=900):
    """Unmarked crop | marked crop, enlarged to the same width. draw(img, f) marks the right one; f maps picture points to crop points."""
    x0, y0, x1, y1 = box; k = width / (x1 - x0)
    raw = cv2.resize(cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC); mark = raw.copy()
    draw(mark, lambda p: tuple(int(round(v)) for v in ((np.asarray(p, float) - [x0, y0]) * k)))
    return text(np.hstack([raw, np.full((raw.shape[0], 8, 3), 30, np.uint8), mark]), lines)


class Recorder:
    def __init__(self, root, seconds=4.0, rate=10.0, scale=0.5):
        self.root, self.rate, self.scale, self.n = Path(root), rate, scale, 0
        self.buf = collections.deque(maxlen=int(seconds * rate)); self.dir, self.doc = None, None

    def add(self, t, images):
        """Every frame: keep small compressed pictures of the last seconds."""
        self.buf.append((t, {n: cv2.imencode(".jpg", cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])[1] for n, rgb in images.items()}))

    def open(self, t, cause, images, clip_cam, info):
        self.n += 1; self.dir = self.root / f"{self.n:02d}_{cause}"; self.dir.mkdir(parents=True, exist_ok=True)
        self.doc = {"t": round(float(t), 2), "cause": cause, "meaning": CAUSE.get(cause, cause), **info, "files": []}
        for n, rgb in images.items():
            self._img(f"raw_{n}.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        fr = [cv2.imdecode(b[clip_cam], cv2.IMREAD_COLOR) for _, b in self.buf if clip_cam in b]
        if len(fr) >= 3:
            vw = cv2.VideoWriter(str(self.dir / "before.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), self.rate, (fr[0].shape[1], fr[0].shape[0]))
            for f in fr:
                vw.write(f)
            vw.release(); self.doc["files"].append("before.mp4")
        self.save()
        return self.dir

    def _img(self, name, img):
        if not cv2.imwrite(str(self.dir / name), img):
            raise OSError(f"cannot write {self.dir / name}")
        self.doc["files"].append(name)

    def add_image(self, name, img, **info):
        self._img(name, img); self.doc.update(info); self.save()
        return str(self.dir / name)

    def save(self):
        (self.dir / "evidence.json").write_text(json.dumps(self.doc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
