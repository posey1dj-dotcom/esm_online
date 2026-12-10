"""Printable paper sheet with 4 AprilTags (tag36h11 ids 0-3) at the corners, plus the matching `paper.tags_mm` config block.
python tools/make_tags.py --width-mm 210 --height-mm 148 --tag-mm 16 --inset-mm 6 --dpi 600 --out tags_A5.png
Print at 100 % scale (no 'fit to page'), then measure one tag: it must be exactly --tag-mm wide.
Paper frame: origin at the sheet centre, x to the right, y up (as you write), z out of the paper."""
import argparse

import cv2
import numpy as np


def layout(w, h, s, e):
    hx, hy = w / 2, h / 2
    centres = {0: (-hx + e + s / 2, hy - e - s / 2), 1: (hx - e - s / 2, hy - e - s / 2), 2: (hx - e - s / 2, -hy + e + s / 2), 3: (-hx + e + s / 2, -hy + e + s / 2)}
    return {i: [[cx - s / 2, cy + s / 2], [cx + s / 2, cy + s / 2], [cx + s / 2, cy - s / 2], [cx - s / 2, cy - s / 2]] for i, (cx, cy) in centres.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width-mm", type=float, default=210); ap.add_argument("--height-mm", type=float, default=148)
    ap.add_argument("--tag-mm", type=float, default=16); ap.add_argument("--inset-mm", type=float, default=6)
    ap.add_argument("--dpi", type=int, default=600); ap.add_argument("--out", default="tags.png")
    a = ap.parse_args()
    px = a.dpi / 25.4
    W, H = int(round(a.width_mm * px)), int(round(a.height_mm * px))
    img = np.full((H, W), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    L = layout(a.width_mm, a.height_mm, a.tag_mm, a.inset_mm)
    n = int(round(a.tag_mm * px))
    for i, c in L.items():
        u0 = int(round((c[0][0] + a.width_mm / 2) * px)); v0 = int(round((a.height_mm / 2 - c[0][1]) * px))
        img[v0:v0 + n, u0:u0 + n] = cv2.aruco.generateImageMarker(d, i, n, borderBits=1)
    cv2.imwrite(a.out, img)
    print(f"wrote {a.out} ({W} x {H} px at {a.dpi} dpi)\n\nconfig block:\npaper:\n  half_x_mm: {a.width_mm / 2}\n  half_y_mm: {a.height_mm / 2}\n  tags_mm:")
    for i, c in L.items():
        print(f"    {i}: {[[round(x, 2), round(y, 2)] for x, y in c]}")


if __name__ == "__main__":
    main()
