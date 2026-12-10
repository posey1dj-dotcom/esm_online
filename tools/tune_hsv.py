"""Suggest HSV ranges for the two pen bands from a D405 snapshot (saved by the node with save_images_every).
python tools/tune_hsv.py snapshot_d405.jpg --green x y w h --magenta x y w h
(x, y, w, h: a box inside each band in pixels; open the jpg in any viewer to read them.)"""
import argparse

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("--green", type=int, nargs=4, required=True); ap.add_argument("--magenta", type=int, nargs=4, required=True)
    a = ap.parse_args()
    hsv = cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2HSV)
    for name, (x, y, w, h) in (("green", a.green), ("magenta", a.magenta)):
        p = hsv[y:y + h, x:x + w].reshape(-1, 3).astype(float)
        lo, hi = np.percentile(p, 2, 0), np.percentile(p, 98, 0)
        lo = [max(0, int(lo[0] - 8)), max(0, int(lo[1] * 0.7)), max(0, int(lo[2] * 0.6))]
        hi = [min(180, int(hi[0] + 8)), 255, 255]
        print(f"    {name}: [{lo}, {hi}]   # median HSV {np.median(p, 0).astype(int).tolist()}")


if __name__ == "__main__":
    main()
