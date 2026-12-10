"""Printable ChArUco board for the camera extrinsic calibration.
python tools/make_board.py --squares 7 5 --square-mm 30 --marker-mm 22 --dpi 600 --out board.png
Print at 100 %, glue flat on a rigid plate, measure one square and pass the measured size to collect_calib.py."""
import argparse

import cv2


def board(sx, sy, sq, mk):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    return cv2.aruco.CharucoBoard((sx, sy), sq / 1000.0, mk / 1000.0, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--squares", type=int, nargs=2, default=[7, 5]); ap.add_argument("--square-mm", type=float, default=30)
    ap.add_argument("--marker-mm", type=float, default=22); ap.add_argument("--dpi", type=int, default=600); ap.add_argument("--out", default="board.png")
    a = ap.parse_args()
    b = board(*a.squares, a.square_mm, a.marker_mm)
    px = a.dpi / 25.4
    img = b.generateImage((int(a.squares[0] * a.square_mm * px), int(a.squares[1] * a.square_mm * px)))
    cv2.imwrite(a.out, img); print("wrote", a.out)


if __name__ == "__main__":
    main()
