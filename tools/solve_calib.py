"""Solve the camera extrinsics from collect_calib.py samples and merge them into extrinsics.yaml.
python tools/solve_calib.py --samples samples_d405.npz --out extrinsics.yaml      (D405, eye-in-hand -> T_ee_d405)
python tools/solve_calib.py --samples samples_zed.npz  --out extrinsics.yaml      (ZED, eye-to-hand  -> T_base_zed)
Reports the consistency of the result: the fixed board's pose in the base frame (D405) / the board's pose in the EE frame (ZED)
recomputed from every sample; its spread is roughly the calibration error. The monitor needs ~1 mm / 0.1 deg (R44: with 2 mm /
0.2 deg on the ZED the two cameras' ink maps were ~3.5 mm apart)."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


def T(R, t):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = np.ravel(t); return M


def _log(R):
    return cv2.Rodrigues(R)[0].ravel()


def solve_axxb(As, Bs):
    """Park & Martin (1994) closed form for A_i X = X B_i (4x4 relative motions)."""
    M = sum(np.outer(_log(B[:3, :3]), _log(A[:3, :3])) for A, B in zip(As, Bs))
    w, V = np.linalg.eigh(M.T @ M)
    R = V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-12))) @ V.T @ M.T
    U, _, Wt = np.linalg.svd(R); R = U @ Wt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1; R = U @ Wt
    C = np.concatenate([A[:3, :3] - np.eye(3) for A in As]); d = np.concatenate([R @ B[:3, 3] - A[:3, 3] for A, B in zip(As, Bs)])
    t = np.linalg.lstsq(C, d, rcond=None)[0]
    return T(R, t)


def spread(Ts):
    p = np.array([X[:3, 3] for X in Ts]); R0 = Ts[0][:3, :3]
    ang = [np.degrees(np.linalg.norm(cv2.Rodrigues(R0.T @ X[:3, :3])[0])) for X in Ts]
    return float(np.linalg.norm(p - p.mean(0), axis=1).max() * 1000), float(np.std(ang)), float(np.max(ang))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--samples", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = np.load(a.samples); cam = str(S["camera"]); mount = str(S["mount"]) if "mount" in S.files else ("ee" if cam == "d405" else "base")
    R_ee, t_ee, R_cb, t_cb = S["R_ee"], S["t_ee"], S["R_cb"], S["t_cb"]
    print(f"{len(R_ee)} samples, PnP reprojection median {np.median(S['err_px']):.2f} px")
    E = [T(Re, te) for Re, te in zip(R_ee, t_ee)]; Cb = [T(Rc, tc) for Rc, tc in zip(R_cb, t_cb)]
    pairs = [(i, j) for i in range(len(E)) for j in range(i + 1, len(E))]
    if mount == "ee":                                   # eye-in-hand: T_base_ee_i X T_cam_board_i = const  ->  A X = X B
        As = [np.linalg.inv(E[j]) @ E[i] for i, j in pairs]; Bs = [Cb[j] @ np.linalg.inv(Cb[i]) for i, j in pairs]
        X = solve_axxb(As, Bs); key = f"T_ee_{cam}"
        chk = [E[i] @ X @ Cb[i] for i in range(len(E))]; what = "board in base"
    else:                                               # eye-to-hand: T_base_ee_i Z = Y T_cam_board_i  ->  A Y = Y B
        As = [E[j] @ np.linalg.inv(E[i]) for i, j in pairs]; Bs = [Cb[j] @ np.linalg.inv(Cb[i]) for i, j in pairs]
        X = solve_axxb(As, Bs); key = f"T_base_{cam}"
        chk = [np.linalg.inv(E[i]) @ X @ Cb[i] for i in range(len(E))]; what = "board in EE"
    dmax, astd, amax = spread(chk)
    print(f"{key} =\n{np.round(X, 5)}\nconsistency ({what}): position spread max {dmax:.2f} mm, rotation std {astd:.3f} deg, max {amax:.3f} deg")
    out = Path(a.out); d = yaml.safe_load(out.read_text()) if out.exists() else {}
    d[key] = X.tolist(); d[f"{key}_check"] = {"pos_spread_max_mm": dmax, "rot_std_deg": astd, "n": int(len(R_ee)), "method": "Park-Martin, all pairs"}
    out.write_text(yaml.safe_dump(d)); print("written", out)


if __name__ == "__main__":
    main()
