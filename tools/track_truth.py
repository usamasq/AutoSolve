"""Score tracks against ground truth: triangulate each track with the TRUE cameras
and report its reprojection error. Independent of any solver."""
import json, numpy as np


def projections(gt):
    W, H = gt["width"], gt["height"]
    f = gt["lens"] / gt["sensor_width"] * W
    K = np.array([[f, 0, -W / 2], [0, -f, -H / 2], [0, 0, -1.0]])  # cam looks down -Z, image y down
    P = {}
    for k, m in gt["frames"].items():
        M = np.array(m); R, C = M[:3, :3], M[:3, 3]
        Rt = np.hstack([R.T, (-R.T @ C)[:, None]])
        P[int(k) - 1] = K @ Rt  # video index
    return P


def track_errors(ts, gt, min_frames=6):
    P = projections(gt)
    errs = np.full(ts.count, np.nan)
    for i in range(ts.count):
        idx = np.where(ts.visible[i])[0]
        idx = [t for t in idx if (ts.first_index + t) in P]
        if len(idx) < min_frames:
            continue
        A = []
        for t in idx:
            Pm = P[ts.first_index + t]; x, y = ts.xy[i, t]
            A += [x * Pm[2] - Pm[0], y * Pm[2] - Pm[1]]
        _, _, Vt = np.linalg.svd(np.array(A)); X = Vt[-1]; X = X / X[3]
        e = []
        for t in idx:
            p = P[ts.first_index + t] @ X; e.append(np.linalg.norm(p[:2] / p[2] - ts.xy[i, t]))
        errs[i] = np.sqrt(np.mean(np.square(e)))
    return errs


def summary(errs):
    e = errs[~np.isnan(errs)]
    if not len(e):
        return {"n": 0}
    return {"n": len(e), "median_px": round(float(np.median(e)), 3), "pct_under_1px": round(float((e < 1).mean() * 100), 1),
            "pct_over_5px": round(float((e > 5).mean() * 100), 1)}
