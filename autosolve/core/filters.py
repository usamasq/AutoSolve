# SPDX-License-Identifier: GPL-3.0-or-later
"""Backend-independent track filters. Every tracker's output passes through these
before it reaches Blender, so AI and classical trackers get the same cleanup."""
import numpy as np
from .tracks import TrackSet


def epipolar_filter(ts: TrackSet, gap=6, step=3, thresh_px=1.0, min_points=16):
    """Cut tracks where they stop agreeing with a rigid scene.

    For frame pairs (t, t+gap) a fundamental matrix is fitted with RANSAC on every
    point visible in both. A point that is an outlier ends its track at t
    (everything after is dropped). This removes points on moving objects,
    occlusion edges ('T-junctions'), reflections and tracker slips.
    """
    import cv2
    vis = ts.visible.copy()
    N, T = vis.shape
    for t in range(0, max(1, T - gap), step):
        both = np.where(vis[:, t] & vis[:, t + gap])[0]
        if len(both) < min_points:
            continue
        p0 = ts.xy[both, t].astype(np.float32); p1 = ts.xy[both, t + gap].astype(np.float32)
        F, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, thresh_px, 0.999)
        if F is None or mask is None:
            continue
        bad = both[mask.ravel() == 0]
        vis[bad, t + 1:] = False
    out = TrackSet(ts.xy, vis, ts.width, ts.height, ts.first_index, ts.source, dict(ts.meta))
    out.meta["epipolar_cut"] = int((ts.visible.sum(1) != vis.sum(1)).sum())
    return out


def best_tracks(ts: TrackSet, max_tracks=160, grid=(4, 3), min_frames=8):
    """Keep at most max_tracks, preferring long tracks, spread over a grid of
    screen regions so one textured area can't take the whole budget."""
    ts = ts.drop_short(min_frames)
    if ts.count <= max_tracks:
        return ts
    life = ts.lifespans()
    # region of each track = where it is in its middle visible frame
    mid = np.array([np.where(v)[0][len(np.where(v)[0]) // 2] for v in ts.visible])
    p = ts.xy[np.arange(ts.count), mid]
    gx, gy = grid
    cell = (np.clip((p[:, 0] / ts.width * gx).astype(int), 0, gx - 1) * gy
            + np.clip((p[:, 1] / ts.height * gy).astype(int), 0, gy - 1))
    order = {c: list(np.where(cell == c)[0][np.argsort(-life[cell == c])]) for c in np.unique(cell)}
    chosen = []
    while len(chosen) < max_tracks and any(order.values()):
        for c in list(order):
            if order[c]:
                chosen.append(order[c].pop(0))
                if len(chosen) >= max_tracks:
                    break
    mask = np.zeros(ts.count, bool); mask[chosen] = True
    return ts.keep(mask)
