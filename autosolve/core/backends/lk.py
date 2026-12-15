# SPDX-License-Identifier: GPL-3.0-or-later
"""Dense-ish feature tracking with OpenCV pyramidal Lucas-Kanade.

Fast CPU baseline that runs inside Blender via the bundled opencv wheel
(Apache-2.0). It is also the reference for the AI backends: same inputs,
same TrackSet output, so the benchmark compares them like for like.
"""
import numpy as np
from ..tracks import TrackSet


def track(reader, grid=(8, 5), per_cell=6, min_distance=12, quality=0.005,
          win=21, levels=4, fb_max=0.8, progress=None, exclude=None):
    """exclude(t) -> uint8 image at tracking size, 255 where tracking is not allowed
    (masks, see masks.Excluder), or None. No new tracks start there, and a track that
    goes in ends."""
    import cv2
    W, H = reader.width, reader.height
    lk = dict(winSize=(win, win), maxLevel=levels,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    gx, gy = grid
    cw, ch = W / gx, H / gy
    pos = []      # per track: dict t -> (x, y)
    active = []   # indices of live tracks
    prev = None
    T = 0
    n_total = reader.total if reader.count is None else min(reader.total, reader.count)

    def cell_of(p):
        return min(int(p[0] // cw), gx - 1), min(int(p[1] // ch), gy - 1)

    def replenish(img, t, ex):
        counts = np.zeros((gx, gy), int)
        mask = np.full((H, W), 255, np.uint8) if ex is None else 255 - ex
        for k in active:
            x, y = pos[k][t]
            counts[cell_of((x, y))] += 1
            cv2.circle(mask, (int(x), int(y)), min_distance, 0, -1)
        for i in range(gx):
            for j in range(gy):
                need = per_cell - counts[i, j]
                if need <= 0:
                    continue
                x0, y0, x1, y1 = int(i * cw), int(j * ch), int((i + 1) * cw), int((j + 1) * ch)
                sub = mask[y0:y1, x0:x1]
                pts = cv2.goodFeaturesToTrack(img[y0:y1, x0:x1], maxCorners=int(need), qualityLevel=quality,
                                              minDistance=min_distance, mask=sub, blockSize=7)
                if pts is None:
                    continue
                pts = pts.reshape(-1, 2) + (x0, y0)
                pts = cv2.cornerSubPix(img, pts.astype(np.float32).reshape(-1, 1, 2), (5, 5), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01)).reshape(-1, 2)
                for p in pts:
                    pos.append({t: (float(p[0]), float(p[1]))})
                    active.append(len(pos) - 1)

    for t_idx, img in reader:
        t = T
        ex = exclude(t) if exclude else None
        if prev is None:
            replenish(img, t, ex)
        elif active:
            p0 = np.array([pos[k][t - 1] for k in active], np.float32).reshape(-1, 1, 2)
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, img, p0, None, **lk)
            pb, stb, _ = cv2.calcOpticalFlowPyrLK(img, prev, p1, None, **lk)
            fb = np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1)
            ok = (st.ravel() == 1) & (stb.ravel() == 1) & (fb < fb_max)
            p1 = p1.reshape(-1, 2)
            inside = (p1[:, 0] > 2) & (p1[:, 1] > 2) & (p1[:, 0] < W - 3) & (p1[:, 1] < H - 3)
            ok &= inside
            if ex is not None:
                ix = np.clip(p1[:, 0].astype(int), 0, W - 1); iy = np.clip(p1[:, 1].astype(int), 0, H - 1)
                ok &= ex[iy, ix] == 0
            new_active = []
            for k, good, p in zip(active, ok, p1):
                if good:
                    pos[k][t] = (float(p[0]), float(p[1]))
                    new_active.append(k)
            active[:] = new_active
            replenish(img, t, ex)
        prev = img
        T += 1
        if progress and n_total:
            progress(T / n_total, f"Tracking frame {T}/{n_total}")

    N = len(pos)
    xy = np.zeros((N, T, 2)); vis = np.zeros((N, T), bool)
    for k, d in enumerate(pos):
        for t, p in d.items():
            xy[k, t] = p; vis[k, t] = True
    # OpenCV puts pixel centres at integers; coords.py puts them at +0.5. Then undo downscale.
    xy = (xy + 0.5) / reader.scale
    return TrackSet(xy, vis, reader.src_w, reader.src_h, reader.start, "opencv_lk",
                    {"grid": grid, "per_cell": per_cell})
