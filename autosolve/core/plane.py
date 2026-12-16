# SPDX-License-Identifier: GPL-3.0-or-later
"""Plane tracking: four corners on a flat surface (a screen, a sign, a wall), followed
through the shot.

A flat surface seen from two places is related by a homography: a 3x3 matrix that maps
the surface's points in one frame to the other. The user places the corners on one
frame (the reference). For every other frame this finds the homography H that maps the
reference view of the surface onto that frame, and the corners are H applied to the
reference corners.

Each step, from a frame whose H is known to its neighbour:
1. predict: the reference points, placed by H on the known frame, are tracked to the
   neighbour (Lucas-Kanade optical flow, checked forwards and backwards) and a
   homography is fitted to them (RANSAC: points on something passing in front are
   left out);
2. refine against the reference: the neighbour is warped back into the reference view
   with the predicted H, so it should look like the reference image. The reference
   points are tracked into it; what is left is the prediction's error, fitted as a
   small homography and taken out. As every frame is compared with the reference, not
   with the frame before, errors don't add up over the shot.
The surface is lost when too few points agree, or the corners jump or fold over.

Pure OpenCV/numpy: runs off Blender's main thread. Blender's side is in plane_blender.py.
"""
import numpy as np

POINTS = 400       # points on the surface
MIN_POINTS = 12    # fewer agreeing points: lost
SHRINK = 0.9       # points come from the quad shrunk by this (its edges may not be on the surface)
REFINE = 2         # refinement passes per frame
MAX_JUMP = 0.25    # of the quad's size: corners moving more in one frame are a wrong match
JPEG = 95          # quality of the frames kept for the backward pass


def _lk(a, b, pts, win=21, levels=4, fb=0.5):
    import cv2
    if len(pts) == 0:
        return pts, np.zeros(0, bool)
    p0 = pts.astype(np.float32).reshape(-1, 1, 2)
    kw = dict(winSize=(win, win), maxLevel=levels,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, **kw)
    pb, stb, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, **kw)
    ok = (st.ravel() == 1) & (stb.ravel() == 1) & (np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1) < fb)
    return p1.reshape(-1, 2), ok


def _apply(H, pts):
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]


def _convex(quad):
    """True if the quad is convex and not folded (all turns the same way)."""
    d = np.roll(quad, -1, 0) - quad
    cross = d[:, 0] * np.roll(d, -1, 0)[:, 1] - d[:, 1] * np.roll(d, -1, 0)[:, 0]
    return bool((cross > 0).all() or (cross < 0).all())


def _area(quad):
    x, y = quad[:, 0], quad[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


class Reference:
    """The reference frame: its image around the surface, and the points on it."""

    def __init__(self, img, quad):
        import cv2
        h, w = img.shape
        self.quad = np.asarray(quad, np.float64)
        c = self.quad.mean(0)
        inner = c + SHRINK * (self.quad - c)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(inner).astype(np.int32)], 255)
        # The reference image is kept only around the surface (the warps are that size).
        x0, y0 = np.floor(self.quad.min(0)).astype(int) - 8
        x1, y1 = np.ceil(self.quad.max(0)).astype(int) + 8
        self.x0, self.y0 = max(0, x0), max(0, y0)
        self.x1, self.y1 = min(w, x1), min(h, y1)
        self.img = img[self.y0:self.y1, self.x0:self.x1].copy()
        p = cv2.goodFeaturesToTrack(img, maxCorners=POINTS, qualityLevel=0.005, minDistance=7,
                                    mask=mask, blockSize=7)
        self.pts = np.zeros((0, 2), np.float32) if p is None else p.reshape(-1, 2)
        self.size = np.sqrt(max(_area(self.quad), 1.0))

    def refine(self, img, H):
        """H (reference -> img) corrected by aligning img with the reference image.
        Returns (H, agreeing points)."""
        import cv2
        if len(self.pts) < MIN_POINTS:
            return H, 0
        # Crop coordinates: x_crop = x_ref - (x0, y0).
        T = np.array([[1, 0, self.x0], [0, 1, self.y0], [0, 0, 1]], float)
        warped = cv2.warpPerspective(img, H @ T, (self.img.shape[1], self.img.shape[0]),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        local = self.pts - (self.x0, self.y0)
        # What is left is small: coarse pyramid levels would only let whatever passes in
        # front pull the points along.
        p1, ok = _lk(self.img, warped, local, win=15, levels=1)
        if ok.sum() < MIN_POINTS:
            return H, int(ok.sum())
        C, inl = cv2.findHomography(local[ok], p1[ok], cv2.RANSAC, 1.0)
        if C is None:
            return H, 0
        Ti = np.linalg.inv(T)
        return H @ T @ C @ Ti, int(inl.sum())


def _refined(ref, img, G):
    """G refined against the reference; (G, agreeing points)."""
    n = 0
    for _ in range(REFINE):
        G2, n2 = ref.refine(img, G)
        if n2 < MIN_POINTS:
            break
        G, n = G2, n2
    return G, n


def step(ref, H, a, b, H_prev=None):
    """H: reference -> frame a (H_prev: -> the frame before a, if known). Returns
    (H for frame b, agreeing points), or (None, n) when the surface is lost on b.

    Starts from three guesses: the points' optical flow, no motion, and the motion of
    the frame before kept up. Each is refined against the reference; the one most
    points agree with wins. Something passing in front can spoil the flow, and a fast
    move the other two."""
    import cv2
    guesses = [H]
    if H_prev is not None:
        guesses.append(H @ np.linalg.inv(H_prev) @ H)
    pa = _apply(H, ref.pts)
    pb, ok = _lk(a, b, pa)
    if ok.sum() >= MIN_POINTS:
        G, inl = cv2.findHomography(ref.pts[ok], pb[ok], cv2.RANSAC, 2.0)
        if G is not None:
            guesses.insert(0, G)
    G, n = max((_refined(ref, b, g) for g in guesses), key=lambda r: r[1])
    if n < MIN_POINTS:
        return None, n
    before, after = _apply(H, ref.quad), _apply(G, ref.quad)
    if not _convex(after) or np.abs(after - before).max() > MAX_JUMP * ref.size:
        return None, n
    return G, n


def track(frames, t0, quad, count, progress=None, cancelled=None):
    """Follow `quad` ((4, 2) pixels on frame t0, as the frames are sized) through the
    frames, both ways from t0 until the surface is lost or the shot ends.
    `frames`: iterable of (index, grey image) from index 0, `count` of them.
    Returns {frame index: (4, 2) corners}, or None if cancelled.

    Frames before t0 are kept (JPEG) for the backward pass; the rest are streamed."""
    from .mask_follow import Frames

    class Kept(Frames):
        QUALITY = JPEG

    kept, out = Kept(), {}
    ref = img0 = H = H_prev = prev = None
    total, done = max(1, count), 0
    for t, img in frames:
        if cancelled and cancelled():
            return None
        if t < t0:
            kept.append(img)
        elif t == t0:
            ref, img0, H = Reference(img, quad), img, np.eye(3)
            out[t0] = ref.quad.copy()
        else:
            H, H_prev = step(ref, H, prev, img, H_prev)[0], H
            if H is None:
                break  # lost going forwards
            out[t] = _apply(H, ref.quad)
        prev = img
        done += 1
        if progress:
            progress(done / total)
    if ref is None:
        return out  # t0 is past the frames that could be read
    H, H_prev, nxt = np.eye(3), None, img0
    for t in range(t0 - 1, -1, -1):
        if cancelled and cancelled():
            return None
        img = kept[t]
        H, H_prev = step(ref, H, nxt, img, H_prev)[0], H
        if H is None:
            break  # lost going backwards
        out[t] = _apply(H, ref.quad)
        nxt = img
        done += 1
        if progress:
            progress(min(1.0, done / total))
    return out
