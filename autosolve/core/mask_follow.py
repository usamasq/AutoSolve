# SPDX-License-Identifier: GPL-3.0-or-later
"""Masks that follow what they cover.

The user draws around a person or a car on one frame (or keys it on a few). From each
end of what the user gave, the shape is carried frame by frame, forwards and
backwards, until it leaves the picture.

A shape drawn around a person holds background too. So each step also measures how
the background moves (a homography from points outside the shape), and carries the
shape with the points inside it that move differently: the thing itself. When
nothing inside moves differently, the thing is still in the scene and the shape moves
with the background.

Pure OpenCV/numpy on small grey frames: runs in the tracking thread.
"""
import numpy as np

MAX_SIDE = 640       # follows on frames this size (masks are grown by a margin anyway)
OBJ_POINTS = 60      # points tracked inside each shape
BG_POINTS = 200      # points outside, for the background's motion
BG_TOL = 1.5         # px (small frames): a point within this of the background's motion is background
MIN_OBJ = 5          # fewer points that move on their own: move with the background
COAST = 10           # frames a hidden thing keeps its last motion before it moves with the scene
LOST = 0.5           # fewer than this share of its points tracked: hidden (behind something)


def _lk(a, b, pts):
    import cv2
    if len(pts) == 0:
        return pts, np.zeros(0, bool)
    p0 = pts.astype(np.float32).reshape(-1, 1, 2)
    kw = dict(winSize=(15, 15), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, **kw)
    pb, stb, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, None, **kw)
    ok = (st.ravel() == 1) & (stb.ravel() == 1) & (np.linalg.norm((p0 - pb).reshape(-1, 2), axis=1) < 1.0)
    return p1.reshape(-1, 2), ok


def _poly_mask(shape_hw, poly, grow=0):
    """poly: one polygon, or a list of them."""
    import cv2
    m = np.zeros(shape_hw, np.uint8)
    polys = poly if isinstance(poly, list) else [poly]
    for q in polys:
        cv2.fillPoly(m, [np.round(q).astype(np.int32)], 255)
    if grow:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return m


def _features(img, mask, n):
    import cv2
    p = cv2.goodFeaturesToTrack(img, maxCorners=n, qualityLevel=0.01, minDistance=5, mask=mask, blockSize=5)
    return np.zeros((0, 2), np.float32) if p is None else p.reshape(-1, 2)


def _inside_frame(poly, w, h):
    """Share of the shape's bounding box that is in the picture."""
    x0, y0 = poly.min(0); x1, y1 = poly.max(0)
    area = max(1e-6, (x1 - x0) * (y1 - y0))
    ix = max(0.0, min(x1, w) - max(x0, 0)); iy = max(0.0, min(y1, h) - max(y0, 0))
    return ix * iy / area


class _Background:
    """The background's motion between neighbouring frames, from points outside every
    masked thing known on the frame. Measured for each shape (not shared): what is known
    to be masked grows as shapes are followed. The corners of each frame are found once
    and kept (as int16: a few KB a frame), as finding them is most of the work."""

    def __init__(self, imgs, others=lambda t: ()):
        self.imgs, self.others, self._corners = imgs, others, {}

    def __call__(self, t, u, exclude):
        import cv2
        a, b = self.imgs[t], self.imgs[u]
        c = self._corners.get(t)
        if c is None:
            c = self._corners[t] = _features(a, None, 2 * BG_POINTS).astype(np.int16)
        p0 = c[exclude[c[:, 1], c[:, 0]] == 0][:BG_POINTS].astype(np.float32)
        p1, ok = _lk(a, b, p0)
        H = None
        if ok.sum() >= 12:
            H, _ = cv2.findHomography(p0[ok], p1[ok], cv2.RANSAC, 1.0)
        return H


class Frames:
    """The clip's small grey frames, kept JPEG-compressed (about a tenth of the memory:
    a long clip would not fit otherwise) and decoded when used."""

    QUALITY = 92
    KEEP = 4  # decoded frames kept: following steps to the next frame

    def __init__(self):
        self._data, self._decoded = [], {}

    def append(self, img):
        import cv2
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.QUALITY])
        self._data.append(buf if ok else img)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, t):
        import cv2
        if t < 0:
            t += len(self._data)
        img = self._decoded.get(t)
        if img is None:
            d = self._data[t]
            img = cv2.imdecode(d, cv2.IMREAD_GRAYSCALE) if d.ndim == 1 else d
            if len(self._decoded) >= self.KEEP:
                self._decoded.pop(next(iter(self._decoded)))
            self._decoded[t] = img
        return img


MAX_GROW = 1.06  # per frame: a thing can't change size faster (outliers otherwise do)


def _shift_scale(p0, p1):
    """The thing's move and change of size (no rotation: people and cars don't spin,
    and small rotations add up). RANSAC on the points first, so the ones that slipped
    onto something else don't count. None if too few agree."""
    import cv2
    M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if M is None or inl is None or inl.sum() < MIN_OBJ:
        return None
    q0, q1 = p0[inl.ravel() == 1], p1[inl.ravel() == 1]
    c0, c1 = np.median(q0, 0), np.median(q1, 0)
    d0 = np.linalg.norm(q0 - c0, axis=1); d1 = np.linalg.norm(q1 - c1, axis=1)
    ok = d0 > 2
    s = float(np.clip(np.median(d1[ok] / d0[ok]), 1 / MAX_GROW, MAX_GROW)) if ok.sum() >= 3 else 1.0
    t = c1 - s * c0
    return np.array([[s, 0, t[0]], [0, s, t[1]]])


def _apply(M, pts):
    pts = np.asarray(pts, np.float64)
    if M.shape == (3, 3):
        q = np.c_[pts, np.ones(len(pts))] @ M.T
        return q[:, :2] / q[:, 2:3]
    return np.c_[pts, np.ones(len(pts))] @ M.T


def carry(imgs, poly, t0, step, stop, bg, user_frames=()):
    """Carry `poly` (small-frame pixels) from frame t0 one frame at a time in direction
    `step` (+1/-1) up to (not including) `stop`, or until it leaves the picture.
    Returns {frame: poly}."""
    import cv2
    h, w = imgs[0].shape
    out = {}
    P = np.asarray(poly, np.float64)
    pts = _features(imgs[t0], _poly_mask((h, w), P), OBJ_POINTS)
    t = t0
    last_own, coasting = None, 0
    while t + step != stop and 0 <= t + step < len(imgs):
        u = t + step
        a, b = imgs[t], imgs[u]
        # Not background: this shape and the other things masked on this frame.
        ex = _poly_mask((h, w), [P, *bg.others(t)], grow=6)
        H = bg(t, u, ex)
        p1, ok = _lk(a, b, pts)
        own = ok.copy()
        if H is not None and len(pts):
            own &= np.linalg.norm(p1 - _apply(H, pts), axis=1) > BG_TOL
        M = None
        hidden = len(pts) >= MIN_OBJ and ok.sum() < LOST * len(pts)
        if own.sum() >= MIN_OBJ and not hidden:
            M = _shift_scale(pts[own], p1[own])
        if M is not None:
            last_own, coasting = M, 0
        elif last_own is not None and coasting < COAST:
            # Its points are gone (behind something, blurred): it keeps moving as it did,
            # rather than taking the motion of whatever covers it.
            M, coasting = last_own, coasting + 1
        else:
            M = H  # nothing in it moves on its own: it moves with the scene
        if M is None:
            break  # can't tell how anything moved: stop rather than guess
        P = _apply(M, P)
        if _inside_frame(P, w, h) < 0.05:
            break
        out[u] = P
        # Keep the points that stayed inside; add new ones as it turns and changes.
        keep = ok & (_poly_mask((h, w), P)[np.clip(p1[:, 1].astype(int), 0, h - 1),
                                           np.clip(p1[:, 0].astype(int), 0, w - 1)] > 0)
        pts = p1[keep]
        if len(pts) < OBJ_POINTS // 2:
            m = _poly_mask((h, w), P)
            for x, y in pts.astype(int):
                cv2.circle(m, (int(x), int(y)), 5, 0, -1)
            pts = np.r_[pts, _features(b, m, OBJ_POINTS - len(pts))]
        t = u
    return out


def follow(plan, imgs, small_scale, progress=None):
    """Per frame shape lists for masks.Excluder, from masks.plan and the clip's frames
    (grey, at small_scale of the clip). Shapes the user didn't ask to follow keep what
    Blender gives."""
    n = len(imgs)
    per_frame = [[] for _ in range(n)]
    bg = _Background(imgs, lambda t: [P * small_scale for P, inv in per_frame[t] if not inv])
    for k, shape in enumerate(plan):
        user = shape["frames"]  # frame -> polygon in clip pixels
        for t, poly in user.items():
            if t < n:
                per_frame[t].append((poly, shape["inverted"]))
        if not shape["follow"] or not user:
            continue
        first, last = min(user), max(user)
        for t0, step, stop in ((last, 1, n), (first, -1, -1)):
            if t0 >= n:
                continue
            for t, P in carry(imgs, user[t0] * small_scale, t0, step, stop, bg).items():
                per_frame[t].append((P / small_scale, shape["inverted"]))
        if progress:
            progress((k + 1) / len(plan))
    return per_frame
