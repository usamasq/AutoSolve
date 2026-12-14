# SPDX-License-Identifier: GPL-3.0-or-later
"""Find the surface under the cursor, from the solved points, and place objects on it.

Pure geometry (numpy), so it can be tested headless: the drawing and the clicks live
in ui_place.py. Points are the solved bundles in world space; `screen` is where each
one appears in the viewport, in pixels.
"""
import numpy as np

MIN_POINTS = 4
LINE_RATIO = 0.15  # points along a line (2nd spread under 0.15 of the 1st) are no surface
DEPTH_TOL = 0.015  # a point is on the surface within 1.5% of its distance from the eye


def _plane(P):
    c = P.mean(0)
    n = np.linalg.svd(P - c)[2][2]
    return c, n / np.linalg.norm(n)


def fit_plane(P, iterations=200, seed=0, anchor=None, thresh=None, weights=None):
    """RANSAC plane through 3D points. Returns (centre, unit normal, inlier mask) or None.

    anchor: index of a point the plane must pass through (the one under the cursor), so
    a small surface isn't outvoted by a bigger one next to it. weights: how much each
    point counts (points nearer the cursor count more)."""
    P = np.asarray(P, float)
    if len(P) < 3:
        return None
    if thresh is None:
        spread = np.median(np.linalg.norm(P - np.median(P, 0), axis=1))
        thresh = 0.08 * spread
    thresh = max(thresh, 1e-6)
    rng = np.random.default_rng(seed)
    w = np.ones(len(P)) if weights is None else np.asarray(weights, float)
    best, best_score = None, -1.0
    others = np.array([i for i in range(len(P)) if i != anchor])
    for _ in range(iterations if len(P) > 3 else 1):
        if len(P) == 3:
            idx = np.arange(3)
        elif anchor is not None:
            idx = np.r_[anchor, rng.choice(others, 2, replace=False)]
        else:
            idx = rng.choice(len(P), 3, replace=False)
        a, b, c = P[idx]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((P - a) @ n) < thresh
        score = float(w[inl].sum())
        if score > best_score:
            best, best_score = inl, score
    if best is None or best.sum() < 3:
        return None
    c, n = _plane(P[best])
    return c, n, best


def _flat_enough(P):
    """True when points spread in two directions, not along a line: a line of points
    (the foot of a wall, a box edge) fits every plane that contains it."""
    sv = np.linalg.svd(P - P.mean(0), compute_uv=False)
    return len(sv) >= 2 and sv[1] > LINE_RATIO * sv[0]


def fit_at(points, screen, cursor, eye, ray, radius_px=70.0):
    """The surface under the cursor.

    points: (N, 3) world positions; screen: (N, 2) their pixel positions (NaN when not
    in view); cursor: (2,) pixels; eye, ray: the view ray through the cursor (world).
    Returns a dict (location: where the ray meets the plane, normal facing the eye,
    inliers: indices, size: the patch's radius) or None when the points near the cursor
    don't pin down a surface (too few, or all along a line, even further out).
    """
    for r in (radius_px, 1.6 * radius_px, 2.5 * radius_px):
        fit = _fit_within(points, screen, cursor, eye, ray, r)
        if fit is not None and _flat_enough(np.asarray(points, float)[fit["inliers"]]):
            return fit
    return None


def _fit_within(points, screen, cursor, eye, ray, radius_px):
    points, screen = np.asarray(points, float), np.asarray(screen, float)
    d = np.linalg.norm(screen - np.asarray(cursor, float), axis=1)
    d[~np.isfinite(d)] = np.inf
    near = np.flatnonzero(d < radius_px)
    if len(near) < MIN_POINTS:
        return None
    near = near[np.argsort(d[near])]  # nearest first: the point under the cursor
    # Points on one surface are within a small fraction of their distance from the eye;
    # a threshold from their spread would merge a box top with the floor behind it.
    depth = float(np.linalg.norm(points[near[0]] - np.asarray(eye, float)))
    fit = fit_plane(points[near], anchor=0, thresh=DEPTH_TOL * depth,
                    weights=1.0 / (1.0 + d[near] / (0.3 * radius_px)))
    if fit is None:
        return None
    c, n, inl = fit
    if inl.sum() < MIN_POINTS:
        return None
    eye, ray = np.asarray(eye, float), np.asarray(ray, float)
    ray = ray / np.linalg.norm(ray)
    if n @ (eye - c) < 0:
        n = -n  # face the camera
    denom = ray @ n
    if abs(denom) < 1e-6:
        return None  # looking along the surface
    t = ((c - eye) @ n) / denom
    if t <= 0:
        return None
    hit = eye + t * ray
    P = points[near[inl]]
    size = float(np.median(np.linalg.norm(P - hit, axis=1)))
    return {"location": hit, "normal": n, "inliers": near[inl], "size": size}


def fit_points(points, eye):
    """The surface through chosen points (a box selection): centre, normal facing eye."""
    P = np.asarray(points, float)
    if len(P) < 3:
        return None
    c, n = _plane(P)
    if n @ (np.asarray(eye, float) - c) < 0:
        n = -n
    size = float(np.median(np.linalg.norm(P - c, axis=1)))
    return {"location": c, "normal": n, "inliers": np.arange(len(P)), "size": size}


def orientation(normal, camera_right):
    """A rotation matrix (columns x, y, z) with z along the normal and x as close to the
    camera's right as the surface allows, so text on it reads left to right."""
    z = np.asarray(normal, float) / np.linalg.norm(normal)
    x = np.asarray(camera_right, float)
    x = x - (x @ z) * z
    if np.linalg.norm(x) < 1e-6:  # the camera looks straight at... its own right? pick any
        x = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.9 else np.cross(z, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])
