# SPDX-License-Identifier: GPL-3.0-or-later
"""Find the ground in a solve and make it Blender's floor, without the user picking tracks.

Blender's solve comes out in the first camera's frame, so a new scene is tilted by
however the camera was held (22-27 degrees on the benchmark shots). This finds the
largest plane among the solved points that lies roughly level under the cameras:
the camera's average 'up' tells floor from walls and ceilings. Only points below the
cameras (2 degrees or more) take part, and nearer points weigh more (their depth is better measured). It then sets that
plane as the floor (Set Floor) and the middle of its nearer half as the origin (Set Origin).
"""
import numpy as np
import bpy

MAX_TILT_DEG = 35.0   # a floor's normal is within this of the cameras' average up
MAX_ROLL_DEG = 10.0   # cameras are held level sideways: the floor's normal is square to their right
MIN_INLIERS = 6
MIN_DIP = np.sin(np.radians(2.0))  # floor points lie this far below the cameras' level


def _camera_obj(clip):
    return next(o for o in clip.tracking.objects if o.is_camera)


def find_floor(clip, iterations=600, seed=0):
    """Returns (track names on the floor, 3 names spanning it, the nearer half of the
    floor names) or None."""
    obj = _camera_obj(clip)
    rec = obj.reconstruction
    if not rec.is_valid:
        return None
    tracks = [t for t in obj.tracks if t.has_bundle]
    if len(tracks) < MIN_INLIERS:
        return None
    X = np.array([tuple(t.bundle) for t in tracks])
    mats = [np.array([list(r) for r in c.matrix]) for c in rec.cameras]
    up = np.mean([m[:3, 1] for m in mats], axis=0)  # camera local +Y in the solve's frame
    up /= np.linalg.norm(up)
    right = np.mean([m[:3, 0] for m in mats], axis=0)
    right /= np.linalg.norm(right)
    sin_roll = np.sin(np.radians(MAX_ROLL_DEG))
    centers = np.array([m[:3, 3] for m in mats])
    C = centers.mean(0)
    dist = np.linalg.norm(X - C, axis=1)
    # Only points seen at least 2 degrees below the cameras can be floor: on real
    # footage, tree tops, clouds and upper floors of buildings otherwise make planes
    # that pass the tilt check, and points near the horizon have the least reliable depth.
    cand = np.flatnonzero((X - C) @ up < -MIN_DIP * dist)
    if len(cand) < MIN_INLIERS:
        return None
    scale = np.median(dist[cand])
    thresh = 0.02 * dist  # depth is measured relative to distance: near points must fit closer
    # Nearer points count more: their depth is measured far better than a distant
    # treeline's, which can line up with anything.
    w = 1.0 / np.maximum(dist / scale, 0.25)
    cos_tilt = np.cos(np.radians(MAX_TILT_DEG))
    rng = np.random.default_rng(seed)
    best, best_n, best_score = None, None, 0.0
    for _ in range(iterations):
        p = X[rng.choice(cand, 3, replace=False, p=w[cand] / w[cand].sum())]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        if abs(n @ up) < cos_tilt:
            continue  # a wall or a slope, not the floor
        if abs(n @ right) > sin_roll:
            continue  # leans sideways: the camera would have to be rolled
        # The floor is below the cameras: they sit on the 'up' side of it.
        side = np.sign(n @ up) * ((C - p[0]) @ n)
        if side <= 0:
            continue
        inl = cand[np.abs((X[cand] - p[0]) @ n) < thresh[cand]]
        if len(inl) < MIN_INLIERS or side < MIN_DIP * np.median(dist[inl]):
            continue  # the cameras would be barely above it: a far band of points, not the ground
        score = w[inl].sum()
        if score > best_score:
            best, best_n, best_score = inl, n, score
    if best is None or len(best) < max(MIN_INLIERS, 0.1 * len(cand)):
        return None
    P = X[best]
    names = [tracks[b].name for b in best]
    # Set Floor takes exactly three points. Of well-spread triples, use the one whose
    # plane agrees best with a least-squares fit through every floor point, unless that
    # fit breaks the rules the search kept to (a few points of a hedge next to the
    # path can tip it): then with the plane the search found.
    c = P.mean(0)
    n_fit = np.linalg.svd(P - c)[2][2]
    if abs(n_fit @ up) < cos_tilt or abs(n_fit @ right) > sin_roll:
        n_fit = best_n

    def area(t):
        return np.linalg.norm(np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])) / 2

    i = int(np.argmax(np.linalg.norm(P - c, axis=1)))
    j = int(np.argmax(np.linalg.norm(P - P[i], axis=1)))
    line = (P[j] - P[i]) / max(np.linalg.norm(P[j] - P[i]), 1e-12)
    off = (P - P[i]) - np.outer((P - P[i]) @ line, line)
    k = int(np.argmax(np.linalg.norm(off, axis=1)))
    spread = (i, j, k)
    min_area = 0.25 * area(spread)

    def misfit(t):
        n = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
        return 1 - abs(n @ n_fit) / max(np.linalg.norm(n), 1e-12)

    pick = spread
    for _ in range(400):
        t = tuple(rng.choice(len(P), 3, replace=False))
        if area(t) >= min_area and misfit(t) < misfit(pick):
            pick = t
    # The origin goes at the nearer half of the floor: the mean of every floor point sits
    # where most of them are, which on a drone shot is the far town at the horizon.
    near = [names[i] for i in np.flatnonzero(dist[best] <= np.median(dist[best]))]
    return names, [names[t] for t in pick], near


def _select(clip, names):
    obj = _camera_obj(clip)
    names = set(names)
    for t in obj.tracks:
        t.select = t.name in names


def auto_floor(clip):
    """Set floor and origin from the detected ground. Needs a Clip Editor context.

    Returns the number of floor tracks used, or 0 if no floor was found (the scene is
    then left as Blender orients it)."""
    found = find_floor(clip)
    if not found:
        return 0
    floor, three, near = found
    clip.tracking.active_object_index = list(clip.tracking.objects).index(_camera_obj(clip))
    _select(clip, three)
    bpy.ops.clip.set_plane(plane='FLOOR')
    _select(clip, near)
    bpy.ops.clip.set_origin(use_median=True)
    _select(clip, [])
    return len(floor)
