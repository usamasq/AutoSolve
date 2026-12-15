# SPDX-License-Identifier: GPL-3.0-or-later
"""Choose the solve's two keyframes from the tracks, in milliseconds.

Blender's own keyframe selection is most of a solve's cost, and it grows with the
clip's length: 22-24 s per solve on a 240-frame shot. libmv only needs a good first
pair: two frames that share many tracks and see the scene from clearly different
places. This scores frame pairs on exactly that, using the tracks' pixel positions:

- shared: tracks visible on both frames;
- rigid: the share of them a fundamental matrix explains (low when movers dominate);
- parallax: how far the points are from where a homography puts them. A homography
  explains a pure rotation or a flat scene, so this residual is the parallax a 3D
  reconstruction needs, and it doesn't depend on the focal length.
"""
import numpy as np


def choose(ts, max_candidates=30, min_shared=24, min_parallax_px=1.0):
    """Returns (keyframe_a, keyframe_b) as clip frames, or None when no pair has enough
    shared tracks and parallax (then Blender's own selection should run).

    Parallax is the median point's. When no pair has enough, the upper quartile's: in an
    aerial most points lie on near-flat distant ground and the parallax is in the rest
    (buildings, trees). Not always the quartile: where people fill the frame it picked a
    pair that lost 30 of 100 frames on the shaky Pexels street."""
    for q in (50, 75):
        keys = _choose(ts, max_candidates, min_shared, min_parallax_px, q)
        if keys is not None:
            return keys
    return None


def _choose(ts, max_candidates, min_shared, min_parallax_px, q):
    import cv2
    from .coords import px_unit
    u = px_unit(ts.width, ts.height)  # thresholds below are in tracking pixels
    T = ts.length
    if T < 3:
        return None
    cand = np.unique(np.linspace(0, T - 1, min(T, max_candidates)).round().astype(int))
    vis, xy = ts.visible, ts.xy.astype(np.float32)
    n_max = max(1, int(vis[:, cand].sum(axis=0).max()))
    best = None
    for ai, a in enumerate(cand):
        for b in cand[ai + 1:]:
            shared = vis[:, a] & vis[:, b]
            n = int(shared.sum())
            if n < min_shared:
                continue
            pa, pb = xy[shared, a], xy[shared, b]
            F, inl = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 1.0 * u, 0.999)
            if F is None or inl is None:
                continue
            inl = inl.ravel().astype(bool)
            if inl.mean() < 0.7 or inl.sum() < min_shared:
                continue
            H, _ = cv2.findHomography(pa[inl], pb[inl], cv2.RANSAC, 2.0 * u)
            if H is None:
                continue
            proj = cv2.perspectiveTransform(pa[inl].reshape(-1, 1, 2), H).reshape(-1, 2)
            parallax = float(np.percentile(np.linalg.norm(proj - pb[inl], axis=1), q))
            if parallax < min_parallax_px * u:
                continue
            # More parallax is better, but not at the cost of the tracks they share.
            score = min(parallax, 0.05 * ts.width) * (inl.sum() / n_max) ** 0.5
            if best is None or score > best[0]:
                best = (score, a, b)
    if best is None:
        return None
    from .coords import video_index_to_clip_frame
    return (video_index_to_clip_frame(ts.first_index + best[1]),
            video_index_to_clip_frame(ts.first_index + best[2]))
