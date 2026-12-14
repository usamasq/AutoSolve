# SPDX-License-Identifier: GPL-3.0-or-later
"""The automated solve routine: solve, prune, refine lens, fall back to tripod.

Uses only Blender's own solver (libmv). Every step reports what it did so the
UI can explain a failure instead of just saying 'solve failed'.
"""
import statistics
import bpy
from .blender_ctx import clip_editor


def _camera(clip):
    """The camera tracking object: the one Blender's camera solver uses."""
    return next(o for o in clip.tracking.objects if o.is_camera)


class _Keyframes:
    """Blender's automatic keyframe selection is most of a solve's cost (6.1 s of 6.4 s on
    a 60-frame shot). The frames it picks depend on the focal length it starts from: a
    badly wrong one can pick two neighbouring frames, and the solve never recovers. So
    each focal-probe start selects its own keyframes, and every solve after the probe
    reuses the best probe's (libmv stores them on the tracking object).

    Selecting on a subset of tracks (the 60 longest) was 2x faster but lost 2 of 23
    benchmark shots, so selection uses all tracks."""

    def __init__(self, clip, reuse=True, chosen=False):
        self.clip, self.reuse, self.chosen = clip, reuse, chosen

    def use_selection(self):
        return not (self.reuse and self.chosen)

    def solved(self, valid, tripod):
        if valid and not tripod:
            self.chosen = True


def _solve(clip, tripod=False, refine_focal=False, refine_radial=False, kf=None):
    s = clip.tracking.settings
    s.use_tripod_solver = tripod
    s.use_keyframe_selection = (kf is None or kf.use_selection()) and not tripod
    s.refine_intrinsics_focal_length = refine_focal
    s.refine_intrinsics_radial_distortion = refine_radial
    s.refine_intrinsics_principal_point = False
    s.refine_intrinsics_tangential_distortion = False
    with clip_editor(clip):
        try:
            bpy.ops.clip.solve_camera()
        except RuntimeError as e:
            return {"valid": False, "error": None, "message": str(e).strip()}
    r = _camera(clip).reconstruction
    if kf is not None:
        kf.solved(r.is_valid, tripod)
    return {"valid": bool(r.is_valid), "error": float(r.average_error) if r.is_valid else None,
            "cameras": len(r.cameras)}


def _tracks_with_bundles(clip):
    return [t for t in _camera(clip).tracks if t.has_bundle]


def _remove(clip, names):
    obj = _camera(clip)
    clip.tracking.active_object_index = list(clip.tracking.objects).index(obj)
    names = set(names)
    for t in obj.tracks:
        t.select = t.name in names
    with clip_editor(clip):
        bpy.ops.clip.delete_track(confirm=False)


def _mute(tracks, on):
    """Mute (or unmute) every marker of the tracks; returns what to undo.

    The undo record holds track names and frames, never the markers themselves: a solve
    can reallocate Blender's marker arrays, and writing through a marker reference kept
    across a solve corrupts memory and crashes Blender."""
    changed = []
    for t in tracks:
        for m in t.markers:
            if m.mute != on:
                m.mute = on
                changed.append((t.name, m.frame, on))
    return changed


def _mute_undo(changed, clip=None, obj=None):
    obj = obj or _camera(clip)
    for name, frame, on in changed:
        t = obj.tracks.get(name)
        m = t.markers.find_frame(frame, exact=True) if t else None
        if m is not None:
            m.mute = not on


def _camera_state(clip):
    c = clip.tracking.camera
    return (c.focal_length, c.k1, c.k2, c.k3)


def _set_camera_state(clip, st):
    c = clip.tracking.camera
    c.focal_length, c.k1, c.k2, c.k3 = st


def _equiv(clip, mm35):
    """A 35 mm-equivalent focal length in this clip's sensor units."""
    return mm35 * clip.tracking.camera.sensor_width / 36.0


def _focal_probe(clip, f_user, log, ours=None):  # a generator: see solve_steps
    """Refine the focal length from several starting points.

    Many camera moves (a push-in, a slow slide, a pan) do not pin down the focal
    length: the solve fits equally well at 18 mm or 135 mm. Starting refinement from
    a wide, a normal and a long lens tells the two cases apart: if the good runs
    agree, the focal length was measured; if they don't, it can't be measured from
    this shot and the user's value is kept.
    """
    starts = [f_user]
    for mm in (20.0, 70.0):
        f = _equiv(clip, mm)
        if all(abs(f / s - 1) > 0.25 for s in starts):
            starts.append(f)
    k = _camera_state(clip)[1:]

    obj = _camera(clip)

    def refine_from(f, keys=None):
        """keys: reuse these keyframes; None: select them for this start."""
        _set_camera_state(clip, (f, *k))
        keys = keys or ours
        if keys:
            obj.keyframe_a, obj.keyframe_b = keys
        yield "Measuring the lens"
        r = _solve(clip, refine_focal=True, kf=_Keyframes(clip, chosen=bool(keys)))
        if not r["valid"] and keys:
            # The given keyframes didn't work from this start: let Blender choose.
            _set_camera_state(clip, (f, *k))
            yield "Measuring the lens"
            r = _solve(clip, refine_focal=True, kf=_Keyframes(clip))
        f1 = clip.tracking.camera.focal_length
        log(f"  focal probe {f:6.1f} -> {f1:6.1f} mm  error={r.get('error')}")
        keys = (obj.keyframe_a, obj.keyframe_b)
        return (r["error"], f1, f, keys) if r["valid"] and 0.2 < f1 / f_user < 5.0 else None

    def decide(runs):
        best = min(runs)
        good = sorted(r[1] for r in runs if r[0] <= best[0] * 1.15)
        return best, good, len(runs) >= 2 and len(good) >= 2 and good[-1] / good[0] < AGREE

    runs = []
    for f in starts:
        r = yield from refine_from(f)
        if r:
            runs.append(r)
    if runs:
        best, good, agree = decide(runs)
        if not agree and len(good) >= 2 and good[-1] / good[0] < 1.5:
            # Refinement can stop short of the minimum. A second pass from where each
            # run ended settles it: measurable shots converge, unmeasurable ones stay
            # spread out because the error barely changes with the focal length.
            again = []
            for e, f, _, keys in runs:
                r = yield from refine_from(f, keys)
                again.append(r or (e, f, f, keys))
            runs = again
            best, good, agree = decide(runs)
    _set_camera_state(clip, (f_user, *k))
    if not runs:
        return None, "unknown", None
    if agree:
        return good[len(good) // 2], "measured", best
    return None, "ambiguous", best


AGREE = 1.10  # probe results within 10% of each other count as one measured focal length


def auto_solve(clip, **kw):
    """Run solve_steps to the end. Returns its report."""
    steps = solve_steps(clip, **kw)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def solve_steps(clip, target_error=0.5, prune_factor=3.0, min_tracks=24, max_prune_rounds=4,
                refine_lens=True, focal_known=False, try_tripod=True, max_error=3.0, log=print,
                reuse_keyframes=True, own_keyframes=True):
    """The automated solve, as a generator: it yields a short status message before each
    of Blender's solves, so a modal operator can redraw and handle ESC between them, and
    returns the report (StopIteration.value). Leaves the best reconstruction on the clip.

    report["focal"] says how the focal length was found: "measured" (from the
    shot), "known" (the user's value, trusted), "ambiguous" (the shot can't measure
    it, so the user's value was kept and should be checked) or "unknown".
    """
    steps = []
    n0 = len(_camera(clip).tracks)
    if n0 < 8:
        return {"valid": False, "reason": "too_few_tracks", "steps": steps, "focal": "unknown",
                "message": f"Only {n0} tracks; at least 8 are needed."}
    kf = _Keyframes(clip, reuse_keyframes)
    ours = None
    if own_keyframes and reuse_keyframes:
        # Keyframes from the tracks' own parallax: milliseconds, where Blender's selection
        # takes seconds per solve and grows with the clip's length.
        from . import keyframes
        from .tracks import read_from_clip
        try:
            ours = keyframes.choose(read_from_clip(clip, _camera(clip)))
        except Exception as e:  # never let a heuristic stop a solve
            log(f"  own keyframes failed: {e}")
        log(f"  own keyframes: {ours}")
    focal = "known" if focal_known or not refine_lens else "unknown"
    best_probe = None
    f_user = clip.tracking.camera.focal_length
    if refine_lens and not focal_known:
        # A bad focal guess can make the solve fail outright; measure it if the shot allows.
        f_meas, focal, best_probe = yield from _focal_probe(clip, f_user, log, ours)
        steps.append((f"focal_{focal}", {"valid": f_meas is not None, "error": None}))
        if f_meas is not None:
            clip.tracking.camera.focal_length = f_meas
        if best_probe and reuse_keyframes:
            obj = _camera(clip)
            obj.keyframe_a, obj.keyframe_b = best_probe[3]
            kf.chosen = True
    if not kf.chosen and ours:
        obj = _camera(clip)
        obj.keyframe_a, obj.keyframe_b = ours
        kf.chosen = True
    yield "Solving the camera"
    res = _solve(clip, kf=kf)  # (the probes leave their own solve on the clip)
    if not res["valid"] and ours and not best_probe:
        kf.chosen = False  # our keyframes failed: let Blender choose
        yield "Solving the camera"
        res = _solve(clip, kf=kf)
    steps.append(("solve", res))
    if refine_lens and not focal_known and best_probe and (
            not res["valid"] or res["error"] > 1.5 * best_probe[0]):
        # libmv's result depends on where it starts: a plain solve can land in a poor
        # minimum that a probe escaped. Repeat the best probe instead.
        k = _camera_state(clip)[1:]
        _set_camera_state(clip, (best_probe[2], *k))
        yield "Solving the camera"
        res = _solve(clip, refine_focal=True, kf=kf)
        steps.append(("solve_best_probe", res))
    def resolve(ref_err, name):
        """A plain re-solve, guarded. Blender's solver can land in a far worse minimum
        on an equivalent input (phone_lowlight: 0.70 px with focal refinement, 116-127 px
        without, at the same focal length). If the focal length was measured, a solve
        that also refines it escapes that minimum."""
        yield "Checking the solve"
        r = _solve(clip, kf=kf)
        if focal == "measured" and (not r["valid"] or r["error"] > ref_err * 1.25):
            yield "Checking the solve"
            r2 = _solve(clip, refine_focal=True, kf=kf)
            steps.append((name + "_retry", r2))
            if r2["valid"] and (not r["valid"] or r2["error"] < r["error"]):
                return r2
        return r

    if res["valid"]:
        # Prune: drop tracks whose error is far above the typical track error. Pruned
        # tracks are muted first, so a round that makes the solve worse (more error, or
        # frames lost because they relied on those tracks) can be undone exactly.
        pruned = []
        for rnd in range(max_prune_rounds):
            tr = _tracks_with_bundles(clip)
            errs = [t.average_error for t in tr]
            if len(tr) <= min_tracks or not errs:
                break
            limit = max(target_error, prune_factor * statistics.median(errs))
            bad = [t for t in tr if t.average_error > limit]
            bad = bad[: max(0, len(tr) - min_tracks)]
            if not bad:
                break
            muted = _mute(bad, True)
            r = yield from resolve(res["error"], f"prune{rnd + 1}")
            steps.append((f"prune{rnd + 1} -{len(bad)}", r))
            if not r["valid"] or r["error"] > res["error"] * 1.1 or r["cameras"] < res["cameras"]:
                _mute_undo(muted, clip)
                res = yield from resolve(res["error"], "prune_undone")
                steps.append(("prune_undone", res))
                break
            pruned += [t.name for t in bad]
            res = r
        if pruned:
            # Deleting tracks whose markers are all muted doesn't change the solve.
            _remove(clip, pruned)
        if res["valid"] and refine_lens:
            before = _camera_state(clip)
            prev_err = res["error"]
            # Refine the focal length only when the shot can measure it.
            yield "Refining the lens"
            r2 = _solve(clip, refine_focal=(focal == "measured"), refine_radial=True, kf=kf)
            f0, f1 = before[0], clip.tracking.camera.focal_length
            sane = r2["valid"] and 0.5 < f1 / f0 < 2.0 and abs(clip.tracking.camera.k1) < 0.5
            if sane and r2["error"] < prev_err * 0.97:
                res = r2
                steps.append(("refine_lens", r2))
            else:
                steps.append(("refine_lens_rejected", r2))
                _set_camera_state(clip, before)
                res = yield from resolve(prev_err, "lens_restore")
                if sane and (not res["valid"] or res["error"] > prev_err * 1.25):
                    # The refined lens was fine, just not a clear gain; better than a bad minimum.
                    _set_camera_state(clip, before)
                    yield "Refining the lens"
                    res = _solve(clip, refine_focal=(focal == "measured"), refine_radial=True, kf=kf)
                    steps.append(("refine_lens_kept", res))
    if try_tripod and (not res["valid"] or res["error"] > 2.0):
        yield "Trying a tripod solve"
        r3 = _solve(clip, tripod=True, kf=kf)
        steps.append(("tripod", r3))
        if r3["valid"] and (not res["valid"] or r3["error"] < res["error"]):
            res = r3
            res["tripod"] = True
        else:
            res = yield from resolve(res["error"] if res["valid"] else 1e9, "free_restore")
    report = dict(res)
    report["steps"] = steps
    report["focal"] = focal
    report["tracks_used"] = len(_tracks_with_bundles(clip))
    # Blender can report a "valid" solve built on a handful of tracks, or one whose
    # points miss their markers by pixels. Treat those as failures rather than
    # handing the user a camera that is quietly wrong.
    cams = _camera(clip).reconstruction.cameras
    coverage = len(cams) / max(1, clip.frame_duration)
    if res["valid"] and (report["tracks_used"] < 8 or coverage < 0.8):
        report["valid"] = False
        report["reason"] = "degenerate"
        report["message"] = (f"Only {report['tracks_used']} tracks and {coverage:.0%} of frames solved; "
                             "the result can't be trusted.")
    elif res["valid"] and res["error"] > max_error:
        report["valid"] = False
        report["reason"] = "high_error"
        report["message"] = (f"The best solve misses its tracks by {res['error']:.1f} px on average; "
                             "the camera can't be trusted. Check the focal length and sensor width, "
                             "or mask moving objects.")
    elif not res["valid"]:
        report["reason"] = "solve_failed"
    elif res["error"] > target_error:
        report["reason"] = "above_target"
    for name, r in steps:
        log(f"  {name:<22} valid={r['valid']} error={r.get('error')}")
    return report


def resolve_current(clip, focal_known=False):
    """Re-solve after the tracks were edited (smoothing, cleanup), keeping the lens.

    Uses the solver mode of the last solve, and the same guard as auto_solve: if the
    plain solve lands far worse than the one before it, retry with focal refinement
    (unless the user gave the lens)."""
    rec = _camera(clip).reconstruction
    prev = rec.average_error if rec.is_valid else None
    tripod = clip.tracking.settings.use_tripod_solver
    kf = _Keyframes(clip)
    kf.chosen = bool(prev)  # keep the keyframes the last solve used
    r = _solve(clip, tripod=tripod, kf=kf)
    if prev and not tripod and not focal_known and (not r["valid"] or r["error"] > prev * 1.25):
        r2 = _solve(clip, refine_focal=True, kf=kf)
        if r2["valid"] and (not r["valid"] or r2["error"] < r["error"]):
            r = r2
    return r
