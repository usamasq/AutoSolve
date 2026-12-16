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


MIN_BUNDLES = 8  # tracks placed in 3D: fewer is no solve


def _solve(clip, tripod=False, refine_focal=False, refine_radial=False, kf=None):
    s = clip.tracking.settings
    s.use_tripod_solver = tripod
    s.use_keyframe_selection = (kf is None or kf.use_selection()) and not tripod
    s.refine_intrinsics_focal_length = refine_focal
    s.refine_intrinsics_radial_distortion = refine_radial
    s.refine_intrinsics_principal_point = False
    s.refine_intrinsics_tangential_distortion = False
    # Blender solves the active tracking object: make it the camera (a plane track may
    # have left its own object active), and put the user's choice back after.
    active = clip.tracking.active_object_index
    clip.tracking.active_object_index = list(clip.tracking.objects).index(_camera(clip))
    with clip_editor(clip):
        try:
            bpy.ops.clip.solve_camera()
        except RuntimeError as e:
            return {"valid": False, "error": None, "message": str(e).strip()}
        finally:
            clip.tracking.active_object_index = active
    r = _camera(clip).reconstruction
    valid = bool(r.is_valid)
    if valid and len(_tracks_with_bundles(clip)) < MIN_BUNDLES:
        # Blender calls a solve valid when the start went wrong and it placed one or two
        # tracks; their error is near zero, so it would win every comparison.
        valid = False
    if kf is not None:
        kf.solved(valid, tripod)
    return {"valid": valid, "error": float(r.average_error) if valid else None,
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


LADDER_FRAMES = 100  # the focal ladder solves on about this many frames


def _thin_frames(clip, keys, max_frames=LADDER_FRAMES):
    """Mute every marker off every k-th frame (keeping the keyframes), so a solve uses
    about max_frames frames. Returns what to undo (see _mute)."""
    frames = sorted({m.frame for t in _camera(clip).tracks for m in t.markers})
    if len(frames) <= max_frames:
        return []
    step = -(-len(frames) // max_frames)
    keep = set(frames[::step]) | set(keys or ())
    changed = []
    for t in _camera(clip).tracks:
        for m in t.markers:
            if m.frame not in keep and not m.mute:
                m.mute = True
                changed.append((t.name, m.frame, True))
    return changed


def _camera_state(clip):
    c = clip.tracking.camera
    return (c.focal_length, c.k1, c.k2, c.k3)


def _set_camera_state(clip, st):
    c = clip.tracking.camera
    c.focal_length, c.k1, c.k2, c.k3 = st


def _equiv(clip, mm35):
    """A 35 mm-equivalent focal length in this clip's sensor units."""
    return mm35 * clip.tracking.camera.sensor_width / 36.0


LADDER_MM = (12, 16, 20, 24, 28, 35, 45, 60, 80, 110)  # 35 mm-equivalent focal lengths tried
NEAR = 1.10   # errors within 10% of the best count as "as good"
SPAN = 1.6    # measured when the "as good" focal lengths lie within this ratio of each other
BLOWUP = 10.0  # a fixed-lens solve this much worse than the best started badly: ignore it
DIP = 1.10    # a shallow dip: both ends of the curve at least 10% worse than the best
GOOD_PICK = 3.0  # px: a keyframe selection whose solve is under this is kept
AGREE = 1.10  # refines from either side ending within 10% of each other measured the lens


def _focal_probe(clip, f_user, log, ours=None):  # a generator: see solve_steps
    """Measure the focal length from the error curve over a ladder of lenses.

    Solving at fixed focal lengths from 12 to 110 mm (35 mm equivalent) and comparing
    the errors tells measurable shots from the rest: a dip, with clearly worse errors
    at wider and longer lenses, gives the focal length; a flat curve (a push-in, a slow
    slide, a pan) means the shot can't tell, and the user's value is kept if it fits
    as well as any. A shallow dip is settled by refining from either side of it: if
    both runs end at the same focal length, that is it. Refining the focal length from a few starts instead stopped short
    on real footage, where the curve is shallow: none of eight Pexels clips measured.
    Returns (focal length to use or None, "measured"/"ambiguous"/"unknown", best) where
    best is (error, focal, start, keyframes).
    """
    k = _camera_state(clip)[1:]
    obj = _camera(clip)
    fs = [_equiv(clip, mm) for mm in LADDER_MM]
    if all(abs(f_user / f - 1) > 0.1 for f in fs):
        fs = sorted(fs + [f_user])
    keys = ours
    if keys is None:
        # Blender's keyframe selection takes seconds per solve: choose once and reuse.
        # A selection whose solve blew up (a bad lens guess) gives poor keyframes and a
        # noisy curve, so then try another lens.
        picked = None
        for f in (_equiv(clip, 28), f_user, _equiv(clip, 20)):
            _set_camera_state(clip, (f, *k))
            yield "Measuring the lens"
            r = _solve(clip, kf=_Keyframes(clip))
            if r["valid"] and (picked is None or r["error"] < picked[0]):
                picked = (r["error"], (obj.keyframe_a, obj.keyframe_b))
            if picked and picked[0] < GOOD_PICK:
                break
        keys = picked[1] if picked else None
    errs = {}
    # The ladder only compares lenses with each other: on a long clip every k-th frame
    # tells them apart as well and solves several times faster.
    thinned = _thin_frames(clip, keys) if keys else []
    try:
        for f in fs:
            _set_camera_state(clip, (f, *k))
            if keys:
                obj.keyframe_a, obj.keyframe_b = keys
            yield "Measuring the lens"
            r = _solve(clip, kf=_Keyframes(clip, chosen=bool(keys)))
            errs[f] = r["error"] if r["valid"] else None
    finally:
        _mute_undo(thinned, clip)
    log("  focal curve: " + " ".join(f"{f:.0f}:{e:.2f}" if e is not None else f"{f:.0f}:-" for f, e in errs.items()))
    _set_camera_state(clip, (f_user, *k))
    valid = {f: e for f, e in errs.items() if e is not None}
    if not valid:
        return None, "unknown", None
    f_best = min(valid, key=valid.get)
    e_best = valid[f_best]
    sane = {f: e for f, e in valid.items() if e < BLOWUP * e_best}
    near = [f for f, e in sane.items() if e <= e_best * NEAR]
    worse_wide = any(f < min(near) for f in sane)
    worse_long = any(f > max(near) for f in sane)
    if max(near) / min(near) <= SPAN and worse_wide and worse_long:
        # Measured. The ladder's steps are ~30% apart: refine from the dip.
        _set_camera_state(clip, (f_best, *k))
        if keys:
            obj.keyframe_a, obj.keyframe_b = keys
        yield "Measuring the lens"
        r = _solve(clip, refine_focal=True, kf=_Keyframes(clip, chosen=bool(keys)))
        f1 = clip.tracking.camera.focal_length
        if r["valid"] and r["error"] <= e_best * 1.05 and 1 / 1.4 < f1 / f_best < 1.4:
            log(f"  focal measured: {f1:.1f} mm (curve {f_best:.1f})")
            # This solve stays on the clip: solve_steps uses it rather than repeating it.
            return f1, "measured", (r["error"], f1, f_best, keys, r)
        _set_camera_state(clip, (f_user, *k))
        log(f"  focal measured: {f_best:.1f} mm")
        return f_best, "measured", (e_best, f_best, f_best, keys)
    # A shallow dip: refining from either side of it settles whether the shot measures
    # the lens (both runs end at the same focal length) or not. Only with a dip at all:
    # on a flat curve both runs drift to the same arbitrary value (cine_slide_85mm: 19 mm).
    lo, hi = min(sane), max(sane)
    dip = sane[lo] >= e_best * DIP and sane[hi] >= e_best * DIP
    ends = []
    for start in ((f_best / SPAN, f_best * SPAN) if dip else ()):
        _set_camera_state(clip, (start, *k))
        if keys:
            obj.keyframe_a, obj.keyframe_b = keys
        yield "Measuring the lens"
        r = _solve(clip, refine_focal=True, kf=_Keyframes(clip, chosen=bool(keys)))
        if r["valid"]:
            ends.append((r["error"], clip.tracking.camera.focal_length))
    _set_camera_state(clip, (f_user, *k))
    if ends:
        log("  focal refines: " + " ".join(f"{f:.1f} ({e:.3f})" for e, f in ends))
    if len(ends) == 2:
        (e1, f1), (e2, f2) = ends
        if max(f1, f2) / min(f1, f2) < AGREE and max(e1, e2) <= min(e1, e2) * 1.05 and min(e1, e2) <= e_best * 1.05:
            f_meas = (f1 + f2) / 2
            log(f"  focal measured: {f_meas:.1f} mm (both sides agree)")
            return f_meas, "measured", (min(e1, e2), f_meas, f_meas, keys)
    # Ambiguous: keep the user's value if it fits about as well, else the best guess.
    nearest = min(valid, key=lambda f: abs(f / f_user - 1))
    guess = f_user if abs(nearest / f_user - 1) <= 0.1 and valid[nearest] <= e_best * NEAR else f_best
    log(f"  focal ambiguous: using {guess:.1f} mm")
    return (None if guess == f_user else guess), "ambiguous", (valid.get(guess, e_best), guess, guess, keys)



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
    lens0 = _camera_state(clip)[1:]  # distortion as the probe started from it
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
    if best_probe and len(best_probe) > 4:
        res = dict(best_probe[4])  # the probe's last solve, at the measured focal length
    else:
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
                r = r2
        if focal == "measured" and best_probe and (not r["valid"] or r["error"] > ref_err * 1.25):
            # Still far off: repeat the probe's solve from its exact start, which found the
            # reference minimum (on a well-posed shot it finds it again: three runs of
            # four real clips matched to 0.001 px). The aerial Pexels clip
            # went from 0.37 px to 1.33 px without this.
            before = _camera_state(clip)
            _set_camera_state(clip, (best_probe[2], *lens0))
            if best_probe[3]:
                _camera(clip).keyframe_a, _camera(clip).keyframe_b = best_probe[3]
            yield "Checking the solve"
            r3 = _solve(clip, refine_focal=True, kf=kf)
            steps.append((name + "_probe_again", r3))
            if r3["valid"] and (not r["valid"] or r3["error"] < r["error"]):
                return r3
            _set_camera_state(clip, before)
            yield "Checking the solve"
            r = _solve(clip, kf=kf)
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
    if res["valid"] and (report["tracks_used"] < MIN_BUNDLES or coverage < 0.8):
        report["valid"] = False
        report["reason"] = "degenerate"
        report["message"] = (f"Only {report['tracks_used']} tracks and {coverage:.0%} of the frames could "
                             "be placed. The tracker needs still, detailed things in view: blur, "
                             "darkness, plain walls or people filling the frame stop it. Mask what "
                             "moves and track again, or use a sharper, steadier shot.")
    elif res["valid"] and res["error"] > max_error * max(1.0, clip.size[1] / 1080):
        # max_error is at 1080p, the scale the quality rating uses: 6 px on 4K is 3 px on HD.
        report["valid"] = False
        report["reason"] = "high_error"
        report["message"] = (f"The best solve misses its tracks by {res['error']:.1f} px on average, too "
                             "much to trust. Mask anything that moves on its own (people, cars, "
                             "reflections) and track again. If you know the lens, enter it.")
    elif not res["valid"]:
        report["reason"] = "solve_failed"
        report["message"] = ("Blender couldn't build a camera from these tracks. The camera has to "
                             "move a little, not only turn on the spot. Mask anything that moves and "
                             "track again; if you know the lens, enter it.")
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
