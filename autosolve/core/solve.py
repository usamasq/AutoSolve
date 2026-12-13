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


def _solve(clip, tripod=False, refine_focal=False, refine_radial=False, keyframes=True):
    s = clip.tracking.settings
    s.use_tripod_solver = tripod
    s.use_keyframe_selection = keyframes and not tripod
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
    return {"valid": bool(r.is_valid), "error": float(r.average_error) if r.is_valid else None,
            "cameras": len(r.cameras)}


def _tracks_with_bundles(clip):
    return [t for t in _camera(clip).tracks if t.has_bundle]


def _remove(clip, tracks):
    obj = _camera(clip)
    clip.tracking.active_object_index = list(clip.tracking.objects).index(obj)
    names = {t.name for t in tracks}
    for t in obj.tracks:
        t.select = t.name in names
    with clip_editor(clip):
        bpy.ops.clip.delete_track(confirm=False)


def _camera_state(clip):
    c = clip.tracking.camera
    return (c.focal_length, c.k1, c.k2, c.k3)


def _set_camera_state(clip, st):
    c = clip.tracking.camera
    c.focal_length, c.k1, c.k2, c.k3 = st


def auto_solve(clip, target_error=0.5, prune_factor=3.0, min_tracks=24, max_prune_rounds=4,
               refine_lens=True, try_tripod=True, log=print):
    """Returns a report dict. Leaves the best reconstruction on the clip."""
    steps = []
    n0 = len(_camera(clip).tracks)
    if n0 < 8:
        return {"valid": False, "reason": "too_few_tracks", "steps": steps,
                "message": f"Only {n0} tracks; at least 8 are needed."}
    res = _solve(clip)
    steps.append(("solve", res))
    if res["valid"]:
        # Prune: drop tracks whose error is far above the typical track error.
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
            _remove(clip, bad)
            res = _solve(clip)
            steps.append((f"prune{rnd + 1} -{len(bad)}", res))
            if not res["valid"]:
                break
        if res["valid"] and refine_lens:
            before = _camera_state(clip)
            prev_err = res["error"]
            r2 = _solve(clip, refine_focal=True, refine_radial=True)
            f0, f1 = before[0], clip.tracking.camera.focal_length
            sane = r2["valid"] and 0.5 < f1 / f0 < 2.0 and abs(clip.tracking.camera.k1) < 0.5
            if sane and r2["error"] < prev_err * 0.97:
                res = r2
                steps.append(("refine_lens", r2))
            else:
                _set_camera_state(clip, before)
                res = _solve(clip)
                steps.append(("refine_lens_rejected", r2))
    if try_tripod and (not res["valid"] or res["error"] > 2.0):
        r3 = _solve(clip, tripod=True)
        steps.append(("tripod", r3))
        if r3["valid"] and (not res["valid"] or r3["error"] < res["error"]):
            res = r3
            res["tripod"] = True
        else:
            _solve(clip)  # restore the free-camera solve
    report = dict(res)
    report["steps"] = steps
    report["tracks_used"] = len(_tracks_with_bundles(clip))
    # Blender can report a "valid" solve built on a handful of tracks. Treat that as
    # a failure rather than handing the user a camera that is quietly wrong.
    cams = _camera(clip).reconstruction.cameras
    coverage = len(cams) / max(1, clip.frame_duration)
    if res["valid"] and (report["tracks_used"] < 8 or coverage < 0.8):
        report["valid"] = False
        report["reason"] = "degenerate"
        report["message"] = (f"Only {report['tracks_used']} tracks and {coverage:.0%} of frames solved; "
                             "the result can't be trusted.")
    if report.get("reason") == "degenerate":
        pass
    elif not res["valid"]:
        report["reason"] = "solve_failed"
    elif res["error"] > target_error:
        report["reason"] = "above_target"
    for name, r in steps:
        log(f"  {name:<22} valid={r['valid']} error={r.get('error')}")
    return report
