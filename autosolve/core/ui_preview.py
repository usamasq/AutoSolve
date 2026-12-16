# SPDX-License-Identifier: GPL-3.0-or-later
"""'Auto-Track & Solve': the one button.

Tracking runs in a worker thread on raw frames (no bpy calls there), so the UI stays
responsive. Writing tracks and solving happen on the main thread.
"""
import threading
import time
import bpy
from bpy.types import Operator

_job = {}


def _settings(context):
    """The add-on's scene settings, or None when only this module is registered (tests)."""
    return getattr(context.scene, "autosolve", None)


def _sync_scene_to_clip(scene, clip):
    """Match the scene to the footage, so nobody has to set frame range, frame rate or
    resolution by hand. Rational rates (23.976, 29.97, 59.94) stay exact."""
    scene.frame_start = clip.frame_start
    scene.frame_end = clip.frame_start + clip.frame_duration - 1
    if clip.fps > 0:
        for nominal in (24, 30, 60, 120):
            if abs(clip.fps - nominal * 1000 / 1001) < 0.01:
                scene.render.fps, scene.render.fps_base = nominal * 1000, 1001.0
                break
        else:
            if abs(clip.fps - round(clip.fps)) < 0.001:
                scene.render.fps, scene.render.fps_base = round(clip.fps), 1.0
            else:
                scene.render.fps, scene.render.fps_base = round(clip.fps * 1000), 1000.0
    if clip.size[0] > 0:
        scene.render.resolution_x, scene.render.resolution_y = clip.size
        scene.render.resolution_percentage = 100
        scene.render.pixel_aspect_x = clip.tracking.camera.pixel_aspect  # anamorphic footage
        scene.render.pixel_aspect_y = 1.0
    scene.active_clip = clip


class Cancelled(Exception):
    pass


def mask_for(context):
    """The mask the user chose for this clip (Mask Moving Things), or None if there is
    none or it has no shapes. A mask that is only open in the Clip Editor (a roto for the
    compositor, say) is not used until the user picks it."""
    from .masks import shape_count
    clip = getattr(context, "edit_movieclip", None)
    mask = getattr(clip, "autosolve_mask", None)
    return mask if mask is not None and shape_count(mask) else None


class MaskJob:
    """The mask, read on the main thread; followed and turned into an Excluder in the
    tracking thread (that needs the frames)."""

    def __init__(self, plan, small_reader, reader):
        self.plan, self.small, self.reader = plan, small_reader, reader

    def excluder(self, progress=None):
        from . import masks, mask_follow
        if any(shape["follow"] for shape in self.plan):
            imgs = mask_follow.Frames()
            for _, img in self.small:
                imgs.append(img)
                if progress:
                    progress(0.5 * len(imgs) / max(1, self.small.count))
            per_frame = mask_follow.follow(self.plan, imgs, self.small.scale,
                                           progress=progress and (lambda p: progress(0.5 + 0.5 * p)))
        else:
            per_frame = [[] for _ in range(self.reader.count)]
            for shape in self.plan:
                for t, poly in shape["frames"].items():
                    per_frame[t].append((poly, shape["inverted"]))
        return masks.Excluder(per_frame, self.reader.width, self.reader.height, self.reader.scale)


def _mask_job(context, clip, reader):
    """A MaskJob for the clip's mask, or None. Main thread (reads the mask)."""
    from . import masks, mask_follow
    from .frames import reader_for_clip
    mask = mask_for(context)
    if mask is None:
        return None
    count = reader.count if reader.count is not None else reader.total
    plan = masks.plan(mask, clip, context.scene, reader.start, count,
                      anchor_frame=context.scene.frame_current)
    small = reader_for_clip(clip, max_side=mask_follow.MAX_SIDE) if any(p["follow"] for p in plan) else None
    return MaskJob(plan, small, reader)


def _track_worker(reader, state, exclude=None):
    """Runs off the main thread: no bpy calls. Stops at the next frame once state['cancel'] is set.
    exclude: a masks.Excluder, or a MaskJob that makes one here."""
    try:
        from .backends import lk
        from . import filters
        def progress(p, msg):
            if state.get("cancel"):
                raise Cancelled
            state["progress"], state["message"] = p, msg
        if isinstance(exclude, MaskJob):
            exclude = exclude.excluder(lambda p: progress(0.0, f"Following the mask ({p:.0%})"))
        ts = lk.track(reader, progress=progress, exclude=exclude)
        state["message"] = "Rejecting tracks that don't fit a rigid scene..."
        ts = filters.best_tracks(filters.epipolar_filter(ts), max_tracks=160)
        if state.get("cancel"):
            raise Cancelled
        state["result"] = ts
    except Cancelled:
        state["cancelled"] = True
    except Exception as e:  # reported on the main thread
        state["error"] = f"{type(e).__name__}: {e}"


def _show_result(op, context, clip, rep, n, t0, fail_tail=""):
    """Tell the user how the solve went: the panel's summary and warning, and a report."""
    warning, steps = "", []
    loose_px = 1.0 * max(1.0, clip.size[1] / 1080)  # 1 px at 1080p, scaled with resolution
    if rep["valid"] and rep["error"] > loose_px:
        warning = (f"The camera may drift: the solve misses its tracks by {rep['error']:.2f} px. "
                   "Usually something in the shot moves on its own (people, cars, reflections): "
                   "mask it and track again. ")
        steps.append("mask")
    if rep["valid"] and rep.get("focal") == "ambiguous":
        warning += (f"This camera move can't reveal the lens, so "
                    f"{clip.tracking.camera.focal_length:.0f} mm was assumed. If 3D objects slide or "
                    "look the wrong size, enter your lens and solve again. Phones: about 24-26 mm "
                    "(ultra-wide 13 mm) with sensor 36 mm.")
        steps.append("lens")
    elif not rep["valid"]:
        warning = rep.get("message", "") or "No reliable solve."
        steps = {"degenerate": ["mask"], "high_error": ["mask", "lens"],
                 "solve_failed": ["mask", "lens"]}.get(rep.get("reason"), [])
    settings = _settings(context)
    if settings:
        settings.has_solve = bool(rep["valid"])
        settings.solve_warning = warning
        settings.next_steps = ",".join(steps)
        settings.report_tracks_used = rep.get("tracks_used", 0) if rep["valid"] else 0
        settings.report_tracks_written = n
        settings.report_error = rep["error"] if rep["valid"] else 0.0
        settings.report_focal_mm = clip.tracking.camera.focal_length
        settings.report_focal_status = rep.get("focal", "")
        settings.report_total_time = time.time() - t0
    focal_note = {"measured": " (measured)", "known": " (as entered)",
                  "ambiguous": " (assumed: check it)"}.get(rep.get("focal"), "")
    if rep["valid"]:
        op.report({"WARNING"} if warning else {"INFO"},
                  f"Solved: {rep['error']:.2f} px from {rep['tracks_used']} of {n} tracks, "
                  f"focal {clip.tracking.camera.focal_length:.1f} mm{focal_note}")
    else:
        op.report({"WARNING"}, f"No reliable solve ({rep.get('reason')}). {rep.get('message', '')} {fail_tail}")


# ── Solving, one Blender solve per step ─────────────────────────────────────
# solve.solve_steps yields before each of Blender's solves. The modal operators run one
# step per timer tick, so Blender redraws, shows progress and answers ESC between
# solves instead of freezing for the whole solve. The same steps run to the end in one
# go when there is no event loop (_finish, tests).

TRACK_SHARE = 0.6  # of the progress bar, when tracking comes first


def _status(op, context, message, progress):
    settings = _settings(context)
    if settings:
        settings.solve_progress = progress
        settings.solve_status = message
    wm = context.window_manager
    if getattr(op, "timer", None) is not None and wm is not None:
        wm.progress_update(int(progress * 100))
        context.workspace.status_text_set(f"AutoSolve: {message}")
        if context.area:
            context.area.tag_redraw()


def _start_solving(op, context, clip, snap, n, start, **kw):
    """op solves clip's camera tracks; snap restores them on failure or ESC."""
    from . import solve
    settings = _settings(context)
    op.clip_name, op.snap, op.n_written, op.solves, op.progress0 = clip.name, snap, n, 0, start
    op.steps = solve.solve_steps(clip, focal_known=bool(settings and settings.focal_known),
                                 log=lambda *a: None, **kw)


def _solve_tick(op, context):
    """Runs one solve. Returns None while there is more to do, else the operator's result."""
    try:
        message = next(op.steps)
    except StopIteration as done:
        return _solved(op, context, done.value)
    except Exception as e:
        op.snap.restore()
        op.report({"ERROR"}, f"Solve failed ({type(e).__name__}: {e}); the clip was restored")
        return {"CANCELLED"}
    op.solves += 1
    # The number of solves varies (6 to 15); this creeps towards the end without knowing it.
    _status(op, context, message + "...",
            op.progress0 + (1 - op.progress0) * (1 - 0.85 ** op.solves))
    return None


def _cancel_solving(op):
    op.steps.close()
    op.snap.restore()


def _solved(op, context, rep):
    clip = bpy.data.movieclips.get(op.clip_name)
    if clip is None:  # removed (or renamed) while solving
        op.report({"WARNING"}, "The clip went away during the solve; nothing to report")
        return {"CANCELLED"}
    snap, n = op.snap, op.n_written
    if rep["valid"]:
        snap.finish()
        tail = ""
    elif getattr(op, "keep_new_tracks", False) and not snap.track_count:
        snap.finish()
        tail = f"{n} tracks were kept for manual work."
    else:
        snap.restore()  # the user's own tracks are worth more than ours
        tail = (f"Your {snap.track_count} tracks were put back." if getattr(op, "keep_new_tracks", False)
                else "The clip was left as it was.")
    _show_result(op, context, clip, rep, n, getattr(op, "t0", time.time()), tail)
    return {"FINISHED"}


def _run_to_end(op, context):
    while True:
        r = _solve_tick(op, context)
        if r is not None:
            return r


class _Modal:
    """Timer, progress and status text shared by the two operators."""

    def _begin_modal(self, context):
        wm = context.window_manager
        self.timer = wm.event_timer_add(0.1, window=context.window)
        wm.progress_begin(0, 100)
        wm.modal_handler_add(self)
        _job.clear()
        _job["running"] = True
        settings = _settings(context)
        if settings:
            settings.is_solving = True
            settings.solve_progress = 0.0

    def _end(self, context):
        wm = context.window_manager
        wm.event_timer_remove(self.timer)
        self.timer = None
        wm.progress_end()
        context.workspace.status_text_set(None)
        _job["running"] = False
        settings = _settings(context)
        if settings:
            settings.is_solving = False
            settings.solve_status = ""
        if context.area:
            context.area.tag_redraw()


class AUTOSOLVE_OT_solve_tracks(_Modal, Operator):
    bl_idname = "autosolve.solve_tracks"
    bl_label = "Solve These Tracks"
    bl_description = ("Solve the camera from the tracks already on the clip, with AutoSolve's lens "
                      "search and checks. No tracks are added or deleted")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        clip = getattr(context, "edit_movieclip", None)
        if clip is None or _job.get("running"):
            return False
        from .snapshot import camera_object
        return len(camera_object(clip)[1].tracks) >= 8

    use_lens: bpy.props.BoolProperty(
        name="Use This Lens", default=False, options={"SKIP_SAVE"},
        description="Solve with the focal length and sensor width as entered, without measuring")

    def _start(self, context):
        from .snapshot import TrackSnapshot, camera_object
        clip = context.edit_movieclip
        settings = _settings(context)
        if self.use_lens and settings:
            settings.focal_known = True
        _sync_scene_to_clip(context.scene, clip)
        from .plane_blender import show
        show(clip, planes=False)  # the camera's tracks are what changes
        self.t0 = time.time()
        self.timer = None
        # No pruning: these are the user's tracks, so none are deleted.
        _start_solving(self, context, clip, TrackSnapshot(clip), len(camera_object(clip)[1].tracks),
                       0.0, max_prune_rounds=0)

    def execute(self, context):  # no event loop (scripts, tests): run to the end
        self._start(context)
        return _run_to_end(self, context)

    def invoke(self, context, event):
        self._start(context)
        self._begin_modal(context)
        _status(self, context, "Solving...", 0.0)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            _cancel_solving(self)
            self._end(context)
            self.report({"WARNING"}, "Cancelled; the clip was left as it was")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        r = _solve_tick(self, context)
        if r is None:
            return {"RUNNING_MODAL"}
        self._end(context)
        return r


class AUTOSOLVE_OT_core_track_solve(_Modal, Operator):
    bl_idname = "autosolve.core_track_solve"
    bl_label = "Auto-Track & Solve"
    bl_description = ("Track the footage, measure the lens and solve the camera. Replaces the "
                      "camera's tracks; if no reliable solve is found, existing tracks are put back. "
                      "ESC cancels at any point")
    bl_options = {"REGISTER", "UNDO"}
    keep_new_tracks = True  # a failed run on a clip without tracks keeps ours for manual work

    @classmethod
    def poll(cls, context):
        if getattr(context, "edit_movieclip", None) is None or _job.get("running"):
            return False
        settings = _settings(context)
        return not (settings and settings.is_solving)

    def invoke(self, context, event):
        from .snapshot import camera_object
        n = len(camera_object(context.edit_movieclip)[1].tracks)
        if n:
            return context.window_manager.invoke_confirm(
                self, event, title="Replace tracks?",
                message=f"Replace this clip's {n} camera tracks? They come back if the solve fails, "
                        "and Ctrl+Z undoes it.",
                confirm_text="Replace", icon="WARNING")
        return self.execute(context)

    def execute(self, context):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.report({"ERROR"}, "OpenCV wheel missing: reinstall AutoSolve from the platform zip")
            return {"CANCELLED"}
        clip = context.edit_movieclip
        if clip.frame_duration < 10:
            self.report({"ERROR"}, "Clip needs at least 10 frames")
            return {"CANCELLED"}
        from .frames import reader_for_clip
        from .coords import TRACK_MAX_SIDE
        try:
            reader = reader_for_clip(clip, max_side=TRACK_MAX_SIDE)
        except (IOError, OSError) as e:
            self.report({"ERROR"}, f"Can't read the footage: {e}")
            return {"CANCELLED"}
        try:
            exclude = _mask_job(context, clip, reader)
        except ValueError as e:  # the mask is one AutoSolve can't use, said in words
            self.report({"ERROR"}, f"Can't use the mask: {e}")
            return {"CANCELLED"}
        except Exception as e:
            self.report({"ERROR"}, f"Can't read the mask ({type(e).__name__}: {e}); nothing was changed")
            return {"CANCELLED"}
        self.masked = exclude is not None
        self.clip_name = clip.name
        self.expected = (reader.start, reader.count)  # the clip frames the footage covers
        self.t0 = time.time()
        self.phase = "track"
        _sync_scene_to_clip(context.scene, clip)
        from .plane_blender import show
        show(clip, planes=False)  # the camera's tracks are what changes
        self._begin_modal(context)
        self.state = {"progress": 0.0, "message": "Starting..."}
        _job["state"] = self.state
        self.thread = threading.Thread(target=_track_worker, args=(reader, self.state, exclude), daemon=True)
        self.thread.start()
        _status(self, context, self.state["message"], 0.0)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            if self.phase == "track":
                self.state["cancel"] = True  # the worker stops at its next frame
                msg = "Cancelled; the clip was not changed"
            else:
                _cancel_solving(self)
                msg = "Cancelled; the clip was put back as it was"
            self._end(context)
            self.report({"WARNING"}, msg)
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        if self.phase == "solve":
            r = _solve_tick(self, context)
            if r is None:
                return {"RUNNING_MODAL"}
            self._end(context)
            return r
        state = self.state
        _status(self, context, state["message"], state["progress"] * TRACK_SHARE)
        if self.thread.is_alive():
            return {"RUNNING_MODAL"}
        if "error" in state:
            self._end(context)
            self.report({"ERROR"}, f"Tracking failed: {state['error']}")
            return {"CANCELLED"}
        r = self._begin_solve(context, state["result"])
        if r is not None:
            self._end(context)
            return r
        self.phase = "solve"
        _status(self, context, "Measuring the lens...", TRACK_SHARE)
        return {"RUNNING_MODAL"}

    def _begin_solve(self, context, ts):
        """Write the tracks and set up the solve. Returns a result only if it can't start."""
        from . import tracks
        from .snapshot import TrackSnapshot
        clip = bpy.data.movieclips.get(self.clip_name)
        if clip is None:
            self.report({"ERROR"}, "The clip was removed while tracking; nothing was changed")
            return {"CANCELLED"}
        first, count = getattr(self, "expected", (0, clip.frame_duration))
        if (ts.first_index, ts.length) != (first, count):
            self.report({"ERROR"}, f"Decoded {ts.length} frames but Blender shows {count}, "
                                   "so tracks would land on the wrong frames. "
                                   "This usually means variable frame rate (common on phones): "
                                   "convert it to a constant frame rate. The clip was not changed")
            return {"CANCELLED"}
        from .solve import MIN_BUNDLES
        if getattr(self, "masked", False) and ts.count < MIN_BUNDLES:
            # Solving would fail with a message about the camera; the mask is the reason.
            self.report({"ERROR"}, f"The mask leaves too little to track ({ts.count} tracks outside it). "
                                   "Mask only the things that move, not the background. "
                                   "The clip was not changed")
            return {"CANCELLED"}
        snap = TrackSnapshot(clip)
        try:
            snap.clear_tracks()
            n = tracks.write_to_clip(ts, clip, prefix="AS",
                                     tracking_object=clip.tracking.objects[snap.camera_index])
            _start_solving(self, context, clip, snap, n, TRACK_SHARE)
        except Exception as e:
            snap.restore()
            self.report({"ERROR"}, f"Solve failed ({type(e).__name__}: {e}); the clip was restored")
            return {"CANCELLED"}
        return None

    def _finish(self, context, ts):
        """Write, solve and report in one go (no event loop: scripts and tests)."""
        self.keep_new_tracks = True
        r = AUTOSOLVE_OT_core_track_solve._begin_solve(self, context, ts)
        return r if r is not None else _run_to_end(self, context)


# ── Plane tracking ───────────────────────────────────────────────────────────

def _plane_worker(reader, t0, quad, state):
    """Off the main thread: follows the quad through the footage (core/plane.py)."""
    try:
        from . import plane

        def progress(p):
            state["progress"] = p
            state["message"] = f"Tracking the plane ({p:.0%})"
        out = plane.track(((i - reader.start, img) for i, img in reader), t0, quad, reader.count,
                          progress=progress, cancelled=lambda: state.get("cancel"))
        if out is None:
            state["cancelled"] = True
        else:
            state["result"] = out
    except Exception as e:  # reported on the main thread
        state["error"] = f"{type(e).__name__}: {e}"


class AUTOSOLVE_OT_plane_track(_Modal, Operator):
    bl_idname = "autosolve.plane_track"
    bl_label = "Track Plane"
    bl_description = ("Follow the plane's corners through the whole shot, both ways from this frame. "
                      "Place them on the flat surface's corners here first")
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from .plane_blender import active_plane
        clip = getattr(context, "edit_movieclip", None)
        return clip is not None and not _job.get("running") and active_plane(clip) is not None

    def execute(self, context):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.report({"ERROR"}, "OpenCV wheel missing: reinstall AutoSolve from the platform zip")
            return {"CANCELLED"}
        from .frames import reader_for_clip
        from .coords import TRACK_MAX_SIDE, scene_frame_to_clip_frame
        from .plane_blender import active_plane, corners_at
        from .plane_blender import start_frame
        clip = context.edit_movieclip
        plane = active_plane(clip)
        current = scene_frame_to_clip_frame(context.scene.frame_current, clip.frame_start)
        frame = start_frame(clip, plane, current)
        if frame is None:
            self.report({"ERROR"}, "First drag the plane's 4 corners onto the surface's corners")
            return {"CANCELLED"}
        quad = corners_at(clip, plane, frame)
        try:
            reader = reader_for_clip(clip, max_side=TRACK_MAX_SIDE)
        except (IOError, OSError) as e:
            self.report({"ERROR"}, f"Can't read the footage: {e}")
            return {"CANCELLED"}
        t0 = frame - 1 - reader.start
        if quad is None or not 0 <= t0 < reader.count:
            self.report({"ERROR"}, "Go to a frame of the clip where the plane's corners are on the surface")
            return {"CANCELLED"}
        self.clip_name, self.plane_name, self.frame = clip.name, plane.name, frame
        self.start, self.span = reader.start, (reader.start + 1, reader.start + reader.count)
        self._begin_modal(context)
        self.state = {"progress": 0.0, "message": "Tracking the plane..."}
        _job["state"] = self.state
        self.thread = threading.Thread(target=_plane_worker, daemon=True,
                                       args=(reader, t0, quad * reader.scale, self.state))
        self.scale = reader.scale
        self.thread.start()
        _status(self, context, self.state["message"], 0.0)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            self.state["cancel"] = True
            self._end(context)
            self.report({"WARNING"}, "Cancelled; the plane was not changed")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        _status(self, context, self.state["message"], self.state["progress"])
        if self.thread.is_alive():
            return {"RUNNING_MODAL"}
        self._end(context)
        return self._finish(context, self.state)

    def _finish(self, context, state):
        """Write the result (main thread). Also used without the modal (tests)."""
        from .plane_blender import planes_object, write
        if "error" in state:
            self.report({"ERROR"}, f"Plane tracking failed: {state['error']}")
            return {"CANCELLED"}
        if state.get("cancelled"):
            return {"CANCELLED"}
        clip = bpy.data.movieclips.get(self.clip_name)
        obj = planes_object(clip) if clip else None
        plane = obj.plane_tracks.get(self.plane_name) if obj else None
        if plane is None:
            self.report({"ERROR"}, "The plane was removed while tracking; nothing was changed")
            return {"CANCELLED"}
        result = {t + self.start + 1: q / self.scale for t, q in state["result"].items()}
        write(clip, plane, result)
        first, last = min(result), max(result)
        lost = first > self.span[0] or last < self.span[1]
        msg = f"Plane tracked from frame {self.frame} on frames {first}-{last}"
        if lost:
            msg += (" of " + f"{self.span[0]}-{self.span[1]}: lost beyond that (the surface left the "
                    "picture, went behind something, or has too little detail). To go on, place the "
                    "corners on a frame there and track again; frames already tracked are kept")
        self.report({"WARNING"} if lost else {"INFO"}, msg)
        return {"FINISHED"}


classes = (AUTOSOLVE_OT_core_track_solve, AUTOSOLVE_OT_solve_tracks, AUTOSOLVE_OT_plane_track)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
