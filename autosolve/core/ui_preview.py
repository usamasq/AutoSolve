# SPDX-License-Identifier: GPL-3.0-or-later
"""'Auto-Track & Solve': one click on the Core pipeline, the main button since 0.3.

Dense tracking runs in a worker thread on raw frames (no bpy calls there), so the
UI stays responsive. Writing tracks and solving happen on the main thread.
The same structure will host the AI backend: only the tracker call changes.
"""
import threading
import bpy
from bpy.types import Operator, Panel

_job = {}


def _settings(context):
    """The add-on's scene settings, or None when only this module is registered (tests)."""
    return getattr(context.scene, "autosolve", None)


class Cancelled(Exception):
    pass


def _track_worker(reader, state):
    """Runs off the main thread: no bpy calls. Stops at the next frame once state['cancel'] is set."""
    try:
        from .backends import lk
        from . import filters
        def progress(p, msg):
            if state.get("cancel"):
                raise Cancelled
            state["progress"], state["message"] = p, msg
        ts = lk.track(reader, progress=progress)
        state["message"] = "Rejecting tracks that don't fit a rigid scene..."
        ts = filters.best_tracks(filters.epipolar_filter(ts), max_tracks=160)
        if state.get("cancel"):
            raise Cancelled
        state["result"] = ts
    except Cancelled:
        state["cancelled"] = True
    except Exception as e:  # reported on the main thread
        state["error"] = f"{type(e).__name__}: {e}"


class AUTOSOLVE_OT_core_track_solve(Operator):
    bl_idname = "autosolve.core_track_solve"
    bl_label = "Auto-Track & Solve"
    bl_description = ("Dense feature tracking with rigid-scene filtering, then Blender's solver "
                      "with automatic pruning and lens refinement. Replaces the camera's tracks; "
                      "if no reliable solve is found, existing tracks are put back")
    bl_options = {"REGISTER", "UNDO"}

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
        try:
            reader = reader_for_clip(clip)
        except (IOError, OSError) as e:
            self.report({"ERROR"}, f"Can't read the footage: {e}")
            return {"CANCELLED"}
        self.clip_name = clip.name
        self.expected = (reader.start, reader.count)  # the clip frames the footage covers
        state = {"progress": 0.0, "message": "Starting..."}
        _job.clear(); _job.update(running=True, state=state)
        self.thread = threading.Thread(target=_track_worker, args=(reader, state), daemon=True)
        self.thread.start()
        wm = context.window_manager
        self.timer = wm.event_timer_add(0.25, window=context.window)
        wm.progress_begin(0, 100)
        wm.modal_handler_add(self)
        settings = _settings(context)
        if settings:
            settings.is_solving = True
            settings.solve_progress = 0.0
            settings.solve_status = state["message"]
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        state = _job["state"]
        if event.type == "ESC":
            state["cancel"] = True  # the worker stops at its next frame
            self._end(context)
            self.report({"WARNING"}, "Cancelled; the clip was not changed")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        context.window_manager.progress_update(int(state["progress"] * 80))
        context.workspace.status_text_set(f"AutoSolve: {state['message']}")
        settings = _settings(context)
        if settings:
            settings.solve_progress = state["progress"] * 0.8
            settings.solve_status = state["message"]
            if context.area:
                context.area.tag_redraw()
        if self.thread.is_alive():
            return {"RUNNING_MODAL"}
        self._end(context)
        if "error" in state:
            self.report({"ERROR"}, f"Tracking failed: {state['error']}")
            return {"CANCELLED"}
        return self._finish(context, state["result"])

    def _finish(self, context, ts):
        from . import tracks, solve
        from .snapshot import TrackSnapshot
        clip = bpy.data.movieclips.get(self.clip_name)
        if clip is None:
            self.report({"ERROR"}, "The clip was removed while tracking; nothing was changed")
            return {"CANCELLED"}
        first, count = getattr(self, "expected", (0, clip.frame_duration))
        if (ts.first_index, ts.length) != (first, count):
            self.report({"ERROR"}, f"Decoded {ts.length} frames but Blender shows {count}, "
                                   "so tracks would land on the wrong frames. "
                                   "This usually means variable frame rate: transcode to a constant "
                                   "frame rate or use the classic pipeline. The clip was not changed")
            return {"CANCELLED"}
        snap = TrackSnapshot(clip)
        try:
            snap.clear_tracks()
            n = tracks.write_to_clip(ts, clip, prefix="AS",
                                     tracking_object=clip.tracking.objects[snap.camera_index])
            settings = _settings(context)
            rep = solve.auto_solve(clip, focal_known=bool(settings and settings.focal_known))
        except Exception as e:
            snap.restore()
            self.report({"ERROR"}, f"Solve failed ({type(e).__name__}: {e}); the clip was restored")
            return {"CANCELLED"}
        restored = False
        if not rep["valid"] and snap.track_count:
            snap.restore()  # the user's own tracks are worth more than ours
            restored = True
        else:
            snap.finish()
        warning = ""
        loose_px = 1.0 * max(1.0, clip.size[1] / 1080)  # 1 px at 1080p, scaled with resolution
        if rep["valid"] and rep["error"] > loose_px:
            warning = (f"The solve misses its tracks by {rep['error']:.2f} px on average, which is high: "
                       "the camera may drift. Moving objects, reflections or a wrong focal length are "
                       "the usual causes. ")
        if rep["valid"] and rep.get("focal") == "ambiguous":
            warning += (f"This camera move can't measure the focal length, so "
                       f"{clip.tracking.camera.focal_length:.1f} mm was assumed. If inserted objects look "
                       "wrong, enter the real focal length and sensor width, tick 'I know the focal "
                       "length' and solve again.")
        elif not rep["valid"]:
            warning = rep.get("message", "") or "No reliable solve."
        settings = _settings(context)
        if settings:
            settings.has_solve = bool(rep["valid"])
            settings.solve_error = rep["error"] if rep["valid"] else 0.0
            settings.point_count = rep.get("tracks_used", 0) if rep["valid"] else 0
            settings.solve_warning = warning
        focal_note = {"measured": " (measured)", "known": " (as entered)",
                      "ambiguous": " (assumed: check it)"}.get(rep.get("focal"), "")
        if rep["valid"]:
            self.report({"WARNING"} if warning else {"INFO"},
                        f"Solved: {rep['error']:.2f} px from {rep['tracks_used']} of {n} tracks, "
                        f"focal {clip.tracking.camera.focal_length:.1f} mm{focal_note}")
        elif restored:
            self.report({"WARNING"}, f"No reliable solve ({rep.get('reason')}). {rep.get('message', '')} "
                                     f"Your {snap.track_count} tracks were put back.")
        else:
            self.report({"WARNING"}, f"No reliable solve ({rep.get('reason')}). {rep.get('message', '')} "
                                     f"{n} tracks were kept for manual work.")
        return {"FINISHED"}

    def _end(self, context):
        wm = context.window_manager
        wm.event_timer_remove(self.timer)
        wm.progress_end()
        context.workspace.status_text_set(None)
        _job["running"] = False
        settings = _settings(context)
        if settings:
            settings.is_solving = False
            settings.solve_status = ""
        if context.area:
            context.area.tag_redraw()


classes = (AUTOSOLVE_OT_core_track_solve,)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
