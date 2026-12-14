# SPDX-FileCopyrightText: 2025 Usama Bin Shahid
# SPDX-License-Identifier: GPL-3.0-or-later

"""The steps after Auto-Track & Solve: create the 3D scene, smooth the tracks."""

import bpy
from bpy.types import Operator


def _camera_obj(clip):
    return next(o for o in clip.tracking.objects if o.is_camera)


def _match_render_to_clip(scene, clip):
    scene.render.resolution_x, scene.render.resolution_y = clip.size
    scene.frame_start = clip.frame_start
    scene.frame_end = clip.frame_start + clip.frame_duration - 1


class AUTOSOLVE_OT_setup_scene(Operator):
    bl_idname = "autosolve.setup_scene"
    bl_label = "Create 3D Scene"
    bl_description = ("Create the tracked camera, the footage behind the render, a level floor that "
                      "catches shadows, a sun and an example cube, ready to render with Cycles. "
                      "To choose the floor yourself, select 3 tracks on the ground first")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        clip = getattr(context, "edit_movieclip", None)
        return clip is not None and _camera_obj(clip).reconstruction.is_valid

    def execute(self, context):
        clip = context.edit_movieclip
        _match_render_to_clip(context.scene, clip)
        obj = _camera_obj(clip)
        clip.tracking.active_object_index = list(clip.tracking.objects).index(obj)
        chosen = [t for t in obj.tracks if t.select and t.has_bundle]
        try:
            if len(chosen) >= 3:
                # The user picked the floor: three of them define it, all of them the origin.
                names = {t.name for t in chosen}
                for t in obj.tracks:
                    t.select = t.name in [c.name for c in chosen[:3]]
                bpy.ops.clip.set_plane(plane='FLOOR')
                for t in obj.tracks:
                    t.select = t.name in names
                bpy.ops.clip.set_origin()
                n, how = len(chosen), "your"
            else:
                from .core import floor
                n, how = floor.auto_floor(clip), "detected"
            bpy.ops.clip.setup_tracking_scene()
            from .core import scene as scene_setup
            notes = scene_setup.finish(context.scene, clip, floor_found=bool(n))
        except Exception as e:
            self.report({'ERROR'}, f"Creating the scene failed: {e}")
            return {'CANCELLED'}
        if n:
            self.report({'INFO'}, f"Scene created; floor set from {n} {how} tracks; {notes}")
        else:
            self.report({'WARNING'}, "Scene created, but no floor was found. To level it, select 3 "
                                     "tracks on the ground and click Create 3D Scene again")
        return {'FINISHED'}


class AUTOSOLVE_OT_smooth_tracks(Operator):
    bl_idname = "autosolve.smooth_tracks"
    bl_label = "Apply Smoothing"
    bl_description = ("Even out jitter in the tracks and solve again. Keeps the lens and the floor. "
                      "Ctrl+Z undoes it")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        clip = getattr(context, "edit_movieclip", None)
        return clip is not None and _camera_obj(clip).reconstruction.is_valid

    def execute(self, context):
        from .core import smoothing, solve
        clip = context.edit_movieclip
        settings = context.scene.autosolve
        before = _camera_obj(clip).reconstruction.average_error
        moved = smoothing.smooth_tracks(_camera_obj(clip).tracks, settings.track_smooth_factor)
        if not moved:
            self.report({'WARNING'}, "Nothing to smooth: the tracks are too short or smoothing is 0")
            return {'CANCELLED'}
        r = solve.resolve_current(clip, focal_known=settings.focal_known)
        if not r["valid"]:
            # FINISHED, not CANCELLED: the tracks changed, so Ctrl+Z must be able to undo it.
            self.report({'ERROR'}, "The solve failed after smoothing; press Ctrl+Z to undo")
            return {'FINISHED'}
        settings.report_error = r["error"]
        self.report({'INFO'}, f"Smoothed {moved} markers: {before:.2f} px -> {r['error']:.2f} px")
        return {'FINISHED'}


classes = (AUTOSOLVE_OT_setup_scene, AUTOSOLVE_OT_smooth_tracks)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
