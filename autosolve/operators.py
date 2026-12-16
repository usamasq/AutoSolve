# SPDX-FileCopyrightText: 2025 Usama Bin Shahid
# SPDX-License-Identifier: GPL-3.0-or-later

"""Masking before Auto-Track & Solve; the steps after it: Create 3D Scene, Reduce Jitter."""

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
                      "The floor is found automatically; Set Floor changes it afterwards")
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
        from .core import compositor
        pins = compositor.pinned(context.scene)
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
            scene_setup.finish(context.scene, clip, floor_found=bool(n))
            # Blender's setup made a new compositor tree: pin the planes on it again.
            from .core.plane_blender import planes_object
            planes = planes_object(clip)
            for name in pins:
                if planes is not None and (p := planes.plane_tracks.get(name)) is not None:
                    compositor.pin(context.scene, clip, p)
        except Exception as e:
            self.report({'ERROR'}, f"Creating the scene failed: {e}")
            return {'CANCELLED'}
        if n:
            self.report({'INFO'}, f"Scene created, floor found from {n} {how} tracks. Wrong floor? Click Set Floor")
        else:
            self.report({'WARNING'}, "Scene created, but no floor was found: click Set Floor, then the ground")
        return {'FINISHED'}


class AUTOSOLVE_OT_smooth_tracks(Operator):
    bl_idname = "autosolve.smooth_tracks"
    bl_label = "Reduce Jitter"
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
        from .core.plane_blender import show
        show(clip, planes=False)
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


def _clip_space(context):
    space = getattr(context, "space_data", None)
    return space if getattr(space, "type", "") == "CLIP_EDITOR" else None


class AUTOSOLVE_OT_mask_edit(Operator):
    bl_idname = "autosolve.mask_edit"
    bl_label = "Mask Moving Things"
    bl_description = ("Draw around people, cars and anything else that moves on its own, and "
                      "Auto-Track & Solve leaves them alone. Opens the Clip Editor's mask mode")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return getattr(context, "edit_movieclip", None) is not None and _clip_space(context) is not None

    def execute(self, context):
        clip, space = context.edit_movieclip, _clip_space(context)
        # This clip's mask; else the one open in the Clip Editor, now chosen by the user.
        mask = clip.autosolve_mask
        if mask is None and space.mask is not None and not any(
                c.autosolve_mask == space.mask for c in bpy.data.movieclips if c != clip):
            mask = space.mask  # still showing another clip's mask is no reason to share it
        if mask is None:
            mask = bpy.data.masks.new(name="AutoSolve mask")
            mask.layers.active = mask.layers.new(name="Moving things")
        clip.autosolve_mask = mask
        from .core.plane_blender import show
        show(clip, planes=False)
        space.mask = mask
        space.mode = 'MASK'
        space.show_mask_overlay = True
        self.report({'INFO'}, "On a frame where it's in view: Shift+A adds a shape, Ctrl+click draws one")
        return {'FINISHED'}


class AUTOSOLVE_OT_mask_done(Operator):
    bl_idname = "autosolve.mask_done"
    bl_label = "Done"
    bl_description = ("Leave mask mode. Auto-Track & Solve uses the mask from now on, following each "
                      "shape from the frame it was drawn or last moved on")
    bl_options = {'REGISTER'}

    @classmethod
    def poll(cls, context):
        space = _clip_space(context)
        return space is not None and space.mode == 'MASK'

    def execute(self, context):
        _clip_space(context).mode = 'TRACKING'
        return {'FINISHED'}


class AUTOSOLVE_OT_mask_clear(Operator):
    bl_idname = "autosolve.mask_clear"
    bl_label = "Track Without the Mask"
    bl_description = ("Auto-Track & Solve uses the whole frame again. The mask stays in the file "
                      "(Blender's mask list), so you can pick it again in mask mode")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return getattr(context, "edit_movieclip", None) is not None

    def execute(self, context):
        clip, space = context.edit_movieclip, _clip_space(context)
        if space is not None and space.mask is not None and space.mask == clip.autosolve_mask:
            space.mask = None
        clip.autosolve_mask = None
        return {'FINISHED'}


class AUTOSOLVE_OT_plane_add(Operator):
    bl_idname = "autosolve.plane_add"
    bl_label = "Add Plane"
    bl_description = ("Add a plane track on this frame, to follow a flat surface (a screen, a sign, a "
                      "wall) and pin an image or video on it. Drag its corners onto the surface, "
                      "then Track Plane")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        return getattr(context, "edit_movieclip", None) is not None and _clip_space(context) is not None

    def execute(self, context):
        from .core.plane_blender import add_plane
        from .core.coords import scene_frame_to_clip_frame
        clip, space = context.edit_movieclip, _clip_space(context)
        frame = scene_frame_to_clip_frame(context.scene.frame_current, clip.frame_start)
        if not 1 <= frame <= clip.frame_duration:
            self.report({'ERROR'}, "Go to a frame of the clip first")
            return {'CANCELLED'}
        plane = add_plane(clip, frame)
        space.mode = 'TRACKING'
        self.report({'INFO'}, f"{plane.name} added: drag its 4 corners onto the surface's corners, "
                              "then click Track Plane")
        return {'FINISHED'}


class AUTOSOLVE_OT_plane_view(Operator):
    bl_idname = "autosolve.plane_view"
    bl_label = "Show"
    bl_description = "What the Clip Editor shows: the camera's tracks or the planes"
    bl_options = {'REGISTER', 'UNDO'}

    planes: bpy.props.BoolProperty(options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, props):
        return ("Show the planes in the Clip Editor" if props.planes
                else "Show the camera's tracks in the Clip Editor")

    @classmethod
    def poll(cls, context):
        from .core.plane_blender import planes_object
        clip = getattr(context, "edit_movieclip", None)
        return clip is not None and planes_object(clip) is not None

    def execute(self, context):
        from .core.plane_blender import show
        show(context.edit_movieclip, self.planes)
        return {'FINISHED'}


class AUTOSOLVE_OT_plane_pin(Operator):
    bl_idname = "autosolve.plane_pin"
    bl_label = "Put on Render"
    bl_description = ("Lay the plane's image on the footage in the render, following the plane "
                      "(adds it to the compositor). Render Frame shows it")
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        from .core.plane_blender import active_plane
        clip = getattr(context, "edit_movieclip", None)
        plane = active_plane(clip) if clip else None
        return plane is not None and plane.image is not None

    def execute(self, context):
        from .core import compositor
        from .core.plane_blender import active_plane
        clip = context.edit_movieclip
        plane = active_plane(clip)
        try:
            compositor.pin(context.scene, clip, plane)
        except ValueError as e:
            self.report({'ERROR'}, f"Can't put it on the render: {e}")
            return {'CANCELLED'}
        self.report({'INFO'}, f"{plane.image.name} is on {plane.name} in the render: press F12 to see it")
        return {'FINISHED'}


class AUTOSOLVE_OT_plane_unpin(Operator):
    bl_idname = "autosolve.plane_unpin"
    bl_label = "Take Off Render"
    bl_description = "Take the plane's image out of the render (the compositor)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from .core import compositor
        from .core.plane_blender import active_plane
        plane = active_plane(context.edit_movieclip)
        if plane is None or not compositor.unpin(context.scene, plane.name):
            return {'CANCELLED'}
        return {'FINISHED'}


classes = (AUTOSOLVE_OT_setup_scene, AUTOSOLVE_OT_smooth_tracks,
           AUTOSOLVE_OT_mask_edit, AUTOSOLVE_OT_mask_done, AUTOSOLVE_OT_mask_clear,
           AUTOSOLVE_OT_plane_add, AUTOSOLVE_OT_plane_view, AUTOSOLVE_OT_plane_pin,
           AUTOSOLVE_OT_plane_unpin)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
