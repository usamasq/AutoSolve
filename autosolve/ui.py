# SPDX-FileCopyrightText: 2025 Usama Bin Shahid
# SPDX-License-Identifier: GPL-3.0-or-later

"""AutoSolve's panel in the Movie Clip Editor.

One panel that shows the next thing to do: Open Clip, then Auto-Track & Solve, then
Create 3D Scene, then the scene tools (Set Floor, add things to the shot, Render).
A finished step shrinks to one line. Explanations live in the buttons' tooltips, not
in the panel.
"""

import bpy
from bpy.types import Panel

from . import ui_place


# ── State ──────────────────────────────────────────────────────────────────

def get_workflow_phase(context):
    """'TRACK' (no solve yet, or solving), 'SCENE_SETUP' (solved, no scene yet) or
    'REFINE' (a camera follows the solve)."""
    if context.scene.autosolve.is_solving:
        return 'TRACK'
    clip = context.edit_movieclip
    if clip is None:
        return 'TRACK'
    if _find_tracking_camera(context) is not None:
        return 'REFINE'
    if clip.tracking.reconstruction.is_valid:
        return 'SCENE_SETUP'
    return 'TRACK'


def _find_tracking_camera(context):
    """A camera that follows the current clip's solve (constraint or baked)."""
    clip = context.edit_movieclip
    if not clip:
        return None
    has_valid_solve = clip.tracking.reconstruction.is_valid

    def is_tracking_camera(obj):
        if not obj or obj.type != 'CAMERA':
            return False
        for c in obj.constraints:
            if c.type == 'CAMERA_SOLVER':
                if c.clip == clip:
                    return True
                # No clip set means "the scene's active clip": only trust it with a solve.
                if c.clip is None and has_valid_solve:
                    return True
        return bool(has_valid_solve and obj.animation_data and obj.animation_data.action)

    for obj in (context.view_layer.objects.active, context.scene.camera):
        if is_tracking_camera(obj):
            return obj
    return next((o for o in bpy.data.objects if is_tracking_camera(o)), None)


def get_quality_rating(error, height=1080):
    """Stars for a solve error, judged relative to 1080p (the same scale as the warnings)."""
    error = error / max(1.0, height / 1080)
    if error <= 0.0:
        return 0, "No Solve"
    if error < 0.5:
        return 5, "Excellent"
    elif error < 1.0:
        return 4, "Good"
    elif error < 1.5:
        return 3, "Fair"
    elif error < 2.0:
        return 2, "Poor"
    return 1, "Bad"


def _wrap(text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur); cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + ([cur] if cur else [])


# ── Pieces ─────────────────────────────────────────────────────────────────

def _big(layout, op, text, icon, scale=1.8):
    row = layout.row()
    row.scale_y = scale
    return row.operator(op, text=text, icon=icon)


def _draw_result(layout, context):
    """The solve in one line: quality, error, lens."""
    settings = context.scene.autosolve
    clip = context.edit_movieclip
    error = settings.report_error if settings.has_solve else clip.tracking.reconstruction.average_error
    stars, rating = get_quality_rating(error, clip.size[1])
    col = layout.column(align=True)
    col.label(text=f"{'★' * stars}{'☆' * (5 - stars)}  {rating}, {error:.2f} px", icon='CHECKMARK')
    if settings.has_solve:
        how = {"measured": "measured", "known": "as entered",
               "ambiguous": "assumed"}.get(settings.report_focal_status, "")
        col.label(text=f"Lens {settings.report_focal_mm:.0f} mm {how}, "
                       f"{settings.report_tracks_used} tracks", icon='BLANK1')


def _draw_message(layout, context, in_track_step=False):
    """What the last Auto-Track & Solve wants the user to know, with the fix right under
    it: the mask button, the lens fields, and the button that tries again."""
    settings = context.scene.autosolve
    if not settings.solve_warning:
        return
    steps = set(filter(None, settings.next_steps.split(",")))
    box = layout.box()
    col = box.column(align=True)
    col.alert = not settings.has_solve
    for i, line in enumerate(_wrap(settings.solve_warning, 38)):
        col.label(text=line, icon='ERROR' if i == 0 else 'BLANK1')
    clip = context.edit_movieclip
    if "lens" in steps:
        cam = clip.tracking.camera
        row = box.row(align=True)
        row.prop(cam, "focal_length", text="Focal")
        row.prop(cam, "sensor_width", text="Sensor")
        # Without this the next run measures the lens again and the entry is lost.
        box.prop(settings, "focal_known", text="Use this lens")
    if "mask" in steps:
        _draw_mask(box, context)
    if in_track_step:
        return  # Auto-Track & Solve is the big button right above
    if "mask" in steps:
        box.operator("autosolve.core_track_solve", text="Track Again", icon='FILE_REFRESH')
    elif "lens" in steps:
        # The tracks are fine; only the lens changes: solving them again is enough.
        box.operator("autosolve.solve_tracks", text="Solve With This Lens", icon='FILE_REFRESH').use_lens = True


MASK_HINT = ("On a frame where it's in view:", "Shift+A: add a square or circle",
             "(or Ctrl+click an outline)", "G moves it, S scales it",
             "Each shape is followed through", "the shot from where you drew it")


def _draw_mask(layout, context):
    """Masking: the button, the how-to while drawing, or the mask in use."""
    from .core.ui_preview import mask_for
    from .core.masks import shape_count
    space = getattr(context, "space_data", None)
    if getattr(space, "type", "") == 'CLIP_EDITOR' and space.mode == 'MASK':
        box = layout.box()
        col = box.column(align=True)
        for i, line in enumerate(MASK_HINT):
            col.label(text=line, icon='MOD_MASK' if i == 0 else 'BLANK1')
        box.operator("autosolve.mask_done", text="Done", icon='CHECKMARK')
        return
    mask = mask_for(context)
    if mask is None:
        layout.operator("autosolve.mask_edit", text="Mask Moving Things", icon='MOD_MASK')
        return
    n = shape_count(mask)
    row = layout.row(align=True)
    row.label(text=f"Masked: {n} thing{'s' if n != 1 else ''}, followed", icon='MOD_MASK')
    row.operator("autosolve.mask_edit", text="", icon='GREASEPENCIL')
    row.operator("autosolve.mask_clear", text="", icon='X')


def draw_scene_tools(layout, context):
    """Set Floor / Set Wall, the things to add, and Render. Also drawn in the 3D View."""
    active = ui_place.active_kind()
    if active:
        box = layout.box()
        box.label(text=ui_place.hint(active), icon='RESTRICT_SELECT_OFF')
        row = box.row()
        row.operator("autosolve.place_done", text="Done", icon='CHECKMARK')

    col = layout.column(align=True)
    col.label(text="Ground")
    row = col.row(align=True)
    row.scale_y = 1.3
    for kind in ("FLOOR", "WALL"):
        op = row.operator("autosolve.place", text=ui_place.KIND_NAMES[kind],
                          icon=ui_place.KIND_ICONS[kind], depress=(active == kind))
        op.kind = kind

    col = layout.column(align=True)
    col.label(text="Add to the shot")
    grid = col.grid_flow(row_major=True, columns=3, even_columns=True, align=True)
    grid.scale_y = 1.3
    for kind in ("CUBE", "PLANE", "TEXT", "EMPTY", "SHADOW"):
        # "Shadow Catcher" doesn't fit a third of the sidebar; its tooltip says the rest.
        op = grid.operator("autosolve.place", text="Shadow" if kind == "SHADOW" else ui_place.KIND_NAMES[kind],
                           icon=ui_place.KIND_ICONS[kind], depress=(active == kind))
        op.kind = kind

    layout.separator()
    row = layout.row()
    row.scale_y = 1.5
    row.operator("render.render", text="Render Frame (F12)", icon='RENDER_STILL')


# ── Panels ─────────────────────────────────────────────────────────────────

class AUTOSOLVE_PT_main_panel(Panel):
    """AutoSolve: the next step, and the result of the last."""
    bl_label = "AutoSolve"
    bl_idname = "AUTOSOLVE_PT_main_panel"
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'TOOLS'
    bl_category = "AutoSolve"
    bl_order = 0

    def draw(self, context):
        layout = self.layout
        clip = context.edit_movieclip
        settings = context.scene.autosolve
        if clip is None:
            layout.label(text="Open your footage to start")
            _big(layout, "clip.open", "Open Clip", 'FILEBROWSER')
            return

        if settings.is_solving:
            col = layout.column(align=True)
            col.label(text=settings.solve_status, icon='TIME')
            col.prop(settings, "solve_progress", text="")
            col.label(text="ESC to cancel", icon='BLANK1')
            return

        phase = get_workflow_phase(context)
        if phase == 'TRACK':
            layout.label(text="1. Track the camera")
            _big(layout, "autosolve.core_track_solve", "Auto-Track & Solve", 'PLAY')
            if len(clip.tracking.tracks) > 0:
                # The user's own tracks, or kept from a failed run.
                layout.operator("autosolve.solve_tracks", text="Solve These Tracks", icon='CAMERA_DATA')
            if "mask" not in settings.next_steps or not settings.solve_warning:
                _draw_mask(layout, context)
            _draw_message(layout, context, in_track_step=True)
            return

        _draw_result(layout, context)
        _draw_message(layout, context)
        if phase == 'SCENE_SETUP':
            layout.separator()
            layout.label(text="2. Make the 3D scene")
            _big(layout, "autosolve.setup_scene", "Create 3D Scene", 'SCENE_DATA')
            return

        layout.separator()
        layout.label(text="3. Put things in the shot")
        draw_scene_tools(layout, context)


class AUTOSOLVE_PT_lens(Panel):
    """The camera's lens, for when it's known. Most shots don't need it."""
    bl_label = "Lens"
    bl_idname = "AUTOSOLVE_PT_lens"
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'TOOLS'
    bl_category = "AutoSolve"
    bl_parent_id = "AUTOSOLVE_PT_main_panel"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return context.edit_movieclip is not None and get_workflow_phase(context) == 'TRACK'

    def draw(self, context):
        layout = self.layout
        settings = context.scene.autosolve
        cam = context.edit_movieclip.tracking.camera
        layout.prop(settings, "focal_known", text="I know the lens")
        col = layout.column(align=True)
        col.active = settings.focal_known
        col.prop(cam, "focal_length", text="Focal Length")
        col.prop(cam, "sensor_width", text="Sensor Width")


class AUTOSOLVE_PT_more(Panel):
    """Less common: smoothing, and starting a step over."""
    bl_label = "More"
    bl_idname = "AUTOSOLVE_PT_more"
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'TOOLS'
    bl_category = "AutoSolve"
    bl_parent_id = "AUTOSOLVE_PT_main_panel"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return (context.edit_movieclip is not None and not context.scene.autosolve.is_solving
                and get_workflow_phase(context) != 'TRACK')

    def draw(self, context):
        layout = self.layout
        settings = context.scene.autosolve
        if get_workflow_phase(context) == 'REFINE':
            col = layout.column(align=True)
            col.prop(settings, "track_smooth_factor", text="Smoothing", slider=True)
            col.operator("autosolve.smooth_tracks", text="Reduce Jitter", icon='MOD_SMOOTH')
            layout.operator("autosolve.setup_scene", text="Create 3D Scene Again", icon='FILE_REFRESH')
        _draw_mask(layout, context)
        layout.operator("autosolve.core_track_solve", text="Track Again", icon='FILE_REFRESH')


PLANE_HINT = ("Follows a flat surface (a screen,", "a sign, a wall) to pin an image on it")
PLANE_PLACE = ("Drag its 4 corners onto the", "surface's corners, on any frame")


class AUTOSOLVE_PT_plane(Panel):
    """Plane tracking: a flat surface followed through the shot (core/plane.py)."""
    bl_label = "Plane Track"
    bl_idname = "AUTOSOLVE_PT_plane"
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'TOOLS'
    bl_category = "AutoSolve"
    bl_parent_id = "AUTOSOLVE_PT_main_panel"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return context.edit_movieclip is not None and not context.scene.autosolve.is_solving

    def draw(self, context):
        from .core.plane_blender import active_plane, planes_object
        layout = self.layout
        clip = context.edit_movieclip
        plane = active_plane(clip)
        if plane is None:
            col = layout.column(align=True)
            for i, line in enumerate(PLANE_HINT):
                col.label(text=line, icon='INFO' if i == 0 else 'BLANK1')
            layout.operator("autosolve.plane_add", icon='MESH_PLANE')
            return
        if clip.tracking.objects.active != planes_object(clip):
            # Blender shows only the active tracking object's plane tracks.
            layout.operator("autosolve.plane_show", icon='HIDE_OFF')
        tracked = [m.frame for m in plane.markers if not m.mute]
        box = layout.box()
        col = box.column(align=True)
        col.label(text=plane.name + (" (click a plane to pick another)" if len(planes_object(clip).plane_tracks) > 1
                                     else ""), icon='MESH_PLANE')
        if len(tracked) > 1:
            col.label(text=f"Tracked: frames {min(tracked)}-{max(tracked)}", icon='CHECKMARK')
        else:
            for line in PLANE_PLACE:
                col.label(text=line, icon='BLANK1')
        box.operator("autosolve.plane_track", text="Track Plane Again" if len(tracked) > 1 else "Track Plane",
                     icon='TRACKING_FORWARDS')
        col = layout.column(align=True)
        col.label(text="Image shown on it:")
        col.template_ID(plane, "image", open="image.open")
        if plane.image is not None:
            col.prop(plane, "image_opacity", text="Opacity", slider=True)
        layout.operator("autosolve.plane_add", text="Add Another Plane", icon='ADD')


classes = (
    AUTOSOLVE_PT_main_panel,
    AUTOSOLVE_PT_lens,
    AUTOSOLVE_PT_more,
    AUTOSOLVE_PT_plane,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
