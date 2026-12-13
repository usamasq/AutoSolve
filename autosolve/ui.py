# SPDX-FileCopyrightText: 2025 Usama Bin Shahid
# SPDX-License-Identifier: GPL-3.0-or-later

"""AutoSolve UI panels - Beginner-friendly phase-based workflow."""

import bpy
from bpy.types import Panel

# Track which clip was last displayed (for detecting clip switches)
_last_displayed_clip_fingerprint = ""


def _get_clip_fingerprint(clip):
    """Get fingerprint for clip identification."""
    if not clip:
        return ""
    try:
        import hashlib
        data = f"{clip.size[0]}x{clip.size[1]}_{clip.fps}_{clip.frame_duration}"
        return hashlib.sha256(data.encode()).hexdigest()[:12]
    except Exception:
        return ""


def _sync_clip_state_if_changed(context):
    """
    Detect clip switch and sync state accordingly.
    
    Called on each panel draw to ensure UI reflects current clip's state.
    """
    global _last_displayed_clip_fingerprint
    
    clip = context.edit_movieclip
    if not clip:
        _last_displayed_clip_fingerprint = ""
        return
    
    current_fingerprint = _get_clip_fingerprint(clip)
    
    if current_fingerprint != _last_displayed_clip_fingerprint:
        # Clip changed! Sync state
        if _last_displayed_clip_fingerprint:
            # There was a previous clip - save its behavior data
            try:
                from .clip_state import get_clip_manager
                manager = get_clip_manager()
                manager.update_from_blender(clip, context.scene)
            except Exception as e:
                print(f"AutoSolve: Error syncing clip state: {e}")
        
        _last_displayed_clip_fingerprint = current_fingerprint


# ═══════════════════════════════════════════════════════════════════════════
# HELPER: Determine current workflow phase
# ═══════════════════════════════════════════════════════════════════════════

def get_workflow_phase(context):
    """
    Determine current phase:
    - 'TRACK': No valid solve yet, or currently solving/retrying
    - 'SCENE_SETUP': Solve valid, no camera with tracking animation yet
    - 'REFINE': Camera with tracking animation exists
    """
    # If currently solving, always show TRACK phase
    settings = context.scene.autosolve
    if settings.is_solving:
        return 'TRACK'
    
    clip = context.edit_movieclip
    if clip is None:
        return 'TRACK'
    
    # Check if solve is valid
    has_solve = clip.tracking.reconstruction.is_valid
    
    # Check if ANY camera in scene has animation (from tracking)
    has_tracking_camera = _find_tracking_camera(context) is not None
    
    if has_tracking_camera:
        return 'REFINE'
    elif has_solve:
        return 'SCENE_SETUP'
    else:
        return 'TRACK'


def _find_tracking_camera(context):
    """
    Find a camera with tracking-derived animation for the CURRENT clip.
    """
    clip = context.edit_movieclip
    if not clip:
        return None
    
    # helper to check object
    def is_tracking_camera(obj):
        if not obj or obj.type != 'CAMERA':
            return False
        
        has_valid_solve = clip.tracking.reconstruction.is_valid
            
        # Check constraints
        for constraint in obj.constraints:
            if constraint.type == 'CAMERA_SOLVER':
                # Explicit clip match
                if hasattr(constraint, 'clip') and constraint.clip == clip:
                    return True
                # Implicit match: constraint.clip is None means "use active clip"
                # Safe only if current clip has a valid solve (prevents false positive on switch)
                if hasattr(constraint, 'clip') and constraint.clip is None and has_valid_solve:
                    return True
        
        # Check baked animation (fallback for constraints that were baked out)
        if has_valid_solve:
            if obj.animation_data and obj.animation_data.action:
                return True
                
        return False

    # 1. Check Active Object (most likely candidate after setup)
    if is_tracking_camera(context.view_layer.objects.active):
        return context.view_layer.objects.active

    # 2. Check Scene Camera
    if is_tracking_camera(context.scene.camera):
        return context.scene.camera
    
    # 3. Search all cameras
    for obj in bpy.data.objects:
        if obj.type == 'CAMERA' and is_tracking_camera(obj):
            return obj
    
    return None


def get_quality_rating(error):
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
    else:
        return 1, "Bad"


# ═══════════════════════════════════════════════════════════════════════════
# MAIN PANEL
# ═══════════════════════════════════════════════════════════════════════════

class AUTOSOLVE_PT_main_panel(Panel):
    """Main AutoSolve panel in the Movie Clip Editor."""
    
    bl_label = "AutoSolve"
    bl_idname = "AUTOSOLVE_PT_main_panel"
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'TOOLS'
    bl_category = "AutoSolve"
    bl_order = 0
    
    def draw(self, context):
        layout = self.layout
        clip = context.edit_movieclip
        if clip is None:
            col = layout.column(align=True)
            col.label(text="Open your footage to start", icon='INFO')
            row = layout.row()
            row.scale_y = 1.6
            row.operator("clip.open", text="Open Clip", icon='FILEBROWSER')
            return
        
        # Sync per-clip state when clip changes
        _sync_clip_state_if_changed(context)
        
        # Clip info - compact header with fingerprint indicator
        row = layout.row()
        row.label(text=clip.name, icon='SEQUENCE')
        row.label(text=f"{clip.size[0]}x{clip.size[1]} | {clip.frame_duration}f")




def _draw_result_message(layout, context):
    """What the last Auto-Track & Solve wants the user to know, with the fix in reach."""
    settings = context.scene.autosolve
    if not settings.solve_warning:
        return
    box = layout.box()
    col = box.column(align=True)
    col.alert = not settings.has_solve
    for i, line in enumerate(_wrap(settings.solve_warning, 40)):
        col.label(text=line, icon='ERROR' if i == 0 else 'BLANK1')
    if settings.has_solve and settings.report_focal_status == "ambiguous":
        # Only ask for the lens when the shot couldn't measure it.
        cam = context.edit_movieclip.tracking.camera
        row = box.row(align=True)
        row.prop(cam, "focal_length", text="Focal")
        row.prop(cam, "sensor_width", text="Sensor")
        box.prop(settings, "focal_known", text="Use this lens")


def _wrap(text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur); cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + ([cur] if cur else [])

def _draw_tracking_settings(layout, settings, context):
    col = layout.column(align=True)
    row = col.row(align=True)
    row.prop(settings, "quality_preset", text="")
    row.prop(settings, "footage_type", text="")
    
    row = col.row(align=True)
    row.prop(settings, "tripod_mode", toggle=True, text="Tripod")
    row.prop(settings, "robust_mode", toggle=True, text="Robust")
    row.prop(settings, "batch_tracking", toggle=True, text="Batch")


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 1: TRACKING
# ═══════════════════════════════════════════════════════════════════════════

class AUTOSOLVE_PT_phase1_tracking(Panel):
    """Phase 1: Tracking configuration and execution."""
    
    bl_label = "Step 1: Track"
    bl_idname = "AUTOSOLVE_PT_phase1_tracking"
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'TOOLS'
    bl_category = "AutoSolve"
    bl_parent_id = "AUTOSOLVE_PT_main_panel"
    
    @classmethod
    def poll(cls, context):
        return context.edit_movieclip is not None
    
    def draw_header(self, context):
        phase = get_workflow_phase(context)
        if phase in ('SCENE_SETUP', 'REFINE'):
            self.layout.label(text="", icon='CHECKMARK')
        elif phase == 'TRACK':
            self.layout.label(text="", icon='FORWARD')
    
    def draw(self, context):
        layout = self.layout
        settings = context.scene.autosolve
        phase = get_workflow_phase(context)
        
        # Single outer box for the entire phase
        outer_box = layout.box()
        
        if phase == 'TRACK':
            # ══════════════════════════════════════════════
            # ACTIVE PHASE
            # ══════════════════════════════════════════════
            clip = context.edit_movieclip
            has_tracks = len(clip.tracking.tracks) > 0
            has_solve = clip.tracking.reconstruction.is_valid
            
            # Main action
            if settings.is_solving:
                col = outer_box.column(align=True)
                col.label(text=settings.solve_status, icon='TIME')
                col.prop(settings, "solve_progress", text="")
                col.label(text="Press ESC to cancel", icon='CANCEL')
            elif has_tracks and not has_solve:
                # User has manually added tracks - offer quick solve
                outer_box.label(text="Tracks detected! Ready to solve.", icon='CHECKMARK')
                outer_box.separator()
                
                row = outer_box.row()
                row.scale_y = 2.0
                op = row.operator("clip.solve_camera", text="Solve Camera", icon='PLAY')
                
                outer_box.separator()
                outer_box.label(text="Or start fresh:", icon='INFO')
                row = outer_box.row()
                row.operator("autosolve.core_track_solve", text="Auto-Track & Solve", icon='TRACKING')
            else:
                # Fresh clip - full auto workflow
                outer_box.label(text="One-click camera tracking", icon='LIGHT')
                outer_box.separator()
                
                row = outer_box.row()
                row.scale_y = 2.0
                row.operator("autosolve.core_track_solve", text="Auto-Track & Solve", icon='PLAY')
            
            if not settings.is_solving:
                _draw_result_message(outer_box, context)
        
        else:
            # ══════════════════════════════════════════════
            # COMPLETED
            # ══════════════════════════════════════════════
            
            clip = context.edit_movieclip
            recon = clip.tracking.reconstruction
            num_tracks = len([t for t in clip.tracking.tracks if t.has_bundle])
            
            # Summary
            row = outer_box.row()
            row.label(text=f"{num_tracks} tracks solved", icon='CHECKMARK')
            row.label(text=f"{recon.average_error:.2f}px")
            
            outer_box.separator()
            
            _draw_result_message(outer_box, context)
            
            row = outer_box.row()
            row.scale_y = 1.4
            row.operator("autosolve.core_track_solve", text="Track Again", icon='FILE_REFRESH')


class AUTOSOLVE_PT_lens(Panel):
    """The camera's lens, for when it's known. Most shots don't need it."""
    
    bl_label = "Lens (optional)"
    bl_idname = "AUTOSOLVE_PT_lens"
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'TOOLS'
    bl_category = "AutoSolve"
    bl_parent_id = "AUTOSOLVE_PT_phase1_tracking"
    bl_options = {'DEFAULT_CLOSED'}
    
    @classmethod
    def poll(cls, context):
        return context.edit_movieclip is not None
    
    def draw(self, context):
        layout = self.layout
        settings = context.scene.autosolve
        cam = context.edit_movieclip.tracking.camera
        col = layout.column(align=True)
        col.scale_y = 0.8
        col.label(text="AutoSolve finds the lens itself.", icon='INFO')
        col.label(text="Only set it if you know it.", icon='BLANK1')
        layout.prop(settings, "focal_known", text="I know the lens")
        col = layout.column(align=True)
        col.active = settings.focal_known
        col.prop(cam, "focal_length", text="Focal Length")
        col.prop(cam, "sensor_width", text="Sensor Width")


class AUTOSOLVE_PT_classic(Panel):
    """The 0.2 step-by-step tracker, kept as a fallback."""
    
    bl_label = "Classic Pipeline (fallback)"
    bl_idname = "AUTOSOLVE_PT_classic"
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'TOOLS'
    bl_category = "AutoSolve"
    bl_parent_id = "AUTOSOLVE_PT_phase1_tracking"
    bl_options = {'DEFAULT_CLOSED'}
    
    @classmethod
    def poll(cls, context):
        return context.edit_movieclip is not None and not context.scene.autosolve.is_solving
    
    def draw(self, context):
        layout = self.layout
        settings = context.scene.autosolve
        col = layout.column(align=True)
        col.scale_y = 0.8
        col.label(text="The older tracker, for shots", icon='INFO')
        col.label(text="Auto-Track & Solve can't handle.", icon='BLANK1')
        _draw_tracking_settings(layout, settings, context)
        layout.operator("autosolve.run_solve", text="Classic Track & Solve", icon='TRACKING')


class AUTOSOLVE_PT_region_tools(Panel):
    """Region exclusion tools for problematic areas."""
    
    bl_label = "Region Tools"
    bl_idname = "AUTOSOLVE_PT_region_tools"
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'TOOLS'
    bl_category = "AutoSolve"
    bl_parent_id = "AUTOSOLVE_PT_classic"
    bl_options = {'DEFAULT_CLOSED'}
    
    @classmethod
    def poll(cls, context):
        return context.edit_movieclip is not None
    
    def draw(self, context):
        layout = self.layout
        settings = context.scene.autosolve
        
        outer_box = layout.box()
        
        # Help text
        col = outer_box.column(align=True)
        col.scale_y = 0.8
        col.label(text="Guide the classic tracker", icon='INFO')
        
        outer_box.separator()
        
        # Annotation mode toggle (the key setting)
        outer_box.label(text="Annotation Mode:")
        outer_box.prop(settings, "annotation_mode", text="")
        
        outer_box.separator()
        
        # Draw annotation button (pencil mode)
        row = outer_box.row(align=True)
        row.operator("gpencil.annotate", text="Draw", icon='GREASEPENCIL').mode = 'DRAW'
        row.operator("gpencil.annotate", text="Eraser", icon='PANEL_CLOSE').mode = 'ERASER'
        row.operator("autosolve.clear_annotations", text="Clear", icon='X')


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 2: SCENE SETUP
# ═══════════════════════════════════════════════════════════════════════════

class AUTOSOLVE_PT_phase2_scene(Panel):
    """Phase 2: Scene setup after successful solve."""
    
    bl_label = "Step 2: Setup Scene"
    bl_idname = "AUTOSOLVE_PT_phase2_scene"
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'TOOLS'
    bl_category = "AutoSolve"
    bl_parent_id = "AUTOSOLVE_PT_main_panel"
    
    @classmethod
    def poll(cls, context):
        if context.edit_movieclip is None:
            return False
        return context.edit_movieclip.tracking.reconstruction.is_valid
    
    def draw_header(self, context):
        phase = get_workflow_phase(context)
        if phase == 'REFINE':
            self.layout.label(text="", icon='CHECKMARK')
        elif phase == 'SCENE_SETUP':
            self.layout.label(text="", icon='FORWARD')
    
    def draw(self, context):
        layout = self.layout
        clip = context.edit_movieclip
        recon = clip.tracking.reconstruction
        settings = context.scene.autosolve
        phase = get_workflow_phase(context)
        
        # Single outer box for the entire phase
        outer_box = layout.box()
        
        # Solve Report Box
        if settings.has_solve and settings.report_pipeline == "CORE":
            report_box = outer_box.box()
            report_box.label(text="Solve Summary", icon='TEXT')
            row = report_box.row()
            col1 = row.column()
            col2 = row.column()
            col1.label(text="Tracks:")
            col2.label(text=f"{settings.report_bundles} of {settings.report_after_cleanup} used")
            col1.label(text="Error:")
            col2.label(text=f"{settings.report_error:.2f} px")
            col1.label(text="Focal length:")
            how = {"measured": "measured", "known": "as entered",
                   "ambiguous": "assumed"}.get(settings.report_focal_status, "")
            col2.label(text=f"{settings.report_focal_mm:.1f} mm {f'({how})' if how else ''}")
            col1.label(text="Quality:")
            stars, rating_text = get_quality_rating(settings.report_error)
            col2.label(text=f"{'★' * stars}{'☆' * (5 - stars)} ({rating_text})")
            col1.label(text="Time:")
            col2.label(text=f"{settings.report_total_time:.0f} s")
            outer_box.separator()
        elif settings.has_solve and settings.report_markers_detected:
            report_box = outer_box.box()
            report_box.label(text="Solve Summary Report", icon='TEXT')
            
            row = report_box.row()
            col1 = row.column()
            col1.label(text="Detection:")
            col1.label(text="Tracking (Fwd):")
            col1.label(text="Tracking (Bwd):")
            col1.label(text="Cleanup:")
            col1.label(text="Healing:")
            col1.label(text="Solve:")
            col1.label(text="Quality:")
            col1.label(text="Time:")
            
            col2 = row.column()
            col2.label(text=f"{settings.report_markers_detected} markers")
            col2.label(text=f"{settings.report_survived_forward} tracks")
            col2.label(text=f"{settings.report_survived_backward} tracks")
            col2.label(text=f"{settings.report_after_cleanup} tracks")
            col2.label(text=f"{settings.report_gaps_healed} gaps healed")
            col2.label(text=f"{settings.report_bundles} bundles @ {settings.report_error:.2f}px")
            
            stars, rating_text = get_quality_rating(settings.report_error)
            stars_str = "★" * stars + "☆" * (5 - stars)
            col2.label(text=f"{stars_str} ({rating_text})")
            col2.label(text=f"{settings.report_total_time:.1f}s")
            
            outer_box.separator()
        
        if phase == 'SCENE_SETUP':
            # ══════════════════════════════════════════════
            # ACTIVE PHASE
            # ══════════════════════════════════════════════
            
            # Quality indicator
            error = recon.average_error
            if error < 0.5:
                outer_box.label(text="Excellent quality!", icon='CHECKMARK')
            elif error < 1.0:
                outer_box.label(text="Good quality", icon='INFO')
            else:
                row = outer_box.row()
                row.alert = True
                row.label(text="High error – consider re-tracking", icon='ERROR')
            
            outer_box.separator()
            
            # Guidance
            outer_box.label(text="Set up your 3D scene", icon='LIGHT')
            
            outer_box.separator()
            
            # Action button
            row = outer_box.row()
            row.scale_y = 2.0
            row.operator("autosolve.setup_scene", text="Create 3D Scene", icon='SCENE_DATA')
        
        else:
            # ══════════════════════════════════════════════
            # COMPLETED
            # ══════════════════════════════════════════════
            
            outer_box.label(text="Scene ready!", icon='CHECKMARK')
            
            outer_box.separator()
            
            # Redo
            outer_box.label(text="Need changes?", icon='LOOP_BACK')
            row = outer_box.row()
            row.operator("autosolve.setup_scene", text="Redo Scene Setup", icon='FILE_REFRESH')


# ═══════════════════════════════════════════════════════════════════════════
# PHASE 3: REFINE
# ═══════════════════════════════════════════════════════════════════════════

class AUTOSOLVE_PT_phase3_refine(Panel):
    """Phase 3: Refinement tools after scene setup."""
    
    bl_label = "Step 3: Refine"
    bl_idname = "AUTOSOLVE_PT_phase3_refine"
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'TOOLS'
    bl_category = "AutoSolve"
    bl_parent_id = "AUTOSOLVE_PT_main_panel"
    
    @classmethod
    def poll(cls, context):
        # Show if ANY camera with tracking animation exists
        return _find_tracking_camera(context) is not None
    
    def draw_header(self, context):
        self.layout.label(text="", icon='FORWARD')
    
    def draw(self, context):
        layout = self.layout
        settings = context.scene.autosolve
        
        # Single outer box for the entire phase
        outer_box = layout.box()
        
        # Guidance
        outer_box.label(text="Polish your results", icon='LIGHT')
        
        outer_box.separator()
        
        # Smoothing tools
        outer_box.label(text="Reduce Jitter:", icon='MOD_SMOOTH')
        
        # Strength slider
        col = outer_box.column(align=True)
        col.prop(settings, "track_smooth_factor", text="Smoothing", slider=True)
        
        # Button
        row = outer_box.row(align=True)
        row.scale_y = 1.4
        row.operator("autosolve.smooth_tracks", text="Apply Smoothing", icon='CURVE_PATH')
        
        outer_box.separator()
        
        # Clean Bad Tracks Section
        outer_box.label(text="Clean Bad Tracks:", icon='TRACKING_BACKWARDS')
        col = outer_box.column(align=True)
        col.prop(settings, "select_error_threshold", text="Threshold", slider=True)
        
        row = outer_box.row(align=True)
        row.scale_y = 1.4
        row.operator("autosolve.select_high_error", text="Select High Error", icon='RESTRICT_SELECT_OFF')
        row.operator("autosolve.resolve", text="Clean & Re-Solve", icon='FILE_REFRESH')
        
        outer_box.separator()
        
        # Restart options
        outer_box.label(text="Need to restart?", icon='LOOP_BACK')
        row = outer_box.row(align=True)
        row.operator("autosolve.core_track_solve", text="Track Again", icon='TRACKING')
        row.operator("autosolve.setup_scene", text="Redo Scene", icon='SCENE_DATA')
        
        


# ═══════════════════════════════════════════════════════════════════════════
# REGISTRATION
# ═══════════════════════════════════════════════════════════════════════════

classes = (
    AUTOSOLVE_PT_main_panel,
    AUTOSOLVE_PT_phase1_tracking,
    AUTOSOLVE_PT_lens,
    AUTOSOLVE_PT_classic,
    AUTOSOLVE_PT_region_tools,
    AUTOSOLVE_PT_phase2_scene,
    AUTOSOLVE_PT_phase3_refine,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)



