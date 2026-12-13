# SPDX-FileCopyrightText: 2025 Usama Bin Shahid
# SPDX-License-Identifier: GPL-3.0-or-later

"""
AutoSolve properties module.

Defines all PropertyGroups for storing settings and state.
"""

import bpy
from bpy.props import (
    BoolProperty,
    IntProperty,
    FloatProperty,
    StringProperty,
    PointerProperty,
    EnumProperty,
)
from bpy.types import PropertyGroup


class AutoSolveSettings(PropertyGroup):
    """Main settings for AutoSolve."""

    # ═══════════════════════════════════════════════════════════
    # SOLVER OPTIONS
    # ═══════════════════════════════════════════════════════════
    
    quality_preset: EnumProperty(
        name="Quality",
        description="Balance between speed and accuracy",
        items=[
            ('FAST', "Fast", 
             "Quick solve - fewer features, faster tracking", 
             'PLAY', 0),
            ('BALANCED', "Balanced", 
             "Good quality for most footage", 
             'DECORATE_DRIVER', 1),
            ('QUALITY', "Quality", 
             "Best accuracy - more features, stricter filtering", 
             'RENDER_STILL', 2),
        ],
        default='BALANCED',
    )
    
    tripod_mode: BoolProperty(
        name="Tripod Mode",
        description="Use rotation-only solve for nodal pan/tilt shots. "
                    "Enable this if the camera stayed on a tripod",
        default=False,
    )
    
    robust_mode: BoolProperty(
        name="Robust Mode",
        description="For difficult footage (blur, fast motion, low contrast). "
                    "Uses larger search areas and more forgiving thresholds",
        default=False,
    )

    footage_type: EnumProperty(
        name="Footage Type",
        description="Type of footage - optimizes tracking settings for footage characteristics",
        items=[
            ('AUTO', "Auto-detect", 
             "Automatically determine footage characteristics", 
             'AUTO', 0),
            ('INDOOR', "Indoor", 
             "Indoor scenes with controlled lighting", 
             'HOME', 1),
            ('OUTDOOR', "Outdoor", 
             "Outdoor scenes with natural lighting", 
             'WORLD', 2),
            ('DRONE', "Drone/Aerial", 
             "Aerial footage with parallax and sky", 
             'TRACKING', 3),
            ('HANDHELD', "Handheld", 
             "Handheld camera with shake", 
             'VIEW_PAN', 4),
            ('GIMBAL', "Gimbal/Stabilized", 
             "Smooth stabilized footage", 
             'ORIENTATION_GIMBAL', 5),
            ('ACTION', "Action/Fast", 
             "Fast action with motion blur", 
             'FORCE_TURBULENCE', 6),
            ('VFX', "VFX Plate", 
             "Footage shot specifically for VFX integration", 
             'CAMERA_DATA', 7),
            ('SCREEN', "Screen Recording", 
             "Screen capture - flat textures, no lens distortion", 
             'WINDOW', 8),
            ('CINEMATIC', "Cinematic", 
             "Cinematic footage - anamorphic, shallow depth of field", 
             'MOVIE', 9),
        ],
        default='AUTO',
    )
    
    batch_tracking: BoolProperty(
        name="Batch Tracking (Faster)",
        description="Track all frames at once instead of frame-by-frame. "
                    "Faster but no progress feedback during tracking",
        default=False,
    )
    
    # ═══════════════════════════════════════════════════════════
    # SMOOTHING OPTIONS
    # ═══════════════════════════════════════════════════════════
    
    smooth_tracks: BoolProperty(
        name="Smooth Tracks",
        description="Apply smoothing to track markers before solving. "
                    "Reduces jitter but may reduce accuracy on sharp movements",
        default=False,
    )
    
    track_smooth_factor: FloatProperty(
        name="Track Smoothing",
        description="Strength of track smoothing (0=none, 1=heavy)",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )
    
    # ═══════════════════════════════════════════════════════════
    # REGION EXCLUSION OPTIONS
    # ═══════════════════════════════════════════════════════════
    
    annotation_mode: EnumProperty(
        name="Annotation Mode",
        description="How to use drawn annotations during feature detection",
        items=[
            ('NONE', "Ignore", 
             "Detect features everywhere (ignore annotations)", 
             'X', 0),
            ('EXCLUDE', "Exclude Region", 
             "Detect features OUTSIDE drawn annotations (skip water, sky, etc.)", 
             'SELECT_SUBTRACT', 1),
            ('INCLUDE', "Include Only", 
             "Detect features ONLY INSIDE drawn annotations", 
             'SELECT_SET', 2),
        ],
        default='NONE',
    )
    
    # ═══════════════════════════════════════════════════════════
    # SOLVER STATE (runtime, not saved)
    # ═══════════════════════════════════════════════════════════
    
    is_solving: BoolProperty(
        name="Is Solving",
        description="True while solve is in progress",
        default=False,
        options={'SKIP_SAVE'},
    )
    
    solve_progress: FloatProperty(
        name="Progress",
        description="Current solve progress (0.0 to 1.0)",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
        options={'SKIP_SAVE'},
    )
    
    solve_status: StringProperty(
        name="Status",
        description="Current solve status message",
        default="",
        options={'SKIP_SAVE'},
    )
    
    # ═══════════════════════════════════════════════════════════
    # RESULT STATE
    # ═══════════════════════════════════════════════════════════
    
    has_solve: BoolProperty(
        name="Has Solve",
        description="True if a successful solve exists",
        default=False,
        options={'SKIP_SAVE'},
    )
    
    solve_error: FloatProperty(
        name="Solve Error",
        description="Average reprojection error in pixels",
        default=0.0,
        min=0.0,
        precision=2,
        options={'SKIP_SAVE'},
    )
    
    focal_known: BoolProperty(
        name="I Know the Lens",
        description="Trust the clip's focal length and sensor width as entered. "
                    "Turn this on when you know the lens; AutoSolve then won't try to measure it",
        default=False,
    )

    solve_warning: StringProperty(
        name="Solve Warning",
        description="What to check about the last solve",
        default="",
        options={'SKIP_SAVE'},
    )

    point_count: IntProperty(
        name="Point Count",
        description="Number of tracked points with 3D positions",
        default=0,
        min=0,
        options={'SKIP_SAVE'},
    )
    
    # ═══════════════════════════════════════════════════════════
    # SOLVE REPORT PROPERTIES
    # ═══════════════════════════════════════════════════════════
    
    report_markers_detected: IntProperty(
        name="Markers Detected",
        default=0,
        options={'SKIP_SAVE'},
    )
    
    report_survived_forward: IntProperty(
        name="Survived Forward",
        default=0,
        options={'SKIP_SAVE'},
    )
    
    report_survived_backward: IntProperty(
        name="Survived Backward",
        default=0,
        options={'SKIP_SAVE'},
    )
    
    report_after_cleanup: IntProperty(
        name="Passed Cleanup",
        default=0,
        options={'SKIP_SAVE'},
    )
    
    report_gaps_healed: IntProperty(
        name="Gaps Healed",
        default=0,
        options={'SKIP_SAVE'},
    )
    
    report_bundles: IntProperty(
        name="Report Bundles",
        default=0,
        options={'SKIP_SAVE'},
    )
    
    report_error: FloatProperty(
        name="Report Error",
        default=0.0,
        precision=2,
        options={'SKIP_SAVE'},
    )
    
    report_pipeline: StringProperty(
        name="Report Pipeline",
        description="Which pipeline produced the solve report: CORE or CLASSIC",
        default="",
        options={'SKIP_SAVE'},
    )

    report_focal_mm: FloatProperty(
        name="Report Focal Length",
        default=0.0,
        precision=1,
        options={'SKIP_SAVE'},
    )

    report_focal_status: StringProperty(
        name="Report Focal Status",
        description="measured, known, ambiguous or unknown",
        default="",
        options={'SKIP_SAVE'},
    )

    report_total_time: FloatProperty(
        name="Report Total Time",
        default=0.0,
        precision=1,
        options={'SKIP_SAVE'},
    )
    
    select_error_threshold: FloatProperty(
        name="Error Threshold",
        description="Select tracks with reprojection error above this threshold (in pixels)",
        default=1.5,
        min=0.1,
        max=10.0,
    )


# ═══════════════════════════════════════════════════════════════
# REGISTRATION
# ═══════════════════════════════════════════════════════════════

classes = (
    AutoSolveSettings,
)


def register():
    """Register property classes and attach to Scene."""
    for cls in classes:
        bpy.utils.register_class(cls)
    
    bpy.types.Scene.autosolve = PointerProperty(type=AutoSolveSettings)


def unregister():
    """Unregister property classes and remove from Scene."""
    del bpy.types.Scene.autosolve
    
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
