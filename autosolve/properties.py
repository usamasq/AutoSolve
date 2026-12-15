# SPDX-FileCopyrightText: 2025 Usama Bin Shahid
# SPDX-License-Identifier: GPL-3.0-or-later

"""AutoSolve's scene settings and the state the panel shows."""

import bpy
from bpy.props import BoolProperty, IntProperty, FloatProperty, StringProperty, PointerProperty
from bpy.types import PropertyGroup


class AutoSolveSettings(PropertyGroup):
    # ── What the user sets ───────────────────────────────────────

    focal_known: BoolProperty(
        name="I Know the Lens",
        description="Trust the clip's focal length and sensor width as entered. "
                    "Turn this on when you know the lens; AutoSolve then won't try to measure it",
        default=False,
    )

    track_smooth_factor: FloatProperty(
        name="Smoothing",
        description="How strongly Reduce Jitter evens out the tracks (0 = none, 1 = heavy)",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
    )

    # ── Progress while Auto-Track & Solve runs ───────────────────

    is_solving: BoolProperty(default=False, options={'SKIP_SAVE'})
    solve_progress: FloatProperty(name="Progress", default=0.0, min=0.0, max=1.0,
                                  subtype='FACTOR', options={'SKIP_SAVE'})
    solve_status: StringProperty(default="", options={'SKIP_SAVE'})

    # ── The last result ──────────────────────────────────────────

    has_solve: BoolProperty(default=False, options={'SKIP_SAVE'})
    solve_warning: StringProperty(description="What to check about the last solve",
                                  default="", options={'SKIP_SAVE'})
    next_steps: StringProperty(description="What the message offers: 'mask', 'lens', or both",
                               default="", options={'SKIP_SAVE'})
    report_tracks_written: IntProperty(default=0, options={'SKIP_SAVE'})
    report_tracks_used: IntProperty(default=0, options={'SKIP_SAVE'})
    report_error: FloatProperty(default=0.0, precision=2, options={'SKIP_SAVE'})
    report_focal_mm: FloatProperty(default=0.0, precision=1, options={'SKIP_SAVE'})
    report_focal_status: StringProperty(description="measured, known, ambiguous or unknown",
                                        default="", options={'SKIP_SAVE'})
    report_total_time: FloatProperty(default=0.0, precision=1, options={'SKIP_SAVE'})


classes = (AutoSolveSettings,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.autosolve = PointerProperty(type=AutoSolveSettings)
    # On the clip, not the scene: a mask drawn for one clip means nothing in another.
    bpy.types.MovieClip.autosolve_mask = PointerProperty(
        name="Mask", type=bpy.types.Mask,
        description="Areas Auto-Track & Solve leaves alone in this clip: people, cars and "
                    "anything else that moves on its own")


def unregister():
    del bpy.types.MovieClip.autosolve_mask
    del bpy.types.Scene.autosolve
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
