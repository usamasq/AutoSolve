# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's own tracker, for the benchmark's comparison configs: detect on frame 1, track forward."""
import bpy
from autosolve.core.blender_ctx import clip_editor, sync_frame
from autosolve.core.tracks import read_from_clip


def track(clip, threshold=0.05, min_distance=60, margin=16, pattern=21, search=121,
          motion_model="Loc", correlation=0.75):
    s = clip.tracking.settings
    s.default_pattern_size, s.default_search_size = pattern, search
    s.default_motion_model, s.default_correlation_min = motion_model, correlation
    s.default_margin = margin
    scene = bpy.context.scene
    with clip_editor(clip):
        scene.frame_set(clip.frame_start)
        sync_frame()  # headless Blender doesn't sync the editor's frame on its own
        bpy.ops.clip.select_all(action="DESELECT")
        bpy.ops.clip.detect_features(placement="FRAME", margin=margin,
                                     threshold=threshold, min_distance=min_distance)
        bpy.ops.clip.track_markers(backwards=False, sequence=True)
    return read_from_clip(clip)
