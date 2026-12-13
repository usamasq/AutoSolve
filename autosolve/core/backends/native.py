# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's own tracker as a backend: detect on frame 1, track forward."""
import bpy
from ..blender_ctx import clip_editor
from ..tracks import read_from_clip


def track(clip, threshold=0.05, min_distance=60, margin=16, pattern=21, search=121,
          motion_model="Loc", correlation=0.75):
    s = clip.tracking.settings
    s.default_pattern_size, s.default_search_size = pattern, search
    s.default_motion_model, s.default_correlation_min = motion_model, correlation
    s.default_margin = margin
    scene = bpy.context.scene
    with clip_editor(clip):
        # Headless Blender never syncs the Clip Editor's frame with the scene, and the
        # tracking operators read that frame, so only "detect at frame 1, track
        # forward" is reliable there. In the UI the modal operator can also track backward.
        scene.frame_set(clip.frame_start)
        bpy.ops.clip.select_all(action="DESELECT")
        bpy.ops.clip.detect_features(placement="FRAME", margin=margin,
                                     threshold=threshold, min_distance=min_distance)
        bpy.ops.clip.track_markers(backwards=False, sequence=True)
    return read_from_clip(clip)
