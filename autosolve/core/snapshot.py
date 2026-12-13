# SPDX-License-Identifier: GPL-3.0-or-later
"""Undo-safe replacement of a clip's camera tracks.

The Core pipeline replaces the camera's tracks with its own and re-solves. If that
fails, the user's work must come back exactly as it was: their tracks (via Blender's
own track clipboard, which round-trips every marker and track setting), the camera
intrinsics, the solver settings, and the reconstruction (re-solved from the
restored tracks and settings).
"""
import bpy
from .blender_ctx import clip_editor


REFINE_FLAGS = ("refine_intrinsics_focal_length", "refine_intrinsics_principal_point",
                "refine_intrinsics_radial_distortion", "refine_intrinsics_tangential_distortion")


def camera_object(clip):
    """The tracking object the camera solver uses (not necessarily the active one)."""
    for i, obj in enumerate(clip.tracking.objects):
        if obj.is_camera:
            return i, obj
    raise RuntimeError("Clip has no camera tracking object")


def _rna_values(struct):
    vals = {}
    for p in struct.bl_rna.properties:
        if p.is_readonly or p.identifier == "rna_type" or p.type not in {"BOOLEAN", "INT", "FLOAT", "ENUM"}:
            continue
        if getattr(p, "is_array", False) or getattr(p, "array_length", 0):
            vals[p.identifier] = tuple(getattr(struct, p.identifier))
        else:
            vals[p.identifier] = getattr(struct, p.identifier)
    return vals


def _set_rna_values(struct, vals):
    # Enums first: some float ranges depend on the distortion model or units.
    for k, v in sorted(vals.items(), key=lambda kv: not isinstance(kv[1], str)):
        try:
            setattr(struct, k, v)
        except (AttributeError, TypeError, ValueError):
            pass


class TrackSnapshot:
    """Take before changing anything; call restore() to undo the change."""

    def __init__(self, clip):
        self.clip_name = clip.name
        self.active_index = clip.tracking.active_object_index
        idx, obj = camera_object(clip)
        self.camera_index = idx
        self.track_count = len(obj.tracks)
        self.had_solve = bool(obj.reconstruction.is_valid)
        self.camera = _rna_values(clip.tracking.camera)
        self.settings = _rna_values(clip.tracking.settings)
        self.selection = {t.name: t.select for t in obj.tracks}
        if self.track_count:
            clip.tracking.active_object_index = idx
            for t in obj.tracks:
                t.select = True
            with clip_editor(clip):
                bpy.ops.clip.copy_tracks()

    @property
    def clip(self):
        return bpy.data.movieclips[self.clip_name]

    def clear_tracks(self):
        """Delete every camera track (after the snapshot holds a copy)."""
        clip = self.clip
        clip.tracking.active_object_index = self.camera_index
        obj = clip.tracking.objects[self.camera_index]
        if not len(obj.tracks):
            return
        for t in obj.tracks:
            t.select = True
        with clip_editor(clip):
            bpy.ops.clip.delete_track(confirm=False)

    def restore(self):
        """Put the clip back as it was when the snapshot was taken."""
        clip = self.clip
        self.clear_tracks()
        obj = clip.tracking.objects[self.camera_index]
        _set_rna_values(clip.tracking.camera, self.camera)
        _set_rna_values(clip.tracking.settings, self.settings)
        if self.track_count:
            with clip_editor(clip):
                bpy.ops.clip.paste_tracks()
            for t in obj.tracks:
                t.select = self.selection.get(t.name, False)
        if self.had_solve:
            # Rebuild the reconstruction with the lens held exactly as it was saved.
            s = clip.tracking.settings
            for k in REFINE_FLAGS:
                setattr(s, k, False)
            with clip_editor(clip):
                try:
                    bpy.ops.clip.solve_camera()
                except RuntimeError:
                    pass
            _set_rna_values(s, self.settings)
        self.finish()

    def finish(self):
        """Give back the user's active tracking object."""
        clip = self.clip
        if self.active_index < len(clip.tracking.objects):
            clip.tracking.active_object_index = self.active_index
