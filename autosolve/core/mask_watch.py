# SPDX-License-Identifier: GPL-3.0-or-later
"""Remember the frame each mask shape was drawn on, as the user draws it.

A shape drawn on frame 40 belongs to frame 40: AutoSolve follows it from there
(masks.plan). Blender doesn't record that, so this watches mask edits: when a shape
is added or changed, the scene frame at that moment is stored for it. Scrubbing the
timeline is not an edit (Blender sends no update for it), so it changes nothing.

Stored on the Mask as {layer name: [scene frame per spline, -1 if unknown]} under
masks.ANCHORS, so it is saved with the file.
"""
import bpy
from bpy.app.handlers import persistent

_last = {}  # mask name -> {layer name: [spline snapshot]}


def _snapshot(spline):
    return tuple(round(v, 6) for p in spline.points
                 for v in (*p.co, *p.handle_left, *p.handle_right))


def note_edit(mask, frame):
    """Compare the mask with how it was last seen; give new or changed shapes `frame`."""
    from .masks import ANCHORS
    anchors = {k: list(v) for k, v in mask.get(ANCHORS, {}).items()}
    if mask.name in _last:
        before = _last[mask.name]
    else:
        # First sight (a new mask, or since the file was opened): shapes that have a frame
        # keep it, the rest are being drawn now.
        before = {layer.name: [_snapshot(s) if i < len(anchors.get(layer.name, [])) and
                               anchors[layer.name][i] >= 0 else None
                               for i, s in enumerate(layer.splines)] for layer in mask.layers}
    now, changed = {}, False
    for layer in mask.layers:
        snaps = [_snapshot(s) for s in layer.splines]
        now[layer.name] = snaps
        old_snaps = before.get(layer.name, [])
        old_frames = anchors.get(layer.name, [])
        frames = []
        used = set()
        for snap in snaps:
            # The same shape as before (maybe moved up the list by a deletion) keeps its
            # frame; a new or edited one gets this frame.
            j = next((j for j, o in enumerate(old_snaps) if o == snap and j not in used), None)
            if j is not None:
                used.add(j)
                frames.append(old_frames[j] if j < len(old_frames) else -1)
            else:
                frames.append(int(frame))
        if frames != old_frames:
            anchors[layer.name] = frames
            changed = True
    _last[mask.name] = now
    if changed:
        mask[ANCHORS] = anchors


@persistent
def _on_update(scene, depsgraph):
    for update in depsgraph.updates:
        if isinstance(update.id, bpy.types.Mask) and update.is_updated_geometry:
            note_edit(update.id.original, scene.frame_current)


@persistent
def _on_load(*_):
    _last.clear()


def register():
    bpy.app.handlers.depsgraph_update_post.append(_on_update)
    bpy.app.handlers.load_post.append(_on_load)


def unregister():
    for lst, fn in ((bpy.app.handlers.depsgraph_update_post, _on_update), (bpy.app.handlers.load_post, _on_load)):
        if fn in lst:
            lst.remove(fn)
