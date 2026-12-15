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

_last = {}  # mask name -> {layer name (as stored in ANCHORS): [spline snapshot]}


def _snapshot(spline):
    return tuple(round(v, 6) for p in spline.points
                 for v in (*p.co, *p.handle_left, *p.handle_right))


def note_edit(mask, frame):
    """Compare the mask with how it was last seen; give new or changed shapes `frame`.
    An update that changes no shape is a shape key being inserted (I): its frame is kept
    for the layers that have selected points, as Blender keys those."""
    from .masks import ANCHORS, KEYS, stored, layer_sources
    anchors, keys = stored(mask, ANCHORS), stored(mask, KEYS)
    src = layer_sources(mask, anchors)  # a renamed layer keeps its entries
    first_sight = mask.name not in _last
    if first_sight:
        # A new mask, or the first edit since the file was opened or an undo: shapes that
        # have a frame keep it, the rest are being drawn now.
        before = {}
        for layer in mask.layers:
            old = anchors.get(src[layer.name], [])
            before[src[layer.name]] = [_snapshot(s) if i < len(old) and old[i] >= 0 else None
                                       for i, s in enumerate(layer.splines)]
    else:
        before = _last[mask.name]
    now, new_anchors, new_keys, same = {}, {}, {}, True
    for layer in mask.layers:
        snaps = [_snapshot(s) for s in layer.splines]
        now[layer.name] = snaps
        old_snaps = before.get(src[layer.name], [])
        old_frames = anchors.get(src[layer.name], [])
        same &= snaps == old_snaps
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
        new_anchors[layer.name] = frames
        if src[layer.name] in keys:
            new_keys[layer.name] = keys[src[layer.name]]
    if same and not first_sight and len(now) == len(before):
        for layer in mask.layers:
            if any(p.select for s in layer.splines for p in s.points):
                new_keys[layer.name] = sorted(set(new_keys.get(layer.name, [])) | {int(frame)})
    _last[mask.name] = now
    if new_anchors != anchors:
        mask[ANCHORS] = new_anchors
    if new_keys != keys:
        mask[KEYS] = new_keys


@persistent
def _on_update(scene, depsgraph):
    for update in depsgraph.updates:
        if isinstance(update.id, bpy.types.Mask) and update.is_updated_geometry:
            note_edit(update.id.original, scene.frame_current)


@persistent
def _on_load(*_):
    # Also after undo and redo: the mask is back as it was, and _last isn't.
    _last.clear()


_HANDLERS = ("load_post", "undo_post", "redo_post")


def register():
    bpy.app.handlers.depsgraph_update_post.append(_on_update)
    for name in _HANDLERS:
        getattr(bpy.app.handlers, name).append(_on_load)


def unregister():
    for lst, fn in ((bpy.app.handlers.depsgraph_update_post, _on_update),
                    *((getattr(bpy.app.handlers, n), _on_load) for n in _HANDLERS)):
        if fn in lst:
            lst.remove(fn)
