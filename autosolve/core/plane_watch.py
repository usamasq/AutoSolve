# SPDX-License-Identifier: GPL-3.0-or-later
"""Remembers the frame the user places a plane's corners on, so Track Plane starts
there even if the user has since moved to another frame.

Dragging a corner always edits the plane on the current frame, so: keep each plane's
corners on the current frame, and when they change without the frame changing, the
user placed them here. AutoSolve's own writes call sync() first, so they don't count.
"""
import bpy
from bpy.app.handlers import persistent

_seen = {}  # (clip name, plane name) -> (clip frame, corners on it or None)


def _frame(clip):
    from .coords import scene_frame_to_clip_frame
    return scene_frame_to_clip_frame(bpy.context.scene.frame_current, clip.frame_start)


def _corners(plane, f):
    m = plane.markers.find_frame(f, exact=True)
    return None if m is None else tuple(round(v, 7) for c in m.corners for v in c)


def _planes(clip):
    from .plane_blender import planes_object
    obj = planes_object(clip)
    return [] if obj is None or clip.library else list(obj.plane_tracks)


def sync(clip):
    f = _frame(clip)
    for p in _planes(clip):
        _seen[(clip.name, p.name)] = (f, _corners(p, f))


def check(clip):
    """Note a placement on the current frame; returns the planes that were placed."""
    from .plane_blender import note_placed
    f, placed = _frame(clip), []
    for p in _planes(clip):
        key, now = (clip.name, p.name), _corners(p, f)
        before = _seen.get(key)
        if before is not None and before[0] == f and now is not None and now != before[1]:
            note_placed(clip, p, f)
            placed.append(p.name)
        _seen[key] = (f, now)
    return placed


@persistent
def _on_update(scene, depsgraph):
    for u in depsgraph.updates:
        if isinstance(u.id, bpy.types.MovieClip):
            clip = bpy.data.movieclips.get(u.id.name)
            if clip is not None and clip.library is None:
                check(clip)


@persistent
def _on_frame(scene, *args):
    for clip in bpy.data.movieclips:
        if clip.tracking.objects.get("AutoSolve Planes") is not None:
            sync(clip)


@persistent
def _on_load(*args):
    _seen.clear()


_LOAD = ("load_post", "undo_post", "redo_post")


def register():
    bpy.app.handlers.depsgraph_update_post.append(_on_update)
    bpy.app.handlers.frame_change_post.append(_on_frame)
    for n in _LOAD:
        getattr(bpy.app.handlers, n).append(_on_load)


def unregister():
    for lst, fn in ((bpy.app.handlers.depsgraph_update_post, _on_update),
                    (bpy.app.handlers.frame_change_post, _on_frame),
                    *((getattr(bpy.app.handlers, n), _on_load) for n in _LOAD)):
        if fn in lst:
            lst.remove(fn)
