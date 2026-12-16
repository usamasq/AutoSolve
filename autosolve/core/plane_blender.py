# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender's side of plane tracking (core/plane.py does the tracking). Main thread only.

Plane tracks live in their own tracking object, "AutoSolve Planes", so the camera solve
never sees them and Auto-Track & Solve, which replaces the camera's tracks, never
deletes them. Blender's Python API can't create a plane track, so Add Plane makes four
point tracks (the corners) and runs Blender's own Create Plane Track on them. Tracking
then writes the plane's corners on every frame, and moves the four corner tracks to
match: Blender's tools that rebuild a plane from its tracks get the same plane.
"""
import numpy as np
import bpy

OBJECT = "AutoSolve Planes"
PROP = "autosolve_planes"  # on the clip: {plane name: {"placed": clip frame, "start": corners}}


def planes_object(clip, create=False):
    """The tracking object holding AutoSolve's planes (None if there is none yet)."""
    obj = clip.tracking.objects.get(OBJECT)
    if obj is None and create:
        obj = clip.tracking.objects.new(OBJECT)
    return obj


def camera_object(clip):
    return next(o for o in clip.tracking.objects if o.is_camera)


def show(clip, planes):
    """Show the planes (True) or the camera's tracks (False) in the Clip Editor: it
    draws the active tracking object's tracks and planes only."""
    obj = planes_object(clip) if planes else camera_object(clip)
    if obj is not None:
        clip.tracking.objects.active = obj


def showing_planes(clip):
    obj = planes_object(clip)
    return obj is not None and clip.tracking.objects.active == obj


def _info(clip, plane):
    return clip.get(PROP, {}).get(plane.name, {})


def _set_info(clip, plane, **kw):
    d = {k: dict(v) for k, v in clip.get(PROP, {}).items()}
    d.setdefault(plane.name, {}).update(kw)
    clip[PROP] = d


def note_placed(clip, plane, clip_frame):
    """The user placed the plane's corners on `clip_frame` (plane_watch sees it)."""
    _set_info(clip, plane, placed=int(clip_frame))


def start_frame(clip, plane, current):
    """The frame to track from: where the user last placed the corners, else `current`.
    None when the corners are still where Add Plane put them (not placed yet)."""
    f = _info(clip, plane).get("placed")
    if f is not None and plane.markers.find_frame(f, exact=True) is not None:
        return int(f)
    start = _info(clip, plane).get("start")
    q = corners_at(clip, plane, current)
    if start is not None and q is not None and np.abs(q.ravel() - np.array(start)).max() < 0.5:
        return None
    return current


def active_plane(clip):
    """The plane to work on: the selected one (the user clicks a plane in the editor to
    select it), else the last made. (Blender's Python API types plane_tracks.active as
    a point track, so it can't be used.)"""
    obj = planes_object(clip)
    if obj is None or not len(obj.plane_tracks):
        return None
    return next((p for p in obj.plane_tracks if p.select), obj.plane_tracks[-1])


def corner_tracks(obj, plane):
    """The four point tracks Add Plane made for `plane` (fewer if the user deleted some)."""
    return [t for i in range(4) if (t := obj.tracks.get(f"{plane.name} corner {i + 1}")) is not None]


def _unique(names, base):
    if base not in names:
        return base
    i = 2
    while f"{base} {i}" in names:
        i += 1
    return f"{base} {i}"


def add_plane(clip, clip_frame, quad_px=None):
    """A new plane track on `clip_frame`, corners `quad_px` ((4, 2) pixels, in order
    bottom-left, bottom-right, top-right, top-left as Blender orders them); by default a
    square in the middle of the frame. Returns the plane track, selected."""
    from .coords import pixels_to_marker
    from .blender_ctx import clip_editor
    w, h = clip.size
    if quad_px is None:
        s = 0.18 * h
        quad_px = np.array([[w / 2 - s, h / 2 + s], [w / 2 + s, h / 2 + s],
                            [w / 2 + s, h / 2 - s], [w / 2 - s, h / 2 - s]])
    obj = planes_object(clip, create=True)
    clip.tracking.objects.active = obj
    if bpy.context.scene.active_clip is None:
        bpy.context.scene.active_clip = clip
    name = _unique({p.name for p in obj.plane_tracks}, "Plane")
    for t in obj.tracks:
        t.select = False
    made = []
    for i, co in enumerate(pixels_to_marker(np.asarray(quad_px, float), w, h)):
        t = obj.tracks.new(name=f"{name} corner {i + 1}", frame=clip_frame)
        t.markers.find_frame(clip_frame).co = co
        t.select = True
        made.append(t)
    before = set(obj.plane_tracks.keys())
    with clip_editor(clip):
        bpy.context.space_data.clip_user.frame_current = clip_frame
        bpy.ops.clip.create_plane_track()
    plane = next(p for p in obj.plane_tracks if p.name not in before)
    plane.name = name
    for p in obj.plane_tracks:
        p.select = p == plane
    # Blender starts from the corner tracks' bounding box; use the corners as given.
    set_corners(clip, plane, clip_frame, quad_px)
    for t in made:
        # Kept (Blender rebuilds the plane from them when a corner is dragged) but hidden.
        t.select, t.hide = False, True
    _set_info(clip, plane, start=[float(v) for v in np.asarray(quad_px, float).ravel()])
    from . import plane_watch
    plane_watch.sync(clip)
    return plane


def set_corners(clip, plane, clip_frame, quad_px):
    from .coords import pixels_to_marker
    w, h = clip.size
    m = plane.markers.find_frame(clip_frame, exact=True) or plane.markers.insert_frame(clip_frame)
    m.corners = [tuple(c) for c in pixels_to_marker(np.asarray(quad_px, float), w, h)]
    m.mute = False


def corners_at(clip, plane, clip_frame):
    """The plane's corners on `clip_frame` as Blender shows them ((4, 2) pixels), or None."""
    from .coords import marker_to_pixels
    m = plane.markers.find_frame(clip_frame, exact=False)
    if m is None:
        return None
    w, h = clip.size
    return marker_to_pixels(np.array([list(c) for c in m.corners]), w, h)


def write(clip, plane, result):
    """Put the tracked corners on the plane: `result` {clip frame: (4, 2) pixels}. Only
    those frames change, so tracking again from another frame adds to what is there.
    Just past them the plane is muted (where nothing else is), so it shows only where
    it was followed. The corner tracks follow the corners."""
    from .coords import pixels_to_marker
    w, h = clip.size
    frames = sorted(result)
    first, last = frames[0], frames[-1]
    ends = [(f, result[first if f < first else last]) for f in (first - 1, last + 1)
            if 1 <= f <= clip.frame_duration]
    for f in frames:
        set_corners(clip, plane, f, result[f])
    for f, q in ends:
        if plane.markers.find_frame(f, exact=True) is None:
            m = plane.markers.insert_frame(f)
            m.corners = [tuple(c) for c in pixels_to_marker(q, w, h)]
            m.mute = True
    obj = planes_object(clip)
    # The corner tracks get no markers past the ends: when a corner is dragged Blender
    # carries the change along the plane wherever all four have markers.
    for i, t in enumerate(corner_tracks(obj, plane) if obj else []):
        for f in frames:
            m = t.markers.find_frame(f, exact=True) or t.markers.insert_frame(f)
            m.co, m.mute = tuple(pixels_to_marker(result[f][i:i + 1], w, h)[0]), False
    from . import plane_watch
    plane_watch.sync(clip)
