# SPDX-License-Identifier: GPL-3.0-or-later
"""Masks: areas the tracker must not use (people, cars, anything that moves on its own).

The user draws them with Blender's own mask tools in the Movie Clip Editor, and can
animate them (move the points on another frame, press I). `outlines` reads them on the
main thread, frame by frame; `Excluder` turns the outlines into pixel masks for the
tracking thread, which may not touch Blender data.

Mask space (Blender's BKE_mask_coord_from_frame): the longer side of the frame runs
0..1 and the shorter side is centred on 0.5, y up.
"""
import numpy as np

SAMPLES = 8  # points per Bezier segment


def _bezier(p0, h0, h1, p1, n=SAMPLES):
    t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * h0 + 3 * (1 - t) * t * t * h1 + (t ** 3) * p1


def _spline_outline(spline):
    """A spline as a closed polygon in mask space. Every spline is taken as closed:
    a mask is an area, and an open outline still means 'around this'."""
    pts = [(np.array(p.co), np.array(p.handle_left), np.array(p.handle_right)) for p in spline.points]
    if len(pts) < 3:
        return None
    out = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        out.append(_bezier(a[0], a[2], b[1], b[0]))
    return np.concatenate(out)


def mask_to_pixels(co, width, height, pixel_aspect=1.0):
    """(n, 2) mask-space coords -> (n, 2) pixel coords (top-left origin, y down)."""
    co = np.asarray(co, np.float64)
    fw, fh = float(width), float(height) / pixel_aspect  # as Blender sizes the frame
    x, y = co[:, 0].copy(), co[:, 1].copy()
    if fw > fh:
        y = (y - 0.5) * (fw / fh) + 0.5
    elif fw < fh:
        x = (x - 0.5) * (fh / fw) + 0.5
    return np.c_[x * width, (1.0 - y) * height]


def pixels_to_mask(xy, width, height, pixel_aspect=1.0):
    """The inverse of mask_to_pixels (for tests and for drawing masks from code)."""
    xy = np.asarray(xy, np.float64)
    fw, fh = float(width), float(height) / pixel_aspect
    x, y = xy[:, 0] / width, 1.0 - xy[:, 1] / height
    if fw > fh:
        y = (y - 0.5) * (fh / fw) + 0.5
    elif fw < fh:
        x = (x - 0.5) * (fw / fh) + 0.5
    return np.c_[x, y]


def _shapes(mask, width, height, aspect, keyed=False):
    """[(polygon in pixels, inverted)] for the mask as it is now; with keyed, as
    {(layer, spline): (polygon, inverted)}."""
    shapes = {}
    for li, layer in enumerate(mask.layers):
        if layer.hide:
            continue
        for si, spline in enumerate(layer.splines):
            if any(p.parent.id is not None and p.parent.sub_parent for p in spline.points):
                # Blender moves parented points in data Python can't read (points_deform),
                # so this shape would be read where it was before parenting.
                raise ValueError(f'a shape in mask layer "{layer.name}" is parented to a track. '
                                 "Clear its parent (Alt+P in mask mode): AutoSolve follows it itself")
            poly = _spline_outline(spline)
            if poly is not None:
                shapes[li, si] = (mask_to_pixels(poly, width, height, aspect), bool(layer.invert))
    return shapes if keyed else list(shapes.values())


def outlines(mask, clip, scene, first_index, count, depsgraph=None):
    """The mask's shapes on each of `count` frames from video index `first_index`.

    Main thread only: steps the scene through the frames so animated masks (shape keys
    or keyframes) are evaluated, then puts the frame back. Returns a list of shape
    lists, one per frame; frames that look alike share one list.
    """
    import bpy
    from .coords import video_index_to_clip_frame, clip_frame_to_scene_frame
    width, height = clip.size
    aspect = clip.tracking.camera.pixel_aspect or 1.0
    frame0, sub0 = scene.frame_current, scene.frame_subframe
    out, last = [], None
    try:
        for i in range(first_index, first_index + count):
            scene.frame_set(clip_frame_to_scene_frame(video_index_to_clip_frame(i), clip.frame_start))
            dg = depsgraph or bpy.context.evaluated_depsgraph_get()
            shapes = _shapes(mask.evaluated_get(dg), width, height, aspect)
            if last is not None and len(last) == len(shapes) and all(
                    a[1] == b[1] and a[0].shape == b[0].shape and np.allclose(a[0], b[0], atol=0.05)
                    for a, b in zip(last, shapes)):
                shapes = last
            out.append(shapes)
            last = shapes
    finally:
        scene.frame_set(frame0, subframe=sub0)
    return out


ANCHORS = "autosolve_frames"  # on the Mask: {layer name: [scene frame each shape was drawn on]}
KEYS = "autosolve_keys"       # on the Mask: {layer name: [scene frames of the layer's shape keys]}


def stored(mask, prop):
    """{layer name: list} kept on the mask under ANCHORS or KEYS."""
    return {k: list(v) for k, v in mask.get(prop, {}).items()}


def layer_sources(mask, anchors):
    """{layer name now: the name its entries are stored under}. A renamed layer takes an
    entry left under a name no layer has now (one with a frame per shape first)."""
    names = [layer.name for layer in mask.layers]
    orphans = [k for k in anchors if k not in names]
    out = {}
    for layer in mask.layers:
        if layer.name in anchors or not orphans:
            out[layer.name] = layer.name
        else:
            k = next((k for k in orphans if len(anchors[k]) == len(layer.splines)), orphans[0])
            orphans.remove(k)
            out[layer.name] = k
    return out


def _fcurve_keys(mask):
    """{(layer name, spline index): {scene frames}} of keyframes on the mask's points."""
    import re
    ad = mask.animation_data
    action = ad.action if ad else None
    if action is None:
        return {}
    curves = getattr(action, "fcurves", None)
    if curves is None:  # slotted actions
        try:
            from bpy_extras import anim_utils
            bag = anim_utils.action_get_channelbag_for_slot(action, ad.action_slot)
            curves = bag.fcurves if bag else []
        except Exception:
            curves = []
    out = {}
    for fc in curves:
        m = re.match(r'layers\["(.+?)"\]\.splines\[(\d+)\]', fc.data_path)
        if m:
            out.setdefault((m[1], int(m[2])), set()).update(int(round(k.co[0])) for k in fc.keyframe_points)
    return out


def set_anchor(mask, layer, frame, spline=None):
    """Record that `layer`'s shapes (or only shape number `spline`) were drawn on scene
    frame `frame`. mask_watch does this as the user draws."""
    anchors = {k: list(v) for k, v in mask.get(ANCHORS, {}).items()}
    frames = anchors.get(layer.name, [])
    frames += [-1] * (len(layer.splines) - len(frames))
    for i in range(len(layer.splines)):
        if spline is None or i == spline:
            frames[i] = int(frame)
    anchors[layer.name] = frames
    mask[ANCHORS] = anchors


def plan(mask, clip, scene, first_index, count, anchor_frame=None):
    """What the user gave for each shape, for mask_follow.follow. Main thread.

    - a shape that is the same on every frame (drawn, never keyed) belongs to the frame
      it was drawn on (its entry in ANCHORS, else anchor_frame, a scene frame),
      and is followed from there. With neither, it stays put on every frame;
    - a keyed shape is the user's between its first and last key, and followed beyond;
    - an inverted layer (mask everything but this) stays as Blender has it.

    Returns [{"frames": {frame index: polygon in clip pixels}, "inverted", "follow"}].
    """
    import bpy
    from .coords import video_index_to_clip_frame, clip_frame_to_scene_frame
    width, height = clip.size
    aspect = clip.tracking.camera.pixel_aspect or 1.0
    scene_frame = lambda t: clip_frame_to_scene_frame(video_index_to_clip_frame(first_index + t),
                                                      clip.frame_start)
    frame0, sub0 = scene.frame_current, scene.frame_subframe
    seen = {}
    try:
        for t in range(count):
            scene.frame_set(scene_frame(t))
            for key, shape in _shapes(mask.evaluated_get(bpy.context.evaluated_depsgraph_get()),
                                      width, height, aspect, keyed=True).items():
                seen.setdefault(key, {})[t] = shape
    finally:
        scene.frame_set(frame0, subframe=sub0)
    anchors, keys = stored(mask, ANCHORS), stored(mask, KEYS)
    src = layer_sources(mask, anchors)
    names = [src[layer.name] for layer in mask.layers]
    fkeys = _fcurve_keys(mask)
    sf0 = scene_frame(0)

    def key_ts(li, si):
        """The frames of the shape's keys inside the footage (shape keys, keyframes)."""
        frames = set(keys.get(names[li], [])) | fkeys.get((mask.layers[li].name, si), set())
        return sorted(f - sf0 for f in frames if 0 <= f - sf0 < count)

    def anchor_t(li, si):
        frames = list(anchors.get(names[li], []))
        frame = frames[si] if si < len(frames) and frames[si] >= 0 else anchor_frame
        return None if frame is None else min(range(count), key=lambda t: abs(scene_frame(t) - frame))
    out = []
    for key, frames in seen.items():
        inverted = next(iter(frames.values()))[1]
        polys = {t: p for t, (p, _) in frames.items()}
        ts = sorted(polys)
        same = lambda a, b: a.shape == b.shape and np.allclose(a, b, atol=0.05)
        changes = [t for t in ts[1:] if t - 1 in polys and not same(polys[t], polys[t - 1])]
        if inverted:
            out.append({"frames": polys, "inverted": True, "follow": False})
        elif changes or len(key_ts(*key)) >= 2:
            # From the first key to the last: keys that hold the same shape (a pin) count,
            # though Blender's evaluated shape doesn't change there.
            ends = key_ts(*key) + ([changes[0] - 1, changes[-1]] if changes else [])
            first, last = min(ends), max(ends)
            out.append({"frames": {t: polys[t] for t in ts if first <= t <= last},
                        "inverted": False, "follow": True})
        elif anchor_t(*key) in polys:
            a = anchor_t(*key)
            out.append({"frames": {a: polys[a]}, "inverted": False, "follow": True})
        else:
            out.append({"frames": polys, "inverted": False, "follow": False})
    return out


def shape_count(mask):
    return sum(1 for layer in mask.layers if not layer.hide
               for s in layer.splines if len(s.points) >= 3)


class Excluder:
    """Per frame, the pixels the tracker must not use, at tracking size.

    `margin` grows each shape by that many tracking pixels: a point just outside a
    person still has the person in its tracking window. Thread-safe to call (no bpy).
    """

    def __init__(self, per_frame, width, height, scale, margin=10):
        """width, height: the tracking frame; scale: tracking pixels per clip pixel."""
        self.per_frame, self.scale, self.margin = per_frame, scale, margin
        self.size = (int(width), int(height))
        self._key, self._img = None, None

    def __call__(self, t):
        """uint8 (H, W), 255 where excluded, or None when nothing is masked on frame t."""
        import cv2
        if not self.per_frame or t >= len(self.per_frame) or not self.per_frame[t]:
            return None
        shapes = self.per_frame[t]
        if shapes is self._key:
            return self._img
        w, h = self.size
        img = np.zeros((h, w), np.uint8)
        keep = None  # inverted shapes: track only inside them, inside any of them
        for poly, inverted in shapes:
            one = np.zeros((h, w), np.uint8)
            cv2.fillPoly(one, [np.round(poly * self.scale - 0.5).astype(np.int32)], 255)
            if inverted:
                keep = one if keep is None else keep | one
            else:
                img |= one
        if keep is not None:
            img |= 255 - keep
        if self.margin > 0:
            k = 2 * self.margin + 1
            img = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        self._key, self._img = shapes, img
        return img


def excluder_from_boxes(spec, reader, margin=10):
    """An Excluder from boxes, for the benchmark tools: {"scale": s, "keys": {"0":
    [[x0, y0, x1, y1], ...], "9": [...]}} in clip pixels / s, keyed by frame index from
    the reader's start; each frame takes the nearest key, as a user's mask keys hold."""
    keys = sorted((int(k), v) for k, v in spec["keys"].items())
    f = spec.get("scale", 1.0)
    per_frame = []
    for i in range(reader.count):
        boxes = min(keys, key=lambda kv: abs(kv[0] - i))[1]
        per_frame.append([(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float) * f, False)
                          for x0, y0, x1, y1 in boxes])
    return Excluder(per_frame, reader.width, reader.height, reader.scale, margin)
