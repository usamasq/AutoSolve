"""Masks keep the tracker out of an area:  python tests/test_masks.py -- shot.mp4

Checks Blender's mask coordinates, an animated mask read frame by frame, and that
Auto-Track starts no track inside the masked area and ends any that go in.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import bpy
from autosolve.core import masks as M, ui_preview as U
from autosolve.core.frames import reader_for_clip

# Mask space: the longer side runs 0..1, the shorter is centred; y up.
for w, h, a in ((960, 540, 1.0), (540, 960, 1.0), (1440, 1080, 4 / 3)):
    px = np.array([[0.0, 0.0], [w, h], [w / 4, h / 3]])
    assert np.allclose(M.mask_to_pixels(M.pixels_to_mask(px, w, h, a), w, h, a), px)
assert np.allclose(M.mask_to_pixels([[0.5, 0.5]], 960, 540), [[480, 270]])
assert np.allclose(M.mask_to_pixels([[0, 0.5 - 0.5 * 540 / 960]], 960, 540), [[0, 540]])  # bottom-left
assert np.allclose(M.mask_to_pixels([[0.5 - 0.5 * 540 / 960, 1]], 540, 960), [[0, 0]])    # portrait top-left

mp4 = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings()
clip = bpy.data.movieclips.load(mp4)
W, H = clip.size
scene = bpy.context.scene
scene.frame_start = clip.frame_start = 1


def add_box(mask, x0, y0, x1, y1, name="L"):
    """A rectangle in pixels, as a mask spline (straight sides: handles on the points)."""
    layer = mask.layers.new(name=name)
    spline = layer.splines.new()
    spline.points.add(3)
    corners = M.pixels_to_mask([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], W, H)
    for p, c in zip(spline.points, corners):
        p.co = p.handle_left = p.handle_right = c
    return layer, spline


# An animated mask: a box that slides right by 200 px over frames 1-11 (keyframes on
# its points, as Blender evaluates them each frame).
bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
mask = bpy.data.masks.new(name="moving")
layer, spline = add_box(mask, 100, 100, 300, 300)
corners0 = [M.mask_to_pixels([p.co], W, H)[0] for p in spline.points]
for frame, dx in ((1, 0), (11, 200)):
    for i, (p, c) in enumerate(zip(spline.points, corners0)):
        p.co = p.handle_left = p.handle_right = M.pixels_to_mask([c + (dx, 0)], W, H)[0]
        for path in ("co", "handle_left", "handle_right"):
            mask.keyframe_insert(f'layers["L"].splines[0].points[{i}].{path}', frame=frame)
per_frame = M.outlines(mask, clip, scene, 0, 12)
x_min = [float(shapes[0][0][:, 0].min()) for shapes in per_frame]
print("box left edge per frame:", [round(x) for x in x_min])
assert abs(x_min[0] - 100) < 1 and abs(x_min[10] - 300) < 1 and x_min[11] == x_min[10], x_min
assert 100 < x_min[5] < 300, x_min
assert per_frame[10] is per_frame[11]  # frames that look alike share their shapes
assert scene.frame_current == 1        # the scene frame is put back

# The way users animate a mask: Blender's mask tools in the Clip Editor, a shape key
# (I) on frame 1, move it, another on frame 21.
from autosolve.core.blender_ctx import clip_editor
keyed = bpy.data.masks.new(name="keyed")
with clip_editor(clip):
    space = bpy.context.space_data
    space.mask, space.mode = keyed, "MASK"
    assert bpy.ops.mask.primitive_square_add(size=100, location=(0, 0)) == {"FINISHED"}
    scene.frame_set(1)
    assert bpy.ops.mask.shape_key_insert() == {"FINISHED"}
    scene.frame_set(21)
    for p in keyed.layers[0].splines[0].points:
        for a in ("co", "handle_left", "handle_right"):
            v = getattr(p, a)
            setattr(p, a, (v[0] + 0.2, v[1]))  # 0.2 of the width: 192 px
    assert bpy.ops.mask.shape_key_insert() == {"FINISHED"}
    space.mode = "TRACKING"
scene.frame_set(1)
x_min = [float(shapes[0][0][:, 0].min()) for shapes in M.outlines(keyed, clip, scene, 0, 25)]
print("shape-keyed square, left edge:", [round(x) for x in x_min[::4]])
assert abs((x_min[20] - x_min[0]) - 0.2 * W) < 1 and x_min[24] == x_min[20], x_min
assert x_min[0] < x_min[10] < x_min[20], x_min

# What the user gave, per shape: a keyed shape owns its first to last key and is followed
# beyond; a drawn one owns the frame it was drawn on (its layer's anchor).
plan = M.plan(keyed, clip, scene, 0, 30)
assert len(plan) == 1 and plan[0]["follow"] and sorted(plan[0]["frames"]) == list(range(0, 21)), \
    sorted(plan[0]["frames"])
two = bpy.data.masks.new(name="two")
l1, _ = add_box(two, 100, 100, 200, 200, name="Thing 1")
l2, _ = add_box(two, 500, 100, 600, 200, name="Thing 2")
M.set_anchor(two, l1, 5)
M.set_anchor(two, l2, 40)
plan = M.plan(two, clip, scene, 0, 60)
assert [sorted(p["frames"]) for p in plan] == [[4], [39]], [sorted(p["frames"]) for p in plan]  # scene 5 = index 4

# Following, on frames where the truth is known: textured background panning left 3 px a
# frame, a textured square crossing right 6 px a frame. Drawn once on frame 15, the
# shape follows the square both ways, and ends when the square leaves the picture.
from autosolve.core import mask_follow as MF
rng = np.random.default_rng(1)
import cv2
bg_tex = cv2.GaussianBlur((rng.random((240, 1200)) * 255).astype(np.uint8), (5, 5), 1.5)
sq_tex = cv2.GaussianBlur((rng.random((60, 60)) * 255).astype(np.uint8), (3, 3), 1)
n, sx0, sy = 60, 40, 90
frames = []
for t in range(n):
    img = bg_tex[:, 300 + 3 * t: 300 + 3 * t + 320].copy()
    x = sx0 + 6 * t
    if x < 320:
        img[sy:sy + 60, max(0, x):min(320, x + 60)] = sq_tex[:, max(0, -x):min(60, 320 - x)]
    frames.append(img)
box = lambda x: np.array([[x - 4, sy - 4], [x + 64, sy - 4], [x + 64, sy + 64], [x - 4, sy + 64]], float)
per = MF.follow([{"frames": {15: box(sx0 + 6 * 15)}, "inverted": False, "follow": True}], frames, 1.0)
err = [abs(float(per[t][0][0][:, 0].min()) - (sx0 + 6 * t - 4)) for t in range(n) if per[t]]
last = max(t for t in range(n) if per[t])
print(f"followed square: on frames {min(t for t in range(n) if per[t])}-{last}, "
      f"worst offset {max(err):.1f} px; leaves the picture at frame {(320 - sx0) // 6}")
assert per[0] and max(err) < 4, err
assert (320 - sx0) // 6 - 1 <= last <= (320 - sx0) // 6 + 1 and not per[n - 1], last
# Nothing inside moving on its own (a box over still background): it moves with the scene.
per = MF.follow([{"frames": {15: np.array([[200, 30], [260, 30], [260, 70], [200, 70]], float)},
                  "inverted": False, "follow": True}], frames, 1.0)
x0 = [float(per[t][0][0][:, 0].min()) for t in (5, 15, 25)]
print("box on still background, left edge on frames 5, 15, 25:", [round(v) for v in x0])
assert abs((x0[0] - x0[1]) - 30) < 3 and abs((x0[1] - x0[2]) - 30) < 3, x0

# The whole path, as Auto-Track runs it: plan on the main thread, follow and track in
# the worker. A box over the still left part, drawn on frame 30, moves with the scene.
part = bpy.data.masks.new(name="part")
lp, _ = add_box(part, 20, 100, 200, 400, name="Thing 1")
M.set_anchor(part, lp, 30)
reader = reader_for_clip(clip)
job = U.MaskJob(M.plan(part, clip, scene, reader.start, reader.count), reader_for_clip(clip, max_side=MF.MAX_SIDE),
                reader)
state = {}
U._track_worker(reader, state, job)
assert "error" not in state, state.get("error")
print(f"tracked with a followed mask: {state['result'].count} tracks")

# A static mask over the left third: no track ever on it (allowing the margin).
still = bpy.data.masks.new(name="still")
add_box(still, -10, -10, W / 3, H + 10)
reader = reader_for_clip(clip)
ex = M.Excluder(M.outlines(still, clip, scene, reader.start, reader.count),
                      reader.width, reader.height, reader.scale)
state = {}
U._track_worker(reader, state, ex)
ts = state["result"]
xs = ts.xy[..., 0][ts.visible]
print(f"masked left third: {ts.count} tracks, leftmost point x={xs.min():.0f} (mask ends at {W / 3:.0f})")
assert xs.min() > W / 3, xs.min()
state = {}
U._track_worker(reader_for_clip(clip), state)
xs_free = state["result"].xy[..., 0][state["result"].visible]
assert xs_free.min() < W / 3  # without the mask the tracker does use that area

# The operator finds AutoSolve's mask, or else the one shown in the Clip Editor; an empty one is ignored.
import types
U.register()
from autosolve import properties
properties.register()
s = scene.autosolve
assert U.mask_for(bpy.context) is None
empty = bpy.data.masks.new(name="empty")
space = types.SimpleNamespace(type="CLIP_EDITOR", mask=empty)
ctx = types.SimpleNamespace(scene=scene, space_data=space)
assert U.mask_for(ctx) is None
space.mask = still
assert U.mask_for(ctx) == still
s.mask = mask
assert U.mask_for(ctx) == mask
# Each shape's frame is recorded as it is drawn, kept in the file, and changed only for
# the shape that is moved after reopening.
from autosolve.core import mask_watch
mask_watch.register()
drawn = bpy.data.masks.new(name="drawn"); drawn.layers.new(name="L"); drawn.use_fake_user = True
with clip_editor(clip):
    space = bpy.context.space_data
    space.mask, space.mode = drawn, "MASK"
    scene.frame_set(10); bpy.ops.mask.primitive_circle_add(); bpy.context.view_layer.update()
    scene.frame_set(30); bpy.ops.mask.select_all(action="DESELECT")
    bpy.ops.mask.primitive_square_add(location=(0.3, 0.3)); bpy.context.view_layer.update()
    space.mode = "TRACKING"
assert [list(v) for v in drawn[M.ANCHORS].values()] == [[10, 30]], drawn[M.ANCHORS]
path = os.path.join(os.path.dirname(mp4), "_test_masks.blend")
bpy.ops.wm.save_as_mainfile(filepath=path)
bpy.ops.wm.open_mainfile(filepath=path)
os.remove(path)
drawn, clip, scene = bpy.data.masks["drawn"], bpy.data.movieclips[0], bpy.context.scene
with clip_editor(clip):
    space = bpy.context.space_data
    space.mask, space.mode = drawn, "MASK"
    scene.frame_set(70); bpy.ops.mask.select_all(action="DESELECT")
    for p in drawn.layers[0].splines[1].points:
        p.select = True
    bpy.ops.transform.translate(value=(0.05, 0, 0)); bpy.context.view_layer.update()
    space.mode = "TRACKING"
assert [list(v) for v in drawn[M.ANCHORS].values()] == [[10, 70]], drawn[M.ANCHORS]
print("frames drawn on, after reopening and moving the square on 70:", [list(v) for v in drawn[M.ANCHORS].values()])
print("MASK TESTS PASSED")
