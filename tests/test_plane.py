"""Plane tracking (core/plane.py, core/plane_blender.py, the Track Plane operator):

    python tests/test_plane.py -- <shot.mp4>

- A synthetic surface warped by known homographies, with an object passing in front of it,
  is followed to a fraction of a pixel, both ways from a middle frame.
- Cancelling stops the tracker.
- In Blender: a plane is added on its own tracking object, its corners round-trip, a
  tracked result is written (muted ends, corner tracks follow), re-tracking merges.
- Track Plane starts on the frame where the corners were last placed.
- Put on Render lays the image along the plane in the render (Linux: needs a GPU context),
  and Create 3D Scene keeps it there.
- On the shot: the operator's worker and finish track a plane on the clip. With the true
  corners (<shot>_plane.json beside it, from tools/shot_planes.py) the error is checked.
- The camera still solves with the planes object active, and the planes are untouched.
"""
import sys, os, json, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import cv2
import bpy
from autosolve.core import plane as P

mp4 = os.path.abspath(sys.argv[sys.argv.index("--") + 1])

# --- Synthetic: a textured card seen under a moving homography, a bar passing in front.
rng = np.random.default_rng(3)
tex = cv2.GaussianBlur((rng.random((300, 400)) * 255).astype(np.uint8), (0, 0), 1.5)
tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
card = np.float32([[0, 0], [399, 0], [399, 299], [0, 299]])
W, H, N = 960, 540, 60


def quad_at(t):
    a = t / (N - 1)
    c = np.float32([300 + 200 * a, 150 + 40 * np.sin(3 * a)])
    s = 0.8 + 0.3 * a
    tilt = 60 * a
    q = np.float32([[-200, -150], [200, -150], [200, 150], [-200, 150]]) * s
    q[1, 1] += tilt; q[2, 1] -= tilt
    return q + c


def frame(t):
    img = np.full((H, W, 3), 90, np.uint8)
    img += (rng.random((H, W, 3)) * 20).astype(np.uint8)
    Hm = cv2.getPerspectiveTransform(card, quad_at(t))
    warped = cv2.warpPerspective(tex, Hm, (W, H))
    m = cv2.warpPerspective(np.full((300, 400), 255, np.uint8), Hm, (W, H)) > 0
    img[m] = warped[m]
    x = int(100 + 12 * t)  # a bar crossing the card
    img[:, x:x + 60] = (40, 40, 200)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


frames = [frame(t) for t in range(N)]
for t0 in (0, 30, N - 1):
    out = P.track(enumerate(frames), t0, quad_at(t0), N)
    assert sorted(out) == list(range(N)), (t0, sorted(out)[:3], len(out))
    err = max(np.abs(out[t] - quad_at(t)).max() for t in out)
    print(f"synthetic from frame {t0}: {len(out)}/{N} frames, worst corner error {err:.2f} px")
    assert err < 0.5, err
calls = []
assert P.track(enumerate(frames), 30, quad_at(30), N, cancelled=lambda: calls.append(1) or len(calls) > 3) is None
print("cancel: OK")

# --- Blender: the planes object, corners, writing and merging.
from autosolve.core import plane_blender as B
from autosolve.core import ui_preview as U
from autosolve.core.frames import reader_for_clip
from autosolve.core.coords import TRACK_MAX_SIDE

bpy.ops.wm.read_factory_settings()
U.register()
clip = bpy.data.movieclips.load(mp4)
w, h = clip.size
assert B.active_plane(clip) is None and B.planes_object(clip) is None
pl = B.add_plane(clip, 20)
obj = B.planes_object(clip)
assert obj.name == B.OBJECT and clip.tracking.objects.active == obj
assert len(clip.tracking.tracks) == 0, "the camera's tracks are untouched"
assert len(B.corner_tracks(obj, pl)) == 4 and B.active_plane(clip) == pl
q = np.array([[100, 80], [400, 90], [380, 300], [120, 280]], float)
B.set_corners(clip, pl, 20, q)
assert np.abs(B.corners_at(clip, pl, 20) - q).max() < 1e-3
assert np.abs(B.corners_at(clip, pl, 35) - q).max() < 1e-3, "held after its last key"
B.write(clip, pl, {f: q + (f - 20) for f in range(10, 31)})
keys = {m.frame: m.mute for m in pl.markers}
assert keys[9] and keys[31] and not any(keys[f] for f in range(10, 31)), keys
assert np.abs(B.corners_at(clip, pl, 25) - (q + 5)).max() < 1e-3
B.write(clip, pl, {f: q for f in range(25, 41)})  # re-track part of it: merged
keys = {m.frame: m.mute for m in pl.markers}
assert not keys[20] and not keys[31] and keys[41] and keys[9], keys
assert np.abs(B.corners_at(clip, pl, 15) - (q - 5)).max() < 1e-3, "frames outside the new result kept"
ct = B.corner_tracks(obj, pl)[0]
assert ct.markers.find_frame(35) is not None, "corner tracks follow the plane"
assert all(t.hide and not t.select for t in B.corner_tracks(obj, pl)), "corner tracks hidden"
# No markers past the ends: Blender carries a dragged corner along wherever all 4 have one.
assert ct.markers.find_frame(41, exact=True) is None and ct.markers.find_frame(9, exact=True) is None
pl2 = B.add_plane(clip, 20)
assert pl2.name != pl.name and B.active_plane(clip) == pl2 and len(obj.plane_tracks) == 2
print("planes object, corners, write and merge: OK")

# --- Track Plane starts where the corners were placed, not on whatever frame is showing.
from autosolve.core import plane_watch as PW
sc = bpy.context.scene
sc.frame_set(20); PW.sync(clip)
assert B.start_frame(clip, pl2, 20) is None, "corners still where Add Plane put them"
m = pl2.markers.find_frame(20, exact=True)
m.corners = [(x + 0.01, y) for x, y in m.corners]  # as dragging a corner does
assert PW.check(clip) == [pl2.name]
sc.frame_set(45); PW.sync(clip)
assert B.start_frame(clip, pl2, 45) == 20
B.write(clip, pl2, {f: q for f in range(44, 47)})  # AutoSolve's own writes don't count
assert PW.check(clip) == [] and B.start_frame(clip, pl2, 45) == 20
m = pl2.markers.find_frame(45, exact=True)
m.corners = [(x, y + 0.01) for x, y in m.corners]
assert PW.check(clip) == [pl2.name] and B.start_frame(clip, pl2, 10) == 45
print("start frame: OK")

# --- The operator's two halves on the real shot.
reader = reader_for_clip(clip, max_side=TRACK_MAX_SIDE)
truth_path = mp4[:-4] + "_plane.json"
truth = None
if os.path.exists(truth_path):
    truth = {int(t): np.array(v) for t, v in json.load(open(truth_path))["frames"].items()}
    t_mid = sorted(truth)[len(truth) // 2]
    quad = truth[t_mid]
else:  # no true corners: a box in the middle of the picture
    t_mid = reader.count // 2
    quad = np.array([[w * .4, h * .4], [w * .6, h * .4], [w * .6, h * .6], [w * .4, h * .6]])
state = {"progress": 0.0, "message": ""}
U._plane_worker(reader, t_mid - reader.start, quad * reader.scale, state)
assert "error" not in state, state["error"]
msgs = []
op = types.SimpleNamespace(clip_name=clip.name, plane_name=pl2.name, start=reader.start, scale=reader.scale,
                           frame=t_mid + 1,
                           span=(reader.start + 1, reader.start + reader.count),
                           report=lambda lvl, m: msgs.append((lvl, m)))
assert U.AUTOSOLVE_OT_plane_track._finish(op, bpy.context, state) == {"FINISHED"}
print(msgs)
assert msgs and f"Plane tracked from frame {t_mid + 1} on frames" in msgs[-1][1]
tracked = sorted(m.frame for m in pl2.markers if not m.mute)
assert len(tracked) >= 2
if truth:
    err = [np.abs(B.corners_at(clip, pl2, t + 1) - truth[t]).max() for t in truth if t + 1 in tracked]
    print(f"{os.path.basename(mp4)}: {len(err)}/{len(truth)} frames, worst corner error {max(err):.2f} px")
    assert len(err) == len(truth) and max(err) < 1.0, (len(err), max(err))
# A plane removed while tracking: reported, nothing written.
op.plane_name = "gone"
msgs.clear()
assert U.AUTOSOLVE_OT_plane_track._finish(op, bpy.context, state) == {"CANCELLED"} and "removed" in msgs[0][1]
assert U.AUTOSOLVE_OT_plane_track._finish(op, bpy.context, {"error": "boom"}) == {"CANCELLED"}
print("operator worker and finish: OK")

# --- Put on Render: the image laid on the footage along the plane, in the render.
from autosolve.core import compositor as C
red = bpy.data.images.new("red", 64, 64)
red.pixels = [1.0, 0.0, 0.0, 1.0] * 64 * 64
pl2.image = red
C.pin(sc, clip, pl2)
C.pin(sc, clip, pl2)  # again: refreshed, not doubled
tree = sc.compositing_node_group
assert C.pinned(sc) == [pl2.name] and len([n for n in tree.nodes if C.KEY in n]) == 3
# Rendering needs a GPU context: CI has one on Linux only (Mesa), as for test_frames.
if sys.platform.startswith("linux"):
    f = (t_mid if truth else reader.count // 2) + 1
    sc.frame_set(f)
    sc.render.filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pin_test.png")
    assert bpy.ops.render.render(write_still=True) == {"FINISHED"}
    out = cv2.imread(sc.render.filepath)
    os.remove(sc.render.filepath)
    inside = np.zeros(out.shape[:2], np.uint8)
    cv2.fillPoly(inside, [np.round(B.corners_at(clip, pl2, f)).astype(np.int32)], 1)
    is_red = (out[..., 2] > 230) & (out[..., 1] < 30) & (out[..., 0] < 30)
    print(f"render: {is_red[inside > 0].mean():.1%} of the plane red, {is_red[inside == 0].sum()} px outside")
    assert is_red[inside > 0].mean() > 0.97 and is_red[inside == 0].sum() < 0.02 * (inside > 0).sum()
else:
    print("render check skipped: no GPU context off Linux in CI")
assert C.unpin(sc, pl2.name) and C.pinned(sc) == []
mc = next(n for n in tree.nodes if n.bl_idname == "CompositorNodeMovieClip")
assert mc.outputs["Image"].links[0].to_node.bl_idname == "CompositorNodeScale", "chain closed"
C.pin(sc, clip, pl2)
print("put on render: OK")

# --- The camera solves while the planes object is the active one; the planes stay.
from autosolve.core.blender_ctx import clip_editor
clip.tracking.camera.sensor_width = 36; clip.tracking.camera.focal_length = 35
state = {}
U._track_worker(reader_for_clip(clip), state)
assert "error" not in state, state.get("error")
clip.tracking.objects.active = obj
fake = types.SimpleNamespace(clip_name=clip.name, report=lambda lvl, m: msgs.append((lvl, m)))
U.AUTOSOLVE_OT_core_track_solve._finish(fake, bpy.context, state["result"])
with clip_editor(clip):
    res = bpy.ops.autosolve.solve_tracks()
cam = clip.tracking.objects[0]
print("solve with planes active:", res, cam.reconstruction.is_valid, cam.reconstruction.average_error)
assert res == {"FINISHED"} and cam.reconstruction.is_valid
assert clip.tracking.objects.active.is_camera, "solving shows the camera's tracks"
assert len(obj.plane_tracks) == 2 and len(obj.tracks) == 8 and not obj.reconstruction.is_valid
assert sorted(m.frame for m in pl2.markers if not m.mute) == tracked

# Create 3D Scene makes a new compositor tree (Blender's setup); the plane stays pinned,
# between the footage and its undistortion.
from autosolve import operators as O
O.register()
with clip_editor(clip):
    assert bpy.ops.autosolve.setup_scene() == {"FINISHED"}
tree = sc.compositing_node_group
assert tree.name.startswith("Tracking Setup") and C.pinned(sc) == [pl2.name], (tree.name, C.pinned(sc))
mc = next(n for n in tree.nodes if n.bl_idname == "CompositorNodeMovieClip")
over = mc.outputs["Image"].links[0].to_node
assert over.get(C.KEY) == pl2.name
assert over.outputs["Image"].links[0].to_node.bl_idname == "CompositorNodeMovieDistortion"
print("Create 3D Scene keeps the plane on the render: OK")
print("PLANE TESTS PASSED")
