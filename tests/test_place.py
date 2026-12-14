"""Place on footage, the geometry:  python tests/test_place.py -- clean_dolly.mp4

After Auto-Track & Solve and Create 3D Scene on a benchmark shot, the surface found
under a pixel on the floor matches the true floor: normal within 5 degrees, and the
point under the cursor within 2% of the scene's size of it, at three spots across the
frame. The same for the wall when the shot tracked it, within 7 degrees: its points are
farther and seen at a slant, so a few pixels of noise tilt it more. A plane placed there appears
under the cursor, lying on the surface.
Needs <shot>_gt.json next to the movie (tools/gen_shots.py writes it): the true scene
has its floor at z = 0 and a wall at y = 10.
"""
import os, sys, json, math, importlib
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(ROOT)))
import bpy
import numpy as np
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

mp4 = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
gt = json.load(open(mp4[:-4] + "_gt.json"))
bpy.ops.wm.read_factory_settings()
addon = importlib.import_module(os.path.basename(os.path.abspath(ROOT)))
addon.register()
mod = lambda m: importlib.import_module(addon.__name__ + ".autosolve." + m)
U, tracks, solve, frames, snapshot, ctx = (mod("core.ui_preview"), mod("core.tracks"), mod("core.solve"),
                                          mod("core.frames"), mod("core.snapshot"), mod("core.blender_ctx"))
SC, S, P = mod("core.scene"), mod("core.surface"), mod("ui_place")

clip = bpy.data.movieclips.load(mp4)
clip.tracking.camera.sensor_width, clip.tracking.camera.focal_length = 36.0, 35.0
U._sync_scene_to_clip(bpy.context.scene, clip)
state = {}
U._track_worker(frames.reader_for_clip(clip), state)
tracks.write_to_clip(state["result"], clip, prefix="AS", tracking_object=snapshot.camera_object(clip)[1])
assert solve.auto_solve(clip, log=lambda *a: None)["valid"]
with ctx.clip_editor(clip):
    assert bpy.ops.autosolve.setup_scene() == {"FINISHED"}
sc = bpy.context.scene
cam = sc.camera
W, H = clip.size

# Align the solve to the truth through the cameras: rotation, then scale and offset.
ours, true = [], []
for c in snapshot.camera_object(clip)[1].reconstruction.cameras:
    g = gt["frames"].get(str(c.frame))
    if g is None:
        continue
    sc.frame_set(c.frame)
    ours.append(np.array(cam.matrix_world))
    true.append(np.array(g))
M = sum(t[:3, :3] @ o[:3, :3].T for o, t in zip(ours, true))
u, _, vt = np.linalg.svd(M)
R = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
po = np.array([o[:3, 3] for o in ours]) @ R.T
pt = np.array([t[:3, 3] for t in true])
po_c, pt_c = po - po.mean(0), pt - pt.mean(0)
s = float((po_c * pt_c).sum() / (po_c ** 2).sum())
off = pt.mean(0) - s * po.mean(0)
to_true = lambda X: s * (np.asarray(X) @ R.T) + off

pts = SC.world_bundles(sc, clip)
names = list(pts)
X = np.array([tuple(pts[n]) for n in names])
Xt = to_true(X)

frame = snapshot.camera_object(clip)[1].reconstruction.cameras[0].frame
sc.frame_set(frame)
screen, eye, ray_at = P.camera_view(sc, cam, X)
print(f"{np.isfinite(screen[:, 0]).sum()} of {len(X)} points in view on frame {frame}")


def check(label, mask, true_normal, true_plane, spots=3, max_deg=5.0):
    """Aim at `spots` places on the surface, spread over the frame, where it has points
    around the cursor (as a user would); each must find the true surface."""
    cand = np.flatnonzero(mask & np.isfinite(screen[:, 0]))
    assert len(cand) >= 4, f"no {label} points in view"
    # A spot is fair when this surface has 4+ points within 70 px and makes up 60%+ of
    # the points there; at a corner (floor meeting a box side) the target may tilt to
    # the other surface, and a user moves the mouse a little, as in After Effects.
    vis = np.flatnonzero(np.isfinite(screen[:, 0]))
    dist = np.linalg.norm(screen[cand][:, None] - screen[vis][None], axis=2) < 70
    on = mask[vis][None]
    support = (dist & on).sum(1)
    purity = support / np.maximum(dist.sum(1), 1)
    fair = cand[(support >= 4) & (purity >= 0.6)]
    assert len(fair), f"no clear {label} spot"
    order = fair[np.argsort(screen[fair, 0])]
    picks = sorted({order[int(q * (len(order) - 1))] for q in np.linspace(0.15, 0.85, spots)})
    scale = np.median(np.linalg.norm(X - X.mean(0), axis=1))
    for i in picks:
        cursor = screen[i]
        fit = S.fit_at(X, screen, cursor, eye, ray_at(cursor))
        assert fit is not None, label
        ang = math.degrees(math.acos(min(1.0, abs(float((R @ fit["normal"]) @ true_normal)))))
        off = abs(true_plane(to_true(fit["location"]))) / s / scale
        print(f"{label} at ({cursor[0]:.0f}, {cursor[1]:.0f}) px: normal {ang:.2f} deg from the true one, "
              f"point under the cursor {off * 100:.2f}% of the scene's size off it, {len(fit['inliers'])} points")
        assert ang < max_deg, ang
        assert off < 0.02, off
    return cursor, fit


cursor, fit = check("floor", np.abs(Xt[:, 2]) < 0.05, np.array([0, 0, 1.0]), lambda p: p[2])
wall = np.abs(Xt[:, 1] - 10) < 0.1
if (wall & np.isfinite(screen[:, 0])).sum() >= 4:
    check("wall", wall, np.array([0, -1.0, 0]), lambda p: p[1] - 10, spots=1, max_deg=7.0)
else:
    print("no wall tracked in this shot")

# Place a plane there: it appears under the cursor, with its Z along the surface normal.
obj = P.add_object(bpy.context, "PLANE", fit)
assert obj is not None and obj.name in sc.objects
v = world_to_camera_view(sc, cam, obj.location)
d = math.hypot(v.x * W - cursor[0], (1 - v.y) * H - cursor[1])
print(f"placed plane: {d:.2f} px from the cursor; normal along its local Z")
assert d < 1.0, d
z = np.array(obj.matrix_world.to_3x3().col[2])
assert np.allclose(z / np.linalg.norm(z), fit["normal"], atol=1e-4)
addon.unregister()
print("PLACE TESTS PASSED")
