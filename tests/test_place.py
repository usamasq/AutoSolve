"""Place on footage, the geometry:  python tests/test_place.py -- clean_dolly.mp4

After Auto-Track & Solve and Create 3D Scene on a benchmark shot, the surface found
under a pixel on the floor matches the true floor: normal within 5 degrees, and the
point under the cursor within 2% of the scene's size of it, at three spots across the
frame. The same for the wall when the shot tracked it, within 7 degrees: its points are
farther and seen at a slant, so a few pixels of noise tilt it more. A plane placed there appears
under the cursor, lying on the surface.
Through the lens (core/lens.py), solved points land on their markers on the distorted
footage. In the Clip Editor (its pan and zoom stood in for), the tool's hover finds the
floor, and Set as Floor keeps what was placed on the same spot of the footage.
Needs <shot>_gt.json next to the movie (tools/gen_shots.py writes it): the true scene
has its floor at z = 0 and a wall at y = 10.
"""
import os, sys, json, math, importlib
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(ROOT)))
import bpy
import numpy as np
from mathutils import Vector

mp4 = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
gt = json.load(open(mp4[:-4] + "_gt.json"))
bpy.ops.wm.read_factory_settings()
addon = importlib.import_module(os.path.basename(os.path.abspath(ROOT)))
addon.register()
mod = lambda m: importlib.import_module(addon.__name__ + ".autosolve." + m)
U, tracks, solve, frames, snapshot, ctx = (mod("core.ui_preview"), mod("core.tracks"), mod("core.solve"),
                                          mod("core.frames"), mod("core.snapshot"), mod("core.blender_ctx"))
SC, S, P, L = mod("core.scene"), mod("core.surface"), mod("ui_place"), mod("core.lens")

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

# The camera with its lens, as the Clip Editor draws it: solved points land on their
# markers on the distorted footage, and a click's ray goes back through the point.
tobj = snapshot.camera_object(clip)[1]
by_name = {t.name: t for t in tobj.tracks}
rec = tobj.reconstruction.cameras
print(f"lens: {clip.tracking.camera.distortion_model} k1 {clip.tracking.camera.k1:.4f}")
for c in (rec[0], rec[len(rec) // 2], rec[-1]):
    sc.frame_set(c.frame)
    lc = L.from_blender(sc, clip)
    proj, mark = [], []
    for n, p in zip(names, X):
        m = by_name[n].markers.find_frame(c.frame, exact=True)
        if m is not None and not m.mute:
            proj.append(lc.project(p)[0])
            mark.append((m.co[0] * W, m.co[1] * H))
    d = np.linalg.norm(np.array(proj) - np.array(mark), axis=1)
    print(f"frame {c.frame}: solved points {np.median(d):.2f} px from their markers (median, {len(d)} points)")
    assert np.median(d) < 1.0, np.median(d)
    q = lc.project(X)
    ok = ((q >= 0) & (q <= (W, H))).all(1)
    for i in np.flatnonzero(ok)[:20]:
        r = lc.ray(q[i])
        v = X[i] - lc.eye
        assert np.linalg.norm(np.cross(r, v / np.linalg.norm(v))) < 1e-6

frame = rec[0].frame
sc.frame_set(frame)
lc = L.from_blender(sc, clip)
screen = lc.project(X)
screen[~((screen >= 0) & (screen <= (W, H))).all(1)] = np.nan
eye, ray_at = lc.eye, lc.ray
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
d = float(np.linalg.norm(L.from_blender(sc, clip).project(np.array(obj.location))[0] - cursor))
print(f"placed plane: {d:.2f} px from the cursor; normal along its local Z")
assert d < 1.0, d
z = np.array(obj.matrix_world.to_3x3().col[2])
assert np.allclose(z / np.linalg.norm(z), fit["normal"], atol=1e-4)

# The tool's own code in the Clip Editor, with a stand-in for the editor's pan and zoom:
# hovering a floor point finds the floor there, and Set as Floor keeps what was placed
# on the same spot of the footage.
from types import SimpleNamespace as NS
zoom, pan = 0.6, (37.0, -12.0)
v2d = NS(view_to_region=lambda u, v, clip=False: (round(u * W * zoom + pan[0]), round(v * H * zoom + pan[1])),
         region_to_view=lambda x, y: ((x - pan[0]) / (W * zoom), (y - pan[1]) / (H * zoom)))
region = NS(type="WINDOW", view2d=v2d, x=0, y=0, width=W, height=H)
space = NS(clip_user=NS(use_render_undistorted=False), show_stable=False)
view = P._ClipView(NS(regions=[region], spaces=NS(active=space)))
op = NS(clip_name=clip.name, view=view, placed=[])
Op = P.AUTOSOLVE_OT_place
op.get_clip = lambda: Op.get_clip(op)
op.read_points = lambda c: Op.read_points(op, c)
op.read_points(bpy.context)
floor = np.abs(to_true(op.X)[:, 2]) < 0.05
at = view.project(bpy.context, clip, op.X)
dense = [i for i in np.flatnonzero(floor & np.isfinite(at[:, 0]))
         if (np.linalg.norm(at[floor] - at[i], axis=1) < 40).sum() >= 6]
assert dense, "no floor point with neighbours in the Clip Editor"
mx, my = at[dense[len(dense) // 2]]
fit2 = Op._fit(op, bpy.context, mx, my)
assert fit2 is not None
ang = math.degrees(math.acos(min(1.0, abs(float((R @ fit2["normal"]) @ np.array([0, 0, 1.0]))))))
print(f"Clip Editor: floor under ({mx:.0f}, {my:.0f}) found within {ang:.2f} deg")
assert ang < 5.0, ang
P._state.update(fit=fit2, op=op)
add = NS(kind="PLANE", report=lambda *a: None)
assert P.AUTOSOLVE_OT_place_add.execute(add, bpy.context) == {"FINISHED"} and op.placed
plane = bpy.data.objects[op.placed[-1]]
where = lambda: view.project(bpy.context, clip, np.array(plane.matrix_world.translation))[0]
p0 = where()
assert np.linalg.norm(p0 - (mx, my)) < 1.5, (p0, mx, my)
add.kind = "FLOOR"
assert P.AUTOSOLVE_OT_place_add.execute(add, bpy.context) == {"FINISHED"}
d = np.linalg.norm(where() - p0)
print(f"after Set as Floor the plane is {d:.2f} px from where it was")
assert d < 0.5, d
z = np.array(plane.matrix_world.to_3x3().col[2])
print(f"and it lies on the new floor: {math.degrees(math.acos(abs(z[2]) / np.linalg.norm(z))):.2f} deg")
P._state.update(fit=None, op=None)

# The tool as the user drives it: pick Cube, hover, click once. The cube lands under
# the cursor and the tool ends (no menu in between); Shift+click keeps it running.
removed = []
op.kind, op.done, op.mouse = "CUBE", False, None
op.handle = (NS(draw_handler_remove=lambda h, r: removed.append(h)), "handle")
op._finish = lambda c: Op._finish(op, c)
op._fit = lambda c, x, y: Op._fit(op, c, x, y)
op.report = lambda *a: None
view.area.tag_redraw = lambda: None
P._state.update(op=op)
ev = lambda t, v="NOTHING", shift=False: NS(type=t, value=v, mouse_x=int(mx), mouse_y=int(my), shift=shift)
n0 = len(sc.objects)
assert Op.modal(op, bpy.context, ev("MOUSEMOVE")) == {"RUNNING_MODAL"} and P._state["fit"] is not None
assert Op.modal(op, bpy.context, ev("LEFTMOUSE", "PRESS", shift=True)) == {"RUNNING_MODAL"}
assert Op.modal(op, bpy.context, ev("LEFTMOUSE", "PRESS")) == {"FINISHED"} and removed
assert len(sc.objects) == n0 + 2 and P._state["op"] is None, (len(sc.objects), n0)
cube = bpy.data.objects[op.placed[-1]]
base = np.array(cube.matrix_world @ Vector((0, 0, -1)))  # the middle of its bottom face
d = float(np.linalg.norm(view.project(bpy.context, clip, base)[0] - (mx, my)))
print(f"clicked cube: it rests on the surface {d:.2f} px from the click")
assert d < 1.5, d

# Opening another file while placing ends the tool: its drawing goes and the panel no
# longer shows it as running (it used to stay stuck until Blender restarted).
removed.clear()
op.handle = (NS(draw_handler_remove=lambda h, r: removed.append(h)), "handle")
op.done = False
P._state.update(op=op)
assert P.active_kind() == "CUBE"
bpy.ops.wm.read_homefile(use_empty=True)
assert removed and P.active_kind() is None and op.done, (removed, P.active_kind())
print("opening a file ends a running tool")
addon.unregister()
assert P._on_load not in bpy.app.handlers.load_pre
print("PLACE TESTS PASSED")
