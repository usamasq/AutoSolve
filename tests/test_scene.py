"""Scene setup and refinement after a Core solve:  python tests/test_scene.py -- clean_dolly.mp4

- Create 3D Scene finds the floor itself: the camera comes out level with the true
  ground (median tilt under 5 degrees; Blender's own orientation is ~22 degrees off).
- The scene is render-ready: the camera at eye height, the example cube on tracked
  floor and in view, floor points that stay on their tracks when projected, and a
  Cycles render with the footage behind it and the cube's shadow on it.
- Reduce Jitter re-solves without losing the solve or changing the lens.
Needs <shot>_gt.json next to the movie (tools/gen_shots.py writes it).
"""
import os, sys, json, math, importlib, types
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(ROOT)))
import bpy
import numpy as np

mp4 = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
gt = json.load(open(mp4[:-4] + "_gt.json"))
bpy.ops.wm.read_factory_settings()
addon = importlib.import_module(os.path.basename(os.path.abspath(ROOT)))
addon.register()
mod = lambda m: importlib.import_module(addon.__name__ + ".autosolve." + m)
U, tracks, solve, frames, snapshot = (mod("core.ui_preview"), mod("core.tracks"), mod("core.solve"),
                                      mod("core.frames"), mod("core.snapshot"))
from_ctx = mod("core.blender_ctx")

clip = bpy.data.movieclips.load(mp4)
clip.tracking.camera.sensor_width, clip.tracking.camera.focal_length = 36.0, 35.0
U._sync_scene_to_clip(bpy.context.scene, clip)
state = {}
U._track_worker(frames.reader_for_clip(clip), state)
tracks.write_to_clip(state["result"], clip, prefix="AS", tracking_object=snapshot.camera_object(clip)[1])
rep = solve.auto_solve(clip, log=lambda *a: None)
assert rep["valid"], rep


def tilt():
    sc = bpy.context.scene
    out = []
    for f in range(sc.frame_start, sc.frame_end + 1, 3):
        g = gt["frames"].get(str(f))
        if g is None:
            continue
        sc.frame_set(f)
        M, G, z = np.array(sc.camera.matrix_world), np.array(g), np.array([0, 0, 1.0])
        a, b = M[:3, :3].T @ z, G[:3, :3].T @ z
        out.append(math.degrees(math.acos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
    return float(np.median(out))


def check_render_ready():
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Vector
    SC = mod("core.scene")
    sc = bpy.context.scene
    obj = snapshot.camera_object(clip)[1]
    cams = list(obj.reconstruction.cameras)
    # The same frames Create 3D Scene measures: on a crane move the height changes, so
    # another sample of frames has another median.
    zs = sorted(m.translation.z for m in SC._camera_positions(sc, clip))
    h = float(zs[len(zs) // 2])
    print(f"camera height: {h:.2f} m")
    assert abs(h - SC.EYE_HEIGHT) < 0.05, h
    cube = sc.objects["Cube"]
    assert abs(cube.location.z - cube.dimensions.z / 2) < 1e-3, "the cube must sit on the floor"
    sc.frame_set(cams[0].frame)
    v = world_to_camera_view(sc, sc.camera, cube.location)
    print(f"cube on the first frame at {v.x:.2f}, {v.y:.2f}, {v.z:.1f} m away")
    assert 0 < v.x < 1 and 0 < v.y < 1 and v.z > 0, "the cube must be in view"
    # Floor points, projected through the scene camera, land on their tracks.
    W, H = clip.size
    pts = {n: p for n, p in SC.world_bundles(sc, clip).items() if abs(p.z) < 0.05}
    assert len(pts) >= 6, len(pts)
    errs = []
    for c in cams[::3]:
        sc.frame_set(c.frame)
        for t in obj.tracks:
            if t.name not in pts:
                continue
            m = t.markers.find_frame(c.frame)
            if m is None or m.mute:
                continue
            q = world_to_camera_view(sc, sc.camera, pts[t.name])
            errs.append(math.hypot((q.x - m.co.x) * W, (q.y - m.co.y) * H))
    print(f"floor points projected onto their tracks: median {np.median(errs):.2f} px, "
          f"95th percentile {np.percentile(errs, 95):.2f} px over {len(errs)} markers")
    if abs(clip.tracking.camera.k1) < 1e-6:  # with distortion, markers sit on the distorted plate
        assert np.median(errs) < 1.0, np.median(errs)
    # A small render: the footage is behind the CG, and the cube's shadow darkens it.
    assert sc.render.engine == "CYCLES" and sc.render.film_transparent
    if sys.platform == "win32" and os.environ.get("CI"):
        # Rendering initialises Blender's GPU backend, which crashes on GitHub's headless
        # Windows runners (no Vulkan, broken OpenGL fallback). Linux and macOS render.
        print("render check skipped on Windows CI")
        return
    sc.frame_set(cams[0].frame)  # where the cube was checked to be in view
    sc.render.resolution_percentage = 25
    sc.cycles.samples, sc.cycles.use_denoising = 16, False
    out = os.path.join(bpy.app.tempdir, "autosolve_render_%s.png")

    def render(tag):
        sc.render.filepath = out % tag
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(sc.render.filepath)
        return np.array(img.pixels[:]).reshape(img.size[1], img.size[0], 4)[..., :3]
    with_cube = render("cube")
    cube.hide_render = True
    plate = render("plate")
    cube.hide_render = False
    sc.render.resolution_percentage = 100
    darker = int(((plate - with_cube).mean(2) > 0.02).sum())
    print(f"render: footage std {plate.std():.3f}, pixels the cube darkens or covers: {darker}")
    assert plate.std() > 0.05, "the footage must show behind the render"
    assert darker >= 20, darker
    # The footage in the render looks as it does in the clip (AgX, Blender's default
    # view transform, turned its whites grey): compare with the frame itself.
    assert sc.view_settings.view_transform == "Standard"
    frames = mod("core.frames")
    reader = frames.reader_for_clip(clip, max_side=480, grey=False)
    reader.start, reader.count = cams[0].frame - clip.frame_start, 1
    src = np.asarray(next(iter(reader))[1], np.float64) / 255.0  # RGB
    gap = abs(float(np.percentile(src, 99)) - float(np.percentile(plate, 99)))
    print(f"render vs footage: 99th percentile {np.percentile(plate, 99):.3f} vs {np.percentile(src, 99):.3f}, "
          f"mean {plate.mean():.3f} vs {src.mean():.3f}")
    assert gap < 0.04 and abs(plate.mean() - src.mean()) < 0.04, gap


with from_ctx.clip_editor(clip):
    for t in clip.tracking.tracks:
        t.select = False
    assert bpy.ops.autosolve.setup_scene() == {"FINISHED"}
    t1 = tilt()
    print(f"tilt after Create 3D Scene: {t1:.2f} deg")
    assert t1 < 5.0, t1
    check_render_ready()
    f0 = clip.tracking.camera.focal_length
    assert bpy.ops.autosolve.smooth_tracks() == {"FINISHED"}
    rec = clip.tracking.objects[0].reconstruction
    print(f"after smoothing: valid={rec.is_valid} error={rec.average_error:.2f} focal={clip.tracking.camera.focal_length:.2f}")
    assert rec.is_valid and rec.average_error < 1.0
    assert abs(clip.tracking.camera.focal_length - f0) < 1e-4, "smoothing must keep the lens"
    t2 = tilt()
    print(f"tilt after smoothing: {t2:.2f} deg")
    assert t2 < 5.0, "smoothing must keep the floor level"
addon.unregister()
print("SCENE TESTS PASSED")
