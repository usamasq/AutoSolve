"""Scene setup and refinement after a Core solve:  python tests/test_scene.py -- clean_dolly.mp4

- Create 3D Scene finds the floor itself: the camera comes out level with the true
  ground (median tilt under 5 degrees; Blender's own orientation is ~22 degrees off).
- Apply Smoothing re-solves without losing the solve or changing the lens.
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


with from_ctx.clip_editor(clip):
    for t in clip.tracking.tracks:
        t.select = False
    assert bpy.ops.autosolve.setup_scene() == {"FINISHED"}
    t1 = tilt()
    print(f"tilt after Create 3D Scene: {t1:.2f} deg")
    assert t1 < 5.0, t1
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
