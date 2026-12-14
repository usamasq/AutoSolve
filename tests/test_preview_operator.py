"""Register the preview operator and run its two halves (thread worker, main-thread finish)."""
import sys, os, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bpy
from autosolve.core import ui_preview as U
from autosolve.core.frames import reader_for_clip
mp4 = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings()
U.register()
assert hasattr(bpy.ops.autosolve, "core_track_solve")
clip = bpy.data.movieclips.load(mp4)
clip.tracking.camera.sensor_width = 36; clip.tracking.camera.focal_length = 35
state = {}
U._track_worker(reader_for_clip(clip), state)
assert "error" not in state, state.get("error")
msgs = []
fake = types.SimpleNamespace(clip_name=clip.name, report=lambda lvl, m: msgs.append((lvl, m)))
res = U.AUTOSOLVE_OT_core_track_solve._finish(fake, bpy.context, state["result"])
print(res, msgs)
assert res == {"FINISHED"} and msgs[0][0] == {"INFO"}, msgs

# "Solve These Tracks" re-solves the tracks on the clip and deletes none of them.
from autosolve.core.blender_ctx import clip_editor
from autosolve.core.snapshot import camera_object
n_before = len(camera_object(clip)[1].tracks)
with clip_editor(clip):
    res = bpy.ops.autosolve.solve_tracks()
obj = camera_object(clip)[1]
print("solve_tracks:", res, len(obj.tracks), obj.reconstruction.is_valid, obj.reconstruction.average_error)
assert res == {"FINISHED"} and len(obj.tracks) == n_before and obj.reconstruction.is_valid

# The solve runs one Blender solve per step. Measure the longest step (how long Blender
# stops responding), then cancel midway, as ESC does: the clip comes back as it was.
import time
from autosolve.core.snapshot import TrackSnapshot
before = [(t.name, len(t.markers)) for t in obj.tracks]
err_before = obj.reconstruction.average_error
op = types.SimpleNamespace(report=lambda lvl, m: msgs.append((lvl, m)), timer=None)
U._start_solving(op, bpy.context, clip, TrackSnapshot(clip), len(obj.tracks), 0.0)
steps = []
for _ in range(3):
    t0 = time.time()
    assert U._solve_tick(op, bpy.context) is None
    steps.append(time.time() - t0)
U._cancel_solving(op)
print("first steps (s):", [round(x, 2) for x in steps])
assert [(t.name, len(t.markers)) for t in obj.tracks] == before
assert obj.reconstruction.is_valid and abs(obj.reconstruction.average_error - err_before) < 0.05
print("cancelling mid-solve restored the clip: OK")
op = types.SimpleNamespace(report=lambda lvl, m: msgs.append((lvl, m)), timer=None)
U._start_solving(op, bpy.context, clip, TrackSnapshot(clip), len(obj.tracks), 0.0)
longest, n = 0.0, 0
while True:
    t0 = time.time()
    r = U._solve_tick(op, bpy.context)
    longest, n = max(longest, time.time() - t0), n + 1
    if r is not None:
        break
print(f"full solve in {n} steps; the longest kept Blender busy for {longest:.2f} s")
assert r == {"FINISHED"} and obj.reconstruction.is_valid
U.unregister()
print("PREVIEW OPERATOR TEST PASSED")
