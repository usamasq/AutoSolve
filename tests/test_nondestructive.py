"""The Core operator must never destroy the user's work:  python tests/test_nondestructive.py -- shot.mp4

- A failed solve puts the user's tracks, camera and solve back exactly.
- An exception mid-solve does the same.
- A good solve replaces the camera's tracks, never another tracking object's,
  and leaves the user's active tracking object selected.
"""
import sys, os, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import bpy
from autosolve.core import ui_preview as U, solve, snapshot
from autosolve.core.frames import reader_for_clip
from autosolve.core.tracks import TrackSet

mp4 = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings()
U.register()


def run(clip, ts):
    msgs = []
    fake = types.SimpleNamespace(clip_name=clip.name, report=lambda lvl, m: msgs.append((lvl, m)))
    return U.AUTOSOLVE_OT_core_track_solve._finish(fake, bpy.context, ts), msgs


def dump(clip):
    cam = snapshot.camera_object(clip)[1]
    return ([(t.name, [(m.frame, tuple(round(c, 5) for c in m.co), m.mute) for m in t.markers]) for t in cam.tracks],
            round(clip.tracking.camera.focal_length, 4), round(clip.tracking.camera.k1, 5),
            clip.tracking.settings.use_tripod_solver)


def junk_tracks(clip, n=5):
    """Tracks that can't give a solve: fewer than the 8 the solver needs."""
    W, H, T = clip.size[0], clip.size[1], clip.frame_duration
    rng = np.random.default_rng(0)
    xy = np.repeat(rng.uniform(50, [W - 50, H - 50], (n, 1, 2)), T, axis=1)
    return TrackSet(xy, np.ones((n, T), bool), W, H, 0, "junk")


clip = bpy.data.movieclips.load(mp4)
clip.tracking.camera.sensor_width = 36
clip.tracking.camera.focal_length = 50
clip.tracking.camera.k1 = -0.02

# A second, non-camera tracking object that is active: Core must not touch it.
other = clip.tracking.objects.new("Prop")
other.tracks.new(name="prop_track", frame=1)
clip.tracking.active_object_index = list(clip.tracking.objects).index(other)

# The user's hand-made camera tracks.
cam_idx, cam = snapshot.camera_object(clip)
for k in range(3):
    t = cam.tracks.new(name=f"user_{k}", frame=3)
    for f in range(3, 12):
        t.markers.insert_frame(f, co=(0.2 + 0.1 * k, 0.5 + 0.01 * f))
    t.markers.insert_frame(12, co=(0.2 + 0.1 * k, 0.62)).mute = True
before = dump(clip)

# 1. Failed solve: everything comes back.
res, msgs = run(clip, junk_tracks(clip))
assert res == {"FINISHED"} and msgs[0][0] == {"WARNING"} and "put back" in msgs[0][1], msgs
assert dump(clip) == before, (dump(clip), before)
assert clip.tracking.objects.active.name == "Prop" and len(other.tracks) == 1
print("failed solve restored the user's tracks: OK")

# 2. Exception mid-solve: everything comes back.
def boom(clip, **kw):  # fails after its first step, like a solve that raises midway
    yield "Measuring the lens"
    raise RuntimeError("boom")
real = solve.solve_steps
solve.solve_steps = boom
try:
    res, msgs = run(clip, junk_tracks(clip))
finally:
    solve.solve_steps = real
assert res == {"CANCELLED"} and msgs[0][0] == {"ERROR"} and "restored" in msgs[0][1], msgs
assert dump(clip) == before
print("exception restored the user's tracks: OK")

# 3. Good solve: camera tracks replaced, the other object untouched, active object kept.
state = {}
U._track_worker(reader_for_clip(clip), state)
assert "error" not in state, state.get("error")
clip.tracking.camera.focal_length = 35
res, msgs = run(clip, state["result"])
assert res == {"FINISHED"} and msgs[0][0] == {"INFO"}, msgs
assert all(t.name.startswith("AS_") for t in cam.tracks) and len(cam.tracks) > 50
assert cam.reconstruction.is_valid
assert len(other.tracks) == 1 and clip.tracking.objects.active.name == "Prop"
print("good solve replaced only the camera's tracks:", msgs[0][1])

# 4. A clip that already has a solve keeps it when a later run fails.
solved = dump(clip)
err = cam.reconstruction.average_error
res, msgs = run(clip, junk_tracks(clip))
assert "put back" in msgs[0][1], msgs
assert dump(clip) == solved, (dump(clip)[1:], solved[1:])
assert cam.reconstruction.is_valid and abs(cam.reconstruction.average_error - err) < 0.05, \
    (cam.reconstruction.average_error, err)
print(f"existing solve restored: {err:.3f} px -> {cam.reconstruction.average_error:.3f} px: OK")


# 5. ESC stops the tracking thread instead of leaving it running. The reader "presses
# ESC" after its third frame, so this doesn't depend on how fast the machine is.
import threading
state = {}
reader = reader_for_clip(clip)
real_iter = type(reader).__iter__
frames_read = []
def iter_then_cancel(self):
    for i, img in real_iter(self):
        frames_read.append(i)
        if len(frames_read) == 3:
            state["cancel"] = True
        yield i, img
reader.__class__ = type("CancellingReader", (type(reader),), {"__iter__": iter_then_cancel})
th = threading.Thread(target=U._track_worker, args=(reader, state))
th.start(); th.join(timeout=30)
assert not th.is_alive() and state.get("cancelled") and "result" not in state, state.keys()
assert len(frames_read) <= 5, f"kept tracking for {len(frames_read)} frames after ESC"
print("ESC stops the tracking thread: OK")

U.unregister()
print("NON-DESTRUCTIVE TESTS PASSED")
