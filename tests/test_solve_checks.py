"""The solve must say how far it can be trusted:  python tests/test_solve_checks.py -- clean_dolly.mp4

- On a dolly shot (rotation plus travel) the focal length is measured from the
  shot, close to the true 28 mm, starting from a 35 mm guess.
- With 'focal length known' the user's value is kept exactly.
- A solve whose error is above the limit is reported as not valid, with a reason.
- Muting tracks, solving, unmuting and solving again (what pruning does) doesn't
  crash Blender. It did when the unmute wrote through marker references kept across a
  solve: the solve can reallocate the marker arrays.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bpy
from autosolve.core import ui_preview as U, solve, tracks
from autosolve.core.frames import reader_for_clip
from autosolve.core.snapshot import camera_object

mp4 = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
TRUE_FOCAL = 28.0  # clean_dolly in tools/gen_shots.py
bpy.ops.wm.read_factory_settings()
state = {}
clip0 = bpy.data.movieclips.load(mp4)
U._track_worker(reader_for_clip(clip0), state)
ts = state["result"]


def fresh(focal):
    clip = bpy.data.movieclips.load(mp4)
    clip.tracking.camera.sensor_width = 36.0
    clip.tracking.camera.focal_length = focal
    tracks.write_to_clip(ts, clip, prefix="AS", tracking_object=camera_object(clip)[1])
    return clip


quiet = lambda *a: None
rep = solve.auto_solve(fresh(35.0), log=quiet)
f = bpy.data.movieclips[-1].tracking.camera.focal_length
print("measured:", rep["focal"], round(f, 2), rep["valid"], rep.get("error"))
assert rep["valid"] and rep["focal"] == "measured", rep
assert abs(f / TRUE_FOCAL - 1) < 0.06, f

rep = solve.auto_solve(fresh(31.0), focal_known=True, log=quiet)
f = bpy.data.movieclips[-1].tracking.camera.focal_length
print("known:", rep["focal"], round(f, 4))
assert rep["focal"] == "known" and abs(f - 31.0) < 1e-4, (rep, f)

rep = solve.auto_solve(fresh(35.0), max_error=0.01, log=quiet)
print("gate:", rep["valid"], rep.get("reason"))
assert not rep["valid"] and rep["reason"] == "high_error" and "px" in rep["message"], rep
print("OK")

# Pruning's mute/solve/unmute cycle, on freshly written tracks (where it used to crash).
clip = fresh(35.0)
obj = camera_object(clip)[1]
n_muted = sum(m.mute for t in obj.tracks for m in t.markers)
for i in range(4):
    longest = sorted(obj.tracks, key=lambda t: -len(t.markers))
    muted = solve._mute(longest[60:], True)
    solve._solve(clip, kf=solve._Keyframes(clip))
    solve._mute_undo(muted, clip)
    assert sum(m.mute for t in obj.tracks for m in t.markers) == n_muted, "unmute must restore exactly"
    r = solve._solve(clip, refine_focal=True, kf=solve._Keyframes(clip, chosen=True))
    assert r["valid"], r
print("mute, solve, unmute, solve x4: no crash: OK")

