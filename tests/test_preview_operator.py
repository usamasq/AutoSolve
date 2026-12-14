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
U.unregister()
print("PREVIEW OPERATOR TEST PASSED")
