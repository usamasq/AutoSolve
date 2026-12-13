"""Core tests, run headless with the PyPI bpy package:  python tests/test_core.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import bpy
from autosolve.core import coords as C, tracks as T
from autosolve.core.tracks import TrackSet

# coords round trips
p = np.array([[0.0, 0.0], [960.0, 540.0], [480.25, 100.5]])
assert np.allclose(C.marker_to_pixels(C.pixels_to_marker(p, 960, 540), 960, 540), p)
assert np.allclose(C.pixels_to_marker([[0, 0]], 960, 540), [[0, 1]])          # top-left pixel corner -> marker (0,1)
assert C.clip_frame_to_scene_frame(C.video_index_to_clip_frame(0), 101) == 101
assert C.scene_frame_to_clip_frame(150, 101) == 50
s, px, py = C.letterbox(1920, 1080, 512, 512)
q = C.to_model_space([[1920, 1080]], s, px, py)
assert np.allclose(C.from_model_space(q, s, px, py), [[1920, 1080]])
assert np.allclose(C.from_model_space(C.to_model_space(p, (0.5, 0.25)), (0.5, 0.25)), p)

# write_to_clip: partial tracks get no stray markers, gaps end with a muted marker
bpy.ops.wm.read_factory_settings()
clip = bpy.data.movieclips.load(os.path.abspath(sys.argv[sys.argv.index("--") + 1]))
W, H, N = clip.size[0], clip.size[1], clip.frame_duration
xy = np.zeros((2, N, 2)); vis = np.zeros((2, N), bool)
xy[:, :, 0] = np.arange(N) * 3 + 50; xy[:, :, 1] = 100
vis[0, 20:40] = True                     # starts mid-clip
vis[1, 0:10] = True; vis[1, 15:25] = True  # two runs with a gap
T.write_to_clip(TrackSet(xy, vis, W, H), clip)
t0, t1 = clip.tracking.objects.active.tracks
live0 = [m.frame for m in t0.markers if not m.mute]
assert live0 == list(range(21, 41)), live0                     # no marker at frame 1
assert [m.frame for m in t0.markers if m.mute] == [41]
assert [m.frame for m in t1.markers if m.mute] == [11, 26]
back = T.read_from_clip(clip)
assert (back.visible == vis).all() and np.allclose(back.xy[vis], xy[vis], atol=1e-3)
print("ALL CORE TESTS PASSED")
