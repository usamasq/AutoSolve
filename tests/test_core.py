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

# _thin_frames: the focal ladder solves on every k-th frame; the keyframes stay, and
# undoing restores every marker's mute exactly (markers muted before stay muted).
from autosolve.core import solve as SV
state = lambda: [(t.name, m.frame, m.mute) for t in SV._camera(clip).tracks for m in t.markers]
before = state()
undo = SV._thin_frames(clip, (22, 23), max_frames=10)
live = {m.frame for t in SV._camera(clip).tracks for m in t.markers if not m.mute}
assert 10 <= len(live) <= 13 and {22, 23} <= live, sorted(live)
SV._mute_undo(undo, clip)
assert state() == before

# keyframes.choose: a moving camera gives a pair with parallax; a pure pan gives none.
from autosolve.core import keyframes as K
rng = np.random.default_rng(0)
X = np.c_[rng.uniform(-4, 4, 120), rng.uniform(-2, 2, 120), rng.uniform(6, 20, 120)]
def project(R, t, f=800.0, w=960, h=540):
    P = (X - t) @ R.T
    return np.c_[f * P[:, 0] / P[:, 2] + w / 2, f * P[:, 1] / P[:, 2] + h / 2]
def rot_y(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
frames = 40
dolly = np.stack([project(np.eye(3), np.array([0.05 * i, 0, 0])) for i in range(frames)], 1)
pan = np.stack([project(rot_y(0.004 * i), np.zeros(3)) for i in range(frames)], 1)
vis = np.ones((120, frames), bool)
kf = K.choose(TrackSet(dolly, vis, 960, 540))
print("keyframes for a dolly:", kf)
assert kf is not None and kf[1] - kf[0] >= 10, kf
assert K.choose(TrackSet(pan, vis, 960, 540)) is None, "a pan has no parallax"
# An aerial: most points on distant flat ground, the parallax in the rest (rooftops).
# The median point has almost none; the upper quartile has it.
X = np.r_[np.c_[rng.uniform(-60, 60, 84), rng.uniform(-30, 30, 84), np.full(84, 150.0)], X[:36]]
aerial = np.stack([project(np.eye(3), np.array([0.01 * i, 0, 0])) for i in range(frames)], 1)
kf = K.choose(TrackSet(aerial, vis, 960, 540))
print("keyframes for an aerial:", kf)
assert kf is not None and kf[1] - kf[0] >= 10, kf
# best_tracks keeps every frame covered: 200 long tracks on frames 0-59, then a blurry
# stretch (60-99) where every track lives 10 frames. Picking the longest 160 alone
# would leave frames 60-99 with none, and the solve would lose them.
from autosolve.core import filters as F
T_, n_long, n_short = 100, 200, 400
xy = rng.uniform(0, 900, (n_long + n_short, T_, 2)); vis = np.zeros((n_long + n_short, T_), bool)
vis[:n_long, 0:60] = True
for i in range(n_short):
    s = 60 + (i * 31) // n_short  # starts on frames 60-90, so 60-99 all have tracks
    vis[n_long + i, s:s + 10] = True
kept = F.best_tracks(TrackSet(xy, vis, 960, 540), max_tracks=160)
per_frame = kept.visible.sum(0)
print(f"best_tracks: {kept.count} tracks, fewest on a frame {per_frame.min()}")
assert (per_frame >= np.minimum(30, vis.sum(0))).all(), per_frame  # 30, or all a frame has
# 4K is tracked on 1920 px frames, so its tracks carry twice the pixel noise in clip
# pixels. The pixel thresholds scale with it: the same scene at 4K keeps its static
# tracks and finds its keyframes as at HD.
assert C.px_unit(960, 540) == 1.0 and C.px_unit(1920, 1080) == 1.0
assert C.px_unit(3840, 2160) == 2.0 and C.px_unit(2160, 3840) == 2.0
X = np.c_[rng.uniform(-4, 4, 120), rng.uniform(-2, 2, 120), rng.uniform(6, 20, 120)]
dolly = np.stack([project(np.eye(3), np.array([0.05 * i, 0, 0])) for i in range(frames)], 1)
vis = np.ones((len(X), frames), bool)
for name, s in (("960", 1), ("4K", 4)):
    w, h = 960 * s, 540 * s  # 0.1 px of noise on the 1920 px frames it is tracked on
    ts = TrackSet(dolly * s + rng.normal(0, 0.1 * max(1, w / 1920), dolly.shape), vis, w, h)
    cut = F.epipolar_filter(ts).meta["epipolar_cut"]
    kf = K.choose(ts)
    print(f"{name}: epipolar cut {cut} of {len(X)}, keyframes {kf}")
    assert cut <= len(X) // 3, cut  # unscaled thresholds cut 49 at 4K
    assert kf is not None and kf[1] - kf[0] >= 10, kf
print("ALL CORE TESTS PASSED")
