"""Score plane tracking against true corners (tools/shot_planes.py):

    python tools/plane_bench.py -- <shots_dir> [shot_name ...]

For each shot with a <shot>_plane.json, places the true corners on the middle frame of
the face's run (as a user would place them), tracks both ways with core/plane.py and
reports how many of the face's frames were followed and the corner error on them.
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import bpy
from autosolve.core import plane
from autosolve.core.frames import reader_for_clip
from autosolve.core.coords import TRACK_MAX_SIDE

args = sys.argv[sys.argv.index("--") + 1:]
shots_dir, names = args[0], args[1:]
rows = []
for fn in sorted(os.listdir(shots_dir)):
    if not fn.endswith("_plane.json"):
        continue
    name = fn[:-len("_plane.json")]
    if names and name not in names:
        continue
    truth = {int(t): np.array(q) for t, q in json.load(open(os.path.join(shots_dir, fn)))["frames"].items()}
    clip = bpy.data.movieclips.load(os.path.join(shots_dir, name + ".mp4"))
    reader = reader_for_clip(clip, max_side=TRACK_MAX_SIDE)
    ts = sorted(truth)
    t0 = ts[len(ts) // 2]
    t = time.time()
    out = plane.track(((i - reader.start, img) for i, img in reader), t0 - reader.start,
                      truth[t0] * reader.scale, reader.count)
    secs = time.time() - t
    got = {k + reader.start: q / reader.scale for k, q in out.items()}
    err = [np.abs(got[k] - truth[k]).max() for k in ts if k in got]
    extra = sorted(k for k in got if k not in truth)
    rows.append((name, len(err), len(ts), np.median(err), np.percentile(err, 95), max(err), len(extra), secs))
    print(f"{name}: followed {len(err)}/{len(ts)} frames of the face, corner error median "
          f"{np.median(err):.2f} px, 95% {np.percentile(err, 95):.2f}, worst {max(err):.2f}; "
          f"{len(extra)} frames beyond its run; {secs:.1f}s")
    bpy.data.movieclips.remove(clip)
print("\n| Shot | Frames followed | Corner error median | 95% | worst |")
print("|---|---|---|---|---|")
for r in rows:
    print(f"| {r[0]} | {r[1]}/{r[2]} | {r[3]:.2f} px | {r[4]:.2f} px | {r[5]:.2f} px |")
