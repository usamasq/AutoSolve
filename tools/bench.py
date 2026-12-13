"""Benchmark: run tracker + solver configs on ground-truth shots, score against the true camera.
Run with Blender's Python (bpy module):  python bench.py -- <shots_dir> <out.csv> [config ...]"""
import sys, os, json, time, csv, subprocess, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bpy
from autosolve.core import tracks as T, solve as S, filters as FI
from autosolve.core.frames import FrameReader
from autosolve.core.backends import lk as LK, native as NAT

args = sys.argv[sys.argv.index("--") + 1:]
SHOTS, OUT, CONFIGS = args[0], args[1], (args[2:] or ["native_plain", "native_auto", "lk_auto"])
FOCAL_GUESS = 35.0  # users rarely know their focal length; true value is 28 mm


def movie_for(shot):
    mp4 = os.path.join(SHOTS, shot + ".mp4")
    if not os.path.exists(mp4):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "24", "-i",
                        os.path.join(SHOTS, shot, "f_%04d.png"), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "18", "-pix_fmt", "yuv420p", mp4], check=True)
    return mp4


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(d.T @ s / len(src))
    Sg = np.eye(3); Sg[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ Sg @ Vt
    var = (s ** 2).sum() / len(src)
    c = (D * np.diag(Sg)).sum() / var if var > 1e-12 else 1.0
    return c, R, mu_d - c * R @ mu_s


def rot_angle(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def score(clip, gt):
    rec = clip.tracking.objects.active.reconstruction
    if not rec.is_valid:
        return {}
    est_p, est_R, gt_p, gt_R = [], [], [], []
    for cam in rec.cameras:
        g = gt["frames"].get(str(cam.frame))
        if g is None:
            continue
        m = np.array([list(r) for r in cam.matrix]); g = np.array(g)
        est_p.append(m[:3, 3]); est_R.append(m[:3, :3]); gt_p.append(g[:3, 3]); gt_R.append(g[:3, :3])
    est_p, gt_p = np.array(est_p), np.array(gt_p)
    extent = np.linalg.norm(gt_p - gt_p.mean(0), axis=1).max()
    if extent > 1e-3:
        c, R, t = umeyama(est_p, gt_p)
        al = (c * (R @ est_p.T)).T + t
        pos_err = float(np.sqrt(((al - gt_p) ** 2).sum(1).mean()) / extent * 100)
    else:  # tripod: orientation only
        M = sum(g @ e.T for g, e in zip(gt_R, est_R))
        U, _, Vt = np.linalg.svd(M); R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, 2] *= -1; R = U @ Vt
        pos_err = None
    rot = [rot_angle(g.T @ (R @ e)) for g, e in zip(gt_R, est_R)]
    return {"frames_solved": len(est_p), "pos_err_pct": None if pos_err is None else round(pos_err, 2),
            "rot_err_deg": round(float(np.median(rot)), 3)}


rows = []
for gt_file in sorted(f for f in os.listdir(SHOTS) if f.endswith("_gt.json")):
    shot = gt_file[:-8]
    gt = json.load(open(os.path.join(SHOTS, gt_file)))
    mp4 = movie_for(shot)
    for cfg in CONFIGS:
        backend, mode = cfg.split("_")
        bpy.ops.wm.read_factory_settings()
        clip = bpy.data.movieclips.load(mp4)
        sc = bpy.context.scene
        sc.frame_start, sc.frame_end = 1, clip.frame_duration
        cam = clip.tracking.camera
        cam.sensor_width = 36.0; cam.focal_length = FOCAL_GUESS
        t0 = time.time()
        if backend == "native":
            NAT.track(clip)
        else:
            ts = FI.best_tracks(FI.epipolar_filter(LK.track(FrameReader(mp4))), max_tracks=160)
            T.write_to_clip(ts, clip)
        t_track = time.time() - t0
        n_tracks = len(clip.tracking.objects.active.tracks)
        print(f"== {shot} {cfg}: {n_tracks} tracks in {t_track:.1f}s", flush=True)
        if mode == "plain":
            rep = S._solve(clip)
            rep["tracks_used"] = len(S._tracks_with_bundles(clip))
        else:
            rep = S.auto_solve(clip)
        row = {"shot": shot, "config": cfg, "valid": rep["valid"],
               "reproj_px": None if rep.get("error") is None else round(rep["error"], 3),
               "tracks": n_tracks, "tracks_used": rep.get("tracks_used"),
               "focal_mm": round(clip.tracking.camera.focal_length, 2), "tripod": rep.get("tripod", False),
               "track_s": round(t_track, 1), "total_s": round(time.time() - t0, 1)}
        row.update(score(clip, gt))
        print("  ", row, flush=True)
        rows.append(row)

keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
print("WROTE", OUT)
