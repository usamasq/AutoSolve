"""Benchmark: run pipelines on ground-truth shots and score them against the true camera.

    python tools/bench.py -- <shots_dir> <out.csv> [config ...] [--shots name,name]

Configs:
  native_plain  Blender's tracker (detect on frame 1, track forward) + one plain solve:
                what a beginner gets from Blender's defaults
  native_auto   the same tracks + the Core solve routine (prune, lens refinement, tripod)
  core          exactly what the Auto-Track & Solve button runs (reader_for_clip,
                the tracking thread's code, write_to_clip, auto_solve)
  classic       the pre-0.3 pipeline (AUTOSOLVE_OT_run_solve), driven with timer events

Every run starts like a user would: sensor width known (36 mm), focal length a 35 mm
guess, no distortion. Shots come from tools/gen_shots.py (<name>.mp4 + <name>_gt.json).

A run is "usable" when Blender reports a valid solve, at least 80% of frames are
solved, the median camera rotation error is under 1 degree and the position error is
under 5% of the path (rotation only for tripod shots), after aligning the solve to the
truth by orientation, scale and offset. The focal length counts as right when it is
within 5%, or when AutoSolve told the user it could not measure it. The summary is
printed as a markdown table; its last row counts solves that were wrong but reported
as fine, the failure that hurts users most.
"""
import sys, os, json, time, csv, math, types, statistics
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bpy
from autosolve.core import tracks as T, solve as S
from autosolve.core.frames import reader_for_clip
from autosolve.core.backends import native as NAT
from autosolve.core.snapshot import camera_object

FOCAL_GUESS = 35.0
USABLE = dict(coverage=0.8, rot_deg=1.0, pos_pct=5.0, focal_pct=5.0)


def rot_angle(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def score(clip, gt):
    rec = camera_object(clip)[1].reconstruction
    out = {"frames_solved": 0, "coverage": 0.0}
    if not rec.is_valid:
        return out
    est_p, est_R, gt_p, gt_R = [], [], [], []
    for cam in rec.cameras:
        g = gt["frames"].get(str(cam.frame))
        if g is None:
            continue
        m = np.array([list(r) for r in cam.matrix]); g = np.array(g)
        est_p.append(m[:3, 3]); est_R.append(m[:3, :3]); gt_p.append(g[:3, 3]); gt_R.append(g[:3, :3])
    if len(est_p) < 3:
        return out
    est_p, gt_p = np.array(est_p), np.array(gt_p)
    # Align the solve to the truth by orientation, then fit scale and offset to the
    # positions. Aligning by positions alone is ill-posed when the camera travels in a
    # straight line (push, crane, drone forward): any roll about that line fits, which
    # showed up as huge rotation errors on solves that were in fact right.
    M = sum(g @ e.T for g, e in zip(gt_R, est_R))
    U, _, Vt = np.linalg.svd(M)
    Sg = np.eye(3); Sg[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ Sg @ Vt
    extent = np.linalg.norm(gt_p - gt_p.mean(0), axis=1).max()
    if extent > 0.05:
        s = (R @ (est_p - est_p.mean(0)).T).T
        d = gt_p - gt_p.mean(0)
        c = float((s * d).sum() / max((s * s).sum(), 1e-12))
        al = c * s + gt_p.mean(0)
        pos_err = float(np.sqrt(((al - gt_p) ** 2).sum(1).mean()) / extent * 100)
    else:  # (almost) no travel: score orientation only
        pos_err = None
    rot = [rot_angle(g.T @ (R @ e)) for g, e in zip(gt_R, est_R)]
    n = len(gt["frames"])
    out.update(frames_solved=len(est_p), coverage=round(len(est_p) / n, 3),
               pos_err_pct=None if pos_err is None else round(pos_err, 2),
               rot_err_deg=round(float(np.median(rot)), 3))
    return out


def fresh_clip(mp4):
    bpy.ops.wm.read_factory_settings()
    clip = bpy.data.movieclips.load(mp4)
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, clip.frame_duration
    cam = clip.tracking.camera
    cam.sensor_width = 36.0; cam.focal_length = FOCAL_GUESS; cam.k1 = cam.k2 = cam.k3 = 0.0
    return clip


def run_native(clip, mode):
    NAT.track(clip)
    if mode == "plain":
        rep = S._solve(clip)
        rep["tracks_used"] = len(S._tracks_with_bundles(clip))
        return rep
    return S.auto_solve(clip, log=lambda *a: None)


def run_core(clip):
    from autosolve.core import ui_preview as U
    state = {}
    U._track_worker(reader_for_clip(clip), state)
    if "error" in state:
        return {"valid": False, "reason": state["error"]}
    T.write_to_clip(state["result"], clip, prefix="AS", tracking_object=camera_object(clip)[1])
    return S.auto_solve(clip, log=lambda *a: None)


def run_classic(clip):
    """Drive AUTOSOLVE_OT_run_solve's modal loop with fake timer events (no event loop headless)."""
    import AutoSolveAddon as addon  # registered below under this name
    from AutoSolveAddon.autosolve import operators as OPS
    win = bpy.context.window_manager.windows[0]
    area = win.screen.areas[0]; area.type = "CLIP_EDITOR"; area.spaces.active.clip = clip
    msgs = []
    fake = types.SimpleNamespace(_timer=None, report=lambda lvl, m: msgs.append(m))
    for name in ("_finish", "_cancel", "_cleanup"):
        setattr(fake, name, (lambda f: lambda *a, **k: f(fake, *a, **k))(getattr(OPS.AUTOSOLVE_OT_run_solve, name)))
    wm = types.SimpleNamespace(event_timer_add=lambda *a, **k: None, event_timer_remove=lambda *a: None,
                               modal_handler_add=lambda *a: None)
    ctx = types.SimpleNamespace(edit_movieclip=clip, scene=bpy.context.scene, window_manager=wm,
                                window=win, area=None)
    res = OPS.AUTOSOLVE_OT_run_solve.execute(fake, ctx)
    timer = types.SimpleNamespace(type="TIMER")
    steps = 0
    while res == {"RUNNING_MODAL"} and steps < 200000:
        res = OPS.AUTOSOLVE_OT_run_solve.modal(fake, ctx, timer)
        steps += 1
    rec = camera_object(clip)[1].reconstruction
    return {"valid": bool(rec.is_valid), "error": float(rec.average_error) if rec.is_valid else None,
            "tracks_used": sum(1 for t in camera_object(clip)[1].tracks if t.has_bundle),
            "reason": "; ".join(msgs)[:200]}


def register_addon():
    """Import the repo as an add-on package so the classic operator can run (once)."""
    if "AutoSolveAddon" in sys.modules:
        return
    import importlib.util
    root = os.path.join(os.path.dirname(__file__), "..")
    spec = importlib.util.spec_from_file_location("AutoSolveAddon", os.path.join(root, "__init__.py"),
                                                  submodule_search_locations=[root])
    mod = importlib.util.module_from_spec(spec); sys.modules["AutoSolveAddon"] = mod
    spec.loader.exec_module(mod)
    mod.register()


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    only = None
    if "--shots" in args:
        i = args.index("--shots"); only = set(args[i + 1].split(",")); del args[i:i + 2]
    shots_dir, out_csv = args[0], args[1]
    configs = args[2:] or ["native_plain", "native_auto", "classic", "core"]
    rows = []
    for gt_file in sorted(f for f in os.listdir(shots_dir) if f.endswith("_gt.json")):
        shot = gt_file[:-8]
        if only and shot not in only:
            continue
        gt = json.load(open(os.path.join(shots_dir, gt_file)))
        mp4 = os.path.abspath(os.path.join(shots_dir, shot + ".mp4"))
        for cfg in configs:
            clip = fresh_clip(mp4)
            if cfg == "classic":
                register_addon()
            t0 = time.time()
            try:
                if cfg.startswith("native_"):
                    rep = run_native(clip, cfg.split("_")[1])
                elif cfg == "core":
                    rep = run_core(clip)
                elif cfg == "classic":
                    rep = run_classic(clip)
                else:
                    raise ValueError(cfg)
            except Exception as e:  # a crash is a result too
                rep = {"valid": False, "reason": f"{type(e).__name__}: {e}"[:200]}
            cam = clip.tracking.camera
            row = {"shot": shot, "config": cfg, "valid": bool(rep.get("valid")),
                   "reproj_px": None if rep.get("error") is None else round(rep["error"], 3),
                   "tracks_used": rep.get("tracks_used"),
                   "focal_mm": round(cam.focal_length, 2), "true_focal_mm": gt.get("lens", 28.0),
                   "k1": round(cam.k1, 4), "true_k1": gt.get("k1", 0.0),
                   "tripod": bool(rep.get("tripod", False)), "seconds": round(time.time() - t0, 1),
                   "focal_status": rep.get("focal", ""), "reason": rep.get("reason") or ""}
            row.update(score(clip, gt))
            row["focal_err_pct"] = round(abs(row["focal_mm"] / row["true_focal_mm"] - 1) * 100, 1)
            # The focal length is fine if it is close, or if the user was told to check it.
            row["focal_ok"] = row["focal_err_pct"] <= USABLE["focal_pct"] or row["focal_status"] == "ambiguous"
            # The Core operator warns about these (see ui_preview._finish).
            loose_px = max(1.0, clip.size[1] / 1080)
            row["warned"] = bool(row["valid"] and (row["focal_status"] == "ambiguous"
                                                    or (row["reproj_px"] or 0) > loose_px))
            row["usable"] = bool(row["valid"] and row["coverage"] >= USABLE["coverage"]
                                 and row.get("rot_err_deg") is not None and row["rot_err_deg"] <= USABLE["rot_deg"]
                                 and (row.get("pos_err_pct") is None or row["pos_err_pct"] <= USABLE["pos_pct"]))
            print(f"{shot:<18} {cfg:<13} usable={row['usable']!s:<5} rot={row.get('rot_err_deg')} "
                  f"pos%={row.get('pos_err_pct')} px={row['reproj_px']} f={row['focal_mm']}/{row['true_focal_mm']} "
                  f"{row['seconds']}s {row['reason'][:60]}", flush=True)
            rows.append(row)
    keys = ["shot", "config", "usable", "valid", "rot_err_deg", "pos_err_pct", "reproj_px", "coverage",
            "frames_solved", "tracks_used", "focal_mm", "true_focal_mm", "focal_err_pct", "focal_status", "focal_ok", "warned", "k1", "true_k1",
            "tripod", "seconds", "reason"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    print("WROTE", out_csv)
    print(summary(rows, configs))


def summary(rows, configs):
    def cell(r):
        if not r:
            return "-"
        if r["usable"]:
            tag = "" if r["focal_err_pct"] <= USABLE["focal_pct"] else (
                " f?" if r["focal_status"] == "ambiguous" else " f✗")
            return f"**{r['rot_err_deg']:.2f}°**{tag}"
        if r.get("rot_err_deg") is not None and r["valid"]:
            return f"{r['rot_err_deg']:.1f}° ({'warned' if r['warned'] else 'bad'})"
        return "failed"
    shots = sorted({r["shot"] for r in rows})
    lines = ["| Shot | " + " | ".join(configs) + " |", "| --- |" + " --- |" * len(configs)]
    for s in shots:
        by = {r["config"]: r for r in rows if r["shot"] == s}
        lines.append(f"| {s} | " + " | ".join(cell(by.get(c)) for c in configs) + " |")
    tot, silent = [], []
    for c in configs:
        rs = [r for r in rows if r["config"] == c]
        ok = [r for r in rs if r["usable"]]
        med = statistics.median([r["seconds"] for r in rs]) if rs else 0
        tot.append(f"{len(ok)}/{len(rs)} usable, {med:.0f}s median")
        # Reported as solved, but the camera or the focal length is wrong and the user wasn't warned.
        bad = [r for r in rs if r["valid"] and not r["warned"] and (not r["usable"] or not r["focal_ok"])]
        silent.append(str(len(bad)))
    lines.append("| **Total** | " + " | ".join(tot) + " |")
    lines.append("| **Wrong with no warning** | " + " | ".join(silent) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
