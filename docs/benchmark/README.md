# Benchmark

Synthetic shots rendered in Blender (Cycles) with a known camera path, so every
solve can be scored against the true camera. Regenerate and rerun with the
PyPI `bpy` package (5.2 or 5.3):

    python tools/gen_shots.py -- <shots_dir>
    python tools/bench.py -- <shots_dir> <out.csv>

Columns: `reproj_px` = Blender's solve error; `pos_err_pct` = camera position
error after aligning to the true path, as % of the path's extent; `rot_err_deg`
= median camera orientation error; `focal_mm` = solved focal (true value 28,
every run starts from a 35 mm guess).

Configs: `native_*` = Blender's tracker (detect on frame 1, track forward;
headless Blender can't run its backward pass); `lk_auto` = autosolve/core
dense tracking + rigid-scene filter + automated solve.

## 2026-12-13 results (synthetic_2026-12-13.csv)

| Shot | native, plain solve | native + auto solve | core (lk_auto) |
| --- | --- | --- | --- |
| blur | 67.2 deg | 25.9 deg | 1.35 deg |
| dolly | 6.7 deg | 2.1 deg | 0.67 deg |
| handheld | 9.2 deg | 0.66 deg | 0.44 deg |
| lowtex | failed | failed | 1.58 deg |
| orbit | failed (3 tracks) | failed | 0.45 deg |
| tripod | 3.0 deg | 0.20 deg | 0.08 deg |

Limits: clean CG frames (no sensor noise, rolling shutter or real lens
distortion), 960x540, 48-72 frames. Real footage will score worse; add real
clips before trusting these numbers.
