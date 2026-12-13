# Benchmark baseline (v2 shots)

Recorded 2026-12-13 on Blender 5.3.1 (bpy), CPU only, with `tools/gen_shots.py` v2 (23 synthetic shots with ground-truth cameras) and `tools/bench.py`.
Every config starts from a 35 mm focal guess with k1 = 0.

A shot is **usable** when the solve is valid, covers at least 80% of frames, has a median rotation error of 1° or less, and has a position error of 5% or less after similarity alignment.
Cells show the median rotation error.

Reproduce:

    python tools/gen_shots.py -- shots_v2
    python tools/bench.py -- shots_v2 docs/benchmark/baseline_v2.csv native_plain native_auto classic core

Raw numbers per shot and config are in `baseline_v2.csv`: rotation, position, focal, k1, reprojection error, time.

| Shot | native_plain | native_auto | classic | core |
| --- | --- | --- | --- | --- |
| cine_dolly_50mm | 162.8° (bad) | 162.8° (bad) | 5.0° (bad) | **0.67°** |
| cine_slide_85mm | failed | failed | failed | 89.1° (bad) |
| clean_blur | 133.5° (bad) | 135.6° (bad) | 144.4° (bad) | **0.78°** |
| clean_dolly | 144.5° (bad) | failed | 6.6° (bad) | **0.39°** |
| clean_handheld | 49.1° (bad) | 49.1° (bad) | 86.9° (bad) | **0.64°** |
| clean_lowtex | failed | failed | failed | 1.2° (bad) |
| clean_orbit | 162.6° (bad) | failed | 157.0° (bad) | **0.43°** |
| clean_tripod | 2.2° (bad) | 2.0° (bad) | 1.8° (bad) | **0.05°** |
| drone_forward | 125.6° (bad) | failed | 146.3° (bad) | 32.1° (bad) |
| drone_orbit | 103.4° (bad) | failed | 32.6° (bad) | **0.60°** |
| gimbal_crane | 159.3° (bad) | 134.8° (bad) | 109.8° (bad) | 126.2° (bad) |
| gimbal_push | 171.9° (bad) | 87.3° (bad) | 25.2° (bad) | 4.5° (bad) |
| hard_lowtex | failed | failed | 12.7° (bad) | 157.5° (bad) |
| hard_movers | 152.8° (bad) | 88.4° (bad) | failed | 3.0° (bad) |
| hard_nodal_pan | **0.08°** | **0.09°** | **0.05°** | **0.05°** |
| hard_short | 42.3° (bad) | failed | failed | **0.14°** |
| hard_tiny_move | 12.8° (bad) | 7.6° (bad) | 168.1° (bad) | 136.1° (bad) |
| hard_whip_blur | 34.9° (bad) | 85.3° (bad) | failed | **0.23°** |
| phone_handheld | 84.5° (bad) | 84.5° (bad) | 2.1° (bad) | **0.40°** |
| phone_lowlight | 55.4° (bad) | failed | 173.7° (bad) | 85.4° (bad) |
| phone_pan | 2.6° (bad) | **0.41°** | 3.3° (bad) | **0.12°** |
| phone_people | 61.8° (bad) | failed | 94.6° (bad) | **0.87°** |
| phone_walk | 62.2° (bad) | 62.2° (bad) | 2.8° (bad) | 1.6° (bad) |
| **Total** | 1/23 usable, 1s median | 2/23 usable, 1s median | 1/23 usable, 3s median | 13/23 usable, 12s median |

## What the baseline says

- Core gets 13 of 23 shots usable. The other three configs get 1 or 2 each.
- **Silent wrong solves are the biggest problem.** All 10 of Core's failures report a *valid* solve. Several have a low reprojection error but are badly wrong: `gimbal_crane` (0.33 px, 126°), `hard_tiny_move` (0.13 px, 136°) and `gimbal_push` (0.26 px, 4.5°). The user would get no warning.
- **Focal is never refined on most failures.** It stays at the 35 mm guess on `cine_slide_85mm`, `gimbal_push`, `hard_lowtex`, `hard_movers` and `phone_lowlight`.
- **k1 overfits on undistorted plates.** `clean_lowtex` gets k1 0.105 where the true value is 0.
- **Hard categories.** Forward motion (`drone_forward`, `gimbal_push`), a long lens (`cine_slide_85mm`), very small parallax (`hard_tiny_move`), low light and low texture.
