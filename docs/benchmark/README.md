# Benchmark baseline

Recorded 2026-12-13 on Blender 5.3.1 (bpy), CPU only, at commit ea56475, with
`tools/gen_shots.py` v2 (23 synthetic shots with ground-truth cameras) and
`tools/bench.py`. Every config starts the way a user would: 36 mm sensor width, a
35 mm focal guess, k1 = 0.

The configs:
- **native_plain**: Blender's tracker, one solve.
- **native_auto**: Blender's tracker plus the Core solve routine.
- **classic**: the 0.2 pipeline. It was removed after this run; its numbers are kept
  for comparison.
- **core**: Auto-Track & Solve.

**How a run is scored:**
- **Usable**: a valid solve covering at least 80% of frames, with a median rotation
  error of 1° or less and a position error of 5% or less. The solve is aligned to the
  truth by orientation, then scale and offset.
- **Cells** show the median rotation error.
- **f?**: AutoSolve said it couldn't measure the focal length and asked the user to
  check it.
- **f✗**: the focal length is more than 5% off and nobody was told.
- **(warned)**: the user got a warning: high error, or a focal length to check.
- **Wrong with no warning**: solves reported as fine whose camera or focal length is
  wrong. This is the failure that hurts users most.

Reproduce:

    python tools/gen_shots.py -- shots_v2
    python tools/bench.py -- shots_v2 docs/benchmark/baseline.csv native_plain native_auto core

Raw numbers per shot and config are in `baseline.csv`.

| Shot | native_plain | native_auto | classic | core |
| --- | --- | --- | --- | --- |
| cine_dolly_50mm | 5.5° (warned) | failed | 5.7° (warned) | **0.12°** |
| cine_slide_85mm | failed | failed | 22.1° (warned) | failed |
| clean_blur | 7.7° (warned) | failed | 44.0° (warned) | **0.29°** |
| clean_dolly | 4.8° (warned) | failed | 67.9° (warned) | **0.34°** |
| clean_handheld | 3.3° (warned) | failed | 1.0° (bad) | **0.04°** |
| clean_lowtex | failed | failed | failed | **0.29°** |
| clean_orbit | 16.8° (warned) | failed | 10.3° (warned) | **0.21°** |
| clean_tripod | 2.2° (warned) | **0.09°** | 1.9° (bad) | **0.05°** |
| drone_forward | 0.6° (bad) | failed | 5.7° (warned) | 0.9° (warned) |
| drone_orbit | 24.5° (warned) | failed | 26.7° (warned) | **0.27°** |
| gimbal_crane | 9.1° (warned) | failed | 7.5° (warned) | **0.14°** |
| gimbal_push | 3.9° (warned) | failed | **0.56°** f✗ | **0.08°** f? |
| hard_lowtex | failed | failed | 1.7° (warned) | **0.25°** f? |
| hard_movers | 6.8° (warned) | failed | 14.7° (warned) | 2.4° (warned) |
| hard_nodal_pan | **0.08°** | **0.08°** | **0.05°** | **0.06°** |
| hard_short | 12.9° (warned) | failed | failed | **0.04°** |
| hard_tiny_move | **0.01°** | 0.0° (warned) | 0.2° (bad) | **0.01°** |
| hard_whip_blur | 6.2° (warned) | failed | 13.5° (warned) | **0.06°** |
| phone_handheld | 2.5° (warned) | failed | **0.29°** f✗ | **0.04°** |
| phone_lowlight | 0.8° (bad) | failed | 19.2° (warned) | **0.19°** f✗ |
| phone_pan | 2.6° (bad) | **0.39°** f✗ | 3.3° (bad) | **0.03°** |
| phone_people | 11.9° (warned) | failed | 3.7° (warned) | **0.07°** |
| phone_walk | 3.5° (warned) | failed | **0.35°** f✗ | **0.05°** |
| **Total** | 2/23 usable, 1s median | 3/23 usable, 3s median | 4/23 usable, 4s median | 20/23 usable, 27s median |
| **Wrong with no warning** | 3 | 1 | 8 | 1 |

## Core's misses

- `cine_slide_85mm`: an 85 mm lens on a slow slide. The focal length can't be
  measured, and only 78% of frames solve, so the result is refused.
- `drone_forward`: forward flight can't measure the focal length. The user is warned,
  but at the assumed 35 mm (true: 20 mm) the path is 11% off.
- `hard_movers`: eight moving objects. Warned at 2.8 px; rotation is 2.4° off.
- `phone_lowlight`: usable camera, but the focal length is measured as 30.4 mm where
  the true value is 26 mm. The lens has barrel distortion (k1 = −0.05), which trades
  off against focal length. This is the one wrong solve with no warning.

## Speed (2026-12-14)

The keyframe change (each lens-probe start selects keyframes, later solves reuse
them) keeps the same result as the table above, 20/23 usable, with 1 wrong solve with
no warning (phone_lowlight), and halves the time: core's median went from 27 s to 13 s.

On `long_walk`, a 240-frame (10 s) shot that `gen_shots.py` renders only when named,
that solve took 84 s, against 1.7 s for tracking. Each lens-probe solve took 22-24 s
there, because Blender's keyframe selection grows with the frame count.

AutoSolve now chooses the keyframes itself from the tracks' parallax
(`core/keyframes.py`, milliseconds), and uses Blender's selection only as a fallback.
With that:
- the benchmark gives 21/23 usable with a 7 s median;
- `long_walk` takes 28 s (27 s on the later ladder, which also solves on every
  k-th frame of a long clip; `long_orbit`, `long_drone` and `long_dolly_50mm`, also
  rendered only when named, take 15-21 s);
- the longest single step on `clean_dolly` is 1.8 s.

Wrong with no warning goes to 2: `phone_lowlight` as before, and `drone_forward`,
which became usable (0.11° rotation error) with its focal length 8% off.

## Real footage (2026-12-14)

Eight clips from Pexels (`tools/fetch_pexels.py`), checked with `tools/real_check.py`,
which draws the floor grid and the example cube over four frames: on a good solve they
stay put. No ground truth, so this is judged by eye.

| Clip | Frames | First run | Now | Solve time |
|---|---|---|---|---|
| 7347885 interior, tiled floor | 399 | 0.25 px, focal ambiguous | 0.19 px, 26 mm measured, sticks | 30 s |
| 38834555 walk down a paved path | 183 | 0.12 px, ambiguous; floor on the hedge | 0.09 px, 29 mm measured, floor on the path | 48 s |
| 27684883 park road, wide lens | 342 | 0.84 px, ambiguous | the same (honestly ambiguous: a flat curve) | 14 s |
| 31303944 drone over houses | 379 | 0.36-0.75 px, ambiguous, 118-229 s; floor in the clouds | 0.21 px, 32 mm measured; floor level on the town, grid in view | 22 s |
| 37396050 handheld, camera in hand in front | 152 | 0.15 px, ambiguous | 0.14 px, 27 mm measured; floor unclear | 29 s |
| 40273770 park stroll, portrait | 216 | refused: 5.7 px | 0.13 px, 95 mm measured, sticks | 26 s |
| 4101528 shaky street, 4 s | 100 | refused: 65% of frames | all 100 frames, 2.0 px, rated Bad (3 runs in 4; the 4th refused at 11.6 px); people fill the frame | 41-51 s |
| 5921059 dash cam, hyperlapse | 338 | refused: 20 px | refused or rated Bad (2.7-14 px): a stabilised hyperlapse, each frame warped, the camera moving inside the car; no fixed lens fits it | 18-85 s |

Solve time excludes tracking (2-4 s). It was 25-95 s on the clips above before the
last two fixes below.

Found and fixed: the floor (tree tops, clouds, a building front) and the focal
length (never measured: the search stopped short), frames lost where every track is
short (the selector kept only the longest), the drone's slow solve (the keyframe pick
looked at the median point's parallax, which on an aerial is the flat distant ground)
and its floor origin at the horizon. The focal ladder now solves on every k-th frame
of a long clip (about 100 frames): on four 200-240 frame synthetic shots it gives
the same focal lengths and errors 22-37% faster, and real clips solve about twice as
fast.

Repeatability: three runs each of four clips gave the same error to 0.001 px and focal
lengths within 2%. Unstable shots vary (libmv runs Ceres on every core, so the order of
sums changes; it can't be pinned from Python): the dash cam, which isn't a fixed-lens
camera at all, and the shaky street. Every run of those was refused or rated Bad.

Known limits, focal length 8-10% off with no warning while the camera path is right:
- drone_forward (synthetic) measures 21.6 mm against 20. Both refines agree on it;
  the gap is lens distortion the solve doesn't fit (k1 -0.02). Camera path: 0.1
  degrees, 1.4%.
- long_dolly_50mm (200 frames, sideways) measures 44.9 mm against 50 (the 60-frame
  version: 49.6). On a long lens moving sideways focal length and depth trade off;
  measuring again after pruning found a clean dip at 45.9, so the error minimum
  really is there for these tracks. Camera path: 0.4 degrees, 0.3%.

## History

The first baseline (commit 5718b68) aligned solves to the truth by camera position
only. That is ill-posed when the camera travels in a straight line, and it made
correct solves of push, crane and forward-flight shots look 30–136° wrong. The scorer
now aligns by orientation, so the two baselines can't be compared directly. Since
then, Core gained the focal probe, reversible pruning and guarded re-solves.

Core's median time rose from 12 s to 27 s per shot, mostly from the focal probe.
