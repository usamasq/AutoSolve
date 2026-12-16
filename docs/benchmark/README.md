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

## Masks (2026-12-15)

Mask Moving Things keeps the tracker out of masked areas: no track starts there, and
one that goes in ends (`core/masks.py`, `backends/lk.py`; each shape grown by 10
tracking pixels). Measured with `tools/shot_masks.py`, which boxes each moving object
from the true camera, on every frame or keyed every 6 frames as a user might:

| Shot | No mask | Mask, every frame | Mask, every 6 frames | Each boxed once, followed |
|---|---|---|---|---|
| hard_movers | 3.07° (warned), 12 mm (57% off) | 0.23°, 27.0 mm (3.6%) | 0.47°, 30.1 mm (7.5%) | **0.09°**, 28.1 mm (0.4%) |
| phone_people | 0.05°, 24.1 mm (0.3%) | 0.11°, 26.6 mm (10.9%) | 0.06°, 25.1 mm (4.6%) | 0.05°, 24.7 mm (2.8%) |

Followed (`core/mask_follow.py`, `AUTOSOLVE_USE_MASKS=follow`): each mover boxed on the
middle of the frames it is in view, then carried frame by frame both ways by the points
inside the box that move unlike the background (a homography from the points outside),
with its move and change of size only (allowing rotation, the boxes ended up tilted on
real people). Hidden behind something, it keeps its last motion for up to 10 frames;
with nothing inside moving on its own, it moves with the scene. On a test clip with a
known square it stays within 0.5 px and ends the frame the square leaves the picture.
It does better than the exact every-frame boxes: those cover every mover on every
frame, hidden ones included, and take more still background with them.

**Update (after the audit fixes, same day):** hard_movers turned out to be unstable
under masking. Small changes to the masks (following each shape's background on its
own, a margin of 8 to 12 px instead of 10) move it between 0.25 and 0.83 degrees and
the lens between 0.1% and 25% off, mostly with a warning; the 0.09 above was a good
draw. The exact every-frame boxes now give 0.82 degrees, 25% off (warned). Followed
masks cover the movers as well as before (median 99% of each mover's true box on the
frames it is in view, all movers followed together), so read the hard_movers row as
"3.1 degrees to about 0.3-0.8". phone_people stays at 0.04-0.05 degrees.

How well the masks cover what they follow, measured against the true boxes:
movers that pass fully behind another mover lose their mask there (it ends up on the
mover in front, which is masked anyway), and a mover leaving the picture can lose its
mask a few frames early when its last motion is extrapolated (hard_movers mover 2: its
last 13 frames, while 10-30% of it is still in view).

phone_people already solved well: its four movers are small and the epipolar filter
drops their tracks. Masking them also drops the still tracks right around them, and
the focal length gets worse. Mask when a warning says so, not by default.

The every-frame mask first failed on hard_movers: Blender started from a keyframe pair
that placed 1 track, with an error near zero, and that won the lens search (the same
start gave the unmasked run its 12 mm). A solve that places fewer than 8 tracks now
counts as failed. The full benchmark is unchanged by it (21/23 usable, 1 wrong with no
warning, every shot within 0.02 degrees).

On the shaky street clip (Pexels 4101528) a rough hand mask, boxes keyed every 9
frames, brought the error from 2.0 px to 0.70 px on three runs out of three, but only
62% of the frames could be solved: on frames 9-36 people cover almost the whole
picture, and once they are masked too little is left. Refused, correctly. With the six
people each boxed once and followed (the boxes stay on them, checked frame by frame)
it is the same story: 0.55 px, 26% of the frames.

## 4K (2026-12-15)

Footage over 1920 px is now tracked on frames scaled to 1920 px (`TRACK_MAX_SIDE` in
`core/coords.py`). The pixel limits for cutting tracks (epipolar 1 px) and picking
keyframes (fit 1-2 px, parallax 1 px) are scaled with it, so they stay in tracking
pixels: without that, 4K tracks with twice the clip-pixel noise lost more than twice
as many points (`tests/test_core.py`).

Four shots rendered at 3840x2160 (`AUTOSOLVE_SHOT_SIZE`; about an hour a shot here),
each tracked three ways (`AUTOSOLVE_MAX_SIDE`): rotation error / focal error / total
seconds.

| Shot | Full 4K (0.3.0) | 1920, limits unscaled | 1920, scaled (now) |
|---|---|---|---|
| clean_dolly | 0.12° / 1.0% / 10.8 s | 0.09° / 0.5% / 8.5 s | 0.05° / 0.0% / 8.3 s |
| clean_orbit | 0.14° / 0.6% / 12.1 s | 0.16° / 2.0% / 8.3 s | 0.00° / 0.4% / 9.2 s |
| phone_walk | 0.04° / 1.5% / 9.3 s | 0.03° / 5.0% / 5.0 s | 0.03° / 0.7% / 4.6 s |
| drone_forward | 0.06° / 2.5% / 13.1 s | 0.10° / 6.2% / 7.7 s | 0.08° / 5.7% / 8.7 s |

Error in pixels is reported in 4K pixels, about twice the HD figure for the same
fit; the rating and the warnings already judge it at 1080p.

drone_forward reads 21.2 mm against 20: the known limit above (21.6 mm at 960 px),
which full-size tracking avoids at 4K. No warning, camera path right.

Real 4K clips from Pexels, tracking seconds / solve:

| Clip | Full 4K | 1920, scaled (now) |
|---|---|---|
| 7347885 interior | 24.5 s / 0.33 px, 26.6 mm | 9.9 s / 0.32 px, 25.9 mm |
| 38834555 path | 10.2 s / 19.4 mm, ambiguous | 5.5 s / 0.18 px, 29.6 mm measured |
| 27684883 park road | 24.5 s / 0.49 px, 18.2 mm | 12.8 s / 1.29 px (0.65 at 1080p), 18.4 mm |
| 5921059 dash cam | 37.4 s / refused | 11.6 s / refused |

The 1080p files of the same clips measure 26.1, 31.4 and 19.0 mm. With the limits
unscaled the park road read 27-28 mm on three runs; scaling them brought it back to
18.4. Solve time is not tracking time and varies with the tracks (25-112 s here).

## Plane tracking (2026-12-16)

`core/plane.py` follows the corners of a flat surface from the frame they're placed on,
both ways. Each frame it tries three guesses (points followed from the last frame, no
motion, constant motion), refines each against the surface as it looked on the first
frame (so it doesn't drift), and keeps the one most points agree with. Measured with
`tools/shot_planes.py` (a still box face nothing passes in front of, seen on the most
frames; shots with lens distortion skipped) and `tools/plane_bench.py`, corners placed
exactly on the middle frame of the face's run:

| Shot | Frames followed | Corner error median | 95% | worst |
|---|---|---|---|---|
| clean_blur | 48/48 | 0.12 px | 0.24 px | 0.50 px |
| clean_dolly | 60/60 | 0.07 px | 0.12 px | 0.16 px |
| clean_handheld | 60/60 | 0.13 px | 0.22 px | 0.25 px |
| clean_lowtex | 60/60 | 1.00 px | 2.56 px | 3.83 px |
| clean_orbit | 72/72 | 0.50 px | 1.28 px | 2.18 px |
| clean_tripod | 60/60 | 0.08 px | 0.15 px | 0.22 px |
| gimbal_crane | 60/60 | 0.14 px | 0.25 px | 0.28 px |
| gimbal_push | 7/60 | 1.91 px | 9.29 px | 9.71 px |
| hard_lowtex | 32/36 | 1.69 px | 3.67 px | 5.41 px |
| hard_movers | 30/30 | 0.59 px | 1.37 px | 1.48 px |
| hard_nodal_pan | 58/58 | 0.38 px | 0.69 px | 0.78 px |
| hard_short | 10/11 | 0.83 px | 2.53 px | 3.06 px |
| hard_tiny_move | 60/60 | 0.09 px | 0.19 px | 0.23 px |
| hard_whip_blur | 48/48 | 0.78 px | 1.44 px | 1.54 px |

About 1-2 s for 80 frames at 960x540. The gimbal_push face is narrow with stripes
in one direction: points slide along the stripes (the aperture problem), too few agree,
and it is reported lost. Loosening the checks made it follow wrongly (9-22 px off), so
losing it is the better answer. In the test with a bar passing in front of a textured
card, all 60 frames were followed within 0.03 px. Corners placed 3 px off on the first
frame give up to about 6 px off elsewhere: the tracking is as exact as the corners.

## History

The first baseline (commit 5718b68) aligned solves to the truth by camera position
only. That is ill-posed when the camera travels in a straight line, and it made
correct solves of push, crane and forward-flight shots look 30–136° wrong. The scorer
now aligns by orientation, so the two baselines can't be compared directly. Since
then, Core gained the focal probe, reversible pruning and guarded re-solves.

Core's median time rose from 12 s to 27 s per shot, mostly from the focal probe.
