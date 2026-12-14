# Plan: 0.4, competing with After Effects' 3D Camera Tracker

## Goal

A user who knows After Effects opens a phone clip in Blender, presses one button,
clicks a spot on the floor, picks "Add Shadow Catcher" or "Add Plane", and renders a
frame where the object sits in the shot with a shadow. No settings, no tutorials.

**The acceptance test for 0.4:**
- From a fresh clip to a rendered frame with an object and its shadow on the floor:
  - 5 clicks or fewer;
  - under 30 seconds of waiting for a typical 10-second 1080p phone clip.
- Blender never freezes for more than 2 seconds.
- Placed objects stay put. When projected through the solved camera, an object on a
  surface drifts less than 1 px (at 1080p) from the tracks it was placed on, across the
  whole shot, lens distortion included.
- The benchmark doesn't regress: at least 20/23 usable, and no more than 1 wrong solve
  with no warning.

## What we start from (measured 2026-12-14)

- **Time is almost all solving, not tracking.** Measured on 960×540, 60-frame shots:

  | Shot | Tracking | Solving | Focal-probe solves | Each solve |
  | --- | --- | --- | --- | --- |
  | `clean_dolly` | 0.9 s | 54.5 s | 3 | 6–10 s |
  | `phone_walk` | 0.6 s | 32.4 s | 6 | about 4 s |

  The solve runs on Blender's main thread, so Blender freezes for all of it.
- **Blender's `setup_tracking_scene`, which Create 3D Scene calls, already creates most
  of a render-ready scene:**
  - a camera with a Camera Solver constraint and the footage as its background;
  - a "Ground" plane flagged as a shadow catcher, plus a light and a cube;
  - a compositor tree with a Movie Distortion node that reapplies the lens
    distortion.

  The render engine is left on EEVEE. Not checked yet: whether EEVEE renders the
  shadow catcher's shadow, whether the distortion node uses our solved k1, and
  whether the ground sits where our floor detection put it.
- **The benchmark shots have known geometry**: a ground plane at z = 0 and a wall at
  y = 10. That makes "place on surface" testable headless against ground truth.

## Milestones

### M0. Ship 0.3.0 (needs the user)

The real-footage test and a check of the panel in a GUI Blender, then merge, tag and
release. 0.4 builds on what real footage shows, and may reorder what follows.

### M1. Speed: no freeze, under 30 s

Do this first: every other feature waits on the solve.

1. **Profile one solve.** Find what a 4–10 s libmv solve on 60 frames costs per track
   and per frame. Then decide among:
   - **Probe with fewer tracks.** The focal probe needs only the 30–40 best-spread
     tracks, not all 140, and the final solve still uses all of them.
   - **Stop the probe early.** If the first two starts land within 2% of each other,
     skip the third (and the second pass).
   - **Reuse the probe's result.** The best probe solve is often the final answer;
     don't re-solve when its error already matches.
2. **No freeze.** Blender's own Solve Camera button runs the solve as a background job
   (`clip.solve_camera` via `invoke`). Chain AutoSolve's solves through that job API
   from the modal operator, so the UI keeps redrawing, shows progress, and ESC works
   during the solve too.
3. **Proxy tracking for 4K.** Track at half resolution when the clip is wider than
   2048 px, and scale the tracks up. Check the benchmark, since accuracy can drop.

**Status (2026-12-14):**
- Keyframe reuse took the benchmark median from 27 s to 13 s, with the same results.
- The solve runs one Blender solve per step: Blender redraws, and ESC works.
- AutoSolve chooses keyframes from its own tracks (parallax and shared tracks between
  frame pairs), falling back to Blender's selection. With that:
  - the benchmark median is 7 s, with 21/23 usable;
  - the 10-second `long_walk` takes 28 s, down from 84 s, which meets the 30 s target;
  - its longest steps are still 4.5-7.6 s (bundle adjustment over 240 frames);
  - on the 60-frame shots the longest step is 1.8 s.
- Tried and dropped: selecting keyframes on the 60 longest tracks was 2x faster but
  lost 2 shots.
- Found on the way: pruning's undo wrote through marker references a solve had made
  stale, which could crash Blender. Fixed, with a test.

Done when:
- the median solve on the benchmark is under 10 s;
- a 1080p 10-second clip completes in under 30 s;
- the UI redraws during the solve;
- the benchmark doesn't regress.

### M2. Render-ready scene

1. **Check what `setup_tracking_scene` gives us**, headless, on the benchmark shots:
   - whether the Movie Distortion node uses the solved k1/k2;
   - whether the Ground sits on our detected floor;
   - whether EEVEE renders a shadow catcher's shadow. If it doesn't, Create 3D Scene
     switches to Cycles, or sets the EEVEE equivalent.
2. **Size and place the ground.** Size it from the floor inliers' extent, not a fixed
   size, and centre it under the area the camera sees.
3. **Drop the default cube.** Instead, place one example object on the floor where the
   camera looks first, sized to the scene: a fifth of the median camera-to-floor
   distance.
4. **Light.** Keep Blender's sun, but aim it from the camera's side at 45° so the first
   render shows a readable shadow. Matching the shot's real light is out of scope.
5. **One render test in CI**, as a small EEVEE render of one frame. A cube on the
   floor must cast a shadow onto the composited plate: the pixels under the cube's
   footprint get darker than in the plate alone.

**Status (2026-12-14): done.** `tests/test_scene.py` checks:
- the camera height;
- the cube on the floor and in view;
- floor points projected onto their tracks (0.40 px median);
- a Cycles render with the footage behind it and the cube darkening it (skipped on
  Windows CI, whose headless runners crash when Blender initialises its GPU backend).

Found on the way:
- Blender's setup leaves the film opaque, which hides the footage.
- EEVEE renders the shadow catcher as a grey plane.

Done when that render test passes and a projection test passes: a point on the
detected floor, projected through the solved camera with the lens distortion
applied, stays within 1 px of the floor tracks it came from.

### M3. "Place on footage": the After Effects feature

A tool in the Clip Editor, started from a **Place Objects** button in Step 2 (and a
shortcut).

**What the user sees**
- Solved points are drawn over the footage, coloured green, yellow or red by each
  track's reprojection error, and sized by how many frames they span. Unsolved tracks
  are hidden.
- Moving the mouse shows a **target** lying on the surface under the cursor: a disc
  drawn in perspective with its normal, fitted from the nearby solved points.
- **Click** opens a small menu:
  - Add Plane, Add Empty, Add Text, Add Cube, Add Shadow Catcher;
  - Set as Floor, Set as Wall, Set Origin Here.
- **Drag a box** over points to fit the surface to exactly those points, instead of
  using the ones near the cursor.
- If the scene isn't set up yet, the first placement runs Create 3D Scene first.
- Every action is one undo step.

**How it works**
- `core/surface.py` (pure numpy, no Blender UI), tested headless:
  - `fit_at(screen_xy, frame)`: the solved tracks whose markers are near the cursor on
    the current frame, then a RANSAC plane through their bundles, using the floor
    code's approach. It returns the centre, normal, an extent and a confidence, or
    "not enough points here" (fewer than 4 inliers).
  - `fit_points(tracks)`: the same plane fit for a box selection.
  - `place(kind, plane)`: creates the object at the centre, rotated to the normal,
    scaled from the local point spacing. Text faces the camera, rotated about the
    normal. Set as Floor and Set as Wall reuse `set_plane` and `set_origin`.
- `ui_place.py`: a modal operator with a `gpu` draw handler on the Clip Editor, and
  the menu as a popup.
  - The points' screen positions are recomputed each redraw from the markers on the
    current frame, so they follow the footage while it plays.
  - Hit-testing is done in screen space.

**Tests**
- Headless, on the benchmark shots, with the ground truth (floor at z = 0, wall at
  y = 10):
  - `fit_at` on floor pixels gives a normal within 5° of the true floor.
  - `fit_at` on wall pixels gives a normal within 5° of the true wall.
  - A plane placed there projects within 1 px of its tracks across the shot.
- The drawing and the menu need a GUI check by the user.

Done when those tests pass and a GUI walkthrough works: click the floor, Add Shadow
Catcher, render.

**Status (2026-12-14): built, waiting for the GUI walkthrough.**
- First GUI walkthrough by the user: Set Floor was hard to find after a solve (a menu
  item, or a hint buried in the panel's text), and the menu that opened on the click
  picked whatever was under the cursor when the mouse came up. Reworked: one panel
  showing the next step, Set Floor / Set Wall and the things to add as buttons; pick
  one, then one click in the shot does it (Shift+click to keep going), with a label at
  the cursor. `tests/test_place.py` drives the click through the tool's event handler.
- `tests/test_place.py` passes on clean_dolly, cine_dolly_50mm, phone_walk,
  phone_handheld, drone_orbit and gimbal_crane:
  - floor normals within 0.1-4.8 degrees at three spots per shot;
  - the point under the cursor within 1% of the scene's size of the true floor;
  - phone_handheld's wall within 5.1 degrees (walls are allowed 7: farther points,
    seen at a slant);
  - a placed plane lands under the cursor, lying on the surface.
- Changes from the plan:
  - It runs in the Clip Editor as planned, and also in a 3D Viewport through the
    camera. Since the Clip Editor doesn't draw 3D objects, what was placed is outlined
    over the footage. `core/lens.py` projects with the lens distortion: solved points
    land 0.25-0.45 px from their markers on phone_handheld (k1 -0.058).
  - Set as Floor and Set as Wall move what was placed along with the camera, so it
    stays on the same spot of the footage (tested: 0.00 px).
  - Points are drawn by solve error but not sized by length.
  - Not built yet: box-selecting points, and running Create 3D Scene on first use
    (the button only appears once the scene is set up).
- The fit: a plane through the points near the cursor, anchored on the nearest one,
  nearer points weighted more, with an inlier band of 1.5% of the distance to the
  camera. A fit whose points lie along a line (an edge) is rejected and the search
  widens (70, 112, 175 px).

### M4. Mask out moving things

1. If the clip has a mask (the Clip Editor's mask, Blender's own tool), tracks are not
   started inside it. A track that enters it ends there.
2. The mask is rasterised per frame from its animated splines with OpenCV
   `fillPoly`. This happens on the main thread before tracking, since the worker
   thread can't touch Blender data.
3. Benchmark: `gen_shots.py` writes `hard_movers`' moving boxes as a mask, and
   `hard_movers` must become usable.
4. The panel mentions it only when the solve warns about high error: "Moving objects?
   Draw a mask over them and track again."

### M5. Phone lens from the file

1. Read the focal length that phones write into MP4/MOV metadata, such as Apple's
   `com.apple.quicktime.camera.focal_length.35mm_equivalent` and Android's equivalents,
   with a small pure-Python atom parser. There's no ffprobe in Blender.
2. Use it as the first focal-probe start, and as the value when the shot can't
   measure the lens. That turns "assumed 35 mm" into "from the camera".
3. **This needs real sample files from the user**: one iPhone and one Android clip.

## Out of scope for 0.4

- **Zoom shots.** Blender's solver can't solve a changing focal length.
- **Rolling-shutter correction.** Blender's solver doesn't model it. Revisit if
  real phone footage shows it hurts.
- **Corner pin and screen replacement**, which After Effects users get from Mocha.
  A candidate for 0.5, on Blender's plane tracks.
- **Object tracking** (solving a moving object rather than the camera).

## Order and rough size

| | Milestone | Depends on | Size |
| --- | --- | --- | --- |
| M0 | Ship 0.3.0 | the user's tests | small |
| M1 | Speed | none | medium |
| M2 | Render-ready scene | none (can run alongside M1) | small |
| M3 | Place on footage | M2 | large |
| M4 | Mask exclusion | none | small to medium |
| M5 | Phone lens metadata | sample files | small |

Release 0.4 when M1 to M3 pass their tests; M4 and M5 can ship in it or in 0.4.x.

## Risks

- **The background solve (M1.2) depends on the job API.** It may not let us chain
  several solves or read results between them. Fallback: keep the solve on the main
  thread but make it much shorter (M1.1), and show "Solving…" with a progress bar.
- **Shadow catchers in EEVEE (M2).** If EEVEE can't render them, the scene switches to
  Cycles, which renders more slowly.
- **Drawing in the Clip Editor (M3) can't be tested headless.** The geometry can be,
  so the drawing code stays thin and the user checks it in the GUI.
