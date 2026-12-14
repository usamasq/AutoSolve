# AutoSolve Architecture (0.3)

AutoSolve runs entirely inside Blender. It starts no other process, opens no
sockets, needs no pip installs and has no system Python dependency. The only native
library is the bundled OpenCV (Apache-2.0) wheel, which Blender installs with the
extension. The camera solve is Blender's own (libmv).

Three rules guide changes:

1. **Runs inside Blender**: no sockets, subprocesses, pip or system Python.
2. **GPL-compatible, every byte**: code, wheels and model weights.
3. **Measured, not assumed**: tracking and solving changes are checked on the
   benchmark shots before they land.

## The Core pipeline ("Auto-Track & Solve")

```
 Movie clip ──► frames.py ──► backends/lk.py ──► filters.py ──► tracks.py ──► solve.py
             (OpenCV, imbuf)  (worker thread)    (epipolar,     (write to     (focal probe,
                                                  best spread)   camera obj)   solve, prune,
                                                                               lens, tripod,
                                                                               checks)
                 ui_preview.py: modal operator, progress, ESC, snapshot/restore
```

- **`core/frames.py`**: `reader_for_clip(clip)` gives frames in the clip's own
  numbering. It handles movies and image sequences, frame offsets, sequences that
  don't start at 1, and missing files at either end. It refuses gaps in the middle
  and size mismatches. OpenCV reads most formats; Blender's `imbuf` reads EXR, DPX,
  Cineon and TGA. Float data is treated as linear and converted for display.
- **`core/backends/lk.py`**: pyramidal Lucas-Kanade on a grid of cells, replenished
  as tracks die, with a forward-backward check every frame. It runs on a worker thread
  that touches no Blender data. Another tracker only has to return the same `TrackSet`
  (`tools/native_tracker.py`, Blender's own tracker, does so for the benchmark).
- **`core/filters.py`**: an epipolar (RANSAC fundamental matrix) cut that ends tracks
  where they stop agreeing with a rigid scene. It removes points on moving objects,
  reflections and slips. A selector then keeps the best tracks spread over the frame:
  first enough that every frame has 30 (or all it has), longest first, then up to 160.
  Picking only the longest left blurry stretches, where every track is short, with
  none, and the solve lost those frames.
- **`core/tracks.py`**: writes the `TrackSet` to the camera tracking object.
- **`core/solve.py`**, `solve_steps(clip)`: a generator that yields before each of
  Blender's solves and returns the report (`auto_solve` runs it to the end).
  **Keyframes:** Blender's automatic keyframe selection is most of a solve's cost and
  grows with the clip's length. `core/keyframes.py` picks the pair from the tracks
  instead: many shared tracks, rigid (a fundamental matrix explains them), and with
  parallax (the residual a homography leaves). Blender's selection runs only if no
  pair qualifies or a solve on that pair fails. Later solves reuse the best probe's
  keyframes.
  **Markers across solves:** a solve can reallocate marker arrays, so code that mutes
  markers and later unmutes them records track names and frames, never marker
  references (writing through a stale one corrupts memory and crashes Blender).
  1. **Focal probe.** Solves at ten fixed focal lengths, 12 to 110 mm (35 mm
     equivalent), and reads the error curve. A narrow dip (the focal lengths within
     10% of the best error span at most 1.6x, with worse errors on both sides) is
     *measured*, refined from the dip. A shallow dip is settled by refining from
     either side of it: if both runs end within 10%, that's measured. A flat curve is
     *ambiguous*: the user's value is kept if it fits about as well, else the best
     guess, and the user is told to check it. Solves that blow up (10x the best) are
     ignored: they started badly. Without keyframes from `core/keyframes.py`,
     Blender selects them once, retried at other lenses if that solve blew up.
     "I know the focal length" skips the probe. (Refining from three starts, as
     before, stopped short on real footage: none of eight Pexels clips measured.)
  2. **Solve**: the probe's measured solve is used as is; otherwise a plain solve,
     falling back to the best probe if it lands in a worse minimum. Whenever a later
     re-solve lands far above the reference error, the probe's solve is repeated
     from its exact start (the solver is deterministic).
  3. **Prune** high-error tracks. Pruned tracks are muted first, so a round that adds
     error or loses frames is undone exactly.
  4. **Lens refinement** (focal only if measured, plus radial k1/k2), kept only if it
     clearly lowers the error.
  5. **Tripod fallback** if the free solve fails or has a high error.
  6. **Checks.** Solves with fewer than 8 tracks, under 80% frame coverage or over
     3 px error are reported as not valid. Over 1 px (at 1080p) or an ambiguous focal
     length gives a warning in the panel.
- **`core/snapshot.py`**: before the operator changes anything it saves the camera
  object's tracks (copy/paste), intrinsics, solver settings, selection and whether a
  solve existed. On failure, exception or ESC it puts all of it back, re-solving
  with refinement off so the intrinsics come back unchanged.
- **`core/ui_preview.py`**: the operator. It confirms before replacing tracks, builds
  the reader on the main thread, tracks on a worker thread, reports progress, and
  checks that the decoded frame count matches Blender's (which catches variable frame
  rate footage). It writes the tracks, then runs one step of `solve_steps` per timer
  tick, so Blender redraws and ESC works between solves (ESC restores the snapshot).

  `AUTOSOLVE_OT_solve_tracks` ("Solve These Tracks") runs the same steps on the tracks
  already on the clip, with no pruning, so the user's tracks are never deleted.

## After the solve

- **`operators.py`**: Create 3D Scene and Reduce Jitter.
  - Create 3D Scene: `core/floor.py` finds the ground plane among the solved points
    (RANSAC over points at least 2 degrees below the cameras, nearer points weighted
    more, inliers within 2% of their distance, normal within 35 degrees of the
    cameras' up and 10 of square to their right, cameras clearly above it)
    (unless the user selected 3 tracks), Blender's Setup Tracking Scene builds the
    camera, compositor and layers, and `core/scene.py` makes it render-ready: scale to
    a 1.6 m camera height, an example cube on tracked floor in view, a ground sized to
    the floor, a sun, Cycles and a transparent film (without it the render hides the
    footage; EEVEE can't render the shadow catcher).
    `scene.bundle_to_world` maps solve coordinates to world space.
  - Set Floor, Set Wall and adding things (`ui_place.py`): the user picks what to
    place in the panel, then a modal operator runs over the footage in the Clip
    Editor, or in a 3D Viewport through the camera. In the Clip Editor, points go
    through `core/lens.py` (the solved camera with Blender's polynomial or division
    lens distortion, so they land on the distorted footage) and then the editor's
    `view2d`, which maps 0-1 footage coordinates to the screen; a click goes back the
    same way to a 3D ray. A `gpu` draw handler shows the solved points coloured by
    error, the surface under the cursor, a label saying what a click will do and
    outlines of what was placed. One click adds the plane, cube, text, empty or shadow
    catcher there, or sets the floor or a wall (moving what was placed along with the
    camera), and ends the tool; Shift+click keeps it. No menu: one opened on the press
    picked whatever was under the cursor on release. The clip is held by name (undo
    replaces Blender's data), and opening a file ends a running tool (a load_pre
    handler), since Blender drops its event handler but not its drawing.
    `core/surface.py` (numpy only, tested headless by `tests/test_place.py`) fits the
    plane: RANSAC anchored on the point nearest the cursor, nearer points weighted
    more, an inlier band relative to depth, and points along a line rejected so an
    edge isn't taken for a surface.
  - Reduce Jitter
  (`core/smoothing.py` smooths each track over its consecutive frames, then
  `solve.resolve_current` re-solves keeping the lens).

## Testing

- `tests/` run headless with the `bpy` module (`python tests/<name>.py -- shot.mp4`):
  add-on registration and static checks (no subprocess or socket imports), frame
  reading compared with Blender's own compositor output, the non-destructive
  guarantees, ESC, and the solve checks.
- `tools/gen_shots.py` renders synthetic shots with known cameras. The set covers
  phone, drone, gimbal and cinema moves and hard cases, with lens distortion, rolling
  shutter, blur, noise and compression. `tools/bench.py` scores each pipeline:
  rotation, position, coverage, focal length, and wrong-but-unwarned solves.
- `tools/install_test.py` installs a built zip into a clean profile and checks that
  it uses its own OpenCV.
- GitHub Actions runs the tests on Windows, macOS and Linux with Blender 5.2 and 5.3.
  It also runs a 5-shot benchmark and builds the three platform packages.
