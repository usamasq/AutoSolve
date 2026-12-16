# Changelog

## Unreleased

### New
- **Plane Track.** Follows a flat surface (a phone screen, a sign, a wall, a poster) so
  you can pin an image or video on it. Click **Add Plane**, drag its 4 corners onto the
  surface's corners on any frame, and click **Track Plane**: AutoSolve follows it through
  the shot, forwards and backwards, even when something passes in front, and writes a
  normal Blender plane track (use it with the Plane Track Deform node). If it loses the
  surface it says where, and tracking again from a frame there keeps what was done. On
  13 of 14 benchmark shots it followed the surface on all or nearly all frames, with the
  corners within 0.1-1.7 px (median); a face with stripes in one direction only was lost
  after 7 frames (docs/benchmark).
- **Mask Moving Things.** Draw around people, cars and anything else that moves, once,
  on any frame where it's in view, with Blender's mask tools (a square, a circle or an
  outline). Each shape remembers the frame it was drawn or last moved on, and AutoSolve
  follows it from there through the shot, forwards and backwards, until the thing
  leaves the picture; tracking leaves those areas alone. Keys (I) pin it where needed.
  Each clip keeps its own mask. On the benchmark shot with eight moving boxes,
  each boxed once, the camera went from 3.1 degrees off (warned) to about 0.3-0.8 (that
  shot swings with small changes to the masks; docs/benchmark).
- **Every warning comes with its fix.** The message names what to do and puts the
  button under it: the mask, the lens fields with **Solve With This Lens**, or
  **Track Again**. With the lens fields comes **Use this lens**, so the next run keeps
  what you entered.

### Fixed
- Solving now always solves the camera, even when another tracking object (such as
  the planes) is the active one in the Clip Editor.
- A solve that placed only a handful of tracks could win the lens search with an
  error near zero, ending on a nonsense focal length (12 mm on the moving-boxes shot).
  Such solves now count as failed.

### Faster
- **4K tracks 2-3 times faster.** Footage larger than 1920 px is tracked on frames
  scaled to 1920 px, and the tracks are scaled back up. The limits that drop bad
  tracks and pick keyframes are in tracking pixels, so they mean the same at every
  size. On real 4K clips tracking took 6-13 s instead of 10-37 s, and the solves
  matched or beat tracking at full size (docs/benchmark).

## 0.3.0 (2026-12-14)

A rebuild around one rule: everything runs inside Blender. Requires Blender 5.2 or
later.

### New
- **Auto-Track & Solve** is the main button. It runs the new Core pipeline: tracking
  spread over the whole frame with OpenCV, cleanup of moving objects and slips, then an
  automated solve.
- **Focal length.** AutoSolve measures the focal length when the camera move allows
  it. When the shot can't determine it (a straight push-in, a slow slide on a long
  lens, a pure pan), it keeps your value and tells you to check it. New option:
  **I know the lens** (under Lens).
- **Honest results.** Solves with too few tracks, too few frames or over 3 px error
  are reported as failures, not as success. Solves over 1 px (at 1080p) carry a
  warning that says what to check.
- **Your work is safe.** AutoSolve asks before replacing existing tracks. If the
  solve fails, errors or you press ESC, your tracks, camera settings and previous
  solve are restored exactly.
- **Faster.** The solve takes a median of 7 s on the benchmark shots, down from 27 s,
  and 28 s on a 10-second clip, down from 84 s. AutoSolve picks the solve's keyframes
  from the tracks itself instead of Blender's slow search.
- **ESC cancels** at any point, tracking or solving. Blender keeps redrawing and
  shows progress during the solve.
- **Ready to render.** Create 3D Scene gives a scene that renders the shot with CG in
  it: the footage behind the render (Blender's setup left the render background
  opaque, hiding it), Cycles for the shadow-catching floor (EEVEE renders it as a grey
  plane), the Standard view transform so the footage renders as it looks (Blender's
  default, AgX, turned its whites grey), a sun that casts a visible shadow, and an
  example cube on the tracked floor in view of the first frame. The scene is scaled so the camera is at eye height
  (1.6 m), so new objects come in at sensible sizes.
- **Put things in the shot.** After Create 3D Scene, pick what you want (Set Floor, Set
  Wall, Cube, Plane, Text, Empty, Shadow Catcher) and click in the shot, right in the
  Clip Editor or in a 3D Viewport through the camera. AutoSolve fits the surface under
  the cursor from the tracked points; a label at the cursor says what the click will
  do. What you add is outlined over the footage, and stays put if you set the floor
  afterwards. On the test shots the surface found is within 5 degrees of the true one.
- **Level scenes.** Create 3D Scene finds the floor among the solved points and sets
  floor and origin from it, in one click with no dialog. Blender's default left the
  camera tilted 22-27 degrees on the test shots; it now comes out within 0.4-2.4
  degrees on most.
- **Scene follows the clip.** Frame range, frame rate (23.976/29.97 exact) and
  resolution are set from the footage when you track.
- **Simpler panel.** One panel that shows the next step: Auto-Track & Solve, then
  Create 3D Scene, then the scene tools and Render Frame. A finished step becomes one
  line (quality, error, lens); explanations are in the tooltips. The lens is optional
  and out of the way; it's asked for only when a shot can't reveal it. Smoothing, Track
  Again and Solve These Tracks (for tracks you already have) are one click away.
- **More footage.** EXR, DPX, Cineon and TGA sequences; clips with frame offsets or
  sequences that don't start at frame 1. Variable frame rate footage is detected and
  refused instead of producing tracks on the wrong frames.
- Packages for Windows (x64), macOS (Apple Silicon) and Linux (x64), each with its
  own OpenCV. Nothing else to install.

- **A tutorial.** [docs/tutorial.md](docs/tutorial.md) goes from filming a shot to
  rendering it, step by step, with what each message means.

### Fixed
- Shaky or blurry stretches lost their tracks: the tracker kept the 160 longest
  tracks, and where every track is short (motion blur) none were kept, so the solve
  dropped those frames (a shaky Pexels clip: 35 of 100). Every frame now keeps at
  least 30 tracks where it has them; the clip now solves all 100 frames (at about
  2 px, with a warning: people fill most of the frame).
- The focal length was never measured on real footage (0 of 8 Pexels clips): the
  search refined from a few starting lenses and stopped short. It now reads the error
  over a ladder of lenses from 12 to 110 mm. 5 of 6 solved real clips are measured,
  and a clip shot on a long lens (96 mm) now solves at 0.13 px where it failed at
  5.7 px. On the synthetic shots it agrees with the old search, and one shot whose
  focal length came out 17% off is now flagged instead.
- Slow solves: the solve that measures the focal length is kept instead of being
  repeated, and a re-solve that lands in a far worse minimum is replaced by repeating
  the measuring solve. A 379-frame drone clip: 229 s to 83 s, and now 40 s (at
  0.21 px, from 0.33): AutoSolve's own keyframe pick had refused the shot, whose
  parallax is in the rooftops while most points lie on distant flat ground, so
  Blender's slow selection ran. It now looks at the upper quartile when the median
  point shows no parallax. The focal search also solves on every k-th frame of a long
  clip (about 100 frames): the same results, and real clips of 150-400 frames now
  solve in 14-48 s, about twice as fast.
- On a drone shot the floor's origin landed at the horizon, so the grid showed as a
  thin line: it was the middle of every floor point, most of them far away. It is now
  the middle of the nearer half.
- The 3 px limit for a usable solve now scales with resolution, as the quality rating
  and warnings already did (6 px on 4K).
- Create 3D Scene put the floor on tree tops, clouds, a hedge or a building front on
  real footage (3 of 5 test clips from Pexels). The floor is now found only among
  points below the camera, weighs near points more, and must sit level sideways. On
  the synthetic shots it is within 5 degrees of the true floor on 21 of 23, up from
  16; the two left are tripod shots with no depth to find a floor in.
- Pruning (in 0.3 test builds) could crash Blender, or leave tracks muted, when it
  undid a round: it wrote to markers through references a solve had made stale.

### Changed
- Reduce Jitter (track smoothing) re-solves with the same safeguards as Auto-Track & Solve and keeps
  the lens.
- The solver tries the focal length from several starting points, and keeps the
  best when Blender's solver lands in a poor result. Pruning outlier tracks is undone
  if it makes the solve worse.
- Lens distortion is refined only when it clearly helps, so undistorted footage no
  longer gets invented distortion.

### Removed
- The out-of-process AI worker (CoTracker, YOLO, the SciPy solver), its system
  Python detection and its installer. It needed sockets, subprocesses and a separate
  Python install.
- The settings-prediction model and the ML training scripts (`ml/`).
- The 0.2 step-by-step pipeline and everything that came with it: its presets
  (Quality, Footage Type, Tripod, Robust), Region Tools, the cleanup and
  select-high-error tools, the classic results report, and its ONNX models. Auto-Track
  & Solve beat it on 16 more of the 23 benchmark shots (20 usable against 4).
- ONNX Runtime and the experimental AI point-tracking backend. Each package is
  14 to 19 MB smaller.

### For developers
- `tools/gen_shots.py` renders 23 benchmark shots with known cameras;
  `tools/bench.py` scores pipelines on them. See `docs/benchmark/`.
- Headless tests in `tests/` and GitHub Actions on Windows, macOS and Linux with
  Blender 5.2 and 5.3. CI also builds the three packages and install-tests them.
