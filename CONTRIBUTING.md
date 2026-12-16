# Contributing to AutoSolve

Thanks for helping. Bug reports with a clip that fails are as valuable as code: open an
[issue](https://github.com/usamasq/AutoSolve/issues) with your Blender version, what
the panel said, and the clip if you can share it.

How the add-on works, and the rules changes follow, are in
[ARCHITECTURE.md](ARCHITECTURE.md).

## Set up

You don't need a Blender install to run the tests: they use Blender's Python module.

```bash
git clone https://github.com/usamasq/AutoSolve.git
cd AutoSolve
python3.13 -m venv .venv
.venv/bin/pip install "bpy==5.3.1" numpy "opencv-python-headless==5.0.0.93"
```

To try your changes in Blender, link or copy the repository folder into Blender's
extensions folder (`extensions/user_default/autosolve`) and restart Blender.

## Run the tests

Render a test shot with a known camera, then run a test on it:

```bash
.venv/bin/python tools/gen_shots.py -- shots clean_dolly
```

```bash
.venv/bin/python tests/test_core.py -- shots/clean_dolly.mp4
```

CI runs these on every push, on Windows, macOS and Linux with Blender 5.2 and 5.3:
`test_addon`, `test_core`, `test_nondestructive`, `test_solve_checks`, `test_ui`,
`test_scene`, `test_preview_operator`, `test_place`, `test_masks` and `test_plane`, plus `test_frames` on Linux.

## Benchmark

Any change to tracking or solving must be measured. `tools/gen_shots.py` renders 23
shots with known cameras (run it with no shot names for all of them), and
`tools/bench.py` scores AutoSolve on them:

```bash
.venv/bin/python tools/bench.py -- shots bench.csv core
```

Compare with the numbers in [docs/benchmark](docs/benchmark/README.md). A change should
not lose a usable shot, and should never add a wrong solve without a warning.

To check other sizes: `AUTOSOLVE_SHOT_SIZE=3840x2160` makes `gen_shots.py` render at
that size (slow: about an hour a shot at 4K), and `AUTOSOLVE_MAX_SIDE` sets the size
`bench.py` and `real_check.py` track at (default 1920, as the add-on; `0` = full size).

To check masking: `tools/shot_masks.py -- shots [--every N]` writes `<shot>_mask.json`
for the shots with moving objects (boxes around each, from the true camera), and
`AUTOSOLVE_USE_MASKS=1` makes `bench.py` track with them (`=follow`: each box drawn once
and followed, as the add-on does). `real_check.py` takes boxes
drawn by hand the same way in `AUTOSOLVE_MASK=boxes.json`.

To check plane tracking: `tools/shot_planes.py -- shots` writes `<shot>_plane.json`
(the corners of an unblocked still face, from the true camera), and
`tools/plane_bench.py -- shots` tracks it from its middle frame and scores the corners.
`test_plane` uses the file when it is beside the shot.

## Build the packages

```bash
sh tools/fetch_wheels.sh
```

```bash
EXT=$(.venv/bin/python -c "import bpy, os; print(os.path.join(bpy.utils.system_resource('SCRIPTS'), 'addons_core', 'bl_pkg', 'cli', 'blender_ext.py'))")
.venv/bin/python "$EXT" build --source-dir . --output-dir dist --split-platforms
```

`tools/install_test.py` installs a built zip into a clean Blender profile and checks it
uses its own OpenCV.

## Project layout

```
autosolve/
├── __init__.py          # Registration
├── operators.py         # Create 3D Scene, Reduce Jitter
├── properties.py        # Scene properties and settings
├── ui.py                # The sidebar panel
├── ui_place.py          # Set Floor, Set Wall and adding things: click in the shot
└── core/                # The pipeline behind "Auto-Track & Solve"
    ├── frames.py            # Reads clip frames (OpenCV, Blender's imbuf for EXR/DPX)
    ├── backends/lk.py       # The tracker (OpenCV Lucas-Kanade)
    ├── filters.py           # Track cleanup
    ├── tracks.py            # Writes tracks to the clip
    ├── solve.py             # Focal search, solve, pruning, lens refinement, checks
    ├── keyframes.py         # Picks the solve's keyframes
    ├── snapshot.py          # Saves and restores the user's tracks and camera
    ├── floor.py             # Finds the ground plane
    ├── scene.py             # Makes the scene render-ready
    ├── surface.py           # Fits the surface under the cursor
    ├── lens.py              # The solved camera with distortion, for drawing over the shot
    ├── smoothing.py         # Track smoothing for Reduce Jitter
    ├── masks.py, mask_follow.py, mask_watch.py  # Mask Moving Things
    ├── plane.py             # Plane tracking (homography against the first frame's surface)
    ├── plane_blender.py     # The planes tracking object, its plane tracks and corners
    ├── plane_watch.py       # Remembers the frame the user placed a plane's corners on
    ├── compositor.py        # Pinned plane images in the scene's compositor
    └── ui_preview.py        # Auto-Track & Solve and Solve These Tracks operators
tests/                   # Headless tests: python tests/<name>.py -- shot.mp4
tools/                   # Shot generator, benchmark, package and install checks
docs/                    # Tutorial, benchmark results, plans
```

## Pull requests

- Keep everything inside Blender: no subprocesses, sockets, pip installs at run time
  or system Python (`test_addon` checks this).
- Code, wheels and any model weights must be GPL-compatible.
- Add a line to [CHANGELOG.md](CHANGELOG.md) for anything a user would notice.
- If the panel changes, update [the tutorial](docs/tutorial.md).
