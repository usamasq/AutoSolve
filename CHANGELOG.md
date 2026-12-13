# Changelog

## 0.3.0 (unreleased)

A rebuild around one rule: everything runs inside Blender. Requires Blender 5.2 or
later.

### New
- **Auto-Track & Solve** is the main button. It runs the new Core pipeline: tracking
  spread over the whole frame with OpenCV, cleanup of moving objects and slips, then an
  automated solve.
- **Focal length.** AutoSolve measures the focal length when the camera move allows
  it. When the shot can't determine it (a straight push-in, a slow slide on a long
  lens, a pure pan), it keeps your value and tells you to check it. New option:
  **I know the lens** (under Lens, optional).
- **Honest results.** Solves with too few tracks, too few frames or over 3 px error
  are reported as failures, not as success. Solves over 1 px (at 1080p) carry a
  warning that says what to check.
- **Your work is safe.** AutoSolve asks before replacing existing tracks. If the
  solve fails, errors or you press ESC, your tracks, camera settings and previous
  solve are restored exactly.
- **ESC cancels** tracking at any point.
- **More footage.** EXR, DPX, Cineon and TGA sequences; clips with frame offsets or
  sequences that don't start at frame 1. Variable frame rate footage is detected and
  refused instead of producing tracks on the wrong frames.
- Packages for Windows (x64), macOS (Apple Silicon) and Linux (x64), each with its
  own OpenCV and ONNX Runtime. Nothing else to install.

### Changed
- The 0.2 step-by-step tracker is still available as **Classic pipeline
  (fallback)**.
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

### For developers
- `tools/gen_shots.py` renders 23 benchmark shots with known cameras;
  `tools/bench.py` scores pipelines on them. See `docs/benchmark/`.
- Headless tests in `tests/` and GitHub Actions on Windows, macOS and Linux with
  Blender 5.2 and 5.3. CI also builds the three packages and install-tests them.
