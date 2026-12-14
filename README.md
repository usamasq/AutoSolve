# AutoSolve - Automatic Camera Tracking for Blender

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Blender](https://img.shields.io/badge/Blender-5.2%2B-orange.svg)](https://www.blender.org/)
[![Discord](https://img.shields.io/badge/Discord-Join-7289da?logo=discord&logoColor=white)](https://discord.gg/qUvrXHP9PU)
[![Support on Gumroad](https://img.shields.io/badge/Support-Gumroad-ff90e8?logo=gumroad&logoColor=white)](https://usamasq.gumroad.com/l/autosolve)

![AutoSolve - One-Click Camera Tracking](docs/images/Hero.jpg)

> **"We shouldn't have to leave the open-source ecosystem to get a modern, automated workflow."**

AutoSolve is a Blender add-on for one-click camera tracking. Load a clip, press
**Auto-Track & Solve**, and get a solved camera. You don't place markers, tune
settings or retry the solver by hand.

Everything runs inside Blender: no external Python, no downloads at run time, no
network. The solve is Blender's own (libmv). AutoSolve adds automatic tracking, cleanup, a
focal-length search and checks that tell you when a result can't be trusted.

[Watch Launch Video](https://youtu.be/NzI5vurW5C4)

---

## What It Does

| Step               | Manual workflow                               | AutoSolve                                                    |
| ------------------ | --------------------------------------------- | ------------------------------------------------------------ |
| **Tracking**       | Place markers, track, fix lost ones           | Features spread over the whole frame (OpenCV), each step checked forward and backward |
| **Cleanup**        | Delete short and drifting tracks by hand      | Cuts tracks on moving objects, reflections and slips; keeps the best-spread ones |
| **Focal length**   | Guess, or look it up                          | Measured from the shot when the camera move allows it        |
| **Solve**          | Run the solver, prune, re-solve, repeat       | Solves, prunes outliers, refines the lens, tries tripod mode |
| **Checking**       | Read the error and hope                       | Refuses bad solves and warns you about doubtful ones         |

**Your work is safe.** If you already have tracks, AutoSolve asks before replacing
them. If its solve fails, or you press ESC, your tracks, camera settings and solve are
put back exactly as they were.

---

## How good is it?

AutoSolve is tested on 23 rendered shots where the true camera is known: phone,
drone, gimbal and cinema-style moves, plus hard cases like whip pans, motion blur,
moving people and low texture. Each change is measured against the same shots
(`tools/gen_shots.py`, `tools/bench.py`); results are in
[docs/benchmark](docs/benchmark/README.md).

Some camera moves can't reveal the focal length: a straight push-in, a slow slide on
a long lens, a pure pan. AutoSolve detects this, keeps your value and tells you to
check it. If you know your lens, open **Lens** before tracking and tick **I know the lens**.

---

## Requirements

- **Blender 5.2** or later
- Windows (x64), macOS (Apple Silicon) or Linux (x64)

The packages include their own OpenCV; there is nothing else to install.

---

## Installation

1. Download the zip for your platform from the
   [Releases page](https://github.com/usamasq/AutoSolve/releases) (or the Blender
   Extensions Platform, once listed).
2. In Blender: `Edit → Preferences → Get Extensions → ⌄ → Install from Disk`.
3. Select the zip. The add-on enables itself.

---

## Using it

In the **Motion Tracking** workspace, open the **AutoSolve** tab in the Movie Clip
Editor's sidebar (press N) and open your footage.

The panel shows one step at a time.

1. **Auto-Track & Solve.** The scene's frame range, frame rate and resolution are set
   to match the clip. Progress shows in the panel; **ESC** cancels and leaves the clip
   as it was. The result shrinks to one line: quality, error, lens. A warning says what
   to check, for example a lens the shot couldn't reveal (enter it right there).
2. **Create 3D Scene** sets up the camera, the footage behind the render and a floor
   it finds itself, so the scene comes out level.
3. **Put things in the shot.** Pick what you want, then click in the shot:
   - **Set Floor** / **Set Wall**: click the ground (or a wall) in the footage. Use it
     when the floor that was found isn't the one you want.
   - **Cube, Plane, Text, Empty, Shadow**: click where it goes; it lies on the surface
     under the cursor, fitted from the tracked points.

   A label next to the cursor says what the click will do. One click places and ends
   the tool; **Shift+click** keeps placing; **ESC** stops. What you add is outlined over
   the footage. **Render Frame** (F12) shows the result. The same buttons are in a 3D
   Viewport's sidebar, for placing while looking through the camera.

Under **More**: Reduce Jitter (smoothing that keeps the lens and the floor), Create 3D
Scene Again, Track Again.

You don't need to know your lens; AutoSolve finds it. If you do know it, set it under
**Lens** before tracking.

Tracked by hand, or kept tracks from a run that failed? **Solve These Tracks** solves
the tracks already on the clip with the same lens search and checks, and deletes none
of them.

---

## Troubleshooting

| Message                                   | What to do                                                                 |
| ----------------------------------------- | -------------------------------------------------------------------------- |
| **Focal length assumed: check it**        | Enter the real focal length and sensor width, tick *I know the lens*, solve again |
| **High error (over ~1 px)**               | Usually moving objects or reflections. Trim the clip to a section without them, or delete their tracks and press **Solve These Tracks** |
| **No reliable solve**                     | Try a longer section with more camera movement                            |
| **Frame count doesn't match**             | Variable frame rate footage: transcode to a constant frame rate first      |
| **Codec not supported**                   | Convert to an image sequence (PNG, EXR, DPX) or H.264 MP4                  |

---

## Support the Project

💬 **1,000+ upvotes on Reddit** — [Read the post](https://www.reddit.com/r/blender/comments/1pgg0na/im_tired_of_telling_my_students_to_use_other/) that started this project.

AutoSolve is **free and open-source**. If you find it useful:

- ⭐ **Star** this repo on GitHub
- ☕ **[Support on Gumroad](https://usamasq.gumroad.com/l/autosolve)** — pay what you want
- 💬 **[Join Discord](https://discord.gg/qUvrXHP9PU)** — community discussions

---

## Contributing

### Getting Started

```bash
git clone https://github.com/usamasq/AutoSolve.git
cd AutoSolve
```

### Project Structure

```
autosolve/
├── __init__.py          # Package registration
├── operators.py         # Create 3D Scene, Apply Smoothing
├── properties.py        # Scene properties and settings
├── ui.py                # Sidebar panel in the Movie Clip Editor
├── ui_place.py          # Set Floor and adding things: click in the shot
├── core/                # The 0.3 pipeline behind "Auto-Track & Solve"
│   ├── frames.py            # Reads clip frames (OpenCV, Blender's imbuf for EXR/DPX)
│   ├── backends/lk.py       # The tracker (OpenCV Lucas-Kanade)
│   ├── filters.py           # Track cleanup
│   ├── tracks.py            # Writes tracks to the clip
│   ├── solve.py             # Focal search, solve, pruning, lens refinement, checks
│   ├── snapshot.py          # Saves and restores the user's tracks and camera
│   ├── keyframes.py         # Picks the solve's keyframes from the tracks
│   ├── floor.py             # Finds the ground plane for Create 3D Scene
│   ├── scene.py             # Makes the scene render-ready (scale, cube, light, Cycles)
│   ├── surface.py           # Fits the surface under the cursor for the scene tools
│   ├── lens.py              # The solved camera with lens distortion, for drawing over the shot
│   ├── smoothing.py         # Track smoothing for Apply Smoothing
│   └── ui_preview.py        # Auto-Track & Solve and Solve These Tracks

tests/                   # Run headless with the bpy module: python tests/<name>.py -- shot.mp4
tools/
├── gen_shots.py         # Renders benchmark shots with known cameras
├── bench.py             # Scores AutoSolve against those shots
├── install_test.py      # Installs a built package into a clean profile
└── fetch_wheels.sh      # Downloads the OpenCV wheels the manifest lists
```

Tests and the benchmark run in GitHub Actions on Windows, macOS and Linux for every
push. Every change to tracking or solving should be checked with `tools/bench.py`.

---

## License

**GPL-3.0-or-later**

---

## Credits

**Developer:** Usama Bin Shahid — Rawalpindi, Pakistan 🇵🇰  
**Contact:** usamasq@gmail.com
