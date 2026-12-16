# AutoSolve - Automatic Camera Tracking for Blender

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Blender](https://img.shields.io/badge/Blender-5.2%2B-orange.svg)](https://www.blender.org/)
[![Discord](https://img.shields.io/badge/Discord-Join-7289da?logo=discord&logoColor=white)](https://discord.gg/qUvrXHP9PU)
[![Support on Gumroad](https://img.shields.io/badge/Support-Gumroad-ff90e8?logo=gumroad&logoColor=white)](https://usamasq.gumroad.com/l/autosolve)

![AutoSolve - One-Click Camera Tracking](docs/images/Hero.jpg)

Put 3D objects into your own video in Blender. Open a clip, press **Auto-Track &
Solve**, then **Create 3D Scene**, and click where things should go. You don't place
markers, guess the lens or tune the solver.

Everything runs inside Blender: nothing else to install, no internet needed. The solve
is Blender's own; AutoSolve does the tracking, the cleanup, finds the lens, and tells you
when a result can't be trusted.

[Watch the launch video](https://youtu.be/NzI5vurW5C4)

---

## Install

You need **Blender 5.2 or later** on Windows (x64), macOS (Apple Silicon) or Linux (x64).

1. Download the zip for your system from the
   [Releases page](https://github.com/usamasq/AutoSolve/releases/latest).
2. In Blender: **Edit → Preferences → Get Extensions**, the **⌄** menu at the top right,
   **Install from Disk**.
3. Pick the zip. AutoSolve turns itself on.

---

## Quick start

<img src="docs/images/panel.png" align="right" width="260" alt="The AutoSolve panel after a solve">

1. Switch to the **Motion Tracking** workspace (tab at the top of Blender).
2. **Open** your video in the clip editor, press **N** for the sidebar and pick the
   **AutoSolve** tab.
3. Click **Auto-Track & Solve** and wait. You get a rating, an error in pixels and the
   lens it found.
4. Click **Create 3D Scene**. You get a camera that moves like yours, a floor, a light
   and a test cube.
5. Pick **Cube**, **Text** or another item and click in the video where it should go.
   Wrong floor? Pick **Set Floor** and click the ground.
6. Press **Render Frame (F12)** to see the result.

To pin an image on a screen or a sign, open **Plane Track**: Add Plane, drag its corners
onto the surface, Track Plane, pick an image, Put on Render.

The panel only shows the step you're on, so you always know what to click next.

**New to this? Read the [step-by-step tutorial](docs/tutorial.md).** It covers filming
a shot that tracks well, what each message means, rendering the whole video, and fixing
common problems.

<br clear="right">

![A cube placed on the floor of real footage](docs/images/result.jpg)
<sub>A cube added with AutoSolve to stock footage from Pexels. Tracked in 30 seconds
with no settings changed.</sub>

---

## Common problems

| You see                            | Do this                                                                 |
| ---------------------------------- | ----------------------------------------------------------------------- |
| **"…mm was assumed"**             | The shot can't reveal the lens. Enter yours in the message, click **Solve With This Lens** |
| **"The camera may drift"**         | Usually people or cars moving. **Mask Moving Things**, then **Track Again** |
| **"No reliable solve"**            | The message says why; mask what moves, or use a part where the camera moves more |
| **"Decoded … frames but Blender shows …"** | Phone video with a variable frame rate: convert it to a constant one |
| **"Codec not supported"**          | Convert to H.264 MP4 or an image sequence (PNG, EXR)                    |
| **The cube floats or tilts**       | Wrong floor picked: click **Set Floor**, then the ground                |

More in the [tutorial's troubleshooting section](docs/tutorial.md#when-things-go-wrong).

---

## How good is it?

Every change is tested on 23 rendered shots where the true camera is known (phone,
drone, gimbal, whip pans, motion blur, moving people) and on real footage. Results are
in [docs/benchmark](docs/benchmark/README.md). What's new in each version is in the
[changelog](CHANGELOG.md).

Some camera moves can't reveal the lens: a straight push-in, a slow slide on a long
lens, a pan from a tripod. AutoSolve notices this and asks you to check the lens
instead of guessing silently.

Your work is safe: AutoSolve asks before replacing tracks you made, and if a solve fails
or you press ESC, everything is put back as it was.

---

## Support the project

AutoSolve is free and open source. It started with
[a Reddit post](https://www.reddit.com/r/blender/comments/1pgg0na/im_tired_of_telling_my_students_to_use_other/)
that got over 1,000 upvotes. If it helps you:

- ⭐ Star this repo
- ☕ [Support on Gumroad](https://usamasq.gumroad.com/l/autosolve) (pay what you want)
- 💬 [Join the Discord](https://discord.gg/qUvrXHP9PU) for help and feedback

Want to work on the code? See [CONTRIBUTING.md](CONTRIBUTING.md).

---

**License:** GPL-3.0-or-later ·
**Developer:** Usama Bin Shahid, Rawalpindi, Pakistan 🇵🇰 · usamasq@gmail.com
