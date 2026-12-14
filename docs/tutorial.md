# AutoSolve tutorial: from a video to 3D objects in the shot

This guide takes you from a video file to a finished render with 3D objects that stay
put as the camera moves. It assumes you know how to open Blender and not much more.
It takes about 10 minutes the first time.

**Contents**

1. [Film a shot that tracks well](#1-film-a-shot-that-tracks-well)
2. [Install AutoSolve](#2-install-autosolve)
3. [Open your clip](#3-open-your-clip)
4. [Track the camera](#4-track-the-camera)
5. [Make the 3D scene](#5-make-the-3d-scene)
6. [Put things in the shot](#6-put-things-in-the-shot)
7. [Render](#7-render)
8. [Extra tools](#8-extra-tools)
9. [When things go wrong](#when-things-go-wrong)

---

## 1. Film a shot that tracks well

AutoSolve works out how the camera moved by following details in the picture. You can
help it a lot when you film:

- **Move the camera sideways or around something**, not only forwards. Walking past
  a scene, or circling it, shows depth. Turning on the spot (a pan) shows none, and
  a straight push-in shows little.
- **Keep the scene still.** People, cars, water, trees in the wind and screens confuse
  the tracking if they fill much of the frame. A few passers-by are fine.
- **Show texture.** Floors with tiles, gravel, grass, furniture and edges track well.
  A blank white wall or a clear sky has nothing to follow.
- **Avoid blur.** Use a fast shutter if you can, and move smoothly.
- **Don't zoom** during the shot.
- **3 to 20 seconds** is a good length. Longer clips work but take longer.

If you know the lens (for example "24 mm" on a full-frame camera), note it. You won't
usually need it, but it helps on difficult shots.

## 2. Install AutoSolve

You need Blender 5.2 or later.

1. Download the zip for your system from the
   [Releases page](https://github.com/usamasq/AutoSolve/releases/latest): `windows_x64`,
   `macos_arm64` or `linux_x64`.
2. In Blender, open **Edit → Preferences → Get Extensions**.
3. Click the **⌄** menu at the top right and choose **Install from Disk**.
4. Pick the zip. AutoSolve turns itself on; close Preferences.

## 3. Open your clip

1. Start with a new file (**File → New → General**) and save it somewhere. Blender
   remembers the video's location relative to the file.
2. Click the **Motion Tracking** tab at the top of the window. The big area is the
   *clip editor*.
3. Click **Open** in the clip editor's header and choose your video (MP4, MOV) or the
   first image of an image sequence.
4. Press **N** with the mouse over the clip editor to show the sidebar, then click the
   **AutoSolve** tab on its edge.

The panel shows one step at a time: what you see in it is always what to do next.

## 4. Track the camera

The panel reads **1. Track the camera**.

1. Click **Auto-Track & Solve**.
2. Wait. The panel shows progress; a 10-second HD clip takes about half a minute.
   Press **ESC** at any time to cancel: the clip is left exactly as it was.

AutoSolve also sets the scene's frame range, frame rate and resolution to match the
clip, so you don't have to.

When it's done, the panel shows one line with the result:

> ★★★★★ Excellent, 0.25 px
> Lens 17 mm measured, 155 tracks

- **Stars and pixels** say how closely the solved camera matches the footage. Lower is
  better. Under 0.5 px is excellent, under 1 px is good; anything that rates
  *Good* or better will look solid.
- **Lens … measured** means AutoSolve found the focal length from the shot.
  **Lens … assumed** means the shot couldn't reveal it (see below).
- **Tracks** is how many points it followed.

If something needs your attention, a warning appears under the result in plain words.
[When things go wrong](#when-things-go-wrong) explains each one.

### If you know your lens

Usually you can skip this. But for a shot that can't reveal the lens (a push-in, a pan,
a slow slide on a long lens) entering it gives a much better result.

1. Before tracking, open **Lens** at the bottom of the panel.
2. Tick **I know the lens** and enter the **Focal Length** and **Sensor Width** in mm.
   For phones, enter the 35 mm-equivalent focal length (often 24 or 26 mm) with a
   sensor width of 36 mm.
3. Click **Auto-Track & Solve** (or **Track Again** under **More**).

## 5. Make the 3D scene

The panel reads **2. Make the 3D scene**. Click **Create 3D Scene**.

In one click you get:

- a **camera** that moves like yours did, with the footage behind it;
- a **floor**, found among the tracked points, so the scene comes out level;
- a **shadow catcher** on that floor: an invisible plane that shows only the
  shadows your objects cast;
- a **sun** that casts a visible shadow, and a **test cube** on the floor where the
  first frame can see it;
- render settings that work: Cycles (needed for the shadow catcher), a transparent
  background so the footage shows, and colours that leave the footage unchanged.

The scene is scaled so the camera sits 1.6 m above the floor (eye height), so new
objects come in at sensible sizes.

To check it, click the **Layout** tab, hover over the 3D Viewport and press **Numpad 0**
to look through the tracked camera: the footage shows behind the scene. Press **Space**
to play. The cube should stay glued to the floor as the camera moves.

## 6. Put things in the shot

The panel now reads **3. Put things in the shot**.

![The panel after Create 3D Scene](images/panel.png)

It works the same way for everything: **pick what you want, then click in the shot.**
A label next to the cursor says what the click will do.

### Fix the floor (only if needed)

AutoSolve picks the floor on its own, but in a room with a big table, or a street with
a slope, it may pick the wrong surface. If the cube floats, sinks or tilts:

1. Click **Set Floor**.
2. Click the ground in the shot, on a spot with tracked points (the label says
   *No tracked points here* where there are none).

The ground you clicked becomes the floor, centred where you clicked. Objects you've
already added stay where they are in the shot.

**Set Wall** works the same way for a wall: click it and it becomes the scene's back
wall, which lines up the X axis with it. Handy for putting things on walls.

### Add objects

1. Click **Cube**, **Plane**, **Text**, **Empty** or **Shadow**.
2. Click where it should go in the shot.

The object lands on the surface under the cursor, fitted from the tracked points: a
cube rests on it, a plane and text lie on it. **Shadow** adds an extra shadow catcher,
for example on a table top.

- One click places the object and ends the tool.
- **Shift+click** keeps the tool on, to place several.
- **ESC** or the **Done** button stops.

After that, the objects are normal Blender objects. To move, scale or replace them,
use a **3D Viewport** (the **Layout** tab), select the object and use **G** (move),
**S** (scale) and **R** (rotate). Press **Numpad 0** to look through the tracked camera.
The same AutoSolve buttons are in the 3D Viewport's sidebar (**N**, **AutoSolve** tab),
so you can place things while looking through the camera there too.

To use your own model, import or append it (**File → Import** or **File → Append**),
then move it onto the floor. Placing an **Empty** first and snapping your model to it is
an easy way to find the right spot.

## 7. Render

### One frame

Click **Render Frame (F12)** or press **F12**. A window opens with the footage and your
objects, with their shadows on the real ground. Close it to go back.

The first render can take a moment while Cycles prepares. To check placement quickly
first, use the 3D Viewport in *Rendered* shading (**Z → Rendered**).

### The whole shot

1. Open the **Output** properties (the printer icon in the Properties editor, usually
   bottom right in the **Layout** tab).
2. Under **Output**, choose a folder for the files.
3. Pick the **File Format**:
   - **FFmpeg Video** gives one video file (set *Container* to MPEG-4 and *Codec* to
     H.264).
   - **PNG** gives one image per frame. Safer: if Blender stops halfway, the frames
     done so far are kept.
4. Choose **Render → Render Animation** (**Ctrl+F12**).

Rendering takes time: each frame is a Cycles render. To go faster, lower **Render →
Sampling → Max Samples** in the Render properties (32 is often enough with denoising
on), or render at a lower resolution % under **Output → Format** to check first.

## 8. Extra tools

Open **More** at the bottom of the panel.

- **Reduce Jitter**: if your objects shiver slightly, this smooths the tracks and
  solves again, keeping the lens and the floor. The **Smoothing** slider sets how much
  (0.5 is a good start). **Ctrl+Z** undoes it.
- **Create 3D Scene Again**: rebuilds the scene from the current solve, for example
  after Reduce Jitter or after tracking again.
- **Track Again**: tracks and solves from scratch, for example after entering your lens.
  AutoSolve asks before replacing existing tracks, and puts them back if the new solve
  fails.

**Solve These Tracks** appears in step 1 when the clip already has tracks: tracks
you made by hand, or ones kept from a run that failed. It solves them with the same lens
search and checks, and deletes none of them. Use it after deleting tracks on a moving
object, for example.

---

## When things go wrong

AutoSolve tells you when it can't be sure. These are the messages you can see, and what
to do about each.

**"This camera move can't reveal the lens, so … mm was assumed"**
The shot is a push-in, a pan or a slow slide on a long lens. Play it back after
Create 3D Scene: if the cube stays put, you're fine. If it slides, enter your lens
under **Lens** ([see above](#if-you-know-your-lens)) and click **Track Again**.

**"The solve misses its tracks by … px on average, which is high"**
The result may drift. Usual causes:
- things moving in the shot (people, cars, water, reflections): cut the video to a part
  without them in a video editor, or delete their tracks in the clip editor and click
  **Solve These Tracks**;
- a wrong lens: enter it under **Lens** and track again.

**"No reliable solve"**
Not enough of the shot could be tracked, or the camera didn't move enough. Try a longer
part of the shot with more sideways movement, or check the tips in
[section 1](#1-film-a-shot-that-tracks-well). Your tracks and camera are put back as
they were.

**"Decoded … frames but Blender shows …"**
The video has a variable frame rate, common on phones. Convert it to a constant frame
rate (for example with HandBrake, *Constant Framerate*) and open the new file.

**"Codec not supported"**
Convert the video to H.264 MP4, or to an image sequence (PNG or EXR).

**The cube floats, sinks or is tilted**
The floor found was the wrong surface. Use **Set Floor** and click the real ground
([section 6](#fix-the-floor-only-if-needed)).

**The footage doesn't show in the render**
Click **Create 3D Scene Again**: it sets the transparent background and compositing
the footage needs.

**The render looks greyer than the footage**
Your scene uses Blender's default *AgX* colour. **Create 3D Scene** switches to
*Standard*, which leaves the footage unchanged; if you changed it back, set
**Render properties → Color Management → View Transform** to *Standard*.

**Still stuck?** Ask on the [Discord](https://discord.gg/qUvrXHP9PU) or
[open an issue](https://github.com/usamasq/AutoSolve/issues) with a short description,
your Blender version and, if you can, the clip.
