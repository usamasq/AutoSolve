"""Render benchmark shots with a known camera (ground truth), v2.

    python tools/gen_shots.py -- <out_dir> [shot_name ...]
    python tools/gen_shots.py -- <out_dir> --list

Each shot is a seeded, randomized scene, a camera move, and the problems real
footage has, applied so the ground truth stays exact:

- lens: any focal length, plus Blender polynomial distortion (k1, k2), applied by
  rendering wider and remapping, so the solver's k1/k2 can be scored
- sensor noise, H.264 compression at a set bitrate (encoded by Blender's FFmpeg)
- rolling shutter: rows are exposed top to bottom over a fraction of the frame time
  (several subframe renders, blended per row)
- motion blur (Cycles), large moving objects, low texture, low parallax

Output per shot: <name>.mp4 and <name>_gt.json (per-frame camera-to-world matrix at
mid-exposure, lens, sensor, distortion, and what was applied).
Runs with the PyPI bpy package (5.2 or 5.3); Cycles on CPU.
"""
import bpy, math, json, os, sys, random, shutil, tempfile
import numpy as np
from mathutils import Vector, Matrix

W, H, FPS = 960, 540, 24
# AUTOSOLVE_SHOT_SIZE=3840x2160 renders the same shots (same lens, same paths) at another
# size, for checking how tracking scales with resolution.
if os.environ.get("AUTOSOLVE_SHOT_SIZE"):
    W, H = (int(v) for v in os.environ["AUTOSOLVE_SHOT_SIZE"].lower().split("x"))
SENSOR = 36.0


# ── Shot list ────────────────────────────────────────────────────────────────
# motion: name of a camera path below. Every value not given takes DEFAULT.
DEFAULT = dict(frames=60, lens=28.0, k1=0.0, k2=0.0, noise=0.0, bitrate=0, rs=0.0, blur=False,
               movers=0, lowtex=False, seed=1, samples=6)
SHOTS = {
    # The v1 set: clean, 28 mm, no distortion (kept so old results stay comparable).
    "clean_dolly":     dict(motion="dolly"),
    "clean_handheld":  dict(motion="handheld"),
    "clean_orbit":     dict(motion="orbit", frames=72),
    "clean_tripod":    dict(motion="pan"),
    "clean_blur":      dict(motion="whip", frames=48, blur=True),
    "clean_lowtex":    dict(motion="dolly_slow", lowtex=True),
    # Phone: wide lens, barrel distortion, noise, rolling shutter, ~10 Mbps-at-1080p compression.
    "phone_walk":      dict(motion="walk", lens=24, k1=-0.06, noise=3, bitrate=2500, rs=0.5, seed=11),
    "phone_handheld":  dict(motion="handheld", lens=26, k1=-0.05, noise=3, bitrate=2500, rs=0.5, seed=12),
    "phone_pan":       dict(motion="pan", lens=24, k1=-0.06, noise=3, bitrate=2500, rs=0.5, seed=13),
    "phone_lowlight":  dict(motion="handheld", lens=26, k1=-0.05, noise=9, bitrate=1500, rs=0.5, blur=True, seed=14),
    "phone_people":    dict(motion="walk", lens=24, k1=-0.06, noise=3, bitrate=2500, rs=0.5, movers=4, seed=15),
    # Drone and gimbal: smooth, wide, little distortion (corrected in camera).
    "drone_forward":   dict(motion="drone", lens=20, k1=-0.02, noise=2, bitrate=3000, frames=72, seed=21),
    "drone_orbit":     dict(motion="drone_orbit", lens=20, k1=-0.02, noise=2, bitrate=3000, frames=72, seed=22),
    "gimbal_push":     dict(motion="push", lens=28, noise=2, bitrate=3000, seed=31),
    "gimbal_crane":    dict(motion="crane", lens=35, noise=2, bitrate=3000, seed=32),
    # Cinema camera: long lens, clean, mild pincushion.
    "cine_dolly_50mm": dict(motion="dolly", lens=50, k2=0.01, noise=1, bitrate=6000, seed=41),
    "cine_slide_85mm": dict(motion="dolly_slow", lens=85, noise=1, bitrate=6000, seed=42),
    # Hard cases.
    "hard_whip_blur":  dict(motion="whip", frames=48, blur=True, noise=4, bitrate=2500, seed=51),
    "hard_movers":     dict(motion="dolly", movers=8, noise=2, bitrate=3000, seed=52),
    "hard_lowtex":     dict(motion="handheld", lowtex=True, noise=4, bitrate=2000, seed=53),
    "hard_nodal_pan":  dict(motion="pan", lens=35, noise=2, bitrate=3000, seed=54),   # no parallax: tripod
    "hard_tiny_move":  dict(motion="tiny", lens=35, noise=2, bitrate=3000, seed=55),  # almost no parallax
    "hard_short":      dict(motion="handheld", frames=16, noise=2, bitrate=3000, seed=56),
}
# Long shots, for timing: rendered only when named, and not part of the benchmark set.
LONG = {
    # 10 seconds of a phone walk at 24 fps (no rolling shutter, to keep rendering short).
    "long_walk":       dict(motion="walk", frames=240, lens=24, k1=-0.06, noise=3, bitrate=2500, seed=61),
    # Long shots where the lens can be measured: checks the focal ladder on thinned frames.
    "long_orbit":      dict(motion="orbit", frames=200, lens=28, noise=2, bitrate=3000, seed=62),
    "long_drone":      dict(motion="drone_orbit", frames=200, lens=20, k1=-0.02, noise=2, bitrate=3000, seed=63),
    "long_dolly_50mm": dict(motion="dolly", frames=200, lens=50, noise=1, bitrate=6000, seed=64),
}


def path(motion, t, rng):
    """Camera (eye, target, roll) at time t in [0, 1]."""
    s, c = math.sin, math.cos
    p = rng  # per-shot phase offsets for the shake
    if motion == "dolly":
        return (-3 + 6 * t, -9, 1.7), (0, 2, 0.8), 0
    if motion == "dolly_slow":
        return (-1.5 + 3 * t, -7, 1.6), (0, 4, 1.0), 0
    if motion == "handheld":
        return ((0.8 * s(t * 3 + p[0]) + 0.05 * s(t * 41 + p[1]), -10 + 5 * t, 1.6 + 0.06 * s(t * 29 + p[2])),
                (0.5 * s(t * 2 + p[3]), 4, 0.9), 0.03 * s(t * 17 + p[4]))
    if motion == "walk":  # forward walk with step bob
        return ((0.3 * s(t * 4 + p[0]), -11 + 6 * t, 1.55 + 0.04 * abs(s(t * 9 * math.pi))),
                (0.8 * s(t * 2 + p[1]), 4, 1.0), 0.02 * s(t * 9 * math.pi / 2))
    if motion == "orbit":
        return (9 * s(-0.6 + 1.2 * t), -9 * c(-0.6 + 1.2 * t), 3.0), (0, 1, 0.5), 0
    if motion == "pan":  # nodal pan: rotation only
        return (0, -9, 1.6), (6 * s(-0.7 + 1.4 * t), 2, 0.8), 0
    if motion == "whip":
        return ((-4 + 8 * t + 0.1 * s(t * 50), -8, 1.7 + 0.08 * s(t * 37)), (0, 2, 0.8), 0.04 * s(t * 23))
    if motion == "drone":
        return (-2 + 4 * t, -18 + 14 * t, 9.0), (0, 6 + 14 * t, 0), 0
    if motion == "drone_orbit":
        a = -0.8 + 1.6 * t
        return (14 * s(a), -14 * c(a), 8.0), (0, 1, 0), 0
    if motion == "push":
        return (0.2 * s(t * 2), -12 + 7 * t, 1.5), (0, 3, 1.0), 0
    if motion == "crane":
        return (-2 + 4 * t, -9, 0.6 + 4 * t), (0, 2, 0.8), 0
    if motion == "tiny":  # 15 cm of travel at 9 m: barely any parallax
        return (-0.075 + 0.15 * t, -9, 1.6), (0.5 * s(-0.5 + t), 2, 0.8), 0
    raise ValueError(motion)


# ── Scene ────────────────────────────────────────────────────────────────────

def emis_mat(name, kind, scale, c1, c2, detail=12):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
    tex = nt.nodes.new({"noise": "ShaderNodeTexNoise", "voronoi": "ShaderNodeTexVoronoi",
                        "brick": "ShaderNodeTexBrick", "checker": "ShaderNodeTexChecker",
                        "flat": "ShaderNodeTexNoise"}[kind])
    tex.inputs["Scale"].default_value = scale
    if kind in ("noise", "flat"):
        tex.inputs["Detail"].default_value = 0 if kind == "flat" else detail
    tc = nt.nodes.new("ShaderNodeTexCoord"); nt.links.new(tc.outputs["Object"], tex.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    e0, e1 = ramp.color_ramp.elements
    if kind == "noise":
        e0.position, e1.position = 0.38, 0.62
    if kind == "flat":
        e0.position, e1.position = 0.45, 0.55
        tex.inputs["Scale"].default_value = 0.3
    e0.color = (*c1, 1); e1.color = (*c2, 1)
    src = tex.outputs["Distance"] if kind == "voronoi" else (tex.outputs["Fac"] if "Fac" in tex.outputs else tex.outputs[0])
    nt.links.new(src, ramp.inputs[0]); nt.links.new(ramp.outputs[0], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs[0])
    return m


def add(prim, loc, scale, mat, rot=(0, 0, 0)):
    getattr(bpy.ops.mesh, prim)(location=loc, rotation=rot); o = bpy.context.object
    o.scale = scale; bpy.ops.object.transform_apply(scale=True); o.data.materials.append(mat)
    return o


def rand_color(r, lo, hi):
    return tuple(r.uniform(lo, hi) for _ in range(3))


def build_scene(spec, frames):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = spec["samples"]
    sc.cycles.use_denoising = False; sc.cycles.max_bounces = 0
    sc.render.fps = FPS
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Standard"
    r = random.Random(spec["seed"])
    if spec["lowtex"]:
        flat = emis_mat("flat", "flat", 1, (0.55, 0.55, 0.52), (0.6, 0.6, 0.57))
        add("primitive_plane_add", (0, 0, 0), (60, 60, 1), flat)
        add("primitive_plane_add", (0, 10, 4), (40, 8, 1), flat, rot=(math.pi / 2, 0, 0))
        dots = emis_mat("dots", "voronoi", 1.5, (0.1, 0.1, 0.1), (0.7, 0.7, 0.65))
        for _ in range(5):
            add("primitive_cube_add", (r.uniform(-4, 4), r.uniform(-1, 6), 0.3), (0.3, 0.3, 0.3), dots)
    else:
        ground = emis_mat("ground", "noise", r.uniform(0.5, 1.2), rand_color(r, 0.05, 0.25), rand_color(r, 0.6, 0.95))
        add("primitive_plane_add", (0, 0, 0), (60, 60, 1), ground)
        wall = emis_mat("wall", r.choice(["brick", "noise", "voronoi"]), r.uniform(0.3, 0.6),
                        rand_color(r, 0.05, 0.3), rand_color(r, 0.6, 0.95))
        add("primitive_plane_add", (0, 10, 4), (40, 8, 1), wall, rot=(math.pi / 2, 0, 0))
        kinds = ["voronoi", "checker", "noise", "brick"]
        mats = [emis_mat(f"b{i}", kinds[i], r.uniform(1.0, 2.5), rand_color(r, 0.0, 0.3), rand_color(r, 0.6, 1.0))
                for i in range(4)]
        for i in range(r.randint(12, 20)):
            sz = r.uniform(0.3, 1.3)
            add("primitive_cube_add", (r.uniform(-9, 9), r.uniform(-3, 9), sz), (sz, sz, sz),
                mats[i % 4], rot=(0, 0, r.uniform(0, 3)))
    # Moving objects: big, well-textured boxes crossing the view (the trap for trackers).
    mover = emis_mat("mover", "checker", 3.0, (0.05, 0.05, 0.05), (0.95, 0.95, 0.95))
    for i in range(spec["movers"]):
        hgt = r.uniform(1.0, 1.9)
        o = add("primitive_cube_add", (0, 0, hgt / 2), (r.uniform(0.4, 1.2), 0.4, hgt / 2), mover)
        y = r.uniform(-4, 3); x0 = r.uniform(-8, 8); dx = r.choice([-1, 1]) * r.uniform(3, 7)
        o.location = (x0, y, hgt / 2); o.keyframe_insert("location", frame=1)
        o.location = (x0 + dx, y + r.uniform(-1, 1), hgt / 2); o.keyframe_insert("location", frame=frames)
    cd = bpy.data.cameras.new("cam"); cd.lens = spec["lens"]; cd.sensor_width = SENSOR; cd.sensor_fit = "HORIZONTAL"
    cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
    return sc, cam


def look_at(cam, eye, target, roll=0.0):
    cam.location = eye
    d = Vector(target) - Vector(eye)
    q = d.to_track_quat("-Z", "Y")
    cam.rotation_euler = (q.to_matrix().to_4x4() @ Matrix.Rotation(roll, 4, "Z")).to_euler()


# ── Degradations ─────────────────────────────────────────────────────────────

def undistort_coords(f_px, k1, k2):
    """For each output (distorted) pixel, its undistorted position, in units of the focal length.

    Blender's polynomial model (libmv): with x = (u - cx) / f,
    x_distorted = x * (1 + k1 r^2 + k2 r^4). Inverted by fixed-point iteration.
    """
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    xd, yd = (u - W / 2) / f_px, (v - H / 2) / f_px
    x, y = xd.copy(), yd.copy()
    for _ in range(50):
        r2 = x * x + y * y
        g = 1 + k1 * r2 + k2 * r2 * r2
        x, y = xd / g, yd / g
    return x, y


def distort_setup(f_px, k1, k2):
    """(overscan factor, remap maps or None). Render this much wider, then remap to W x H."""
    if not (k1 or k2):
        return 1.0, None
    x, y = undistort_coords(f_px, k1, k2)
    os_ = max(1.0, 2 * np.abs(x).max() * f_px / W, 2 * np.abs(y).max() * f_px / H) * 1.02
    os_ = round(W * os_ / 2) * 2 / W  # even pixel sizes
    Wo, Ho = W * os_, round(H * os_ / 2) * 2
    maps = ((x * f_px + Wo / 2 - 0.5).astype(np.float32), (y * f_px + Ho / 2 - 0.5).astype(np.float32))
    return os_, maps


def finish_frame(img, spec, maps, rng):
    import cv2
    if maps is not None:
        img = cv2.remap(img, maps[0], maps[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    elif img.shape[1] != W:
        y0, x0 = (img.shape[0] - H) // 2, (img.shape[1] - W) // 2
        img = img[y0:y0 + H, x0:x0 + W]
    if spec["noise"]:
        f = img.astype(np.float32)
        sigma = spec["noise"] * (0.5 + 0.5 * np.sqrt(f / 255.0))  # brighter = more shot noise
        f += rng.normal(0, 1, f.shape).astype(np.float32) * sigma
        img = np.clip(f + 0.5, 0, 255).astype(np.uint8)
    return img


def encode(frames_dir, n, out_mp4, bitrate):
    """H.264 with Blender's own FFmpeg (bitrate in kbit/s; 0 = near-lossless)."""
    sc = bpy.data.scenes.new("encode")
    sc.view_settings.view_transform = "Standard"
    ed = sc.sequence_editor_create()
    strips = ed.strips if hasattr(ed, "strips") else ed.sequences
    st = strips.new_image("plate", os.path.join(frames_dir, "f_0001.png"), channel=1, frame_start=1)
    for i in range(2, n + 1):
        st.elements.append(f"f_{i:04d}.png")
    sc.frame_start, sc.frame_end = 1, n
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage, r.fps = W, H, 100, FPS
    if hasattr(r.image_settings, "media_type"):  # Blender 5.0+
        r.image_settings.media_type = "VIDEO"
    r.image_settings.file_format = "FFMPEG"; r.ffmpeg.format = "MPEG4"; r.ffmpeg.codec = "H264"
    r.ffmpeg.gopsize = FPS
    if bitrate:
        r.ffmpeg.constant_rate_factor = "NONE"
        r.ffmpeg.video_bitrate = bitrate; r.ffmpeg.minrate = 0; r.ffmpeg.maxrate = bitrate * 2
    else:
        r.ffmpeg.constant_rate_factor = "PERC_LOSSLESS"
    # Absolute path: Blender resolves a relative output path its own way (on Windows the
    # movie ended up somewhere other than the current directory).
    out_mp4 = os.path.abspath(out_mp4)
    r.use_sequencer = True; r.use_file_extension = False; r.filepath = out_mp4
    with bpy.context.temp_override(scene=sc):
        bpy.ops.render.render(animation=True, scene=sc.name)
    if not os.path.isfile(out_mp4):
        raise RuntimeError(f"Blender didn't write {out_mp4}")


# ── Render ───────────────────────────────────────────────────────────────────

def render_shot(name, spec, out_dir):
    import cv2
    s = dict(DEFAULT, **spec)
    n = s["frames"]
    sc, cam = build_scene(s, n)
    # Render wider with the same focal length in pixels, then distort to W x H.
    f_px = s["lens"] / SENSOR * W
    os_, maps = distort_setup(f_px, s["k1"], s["k2"])
    sc.render.resolution_x, sc.render.resolution_y = int(round(W * os_)), int(round(H * os_ / 2) * 2)
    sc.render.resolution_percentage = 100
    cam.data.sensor_width = SENSOR * sc.render.resolution_x / W
    sc.render.use_motion_blur = s["blur"]
    if s["blur"]:
        sc.render.motion_blur_shutter = 0.5  # 180-degree shutter
    rng = random.Random(s["seed"])
    phase = [rng.uniform(0, 6.28) for _ in range(5)]
    # Keyframe the camera densely so subframe renders (rolling shutter) follow the path.
    sub = 4
    for k in range((n - 1) * sub + 1):
        t = k / ((n - 1) * sub)
        e, tg, ro = path(s["motion"], t, phase)
        look_at(cam, e, tg, ro)
        f = 1 + k / sub
        cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_euler", frame=f)
    for fc in cam.animation_data.action.fcurves if hasattr(cam.animation_data.action, "fcurves") else []:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    sc.frame_start, sc.frame_end = 1, n
    gt = {"version": 2, "width": W, "height": H, "fps": FPS, "lens": s["lens"], "sensor_width": SENSOR,
          "k1": s["k1"], "k2": s["k2"], "spec": s, "frames": {}}
    tmp = tempfile.mkdtemp(prefix=f"shot_{name}_")
    nrng = np.random.default_rng(s["seed"])
    # Rolling shutter: row y is exposed at time f + rs * (y/H - 0.5); render subframes, blend rows.
    offsets = [0.0] if not s["rs"] else list(np.linspace(-s["rs"] / 2, s["rs"] / 2, 5))
    for f in range(1, n + 1):
        imgs = []
        for o in offsets:
            sc.frame_set(f if f + o < 1 or f + o > n else int(math.floor(f + o)),
                         subframe=0.0 if f + o < 1 or f + o > n else (f + o) % 1.0)
            sc.render.filepath = os.path.join(tmp, "r.png")
            bpy.ops.render.render(write_still=True)
            imgs.append(cv2.imread(sc.render.filepath).astype(np.float32))
        sc.frame_set(f)
        gt["frames"][f] = [list(r) for r in cam.matrix_world]
        if len(imgs) == 1:
            img = imgs[0]
        else:  # per-row linear blend between the two nearest subframe renders
            Ho = imgs[0].shape[0]
            pos = np.linspace(0, len(imgs) - 1, Ho)
            lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, len(imgs) - 1); w = (pos - lo)[:, None, None]
            stack = np.stack(imgs)
            img = stack[lo, np.arange(Ho)] * (1 - w) + stack[hi, np.arange(Ho)] * w
        img = finish_frame(np.clip(img + 0.5, 0, 255).astype(np.uint8), s, maps, nrng)
        cv2.imwrite(os.path.join(tmp, f"f_{f:04d}.png"), img)
    # Bitrates are set for 960x540: keep the bits per pixel at other sizes.
    rate = int(s["bitrate"] * W * H / (960 * 540))
    encode(tmp, n, os.path.join(out_dir, name + ".mp4"), rate)
    with open(os.path.join(out_dir, name + "_gt.json"), "w") as fh:
        json.dump(gt, fh)
    shutil.rmtree(tmp, ignore_errors=True)
    print("SHOT DONE", name, flush=True)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--list" in args:
        for k, v in list(SHOTS.items()) + list(LONG.items()):
            print(f"{k:<18} {v}")
        sys.exit(0)
    out = os.path.abspath(args[0] if args else "shots")
    only = args[1:]
    os.makedirs(out, exist_ok=True)
    for name, spec in list(SHOTS.items()) + list(LONG.items()):
        if (only and name not in only) or (name in LONG and name not in only):
            continue
        if os.path.exists(os.path.join(out, name + "_gt.json")):
            print("SKIP (exists)", name)
            continue
        render_shot(name, spec, out)
