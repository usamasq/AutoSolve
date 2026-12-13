"""Render synthetic test shots with a known camera path (ground truth) in Blender (Cycles CPU)."""
import bpy, math, json, os, sys, random
from mathutils import Vector, Euler, Matrix
OUT = sys.argv[sys.argv.index("--")+1] if "--" in sys.argv else "/home/claude/as_dev/shots"
ONLY = sys.argv[sys.argv.index("--")+2:] if "--" in sys.argv else []
W, H, FPS = 960, 540, 24

def emis_mat(name, kind, scale, c1, c2):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); em = nt.nodes.new("ShaderNodeEmission")
    tex = nt.nodes.new({"noise":"ShaderNodeTexNoise","voronoi":"ShaderNodeTexVoronoi","brick":"ShaderNodeTexBrick","checker":"ShaderNodeTexChecker","flat":"ShaderNodeTexNoise"}[kind])
    tex.inputs["Scale"].default_value = scale
    if kind == "noise": tex.inputs["Detail"].default_value = 12
    tc = nt.nodes.new("ShaderNodeTexCoord"); nt.links.new(tc.outputs["Object"], tex.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    if kind == "noise":
        ramp.color_ramp.elements[0].position = 0.38; ramp.color_ramp.elements[1].position = 0.62
    ramp.color_ramp.elements[0].color = (*c1, 1); ramp.color_ramp.elements[1].color = (*c2, 1)
    src = tex.outputs["Fac"] if "Fac" in tex.outputs else tex.outputs[0]
    if kind == "voronoi": src = tex.outputs["Distance"]
    if kind == "flat":
        ramp.color_ramp.elements[0].position = 0.45; ramp.color_ramp.elements[1].position = 0.55
        tex.inputs["Scale"].default_value = 0.3; tex.inputs["Detail"].default_value = 0
    nt.links.new(src, ramp.inputs[0]); nt.links.new(ramp.outputs[0], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs[0])
    return m

def add(prim, loc, scale, mat, rot=(0,0,0)):
    getattr(bpy.ops.mesh, prim)(location=loc, rotation=rot); o = bpy.context.object
    o.scale = scale; bpy.ops.object.transform_apply(scale=True); o.data.materials.append(mat); return o

def build_scene(lowtex=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 6
    sc.cycles.use_denoising = False; sc.cycles.max_bounces = 0
    sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.fps = FPS
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Standard"
    random.seed(7)
    if lowtex:
        flat = emis_mat("flat", "flat", 1, (0.55,0.55,0.52), (0.6,0.6,0.57))
        add("primitive_plane_add", (0,0,0), (30,30,1), flat)
        add("primitive_plane_add", (0,8,4), (30,1,8), flat, rot=(math.pi/2,0,0))
        dots = emis_mat("dots", "voronoi", 1.5, (0.1,0.1,0.1), (0.7,0.7,0.65))
        for i in range(5):
            add("primitive_cube_add", (random.uniform(-4,4), random.uniform(-1,6), 0.3), (0.3,0.3,0.3), dots)
    else:
        ground = emis_mat("ground", "noise", 0.8, (0.15,0.13,0.1), (0.85,0.8,0.7))
        add("primitive_plane_add", (0,0,0), (30,30,1), ground)
        wall = emis_mat("wall", "brick", 0.4, (0.2,0.1,0.08), (0.9,0.85,0.8))
        add("primitive_plane_add", (0,10,4), (30,1,8), wall, rot=(math.pi/2,0,0))
        mats = [emis_mat(f"b{i}", k, s, c1, c2) for i,(k,s,c1,c2) in enumerate([
            ("voronoi",1.5,(0.05,0.1,0.2),(0.8,0.9,1)),("checker",1.5,(0.1,0.1,0.1),(0.95,0.9,0.3)),
            ("noise",2,(0.2,0.05,0.05),(1,0.7,0.6)),("brick",1.2,(0.05,0.2,0.05),(0.7,1,0.7))])]
        for i in range(14):
            sz = random.uniform(0.3,1.2)
            add("primitive_cube_add", (random.uniform(-7,7), random.uniform(-2,8), sz), (sz,sz,sz),
                mats[i%4], rot=(0,0,random.uniform(0,3)))
    cd = bpy.data.cameras.new("cam"); cd.lens = 28; cd.sensor_width = 36; cd.sensor_fit = "HORIZONTAL"
    cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
    return sc, cam

def look_at(cam, eye, target, roll=0.0):
    cam.location = eye
    d = Vector(target) - Vector(eye)
    q = d.to_track_quat("-Z", "Y")
    cam.rotation_euler = (q.to_matrix().to_4x4() @ Matrix.Rotation(roll, 4, "Z")).to_euler()

SHOTS = {
  # name: (frames, lowtex, motion_blur, path(t)->(eye,target,roll))
  "dolly":    (60, False, False, lambda t: ((-3+6*t, -9, 1.7), (0, 2, 0.8), 0)),
  "handheld": (60, False, False, lambda t: ((0.8*math.sin(t*3)+0.05*math.sin(t*41), -10+5*t, 1.6+0.06*math.sin(t*29)), (0.5*math.sin(t*2), 4, 0.9), 0.03*math.sin(t*17))),
  "orbit":    (72, False, False, lambda t: ((9*math.sin(-0.6+1.2*t), -9*math.cos(-0.6+1.2*t), 3.0), (0, 1, 0.5), 0)),
  "tripod":   (60, False, False, lambda t: ((0, -9, 1.6), (6*math.sin(-0.7+1.4*t), 2, 0.8), 0)),
  "blur":     (48, False, True,  lambda t: ((-4+8*t+0.1*math.sin(t*50), -8, 1.7+0.08*math.sin(t*37)), (0, 2, 0.8), 0.04*math.sin(t*23))),
  "lowtex":   (60, True,  False, lambda t: ((-2.5+5*t, -6, 1.6), (0, 4, 1.0), 0)),
}

for name, (n, low, mb, path) in SHOTS.items():
    if ONLY and name not in ONLY: continue
    sc, cam = build_scene(low)
    sc.frame_start, sc.frame_end = 1, n
    sc.render.use_motion_blur = mb
    if mb: sc.render.motion_blur_shutter = 1.0
    gt = {"width": W, "height": H, "fps": FPS, "lens": cam.data.lens, "sensor_width": cam.data.sensor_width, "frames": {}}
    for f in range(1, n+1):
        e, tg, r = path((f-1)/(n-1)); look_at(cam, e, tg, r)
        cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_euler", frame=f)
    for f in range(1, n+1):
        sc.frame_set(f)
        gt["frames"][f] = [list(r) for r in cam.matrix_world]
    d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
    sc.render.filepath = os.path.join(d, "f_####")
    bpy.ops.render.render(animation=True)
    json.dump(gt, open(os.path.join(OUT, name + "_gt.json"), "w"))
    print("SHOT DONE", name, flush=True)
