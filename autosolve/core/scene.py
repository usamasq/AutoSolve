# SPDX-License-Identifier: GPL-3.0-or-later
"""Turn Blender's tracking scene into one that renders a believable first frame.

Blender's Setup Tracking Scene leaves the scene at the solve's arbitrary scale (the
camera can sit 0.4 units above a 2-unit cube), drops the cube at the origin whether
or not the camera sees it, and lights it with a point light. This:

- scales the scene so the camera sits at eye height (EYE_HEIGHT) above the floor:
  the solve can't know the real scale, and eye height is right for most handheld
  footage and keeps default-sized objects sensible;
- places a small cube on the floor where the camera looks on the first frame;
- sizes the shadow-catching ground to the floor the camera sees;
- swaps the point light for a sun from behind the camera, so the first render
  shows a shadow;
- renders with Cycles and a transparent film. The shadow catcher is a Cycles
  feature (EEVEE renders it as an opaque grey plane), and with an opaque film the
  render's background hides the footage the compositor puts behind it;
- uses the Standard view transform, so the footage in the render looks as it does
  in the clip.
"""
import math
import numpy as np
from mathutils import Vector, Matrix

EYE_HEIGHT = 1.6   # metres from the floor to the camera, the scene's assumed scale
CUBE_SIZE = 0.5    # metres


def _camera_obj(clip):
    return next(o for o in clip.tracking.objects if o.is_camera)


def bundle_to_world(scene):
    """The matrix that takes a solve's bundle position to world space.

    With a Camera Solver constraint the camera's world matrix is its own transform
    (set by Set Floor, Set Origin and Set Scale) times the solved camera, and the
    bundles live in the same space as the solved cameras."""
    cam = scene.camera
    return cam.matrix_basis.copy() if cam.parent is None else cam.parent.matrix_world @ cam.matrix_basis


def world_bundles(scene, clip):
    M = bundle_to_world(scene)
    return {t.name: M @ Vector(t.bundle) for t in _camera_obj(clip).tracks if t.has_bundle}


def _camera_positions(scene, clip, samples=24):
    """World positions of the solved camera on up to `samples` frames."""
    rec = _camera_obj(clip).reconstruction
    M = bundle_to_world(scene)
    cams = list(rec.cameras)
    step = max(1, len(cams) // samples)
    return [M @ c.matrix for c in cams[::step]]


def set_eye_height(scene, clip, height=EYE_HEIGHT):
    """Scale the scene so the camera's median height above the floor is `height`.

    Returns the scale factor applied, or None if the camera isn't above the floor
    (no floor was found)."""
    zs = sorted(m.translation.z for m in _camera_positions(scene, clip))
    if not zs:
        return None
    h = zs[len(zs) // 2]
    if h <= 1e-6:
        return None
    f = height / h
    cam = scene.camera
    target = cam.parent or cam
    # Scaling about the world origin (the floor's centre) keeps the floor at z = 0.
    target.matrix_basis = Matrix.Scale(f, 4) @ target.matrix_basis
    return f


def _first_spot(scene, clip, floor_pts):
    """Where to put the example cube, and how far it is from the camera.

    The floor point seen on the first solved frame closest to the lower middle of the
    picture: on tracked floor, and in view. Falls back to where the view centre meets
    the floor, then to the floor's centre."""
    from bpy_extras.object_utils import world_to_camera_view
    first = _camera_obj(clip).reconstruction.cameras[0]
    scene.frame_set(first.frame)
    cam = scene.camera
    eye = cam.matrix_world.translation
    best = None
    for p in floor_pts:
        v = world_to_camera_view(scene, cam, Vector(p))
        if 0.1 < v.x < 0.9 and 0.05 < v.y < 0.8 and v.z > 0:
            score = (v.x - 0.5) ** 2 + (v.y - 0.3) ** 2
            if best is None or score < best[0]:
                best = (score, Vector((p[0], p[1], 0)))
    if best:
        spot = best[1]
    else:
        fwd = cam.matrix_world.to_3x3() @ Vector((0, 0, -1))
        if fwd.z < -1e-3 and eye.z > 0:
            spot = eye + fwd * (-eye.z / fwd.z)
            spot.z = 0
        else:
            spot = Vector(np.mean(floor_pts, axis=0)) if len(floor_pts) else Vector((0, 0, 0))
            spot.z = 0
    return spot, (spot - eye).length


def _floor_points(scene, clip, tol=0.05):
    """World positions of solved points lying on the floor (z within tol of 0)."""
    pts = [p for p in world_bundles(scene, clip).values() if abs(p.z) < tol]
    return np.array([tuple(p) for p in pts]) if pts else np.zeros((0, 3))


def finish(scene, clip, floor_found=True):
    """Run after Blender's Setup Tracking Scene. Returns a short description."""
    notes = []
    f = set_eye_height(scene, clip) if floor_found else None
    if f:
        notes.append(f"camera at {EYE_HEIGHT:g} m")
    floor_pts = _floor_points(scene, clip) if f else np.zeros((0, 3))
    look, dist = _first_spot(scene, clip, floor_pts) if f else (Vector((0, 0, 0)), 0.0)
    # Big enough to see: half a metre, or about a tenth of the frame when far away.
    size = max(CUBE_SIZE, 0.08 * dist)

    cube = scene.objects.get("Cube")
    if cube and cube.type == "MESH":
        s = size / max(max(cube.dimensions) / max(max(cube.scale), 1e-9), 1e-9)
        cube.scale = (s, s, s)
        cube.location = (look.x, look.y, size / 2 if f else cube.location.z)
        cube.rotation_euler = (0, 0, 0)

    ground = scene.objects.get("Ground")
    if ground and ground.type == "MESH" and f:
        pts = floor_pts[:, :2] if len(floor_pts) else np.zeros((1, 2))
        span = np.concatenate([pts, [[look.x, look.y]]])
        lo, hi = span.min(0), span.max(0)
        size = max(10.0, 1.5 * float(max(hi - lo)))
        base = max(ground.dimensions.x / max(ground.scale.x, 1e-9), 1e-9)
        ground.scale = (size / base, size / base, 1)
        c = (lo + hi) / 2
        ground.location = (float(c[0]), float(c[1]), 0)

    light = scene.objects.get("Light")
    if light and light.type == "LIGHT" and f:
        light.data.type = "SUN"
        light.data.energy = 3.0
        light.data.angle = math.radians(3)  # soft enough to look real
        # From behind and to the side of the camera, 45 degrees up: shadows fall away
        # from the camera, onto the floor it sees.
        fwd = scene.camera.matrix_world.to_3x3() @ Vector((0, 0, -1))  # first frame (set above)
        heading = math.atan2(fwd.y, fwd.x)
        # A sun shines down its -Z; this Euler sends it along heading - 30 degrees.
        light.rotation_euler = (math.radians(45), 0, heading - math.radians(90 + 30))
        light.location = (look.x, look.y, 4 * EYE_HEIGHT)

    # The footage is composited behind the render, so the render's own background
    # must be transparent (Blender's setup leaves it opaque, hiding the footage).
    scene.render.film_transparent = True
    # Blender's default view transform (AgX) also tone-maps the footage composited
    # behind the render: whites came out grey (99th percentile 230 -> 189 on a Pexels
    # clip) and colours dull, so the render didn't match the shot. Standard passes
    # display-referred footage through unchanged.
    if scene.view_settings.view_transform != "Standard":
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        notes.append("Standard view transform (footage unchanged)")
    if scene.render.engine != "CYCLES":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 64
        scene.cycles.use_denoising = True
        notes.append("Cycles (needed for the shadow catcher)")
    return ", ".join(notes)
