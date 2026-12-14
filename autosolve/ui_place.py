# SPDX-License-Identifier: GPL-3.0-or-later
"""Place on footage: click a surface in the shot, add an object on it.

Runs in a 3D Viewport looking through the solved camera, over the footage. The solved
points are drawn coloured by how well they fit (green, yellow, red); hovering shows a
target lying on the surface under the cursor (core/surface.py fits it from the nearby
points); a click opens a menu of what to put there. ESC or right-click ends the tool.
"""
import math
import numpy as np
import bpy
from bpy.types import Operator, Menu, Panel
from mathutils import Vector, Matrix

from .core import surface, scene as scene_setup

_state = {"fit": None, "names": [], "op": None}

KINDS = [
    ("PLANE", "Plane", "A flat plane on the surface", "MESH_PLANE"),
    ("CUBE", "Cube", "A cube resting on the surface", "MESH_CUBE"),
    ("TEXT", "Text", "Text lying on the surface, reading left to right", "FONT_DATA"),
    ("EMPTY", "Empty", "An empty to parent things to", "EMPTY_AXIS"),
    ("SHADOW", "Shadow Catcher", "A plane that only shows shadows cast on it", "SHADING_RENDERED"),
    ("FLOOR", "Set as Floor", "Make this surface the floor and its centre the origin", "AXIS_TOP"),
    ("WALL", "Set as Wall", "Make this surface a wall", "AXIS_FRONT"),
]


# ── Geometry helpers (also used by the tests) ──────────────────────────────

def camera_view(scene, cam, X):
    """Pixel positions of world points X in the camera's image (y down), the camera's
    position, and a function giving the view ray through an image pixel."""
    from bpy_extras.object_utils import world_to_camera_view
    W = scene.render.resolution_x
    H = scene.render.resolution_y
    screen = np.full((len(X), 2), np.nan)
    for i, p in enumerate(X):
        v = world_to_camera_view(scene, cam, Vector(p))
        if v.z > 0 and 0 <= v.x <= 1 and 0 <= v.y <= 1:
            screen[i] = (v.x * W, (1 - v.y) * H)
    M = cam.matrix_world
    eye = np.array(M.translation)
    tr, br, bl, tl = [M @ c for c in cam.data.view_frame(scene=scene)]

    def ray_at(px):
        u, v = px[0] / W, 1 - px[1] / H
        p = bl + (br - bl) * u + (tl - bl) * v
        return np.array(p) - eye
    return screen, eye, ray_at


def _collection(scene, name):
    """Blender's tracking setup puts CG in 'foreground' and the shadow catcher in
    'background'; fall back to the scene's own collection."""
    for c in scene.collection.children:
        if c.name.startswith(name):
            return c
    return scene.collection


def _plane_mesh(name):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
    return me


def _cube_mesh(name):
    v = [(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]
    f = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    return me


def add_object(context, kind, fit, size=None):
    """Create a `kind` object on the fitted surface. Returns it (None for FLOOR/WALL)."""
    scene = context.scene
    cam = scene.camera
    right = np.array(cam.matrix_world.to_3x3().col[0]) if cam else np.array([1.0, 0, 0])
    rot = Matrix(surface.orientation(fit["normal"], right).tolist()).to_4x4()
    # Big enough to see, small enough to sit on the patch the points cover.
    s = size or max(0.25, min(fit["size"], 2.0))
    loc = Vector(fit["location"])
    n = Vector(fit["normal"])
    if kind == "PLANE":
        obj = bpy.data.objects.new("Plane", _plane_mesh("Plane"))
        scale = s
    elif kind == "SHADOW":
        obj = bpy.data.objects.new("Shadow Catcher", _plane_mesh("Shadow Catcher"))
        obj.is_shadow_catcher = True
        scale = 2 * s
    elif kind == "CUBE":
        obj = bpy.data.objects.new("Cube", _cube_mesh("Cube"))
        scale = s / 2
        loc = loc + n * scale  # resting on the surface, not sunk into it
    elif kind == "TEXT":
        cu = bpy.data.curves.new("Text", type="FONT")
        cu.body = "Text"
        cu.align_x, cu.align_y = "CENTER", "CENTER"
        obj = bpy.data.objects.new("Text", cu)
        scale = s
        loc = loc + n * 0.001 * s  # just above, so it doesn't flicker into the surface
    elif kind == "EMPTY":
        obj = bpy.data.objects.new("Empty", None)
        obj.empty_display_type = "ARROWS"
        scale = s / 2
    else:
        return None
    obj.matrix_world = Matrix.Translation(loc) @ rot @ Matrix.Scale(scale, 4)
    _collection(scene, "background" if kind == "SHADOW" else "foreground").objects.link(obj)
    for o in context.selected_objects if hasattr(context, "selected_objects") else []:
        o.select_set(False)
    if context.view_layer.objects.get(obj.name):
        obj.select_set(True)
        context.view_layer.objects.active = obj
    return obj


def set_surface(context, clip, names, plane):
    """Set Floor or Set Wall (plane: 'FLOOR'/'WALL') from tracks on the surface, with
    their centre as the origin for a floor. Needs the clip's tracks by name."""
    from .core.blender_ctx import clip_editor
    from .core.snapshot import camera_object
    obj = camera_object(clip)[1]
    clip.tracking.active_object_index = list(clip.tracking.objects).index(obj)
    pts = {t.name: np.array(t.bundle) for t in obj.tracks if t.name in names and t.has_bundle}
    if len(pts) < 3:
        return False
    # The three most spread points define the plane.
    keys = list(pts)
    P = np.array([pts[k] for k in keys])
    i = int(np.argmax(np.linalg.norm(P - P.mean(0), axis=1)))
    j = int(np.argmax(np.linalg.norm(P - P[i], axis=1)))
    line = (P[j] - P[i]) / max(np.linalg.norm(P[j] - P[i]), 1e-12)
    off = (P - P[i]) - np.outer((P - P[i]) @ line, line)
    k = int(np.argmax(np.linalg.norm(off, axis=1)))
    with clip_editor(clip):
        for t in obj.tracks:
            t.select = t.name in (keys[i], keys[j], keys[k])
        bpy.ops.clip.set_plane(plane=plane)
        if plane == "FLOOR":
            for t in obj.tracks:
                t.select = t.name in pts
            bpy.ops.clip.set_origin()
        for t in obj.tracks:
            t.select = False
    return True


# ── The tool ───────────────────────────────────────────────────────────────

def _clip(context):
    clip = context.scene.active_clip
    if clip is None:
        return None
    from .core.snapshot import camera_object
    return clip if camera_object(clip)[1].reconstruction.is_valid else None


def _draw(op, context):
    import gpu
    from gpu_extras.batch import batch_for_shader
    if context.region != op.region:
        return
    sh = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    screen = op.screen_px()
    # Points: squares coloured by each track's reprojection error.
    groups = {(0.2, 0.9, 0.3, 0.9): [], (1.0, 0.8, 0.1, 0.9): [], (1.0, 0.25, 0.2, 0.9): []}
    keys = list(groups)
    for (x, y), e in zip(screen, op.errors):
        if not np.isfinite(x):
            continue
        g = keys[0] if e < 0.5 else keys[1] if e < 1.5 else keys[2]
        r = 2.5
        groups[g] += [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y - r), (x + r, y + r), (x - r, y + r)]
    for color, tris in groups.items():
        if tris:
            sh.uniform_float("color", color)
            batch_for_shader(sh, "TRIS", {"pos": tris}).draw(sh)
    fit = _state["fit"]
    if fit is not None:
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        rot = surface.orientation(fit["normal"], np.array(op.right))
        c, x, y, n = np.array(fit["location"]), rot[:, 0], rot[:, 1], rot[:, 2]
        rad = max(fit["size"], 1e-3) * 0.6
        pts = []
        for ring in (1.0, 0.5):
            loop = [location_3d_to_region_2d(op.region, op.rv3d, Vector(c + rad * ring * (math.cos(a) * x + math.sin(a) * y)))
                    for a in np.linspace(0, 2 * math.pi, 33)]
            if all(p is not None for p in loop):
                for a, b in zip(loop[:-1], loop[1:]):
                    pts += [a[:], b[:]]
        base = location_3d_to_region_2d(op.region, op.rv3d, Vector(c))
        tip = location_3d_to_region_2d(op.region, op.rv3d, Vector(c + n * rad))
        if base and tip:
            pts += [base[:], tip[:]]
        if pts:
            gpu.state.line_width_set(2.0)
            sh.uniform_float("color", (0.3, 0.8, 1.0, 1.0))
            batch_for_shader(sh, "LINES", {"pos": pts}).draw(sh)
            gpu.state.line_width_set(1.0)
    gpu.state.blend_set("NONE")


def _view3d(context):
    for area in context.window.screen.areas:
        if area.type == "VIEW_3D":
            return area, next(r for r in area.regions if r.type == "WINDOW")
    return None, None


class AUTOSOLVE_OT_place(Operator):
    bl_idname = "autosolve.place"
    bl_label = "Place Objects"
    bl_description = ("Click a surface in the shot to put a plane, cube, text, empty or shadow "
                      "catcher on it, or make it the floor or a wall. Works in a 3D Viewport "
                      "through the tracked camera. ESC or right-click to finish")

    @classmethod
    def poll(cls, context):
        return context.scene.camera is not None and _clip(context) is not None

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            area, region = _view3d(context)
            if area is None:
                self.report({"WARNING"}, "Open a 3D Viewport (for example in the Layout workspace) "
                                         "and press Place Objects there")
                return {"CANCELLED"}
            with context.temp_override(area=area, region=region):
                return bpy.ops.autosolve.place("INVOKE_DEFAULT")
        self.area, self.region = context.area, context.region
        self.rv3d = context.region_data
        self.rv3d.view_perspective = "CAMERA"
        clip = _clip(context)
        from .core.snapshot import camera_object
        obj = camera_object(clip)[1]
        pts = scene_setup.world_bundles(context.scene, clip)
        self.names = list(pts)
        self.X = np.array([tuple(pts[n]) for n in self.names]) if pts else np.zeros((0, 3))
        err = {t.name: t.average_error for t in obj.tracks}
        self.errors = [err.get(n, 0.0) for n in self.names]
        self.right = tuple(context.scene.camera.matrix_world.to_3x3().col[0])
        _state.update(fit=None, names=[], op=self)
        self.handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (self, context), "WINDOW", "POST_PIXEL")
        context.window_manager.modal_handler_add(self)
        context.workspace.status_text_set("Place Objects: click a surface  ·  ESC / right-click: done")
        self.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def screen_px(self):
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        out = np.full((len(self.X), 2), np.nan)
        for i, p in enumerate(self.X):
            q = location_3d_to_region_2d(self.region, self.rv3d, Vector(p))
            if q is not None:
                out[i] = q[:]
        return out

    def _fit(self, mx, my):
        from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
        eye = np.array(region_2d_to_origin_3d(self.region, self.rv3d, (mx, my)))
        ray = np.array(region_2d_to_vector_3d(self.region, self.rv3d, (mx, my)))
        fit = surface.fit_at(self.X, self.screen_px(), (mx, my), eye, ray)
        if fit is not None:
            fit["names"] = [self.names[i] for i in fit["inliers"]]
        return fit

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            return self._finish(context)
        mx, my = event.mouse_x - self.region.x, event.mouse_y - self.region.y
        inside = 0 <= mx < self.region.width and 0 <= my < self.region.height
        if event.type == "MOUSEMOVE":
            self.right = tuple(context.scene.camera.matrix_world.to_3x3().col[0])
            _state["fit"] = self._fit(mx, my) if inside else None
            self.area.tag_redraw()
            return {"RUNNING_MODAL"} if inside else {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS" and inside:
            if _state["fit"] is None:
                self.report({"INFO"}, "Not enough tracked points here: try a spot with more points")
                return {"RUNNING_MODAL"}
            bpy.ops.wm.call_menu(name=AUTOSOLVE_MT_place.bl_idname)
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}  # navigation, frame changes, playback

    def _finish(self, context):
        bpy.types.SpaceView3D.draw_handler_remove(self.handle, "WINDOW")
        context.workspace.status_text_set(None)
        _state.update(fit=None, op=None)
        self.area.tag_redraw()
        return {"FINISHED"}


class AUTOSOLVE_OT_place_add(Operator):
    bl_idname = "autosolve.place_add"
    bl_label = "Add Here"
    bl_description = "Add this to the surface under the cursor"
    bl_options = {"REGISTER", "UNDO"}

    kind: bpy.props.EnumProperty(items=[k[:3] for k in KINDS])

    @classmethod
    def poll(cls, context):
        return _state.get("fit") is not None

    def execute(self, context):
        fit = _state["fit"]
        if self.kind in {"FLOOR", "WALL"}:
            clip = _clip(context)
            if clip is None or not set_surface(context, clip, fit["names"], self.kind):
                self.report({"WARNING"}, "Not enough solved points on this surface")
                return {"CANCELLED"}
            op = _state.get("op")
            if op is not None:  # the points moved with the scene: read them again
                pts = scene_setup.world_bundles(context.scene, clip)
                op.names = list(pts)
                op.X = np.array([tuple(pts[n]) for n in op.names])
            _state["fit"] = None
            self.report({"INFO"}, "Floor set" if self.kind == "FLOOR" else "Wall set")
            return {"FINISHED"}
        obj = add_object(context, self.kind, fit)
        self.report({"INFO"}, f"Added {obj.name}")
        return {"FINISHED"}


class AUTOSOLVE_MT_place(Menu):
    bl_idname = "AUTOSOLVE_MT_place"
    bl_label = "Place Here"

    def draw(self, context):
        layout = self.layout
        for i, (kind, name, _desc, icon) in enumerate(KINDS):
            if kind == "FLOOR":
                layout.separator()
            layout.operator(AUTOSOLVE_OT_place_add.bl_idname, text=name, icon=icon).kind = kind


class AUTOSOLVE_PT_place_view3d(Panel):
    bl_label = "AutoSolve"
    bl_idname = "AUTOSOLVE_PT_place_view3d"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "AutoSolve"

    @classmethod
    def poll(cls, context):
        return context.scene.camera is not None and _clip(context) is not None

    def draw(self, context):
        col = self.layout.column()
        col.scale_y = 1.5
        col.operator(AUTOSOLVE_OT_place.bl_idname, icon="RESTRICT_SELECT_OFF")
        sub = self.layout.column(align=True)
        sub.scale_y = 0.8
        sub.label(text="Click a surface in the shot", icon="INFO")
        sub.label(text="to put something on it.", icon="BLANK1")


classes = (AUTOSOLVE_OT_place, AUTOSOLVE_OT_place_add, AUTOSOLVE_MT_place, AUTOSOLVE_PT_place_view3d)


def register():
    for c in classes:
        bpy.utils.register_class(c)


def unregister():
    _state.update(fit=None, op=None)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
