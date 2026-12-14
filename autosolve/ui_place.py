# SPDX-License-Identifier: GPL-3.0-or-later
"""Place on footage: click a surface in the shot, add an object on it.

Runs over the footage in the Clip Editor (where the user already is), or in a 3D
Viewport looking through the solved camera. The user picks what to place first (a
button in the panel: Set Floor, Cube, Text...), then hovers the shot: the solved
points are drawn coloured by how well they fit (green, yellow, red), a target lies on
the surface under the cursor (core/surface.py fits it from the nearby points) and a
label next to the cursor says what a click will do. One click does it and ends the
tool; Shift+click keeps it going. No menu: one opened on the click picked whatever
was under the cursor when the button came up. Objects placed are outlined over the
footage, since the Clip Editor doesn't show 3D objects. ESC or right-click ends it.
"""
import math
import numpy as np
import bpy
from bpy.types import Operator, Panel
from mathutils import Vector, Matrix

from .core import surface, lens, scene as scene_setup

_state = {"fit": None, "names": [], "op": None}

KINDS = [
    ("PLANE", "Plane", "A flat plane on the surface", "MESH_PLANE"),
    ("CUBE", "Cube", "A cube resting on the surface", "MESH_CUBE"),
    ("TEXT", "Text", "Text lying on the surface, reading left to right", "FONT_DATA"),
    ("EMPTY", "Empty", "An empty to parent things to", "EMPTY_AXIS"),
    ("SHADOW", "Shadow Catcher", "A plane that only shows shadows cast on it", "SHADING_RENDERED"),
    ("FLOOR", "Set Floor", "Click the ground in the shot: it becomes the floor, centred there", "AXIS_TOP"),
    ("WALL", "Set Wall", "Click a wall in the shot: it becomes the scene's back wall (X axis along it)", "AXIS_FRONT"),
]
KIND_NAMES = {k: name for k, name, _d, _i in KINDS}
KIND_ICONS = {k: icon for k, _n, _d, icon in KINDS}


def active_kind():
    """What the running Place tool will place, or None when it isn't running."""
    op = _state.get("op")
    return getattr(op, "kind", None) if op is not None else None


def hint(kind):
    if kind == "FLOOR":
        return "Click the ground in the shot"
    if kind == "WALL":
        return "Click a wall in the shot"
    return f"Click in the shot to add a {KIND_NAMES[kind]}"


# ── Adding things (also used by the tests) ─────────────────────────────────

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


# ── Where the tool runs: the Clip Editor or a 3D Viewport ──────────────────

def _region(area):
    return next(r for r in area.regions if r.type == "WINDOW")


class _ClipView:
    """Over the footage in the Clip Editor. Points go through the solved camera and the
    lens distortion to footage pixels, then through the editor's pan and zoom."""
    kind = "CLIP_EDITOR"

    def __init__(self, area):
        self.area, self.region, self.space = area, _region(area), area.spaces.active

    def _camera(self, context, clip):
        return lens.from_blender(context.scene, clip, undistorted=self.space.clip_user.use_render_undistorted)

    def project(self, context, clip, X):
        W, H = clip.size
        q = self._camera(context, clip).project(X) / (W, H)
        out = np.full((len(q), 2), np.nan)
        v2d = self.region.view2d
        for i, (u, v) in enumerate(q):
            if 0 <= u <= 1 and 0 <= v <= 1:
                out[i] = v2d.view_to_region(float(u), float(v), clip=False)
        return out

    def ray(self, context, clip, mx, my):
        u, v = self.region.view2d.region_to_view(mx, my)
        W, H = clip.size
        cam = self._camera(context, clip)
        return cam.eye, cam.ray((u * W, v * H))


class _View3D:
    """A 3D Viewport looking through the scene camera."""
    kind = "VIEW_3D"

    def __init__(self, area):
        self.area, self.region = area, _region(area)
        self.rv3d = self.area.spaces.active.region_3d

    def project(self, context, clip, X):
        from bpy_extras.view3d_utils import location_3d_to_region_2d
        out = np.full((len(X), 2), np.nan)
        for i, p in enumerate(X):
            q = location_3d_to_region_2d(self.region, self.rv3d, Vector(p))
            if q is not None:
                out[i] = q[:]
        return out

    def ray(self, context, clip, mx, my):
        from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d
        eye = np.array(region_2d_to_origin_3d(self.region, self.rv3d, (mx, my)))
        return eye, np.array(region_2d_to_vector_3d(self.region, self.rv3d, (mx, my)))


def _clip_shown(area):
    sp = area.spaces.active
    return area.type == "CLIP_EDITOR" and sp.view == "CLIP" and sp.clip is not None


def _pick_view(context):
    """The editor the tool was started from if it can show the shot, else the Clip
    Editor on screen, else a 3D Viewport."""
    here = context.area
    if here is not None and (_clip_shown(here) or here.type == "VIEW_3D"):
        return _ClipView(here) if here.type == "CLIP_EDITOR" else _View3D(here)
    areas = list(context.window.screen.areas) if context.window else []
    for a in areas:
        if _clip_shown(a):
            return _ClipView(a)
    for a in areas:
        if a.type == "VIEW_3D":
            return _View3D(a)
    return None


# ── The tool ───────────────────────────────────────────────────────────────

def _clip(context):
    sp = context.space_data
    clip = getattr(sp, "clip", None) if sp is not None and sp.type == "CLIP_EDITOR" else None
    clip = clip or context.scene.active_clip
    if clip is None:
        return None
    from .core.snapshot import camera_object
    return clip if camera_object(clip)[1].reconstruction.is_valid else None


ERROR_COLORS = ((0.5, (0.2, 0.9, 0.3, 0.9)), (1.5, (1.0, 0.8, 0.1, 0.9)), (1e9, (1.0, 0.25, 0.2, 0.9)))
TARGET = (0.3, 0.8, 1.0, 1.0)
PLACED = (1.0, 1.0, 1.0, 0.8)
BOX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))


def _segments(q, pairs):
    """Line segments between projected points, skipping any with an end off screen."""
    out = []
    for a, b in pairs:
        if np.isfinite(q[a, 0]) and np.isfinite(q[b, 0]):
            out += [tuple(q[a]), tuple(q[b])]
    return out


def _draw(op, context):
    import gpu
    from gpu_extras.batch import batch_for_shader
    if context.region != op.view.region:
        return
    clip = op.get_clip()
    if clip is None:
        return
    sh = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")

    def lines(pts, color, width=2.0):
        if pts:
            gpu.state.line_width_set(width)
            sh.uniform_float("color", color)
            batch_for_shader(sh, "LINES", {"pos": pts}).draw(sh)
            gpu.state.line_width_set(1.0)

    # Points: squares coloured by each track's reprojection error.
    screen = op.view.project(context, clip, op.X) if len(op.X) else np.zeros((0, 2))
    for limit, color in ERROR_COLORS:
        tris = []
        lo = max((l for l, _ in ERROR_COLORS if l < limit), default=-1)
        for (x, y), e in zip(screen, op.errors):
            if np.isfinite(x) and lo <= e < limit:
                r = 2.5
                tris += [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y - r), (x + r, y + r), (x - r, y + r)]
        if tris:
            sh.uniform_float("color", color)
            batch_for_shader(sh, "TRIS", {"pos": tris}).draw(sh)

    # What was placed: outlines, since the Clip Editor doesn't draw 3D objects.
    if op.view.kind == "CLIP_EDITOR":
        segs = []
        for name in op.placed:
            obj = bpy.data.objects.get(name)
            if obj is None or obj.name not in context.scene.objects:
                continue
            M = np.array(obj.matrix_world)
            if obj.type == "EMPTY":
                local = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1.0]])
                pairs = ((0, 1), (2, 3), (4, 5))
            else:
                local = np.array([tuple(c) for c in obj.bound_box])
                pairs = BOX_EDGES
            world = local @ M[:3, :3].T + M[:3, 3]
            segs += _segments(op.view.project(context, clip, world), pairs)
        lines(segs, PLACED, 1.5)

    # The target: two rings on the surface and its normal.
    fit = _state["fit"]
    if fit is not None:
        rot = surface.orientation(fit["normal"], op.right(context))
        c, x, y, n = np.array(fit["location"]), rot[:, 0], rot[:, 1], rot[:, 2]
        rad = max(fit["size"], 1e-3) * 0.6
        a = np.linspace(0, 2 * math.pi, 33)
        ring = np.vstack([c + rad * k * (np.outer(np.cos(a), x) + np.outer(np.sin(a), y)) for k in (1.0, 0.5)]
                         + [c[None], (c + n * rad)[None]])
        q = op.view.project(context, clip, ring)
        pairs = [(i, i + 1) for k in (0, 33) for i in range(k, k + 32)] + [(66, 67)]
        lines(_segments(q, pairs), TARGET)
    gpu.state.blend_set("NONE")
    _draw_cursor_label(op, fit)


def _draw_cursor_label(op, fit):
    """Next to the cursor: what a click will do, or why it won't."""
    import blf
    if op.mouse is None:
        return
    if fit is None:
        text, color = "No tracked points here", (1.0, 0.45, 0.4, 1.0)
    elif op.kind in {"FLOOR", "WALL"}:
        text, color = f"Click: {'floor' if op.kind == 'FLOOR' else 'wall'} here", TARGET
    else:
        text, color = f"Click: add {KIND_NAMES[op.kind]}", TARGET
    size = 13 * bpy.context.preferences.system.ui_scale
    font = 0
    blf.size(font, size)
    blf.enable(font, blf.SHADOW)
    blf.shadow(font, 5, 0.0, 0.0, 0.0, 0.9)
    blf.shadow_offset(font, 1, -1)
    blf.color(font, *color)
    blf.position(font, op.mouse[0] + 18, op.mouse[1] - 22, 0)
    blf.draw(font, text)
    blf.disable(font, blf.SHADOW)


class AUTOSOLVE_OT_place(Operator):
    bl_idname = "autosolve.place"
    bl_label = "Place in the Shot"
    bl_description = ("Then click in the shot: AutoSolve finds the surface there from the tracked "
                      "points. Shift+click to keep going, ESC to stop")

    kind: bpy.props.EnumProperty(items=[k[:3] for k in KINDS], default="CUBE")

    @classmethod
    def description(cls, context, props):
        desc = next(d for k, _n, d, _i in KINDS if k == props.kind)
        return f"{desc}. {cls.bl_description}" if props.kind not in {"FLOOR", "WALL"} else desc

    @classmethod
    def poll(cls, context):
        return context.scene.camera is not None and _clip(context) is not None

    def get_clip(self):
        # By name: undo replaces Blender's data, so a kept reference could go stale.
        return bpy.data.movieclips.get(self.clip_name)

    def right(self, context):
        return np.array(context.scene.camera.matrix_world.to_3x3().col[0])

    def read_points(self, context):
        clip = self.get_clip()
        from .core.snapshot import camera_object
        pts = scene_setup.world_bundles(context.scene, clip)
        self.names = list(pts)
        self.X = np.array([tuple(pts[n]) for n in self.names]) if pts else np.zeros((0, 3))
        err = {t.name: t.average_error for t in camera_object(clip)[1].tracks}
        self.errors = [err.get(n, 0.0) for n in self.names]

    def invoke(self, context, event):
        running = _state.get("op")
        if running is not None:
            # Already placing: another button just changes what a click places.
            running.kind = self.kind
            running.view.area.tag_redraw()
            _status(context, running.kind)
            return {"FINISHED"}
        view = _pick_view(context)
        if view is None:
            self.report({"WARNING"}, "Show the shot in a Clip Editor (or open a 3D Viewport) and try again")
            return {"CANCELLED"}
        if view.kind == "CLIP_EDITOR" and view.space.show_stable:
            self.report({"WARNING"}, "Turn off Show Stable in the Clip Editor's view settings to place objects")
            return {"CANCELLED"}
        self.view = view
        self.clip_name = _clip(context).name
        self.placed = []
        self.mouse = None
        self.done = False
        if view.kind == "VIEW_3D":
            view.rv3d.view_perspective = "CAMERA"
        self.read_points(context)
        _state.update(fit=None, names=[], op=self)
        space = bpy.types.SpaceClipEditor if view.kind == "CLIP_EDITOR" else bpy.types.SpaceView3D
        self.handle = (space, space.draw_handler_add(_draw, (self, context), "WINDOW", "POST_PIXEL"))
        with context.temp_override(area=view.area, region=view.region):
            context.window_manager.modal_handler_add(self)
        _status(context, self.kind)
        view.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def _fit(self, context, mx, my):
        clip = self.get_clip()
        self.read_points(context)  # cheap, and right after an undo or Set Floor
        if len(self.X) < surface.MIN_POINTS:
            return None
        eye, ray = self.view.ray(context, clip, mx, my)
        fit = surface.fit_at(self.X, self.view.project(context, clip, self.X), (mx, my), eye, ray)
        if fit is not None:
            fit["names"] = [self.names[i] for i in fit["inliers"]]
        return fit

    def modal(self, context, event):
        if self.get_clip() is None or self.done:
            return self._finish(context)
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            return self._finish(context)
        region = self.view.region
        mx, my = event.mouse_x - region.x, event.mouse_y - region.y
        inside = 0 <= mx < region.width and 0 <= my < region.height
        if event.type == "MOUSEMOVE":
            self.mouse = (mx, my) if inside else None
            _state["fit"] = self._fit(context, mx, my) if inside else None
            self.view.area.tag_redraw()
            return {"RUNNING_MODAL"} if inside else {"PASS_THROUGH"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS" and inside:
            if _state["fit"] is None:
                self.report({"WARNING"}, "No tracked points there: try a spot with more points")
                return {"RUNNING_MODAL"}
            bpy.ops.autosolve.place_add(kind=self.kind)  # an operator, so it's one undo step
            if not event.shift:
                return self._finish(context)
            _state["fit"] = self._fit(context, mx, my)
            self.view.area.tag_redraw()
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}  # pan, zoom, frame changes, playback

    def _finish(self, context):
        _remove_draw(self)
        context.workspace.status_text_set(None)
        _state.update(fit=None, op=None)
        self.view.area.tag_redraw()
        _redraw_panels(context)
        return {"FINISHED"}


def _remove_draw(op):
    handle, op.handle = getattr(op, "handle", None), None
    if handle is not None:
        space, h = handle
        try:
            space.draw_handler_remove(h, "WINDOW")
        except (ValueError, RuntimeError):
            pass  # already gone


def _stop_running():
    """End a running tool from outside it. Opening another file drops the tool's event
    handler but not its drawing: without this the panel kept showing the tool as
    running and its buttons did nothing until Blender restarted."""
    op = _state.get("op")
    if op is not None:
        _remove_draw(op)
        op.done = True
    _state.update(fit=None, op=None)


@bpy.app.handlers.persistent
def _on_load(*_args):
    _stop_running()


def _status(context, kind):
    context.workspace.status_text_set(f"{hint(kind)}  ·  Shift+click: keep going  ·  ESC: stop")
    _redraw_panels(context)


def _redraw_panels(context):
    for a in (context.window.screen.areas if context.window else []):
        if a.type in {"CLIP_EDITOR", "VIEW_3D"}:
            a.tag_redraw()


class AUTOSOLVE_OT_place_done(Operator):
    bl_idname = "autosolve.place_done"
    bl_label = "Done"
    bl_description = "Stop placing (ESC or right-click in the shot does the same)"

    def execute(self, context):
        op = _state.get("op")
        if op is not None:
            op.done = True  # the tool ends on its next event
            op.view.area.tag_redraw()
        _state.update(fit=None)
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
        op = _state.get("op")
        if self.kind in {"FLOOR", "WALL"}:
            clip = op.get_clip() if op is not None else _clip(context)
            cam = context.scene.camera
            before = cam.matrix_world.copy()
            if clip is None or not set_surface(context, clip, fit["names"], self.kind):
                self.report({"WARNING"}, "Not enough solved points on this surface")
                return {"CANCELLED"}
            if op is not None:
                # Blender moves the camera, not the objects: move what was placed along,
                # so it stays where it was on the footage.
                context.view_layer.update()
                T = cam.matrix_world @ before.inverted()
                for name in op.placed:
                    obj = bpy.data.objects.get(name)
                    if obj is not None:
                        obj.matrix_world = T @ obj.matrix_world
                op.read_points(context)
            _state["fit"] = None
            self.report({"INFO"}, "Floor set" if self.kind == "FLOOR" else "Wall set")
            return {"FINISHED"}
        obj = add_object(context, self.kind, fit)
        if op is not None:
            op.placed.append(obj.name)
        self.report({"INFO"}, f"Added {obj.name}: press F12 to render")
        return {"FINISHED"}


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
        from .ui import draw_scene_tools
        draw_scene_tools(self.layout, context)


classes = (AUTOSOLVE_OT_place, AUTOSOLVE_OT_place_done, AUTOSOLVE_OT_place_add, AUTOSOLVE_PT_place_view3d)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.app.handlers.load_pre.append(_on_load)


def unregister():
    if _on_load in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load)
    _stop_running()
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
