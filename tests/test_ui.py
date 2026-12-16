"""Draw every AutoSolve panel in every state:  python tests/test_ui.py -- shot.mp4

Blender can't show its UI headless, so panels draw into a stand-in layout that checks
what they ask for: every prop must exist on its data, every operator must be
registered, every label must be text. This catches typos and stale property names
that would otherwise only show up as a broken panel in Blender.

Also checks that Auto-Track & Solve matches the scene to the clip (frame range,
frame rate, resolution) without the user doing it.
"""
import os, sys, types, importlib
sys.stdout.reconfigure(encoding="utf-8")  # the star rating, on Windows consoles
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(ROOT)))
import bpy

mp4 = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings()
addon = importlib.import_module(os.path.basename(os.path.abspath(ROOT)))
addon.register()
ui = importlib.import_module(addon.__name__ + ".autosolve.ui")
U = importlib.import_module(addon.__name__ + ".autosolve.core.ui_preview")
drawn = []


class Layout:
    """Accepts what UILayout accepts and checks the references in it."""
    def __getattr__(self, name):
        if name in ("row", "column", "box", "split", "grid_flow", "column_flow"):
            return lambda *a, **k: Layout()
        if name in ("separator", "separator_spacer"):
            return lambda *a, **k: None
        raise AttributeError(f"layout.{name} is not stubbed")

    def label(self, text="", icon="NONE", **k):
        assert isinstance(text, str), text
        drawn.append(text)

    def prop(self, data, name, **k):
        assert name in data.bl_rna.properties, f"{data.bl_rna.identifier} has no property {name!r}"
        drawn.append(f"[{name}]")

    def template_ID(self, data, name, open=None, **k):
        assert name in data.bl_rna.properties, f"{data.bl_rna.identifier} has no property {name!r}"
        if open:
            self.operator(open)
        drawn.append(f"[{name}]")

    def operator(self, idname, **k):
        mod, op = idname.split(".")
        assert op in dir(getattr(bpy.ops, mod)), f"operator {idname} not registered"
        drawn.append(f"<{idname}>")
        return types.SimpleNamespace()


def draw_all(clip, label, space=None):
    drawn.clear()
    ctx = types.SimpleNamespace(edit_movieclip=clip, scene=bpy.context.scene,
                                view_layer=bpy.context.view_layer, area=None, space_data=space)
    for cls in ui.classes:
        if hasattr(cls, "poll") and not cls.poll(ctx):
            continue
        panel = types.SimpleNamespace(layout=Layout())
        if hasattr(cls, "draw_header"):
            cls.draw_header(panel, ctx)
        cls.draw(panel, ctx)
    print(f"{label}: {len(drawn)} items")
    return list(drawn)


settings = bpy.context.scene.autosolve
items = draw_all(None, "no clip")
assert "<clip.open>" in items, items

clip = bpy.data.movieclips.load(mp4)
items = draw_all(clip, "fresh clip")
assert "<autosolve.core_track_solve>" in items
assert "[focal_length]" not in items[:items.index("<autosolve.core_track_solve>") + 1], \
    "the lens must not be in the main flow"

# Masking: the button, the how-to while in mask mode, then the mask in use. The buttons
# work in a real Clip Editor.
assert "<autosolve.mask_edit>" in items
blender_ctx = importlib.import_module(addon.__name__ + ".autosolve.core.blender_ctx")
with blender_ctx.clip_editor(clip):
    space = bpy.context.space_data
    assert bpy.ops.autosolve.mask_edit() == {"FINISHED"}
    assert space.mode == "MASK" and space.mask == clip.autosolve_mask is not None
    items = draw_all(clip, "drawing a mask", space)
    assert "<autosolve.mask_done>" in items and ui.MASK_HINT[0] in items, items
    # Each shape gets the frame it is drawn on, whatever is clicked when. Blender's UI
    # updates after every operator; headless, view_layer.update() stands in for it.
    sc = bpy.context.scene
    frames = lambda: [list(v) for v in clip.autosolve_mask["autosolve_frames"].values()]
    sc.frame_set(12)
    assert bpy.ops.mask.primitive_circle_add() == {"FINISHED"}
    bpy.context.view_layer.update()
    sc.frame_set(20); bpy.context.view_layer.update()  # scrubbing is not drawing
    assert frames() == [[12]], frames()
    sc.frame_set(30)
    bpy.ops.mask.select_all(action="DESELECT")
    assert bpy.ops.mask.primitive_square_add(location=(0.3, 0.3)) == {"FINISHED"}
    bpy.context.view_layer.update()
    assert frames() == [[12, 30]], frames()
    sc.frame_set(50)  # move the circle there: it now belongs to frame 50
    bpy.ops.mask.select_all(action="DESELECT")
    for p in clip.autosolve_mask.layers[0].splines[0].points:
        p.select = True
    bpy.ops.transform.translate(value=(0.05, 0, 0))
    bpy.context.view_layer.update()
    assert frames() == [[50, 30]], frames()
    sc.frame_set(1)
    assert bpy.ops.autosolve.mask_done() == {"FINISHED"} and space.mode == "TRACKING"
    assert frames() == [[50, 30]], frames()
    items = draw_all(clip, "masked", space)
    assert "Masked: 2 things, followed" in items and "<autosolve.mask_clear>" in items, items
    mask = clip.autosolve_mask
    assert bpy.ops.autosolve.mask_edit() == {"FINISHED"} and clip.autosolve_mask == mask  # edits, no new mask
    bpy.ops.autosolve.mask_done()
    assert bpy.ops.autosolve.mask_clear() == {"FINISHED"}
    assert clip.autosolve_mask is None and space.mask is None
    items = draw_all(clip, "mask cleared", space)
    assert "<autosolve.mask_edit>" in items and not any(t.startswith("Masked") for t in items), items

# A solve whose focal length couldn't be measured: the lens is asked for right there.
settings.has_solve = True
settings.solve_warning = "This camera move can't reveal the lens, so 35 mm was assumed."
settings.report_focal_status = "ambiguous"
settings.report_tracks_used, settings.report_tracks_written, settings.report_error = 140, 160, 0.4
settings.report_focal_mm = 35.0
settings.next_steps = "lens"
items = draw_all(clip, "ambiguous focal")
i = items.index(next(t for t in items if t.startswith("This camera move")))
assert "[focal_length]" in items[i:i + 6], items[i:i + 6]

# Every result names its fix and puts the button for it in the message. _show_result
# picks them; the panel draws them, each once.
op = types.SimpleNamespace(report=lambda *a: None)
def result(rep):
    U._show_result(op, bpy.context, clip, rep, 160, 0.0)
    return settings.next_steps, settings.solve_warning
for rep, want in (({"valid": False, "reason": "degenerate", "error": 0, "message": "Only 9 tracks..."}, "mask"),
                  ({"valid": False, "reason": "high_error", "error": 0, "message": "misses..."}, "mask,lens"),
                  ({"valid": False, "reason": "solve_failed", "error": 0, "message": "couldn't..."}, "mask,lens"),
                  ({"valid": True, "error": 1.6, "focal": "measured", "tracks_used": 90}, "mask"),
                  ({"valid": True, "error": 0.3, "focal": "ambiguous", "tracks_used": 90}, "lens"),
                  ({"valid": True, "error": 0.3, "focal": "measured", "tracks_used": 90}, "")):
    steps, text = result(rep)
    assert steps == want and bool(text) == bool(want), (rep, steps, text)
result({"valid": False, "reason": "high_error", "error": 0, "message": "misses..."})
items = draw_all(clip, "failed: mask and lens")
assert items.count("<autosolve.mask_edit>") == 1 and "[focal_length]" in items, items
assert "[focal_known]" in items, items  # else the next run measures the lens again
assert "<autosolve.core_track_solve>" in items  # the big button; no second Track Again
assert items.count("<autosolve.core_track_solve>") == 1, items
result({"valid": True, "error": 0.3, "focal": "ambiguous", "tracks_used": 90})

# A real solve: Step 2 shows the solve summary.
tracks = importlib.import_module(addon.__name__ + ".autosolve.core.tracks")
solve = importlib.import_module(addon.__name__ + ".autosolve.core.solve")
frames = importlib.import_module(addon.__name__ + ".autosolve.core.frames")
snapshot = importlib.import_module(addon.__name__ + ".autosolve.core.snapshot")
state = {}
U._track_worker(frames.reader_for_clip(clip), state)
tracks.write_to_clip(state["result"], clip, prefix="AS", tracking_object=snapshot.camera_object(clip)[1])
settings.has_solve = False
items = draw_all(clip, "tracks, no solve")
assert "<autosolve.solve_tracks>" in items and "<clip.solve_camera>" not in items, items
rep = solve.auto_solve(clip, log=lambda *a: None)
assert rep["valid"], rep
settings.has_solve = True
settings.solve_warning, settings.report_focal_status = "", rep["focal"]
# After a solve, the lens fix solves these tracks again with the lens as entered.
settings.solve_warning, settings.next_steps = "This camera move can't reveal the lens", "lens"
items = draw_all(clip, "solved, lens unknown")
assert "<autosolve.solve_tracks>" in items and "[focal_length]" in items, items
settings.solve_warning, settings.next_steps = "The camera may drift", "mask"
items = draw_all(clip, "solved, drifts")
assert "<autosolve.mask_edit>" in items and "<autosolve.core_track_solve>" in items, items
settings.solve_warning, settings.next_steps = "", ""
items = draw_all(clip, "after solve")
print("   " + " | ".join(items))
assert any(" px" in t for t in items) and "<autosolve.setup_scene>" in items, items
assert not any("markers" in t for t in items), "no leftover classic report"
assert "<autosolve.core_track_solve>" not in items[:items.index("<autosolve.setup_scene>")], \
    "after a solve the next step comes first, Track Again goes under More"

# Scene made: the panel shows the scene tools, with Set Floor in plain sight, and the
# explanations stay in tooltips (a handful of labels, not paragraphs).
with blender_ctx.clip_editor(clip):
    assert bpy.ops.autosolve.setup_scene() == {"FINISHED"}
assert ui.get_workflow_phase(types.SimpleNamespace(
    edit_movieclip=clip, scene=bpy.context.scene, view_layer=bpy.context.view_layer)) == "REFINE"
items = draw_all(clip, "scene ready")
print("   " + " | ".join(items))
for need in ("<autosolve.place>", "<render.render>", "<autosolve.smooth_tracks>"):
    assert need in items, (need, items)
assert items.count("<autosolve.place>") == 7, items  # Floor, Wall and five things to add
labels = [t for t in items if not t.startswith(("<", "["))]
assert len(labels) <= 8, labels

# Plane tracking: Add Plane; then the view switch, Track Plane and the image; with an
# image, Put on Render; once on the render, Render Frame. Camera steps show the camera.
assert "<autosolve.plane_add>" in items and "<autosolve.plane_track>" not in items
with blender_ctx.clip_editor(clip):
    assert bpy.ops.autosolve.plane_add() == {"FINISHED"}
    assert not any(t.select or not t.hide for t in clip.tracking.objects["AutoSolve Planes"].tracks)
items = draw_all(clip, "plane added")
for need in ("<autosolve.plane_view>", "<autosolve.plane_track>", "[image]", "<image.open>",
             "<autosolve.plane_add>"):
    assert need in items, (need, items)
assert "<autosolve.plane_pin>" not in items
clip.tracking.objects.active = clip.tracking.objects[0]
with blender_ctx.clip_editor(clip):
    assert bpy.ops.autosolve.plane_view(planes=True) == {"FINISHED"}
    assert clip.tracking.objects.active.name == "AutoSolve Planes"
    assert bpy.ops.autosolve.plane_view(planes=False) == {"FINISHED"}
    assert clip.tracking.objects.active.is_camera
    bpy.ops.autosolve.plane_view(planes=True)
    assert bpy.ops.autosolve.mask_edit() == {"FINISHED"}  # a camera step: the camera's tracks
    assert clip.tracking.objects.active.is_camera
    bpy.ops.autosolve.mask_done()
plane = clip.tracking.objects["AutoSolve Planes"].plane_tracks[0]
plane.image = bpy.data.images.new("logo", 32, 32)
items = draw_all(clip, "plane with an image")
assert "<autosolve.plane_pin>" in items, items
with blender_ctx.clip_editor(clip):
    assert bpy.ops.autosolve.plane_pin() == {"FINISHED"}
items = draw_all(clip, "plane on the render")
assert "<autosolve.plane_unpin>" in items and items.count("<render.render>") == 2, items
plane.image = bpy.data.images.new("logo 2", 32, 32)  # another image: Put on Render again
assert "<autosolve.plane_pin>" in draw_all(clip, "image changed")
print("   " + " | ".join(items))

# Scene matches the clip.
sc = bpy.context.scene
sc.frame_start, sc.frame_end, sc.render.fps, sc.render.resolution_x = 1, 250, 24, 640
U._sync_scene_to_clip(sc, clip)
assert (sc.frame_start, sc.frame_end) == (clip.frame_start, clip.frame_start + clip.frame_duration - 1)
assert abs(sc.render.fps / sc.render.fps_base - clip.fps) < 0.01, (sc.render.fps, sc.render.fps_base, clip.fps)
assert (sc.render.resolution_x, sc.render.resolution_y) == tuple(clip.size)
assert sc.active_clip == clip
addon.unregister()
print("UI TESTS PASSED")
