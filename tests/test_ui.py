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

    def operator(self, idname, **k):
        mod, op = idname.split(".")
        assert op in dir(getattr(bpy.ops, mod)), f"operator {idname} not registered"
        drawn.append(f"<{idname}>")
        return types.SimpleNamespace()


def draw_all(clip, label):
    drawn.clear()
    ctx = types.SimpleNamespace(edit_movieclip=clip, scene=bpy.context.scene,
                                view_layer=bpy.context.view_layer, area=None)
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

# A solve whose focal length couldn't be measured: the lens is asked for right there.
settings.has_solve = True
settings.solve_warning = "This camera move can't reveal the lens, so 35 mm was assumed."
settings.report_focal_status = "ambiguous"
settings.report_tracks_used, settings.report_tracks_written, settings.report_error = 140, 160, 0.4
settings.report_focal_mm = 35.0
items = draw_all(clip, "ambiguous focal")
i = items.index(next(t for t in items if t.startswith("This camera move")))
assert "[focal_length]" in items[i:i + 6], items[i:i + 6]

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
items = draw_all(clip, "after solve")
print("   " + " | ".join(items))
assert any(" px" in t for t in items) and "<autosolve.setup_scene>" in items, items
assert not any("markers" in t for t in items), "no leftover classic report"
assert "<autosolve.core_track_solve>" not in items[:items.index("<autosolve.setup_scene>")], \
    "after a solve the next step comes first, Track Again goes under More"

# Scene made: the panel shows the scene tools, with Set Floor in plain sight, and the
# explanations stay in tooltips (a handful of labels, not paragraphs).
blender_ctx = importlib.import_module(addon.__name__ + ".autosolve.core.blender_ctx")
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
