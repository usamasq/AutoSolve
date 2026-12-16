"""Whole add-on checks, run headless with the PyPI bpy package:  python tests/test_addon.py

- Registers and unregisters the full add-on.
- The add-on has exactly its buttons' operators.
- Nothing cut in 0.3 (classic pipeline, region tools, presets, ONNX Runtime, external worker,
  CoTracker, YOLO, precision solver, pip installer) is left.
- No shipped file imports subprocess, socket or torch.
"""
import ast, os, sys, tomllib
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(ROOT)))

# Static check over everything that ships (the build excludes tests/, tools/, docs/).
FORBIDDEN = {"subprocess", "socket", "torch", "scipy", "ultralytics", "onnxruntime"}
for d, dirs, files in os.walk(os.path.join(ROOT, "autosolve")):
    dirs[:] = [x for x in dirs if x != "__pycache__"]
    for f in files:
        if not f.endswith(".py"):
            continue
        p = os.path.join(d, f)
        for node in ast.walk(ast.parse(open(p, encoding="utf-8").read(), p)):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            bad = {n.split(".")[0] for n in names} & FORBIDDEN
            assert not bad, f"{os.path.relpath(p, ROOT)}:{node.lineno} imports {bad}"
for gone_path in ("worker", "tracker", "clip_state.py", os.path.join("core", "backends", "tap_onnx.py")):
    assert not os.path.exists(os.path.join(ROOT, "autosolve", gone_path)), f"{gone_path} should be gone"

manifest = tomllib.load(open(os.path.join(ROOT, "blender_manifest.toml"), "rb"))
assert not any("onnxruntime" in w for w in manifest["wheels"]), "ONNX Runtime is no longer bundled"
assert manifest["version"] == "0.3.0", manifest["version"]
assert manifest["blender_version_min"] == "5.2.0", manifest["blender_version_min"]

import bpy
import importlib
addon = importlib.import_module(os.path.basename(os.path.abspath(ROOT)))
addon.register()
try:
    ops = set(dir(bpy.ops.autosolve))
    assert ops == {"core_track_solve", "solve_tracks", "setup_scene", "smooth_tracks", "place", "place_add", "place_done",
                   "mask_edit", "mask_done", "mask_clear",
                   "plane_add", "plane_view", "plane_track", "plane_pin", "plane_unpin"}, ops
    gone = {"run_solve", "resolve", "select_high_error", "install_onnx", "check_turbo_status", "detect_python", "install_deps", "start_worker", "stop_worker"} & ops
    assert not gone, gone
    props = set(bpy.types.Scene.bl_rna.properties["autosolve"].fixed_type.properties.keys())
    gone = {"tracking_mode", "use_external_worker", "external_python_path", "installer_state",
            "tracking_backend", "masking_backend", "solving_backend", "tracking_preset",
            "report_pipeline", "solve_error", "point_count"} & props
    assert not gone, gone
    assert not hasattr(bpy.types, "AUTOSOLVE_PT_core_preview"), "Core is the main button now, not a preview panel"
    assert bpy.ops.autosolve.core_track_solve.get_rna_type().name == "Auto-Track & Solve"
finally:
    addon.unregister()
assert "core_track_solve" not in dir(bpy.ops.autosolve)
print("ADDON TESTS PASSED")
