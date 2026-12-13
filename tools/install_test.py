"""Install a built extension zip into a clean Blender profile and check it works.

    BLENDER_USER_RESOURCES=/tmp/profile python tools/install_test.py -- autosolve-0.3.0-linux_x64.zip [movie.mp4]

Run it with a Python that has bpy but not OpenCV, so cv2 can only come from the
package's own wheels. With a movie, it also reads frames through the installed copy.
"""
import sys, os, importlib
import bpy, addon_utils

args = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings()
assert bpy.ops.extensions.package_install_files(filepath=os.path.abspath(args[0]), repo="user_default",
                                                enable_on_install=True) == {"FINISHED"}
name = "bl_ext.user_default.autosolve"
assert addon_utils.check(name) == (True, True), addon_utils.check(name)
assert hasattr(bpy.ops.autosolve, "core_track_solve") and hasattr(bpy.types.Scene, "autosolve")
import cv2
ext_dir = bpy.utils.user_resource("EXTENSIONS")
print("cv2", cv2.__version__, cv2.__file__)
assert os.path.realpath(cv2.__file__).startswith(os.path.realpath(ext_dir)), "cv2 did not come from the package"
if len(args) > 1:
    frames = importlib.import_module(name + ".autosolve.core.frames")
    clip = bpy.data.movieclips.load(os.path.abspath(args[1]))
    r = frames.reader_for_clip(clip)
    n = sum(1 for _ in r)
    print("frames read:", n, "of", r.count)
    assert n == r.count
print("INSTALL TEST PASSED")
