"""Frame reading must match what Blender shows, frame for frame:  python tests/test_frames.py -- shot.mp4

Blender's compositor renders the clip at a scene frame (ground truth); reader_for_clip()
must return the same image for that clip frame. Covers movie frame offsets, sequences
opened from a middle file, sequence offsets, EXR and DPX sequences (OpenCV can't read
them; Blender's imbuf does), a gap in a sequence, and the frame-count check.
Needs a GPU context for rendering (on headless Linux: Mesa, e.g. apt install libegl1
libgl1-mesa-dri).
"""
import sys, os, tempfile, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import cv2
import bpy
from autosolve.core import frames as F, ui_preview as U
from autosolve.core.tracks import TrackSet

mp4 = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings()
sc = bpy.context.scene
tmp = tempfile.mkdtemp(prefix="as_frames_")

# Source frames, and sequences in several formats with VFX-style numbering (1001...).
cap = cv2.VideoCapture(mp4)
src = []
while len(src) < 24:
    ok, im = cap.read()
    if not ok:
        break
    src.append(im)
H, W = src[0].shape[:2]
for k, im in enumerate(src):
    cv2.imwrite(os.path.join(tmp, f"png.{1001 + k:04d}.png"), im)


def write_blender_seq(fmt, ext, n=12):
    for k in range(n):
        rgb = src[k][::-1, :, ::-1].astype(np.float32) / 255.0  # Blender: bottom-up RGB
        lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        px = np.dstack([lin if fmt == "OPEN_EXR" else rgb, np.ones((H, W, 1), np.float32)])
        img = bpy.data.images.new("w", W, H, alpha=True, float_buffer=(fmt == "OPEN_EXR"))
        img.pixels.foreach_set(px.ravel())
        img.filepath_raw = os.path.join(tmp, f"{ext}.{1001 + k:04d}.{ext}")
        img.file_format = fmt
        img.save()
        bpy.data.images.remove(img)


write_blender_seq("OPEN_EXR", "exr")
write_blender_seq("DPX", "dpx")
assert cv2.imread(os.path.join(tmp, "exr.1001.exr")) is None, "OpenCV reads EXR here; the imbuf path isn't tested"

# Ground truth: Blender's compositor output for the clip.
sc.render.engine = "CYCLES"; sc.cycles.samples = 1; sc.cycles.device = "CPU"
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
sc.render.image_settings.file_format = "PNG"
sc.view_settings.view_transform = "Standard"
sc.render.use_compositing = True


def blender_shows(clip, clip_frame):
    ng = bpy.data.node_groups.new("probe", "CompositorNodeTree")
    sc.compositing_node_group = ng
    node = ng.nodes.new("CompositorNodeMovieClip"); node.clip = clip
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    ng.links.new(node.outputs["Image"], ng.nodes.new("NodeGroupOutput").inputs[0])
    sc.frame_set(clip_frame + clip.frame_start - 1)
    sc.render.filepath = os.path.join(tmp, "probe.png")
    bpy.ops.render.render(write_still=True)
    bpy.data.node_groups.remove(ng)
    return cv2.imread(sc.render.filepath, cv2.IMREAD_GRAYSCALE).astype(np.float32)


def check(name, clip, frames=(1, 2, 9)):
    reader = F.reader_for_clip(clip)
    got = dict(reader)
    assert len(got) == clip.frame_duration - abs(clip.frame_offset), (name, len(got), clip.frame_duration)
    for f in frames:
        truth = blender_shows(clip, f)
        diffs = {i: np.abs(img.astype(np.float32) - truth).mean() for i, img in got.items()}
        best = min(diffs, key=diffs.get)
        assert best == f - 1 and diffs[best] < 3.0, (name, f, best, round(diffs[best], 2))
    print(f"{name:<34} matches Blender on clip frames {frames}")


clip = bpy.data.movieclips.load(mp4); clip.frame_start = 101
check("movie, clip starts at scene 101", clip)
clip = bpy.data.movieclips.load(mp4); clip.frame_offset = 10
check("movie, frame offset 10", clip)
clip = bpy.data.movieclips.load(mp4); clip.frame_offset = -4
check("movie, frame offset -4", clip, frames=(5, 6, 12))
check("png sequence opened at 1005", bpy.data.movieclips.load(os.path.join(tmp, "png.1005.png")))
clip = bpy.data.movieclips.load(os.path.join(tmp, "png.1001.png")); clip.frame_offset = 3
check("png sequence, frame offset 3", clip)
check("EXR sequence (via imbuf)", bpy.data.movieclips.load(os.path.join(tmp, "exr.1001.exr")))
check("DPX sequence (via imbuf)", bpy.data.movieclips.load(os.path.join(tmp, "dpx.1001.dpx")))

# Blender ends a sequence clip at its first gap, and so does the reader. A file that
# goes missing after loading is a clear error, not silently shifted frames.
clip = bpy.data.movieclips.load(os.path.join(tmp, "png.1001.png"))
os.remove(os.path.join(tmp, "png.1008.png"))
assert bpy.data.movieclips.load(os.path.join(tmp, "png.1001.png")).frame_duration == 7
try:
    F.reader_for_clip(clip)
    raise AssertionError("gap not reported")
except IOError as e:
    assert "clip frame(s) 8" in str(e), e
print("gap in sequence                    reported:", "clip frame 8")

# Tracks for the wrong number of frames are refused before the clip is touched.
U.register()
clip = bpy.data.movieclips.load(mp4)
short = TrackSet(np.zeros((10, clip.frame_duration - 3, 2)), np.ones((10, clip.frame_duration - 3), bool),
                 clip.size[0], clip.size[1])
msgs = []
fake = types.SimpleNamespace(clip_name=clip.name, report=lambda lvl, m: msgs.append((lvl, m)))
res = U.AUTOSOLVE_OT_core_track_solve._finish(fake, bpy.context, short)
assert res == {"CANCELLED"} and "variable frame rate" in msgs[0][1] and not len(clip.tracking.tracks), msgs
U.unregister()
print("frame-count mismatch               refused, clip untouched")
print("FRAME TESTS PASSED")
