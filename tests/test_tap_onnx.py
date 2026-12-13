"""End-to-end test of the AI backend inside Blender, using a stand-in ONNX model
with known motion: every point moves +DX, +DY model pixels per frame."""
import sys, os, json, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, onnx
from onnx import helper as h, TensorProto as TP
import bpy
from autosolve.core.backends.tap_onnx import TapOnnx
from autosolve.core.frames import FrameReader
from autosolve.core import tracks as T

WIN, DX, DY = 16, 2.0, -1.0
d = tempfile.mkdtemp()
off = np.stack([np.arange(WIN) * DX, np.arange(WIN) * DY], 1).astype(np.float32)[None, None]  # 1,1,T,2
nodes = [
    h.make_node("Slice", ["q", "s1", "s3", "ax2"], ["yx"]),            # (1,N,2) y,x
    h.make_node("Gather", ["yx", "flip"], ["xy"], axis=2),            # (1,N,2) x,y
    h.make_node("Unsqueeze", ["xy", "ax2"], ["xy4"]),                 # (1,N,1,2)
    h.make_node("Add", ["xy4", "off"], ["tracks"]),                    # (1,N,T,2)
    h.make_node("ReduceSum", ["tracks", "axm1"], ["s"], keepdims=0),   # (1,N,T)
    h.make_node("Mul", ["s", "zero"], ["z"]),
    h.make_node("Add", ["z", "neg"], ["occlusion"]),
    h.make_node("Identity", ["occlusion"], ["expected_dist"]),
]
inits = [h.make_tensor("s1", TP.INT64, [1], [1]), h.make_tensor("s3", TP.INT64, [1], [3]),
         h.make_tensor("ax2", TP.INT64, [1], [2]), h.make_tensor("flip", TP.INT64, [2], [1, 0]),
         h.make_tensor("axm1", TP.INT64, [1], [-1]), h.make_tensor("zero", TP.FLOAT, [], [0.0]),
         h.make_tensor("neg", TP.FLOAT, [], [-10.0]),
         onnx.numpy_helper.from_array(off, "off")]
g = h.make_graph(nodes, "dummy_tap",
                 [h.make_tensor_value_info("video", TP.FLOAT, [1, None, 256, 256, 3]),
                  h.make_tensor_value_info("q", TP.FLOAT, [1, None, 3])],
                 [h.make_tensor_value_info(n, TP.FLOAT, None) for n in ("tracks", "occlusion", "expected_dist")],
                 inits)
onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 17)]), os.path.join(d, "model.onnx"))
json.dump({"name": "dummy", "license": "test", "input_size": [256, 256], "window": WIN,
           "inputs": {"video": "video", "queries": "q"},
           "outputs": {"tracks": "tracks", "occlusion": "occlusion", "expected_dist": "expected_dist"}},
          open(os.path.join(d, "model.json"), "w"))

mp4 = os.path.abspath(sys.argv[sys.argv.index("--") + 1])
reader = FrameReader(mp4, grey=False, count=WIN)        # one window
ts = TapOnnx(d).track(reader, grid=4)
W, H = reader.src_w, reader.src_h
sx, sy = 256 / W, 256 / H
# A query from the t=0 grid: expected full-res motion per frame = (DX/sx, DY/sy)
i = 0
step = np.diff(ts.xy[i], axis=0)
exp = np.array([DX / sx, DY / sy])
assert np.allclose(step, exp, atol=1e-4), (step[:3], exp)
assert ts.visible[i].all()
# t=WIN//2 queries must be invisible before their query frame
mid = 16  # first mid-window query (after 4x4 grid at t=0)
assert not ts.visible[mid, : WIN // 2].any() and ts.visible[mid, WIN // 2:].all()
print("per-frame motion full-res:", step[0], "expected", exp)

# Multi-window: 40 frames, window 16 -> tracks carried across windows stay continuous
ts2 = TapOnnx(d).track(FrameReader(mp4, grey=False, count=40), grid=4)
j = int(np.argmax(ts2.visible.sum(1)))
d2 = np.diff(ts2.xy[j][ts2.visible[j]], axis=0)
assert ts2.visible[j].sum() == 40, ts2.visible[j].sum()
assert np.allclose(d2, exp, atol=1e-3), d2[13:17]
print("40-frame track across 3 windows: continuous, constant motion OK")

# Write into a Blender clip and read back
bpy.ops.wm.read_factory_settings()
clip = bpy.data.movieclips.load(mp4)
n = T.write_to_clip(ts2.drop_short(2), clip)
back = T.read_from_clip(clip)
k = int(np.argmax(back.visible.sum(1)))
assert back.visible[k].sum() == 40
print(f"wrote {n} AI tracks to Blender; round-trip OK")
print("ALL TAP ONNX TESTS PASSED")
