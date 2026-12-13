"""Print why OpenCV can or can't open a movie, with and without Blender loaded first.

    python tools/diag_video.py <movie>        (CI runs this on every platform)
"""
import os, sys, subprocess
movie = os.path.abspath(sys.argv[1])
code = r'''
import sys, os
if sys.argv[2] == "bpy-first":
    import bpy
import cv2
print("cv2", cv2.__version__, "| bpy loaded:", "bpy" in sys.modules)
from cv2 import videoio_registry as R
print("backends:", [R.getBackendName(b) for b in R.getBackends()])
print("stream backends:", [R.getBackendName(b) for b in R.getStreamBackends()])
for b in R.getStreamBackends():
    n = R.getBackendName(b)
    try:
        print("  plugin", n, R.getStreamBackendPluginVersion(b) if R.isBackendBuiltIn(b) is False else "built-in")
    except Exception as e:
        print("  plugin", n, "?", e)
for api in (cv2.CAP_ANY, cv2.CAP_FFMPEG, getattr(cv2, "CAP_MSMF", None)):
    if api is None: continue
    cap = cv2.VideoCapture(sys.argv[1], api)
    ok = cap.isOpened(); n = cap.get(cv2.CAP_PROP_FRAME_COUNT) if ok else None
    r = cap.read()[0] if ok else None
    print(f"  api={api}: opened={ok} frames={n} read={r}")
info = cv2.getBuildInformation()
print("\n".join(l for l in info.splitlines() if "FFMPEG" in l or "avcodec" in l or "Media Foundation" in l or "Video I/O" in l))
'''
for mode in ("cv2-only", "bpy-first"):
    print(f"== {mode}", flush=True)
    subprocess.run([sys.executable, "-c", code, movie, mode], env=dict(os.environ, OPENCV_LOG_LEVEL="DEBUG"
                   if mode == "bpy-first" else "INFO", OPENCV_VIDEOIO_DEBUG="1"))
