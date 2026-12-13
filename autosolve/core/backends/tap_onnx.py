# SPDX-License-Identifier: GPL-3.0-or-later
"""AI point tracking (TAP family: TAPIR, BootsTAPIR, TAPNext) through onnxruntime.

Runs inside Blender's Python with the bundled onnxruntime wheel: no PyTorch,
no external Python. The model folder holds model.onnx and model.json:

  {
    "name": "bootstapir", "license": "Apache-2.0",
    "input_size": [256, 256],          # [height, width] the model expects
    "keep_aspect": false,              # TAPIR is trained on squashed 256x256 frames
    "window": 48,                      # frames per inference window
    "video_range": [-1.0, 1.0],
    "inputs":  {"video": "video", "queries": "query_points"},
    "outputs": {"tracks": "tracks", "occlusion": "occlusion", "expected_dist": "expected_dist"}
  }

Shapes (TAPIR convention): video [1, T, H, W, 3] float32; queries [1, N, 3] as
(t, y, x) in model pixels; tracks [1, N, T, 2] as (x, y) in model pixels;
occlusion and expected_dist [1, N, T] logits. Pixel coords follow coords.py
(origin at the top-left corner, pixel centres at +0.5), as TAPIR's do.

Long clips run in windows. Tracks still visible at a window's last frame are
re-queried at the next window's first frame (the windows share that frame), so
they continue as one track; new grid queries fill the screen in each window.
"""
import json
import os
import numpy as np
from .. import coords
from ..tracks import TrackSet


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class TapOnnx:
    def __init__(self, model_dir, threads=None):
        import onnxruntime as ort
        self.cfg = json.load(open(os.path.join(model_dir, "model.json")))
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(os.path.join(model_dir, "model.onnx"), so,
                                            providers=ort.get_available_providers())
        self.mh, self.mw = self.cfg["input_size"]
        self.window = int(self.cfg.get("window", 48))

    def _prep(self, frames_rgb):
        import cv2
        lo, hi = self.cfg.get("video_range", [-1.0, 1.0])
        out = np.stack([cv2.resize(f, (self.mw, self.mh), interpolation=cv2.INTER_AREA) for f in frames_rgb])
        return (out.astype(np.float32) / 255.0 * (hi - lo) + lo)[None]

    def _run(self, video, queries_tyx):
        names_in, names_out = self.cfg["inputs"], self.cfg["outputs"]
        res = self.session.run(
            [names_out["tracks"], names_out["occlusion"], names_out["expected_dist"]],
            {names_in["video"]: video, names_in["queries"]: queries_tyx[None].astype(np.float32)})
        tracks, occ, dist = (r[0] for r in res)
        visible = (1.0 - _sigmoid(occ)) * (1.0 - _sigmoid(dist)) > 0.5
        return tracks, visible

    def _grid(self, n_side, t):
        ys = (np.arange(n_side) + 0.5) / n_side * self.mh
        xs = (np.arange(n_side) + 0.5) / n_side * self.mw
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        return np.stack([np.full(yy.size, t), yy.ravel(), xx.ravel()], 1)

    def track(self, reader, grid=16, progress=None):
        """reader: frames.FrameReader with grey=False. Returns a TrackSet in full-res pixels."""
        frames = [f for _, f in reader]
        T = len(frames)
        sx, sy = self.mw / reader.src_w, self.mh / reader.src_h  # non-uniform squash
        # reader may already be downscaled; model space is relative to full res via sx, sy
        all_xy, all_vis = [], []
        carry = np.zeros((0, 2)); carry_ids = np.zeros(0, int)
        start = 0
        step = max(2, self.window - 1)
        while start < T - 1 or start == 0:
            end = min(T, start + self.window)
            n_win = end - start
            chunk = frames[start:end]
            if n_win < self.window:  # exported models often need a fixed frame count
                chunk = chunk + [chunk[-1]] * (self.window - n_win)
            video = self._prep(chunk)
            carry_q = np.column_stack([np.zeros(len(carry)), carry[:, 1], carry[:, 0]]) if len(carry) else np.zeros((0, 3))
            new_q = np.vstack([self._grid(grid, 0), self._grid(grid, n_win // 2)])
            q = np.vstack([carry_q, new_q])
            tr, vis = self._run(video, q)
            tr, vis = tr[:, :n_win], vis[:, :n_win]
            full = coords.from_model_space(tr, (sx, sy))
            # visibility before a query's own frame is meaningless for new queries
            qt = q[:, 0].astype(int)
            for i in range(len(q)):
                vis[i, :qt[i]] = False
            ids = np.concatenate([carry_ids, np.arange(len(all_xy), len(all_xy) + len(new_q))])
            for k in range(len(new_q)):
                all_xy.append(np.zeros((T, 2))); all_vis.append(np.zeros(T, bool))
            for i, tid in enumerate(ids):
                all_xy[tid][start:end] = full[i]
                all_vis[tid][start:end] |= vis[i]
            last = vis[:, -1]
            carry = tr[last, -1]  # (x, y) in model px at the window's last frame
            carry_ids = ids[last]
            if progress:
                progress(end / T, f"AI tracking frames {start + 1}-{end} of {T}")
            if end >= T:
                break
            start = end - 1
        xy = np.array(all_xy) if all_xy else np.zeros((0, T, 2))
        vis = np.array(all_vis) if all_vis else np.zeros((0, T), bool)
        return TrackSet(xy, vis, reader.src_w, reader.src_h, reader.start, self.cfg.get("name", "tap_onnx"),
                        {"model": self.cfg.get("name"), "license": self.cfg.get("license")})
