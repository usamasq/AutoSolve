# SPDX-License-Identifier: GPL-3.0-or-later
"""The only place that converts between coordinate systems and frame numbers.

Pixel space  : origin at the TOP-LEFT pixel corner, x right, y DOWN, units = pixels
               of the full-resolution footage. Pixel centres sit at (i + 0.5).
Marker space : Blender MovieTrackingMarker.co. Origin at the BOTTOM-LEFT corner,
               x right, y UP, normalised to [0, 1] by the clip size.
Video index  : 0-based frame index in the footage file (frame 0 = first image).
Clip frame   : the frame number markers use. Blender's markers are keyed in
               *movie-clip* frames, where the first image is frame 1.
Scene frame  : the timeline frame. scene = clip_frame + clip.frame_start - 1.
"""
import numpy as np


def pixels_to_marker(xy, width, height):
    """(..., 2) pixel coords -> (..., 2) Blender marker coords."""
    xy = np.asarray(xy, dtype=np.float64)
    out = np.empty_like(xy)
    out[..., 0] = xy[..., 0] / width
    out[..., 1] = 1.0 - xy[..., 1] / height
    return out


def marker_to_pixels(co, width, height):
    """(..., 2) Blender marker coords -> (..., 2) pixel coords."""
    co = np.asarray(co, dtype=np.float64)
    out = np.empty_like(co)
    out[..., 0] = co[..., 0] * width
    out[..., 1] = (1.0 - co[..., 1]) * height
    return out


def video_index_to_clip_frame(index):
    return int(index) + 1


def clip_frame_to_video_index(clip_frame):
    return int(clip_frame) - 1


def clip_frame_to_scene_frame(clip_frame, clip_frame_start):
    return int(clip_frame) + int(clip_frame_start) - 1


def scene_frame_to_clip_frame(scene_frame, clip_frame_start):
    return int(scene_frame) - int(clip_frame_start) + 1


# Tracking runs on frames at most this wide (or tall). Footage larger than this, such as
# 4K, is tracked on downscaled frames and the tracks are scaled back up: decoding stays
# the same, tracking takes about half the time, and on the 4K benchmark shots and real
# 4K clips the solves are as accurate (docs/benchmark).
TRACK_MAX_SIDE = 1920


def px_unit(width, height):
    """Clip pixels per tracking pixel. Pixel thresholds tuned on tracking pixels are
    multiplied by this, so they mean the same on 4K as on HD."""
    import os
    if os.environ.get("AUTOSOLVE_NO_PX_SCALE"):  # TEMP: measuring
        return 1.0
    return max(1.0, max(width, height) / TRACK_MAX_SIDE)


def resize_scale(src_w, src_h, max_side):
    """Uniform scale factor so the longer side is at most max_side (never upscales)."""
    return min(1.0, float(max_side) / max(src_w, src_h))


def letterbox(src_w, src_h, dst_w, dst_h):
    """Fit (src_w, src_h) inside (dst_w, dst_h) keeping aspect.
    Returns (scale, pad_x, pad_y) such that dst = src * scale + pad."""
    s = min(dst_w / src_w, dst_h / src_h)
    pad_x = (dst_w - src_w * s) / 2.0
    pad_y = (dst_h - src_h * s) / 2.0
    return s, pad_x, pad_y


def from_model_space(xy, scale, pad_x=0.0, pad_y=0.0):
    """Model-input pixel coords (after resize/letterbox) -> full-res pixel coords.
    scale may be one number (uniform) or (sx, sy) for a non-uniform resize."""
    sx, sy = (scale, scale) if np.isscalar(scale) else scale
    xy = np.asarray(xy, dtype=np.float64)
    out = np.empty_like(xy)
    out[..., 0] = (xy[..., 0] - pad_x) / sx
    out[..., 1] = (xy[..., 1] - pad_y) / sy
    return out


def to_model_space(xy, scale, pad_x=0.0, pad_y=0.0):
    sx, sy = (scale, scale) if np.isscalar(scale) else scale
    xy = np.asarray(xy, dtype=np.float64)
    out = np.empty_like(xy)
    out[..., 0] = xy[..., 0] * sx + pad_x
    out[..., 1] = xy[..., 1] * sy + pad_y
    return out
