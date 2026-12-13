# SPDX-License-Identifier: GPL-3.0-or-later
"""Read footage frames as numpy arrays for non-native trackers.

Uses OpenCV (bundled wheel) because Blender's Python API can't return arbitrary
movie frames as pixels. Frame order follows coords.py: video index 0 = clip frame 1.
"""
import os
import glob
import re
import numpy as np


def _cv2():
    import cv2  # bundled wheel; imported lazily so the add-on loads without it
    return cv2


def _sequence_files(path):
    d, name = os.path.split(path)
    m = re.match(r"^(.*?)(\d+)(\.[^.]+)$", name)
    if not m:
        return [path]
    pre, digits, ext = m.groups()
    files = glob.glob(os.path.join(d, glob.escape(pre) + "[0-9]" * len(digits) + glob.escape(ext)))
    return sorted(files, key=lambda f: int(re.match(r"^.*?(\d+)\.[^.]+$", os.path.basename(f)).group(1)))


class FrameReader:
    """Iterate grey (or RGB) uint8 frames, optionally downscaled.

    reader = FrameReader(path, max_side=960)
    for index, frame in reader: ...
    """

    def __init__(self, path, max_side=None, grey=True, start=0, count=None, is_sequence=None):
        self.path = path
        self.grey = grey
        self.start = start
        self.count = count
        if is_sequence is None:
            is_sequence = os.path.splitext(path)[1].lower() in {".png", ".jpg", ".jpeg", ".exr", ".tif", ".tiff", ".dpx", ".bmp"}
        self.is_sequence = is_sequence
        cv2 = _cv2()
        if is_sequence:
            self.files = _sequence_files(path)
            img = cv2.imread(self.files[0], cv2.IMREAD_UNCHANGED)
            if img is None:
                raise IOError(f"Can't read {self.files[0]}")
            self.src_h, self.src_w = img.shape[:2]
            self.total = len(self.files)
        else:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise IOError(f"Can't open {path}")
            self.src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
        self.scale = 1.0 if not max_side else min(1.0, max_side / max(self.src_w, self.src_h))
        self.width = int(round(self.src_w * self.scale))
        self.height = int(round(self.src_h * self.scale))

    def _prep(self, img):
        cv2 = _cv2()
        if img.dtype != np.uint8:  # 16-bit PNG/TIFF or float EXR
            img = np.clip(img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 1.0) * 255.0, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = img if self.grey else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = img[..., :3]
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if self.grey else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.scale != 1.0:
            img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return img

    def __iter__(self):
        cv2 = _cv2()
        end = self.total if self.count is None else min(self.total, self.start + self.count)
        if self.is_sequence:
            for i in range(self.start, end):
                img = cv2.imread(self.files[i], cv2.IMREAD_UNCHANGED)
                if img is None:
                    raise IOError(f"Can't read {self.files[i]}")
                yield i, self._prep(img)
        else:
            cap = cv2.VideoCapture(self.path)
            if self.start:
                cap.set(cv2.CAP_PROP_POS_FRAMES, self.start)
            i = self.start
            while i < end:
                ok, img = cap.read()
                if not ok:
                    break
                yield i, self._prep(img)
                i += 1
            cap.release()

    def read_all(self):
        return np.stack([f for _, f in self])


def reader_for_clip(clip, max_side=None, grey=True):
    import bpy
    path = bpy.path.abspath(clip.filepath)
    return FrameReader(path, max_side=max_side, grey=grey, is_sequence=(clip.source == "SEQUENCE"))
