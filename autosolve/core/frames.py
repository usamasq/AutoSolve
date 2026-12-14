# SPDX-License-Identifier: GPL-3.0-or-later
"""Read footage frames as numpy arrays for non-native trackers.

Frame order follows coords.py: index 0 = clip frame 1. For a Blender clip, use
reader_for_clip(): it maps clip frames to footage exactly as Blender does
(measured with the compositor, see tests/test_frames.py):

  movie:    clip frame f -> file frame (f - 1) + clip.frame_offset
  sequence: clip frame f -> file number N0 + (f - 1) + clip.frame_offset,
            where N0 is the number in the file the clip was opened from

Decoding uses OpenCV (bundled wheel). Image files OpenCV can't read (EXR, DPX,
Cineon, TGA, ...) go through Blender's own imbuf module instead, which is safe to
call from the tracking thread because it touches no Blender data.
"""
import os
import glob
import re
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".exr", ".tif", ".tiff", ".dpx", ".cin", ".bmp", ".tga",
              ".hdr", ".webp", ".jp2", ".j2c", ".sgi", ".rgb", ".bw"}


def _cv2():
    import cv2  # bundled wheel; imported lazily so the add-on loads without it
    return cv2


def _sequence_files(path):
    """All files of the sequence `path` belongs to, sorted by frame number."""
    d, name = os.path.split(path)
    m = re.match(r"^(.*?)(\d+)(\.[^.]+)$", name)
    if not m:
        return [path]
    pre, digits, ext = m.groups()
    files = glob.glob(os.path.join(d, glob.escape(pre) + "[0-9]" * len(digits) + glob.escape(ext)))
    return sorted(files, key=lambda f: int(re.match(r"^.*?(\d+)\.[^.]+$", os.path.basename(f)).group(1)))


def sequence_frame_files(path, count, offset=0):
    """Files for clip frames 1..count of the sequence opened from `path` (None where missing)."""
    d, name = os.path.split(path)
    m = re.match(r"^(.*?)(\d+)(\.[^.]+)$", name)
    if not m:
        return [path if os.path.exists(path) else None] * count
    pre, digits, ext = m.groups()
    n0 = int(digits) + offset
    out = []
    for k in range(count):
        n = n0 + k
        f = os.path.join(d, f"{pre}{n:0{len(digits)}d}{ext}")
        out.append(f if n >= 0 and os.path.exists(f) else None)
    return out


def _to_display_uint8(img, linear=None):
    """Image -> 8-bit display values for tracking, as Blender would show them.

    linear: the clip's colour space setting is scene-linear. Matches Blender, measured
    against its compositor (tests/test_frames.py): float pixel data is always treated as
    linear whatever the setting says; integer data follows the setting.
    """
    linear = bool(linear) or img.dtype.kind == "f"
    if not linear:
        if img.dtype == np.uint8:
            return img
        if img.dtype == np.uint16:
            return (img.astype(np.float32) * (255.0 / 65535.0) + 0.5).astype(np.uint8)
        return (np.clip(np.nan_to_num(img.astype(np.float32)), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if img.dtype.kind == "f":
        lin = img.astype(np.float32)
    else:
        lin = img.astype(np.float32) / float(np.iinfo(img.dtype).max)
    lin = np.clip(np.nan_to_num(lin), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return (srgb * 255.0 + 0.5).astype(np.uint8)


def is_linear_colorspace(name):
    """Whether a Blender colour space name is scene-linear."""
    n = name.lower()
    return "linear" in n or n.startswith("aces") or n in {"xyz", "cie-xyz-d65"}


def read_image(path):
    """Read one image as BGR (or grey) uint8/uint16/float. OpenCV first, then Blender's imbuf."""
    cv2 = _cv2()
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is not None:
        return img
    try:
        import imbuf  # Blender 5.2+: loads every format Blender can, with no datablock
    except ImportError:
        raise IOError(f"Can't read {os.path.basename(path)}: format not supported")
    ib = imbuf.load(path)
    try:
        with ib.with_buffer() as buf:
            a = np.array(buf, copy=True)
    finally:
        ib.free()
    a = a[::-1]  # imbuf rows run bottom-up
    if a.ndim == 3 and a.shape[2] >= 3:
        a = a[..., [2, 1, 0]]  # RGB(A) -> BGR, like OpenCV
    elif a.ndim == 3:
        a = a[..., 0]
    return a


class FrameReader:
    """Iterate grey (or RGB) uint8 frames, optionally downscaled.

    reader = FrameReader(path, max_side=960)
    for index, frame in reader: ...

    `index` (and `start`, `count`) count clip frames from 0. `file_offset` shifts which
    footage frame a movie starts at; `files` gives a sequence's file per clip frame.
    """

    def __init__(self, path, max_side=None, grey=True, start=0, count=None, is_sequence=None,
                 files=None, file_offset=0, linear=None):
        self.path = path
        self.linear = linear
        self.grey = grey
        self.start = start
        self.count = count
        self.file_offset = file_offset
        if is_sequence is None:
            is_sequence = files is not None or os.path.splitext(path)[1].lower() in IMAGE_EXTS
        self.is_sequence = is_sequence
        cv2 = _cv2()
        if is_sequence:
            self.files = files if files is not None else _sequence_files(path)
            first = next((f for f in self.files if f), None)
            if first is None:
                raise IOError(f"No frames found for {os.path.basename(path)}")
            img = read_image(first)
            self.src_h, self.src_w = img.shape[:2]
            self.total = len(self.files)
        else:
            if not os.path.isfile(path):
                raise IOError(f"File not found: {path}")
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise IOError(f"Can't open {os.path.basename(path)}: codec not supported by OpenCV")
            self.src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            # The container's frame count is only an estimate (wrong for variable frame rate),
            # so when the caller knows the length, decode until then; the length is checked
            # after tracking.
            estimate = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - file_offset)
            self.total = start + count if count is not None else estimate
            cap.release()
        self.scale = 1.0 if not max_side else min(1.0, max_side / max(self.src_w, self.src_h))
        self.width = int(round(self.src_w * self.scale))
        self.height = int(round(self.src_h * self.scale))

    def missing(self):
        """Clip-frame indices with no file (sequences only)."""
        return [i for i, f in enumerate(self.files) if not f] if self.is_sequence else []

    def _prep(self, img):
        cv2 = _cv2()
        img = _to_display_uint8(img, self.linear)
        if img.ndim == 2:
            img = img if self.grey else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            img = img[..., :3]
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if self.grey else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[1] != self.src_w or img.shape[0] != self.src_h:
            raise IOError(f"Frame size changed to {img.shape[1]}x{img.shape[0]} "
                          f"(expected {self.src_w}x{self.src_h})")
        if self.scale != 1.0:
            img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return img

    def __iter__(self):
        cv2 = _cv2()
        end = self.total if self.count is None else min(self.total, self.start + self.count)
        if self.is_sequence:
            for i in range(self.start, end):
                if not self.files[i]:
                    raise IOError(f"Frame {i + 1} of the clip has no file (gap in the sequence)")
                yield i, self._prep(read_image(self.files[i]))
        else:
            cap = cv2.VideoCapture(self.path)
            if self.start + self.file_offset:
                cap.set(cv2.CAP_PROP_POS_FRAMES, self.start + self.file_offset)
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
    """A FrameReader whose index i is exactly the image Blender shows at clip frame i + 1.

    Call on the main thread. Raises IOError with a user-facing message when the
    footage can't be read the way Blender reads it.
    """
    import bpy
    path = bpy.path.abspath(clip.filepath)
    n = clip.frame_duration
    linear = is_linear_colorspace(clip.colorspace_settings.name)
    if clip.source == "SEQUENCE":
        files = sequence_frame_files(path, n, clip.frame_offset)
        present = [i for i, f in enumerate(files) if f]
        if not present:
            raise IOError(f"No files found for {os.path.basename(path)}")
        # Frames before the first or after the last file are outside the footage (Blender
        # shows nothing there); only holes in between are errors.
        first, last = present[0], present[-1]
        reader = FrameReader(path, max_side=max_side, grey=grey, start=first, count=last - first + 1,
                             files=files, linear=linear)
        gaps = [i for i in range(first, last + 1) if not files[i]]
        if gaps:
            shown = ", ".join(str(g + 1) for g in gaps[:5]) + (" ..." if len(gaps) > 5 else "")
            raise IOError(f"The sequence has no file for clip frame(s) {shown}. "
                          "Fill the gaps or trim the clip, then try again")
    else:
        # Blender keeps the clip length when an offset is set: clip frames that fall before
        # or after the file show nothing, so there is nothing to track there.
        off = clip.frame_offset
        first = max(0, -off)
        reader = FrameReader(path, max_side=max_side, grey=grey, start=first, count=max(0, n - abs(off)),
                             file_offset=off, is_sequence=False, linear=linear)
    if reader.count == 0:
        raise IOError("The clip's frame offset leaves no frames to track")
    if (reader.src_w, reader.src_h) != (clip.size[0], clip.size[1]):
        raise IOError(f"OpenCV reads this footage as {reader.src_w}x{reader.src_h} but Blender shows "
                      f"{clip.size[0]}x{clip.size[1]}. Convert the clip to H.264 MP4 or an image sequence")
    return reader
