# SPDX-License-Identifier: GPL-3.0-or-later
"""TrackSet: the one format every tracker backend returns."""
from dataclasses import dataclass, field
import numpy as np
from . import coords


@dataclass
class TrackSet:
    xy: np.ndarray        # (N, T, 2) float, pixel space (see coords.py)
    visible: np.ndarray   # (N, T) bool
    width: int
    height: int
    first_index: int = 0  # video index of column 0
    source: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def count(self):
        return self.xy.shape[0]

    @property
    def length(self):
        return self.xy.shape[1]

    def lifespans(self):
        return self.visible.sum(axis=1)

    def keep(self, mask):
        return TrackSet(self.xy[mask], self.visible[mask], self.width, self.height,
                        self.first_index, self.source, dict(self.meta))

    def drop_short(self, min_frames):
        return self.keep(self.lifespans() >= min_frames)

    def runs(self, i):
        """Yield (start, end_exclusive) column ranges where track i is visible."""
        v = self.visible[i]
        t, T = 0, len(v)
        while t < T:
            if v[t]:
                s = t
                while t < T and v[t]:
                    t += 1
                yield s, t
            else:
                t += 1


def write_to_clip(trackset, clip, prefix="AS", tracking_object=None, min_frames=2):
    """Create one Blender track per TrackSet row. Returns number of tracks written.

    Each visible run becomes consecutive keyed markers; the frame after a run ends
    gets a muted marker so Blender doesn't extend the track past where it was lost.
    """
    if (clip.size[0], clip.size[1]) != (trackset.width, trackset.height):
        raise ValueError(f"TrackSet is {trackset.width}x{trackset.height}, clip is {tuple(clip.size)}")
    obj = tracking_object or clip.tracking.objects.active
    co = coords.pixels_to_marker(trackset.xy, trackset.width, trackset.height)
    n_written = 0
    last_frame = clip.frame_duration
    for i in range(trackset.count):
        runs = [r for r in trackset.runs(i) if r[1] - r[0] >= min_frames]
        if not runs:
            continue
        # tracks.new() always adds a marker at `frame` (at the image corner), so create
        # it on the first real frame, where insert_frame below overwrites it.
        first = coords.video_index_to_clip_frame(trackset.first_index + runs[0][0])
        track = obj.tracks.new(name=f"{prefix}_{i:04d}", frame=first)
        for s, e in runs:
            for t in range(s, e):
                f = coords.video_index_to_clip_frame(trackset.first_index + t)
                track.markers.insert_frame(f, co=(float(co[i, t, 0]), float(co[i, t, 1])))
            f_end = coords.video_index_to_clip_frame(trackset.first_index + e)
            if f_end <= last_frame and not (e < trackset.length and trackset.visible[i, e]):
                track.markers.insert_frame(f_end, co=(float(co[i, e - 1, 0]), float(co[i, e - 1, 1]))).mute = True
        n_written += 1
    return n_written


def read_from_clip(clip, tracking_object=None):
    """Read Blender tracks back into a TrackSet (muted markers = not visible)."""
    obj = tracking_object or clip.tracking.objects.active
    W, H, T = clip.size[0], clip.size[1], clip.frame_duration
    tracks = list(obj.tracks)
    xy = np.zeros((len(tracks), T, 2)); vis = np.zeros((len(tracks), T), bool)
    for i, tr in enumerate(tracks):
        for m in tr.markers:
            t = coords.clip_frame_to_video_index(m.frame)
            if 0 <= t < T and not m.mute:
                xy[i, t] = coords.marker_to_pixels((m.co[0], m.co[1]), W, H)
                vis[i, t] = True
    return TrackSet(xy, vis, W, H, 0, "blender")
