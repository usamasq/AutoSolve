# SPDX-License-Identifier: GPL-3.0-or-later
"""Even out jitter in the tracks before a re-solve."""
import numpy as np


def smooth_tracks(tracks, strength=0.5):
    """Gaussian-smooth each track's markers, blended in by `strength` (0..1).

    Works on runs of consecutive frames only: a gap in a track is never smoothed
    across, and the ends of each run stay where they are. Returns how many markers
    moved.
    """
    if strength <= 0:
        return 0
    half = 1 + int(round(strength * 2))          # window 3..7 frames
    sigma = max(half / 2.0, 0.5)
    w = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    w /= w.sum()
    moved = 0
    for track in tracks:
        markers = sorted((m for m in track.markers if not m.mute), key=lambda m: m.frame)
        runs, run = [], []
        for m in markers:
            if run and m.frame != run[-1].frame + 1:
                runs.append(run); run = []
            run.append(m)
        runs.append(run)
        for run in runs:
            if len(run) < 2 * half + 1:
                continue
            xy = np.array([tuple(m.co) for m in run])
            sm = np.stack([np.convolve(xy[:, k], w, mode="valid") for k in (0, 1)], axis=1)
            for m, (x, y) in zip(run[half:-half], sm):
                m.co = (m.co[0] + (x - m.co[0]) * strength, m.co[1] + (y - m.co[1]) * strength)
                moved += 1
    return moved
