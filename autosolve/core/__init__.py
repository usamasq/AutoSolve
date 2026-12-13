# SPDX-License-Identifier: GPL-3.0-or-later
"""AutoSolve core: tracker-agnostic tracking pipeline.

Every tracker backend (Blender native, OpenCV LK, AI point trackers) produces a
TrackSet in pixel space. One module (coords) converts to Blender's space, one
function (tracks.write_to_clip) writes markers, and one solver routine (solve)
runs Blender's own camera solver. Backends never touch Blender coordinates.
"""
