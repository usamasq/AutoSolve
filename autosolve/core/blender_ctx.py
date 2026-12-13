# SPDX-License-Identifier: GPL-3.0-or-later
"""Run clip operators with a valid Clip Editor context, in the UI or headless."""
import contextlib
import bpy


def _find_clip_area():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "CLIP_EDITOR":
                return win, area
    return None, None


@contextlib.contextmanager
def clip_editor(clip):
    win, area = _find_clip_area()
    restore = None
    if area is None:  # headless / no clip editor open: borrow the first area
        win = bpy.context.window_manager.windows[0]
        area = win.screen.areas[0]
        restore = (area, area.type)
        area.type = "CLIP_EDITOR"
    space = area.spaces.active
    old_clip = space.clip
    space.clip = clip
    region = next(r for r in area.regions if r.type == "WINDOW")
    try:
        with bpy.context.temp_override(window=win, area=area, region=region, space_data=space,
                                       edit_movieclip=clip):
            yield
    finally:
        if restore:
            restore[0].type = restore[1]
        elif old_clip is not None and old_clip != clip:
            space.clip = old_clip
