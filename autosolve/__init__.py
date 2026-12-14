# SPDX-FileCopyrightText: 2025 Usama Bin Shahid
# SPDX-License-Identifier: GPL-3.0-or-later

"""
AutoSolve main package.

Modules:
- properties: the panel's settings and the last solve's summary
- operators: Create 3D Scene and Apply Smoothing
- ui: the Clip Editor sidebar panel
- ui_place: Set Floor and adding things: pick one, click a surface in the shot
- core: tracking, solving and floor detection (core.ui_preview holds the main button)
"""

try:
    import bpy
    from . import properties
    from . import operators
    from . import ui
    from .core import ui_preview
    from . import ui_place
    HAS_BPY = True
except ImportError:
    HAS_BPY = False

if HAS_BPY:
    # All classes that need registration
    _modules = (
        properties,
        operators,
        ui,
        ui_preview,
        ui_place,
    )


    def register():
        """Register all classes from submodules."""
        for module in _modules:
            module.register()


    def unregister():
        """Unregister all classes from submodules in reverse order."""
        for module in reversed(_modules):
            module.unregister()
else:
    def register():
        pass

    def unregister():
        pass
