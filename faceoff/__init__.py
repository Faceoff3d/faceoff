# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off: fit a head mesh to photos with pins (solver.py), inside Blender (engine.py, ui.py) or from the
command line (cli.py). See README.md in the folder above.

This folder is also a Blender extension (blender_manifest.toml). Once installed and enabled, turn the panel
on with Shift Q, then A.

Nothing Blender-specific is imported at the top, so the system Python tools (solver.py, detect.py, bake.py)
can sit in the same package.
"""


def register():
	from . import ui
	ui.register()


def unregister():
	from . import ui
	ui.unregister()
