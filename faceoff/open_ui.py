# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Open the Face-Off panel in Blender, optionally with a session loaded:

    blender <file.blend> --python faceoff/open_ui.py -- [<session.json>]

cli.py's "open" command runs exactly this. If the Face-Off extension is installed and enabled, its panel is
used; otherwise the panel is registered for this Blender run only. Either way the panel is turned on (as if
Shift Q, A had been pressed). With a session file, its photos, pins and fit are loaded and the first photo is
shown; without one, the panel starts empty (pick a head, add photos).
"""
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))


def _installed_ui():
	"""The ui module of the enabled Face-Off extension, or None."""
	for name, mod in list(sys.modules.items()):
		if name.endswith(".faceoff.ui") and name.startswith("bl_ext."):
			return mod
	return None


ui = _installed_ui()
if ui is None:
	sys.path.insert(0, os.path.dirname(HERE))
	from faceoff import ui  # noqa: E402
	try:
		ui.unregister()
	except Exception:
		pass
	ui.register()
E = ui.E

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
spath = args[0] if args and os.path.exists(args[0]) else None


def start():
	ctx = bpy.context
	if not ctx.window_manager.windows:
		return 0.5
	s = E.load(spath) if spath else ui.session()      # the panel's own way to the session in the .blend
	sc = ctx.scene
	ui.show(True)
	for win in ctx.window_manager.windows:
		for area in win.screen.areas:
			if area.type == "VIEW_3D":
				area.spaces.active.shading.type = "MATERIAL"
	if s is None:
		sc.faceoff_status = "Pick the head mesh, then add photos."
		return None
	ui.set_session(s)
	sc.faceoff_head = bpy.data.objects.get(s["head"])
	sc.faceoff_rigidity = s["settings"]["rigidity"]
	sc.faceoff_symmetry = s["settings"]["symmetry"]
	E.apply(s)
	first = next((v["name"] for v in s["views"] if v.get("cam")), None)
	if first:
		win = ctx.window_manager.windows[0]
		with ctx.temp_override(window=win, screen=win.screen):
			ui.look_through(bpy.context, first)
			ui.refresh(bpy.context, "Session loaded. Click a photo, then Edit pins.")
	return None


bpy.app.timers.register(start, first_interval=0.6)
