# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Run by install.ps1 inside Blender: is the installed add-on on, and does it find a Python with its packages?"""
import importlib

import bpy

NAME = "bl_ext.user_default.faceoff"
if NAME not in bpy.context.preferences.addons:
	print("FACEOFF CHECK FAIL: the add-on is not switched on")
else:
	prefs = importlib.import_module(NAME + ".prefs")
	got = prefs.check_requirements()
	word = "OK" if got["ok"] and hasattr(bpy.types, "FACEOFF_PT_panel") else "FAIL"
	print(f"FACEOFF CHECK {word}: {got['message']}")
