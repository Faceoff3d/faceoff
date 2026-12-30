# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""`cli.py check-fbx` (engine_check.check_fbx): bring the FBX named after "--" into an empty Blender and print what
it holds as one line "FBXREPORT {json}": bones and their parents per armature, shape names per mesh, actions."""
import json
import sys

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=sys.argv[sys.argv.index("--") + 1])
arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.data.shape_keys]
print("FBXREPORT " + json.dumps({
	"bones": {o.name: sorted(b.name for b in o.data.bones) for o in arms},
	"parents": {o.name: {b.name: b.parent.name if b.parent else "" for b in o.data.bones} for o in arms},
	"shapes": {o.name: len(o.data.shape_keys.key_blocks) - 1 for o in meshes},
	"shape_names": {o.name: [k.name for k in o.data.shape_keys.key_blocks[1:]] for o in meshes},
	"actions": sorted(a.name for a in bpy.data.actions)}))
