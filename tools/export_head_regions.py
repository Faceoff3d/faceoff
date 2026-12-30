# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Write faceoff/data/hair/regions.npz (P7-07): the two default heads' rest positions, triangles, faces, UVs and
MakeHuman indices, so the hair generators (faceoff/hair_scalp.py) can run without Blender.

    "C:\Program Files\Blender Foundation\Blender 5.0\blender.exe" -b --factory-startup -P tools/export_head_regions.py
"""
import json
import os

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "faceoff", "data", "hair")
out = {}
for kind in ("male", "female"):
	path = os.path.join(ROOT, "faceoff", "models", f"default_head_{kind}.blend")
	with bpy.data.libraries.load(path, link=False) as (src, dst):
		dst.objects = ["FaceOff_Head"]
	ob = dst.objects[0]
	me = ob.data
	n = len(me.vertices)
	co = np.empty(n * 3)
	(me.shape_keys.reference_key.data if me.shape_keys else me.vertices).foreach_get("co", co)
	Mw = np.array(ob.matrix_world)
	X = co.reshape(n, 3) @ Mw[:3, :3].T + Mw[:3, 3]
	lt = np.empty(len(me.polygons), np.int32)
	me.polygons.foreach_get("loop_total", lt)
	loops = np.empty(len(me.loops), np.int32)
	me.loops.foreach_get("vertex_index", loops)
	f = np.empty(len(me.loops) * 2, np.float32)
	me.uv_layers[0].data.foreach_get("uv", f)
	me.calc_loop_triangles()
	t = np.empty(len(me.loop_triangles) * 3, np.int64)
	me.loop_triangles.foreach_get("vertices", t)
	mh = np.array(json.load(open(os.path.join(LIB, f"mh_index_{kind}.json"))), np.int32)
	out.update({f"{kind}_co": X.astype(np.float32), f"{kind}_tris": t.reshape(-1, 3).astype(np.int32),
	            f"{kind}_loop_total": lt, f"{kind}_loops": loops, f"{kind}_uv": f.reshape(-1, 2), f"{kind}_mh": mh})
	print(kind, n, len(lt), len(t) // 3, "faces", "uv", f.reshape(-1, 2).min(0), f.reshape(-1, 2).max(0))
	bpy.data.objects.remove(ob)
np.savez_compressed(os.path.join(LIB, "regions.npz"), **out)
print("written", os.path.join(LIB, "regions.npz"))
