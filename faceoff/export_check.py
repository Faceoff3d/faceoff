# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Re-imports an exported file in a fresh Blender and reports what arrived. Runs inside Blender (no window):

    blender -b --factory-startup -P export_check.py -- <exported file> <expected.npz> <result.json>

expected.npz holds head_basis (n,3) in metres and one array per shape (key_<name>) from the prepared copy; it may
also hold nothing, when only the file's own numbers are wanted (`cli.py check`, the hair files).
The result lists: head vertex and triangle counts, UV layers, shape key names in order, how far each shape moves,
the bounding box, bones with their parents, face clips with their lengths and the largest value of every shape they
move, material and picture counts, the unit scale found (1 for metres, 100 for centimetres), for an FBX what the file
itself says (unit, node scales, the head's size in centimetres), and how far the imported positions are from the
expected ones (largest and mean, millimetres). Positions are matched by nearest point, because importers split
vertices along UV seams. Nothing here changes the exported file.
"""
import json
import os
import re
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

FPS = 30


def read_args():
	a = sys.argv[sys.argv.index("--") + 1:]
	return a[0], a[1], a[2]


def import_file(path):
	ext = os.path.splitext(path)[1].lower()
	if ext != ".blend":
		bpy.context.scene.render.fps = FPS      # the importers turn seconds into frames with the scene's rate
	if ext in (".glb", ".gltf"):
		bpy.ops.import_scene.gltf(filepath=path)
	elif ext == ".fbx":
		bpy.ops.import_scene.fbx(filepath=path)
	elif ext == ".obj":
		bpy.ops.wm.obj_import(filepath=path)
	elif ext == ".blend":
		bpy.ops.wm.open_mainfile(filepath=path)
	else:
		raise RuntimeError("unknown format " + ext)


def head_object():
	meshes = [o for o in bpy.data.objects if o.type == "MESH"]
	named = [o for o in meshes if o.name.split(".")[0].endswith("_Head")]
	pool = named or meshes
	return max(pool, key=lambda o: len(o.data.vertices)) if pool else None


def world(ob, co=None):
	n = len(ob.data.vertices)
	if co is None:
		a = np.empty(n * 3, np.float32)
		ob.data.vertices.foreach_get("co", a)
		co = a.reshape(-1, 3)
	M = np.array(ob.matrix_world)
	return co @ M[:3, :3].T + M[:3, 3]


def match(imp, exp):
	"""For each expected point the nearest imported point: (indices, distances)."""
	kd = KDTree(len(imp))
	for i, p in enumerate(imp):
		kd.insert(Vector(p), i)
	kd.balance()
	idx, dist = [], []
	for p in exp:
		_, i, d = kd.find(Vector(p))
		idx.append(i)
		dist.append(d)
	return np.array(idx), np.array(dist)


def bones():
	return {b.name: b.parent.name if b.parent else "" for o in bpy.data.objects if o.type == "ARMATURE" for b in o.data.bones}


def clips(ext):
	"""{clip: {"seconds", "peaks": {shape: largest value}}}. Importers name an action after its clip ("Key|talk" for
	an FBX take); in a .blend the clips are the NLA tracks."""
	fps = bpy.context.scene.render.fps / bpy.context.scene.render.fps_base
	if ext == ".blend":
		owners = list(bpy.data.objects) + list(bpy.data.shape_keys)
		pairs = [(tr.name, st.action) for o in owners if o.animation_data for tr in o.animation_data.nla_tracks
		         for st in tr.strips if st.action]
	else:
		pairs = [(re.sub(r"\.\d{3}$", "", a.name.split("|")[-1]), a) for a in bpy.data.actions]
	out = {}
	for name, action in pairs:
		c = out.setdefault(name, {"seconds": 0.0, "peaks": {}})
		start, end = action.frame_range
		c["seconds"] = max(c["seconds"], round(float(end - start) / fps, 4))
		for bag in (b for layer in action.layers for s in layer.strips for b in s.channelbags):
			for fc in bag.fcurves:
				m = re.match(r'key_blocks\["(.+)"\]\.value$', fc.data_path)
				if not m or not len(fc.keyframe_points):
					continue
				peak = max(abs(k.co[1]) for k in fc.keyframe_points)
				if peak > 0.001:
					c["peaks"][m.group(1)] = round(max(peak, c["peaks"].get(m.group(1), 0.0)), 4)
	return out


def fbx_numbers(path):
	"""What the FBX itself says, which is what an engine reads: the unit (in centimetres), the nodes that carry a
	scale, and the head's box in centimetres (vertices times its node's scales times the unit)."""
	from io_scene_fbx import parse_fbx
	root, version = parse_fbx.parse(path)

	def child(e, name):
		return next((c for c in e.elems if c is not None and c.id == name), None)

	def props70(e):
		p = child(e, b"Properties70")
		return {c.props[0]: c.props[4:] for c in p.elems if c is not None} if p is not None else {}

	def name_of(e):
		return e.props[1].split(b"\x00\x01")[0].decode("utf-8", "replace")

	unit = float(props70(child(root, b"GlobalSettings")).get(b"UnitScaleFactor", [1.0])[0])
	objects = child(root, b"Objects")
	models, meshes = {}, {}
	for e in objects.elems:
		if e is None:
			continue
		if e.id == b"Model":
			models[e.props[0]] = (name_of(e), [float(v) for v in props70(e).get(b"Lcl Scaling", [1.0, 1.0, 1.0])])
		elif e.id == b"Geometry" and e.props[-1] == b"Mesh":
			v = child(e, b"Vertices")
			if v is not None:
				meshes[e.props[0]] = np.array(v.props[0], np.float64).reshape(-1, 3)
	parent_of = {}
	for c in child(root, b"Connections").elems:
		if c is not None and c.props[0] == b"OO":
			parent_of.setdefault(c.props[1], []).append(c.props[2])
	found = []
	for gid, co in meshes.items():
		model = next((p for p in parent_of.get(gid, []) if p in models), None)
		if model is None:
			continue
		scale, node = np.ones(3), model
		while node is not None:
			scale = scale * np.array(models[node][1])
			node = next((p for p in parent_of.get(node, []) if p in models), None)
		found.append((models[model][0].endswith("_Head"), len(co), co, scale))
	if not found:
		return None
	_, _, co, scale = max(found, key=lambda t: (t[0], t[1]))
	return {"version": int(version), "unit_cm": round(unit, 6),
	        "scaled_nodes": sorted(n for n, s in models.values() if max(abs(v - 1) for v in s) > 1e-4),
	        "size_cm": [round(float(v), 4) for v in np.ptp(co, axis=0) * np.abs(scale) * unit]}


def main():
	path, exp_path, out_path = read_args()
	bpy.ops.wm.read_factory_settings(use_empty=True)
	import_file(path)
	ext = os.path.splitext(path)[1].lower()
	res = {"file": os.path.basename(path)}
	ob = head_object()
	if ob is None:
		res["error"] = "no mesh arrived"
		json.dump(res, open(out_path, "w"), indent=1)
		return
	me = ob.data
	me.calc_loop_triangles()
	res["objects"] = sorted(o.name for o in bpy.data.objects if o.type == "MESH")
	res["armatures"] = [o.name for o in bpy.data.objects if o.type == "ARMATURE"]
	res["bones"] = bones()
	res["clips"] = clips(ext)
	res["vertices"] = len(me.vertices)
	res["triangles"] = len(me.loop_triangles)
	res["uv_layers"] = [u.name for u in me.uv_layers]
	res["shape_keys"] = [k.name for k in me.shape_keys.key_blocks] if me.shape_keys else []
	res["materials"] = [m.name for m in me.materials if m]
	res["images"] = sorted({(n.image.name, tuple(n.image.size)) for m in me.materials if m and m.use_nodes
	                        for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image} , key=lambda t: t[0])
	res["images"] = [[a, list(b)] for a, b in res["images"]]
	res["fcurve_actions"] = [a.name for a in bpy.data.actions]
	if ext == ".fbx":
		res["fbx"] = fbx_numbers(path)
	exp = np.load(exp_path)
	imp = world(ob)
	basis = exp["head_basis"].astype(np.float64) if "head_basis" in exp.files else None
	box = exp["bbox"] if "bbox" in exp.files else basis.max(0) - basis.min(0) if basis is not None else None
	scale = float((imp.max(0) - imp.min(0)).max() / max(box)) if box is not None and max(box) > 0 else 1.0
	unit = 1.0 / (100.0 if scale > 50 else 1.0)
	imp_m = imp * unit
	res["unit_scale"] = round(scale, 4)
	res["bbox_m"] = [round(float(v), 6) for v in imp_m.max(0) - imp_m.min(0)]
	res["height_m"] = round(float(res["bbox_m"][2]), 4)
	kb = me.shape_keys.key_blocks if me.shape_keys else []
	M = np.array(ob.matrix_world)[:3, :3]

	def coords(block):
		co = np.empty(len(me.vertices) * 3, np.float32)
		block.data.foreach_get("co", co)
		return co.reshape(-1, 3).astype(np.float64)

	rest = coords(kb[0]) if len(kb) else None
	res["shape_disp_mm"] = {k.name: round(float(np.linalg.norm((coords(k) - rest) @ M.T * unit, axis=1).max() * 1000), 4)
	                        for k in kb[1:]} if len(kb) else {}
	if basis is None:
		json.dump(res, open(out_path, "w"), indent=1)
		return
	idx, dist = match(imp_m, basis)
	res["basis_err_max_mm"] = round(float(dist.max() * 1000), 4)
	res["basis_err_mean_mm"] = round(float(dist.mean() * 1000), 4)
	# nose at the front: the expected most-forward point (min y) is where the import has its most forward point
	res["front_err_mm"] = round(float(abs(imp_m[:, 1].min() - basis[:, 1].min()) * 1000), 4)
	# the base mesh's bounding box against the expected one
	res["bbox_err_pct"] = round(float(np.abs((imp_m.max(0) - imp_m.min(0)) - (basis.max(0) - basis.min(0))).max()
	                                  / (basis.max(0) - basis.min(0)).max() * 100), 4)
	# shapes: every expected shape present with the same displacement at the matched points
	worst = 0.0
	worst_name = ""
	for name in exp.files:
		if not name.startswith("key_"):
			continue
		k = name[4:]
		if k not in kb:
			continue
		d_imp = ((coords(kb[k]) - rest) @ M.T * unit)[idx]
		d_exp = exp[name].astype(np.float64) - basis
		e = float(np.linalg.norm(d_imp - d_exp, axis=1).max() * 1000)
		if e > worst:
			worst, worst_name = e, k
	if "key_jawOpen" in exp.files:
		res["jawopen_travel_mm"] = round(float(np.linalg.norm(exp["key_jawOpen"] - basis, axis=1).max() * 1000), 2)
	res["shape_err_max_mm"] = round(worst, 4)
	res["shape_err_worst"] = worst_name
	json.dump(res, open(out_path, "w"), indent=1)


try:
	main()
except Exception:
	import traceback
	traceback.print_exc()
	json.dump({"error": traceback.format_exc().strip().splitlines()[-1]}, open(sys.argv[sys.argv.index("--") + 3], "w"))
