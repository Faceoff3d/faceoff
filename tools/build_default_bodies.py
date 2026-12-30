# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Build Face-Off's two default bodies (P10-01, P10-02) from MakeHuman's base mesh, through MPFB.

    "C:\\Program Files\\Blender Foundation\\Blender 5.0\\blender.exe" -b -P tools/build_default_bodies.py

For each kind it writes:
    faceoff/models/default_body_<kind>.blend   collection "Face-Off Body": FaceOff_Body and FaceOff_Rig (53 bones,
                                               A-pose, at most 4 weights a vertex), the head's own skin material
    faceoff/models/body_<kind>.npz             rest shape, bone ends, the change each slider end makes, and which
                                               body vertex every default head vertex is
The head files are read, not changed. MakeHuman's mesh, targets, rig and weights are CC0.
"""
import ast
import os

import bmesh
import bpy
import numpy as np
from mathutils import kdtree

from bl_ext.blender_org.mpfb.services import HumanService, LocationService, TargetService

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(os.path.dirname(HERE), "faceoff", "models")
TARGETS = LocationService.get_mpfb_data("targets")
BODY = 13380                                             # hm08's body; helpers and joint cubes follow

with open(os.path.join(HERE, "build_default_heads.py"), encoding="utf-8") as f:
	for node in ast.parse(f.read()).body:                # the heads' own macro values, so head and body match
		if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "KINDS":
			KINDS = ast.literal_eval(node.value)

# slider -> macro name, or a detail target (decr file, incr file)
SLIDERS = {
	"weight": "weight",
	"muscle": "muscle",
	"shoulders": "measure-shoulder-dist",
	"waist": "measure-waist-circ",
	"hips": "measure-hips-circ",
	"age": "age",
	"masculine": "gender",
}
# where a macro slider's two ends are, when not 0 and 1. MakeHuman's age: 0 is a baby, 0.5 about 25 years, 1 about 90;
# the heads are grown-ups, so the young end stops in the teens. Its gender: 0 is female, 1 male.
ENDS = {"age": (0.35, 1.0)}
MACROS = ("weight", "muscle", "age", "gender")


def find_target(name):
	for root, _dirs, files in os.walk(TARGETS):
		for f in files:
			if f == name + ".target.gz":
				return os.path.join(root, f)
	raise RuntimeError(f"MakeHuman target missing: {name}")


def clear():
	for o in list(bpy.data.objects):
		bpy.data.objects.remove(o, do_unlink=True)
	for c in list(bpy.data.collections):
		bpy.data.collections.remove(c)
	bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)


def make(spec, slider=None, end=0):
	"""A full MPFB human with one slider at one end; returns (mesh object, rig, body coordinates)."""
	clear()
	macro = dict(spec["macro"])
	if slider and SLIDERS[slider] in MACROS:
		macro[SLIDERS[slider]] = ENDS.get(slider, (0.0, 1.0))[1 if end > 0 else 0]
	bm = HumanService.create_human(macro_detail_dict=macro, mask_helpers=False)
	if slider and SLIDERS[slider] not in MACROS:
		name = f"{SLIDERS[slider]}-{'incr' if end > 0 else 'decr'}"
		TargetService.load_target(bm, find_target(name), weight=1.0)
	rig = HumanService.add_builtin_rig(bm, "game_engine")
	bpy.context.view_layer.update()
	ev = bm.evaluated_get(bpy.context.evaluated_depsgraph_get())
	me = ev.to_mesh()
	mw = np.array(bm.matrix_world)
	co = np.array([v.co for v in me.vertices], float) @ mw[:3, :3].T + mw[:3, 3]
	ev.to_mesh_clear()
	return bm, rig, co[:BODY]


def bone_ends(rig):
	mw = rig.matrix_world
	return np.array([[mw @ b.head_local, mw @ b.tail_local] for b in rig.data.bones], float)


def head_map(kind, co):
	"""For every default head vertex, the body vertex it is; and the head's neck ring."""
	with bpy.data.libraries.load(os.path.join(MODELS, f"default_head_{kind}.blend"), link=False) as (src, dst):
		dst.collections = ["Face-Off Head"]
	coll = dst.collections[0]
	head = next(o for o in coll.all_objects if o.name.split(".")[0] == "FaceOff_Head")
	tree = kdtree.KDTree(len(co))
	for i, p in enumerate(co):
		tree.insert(p, i)
	tree.balance()
	index, worst = [], 0.0
	for v in head.data.vertices:                         # the basis: what the fit starts from
		_p, i, d = tree.find(head.matrix_world @ v.co)
		index.append(i)
		worst = max(worst, d)
	if worst > 0.0005:
		raise RuntimeError(f"{kind}: the head is not on the body ({worst * 1000:.2f} mm); were the macros changed?")
	# open edges of the head; the neck ring is the lowest loop of them
	h = bmesh.new()
	h.from_mesh(head.data)
	edges = [e for e in h.edges if len(e.link_faces) == 1]
	near = {}
	for e in edges:
		a, b = (v.index for v in e.verts)
		near.setdefault(a, set()).add(b)
		near.setdefault(b, set()).add(a)
	loops, left = [], set(near)
	while left:
		stack, loop = [left.pop()], []
		while stack:
			i = stack.pop()
			loop.append(i)
			for j in near[i] & left:
				left.discard(j)
				stack.append(j)
		loops.append(loop)
	ring = min(loops, key=lambda lp: np.mean([head.data.vertices[i].co.z for i in lp]))
	h.free()
	material = head.data.materials[0]
	return head, coll, material, np.array(index), np.array(sorted(ring)), worst


def build(kind, spec):
	deltas, bone_deltas = {}, {}
	_bm, rig, base = make(spec)
	bones = bone_ends(rig)
	variants = {}
	for slider in SLIDERS:
		for end in (-1, 1):
			_bm, rig_v, co = make(spec, slider, end)
			variants[f"{slider}{'+' if end > 0 else '-'}"] = (co, bone_ends(rig_v))

	bm, rig, base = make(spec)
	_head, head_coll, material, index, ring, worst = head_map(kind, base)
	anchor = index[ring]
	for name, (co, ends) in variants.items():
		move = (co - base)[anchor].mean(0)               # the neck stays where the head is
		deltas[name] = (co - base - move).astype(np.float32)
		bone_deltas[name] = (ends - bones - move).astype(np.float32)

	# body only: helpers off, at most 4 weights, weights summing to one
	names = {b.name for b in rig.data.bones}
	group_names = [g.name for g in bm.vertex_groups]
	weights = []
	for v in list(bm.data.vertices)[:BODY]:
		w = sorted(((group_names[g.group], g.weight) for g in v.groups if group_names[g.group] in names and g.weight > 0),
		           key=lambda x: -x[1])[:4]
		total = sum(x for _n, x in w)
		if not total:
			raise RuntimeError(f"{kind}: body vertex {v.index} has no bone weight")
		weights.append([(n, x / total) for n, x in w])
	faces = [list(p.vertices) for p in bm.data.polygons if max(p.vertices) < BODY]
	uv_all = bm.data.uv_layers.active.data
	uvs = [tuple(uv_all[li].uv) for p in bm.data.polygons if max(p.vertices) < BODY for li in p.loop_indices]

	me = bpy.data.meshes.new("FaceOff_Body")
	me.from_pydata(base.tolist(), [], faces)
	layer = me.uv_layers.new(name="UVMap")
	layer.data.foreach_set("uv", np.array(uvs, np.float32).ravel())
	me.materials.append(material)
	for p in me.polygons:
		p.use_smooth = True
	body = bpy.data.objects.new("FaceOff_Body", me)
	groups = {n: body.vertex_groups.new(name=n) for n in sorted(names)}
	for i, w in enumerate(weights):
		for n, x in w:
			groups[n].add([i], x, "REPLACE")

	coll = bpy.data.collections.new("Face-Off Body")
	bpy.context.scene.collection.children.link(coll)
	rig_world = rig.matrix_world.copy()
	rig.parent = None
	rig.matrix_world = rig_world
	for c in list(rig.users_collection):
		c.objects.unlink(rig)
	rig.name, rig.data.name = "FaceOff_Rig", "FaceOff_Rig"
	coll.objects.link(rig)
	coll.objects.link(body)
	bpy.context.view_layer.objects.active = rig                    # bring the rig's own origin to the world's
	for o in bpy.context.view_layer.objects:
		o.select_set(o is rig)
	bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
	body.parent = rig
	body.modifiers.new("Armature", "ARMATURE").object = rig
	for o in (body, rig):
		o["faceoff_default_body"] = kind

	np.savez_compressed(os.path.join(MODELS, f"body_{kind}.npz"),
	                    base=base.astype(np.float32), bones=bones.astype(np.float32),
	                    bone_names=np.array([b.name for b in rig.data.bones]),
	                    head_index=index.astype(np.int32), head_ring=ring.astype(np.int32),
	                    **{"d_" + k: v for k, v in deltas.items()},
	                    **{"b_" + k: v for k, v in bone_deltas.items()})
	path = os.path.join(MODELS, f"default_body_{kind}.blend")
	bpy.data.libraries.write(path, {coll}, fake_user=True, compress=True)
	print(f"[bodies] {kind}: {len(me.vertices)} vertices, {len(rig.data.bones)} bones, head {len(index)} vertices "
	      f"(worst match {worst * 1000:.3f} mm), neck ring {len(ring)}; wrote {path}", flush=True)


for kind, spec in KINDS.items():
	build(kind, spec)
print("[bodies] done", flush=True)
