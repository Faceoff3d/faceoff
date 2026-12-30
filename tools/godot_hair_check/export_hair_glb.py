# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Blender part of the Godot hair check (P7-07 test 4): the male default head with one own style fitted on it, written
as a GLB for tools/godot_hair_check/render_hair.gd.

    blender -b --factory-startup -P tools/godot_hair_check/export_hair_glb.py -- <style id> <out.glb>

Objects in the file: "Head" (opaque, plain grey), "Hair" (the style with the add-on's hair material: alpha clip, two-sided)
and "Control" (the same shell pulled down to 0.02 mm off the skin: a layer that is expected to z-fight, so the check
can show that it would see z-fighting if there were any).
"""
import os
import sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from faceoff import hair_fit as HF  # noqa: E402
from faceoff import hair_library as L  # noqa: E402
from faceoff import hair_material as HM  # noqa: E402

CONTROL_MM = 0.02


def main():
	sid, out = sys.argv[sys.argv.index("--") + 1:][:2]
	for o in list(bpy.data.objects):
		bpy.data.objects.remove(o, do_unlink=True)
	path = os.path.join(ROOT, "faceoff", "models", "default_head_male.blend")
	with bpy.data.libraries.load(path, link=False) as (src, dst):
		dst.objects = ["FaceOff_Head"]
	head = dst.objects[0]
	bpy.context.scene.collection.objects.link(head)
	head.name = "Head"
	if head.data.shape_keys:
		head.shape_key_clear()
	head.modifiers.clear()
	grey = bpy.data.materials.new("Head grey")
	grey.use_nodes = True
	b = next(n for n in grey.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
	b.inputs["Base Color"].default_value = (0.62, 0.48, 0.42, 1)
	head.data.materials.clear()
	head.data.materials.append(grey)
	e = L.get(sid)
	me = HF.new_mesh(e, "Hair")
	hair = bpy.data.objects.new("Hair", me)
	bpy.context.scene.collection.objects.link(hair)
	HF.fit_object(hair, head, e, keys=False)
	if hair.data.shape_keys:
		hair.shape_key_clear()
	me.materials.append(HM.make_material(e, HM.HAIR_COLOURS["black"][1], name="Hair"))
	HM.write_root_shade(hair, HM.DEFAULT_ROOT)
	# the control: the under-layer faces only, each vertex 0.02 mm off the skin
	ctrl_me = me.copy()
	ctrl = bpy.data.objects.new("Control", ctrl_me)
	bpy.context.scene.collection.objects.link(ctrl)
	n_under = int(e["geometry"].get("under_faces", 0)) or len(ctrl_me.polygons)
	import bmesh
	bm = bmesh.new()
	bm.from_mesh(ctrl_me)
	bm.faces.ensure_lookup_table()
	bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.index >= n_under], context="FACES")
	dg = bpy.context.evaluated_depsgraph_get()
	tree = BVHTree.FromObject(head, dg)
	moved = []
	for v in bm.verts:
		loc, nrm, _, dist = tree.find_nearest(v.co)
		if loc is not None:
			v.co = loc + nrm * (CONTROL_MM / 1000.0)
			moved.append(dist)
	bm.to_mesh(ctrl_me)
	bm.free()
	for o in bpy.data.objects:
		o.select_set(o.name in ("Head", "Hair", "Control"))
	bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", use_selection=True, export_apply=True,
	                          export_morph=False, export_skins=False, export_animations=False)
	print(f"[godot_hair] {sid}: {len(me.vertices)} hair vertices, under-layer {n_under} faces, "
	      f"shell height over the skin {np.min(moved) * 1000:.2f} to {np.max(moved) * 1000:.2f} mm -> {out}", flush=True)


main()
