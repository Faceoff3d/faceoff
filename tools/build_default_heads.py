# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Build Face-Off's two default heads (male and female) from MakeHuman's base mesh, through MPFB.

    blender -b --factory-startup --addons ... is NOT needed; run with the owner's Blender, where MPFB and its
    MakeHuman system assets are installed:
    "C:\\Program Files\\Blender Foundation\\Blender 5.0\\blender.exe" -b -P tools/build_default_heads.py

    ... -P tools/build_default_heads.py -- --eyes-only     builds only the eyes again, on the head files as they
                                                           are (no MPFB needed; --factory-startup is fine)

Writes faceoff/models/default_head_male.blend and default_head_female.blend. Each holds one collection,
"Face-Off Head", with:
    FaceOff_Head        head and neck (MakeHuman base mesh, cut below the shoulders), its UVs, a simple
                        skin material with the skin picture packed in, the 52 ARKit face shape keys, and the
                        lid snap FaceOff_EyeSeat (P9-01: the lids laid on the eyeballs)
    FaceOff_Head_Brows  eyebrows
    FaceOff_Eye_L, FaceOff_Eye_R, FaceOff_EyeLining_L/R, FaceOff_EyeLashes, FaceOff_EyeShadow_L/R
                        Face-Off's own eyes (faceoff/eyes.py, eye_details.py), seated on this head
Standing at real size, feet at z = 0 (cut away), facing -Y, as Face-Off expects.
The lashes are Face-Off's own (faceoff/eye_details.py makes them from the lid rim); MakeHuman's are not used.

Licence: the MakeHuman base mesh, skins, eyebrows and the Faceunits 01 ARKit targets were all
released as CC0 by the MakeHuman project (see the headers of the .obj, .mhclo and .mhmat files).
"""
import os
import sys


import bpy
import bmesh
import numpy as np

EYES_ONLY = "--eyes-only" in sys.argv
if not EYES_ONLY:
	from bl_ext.blender_org.mpfb.services import (ExportService, FaceService, HumanService, LocationService,
	                                              ObjectService, TargetService)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from faceoff import metrics as M  # noqa: E402
from faceoff import engine as E  # noqa: E402
from faceoff import eyes as EY  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "faceoff", "models")
EYE_DATA = os.path.join(os.path.dirname(HERE), "faceoff", "data", "eyes")
DATA = None if EYES_ONLY else LocationService.get_user_data()

KINDS = {
	"male": {"macro": {"gender": 1.0, "age": 0.5, "muscle": 0.5, "weight": 0.5, "proportions": 0.5, "height": 0.5,
	                   "cupsize": 0.5, "firmness": 0.5, "race": {"caucasian": 0.34, "african": 0.33, "asian": 0.33}},
	         "skin": "young_caucasian_male", "brows": "eyebrow001"},
	"female": {"macro": {"gender": 0.0, "age": 0.5, "muscle": 0.5, "weight": 0.5, "proportions": 0.5, "height": 0.5,
	                     "cupsize": 0.5, "firmness": 0.5, "race": {"caucasian": 0.34, "african": 0.33, "asian": 0.33}},
	           "skin": "young_caucasian_female", "brows": "eyebrow010"},
}
KEEP_BELOW_TOP = 0.32     # metres of the body kept below the top of the head (head, neck, top of the shoulders)


def log(*a):
	print("[heads]", *a, flush=True)


def clear():
	for o in list(bpy.data.objects):
		bpy.data.objects.remove(o, do_unlink=True)
	for c in list(bpy.data.collections):
		bpy.data.collections.remove(c)
	bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)


def diffuse_image(ob):
	"""The colour picture MPFB put on this object's material."""
	for slot in ob.material_slots:
		mat = slot.material
		if not mat or not mat.node_tree:
			continue
		imgs = [n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
		for img in imgs:
			low = img.name.lower()
			if "diffuse" in low or "_eye" in low or "eyebrow" in low or "color" in low:
				return img
		if imgs:
			return imgs[0]
	return None


def simple_material(name, img, alpha=False):
	"""Principled BSDF with the picture as base colour (and alpha), picture packed into the file."""
	mat = bpy.data.materials.new(name)
	mat.use_nodes = True
	nt = mat.node_tree
	bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
	bsdf.inputs["Roughness"].default_value = 0.6
	tex = nt.nodes.new("ShaderNodeTexImage")
	tex.location = (-400, 200)
	tex.image = img
	nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
	if alpha:
		nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
		try:
			mat.surface_render_method = "DITHERED"
		except Exception:
			mat.blend_method = "HASHED"
	if img and not img.packed_file:
		img.pack()
	return mat


def set_material(ob, mat):
	ob.data.materials.clear()
	ob.data.materials.append(mat)
	for p in ob.data.polygons:
		p.material_index = 0


def cut_below(ob, z_cut):
	"""Delete the body below z_cut (shape keys survive: bmesh carries them)."""
	bm = bmesh.new()
	bm.from_mesh(ob.data)
	M = ob.matrix_world
	gone = [v for v in bm.verts if (M @ v.co).z < z_cut]
	bmesh.ops.delete(bm, geom=gone, context="VERTS")
	bm.to_mesh(ob.data)
	bm.free()
	ob.data.update()


def remove_inside(ob, rays=96, closed=0.80):
	"""Delete the geometry that cannot be seen from outside: MakeHuman's mouth and nose cavities. Left in, the
	fit puts control points inside the head that nothing in a photo can hold still, and it bends the face
	around them. Which vertices those are is decided by faceoff/metrics.py (the tests use the same check)."""
	me = ob.data
	inside = M.inside_vertices(ob, rays=rays, closed=closed)
	bm = bmesh.new()
	bm.from_mesh(me)
	bm.verts.ensure_lookup_table()
	bmesh.ops.delete(bm, geom=[bm.verts[i] for i in inside], context="VERTS")
	loose = [v for v in bm.verts if not v.link_faces]
	bmesh.ops.delete(bm, geom=loose, context="VERTS")
	bm.to_mesh(me)
	bm.free()
	me.update()
	return len(inside)


def world_coords(ob):
	n = len(ob.data.vertices)
	co = np.empty(n * 3, np.float32)
	ob.data.vertices.foreach_get("co", co)
	Mw = np.array(ob.matrix_world)
	return co.reshape(n, 3).astype(float) @ Mw[:3, :3].T + Mw[:3, 3]


def build_eyes(kind, head, others):
	"""Face-Off's own eyes on a finished head: eyeballs, linings, lashes, eye shadow, seated on its lids (P9-01,
	P9-05). The eyeLook shapes are left as MakeHuman made them: each head's are cleared of the eyeballs when it
	is first seated in a session, for the shape it has then."""
	for ob in [o for o in list(bpy.data.objects) if EY.owns(o) or o.name.startswith("FaceOff_Head_Eyes")]:
		me = ob.data
		bpy.data.objects.remove(ob, do_unlink=True)
		if isinstance(me, bpy.types.Mesh) and me.users == 0:
			bpy.data.meshes.remove(me)
	EY._cache.clear()
	E.forget_caches()
	s = E.new_session(head, followers=[o.name for o in others])
	blk = EY.block_for(head, [])
	blk["model"] = "ball"
	s["eyes"] = blk
	seat = EY.after_apply(s)
	if seat is None:
		raise RuntimeError(f"{kind}: no lid openings found; the eyes were not built")
	EY.unfix_look_keys(head)
	made = EY.eye_objects(s)
	for o in made:
		o["faceoff_default_head"] = kind
	log(f"{kind}: eyes seated, centres {seat['L']['centre']} {seat['R']['centre']}, gap {seat['gap_mean_mm']} mm mean "
	    f"{seat['gap_max_mm']} max, lids moved up to {seat['snap_max_mm']} mm; objects {sorted(o.name for o in made)}")
	return made


def eyes_only(kind):
	"""Build only the eyes again on a head file as it is."""
	clear()
	path = os.path.join(OUT, f"default_head_{kind}.blend")
	with bpy.data.libraries.load(path, link=False) as (src, dst):
		dst.collections = ["Face-Off Head"]
	coll = dst.collections[0]
	bpy.context.scene.collection.children.link(coll)
	head = next(o for o in coll.all_objects if o.name == "FaceOff_Head")
	others = [o for o in coll.all_objects if o is not head and not EY.owns(o) and not o.name.startswith("FaceOff_Head_Eyes")]
	build_eyes(kind, head, others)
	bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
	for img in bpy.data.images:
		if img.users and img.source == "FILE" and not img.packed_file:
			img.pack()
	bpy.data.libraries.write(path, {coll}, fake_user=True, compress=True)
	log(f"{kind}: {len(head.data.vertices)} vertices; eyes built again; wrote {path}")


def build(kind, spec):
	clear()
	bm = HumanService.create_human(macro_detail_dict=spec["macro"])
	HumanService.add_builtin_rig(bm, "default")
	for path, t in [(("eyebrows", spec["brows"], spec["brows"] + ".mhclo"), "Eyebrows")]:
		HumanService.add_mhclo_asset(os.path.join(DATA, *path), bm, asset_type=t, subdiv_levels=0)
	HumanService.set_character_skin(os.path.join(DATA, "skins", spec["skin"], spec["skin"] + ".mhmat"), bm,
	                                skin_type="MAKESKIN")
	coll = bpy.data.collections.new("Face-Off Head")
	bpy.context.scene.collection.children.link(coll)
	copy = ExportService.create_character_copy(bm, name_suffix="", place_in_collection=coll)
	body = ObjectService.find_object_of_type_amongst_nearest_relatives(copy)
	TargetService.bake_targets(body)
	FaceService.load_targets(body, load_microsoft_visemes=False, load_meta_visemes=False, load_arkit_faceunits=True)
	FaceService.interpolate_targets(body)
	ExportService.bake_modifiers_remove_helpers(body, bake_masks=True, bake_subdiv=False, remove_helpers=True,
	                                            also_proxy=True)
	for o in list(bpy.data.objects):
		if coll not in o.users_collection:
			bpy.data.objects.remove(o, do_unlink=True)
	meshes = [o for o in coll.all_objects if o.type == "MESH"]
	brows = next(o for o in meshes if spec["brows"] in o.name)
	# no rig: unparent everything, keep where it is, drop armature modifiers and the armature
	for o in meshes:
		mw = o.matrix_world.copy()
		o.parent = None
		o.matrix_world = mw
		for m in list(o.modifiers):
			if m.type == "ARMATURE":
				o.modifiers.remove(m)
		for vg in list(o.vertex_groups):
			o.vertex_groups.remove(vg)
	for o in list(coll.all_objects):
		if o.type != "MESH":
			bpy.data.objects.remove(o, do_unlink=True)
	skin_img = diffuse_image(body)
	brow_img = bpy.data.images.load(os.path.join(DATA, "eyebrows", spec["brows"], spec["brows"] + ".png"))
	set_material(body, simple_material("FaceOff_Skin", skin_img))
	set_material(brows, simple_material("FaceOff_Brows", brow_img, alpha=True))
	top = max((body.matrix_world @ v.co).z for v in body.data.vertices)
	cut_below(body, top - KEEP_BELOW_TOP)
	gone = remove_inside(body)
	body.name, body.data.name = "FaceOff_Head", "FaceOff_Head"
	brows.name, brows.data.name = "FaceOff_Head_Brows", "FaceOff_Head_Brows"
	for o in (body, brows):
		o["faceoff_default_head"] = kind
	build_eyes(kind, body, [brows])
	bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
	for img in bpy.data.images:
		if img.users and img.source == "FILE" and not img.packed_file:
			img.pack()
	keys = len(body.data.shape_keys.key_blocks) - 1 if body.data.shape_keys else 0
	path = os.path.join(OUT, f"default_head_{kind}.blend")
	bpy.data.libraries.write(path, {coll}, fake_user=True, compress=True)
	log(f"{kind}: {len(body.data.vertices)} vertices, {keys} face shape keys, top of head z {top:.3f}, "
	    f"{gone} inside vertices removed, skin {skin_img.name if skin_img else None}; wrote {path}")


os.makedirs(OUT, exist_ok=True)
for kind, spec in KINDS.items():
	if EYES_ONLY:
		eyes_only(kind)
	else:
		build(kind, spec)
log("done")
