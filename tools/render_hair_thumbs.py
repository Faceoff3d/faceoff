# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Render the hair library's thumbnails (P7-02): 256 x 256, each style on the male default head (the female head for
styles tagged "women"), the head in neutral grey, the hair in its original colour; the same 3/4 front camera
direction and light for all (scalp styles framed to the whole style, brows and facial hair closer). Also writes a
contact sheet of every thumbnail to tests/output/hair_contact.png (not committed).

    "C:\\Program Files\\Blender Foundation\\Blender 5.0\\blender.exe" -b --factory-startup -P tools/render_hair_thumbs.py -- [--only id ...] [--missing]
"""
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from faceoff import hair_fit as HF  # noqa: E402
from faceoff import hair_library as L  # noqa: E402

SIZE = 256
CONTACT = os.path.join(ROOT, "tests", "output", "hair_contact.png")
YAW = math.radians(-35)          # 3/4 from the front, from the head's right (camera on -Y, turned towards -X)
PITCH = math.radians(8)


def log(*a):
	print("[thumbs]", *a, flush=True)


def load_head(kind):
	path = os.path.join(ROOT, "faceoff", "models", f"default_head_{kind}.blend")
	with bpy.data.libraries.load(path, link=False) as (src, dst):
		dst.collections = ["Face-Off Head"]
	coll = dst.collections[0]
	coll.name = f"Head {kind}"
	bpy.context.scene.collection.children.link(coll)
	grey = bpy.data.materials.get("Thumb Grey") or bpy.data.materials.new("Thumb Grey")
	grey.use_nodes = True
	bsdf = next(n for n in grey.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
	bsdf.inputs["Base Color"].default_value = (0.42, 0.42, 0.42, 1)
	bsdf.inputs["Roughness"].default_value = 0.6
	head = next(o for o in coll.all_objects if o.name.startswith("FaceOff_Head") and o.type == "MESH"
	            and not o.name.startswith(("FaceOff_Head_Brows", "FaceOff_Head_Eyes")))
	head.data.materials.clear()
	head.data.materials.append(grey)
	for o in [o for o in coll.all_objects if o is not None]:
		if o.data is not None and o.data.shape_keys:
			for kb in o.data.shape_keys.key_blocks[1:]:
				kb.value = 0.0
	return {"coll": coll, "head": head, "brows": [o for o in coll.all_objects if o.name.startswith("FaceOff_Head_Brows")]}


def hair_material(entry):
	mat = bpy.data.materials.new("Thumb " + entry["id"])
	mat.use_nodes = True
	nt = mat.node_tree
	bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
	bsdf.inputs["Roughness"].default_value = 0.55
	tex = nt.nodes.new("ShaderNodeTexImage")
	tex.image = bpy.data.images.load(os.path.join(entry["_dir"], entry["material"]["diffuse"]), check_existing=True)
	rnd = nt.nodes.new("ShaderNodeMath")
	rnd.operation = "ROUND"
	nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
	nt.links.new(tex.outputs["Alpha"], rnd.inputs[0])
	nt.links.new(rnd.outputs[0], bsdf.inputs["Alpha"])
	mat.surface_render_method = "DITHERED"
	mat.use_backface_culling = False
	return mat


def setup_scene():
	sc = bpy.context.scene
	sc.render.engine = "BLENDER_EEVEE"
	try:
		sc.eevee.taa_render_samples = 16
	except AttributeError:
		pass
	sc.render.resolution_x = sc.render.resolution_y = SIZE
	sc.render.resolution_percentage = 100
	sc.render.film_transparent = False
	sc.render.image_settings.file_format = "PNG"
	sc.render.image_settings.color_mode = "RGB"
	sc.view_settings.view_transform = "Standard"
	world = bpy.data.worlds.new("Thumb World")
	world.use_nodes = True
	bg = world.node_tree.nodes.get("Background")
	bg.inputs["Color"].default_value = (0.72, 0.74, 0.77, 1)
	bg.inputs["Strength"].default_value = 0.9
	sc.world = world
	sun = bpy.data.objects.new("Thumb Sun", bpy.data.lights.new("Thumb Sun", "SUN"))
	sun.data.energy = 3.0
	sun.rotation_euler = (math.radians(50), 0, math.radians(-30))
	sc.collection.objects.link(sun)
	cam = bpy.data.objects.new("Thumb Camera", bpy.data.cameras.new("Thumb Camera"))
	cam.data.type = "ORTHO"
	sc.collection.objects.link(cam)
	sc.camera = cam
	return cam


def frame(cam, pts):
	"""Point the camera (fixed direction) at these points, orthographic, with a margin."""
	R = Matrix.Rotation(YAW, 4, "Z") @ Matrix.Rotation(math.radians(90) - PITCH, 4, "X")
	Rn = np.array(R)[:3, :3]
	local = pts @ Rn            # camera axes: x right, y up, z back
	lo, hi = local.min(0), local.max(0)
	c = (lo + hi) / 2
	ext = max(hi[0] - lo[0], hi[1] - lo[1]) * 1.12
	centre = Rn @ np.array([c[0], c[1], 0.0])
	back = Rn @ np.array([0, 0, 1.0])
	cam.matrix_world = Matrix.Translation(Vector(centre + back * (hi[2] + 1.0))) @ R
	cam.data.ortho_scale = float(ext)
	cam.data.clip_end = 10.0


def main():
	argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
	only = [a for a in argv if not a.startswith("--")]
	missing = "--missing" in argv
	for o in list(bpy.data.objects):
		bpy.data.objects.remove(o, do_unlink=True)
	cam = setup_scene()
	heads = {k: load_head(k) for k in L.HEAD_KINDS}
	entries = [e for e in L.entries(refresh=True) if not e.get("_user")]
	t0 = time.time()
	done = 0
	for e in entries:
		thumb = os.path.join(e["_dir"], "thumb.png")
		if (only and e["id"] not in only) or (missing and os.path.isfile(thumb)):
			continue
		kind = "female" if e["tags"]["gender"] == "women" else "male"
		for k, h in heads.items():
			for o in [o for o in h["coll"].all_objects if o is not None]:
				o.hide_render = k != kind or (e["kind"] == "brows" and o in h["brows"])
		head = heads[kind]["head"]
		me = HF.new_mesh(e, "Thumb " + e["id"])
		ob = bpy.data.objects.new("Thumb " + e["id"], me)
		bpy.context.scene.collection.objects.link(ob)
		try:
			HF.fit_object(ob, head, e, keys=False)
			me.materials.append(hair_material(e))
			X = HF.E.rest_coords(head)
			P = HF.E.rest_coords(ob)
			top = X[:, 2].max()
			if e["kind"] == "scalp":
				pts = np.concatenate([P, X[X[:, 2] > top - 0.26]])
			else:
				lo, hi = P[:, 2].min(), P[:, 2].max()
				pts = np.concatenate([P, X[(X[:, 2] > lo - 0.03) & (X[:, 2] < hi + 0.03) & (np.abs(X[:, 0]) < 0.09)
				                           & (X[:, 1] < np.median(X[:, 1]))]])
			frame(cam, pts)
			bpy.context.scene.render.filepath = thumb
			bpy.ops.render.render(write_still=True)
			done += 1
		finally:
			mats = list(me.materials)
			bpy.data.objects.remove(ob, do_unlink=True)
			bpy.data.meshes.remove(me)
			for m in mats:
				bpy.data.materials.remove(m)
	log(f"{done} thumbnails in {time.time() - t0:.1f} s")
	contact(entries)


def contact(entries):
	thumbs = [os.path.join(e["_dir"], "thumb.png") for e in entries if os.path.isfile(os.path.join(e["_dir"], "thumb.png"))]
	if not thumbs:
		return
	cols = min(12, len(thumbs))
	rows = (len(thumbs) + cols - 1) // cols
	sheet = np.ones((rows * SIZE, cols * SIZE, 4), np.float32)
	for i, p in enumerate(thumbs):
		img = bpy.data.images.load(p, check_existing=False)
		px = np.empty(SIZE * SIZE * 4, np.float32)
		if tuple(img.size) == (SIZE, SIZE):
			img.pixels.foreach_get(px)
			r, c = divmod(i, cols)
			y0 = (rows - 1 - r) * SIZE
			sheet[y0:y0 + SIZE, c * SIZE:(c + 1) * SIZE] = px.reshape(SIZE, SIZE, 4)
		bpy.data.images.remove(img)
	os.makedirs(os.path.dirname(CONTACT), exist_ok=True)
	img = bpy.data.images.new("contact", cols * SIZE, rows * SIZE)
	img.pixels.foreach_set(sheet.ravel())
	img.filepath_raw = CONTACT
	img.file_format = "PNG"
	img.save()
	log(f"contact sheet of {len(thumbs)}: {CONTACT}")


main()
