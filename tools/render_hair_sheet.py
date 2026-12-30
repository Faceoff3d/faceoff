# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The contact sheet of Face-Off's own hair styles (P7-07 test 3): each style on the male and the female default head,
front and side, in Black and in Light brown, with the add-on's own hair material (hair_material.make_material).

Two steps:
    1. Blender renders the tiles (EEVEE, 192 px) into tests/output/hair_originals/tiles/:
       "C:\\Program Files\\Blender Foundation\\Blender 5.0\\blender.exe" -b --factory-startup -P tools/render_hair_sheet.py -- [ids ...] [--user DIR]
       (no ids: every fo_* style of the library; --user also lists the styles in that user folder)
    2. System Python with Pillow joins them, with labels, into tests/output/hair_originals/contact_sheet.png:
       python -I tools/render_hair_sheet.py --join [ids ...]
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "tests", "output", "hair_originals")
TILES = os.path.join(OUT, "tiles")
SIZE = 192
COLOURS = (("black", "Black"), ("light_brown", "Light brown"))
VIEWS = (("front", "front"), ("side", "side"))
HEADS = ("male", "female")


def columns():
	return [(c, k, v) for c, _ in COLOURS for k in HEADS for v, _ in VIEWS]


# ---------------------------------------------------------------- Blender: the tiles
def render(ids, user):
	import bpy
	import numpy as np
	from mathutils import Matrix, Vector
	sys.path.insert(0, ROOT)
	if user:
		os.environ["FACEOFF_HAIR_USER_DIR"] = user
	from faceoff import hair_fit as HF
	from faceoff import hair_library as L
	from faceoff import hair_material as HM
	for o in list(bpy.data.objects):
		bpy.data.objects.remove(o, do_unlink=True)
	sc = bpy.context.scene
	sc.render.engine = "BLENDER_EEVEE"
	try:
		sc.eevee.taa_render_samples = 16
	except AttributeError:
		pass
	sc.render.resolution_x = sc.render.resolution_y = SIZE
	sc.render.resolution_percentage = 100
	sc.render.image_settings.file_format = "PNG"
	sc.render.image_settings.color_mode = "RGB"
	sc.view_settings.view_transform = "Standard"
	world = bpy.data.worlds.new("Sheet World")
	world.use_nodes = True
	bg = world.node_tree.nodes.get("Background")
	bg.inputs["Color"].default_value = (0.80, 0.81, 0.83, 1)
	bg.inputs["Strength"].default_value = 0.9
	sc.world = world
	sun = bpy.data.objects.new("Sheet Sun", bpy.data.lights.new("Sheet Sun", "SUN"))
	sun.data.energy = 3.0
	sun.rotation_euler = (math.radians(45), 0, math.radians(-25))
	sc.collection.objects.link(sun)
	cam = bpy.data.objects.new("Sheet Camera", bpy.data.cameras.new("Sheet Camera"))
	cam.data.type = "ORTHO"
	sc.collection.objects.link(cam)
	sc.camera = cam
	skin = bpy.data.materials.new("Sheet Skin")
	skin.use_nodes = True
	b = next(n for n in skin.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
	b.inputs["Base Color"].default_value = (0.55, 0.42, 0.36, 1)
	b.inputs["Roughness"].default_value = 0.6
	heads = {}
	for k in HEADS:
		path = os.path.join(ROOT, "faceoff", "models", f"default_head_{k}.blend")
		with bpy.data.libraries.load(path, link=False) as (src, dst):
			dst.collections = ["Face-Off Head"]
		coll = dst.collections[0]
		coll.name = f"Head {k}"
		sc.collection.children.link(coll)
		head = next(o for o in coll.all_objects if o.name.startswith("FaceOff_Head") and o.type == "MESH"
		            and not o.name.startswith(("FaceOff_Head_Brows", "FaceOff_Head_Eyes")))
		head.data.materials.clear()
		head.data.materials.append(skin)
		for o in coll.all_objects:
			if o is not None and o.data is not None and getattr(o.data, "shape_keys", None):
				for kb in o.data.shape_keys.key_blocks[1:]:
					kb.value = 0.0
		heads[k] = {"coll": coll, "head": head}
	entries = [e for e in L.entries(refresh=True) if (e["id"] in ids if ids else e["id"].startswith("fo_"))]
	os.makedirs(TILES, exist_ok=True)
	done = []
	for e in entries:
		for k in HEADS:
			for kk, h in heads.items():
				for o in h["coll"].all_objects:
					if o is not None:
						o.hide_render = kk != k
			head = heads[k]["head"]
			me = HF.new_mesh(e, "Sheet " + e["id"])
			ob = bpy.data.objects.new("Sheet " + e["id"], me)
			sc.collection.objects.link(ob)
			try:
				HF.fit_object(ob, head, e, keys=False)
				me.materials.append(HM.make_material(e, HM.HAIR_COLOURS["black"][1], name="Sheet hair " + e["id"]))
				HM.write_root_shade(ob, HM.DEFAULT_ROOT)
				X = HF.E.rest_coords(head)
				top = X[:, 2].max()
				pts = np.concatenate([HF.E.rest_coords(ob), X[X[:, 2] > top - 0.27]])
				for c, _ in COLOURS:
					HM.set_colour(ob, HM.HAIR_COLOURS[c][1])
					for v, _ in VIEWS:
						yaw = 0.0 if v == "front" else math.radians(-90)
						R = Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(math.radians(90 - 6), 4, "X")
						Rn = np.array(R)[:3, :3]
						local = pts @ Rn
						lo, hi = local.min(0), local.max(0)
						cc = (lo + hi) / 2
						ext = max(hi[0] - lo[0], hi[1] - lo[1]) * 1.08
						centre = Rn @ np.array([cc[0], cc[1], 0.0])
						back = Rn @ np.array([0, 0, 1.0])
						cam.matrix_world = Matrix.Translation(Vector(centre + back * (hi[2] + 1.0))) @ R
						cam.data.ortho_scale = float(ext)
						cam.data.clip_end = 10.0
						sc.render.filepath = os.path.join(TILES, f"{e['id']}__{k}__{v}__{c}.png")
						bpy.ops.render.render(write_still=True)
				done.append(e["id"])
			finally:
				mats = list(me.materials)
				bpy.data.objects.remove(ob, do_unlink=True)
				bpy.data.meshes.remove(me)
				for m in mats:
					bpy.data.materials.remove(m)
	names = {e["id"]: e["name"] for e in entries}
	with open(os.path.join(OUT, "names.json"), "w", encoding="utf-8") as f:
		json.dump(names, f, indent=1)
	print(f"[sheet] {len(set(done))} styles rendered into {TILES}", flush=True)


# ---------------------------------------------------------------- system Python: the sheet
def join(ids):
	from PIL import Image, ImageDraw
	names = {}
	p = os.path.join(OUT, "names.json")
	if os.path.isfile(p):
		names = json.load(open(p, encoding="utf-8"))
	have = sorted({f.split("__")[0] for f in os.listdir(TILES) if f.endswith(".png")})
	ids = [i for i in (ids or have) if i in have]
	cols = columns()
	lab_w, head_h = 170, 40
	W, H = lab_w + len(cols) * SIZE, head_h + len(ids) * SIZE
	sheet = Image.new("RGB", (W, H), (255, 255, 255))
	d = ImageDraw.Draw(sheet)
	for j, (c, k, v) in enumerate(cols):
		x = lab_w + j * SIZE
		d.text((x + 6, 4), dict(COLOURS)[c], fill=(0, 0, 0))
		d.text((x + 6, 20), f"{k} {v}", fill=(60, 60, 60))
	for i, sid in enumerate(ids):
		y = head_h + i * SIZE
		d.text((6, y + SIZE // 2 - 14), sid, fill=(0, 0, 0))
		d.text((6, y + SIZE // 2 + 2), names.get(sid, "")[:26], fill=(70, 70, 70))
		for j, (c, k, v) in enumerate(cols):
			f = os.path.join(TILES, f"{sid}__{k}__{v}__{c}.png")
			if os.path.isfile(f):
				sheet.paste(Image.open(f).convert("RGB"), (lab_w + j * SIZE, y))
	out = os.path.join(OUT, "contact_sheet.png")
	sheet.save(out, optimize=True)
	print(f"{out}: {len(ids)} styles x {len(cols)} pictures ({W} x {H} px)")


def main():
	if "bpy" in sys.modules or "--join" not in sys.argv:
		argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
		user = None
		if "--user" in argv:
			i = argv.index("--user")
			user = argv[i + 1]
			del argv[i:i + 2]
		render([a for a in argv if not a.startswith("--")], user)
	else:
		join([a for a in sys.argv[1:] if not a.startswith("--")])


main()
