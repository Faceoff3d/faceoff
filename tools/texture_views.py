# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Bake a fitted session's texture with a chosen quality and render the head from the front, three-quarter and
profile, so the texture can be judged by eye. Runs in Blender:

    blender -b <dir>/faceoff.blend --factory-startup -P tools/texture_views.py -- <dir>/session.json <out dir>
            [quality: raw | clean | JSON dictionary | a finished texture.png to look at] [size, e.g. 2048 or 1024x512, or -] [UV layout: own | spherical | butterfly | maxface]

Writes <out dir>/texture.png (with its report and coverage), flat_<view>.png (the texture alone, no lighting)
and lit_<view>.png (studio light). Nothing in <dir> is changed.
"""
import json
import math
import os
import shutil
import sys
import tempfile
import time

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from faceoff import engine as E  # noqa: E402

VIEWS = (("front", 0.0), ("threequarter", 40.0), ("profile", 90.0), ("back", 180.0), ("profile_left", 270.0))


def render_views(ob, out, size=640, views=VIEWS, top_fraction=None):
	"""Workbench pictures of the object's head from each angle. Returns the list of files."""
	sc = bpy.context.scene
	sc.render.engine = "BLENDER_WORKBENCH"
	sc.render.resolution_x = sc.render.resolution_y = size
	sc.render.film_transparent = False
	sc.display.shading.color_type = "TEXTURE"
	sc.display.render_aa = "8"
	sc.view_settings.view_transform = "Standard"
	if sc.world is None:
		sc.world = bpy.data.worlds.new("W")
	sc.world.color = (0.18, 0.18, 0.2)
	if not ob.visible_get():      # a head kept in a collection that is not part of this scene
		for col in ob.users_collection:
			if col.name not in sc.collection.children:
				sc.collection.children.link(col)
	pts = [ob.matrix_world @ v.co for v in ob.data.vertices]
	zmax = max(p.z for p in pts)
	zmin = min(p.z for p in pts)
	if top_fraction is None:      # a whole body: look at the top 0.34 m; a head alone: all of it
		top_fraction = 1.0 if zmax - zmin < 0.6 else 0.34 / (zmax - zmin)
	lo = zmax - (zmax - zmin) * top_fraction
	head = [p for p in pts if p.z >= lo]
	centre = Vector((sum(p.x for p in head) / len(head), sum(p.y for p in head) / len(head), 0.5 * (zmax + lo)))
	span = 1.25 * max(zmax - lo, max(p.x for p in head) - min(p.x for p in head))
	cam_d = bpy.data.cameras.new("FF_view")
	cam_d.type = "ORTHO"
	cam_d.ortho_scale = span
	cam = bpy.data.objects.new("FF_view", cam_d)
	sc.collection.objects.link(cam)
	sc.camera = cam
	hidden = [o for o in sc.objects if o.type in ("CAMERA", "EMPTY") and o is not cam]
	files = []
	for light in ("FLAT", "STUDIO"):
		sc.display.shading.light = light
		for name, deg in views:
			a = math.radians(deg)
			cam.location = centre + Vector((math.sin(a), -math.cos(a), 0.0)) * 2.0
			cam.rotation_euler = (math.radians(90), 0.0, a)
			path = os.path.join(out, f"{'flat' if light == 'FLAT' else 'lit'}_{name}.png")
			sc.render.filepath = path
			bpy.ops.render.render(write_still=True)
			files.append(path)
	bpy.data.objects.remove(cam)
	return files


def show_picture(ob, png):
	"""Put a picture on a copy of the head's skin material (the session and its files are not changed)."""
	for slot in ob.material_slots:
		mat = slot.material
		if mat is None or not mat.use_nodes:
			continue
		nodes = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
		if nodes:
			new = mat.copy()
			slot.material = new
			node = next(n for n in new.node_tree.nodes if n.type == "TEX_IMAGE" and n.name == nodes[0].name)
			node.image = bpy.data.images.load(os.path.abspath(png), check_existing=False)
			return new
	raise RuntimeError("the head has no material with a picture")


def main():
	args = sys.argv[sys.argv.index("--") + 1:]
	spath, out = args[0], os.path.abspath(args[1])
	quality = args[2] if len(args) > 2 else "clean"
	if quality.strip().startswith("{"):
		quality = json.loads(quality)
	size = None
	if len(args) > 3 and args[3] not in ("", "-"):
		wh = args[3].lower().split("x")
		size = [int(wh[0]), int(wh[-1])]
	layout = args[4] if len(args) > 4 else "own"
	os.makedirs(out, exist_ok=True)
	s = E.load(spath)
	ob = E.head_object(s)
	if isinstance(quality, str) and quality.lower().endswith(".png"):
		show_picture(ob, quality)        # look at a texture that is already made
		rep = {"out": quality}
	else:
		t0 = time.time()
		rep = E.bake_texture(s, out_png=os.path.join(out, "texture.png"), quality=quality, size=size, uv_layout=layout)
		rep["bake_seconds"] = round(time.time() - t0, 1)
		if layout != "own":
			from faceoff import uvlayouts as UVL
			chin = (s.get("bind") or {}).get("chin_z")
			wh = rep.get("size", [2048, 2048])
			rep["layout"] = UVL.layout_stats(ob, UVL.layout_name(layout), wh, chin)
			rep["layout_own"] = UVL.layout_stats(ob, None, wh, chin)
			# the pictures below are drawn by Workbench, which reads the mesh's render UV map and not the material's
			# UV node: for these pictures only (this file is not saved) the new map is made the render map
			ob.data.uv_layers[UVL.layout_name(layout)].active_render = True
			ob.data.uv_layers.active = ob.data.uv_layers[UVL.layout_name(layout)]
		job = os.path.join(tempfile.gettempdir(), f"faceoff_bake_{os.getpid()}.npz")
		if os.path.exists(job):
			shutil.copy(job, os.path.join(out, "job.npz"))      # kept so bake.py can be run again on its own
			os.remove(job)
	render_views(ob, out)
	json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1, default=str)
	print("TEXTURE_VIEWS", json.dumps({k: v for k, v in rep.items() if k not in ("views", "masks", "quality", "seconds")}, default=str))


if __name__ == "__main__":
	main()
