# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off texture outputs (Blender): what is made FROM the clean texture (P3-04, P3-05).

  make_game_texture   a game texture at a game's size (gametex.py does the pixels, in the system Python)
  export_uv_outline   the head's UV polygons as JSON, in the form the game project's repaint tools read
  prepare_repaint     a hand-off folder for a repaint of the face outside Face-Off, with the exact commands
  use_texture         show any picture on the head, on a COPY of its material (the original is kept)
  make_extra_maps     normal and roughness maps (detail_maps.py), wired into the material copy
  show_extra_maps     turn those maps on or off on the head

Nothing here overwrites the head's original material or texture, or the made texture: every output is a new file.
"""
import json
import os
import shutil
import subprocess

import bpy
import numpy as np

from . import engine as E
from . import jobs as J

HERE = os.path.dirname(os.path.abspath(__file__))
NORMAL_NODE, NORMAL_IMG, ROUGH_IMG = "FaceOff Normal Map", "FaceOff Normal", "FaceOff Roughness"
MAPS_HIDDEN = "faceoff_maps_hidden"       # on the material: the extra maps were unlinked because the layout changed
GAME_SIZES = (256, 512, 1024, 2048)


def _command(script, *args):
	return [E.env_setting("PYTHON", "python"), "-I", os.path.join(HERE, script), *[str(a) for a in args]]


def _python(script, *args):
	r = subprocess.run(_command(script, *args), capture_output=True, text=True)
	if r.returncode != 0:
		raise RuntimeError(f"{script} failed: " + r.stderr[-800:])
	return json.loads(r.stdout.strip().splitlines()[-1])


def _job(name, label, command, finish):
	"""A job (jobs.py) that runs one helper program without blocking Blender and then finish(report) on the main
	thread. Nothing in the file changes before that last step. job.data["report"] holds the program's report."""
	def read(job, step):
		last = [ln for ln in step.lines if ln.startswith("{")]
		if not last:
			raise RuntimeError(f"{name} gave no report")
		job.data["report"] = json.loads(last[-1])

	def apply_it(job):
		finish(job.data["report"])
	return J.Job(name, [J.ProcessStep(label, command, weight=1.0, on_done=read, what=name),
	                    J.Immediate("Putting it on the head", apply_it, weight=0.1, cancellable=False)], restore=lambda: None, data={})


def made_texture(session):
	"""The texture made from the photos (the clean albedo), or an error that says what to do."""
	path = session.get("texture")
	if not path or not os.path.exists(path):
		raise RuntimeError("There is no texture yet. Make the texture from the photos first.")
	return path


def maps_file(session):
	p = made_texture(session)[:-4] + "_maps.npz"
	return p if os.path.exists(p) else None


def skin_material(session, copy=True):
	"""The head's skin material and its colour picture node: (object, material, node, slot number). With copy=True
	the head is given a copy of the material first if it still wears the original (which then keeps a fake user)."""
	ob = E.head_object(session)
	best = None
	for i, slot in enumerate(ob.material_slots):
		mat, node, img = E._base_image(ob, i)
		if node is not None and (best is None or E.is_material_copy(mat)):
			best = (i, mat, node)
	if best is None:
		raise RuntimeError("The head has no material with a picture.")
	i, mat, node = best
	if copy and not E.is_material_copy(mat):
		mat.use_fake_user = True
		new = mat.copy()
		new.name = mat.name + "_FaceOff"
		ob.material_slots[i].material = new
		node = next(n for n in new.node_tree.nodes if n.type == "TEX_IMAGE" and n.name == node.name)
		mat = new
		from . import eye_details
		eye_details.sync_skin(session)        # the lid margins wear the same copy
	return ob, mat, node, i


def _load(path, name, colour=True):
	img = bpy.data.images.get(name)
	if img is None:
		img = bpy.data.images.load(path)
		img.name = name
	else:
		E.set_picture(img, path)
	if not colour:
		img.colorspace_settings.name = "Non-Color"
	return img


def show_for_layout(session, layout):
	"""After the UV layout setting changed: show the texture that was made for `layout`, in that layout, so that
	switching the layout and back gives back what was there. Nothing is baked. Returns "shown" (a texture made for
	this layout was put on the head), "same" (the head already shows this layout), "missing" (no texture was made
	for this layout yet: the head goes on showing the other one until the texture is made again) or None (the
	head shows no made texture at all)."""
	from . import uvlayouts as UVL
	if not session.get("texture"):
		return None
	try:
		ob, mat, node, _ = skin_material(session, copy=False)
	except RuntimeError:
		return None
	if not E.is_material_copy(mat):
		return None
	layout = layout or "own"
	if UVL.shown_layout(mat) == layout:
		return "same"
	path = UVL.textures(ob).get(layout)
	uv_name = UVL.layout_name(layout)
	if not path or (uv_name is not None and ob.data.uv_layers.get(uv_name) is None):
		return "missing"
	node.image = _load(path, "FF_texture")
	UVL.use_uv_map(mat, node, uv_name)
	session["texture"] = path
	# the extra maps belong to one texture: this texture's own are shown if they were made, else none
	stem = path[:-4]
	nt = mat.node_tree
	have = {NORMAL_IMG: stem + "_normal.png", ROUGH_IMG: stem + "_roughness.png"}
	if all(os.path.exists(p) for p in have.values()):
		for name, p in have.items():
			n = nt.nodes.get(name)
			if n is not None:
				n.image = _load(p, "FF_" + name.split()[-1].lower(), colour=False)
		if mat.get(MAPS_HIDDEN):       # they were unlinked for another layout: this texture's own are shown again
			show_extra_maps(session, True)
	else:
		hide_maps_of_another_layout(session)
	from . import eye_details, head_model
	eye_details.sync_skin(session)
	head_model.sync_low(session)
	return "shown"


def use_texture(session, png):
	"""Show a picture on the head: on a copy of its material, never the original. Returns the material's name."""
	png = os.path.abspath(png)
	if not os.path.exists(png):
		raise RuntimeError(f"There is no picture at {png}")
	ob, mat, node, _ = skin_material(session)
	node.image = _load(png, "FF_shown_texture")
	return mat.name


# ---------------------------------------------------------------- game texture
def game_texture_path(session, size, palette=0):
	ob = E.head_object(session)
	folder = os.path.dirname(made_texture(session))
	return os.path.join(folder, f"{ob.name}_game_{int(size)}" + ("_p256" if palette else "") + ".png")


def _game_args(session, size, shading, sharpen, palette, out):
	args = ["--albedo", made_texture(session), "--out", out, "--size", int(size), "--shading", shading, "--sharpen", sharpen,
	        "--palette", int(palette or 0)]
	return args + (["--maps", maps_file(session)] if maps_file(session) else [])


def make_game_texture(session, size=1024, shading=0.3, sharpen=0.3, palette=0, assign=True, out=None):
	"""Write <head>_game_<size>.png beside the made texture and, with assign, show it on the head's material copy.
	Returns gametex.py's report."""
	out = out or game_texture_path(session, size, palette)
	rep = _python("gametex.py", *_game_args(session, size, shading, sharpen, palette, out))
	if assign:
		rep["material"] = use_texture(session, out)
	E.log(f"game texture: {rep['size'][0]} x {rep['size'][1]}, {rep['colours']} colours -> {out}")
	return rep


def game_texture_job(session, size=1024, shading=0.3, sharpen=0.3, palette=0, assign=True):
	"""make_game_texture() as a job that does not block Blender (the panel's button)."""
	out = game_texture_path(session, size, palette)

	def finish(rep):
		if assign:
			rep["material"] = use_texture(session, out)
	return _job("the game texture", "Making the game texture", _command("gametex.py", *_game_args(session, size, shading, sharpen, palette, out)), finish)


# ---------------------------------------------------------------- repaint hand-off
def shown_uv(session, ob):
	"""The UV map the head's made texture is read in: a Face-Off layout's when it was made for one, else the mesh's own."""
	from . import uvlayouts as UVL
	me = ob.data
	try:
		name = UVL.layout_name(UVL.shown_layout(skin_material(session, copy=False)[1]))
	except RuntimeError:
		name = None
	return (me.uv_layers.get(name) if name else None) or me.uv_layers.get("UVMap") or me.uv_layers.active


def export_uv_outline(session, out, region="head"):
	"""The UV polygons of the head as JSON: the texture size and, per face, its UV corners in pixels, row 0 at the
	top. The same form the game project's uv_layout.py writes (region "head": faces within 0.30 m of the top of
	the mesh; "all": every face), so its texture_roundtrip.py reads it unchanged. Returns the dictionary."""
	ob = E.head_object(session)
	me = ob.data
	_, mat, node, _ = skin_material(session, copy=False)
	img = node.image
	size = list(img.size) if img else [2048, 2048]
	co = np.array([v.co[:] for v in me.vertices])
	uvl = shown_uv(session, ob)
	uv = np.empty(len(me.loops) * 2, np.float32)
	uvl.data.foreach_get("uv", uv)
	uv = uv.reshape(-1, 2)
	top = co[:, 2].max()
	polys = []
	for p in me.polygons:
		if region == "head" and co[list(p.vertices)][:, 2].mean() < top - 0.30:
			continue
		L = uv[p.loop_start:p.loop_start + p.loop_total]
		polys.append([[round(float(u * size[0]), 2), round(float((1 - v) * size[1]), 2)] for u, v in L])
	data = {"object": ob.name, "region": region, "texture": img.name if img else None,
	        "texture_file": bpy.path.abspath(img.filepath) if img else None, "size": size, "polygons": polys}
	out = os.path.abspath(out)
	os.makedirs(os.path.dirname(out), exist_ok=True)
	json.dump(data, open(out, "w"))
	return data


def suggested_rotation(session):
	"""How far, clockwise, the head's texture island must be turned to stand upright: 0, 90, 180 or 270 degrees,
	from where the forehead and the chin lie in the UV map. None when the face points are not bound."""
	lm = (session.get("bind") or {}).get("lm_vert")
	if not lm or len(lm) < 153 or lm[10] is None or lm[152] is None or lm[10] < 0 or lm[152] < 0:
		return None
	ob = E.head_object(session)
	me = ob.data
	uvl = shown_uv(session, ob)
	where = {}
	for loop in me.loops:
		if loop.vertex_index in (lm[10], lm[152]) and loop.vertex_index not in where:
			where[loop.vertex_index] = uvl.data[loop.index].uv.copy()
	if len(where) < 2:
		return None
	d = where[lm[152]] - where[lm[10]]        # forehead to chin, in UV (V up)
	dx, dy = d.x, -d.y                        # in the picture, rows running down
	if abs(dx) > abs(dy):
		return 90 if dx > 0 else 270          # chin to the right: a quarter turn clockwise brings it down
	return 0 if dy > 0 else 180


def _seam_guide(data, path):
	"""A picture of the island outlines (red on black) at the texture's size."""
	from collections import Counter
	W, H = data["size"]
	edges = Counter()
	for poly in data["polygons"]:
		for a, b in zip(poly, poly[1:] + poly[:1]):
			edges[tuple(sorted((tuple(a), tuple(b))))] += 1
	img = bpy.data.images.new("FF_seam_guide", W, H, alpha=False)
	px = np.zeros((H, W, 4), np.float32)
	px[..., 3] = 1
	for (a, b), n in edges.items():
		if n != 1:
			continue
		steps = int(max(abs(a[0] - b[0]), abs(a[1] - b[1]))) + 1
		xs = np.clip(np.linspace(a[0], b[0], steps).astype(int), 0, W - 1)
		ys = np.clip(np.linspace(a[1], b[1], steps).astype(int), 0, H - 1)
		for oy in (-1, 0, 1):
			for ox in (-1, 0, 1):
				px[np.clip(H - 1 - ys + oy, 0, H - 1), np.clip(xs + ox, 0, W - 1), 0] = 1
	img.pixels.foreach_set(px.reshape(-1))
	img.filepath_raw = path
	img.file_format = "PNG"
	img.save()
	bpy.data.images.remove(img)


def prepare_repaint(session, out_dir, game_tools=r"tools\characterify"):
	"""Write the hand-off folder for a repaint of the face outside Face-Off: a copy of the made texture, the UV
	outline (uv_head.json), a seam guide picture and README.txt with the exact commands. Face-Off does not drive
	any outside program; the returned picture comes back with use_texture(). Returns what was written."""
	albedo = made_texture(session)
	out_dir = os.path.abspath(out_dir)
	os.makedirs(out_dir, exist_ok=True)
	ob = E.head_object(session)
	tex = os.path.join(out_dir, f"{ob.name}_albedo.png")
	shutil.copyfile(albedo, tex)
	data = export_uv_outline(session, os.path.join(out_dir, "uv_head.json"))
	W, H = data["size"]
	src = bpy.data.images.load(tex, check_existing=False)
	tex_size = list(src.size)
	bpy.data.images.remove(src)
	if tex_size != [W, H]:        # the outline must be in the pixels of the picture that is handed over
		kx, ky = tex_size[0] / W, tex_size[1] / H
		data["polygons"] = [[[round(x * kx, 2), round(y * ky, 2)] for x, y in poly] for poly in data["polygons"]]
		data["size"] = tex_size
		json.dump(data, open(os.path.join(out_dir, "uv_head.json"), "w"))
	_seam_guide(data, os.path.join(out_dir, "seam_guide.png"))
	rot = suggested_rotation(session)
	skin = _python("gametex.py", "--albedo", albedo, "--out", os.path.join(out_dir, "preview_512.png"), "--size", 512,
	               "--shading", 0, "--sharpen", 0, *(["--maps", maps_file(session)] if maps_file(session) else []))
	blend = session.get("blend") or bpy.data.filepath or "<this head's .blend>"
	name = os.path.splitext(os.path.basename(tex))[0]
	lines = [
		f"Repaint hand-off for {ob.name}, written by Face-Off.",
		"",
		"Face-Off does not repaint the texture itself. Run these from the game project's folder",
		"(the characterify-texture skill, steps 2 to 6). Every path below is this head's.",
		"",
		"1. Prepare the crop:",
		f'   python -I {game_tools}\\texture_roundtrip.py prepare --texture "{tex}" --uv "{os.path.join(out_dir, "uv_head.json")}" --out "{out_dir}"'
		+ (f" --rotate {rot}" if rot is not None else ""),
		"   Look at for_gemini.png: the face must be upright and readable. If it is not, change --rotate.",
		"",
		"2. Have the picture repainted (for_gemini.png first, for_gemini_guide.png second) and save the result as",
		f'   "{os.path.join(out_dir, "gemini_back.png")}"',
		f'   Skin tone to put in the prompt: "{skin["skin"]}" (measured from the texture, L*a*b* {skin["skin_lab"]}).',
		"",
		"3. Bring it back (refused if features moved more than 4 pixels):",
		f'   python -I {game_tools}\\texture_roundtrip.py accept --back "{os.path.join(out_dir, "gemini_back.png")}" --out "{out_dir}"',
		"",
		"4. Use it on a copy of the material, either in Face-Off (step 6, Use repainted texture) or with:",
		f'   python -I faceoff/cli.py use-texture --session "{os.path.join(session.get("out_dir") or out_dir, "session.json")}" --image "{os.path.join(out_dir, name + "_enhanced.png")}"',
		f'   or: blender -b "{blend}" -P {game_tools}\\mpfb\\apply_texture.py -- --object {ob.name} --image "{os.path.join(out_dir, name + "_enhanced.png")}" --save-as <new>.blend',
		"",
		f"Suggested --rotate: {rot if rot is not None else 'unknown (the face points are not bound); try 90'} degrees clockwise.",
		"seam_guide.png shows the island outlines of the whole texture in red.",
	]
	open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
	return {"folder": out_dir, "texture": tex, "uv": os.path.join(out_dir, "uv_head.json"), "faces": len(data["polygons"]),
	        "rotate": rot, "skin": skin["skin"], "readme": os.path.join(out_dir, "README.txt")}


# ---------------------------------------------------------------- normal and roughness maps
def make_extra_maps(session, strength=0.4, normal=True, roughness=True, assign=True):
	"""Write <texture>_normal.png (OpenGL), <texture>_normal_dx.png (DirectX), <texture>_roughness.png and
	<texture>_height.png beside the made texture and, with assign, wire them into the head's material copy.
	The colour texture and Blender's render settings are not touched. Returns detail_maps.py's report."""
	albedo = made_texture(session)
	maps = maps_file(session)
	if maps is None:
		raise RuntimeError("The texture was made without its map data. Make the texture again with the clean quality.")
	rep = _python("detail_maps.py", "--albedo", albedo, "--maps", maps, "--strength", strength)
	if assign:
		rep["material"] = wire_maps(session, rep["normal"] if normal else None, rep["roughness"] if roughness else None)
	E.log(f"extra maps: normal and roughness -> {os.path.dirname(albedo)}")
	return rep


def extra_maps_job(session, strength=0.4, normal=True, roughness=True, assign=True):
	"""make_extra_maps() as a job that does not block Blender (the panel's button)."""
	albedo = made_texture(session)
	maps = maps_file(session)
	if maps is None:
		raise RuntimeError("The texture was made without its map data. Make the texture again with the clean quality.")

	def finish(rep):
		if assign:
			rep["material"] = wire_maps(session, rep["normal"] if normal else None, rep["roughness"] if roughness else None)
	return _job("the extra maps", "Making the extra maps", _command("detail_maps.py", "--albedo", albedo, "--maps", maps, "--strength", strength), finish)


def wire_maps(session, normal_png=None, roughness_png=None, strength=1.0):
	"""Connect a normal map (tangent space, OpenGL) and a roughness map to the head's material copy."""
	ob, mat, node, _ = skin_material(session)
	nt = mat.node_tree
	bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
	if bsdf is None:
		raise RuntimeError("The head's material has no Principled BSDF to connect the maps to.")
	uv_from = node.inputs["Vector"].links[0].from_socket if node.inputs["Vector"].links else None

	def picture(name, path, dy):
		n = nt.nodes.get(name)
		if n is None:
			n = nt.nodes.new("ShaderNodeTexImage")
			n.name = n.label = name
			n.location = (node.location.x, node.location.y - dy)
		n.image = _load(path, "FF_" + name.split()[-1].lower(), colour=False)
		if uv_from is not None and not n.inputs["Vector"].links:
			nt.links.new(uv_from, n.inputs["Vector"])
		return n
	if normal_png:
		img = picture(NORMAL_IMG, normal_png, 320)
		nm = nt.nodes.get(NORMAL_NODE)
		if nm is None:
			nm = nt.nodes.new("ShaderNodeNormalMap")
			nm.name = nm.label = NORMAL_NODE
			nm.location = (img.location.x + 300, img.location.y)
		nm.space = "TANGENT"
		nm.inputs["Strength"].default_value = strength
		uvn = nt.nodes.get("FaceOff UV")
		nm.uv_map = uvn.uv_map if uvn is not None else ""
		nt.links.new(img.outputs["Color"], nm.inputs["Color"])
		nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
	if roughness_png:
		img = picture(ROUGH_IMG, roughness_png, 640)
		nt.links.new(img.outputs["Color"], bsdf.inputs["Roughness"])
	mat.pop(MAPS_HIDDEN, None)
	return mat.name


def show_extra_maps(session, on=True):
	"""Show the head with or without its extra maps (the nodes stay; their links are cut or made)."""
	ob, mat, node, _ = skin_material(session, copy=False)
	nt = mat.node_tree
	bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
	nm, rg = nt.nodes.get(NORMAL_NODE), nt.nodes.get(ROUGH_IMG)
	if bsdf is None or (nm is None and rg is None):
		return False
	for sock, src in ((bsdf.inputs["Normal"], nm.outputs["Normal"] if nm else None), (bsdf.inputs["Roughness"], rg.outputs["Color"] if rg else None)):
		for l in list(sock.links):
			if src is not None and l.from_socket == src:
				nt.links.remove(l)
		if on and src is not None:
			nt.links.new(src, sock)
	mat.pop(MAPS_HIDDEN, None)
	return True


def hide_maps_of_another_layout(session):
	"""Unlink the extra maps when the head's texture changes to a UV layout they were not made for, and note it, so
	that going back to their own texture links them again (show_for_layout)."""
	try:
		ob, mat, node, _ = skin_material(session, copy=False)
	except RuntimeError:
		return
	nt = mat.node_tree
	bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
	ours = {NORMAL_NODE, ROUGH_IMG}
	if bsdf is None or not any(l.from_node.name in ours for s in ("Normal", "Roughness") for l in bsdf.inputs[s].links):
		return
	show_extra_maps(session, False)
	mat[MAPS_HIDDEN] = True


# ---------------------------------------------------------------- the command line's entry
def run(session, actions):
	"""Run a list of actions from a job file: {"do": "game_texture" | "prepare_repaint" | "use_texture" |
	"extra_maps", ...options}. Returns their reports in order."""
	out = []
	for a in actions:
		a = dict(a)
		do = a.pop("do")
		if do == "game_texture":
			out.append(make_game_texture(session, **a))
		elif do == "prepare_repaint":
			out.append(prepare_repaint(session, **a))
		elif do == "use_texture":
			out.append({"material": use_texture(session, a["png"])})
		elif do == "extra_maps":
			out.append(make_extra_maps(session, **a))
		else:
			raise RuntimeError(f"unknown texture action '{do}'")
	return out
