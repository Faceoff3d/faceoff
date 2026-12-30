# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Textures and materials per engine (P5-05). Works on the temporary copies made by export_core.

    collect(mat)                        what a material uses: pictures for colour, normal, roughness, metallic, plus plain values
    apply(prep, target, job)            writes each part's pictures in the layout the target wants, and gives the copy a
                                        clean Principled material that points at the written files
    LAYOUTS                             per target: file names, normal convention (OpenGL or DirectX), embed or files beside

Layout rules:
    godot       <Name>_<Part>_albedo.png, _normal.png (OpenGL), _orm.png (R occlusion, G roughness, B metallic)
    unreal      T_<Name>_<Part>_BC.png, _N.png (DirectX: green flipped), _ORM.png (linear)
    fbx, obj    albedo and normal beside the file (OpenGL)
    glb         pictures inside the file
The albedo picture is copied byte for byte when it is a PNG file on disk and no resizing is asked for.
Colour spaces: albedo sRGB, normal and ORM Non-Color. With options["format"] = "jpeg" the colour pictures are JPEG
(quality 90); one that needs its alpha (hair, lashes, brows) stays PNG, with a warning, and so do normal and ORM maps.

Materials that only Blender can draw are turned into plain ones, one per material slot:
    eyeballs    both irises rendered into one picture, <Name>_Eyes_albedo (left half the left eye)
    hair        the strand picture multiplied by the style's colour, alpha kept (cut at 0.5), times the vertex colour
    lashes      their colour, with the strands' cut in the picture's alpha
    lids        vertex colours (lid margin, lining); the eye shadow is exported clear, for the engine's own shader
The pictures that carry a cut-out (hair, lashes, brows) are written even with Textures off: without them the cards
would be solid.
"""
import os
import shutil

import bpy
import numpy as np

from . import export_eyes as EX
from . import hair_material as HM

LAYOUTS = {
	"godot": {"folder": "", "embed": True, "normal": "OPENGL", "albedo": "{n}_{p}_albedo", "normal_name": "{n}_{p}_normal",
	          "orm": "{n}_{p}_orm"},
	"unreal": {"folder": "textures", "embed": False, "normal": "DIRECTX", "albedo": "T_{n}_{p}_BC", "normal_name": "T_{n}_{p}_N",
	           "orm": "T_{n}_{p}_ORM"},
	"unreal_gltf": {"folder": "", "embed": True, "normal": "OPENGL", "albedo": "T_{n}_{p}_BC", "normal_name": "T_{n}_{p}_N",
	                "orm": "T_{n}_{p}_ORM"},
	"fbx": {"folder": "textures", "embed": False, "normal": "OPENGL", "albedo": "{n}_{p}_albedo", "normal_name": "{n}_{p}_normal",
	        "orm": "{n}_{p}_orm"},
	"obj": {"folder": "textures", "embed": False, "normal": "OPENGL", "albedo": "{n}_{p}_albedo", "normal_name": "{n}_{p}_normal",
	        "orm": "{n}_{p}_orm"},
	"glb": {"folder": "", "embed": True, "normal": "OPENGL", "albedo": "{n}_{p}_albedo", "normal_name": "{n}_{p}_normal",
	        "orm": "{n}_{p}_orm"},
	"gltf": {"folder": "textures", "embed": False, "normal": "OPENGL", "albedo": "{n}_{p}_albedo", "normal_name": "{n}_{p}_normal",
	         "orm": "{n}_{p}_orm"},
}


def _principled(mat):
	if mat is None or not mat.use_nodes:
		return None
	return next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)


def _image_upstream(sock, depth=0):
	"""The first picture feeding an input socket, looking through up to four nodes (Mix, Hue, Normal Map...)."""
	if depth > 4 or not sock.is_linked:
		return None
	node = sock.links[0].from_node
	if node.type == "TEX_IMAGE":
		return node.image
	for s in node.inputs:
		if s.is_linked:
			im = _image_upstream(s, depth + 1)
			if im is not None:
				return im
	return None


def _vertex_colour(sock, depth=0):
	"""The name of the colour attribute feeding an input socket, or ""."""
	if depth > 4 or not sock.is_linked:
		return ""
	node = sock.links[0].from_node
	if node.type == "VERTEX_COLOR":
		return node.layer_name
	for s in node.inputs:
		if s.is_linked:
			name = _vertex_colour(s, depth + 1)
			if name:
				return name
	return ""


def _vertex_tint(sock):
	"""The constant (linear RGB) a Multiply mix puts on the colour attribute feeding a socket, else None."""
	node = sock.links[0].from_node if sock.is_linked else None
	if node is None or node.type != "MIX" or node.data_type != "RGBA" or node.blend_type != "MULTIPLY" \
			or node.inputs[0].is_linked:
		return None
	for col, value in ((node.inputs[6], node.inputs[7]), (node.inputs[7], node.inputs[6])):
		if col.is_linked and col.links[0].from_node.type == "VERTEX_COLOR" and not value.is_linked:
			f = float(node.inputs[0].default_value)
			return tuple(1.0 - f + f * float(value.default_value[i]) for i in range(3))
	return None


def _own_vertex_colour(ob, specs):
	"""One colour attribute serves every slot of a mesh, and an engine multiplies it into every one of them. Make it
	say, corner by corner, what Blender showed: times the constant where the material multiplies it by one, and white
	where the material never read it. specs: per material slot, {"layer": attribute name or "", "tint": rgb or None}."""
	used = [s["layer"] for s in specs if s["layer"]]
	if not used or not (any(s["tint"] for s in specs) or len(used) < len(specs)):
		return
	me = ob.data
	att = me.color_attributes.get(used[0])
	if att is None:
		return
	values = np.empty(len(att.data) * 4, np.float32)
	att.data.foreach_get("color", values)
	values = values.reshape(-1, 4)
	if att.domain == "POINT":
		at = np.empty(len(me.loops), np.int32)
		me.loops.foreach_get("vertex_index", at)
		values = values[at]
	for p in me.polygons:
		spec = specs[min(p.material_index, len(specs) - 1)]
		corners = slice(p.loop_start, p.loop_start + p.loop_total)
		if not spec["layer"]:
			values[corners] = 1.0
		elif spec["tint"]:
			values[corners, :3] *= spec["tint"]
	name = att.name
	me.color_attributes.remove(att)
	att = me.color_attributes.new(name, "FLOAT_COLOR", "CORNER")
	att.data.foreach_set("color", values.ravel())
	me.color_attributes.active_color = att
	me.color_attributes.render_color_index = me.color_attributes.active_color_index


def collect(mat):
	"""{"albedo": Image|None, "normal", "roughness", "metallic"} plus {"base_color", "roughness_value",
	"metallic_value", "vertex_color": name or "", "alpha": "", "clip" or "blend", "alpha_value"}."""
	out = {"albedo": None, "normal": None, "roughness": None, "metallic": None, "base_color": (0.8, 0.8, 0.8, 1.0),
	       "roughness_value": 0.55, "metallic_value": 0.0, "vertex_color": "", "alpha": "", "alpha_value": 1.0}
	b = _principled(mat)
	if b is None:
		return out
	out["albedo"] = _image_upstream(b.inputs["Base Color"])
	out["normal"] = _image_upstream(b.inputs["Normal"])
	out["roughness"] = _image_upstream(b.inputs["Roughness"])
	out["metallic"] = _image_upstream(b.inputs["Metallic"])
	out["base_color"] = tuple(b.inputs["Base Color"].default_value)
	out["roughness_value"] = float(b.inputs["Roughness"].default_value)
	out["metallic_value"] = float(b.inputs["Metallic"].default_value)
	out["vertex_color"] = _vertex_colour(b.inputs["Base Color"])
	out["vertex_tint"] = _vertex_tint(b.inputs["Base Color"])
	alpha = b.inputs["Alpha"]
	if alpha.is_linked:
		if out["albedo"] is not None and _image_upstream(alpha) == out["albedo"]:
			out["alpha"] = "blend"
	elif alpha.default_value < 0.999:
		out["alpha"], out["alpha_value"] = "blend", float(alpha.default_value)
	return out


def _encode(lin):
	return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.maximum(lin, 0.0031308) ** (1 / 2.4) - 0.055)


def _decode(s):
	return np.where(s <= 0.04045, s / 12.92, ((np.maximum(s, 0.04045) + 0.055) / 1.055) ** 2.4)


def _packed(name, a):
	"""A packed picture from an (h, w, 4) array of stored (sRGB) values; removed with the export's temporary data."""
	h, w = a.shape[:2]
	im = bpy.data.images.new(name, w, h, alpha=True)
	im.pixels.foreach_set(np.ascontiguousarray(a, np.float32).ravel())
	im.pack()
	return im


def collect_hair(mat):
	"""A hair material (hair_material.py): the strand picture times the style's colour, the darker root as vertex
	colour, cut at 0.5."""
	out = collect(None)
	nodes = mat.node_tree.nodes
	tex, tint = nodes.get("Hair strand"), nodes.get("Hair colour")
	b = _principled(mat)
	out.update({"vertex_color": "Col", "alpha": "clip", "base_color": (1.0, 1.0, 1.0, 1.0),
	            "roughness_value": float(b.inputs["Roughness"].default_value) if b else 0.6, "two_sided": True})
	if tex is None or tex.image is None or 0 in tuple(tex.image.size):
		return out
	a = _pixels(tex.image).copy()
	lin = np.array(tint.inputs[7].default_value[:3], np.float32) if tint is not None else np.ones(3, np.float32)
	a[..., :3] = _encode(_decode(a[..., :3]) * lin)
	out["albedo"] = _packed(tex.image.name + "_tinted", a)
	return out


def collect_lashes(mat, soft=False):
	"""The lashes' own numbers: one colour, and the strands cut from the card picture's alpha (the same cut as the
	Game material; the High material's thinning by noise is not carried over). soft: keep the strands' soft edges, for
	an engine shader that blends them; a plain cut at 0.5 still cuts where the Game material does."""
	out = collect(mat)
	tex = next((n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image), None) if mat else None
	if tex is None:
		return out
	a = _pixels(tex.image).copy()
	colour = np.array(out["base_color"][:3], np.float32)
	a[..., :3] = _encode(colour)
	cover = a[..., 3] ** 1.1
	a[..., 3] = np.clip(cover * (0.5 / 0.42), 0.0, 1.0) if soft else (cover > 0.42).astype(np.float32)
	out.update({"albedo": _packed(tex.image.name + "_cut", a), "alpha": "clip", "base_color": (1.0, 1.0, 1.0, 1.0),
	            "two_sided": True})
	return out


def collect_shell(mat, role):
	"""The eye shadow and the tear line: see-through shells whose look only an engine shader can make. The shadow
	is written clear (nothing shows until the shader is put on), with its numbers in the vertex colour."""
	out = collect(None)
	if role.startswith("shadow_"):
		out.update({"vertex_color": "Col", "alpha": "blend", "alpha_value": 0.0, "base_color": (1.0, 1.0, 1.0, 1.0),
		            "roughness_value": 1.0})
	else:
		out.update({"alpha": "blend", "alpha_value": 0.2, "base_color": (0.9, 0.9, 0.9, 1.0), "roughness_value": 0.02})
	return out


def _pixels(img):
	w, h = img.size
	a = np.empty(w * h * 4, np.float32)
	img.pixels.foreach_get(a)
	return a.reshape(h, w, 4)


def _resize(a, size):
	"""Resize an (h, w, 4) float array to size x size. The whole picture stays (the UVs run over all of it): box
	average for a whole-number shrink, else halvings and then bilinear at the pixel centres."""
	h, w = a.shape[:2]
	if (h, w) == (size, size):
		return a
	if h % size == 0 and w % size == 0:
		return a.reshape(size, h // size, size, w // size, 4).mean((1, 3))
	while min(a.shape[:2]) >= 2 * size and a.shape[0] % 2 == 0 and a.shape[1] % 2 == 0:
		a = (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) * 0.25
	for axis in (0, 1):
		m = a.shape[axis]
		x = np.clip((np.arange(size) + 0.5) * m / size - 0.5, 0, m - 1)
		i = x.astype(int)
		t = (x - i).astype(np.float32).reshape((size, 1, 1) if axis == 0 else (1, size, 1))
		a = a.take(i, axis) * (1 - t) + a.take(np.minimum(i + 1, m - 1), axis) * t
	return a


def _save(arr, path, name, colour, fmt="PNG"):
	"""Write an (h, w, 4) array as an 8-bit PNG (or JPEG); the stored values are written unchanged."""
	h, w = arr.shape[:2]
	im = bpy.data.images.new(name + "_out", w, h, alpha=True, float_buffer=False)
	im.colorspace_settings.name = colour
	im.pixels.foreach_set(np.ascontiguousarray(arr, np.float32).ravel())
	im.filepath_raw = path
	im.file_format = fmt
	im.save(quality=90) if fmt == "JPEG" else im.save()
	return im


def _write_set(maps, layout, n, part, folder, size, fmt="PNG"):
	"""Write one part's pictures; returns {"albedo": path, "normal": path|None, "orm": path|None}."""
	files = {"albedo": None, "normal": None, "orm": None}
	os.makedirs(folder, exist_ok=True)
	ext = ".png"
	jpeg = fmt == "JPEG" and not maps.get("alpha")
	for key in ("albedo", "normal", "roughness", "metallic"):
		im = maps[key]
		if im is not None and 0 in tuple(im.size):          # the picture's file is gone: leave it out
			maps[key] = None
	alb = maps["albedo"]
	if alb is not None:
		dst = os.path.join(folder, layout["albedo"].format(n=n, p=part) + (".jpg" if jpeg else ext))
		src = bpy.path.abspath(alb.filepath) if alb.filepath and not alb.packed_file else ""
		if not jpeg and src and os.path.exists(src) and src.lower().endswith(".png") and not size and not alb.is_dirty:
			if os.path.abspath(src) != os.path.abspath(dst):
				shutil.copyfile(src, dst)
		else:
			a = _pixels(alb)
			if size:
				a = _resize(a, size)
			_save(a, dst, "albedo", "sRGB", "JPEG" if jpeg else "PNG")
		files["albedo"] = dst
	if maps["normal"] is not None:
		a = _pixels(maps["normal"])
		if size:
			a = _resize(a, size)
		if layout["normal"] == "DIRECTX":
			a = a.copy()
			a[..., 1] = 1.0 - a[..., 1]
		dst = os.path.join(folder, layout["normal_name"].format(n=n, p=part) + ext)
		_save(a, dst, "normal", "Non-Color")
		files["normal"] = dst
	if maps["roughness"] is not None or maps["metallic"] is not None:
		src = maps["roughness"] or maps["metallic"]
		w, h = src.size
		orm = np.ones((h, w, 4), np.float32)
		orm[..., 1] = _pixels(maps["roughness"])[..., 0] if maps["roughness"] is not None else maps["roughness_value"]
		orm[..., 2] = _pixels(maps["metallic"])[..., 0] if maps["metallic"] is not None else maps["metallic_value"]
		if size:
			orm = _resize(orm, size)
		dst = os.path.join(folder, layout["orm"].format(n=n, p=part) + ext)
		_save(orm, dst, "orm", "Non-Color")
		files["orm"] = dst
	return files


def _clean_material(name, maps, files):
	"""A plain Principled material that points at the written pictures (and the vertex colour, when it has one)."""
	m = bpy.data.materials.new(name)
	m.use_nodes = True
	nt = m.node_tree
	b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
	b.inputs["Base Color"].default_value = maps["base_color"]
	b.inputs["Roughness"].default_value = maps["roughness_value"]
	b.inputs["Metallic"].default_value = maps["metallic_value"]
	b.inputs["Alpha"].default_value = maps.get("alpha_value", 1.0)
	colour = None
	tex = None
	if files["albedo"]:
		tex = nt.nodes.new("ShaderNodeTexImage")
		tex.image = bpy.data.images.load(files["albedo"], check_existing=False)
		tex.image.colorspace_settings.name = "sRGB"
		tex.label = "albedo"
		colour = tex.outputs["Color"]
	if maps.get("vertex_color"):
		col = nt.nodes.new("ShaderNodeVertexColor")
		col.layer_name = maps["vertex_color"]
		if colour is None:
			colour = col.outputs["Color"]
		else:
			mix = nt.nodes.new("ShaderNodeMix")
			mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
			mix.inputs[0].default_value = 1.0
			nt.links.new(colour, mix.inputs[6])
			nt.links.new(col.outputs["Color"], mix.inputs[7])
			colour = mix.outputs[2]
	if colour is not None:
		nt.links.new(colour, b.inputs["Base Color"])
	alpha = maps.get("alpha", "")
	if alpha and tex is not None:
		out = tex.outputs["Alpha"]
		if alpha == "clip":                                  # the glTF writer then says alphaMode MASK
			cut = nt.nodes.new("ShaderNodeMath")
			cut.operation = "ROUND"
			nt.links.new(out, cut.inputs[0])
			out = cut.outputs[0]
		nt.links.new(out, b.inputs["Alpha"])
	m.surface_render_method = "BLENDED" if alpha == "blend" else "DITHERED"
	m.use_backface_culling = False
	if files["normal"]:
		t = nt.nodes.new("ShaderNodeTexImage")
		t.image = bpy.data.images.load(files["normal"], check_existing=False)
		t.image.colorspace_settings.name = "Non-Color"
		nm = nt.nodes.new("ShaderNodeNormalMap")
		nt.links.new(t.outputs["Color"], nm.inputs["Color"])
		nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
	if files["orm"]:
		t = nt.nodes.new("ShaderNodeTexImage")
		t.image = bpy.data.images.load(files["orm"], check_existing=False)
		t.image.colorspace_settings.name = "Non-Color"
		sep = nt.nodes.new("ShaderNodeSeparateColor")
		nt.links.new(t.outputs["Color"], sep.inputs["Color"])
		nt.links.new(sep.outputs["Green"], b.inputs["Roughness"])
		nt.links.new(sep.outputs["Blue"], b.inputs["Metallic"])
	return m


EYE_SIZE = 512


def bake_eye(mat, ob, size=EYE_SIZE):
	"""The picture of one of Face-Off's eyeballs. Its shader exists only in Blender, so its colour is rendered from
	straight ahead, which is also how the ball's UVs are laid out (a flat view from the front). Everything made here
	goes with the export's temporary data. Returns the picture, or None when the material is not that shader."""
	import tempfile
	node = mat.node_tree.nodes.get("FaceOff Eye") if mat is not None and mat.get("faceoff_eye_material") else None
	if node is None or node.node_tree is None:
		return None
	radius = float(node.inputs["Eye radius"].default_value)
	flat = mat.copy()
	copy = flat.node_tree.nodes["FaceOff Eye"]
	copy.node_tree = group = node.node_tree.copy()
	bsdf = next(n for n in group.nodes if n.type == "BSDF_PRINCIPLED")
	emit = group.nodes.new("ShaderNodeEmission")
	group.links.new(bsdf.inputs["Base Color"].links[0].from_socket, emit.inputs["Color"])
	out = next(n for n in group.nodes if n.type == "GROUP_OUTPUT")
	group.links.new(emit.outputs[0], out.inputs[0])

	scene = bpy.data.scenes.new("FaceOff_eye_bake")
	ball = bpy.data.objects.new("FaceOff_eye_bake", ob.data.copy())
	ball.data.materials.clear()
	ball.data.materials.append(flat)
	scene.collection.objects.link(ball)
	cam = bpy.data.cameras.new("FaceOff_eye_bake")
	cam.type, cam.ortho_scale = "ORTHO", 2 * radius
	cam.clip_start = radius / 10
	eye = bpy.data.objects.new("FaceOff_eye_bake", cam)
	eye.location, eye.rotation_euler = (0.0, -4 * radius, 0.0), (np.pi / 2, 0.0, 0.0)
	scene.collection.objects.link(eye)
	scene.camera = eye
	r = scene.render
	r.engine = "CYCLES"                      # works without a window or a graphics card
	scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = "CPU", 16, False
	r.resolution_x = r.resolution_y = size
	r.resolution_percentage = 100
	r.film_transparent = True
	r.dither_intensity = 0.0
	r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGBA"
	scene.view_settings.view_transform = "Standard"
	with tempfile.TemporaryDirectory(prefix="faceoff_eye_") as tmp:
		r.filepath = os.path.join(tmp, "eye.png")
		bpy.ops.render.render(write_still=True, scene=scene.name)
		shot = bpy.data.images.load(r.filepath)
		a = _pixels(shot).copy()
		bpy.data.images.remove(shot)
	# outside the ball's outline: repeat the colour from just inside it, so no dark or clear rim can show
	y, x = np.mgrid[0:size, 0:size] + 0.5 - size / 2
	d = np.hypot(x, y)
	edge = d > 0.47 * size
	k = 0.47 * size / d[edge]
	a[edge] = a[(y[edge] * k + size / 2).astype(int), (x[edge] * k + size / 2).astype(int)]
	a[..., 3] = 1.0
	im = bpy.data.images.new(ob.name + "_iris", size, size, alpha=True)
	im.pixels.foreach_set(np.ascontiguousarray(a, np.float32).ravel())
	im.pack()
	return im


def eye_atlas(prep, size):
	"""Both irises in one picture, size wide and size / 2 high: the left eye on the left. Each eyeball's UVs are moved
	into its half. {side: picture} is the same picture for both; {} when the eyeballs are not Face-Off's."""
	found = {}
	for side, ob in EX.balls(prep).items():
		mat = ob.data.materials[0] if ob.data.materials else None
		if mat is not None and mat.get("faceoff_eye_material"):
			found[side] = ob
	if not found:
		return {}
	half = max(int(size) // 2, 64)
	atlas = np.zeros((half, half * 2, 4), np.float32)
	atlas[..., 3] = 1.0
	for side, ob in found.items():
		im = bake_eye(ob.data.materials[0], ob, half)
		if im is None:
			return {}
		x = 0 if side == "L" else half
		atlas[:, x:x + half] = _pixels(im)
	picture = _packed(prep.name + "_eyes", atlas)
	for side, ob in found.items():
		uv = ob.data.uv_layers.active
		a = np.empty(len(ob.data.loops) * 2, np.float32)
		uv.data.foreach_get("uv", a)
		a = a.reshape(-1, 2)
		a[:, 0] = np.clip(a[:, 0], 0.0, 1.0) * 0.5 + (0.0 if side == "L" else 0.5)
		uv.data.foreach_set("uv", a.ravel())
		uv.name = "UVMap"
	return {side: picture for side in found}


def apply(prep, layout_name, job, out_dir):
	"""Write the pictures and give every part a clean material in each slot. Returns the list of picture files that
	belong in the export (empty for a layout that embeds them: those are written to a temporary folder that the
	caller deletes)."""
	import tempfile
	layout = LAYOUTS[layout_name]
	if layout["embed"]:
		prep.temp_dir = prep.temp_dir or tempfile.mkdtemp(prefix="faceoff_tex_")
		folder = prep.temp_dir
	else:
		folder = os.path.join(out_dir, layout["folder"]) if layout["folder"] else out_dir
	written, report = [], {}
	vertex = {}                     # clean material name -> the colour attribute it reads and the constant on it
	done = {}                       # what was made already: source material or hair colouring -> (material, files)
	eyes = eye_atlas(prep, job.eye_texture_size) if job.textures else {}
	sources = {part: list(ob.data.materials) for part, ob in prep.objects.items()}
	for part, ob in prep.objects.items():
		role = EX.role_of(ob)
		slots = sources[part] or [None]
		for i, src in enumerate(slots):
			hair = src is not None and HM.ROLE in src
			ball = role.startswith("ball_") and role[-1] in eyes
			if ball:
				key, stem = ("eyes",), "Eye"
			elif hair:
				tint = src.node_tree.nodes.get("Hair colour")
				tex = src.node_tree.nodes.get("Hair strand")
				key = ("hair", tex.image.name if tex and tex.image else "",
				       tuple(round(v, 4) for v in tint.inputs[7].default_value[:3]) if tint else ())
				stem = X_label(part)
				if stem.endswith(("_LOD0", "_LOD1")):
					stem = stem[:-5]
			else:
				key = ("part", part, i)
				stem = X_label(part) + (f"_{i + 1}" if i else "")
			if src is not None and not (ball or hair):
				for done_key, value in done.items():          # the same material in two slots (High eyeballs, lids)
					if done_key[0] == "part" and done_key[1] == part and sources[part][done_key[2]] == src:
						key = done_key
			if key not in done:
				done[key] = _one_material(prep, job, layout, folder, src, role, stem, eyes.get(role[-1]) if ball else None,
				                          hair, vertex)
				written += [v for v in done[key][1].values() if v]
			mat, files = done[key]
			if i < len(ob.data.materials):
				ob.data.materials[i] = mat
			else:
				ob.data.materials.append(mat)
			entry = report.setdefault(part if not i else f"{part}_{i + 1}", {})
			entry.update({k: os.path.basename(v) for k, v in files.items() if v})
	for ob in prep.objects.values():
		_own_vertex_colour(ob, [vertex.get(m.name if m else "", {"layer": "", "tint": None}) for m in ob.data.materials])
	prep.textures = report
	return [] if layout["embed"] else written


def _one_material(prep, job, layout, folder, src, role, stem, eye_picture, hair, vertex):
	if eye_picture is not None:
		maps = collect(None)
		maps.update({"albedo": eye_picture, "roughness_value": 0.12, "base_color": (1.0, 1.0, 1.0, 1.0)})   # a wet surface
		name, texture_stem = f"{prep.name}_Eye_mat", "Eyes"
	else:
		if hair:
			maps = collect_hair(src)
		elif role == "lashes":
			# the two whose written scripts blend the lashes
			maps = collect_lashes(src, soft=layout is LAYOUTS["unreal"] or
			                      layout is LAYOUTS["godot"] and job.options.get("scripts", True))
		elif role.startswith(EX.SEE_THROUGH):
			maps = collect_shell(src, role)
		else:
			maps = collect(src)
		name, texture_stem = f"{prep.name}_{stem}_mat", stem
	if job.textures and any(maps[k] is not None and 0 in tuple(maps[k].size)
	                        for k in ("albedo", "normal", "roughness", "metallic")):
		prep.warnings.append(f"A picture of the material '{src.name.rsplit('.', 1)[0]}' is missing (its file is gone); "
		                     "it is exported without it.")
	cut = hair or role == "lashes" or maps["alpha"] == "blend" and maps["albedo"] is not None
	if not job.textures:
		if not cut:
			maps["albedo"] = None
		maps["normal"] = maps["roughness"] = maps["metallic"] = None
	fmt = str(job.options.get("format", "png")).upper().replace("JPG", "JPEG")
	if fmt not in ("PNG", "JPEG"):
		from .export_core import ExportError
		raise ExportError(f"Textures are written as PNG or JPEG, not '{job.options['format']}'.")
	if fmt == "JPEG" and maps.get("alpha") and maps["albedo"] is not None:
		prep.warnings.append(f"JPEG has no transparency, which the {texture_stem} picture needs: it is written as PNG.")
	files = _write_set(maps, layout, prep.name, texture_stem, folder, int(job.texture_size or 0), fmt)
	mat = _clean_material(name, maps, files)
	prep.claim("materials", mat, name)
	vertex[mat.name] = {"layer": maps["vertex_color"], "tint": maps.get("vertex_tint")}
	prep.materials[mat.name] = {"albedo": os.path.basename(files["albedo"]) if files["albedo"] else "",
	                            "normal": os.path.basename(files["normal"]) if files["normal"] else "",
	                            "orm": os.path.basename(files["orm"]) if files["orm"] else "",
	                            "alpha": maps["alpha"], "vertex_color": bool(maps["vertex_color"]),
	                            "color": [round(float(v), 5) for v in maps["base_color"][:3]],
	                            "roughness": round(float(maps["roughness_value"]), 4)}
	if role == "lashes":
		colour = collect(src)["base_color"][:3]                          # linear, as Blender holds it
		prep.materials[mat.name]["lash_colour"] = [round(float(v), 5) for v in _encode(np.array(colour, np.float32))]
	return mat, files


def X_label(part):
	from .export_core import label
	return label(part)


def cleanup(prep):
	if prep.temp_dir and os.path.isdir(prep.temp_dir):
		shutil.rmtree(prep.temp_dir, ignore_errors=True)
		prep.temp_dir = ""
