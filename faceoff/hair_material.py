# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Hair colour and material (P7-05, design B of the task file).

One material per hair object: Principled BSDF with

    Base Colour = strand texture (greyscale, alpha) x colour x vertex colour "Col" (the darker root)
    Alpha       = texture alpha -> Math Round (alpha clip at 0.5; the glTF exporter then writes alphaMode MASK)
    Roughness   = 0.75 - 0.4 x shine
    surface_render_method DITHERED, backface culling off (two-sided cards)

Changing the colour, the root shade or the shine touches only node values and the vertex colour: the picture is
never changed, so a swatch is instant (well under 50 ms).

    HAIR_COLOURS                 id -> (label, sRGB 0..1); "original" has no colour of its own (the style's)
    make_material(entry, colour_rgb, root_shade, shine, name)
    set_colour(ob, colour_rgb, root_shade, shine)
    colour_of(entry, colour_block) -> sRGB tuple the block stands for
    write_root_shade(ob, root_shade)
    swatch_pixels(rgb, size)     a flat picture for a colour button
"""
from collections import OrderedDict

import numpy as np

# sRGB values chosen by eye against photographs of natural hair (not measured; the "Original" swatch is the real
# colour of each style). Source: common natural hair colour ranges, from black (about #1b1614) to platinum.
HAIR_COLOURS = OrderedDict([
	("black", ("Black", (0.075, 0.062, 0.058))),
	("dark_brown", ("Dark brown", (0.200, 0.115, 0.070))),
	("brown", ("Brown", (0.340, 0.205, 0.120))),
	("light_brown", ("Light brown", (0.520, 0.340, 0.195))),
	("dark_blonde", ("Dark blonde", (0.640, 0.485, 0.270))),
	("blonde", ("Blonde", (0.840, 0.700, 0.440))),
	("platinum", ("Platinum", (0.930, 0.880, 0.760))),
	("auburn", ("Auburn", (0.470, 0.175, 0.100))),
	("red", ("Red", (0.660, 0.220, 0.100))),
	("grey", ("Grey", (0.560, 0.560, 0.565))),
	("white", ("White", (0.940, 0.940, 0.940))),
	("original", ("Original", (0.500, 0.350, 0.250))),         # the colour shown on the button only
])
ORIGINAL = "original"
CUSTOM = "custom"
STRAND_LEVEL = 0.8              # the library normalises the strand picture so its 70th percentile is this
ROOT_DARKEST = 0.85             # at Root shade 1 the root is this much darker than the rest
ROOT_REACH = 0.35               # the root shade fades out over this share of the strand
ROLE = "faceoff_hair_material"  # custom property on the material
DEFAULT_ROOT, DEFAULT_SHINE = 0.3, 0.3


def srgb_to_linear(c):
	c = np.asarray(c, dtype=np.float64)
	return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def entry_default(entry):
	"""The style's own mean colour (sRGB), or a mid brown for a manifest without one."""
	d = ((entry or {}).get("material") or {}).get("default_colour")
	return tuple(float(v) for v in d[:3]) if d and len(d) >= 3 else (0.35, 0.22, 0.13)


def colour_of(entry, c):
	"""The sRGB colour a colour block {"preset", "rgb", ...} stands for, for this style."""
	preset = (c or {}).get("preset", ORIGINAL)
	if preset in HAIR_COLOURS and preset != ORIGINAL:
		return tuple(HAIR_COLOURS[preset][1])
	if preset == CUSTOM and (c or {}).get("rgb"):
		return tuple(float(v) for v in c["rgb"][:3])
	return entry_default(entry)


def tint_for(rgb):
	"""What the colour node holds (sRGB). A picked colour is the hair's colour as it should look: the strand picture
	averages about STRAND_LEVEL, so the factor is raised by the same amount. The style's own colour is a mean of the
	original picture, treated the same way."""
	return tuple(float(min(1.0, v / STRAND_LEVEL)) for v in rgb[:3])


def root_values(hair_t, root_shade):
	"""The vertex colour (grey, 0..1) from each point's distance from the root (0 root, 1 tip)."""
	t = np.clip(np.asarray(hair_t, dtype=np.float32) / ROOT_REACH, 0.0, 1.0)
	smooth = t * t * (3.0 - 2.0 * t)
	shade = 1.0 - ROOT_DARKEST * float(np.clip(root_shade, 0.0, 1.0))
	return shade + (1.0 - shade) * smooth


def _hair_t(mesh):
	a = mesh.attributes.get("hair_t")
	if a is None or len(a.data) != len(mesh.vertices):
		return np.zeros(len(mesh.vertices), dtype=np.float32)
	out = np.empty(len(a.data), dtype=np.float32)
	a.data.foreach_get("value", out)
	return out


def write_root_shade(ob, root_shade):
	"""Write the colour attribute "Col" (the darker root) on a hair object's mesh."""
	mesh = ob.data
	n = len(mesh.vertices)
	attr = mesh.color_attributes.get("Col")
	if attr is None or len(attr.data) != n:
		if attr is not None:
			mesh.color_attributes.remove(attr)
		attr = mesh.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
	g = root_values(_hair_t(mesh), root_shade)
	rgba = np.empty((n, 4), dtype=np.float32)
	rgba[:, :3] = g[:, None]
	rgba[:, 3] = 1.0
	attr.data.foreach_set("color", rgba.ravel())
	mesh.update()


def _image(path, name):
	import bpy
	img = bpy.data.images.get(name)
	if img is not None and (img.packed_file is not None or img.source == "GENERATED"):
		return img
	if img is not None and img.filepath:
		return img
	import os
	img = bpy.data.images.load(path, check_existing=True)
	img.name = name
	try:
		img.pack()                      # the picture travels with the .blend (the add-on's folder may move)
	except RuntimeError:
		pass
	return img


def _strand_path(entry):
	import os
	m = (entry or {}).get("material") or {}
	folder = (entry or {}).get("_dir") or ""
	for key in ("strand", "diffuse"):
		p = m.get(key)
		if p and os.path.exists(os.path.join(folder, p)):
			return os.path.join(folder, p), key
	return None, None


def make_material(entry, colour_rgb=None, root_shade=DEFAULT_ROOT, shine=DEFAULT_SHINE, name=None):
	"""A new hair material for this library entry (see the module text). colour_rgb is sRGB 0..1; None is the
	style's own colour. Returns the material."""
	import bpy
	name = name or "FaceOff_Hair_" + str((entry or {}).get("id", "style"))
	old = bpy.data.materials.get(name)
	if old is not None:
		bpy.data.materials.remove(old)
	mat = bpy.data.materials.new(name)
	mat[ROLE] = str((entry or {}).get("id", ""))
	try:
		mat.use_nodes = True
	except (AttributeError, RuntimeError):      # Blender 5 always has nodes
		pass
	tree = mat.node_tree
	tree.nodes.clear()
	n = tree.nodes
	out = n.new("ShaderNodeOutputMaterial")
	out.location = (700, 0)
	bsdf = n.new("ShaderNodeBsdfPrincipled")
	bsdf.location = (420, 0)
	tex = n.new("ShaderNodeTexImage")
	tex.name = tex.label = "Hair strand"
	tex.location = (-500, 100)
	tex.interpolation = "Linear"
	tex.extension = "EXTEND"
	path, key = _strand_path(entry)
	if path:
		img = _image(path, f"FaceOff_Hair_{entry.get('id', 'style')}_{key}")
		tex.image = img
		if key == "diffuse":
			img.alpha_mode = "STRAIGHT"
	tint = n.new("ShaderNodeMix")
	tint.name = tint.label = "Hair colour"
	tint.data_type = "RGBA"
	tint.blend_type = "MULTIPLY"
	tint.location = (-220, 120)
	tint.inputs[0].default_value = 1.0
	root = n.new("ShaderNodeMix")
	root.name = root.label = "Hair root shade"
	root.data_type = "RGBA"
	root.blend_type = "MULTIPLY"
	root.location = (60, 80)
	root.inputs[0].default_value = 1.0
	col = n.new("ShaderNodeVertexColor")
	col.layer_name = "Col"
	col.location = (-220, -140)
	clip = n.new("ShaderNodeMath")
	clip.name = clip.label = "Alpha clip"
	clip.operation = "ROUND"
	clip.location = (60, -160)
	L = tree.links
	L.new(tex.outputs["Color"], tint.inputs[6])
	L.new(tint.outputs[2], root.inputs[6])
	L.new(col.outputs["Color"], root.inputs[7])
	L.new(root.outputs[2], bsdf.inputs["Base Color"])
	L.new(tex.outputs["Alpha"], clip.inputs[0])
	L.new(clip.outputs["Value"], bsdf.inputs["Alpha"])
	L.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
	for k, v in (("Specular IOR Level", 0.3), ("Metallic", 0.0)):
		if k in bsdf.inputs:
			bsdf.inputs[k].default_value = v
	mat.surface_render_method = "DITHERED"
	mat.use_backface_culling = False
	rgb = tuple(colour_rgb) if colour_rgb is not None else entry_default(entry)
	_set_nodes(mat, rgb, shine, plain=(key == "diffuse"))
	return mat


def _set_nodes(mat, rgb, shine, plain=False):
	tree = mat.node_tree
	tint = tree.nodes.get("Hair colour")
	if plain:                                   # no strand picture: the diffuse already holds a colour; leave it
		lin = (1.0, 1.0, 1.0)
	else:
		lin = tuple(float(v) for v in srgb_to_linear(tint_for(rgb)))
	tint.inputs[7].default_value = (lin[0], lin[1], lin[2], 1.0)
	bsdf = tree.nodes.get("Principled BSDF")
	bsdf.inputs["Roughness"].default_value = float(np.clip(0.75 - 0.4 * float(np.clip(shine, 0.0, 1.0)), 0.05, 1.0))


def material_of(ob):
	for m in (ob.data.materials if ob is not None and ob.type == "MESH" else ()):
		if m is not None and ROLE in m:
			return m
	return None


def set_colour(ob, colour_rgb, root_shade=DEFAULT_ROOT, shine=DEFAULT_SHINE):
	"""Recolour a hair object: node values and the vertex colour only; the picture is never touched."""
	mat = material_of(ob)
	if mat is None:
		return False
	key_plain = mat.node_tree.nodes["Hair strand"].image is not None and "_diffuse" in mat.node_tree.nodes["Hair strand"].image.name
	_set_nodes(mat, tuple(colour_rgb), shine, plain=key_plain)
	write_root_shade(ob, root_shade)
	return True


def swatch_pixels(rgb, size=32):
	"""RGBA floats (size x size, row by row) for a round-cornered swatch of this sRGB colour; Blender's icons are
	in the display's colour space, so the sRGB values go in as they are."""
	yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
	c = (size - 1) / 2.0
	d = np.maximum(np.abs(xx - c), np.abs(yy - c))
	edge = size / 2.0 - 1.0
	inside = (d <= edge).astype(np.float32)
	rim = ((d > edge - 1.5) & (d <= edge)).astype(np.float32)
	px = np.zeros((size, size, 4), dtype=np.float32)
	px[..., :3] = np.asarray(rgb[:3], dtype=np.float32)
	px[..., :3] = px[..., :3] * (1.0 - 0.35 * rim[..., None])
	px[..., 3] = inside
	return px.ravel()
