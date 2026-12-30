# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The inside of the mouth (judge, P4 defect 9), inside Blender.

The default heads have no mouth cavity (tools/build_default_heads.py takes MakeHuman's out, because a cavity folds the fit).
With the jaw open the camera then looked through the lips at the inside of the back of the head: lit, skin-coloured,
a flat patch where a mouth should be dark.

dark_inside(head) makes the inside of the head dark: in each of the head's materials the surface seen from behind (the
Geometry node's Backfacing) is shaded as a dark, dull red-brown instead of skin. Nothing is added to the mesh, so the fit,
the expression shapes and the UVs are untouched; an open mouth and the nostrils read as openings. It is done again
whenever a material is new (a texture bake copies the material: the nodes are copied with it), and it is safe to call any
number of times.

    dark_inside(head)        -> how many materials were changed now
    is_dark(material)        whether the material already has it
    remove(head)             take it out again

Not done here: teeth, a tongue, gums. The lips' inner edge is still the edge of the mesh (a little ragged against the dark).
A head that has its own mouth cavity (an MPFB body mesh) is left alone: its cavity is a separate object with its own material,
and the skin's back faces are hidden behind it.
"""
import bpy

NODE = "FaceOff Inside"            # the Mix Shader that chooses skin or dark by which side is seen
DARK = "FaceOff Inside Dark"
FACING = "FaceOff Inside Facing"
COLOUR = (0.045, 0.012, 0.010, 1.0)          # the dark of a mouth: nearly black, a little red


def is_dark(mat):
	return bool(mat and mat.use_nodes and mat.node_tree and mat.node_tree.nodes.get(NODE))


def _surface_link(tree):
	out = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None) or \
		next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
	if out is None:
		return None, None
	links = out.inputs["Surface"].links
	return out, (links[0] if links else None)


def _apply(mat):
	if mat is None or not mat.use_nodes or mat.node_tree is None or is_dark(mat):
		return False
	tree = mat.node_tree
	out, link = _surface_link(tree)
	if out is None or link is None:
		return False
	skin = link.from_socket
	mix = tree.nodes.new("ShaderNodeMixShader")
	mix.name = mix.label = NODE
	mix.location = (out.location.x - 180, out.location.y)
	facing = tree.nodes.new("ShaderNodeNewGeometry")
	facing.name = facing.label = FACING
	facing.location = (mix.location.x - 200, mix.location.y + 220)
	dark = tree.nodes.new("ShaderNodeBsdfDiffuse")
	dark.name = dark.label = DARK
	dark.inputs["Color"].default_value = COLOUR
	dark.location = (mix.location.x - 200, mix.location.y - 160)
	tree.links.new(facing.outputs["Backfacing"], mix.inputs[0])
	tree.links.new(skin, mix.inputs[1])
	tree.links.new(dark.outputs[0], mix.inputs[2])
	tree.links.new(mix.outputs[0], out.inputs["Surface"])
	mat.use_backface_culling = False              # the inside must be drawn to be dark
	return True


def dark_inside(head):
	"""Give every material of the head a dark inside. Returns how many were changed now (0 when all had it)."""
	if head is None or head.type != "MESH":
		return 0
	n = 0
	for slot in head.material_slots:
		try:
			n += int(_apply(slot.material))
		except (RuntimeError, KeyError, AttributeError):      # a material with an unusual node tree: left as it is
			pass
	return n


def remove(head):
	n = 0
	for slot in head.material_slots:
		mat = slot.material
		if not is_dark(mat):
			continue
		tree = mat.node_tree
		mix = tree.nodes[NODE]
		src = mix.inputs[1].links[0].from_socket if mix.inputs[1].links else None
		for to in [ln.to_socket for ln in mix.outputs[0].links]:
			if src is not None:
				tree.links.new(src, to)
		for name in (NODE, DARK, FACING):
			if tree.nodes.get(name):
				tree.nodes.remove(tree.nodes[name])
		n += 1
	return n


def has_cavity(head):
	"""Whether the head brings a mouth cavity of its own (a follower object named for it)."""
	from . import engine as E
	return any(w in n.lower() for n in E.guess_followers(head) for w in ("cavity", "mouth", "teeth"))
