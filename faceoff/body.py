# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The default bodies under a default head (Phase 10).

The default heads and bodies are cut from the same MakeHuman mesh, so every head vertex is one body vertex. The
head never moves (the photo cameras are placed round it); the body is shaped under it, its neck taken to the head's
neck exactly, the difference fading out over FADE below. Its own head is hidden by a Mask modifier.

Blender only. `add_body`, `shape` and `export_body` are the whole interface.
"""
import functools
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector, kdtree

from . import shape_keys as SK

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
COLLECTION = "Face-Off Body"
# each -1..1; 0 is the body as built. masculine: -1 is a woman's build, 1 a man's (a male body is at 1 already, so only
# its negative side changes anything, and the other way round for a female body); age: -1 teens, 1 about 90
SLIDERS = ("weight", "muscle", "shoulders", "waist", "hips", "age", "masculine")
OWN = "faceoff_own_body"                                          # marks the copies attach_own makes, for the export
HEIGHT_RANGE = (1.45, 2.10)                                       # metres; 0 keeps the natural height
FADE = 0.08                                                       # metres below the neck the head's shape fades over
HIDDEN = "faceoff_hidden"
HID = "faceoff_hid_original"                                      # on what attach_own hid, so that remove_own shows it again


def body_of(kind=None):
	"""The default body object in this file, or None."""
	for ob in bpy.data.objects:
		k = ob.get("faceoff_default_body")
		if ob.type == "MESH" and k and (kind is None or k == kind):
			return ob
	return None


def _data(kind):
	with np.load(os.path.join(MODELS, f"body_{kind}.npz")) as z:
		return {k: z[k] for k in z.files}


def _coords(block, n):
	co = np.empty(n * 3, np.float32)
	block.foreach_get("co", co)
	return co.reshape(n, 3).astype(float)


def _world(ob, co):
	m = np.array(ob.matrix_world)
	return co @ m[:3, :3].T + m[:3, 3]


def _expression(name):
	"""Whether a shape key is a face the head pulls (an ARKit shape, or a correction driven by one), not its shape."""
	from . import eyes as EY
	from . import face_drive as FD
	from .metrics import ARKIT_52
	return name in ARKIT_52 or name.startswith((EY.FIX_PREFIX, EY.BLINK_FIX, FD.BONE_FIX))


def _at_rest(fn):
	"""Run fn(context, head, ...) with the head upright, whatever an animation has turned it to."""
	@functools.wraps(fn)
	def run(context, head, *args, **kw):
		from . import anim_apply as A
		with A.turn_paused(head):
			return fn(context, head, *args, **kw)
	return run


def _no_turn(ob):
	"""A copy that rides on a skeleton does not hang on the head's turn pivot as well."""
	from . import anim_apply as A
	c = ob.constraints.get(A.TURN)
	if c is not None:
		ob.constraints.remove(c)


def _head_now(head):
	"""The head as shaped (its shape keys as set), in the world, with a neutral face: an expression it holds at the
	moment is not part of its shape."""
	keys = head.data.shape_keys
	n = len(head.data.vertices)
	if not keys:
		return _world(head, _coords(head.data.vertices, n))
	basis = _coords(keys.key_blocks[0].data, n)
	co = basis.copy()
	for k in keys.key_blocks[1:]:
		if k.value and not k.mute and not _expression(k.name):
			co += (_coords(k.data, n) - _coords(k.relative_key.data, n)) * k.value
	return _world(head, co)


def head_map(head, data):
	"""The body vertex under every head vertex."""
	if len(head.data.vertices) == len(data["head_index"]):
		return data["head_index"]
	keys = head.data.shape_keys
	rest = keys.key_blocks[0].data if keys else head.data.vertices
	rest = _world(head, _coords(rest, len(head.data.vertices))) - np.array(head.matrix_world.translation)
	tree = kdtree.KDTree(len(data["base"]))
	for i, p in enumerate(data["base"]):
		tree.insert(p, i)
	tree.balance()
	found = [tree.find(p) for p in rest]
	if max(d for _p, _i, d in found) > 0.005:
		own = head.get("faceoff_default_head")
		if own:
			raise RuntimeError(f"This body does not fit the {own} head. Choose the {own} body")
		raise RuntimeError("This head is not one of Face-Off's default heads at its own size, so no default body fits it")
	return np.array([i for _p, i, _d in found])


def remove_body():
	for ob in [o for o in bpy.data.objects if o.get("faceoff_default_body")]:
		bpy.data.objects.remove(ob, do_unlink=True)
	coll = bpy.data.collections.get(COLLECTION)
	if coll is not None and not coll.all_objects:
		bpy.data.collections.remove(coll)


def _hidden_vertices(me, ring):
	"""Everything the neck ring cuts off from the feet: the body's own head."""
	near = [[] for _ in me.vertices]
	for e in me.edges:
		a, b = e.vertices
		near[a].append(b)
		near[b].append(a)
	top = max(range(len(me.vertices)), key=lambda i: me.vertices[i].co.z)
	seen, stack = {top}, [top]
	while stack:
		for j in near[stack.pop()]:
			if j not in seen and j not in ring:
				seen.add(j)
				stack.append(j)
	return sorted(seen)


def add_body(context, kind, head):
	"""Bring in the male or female body and put it under `head`."""
	path = os.path.join(MODELS, f"default_body_{kind}.blend")
	if not os.path.exists(path):
		raise RuntimeError(f"default body missing: {path}")
	data = _data(kind)
	from . import anim_apply as A
	with A.turn_paused(head):
		index = head_map(head, data)                 # refuse before anything changes
	old = body_of()
	sliders = dict(old.get("faceoff_sliders") or {}) if old else {}
	remove_own()
	remove_body()
	with bpy.data.libraries.load(path, link=False) as (src, dst):
		dst.collections = [COLLECTION]
	coll = dst.collections[0]
	context.scene.collection.children.link(coll)
	body = next(o for o in coll.all_objects if o.type == "MESH")
	ring = set(int(i) for i in index[data["head_ring"]])
	group = body.vertex_groups.new(name=HIDDEN)
	group.add(_hidden_vertices(body.data, ring), 1.0, "REPLACE")
	mask = body.modifiers.new("Face-Off head", "MASK")
	mask.vertex_group, mask.invert_vertex_group = HIDDEN, True
	body.modifiers.move(len(body.modifiers) - 1, 0)
	body["faceoff_head_object"] = head.name
	shape(context, head, sliders)
	return body


@_at_rest
def shape(context, head, sliders):
	"""Shape the body (slider values and "height" in metres) and join its neck to the head as it is now."""
	body = body_of()
	if body is None:
		raise RuntimeError("Add a body first")
	kind = body["faceoff_default_body"]
	data = _data(kind)
	index = head_map(head, data)
	place = np.array(head.matrix_world.translation)      # a second head stands beside the first: its body goes there too
	base = data["base"].astype(float) + place
	co, bones = base.copy(), data["bones"].astype(float) + place
	for name in SLIDERS:
		v = max(-1.0, min(1.0, float(sliders.get(name, 0.0))))
		if v:
			key = name + ("+" if v > 0 else "-")
			co += abs(v) * data["d_" + key]
			bones += abs(v) * data["b_" + key]
	at_head = _head_now(head)
	ring = data["head_ring"]
	ring_body = index[ring]
	neck = co[ring_body].mean(0)
	height = float(sliders.get("height", 0.0))
	if height:
		height = max(HEIGHT_RANGE[0], min(HEIGHT_RANGE[1], height))
		top = at_head[:, 2].max()
		scale = (height - (top - neck[2])) / (neck[2] - co[:, 2].min())
		co = neck + (co - neck) * scale
		bones = neck + (bones - neck) * scale
	# the head's own vertices lie on it exactly; below the neck the difference fades out
	off = at_head[ring] - co[ring_body]
	tree = kdtree.KDTree(len(ring_body))
	for j, i in enumerate(ring_body):
		tree.insert(base[i], j)
	tree.balance()
	for i in range(len(co)):
		_p, j, d = tree.find(base[i])
		if d < FADE:
			w = 1.0 - d / FADE
			co[i] += off[j] * (w * w * (3 - 2 * w))
	co[index] = at_head
	body.data.vertices.foreach_set("co", co.astype(np.float32).ravel())
	body.data.update()
	_fit_rig(context, body.parent, list(data["bone_names"]), bones)
	body["faceoff_sliders"] = {k: float(v) for k, v in sliders.items()}
	match_skin(head, body, index[ring], ring)
	return body


def _fit_rig(context, rig, names, bones):
	before = context.view_layer.objects.active
	context.view_layer.objects.active = rig
	bpy.ops.object.mode_set(mode="EDIT")
	try:
		for name, (h, t) in zip(names, bones):
			b = rig.data.edit_bones[str(name)]
			b.head, b.tail = Vector(h), Vector(t)
	finally:
		bpy.ops.object.mode_set(mode="OBJECT")
		context.view_layer.objects.active = before


def _picture(ob):
	mat = ob.data.materials[0] if ob.data.materials else None
	if not mat or not mat.node_tree:
		return None, None
	for n in mat.node_tree.nodes:
		if n.type == "TEX_IMAGE" and n.image and any(link.to_socket.name == "Base Color" for link in n.outputs["Color"].links):
			return mat, n
	return mat, None


def _sample(image, ob, verts):
	"""The picture's colour at these vertices of the object."""
	w, h = image.size
	px = np.empty(w * h * 4, np.float32)
	image.pixels.foreach_get(px)
	px = px.reshape(h, w, 4)
	uv = ob.data.uv_layers.active.data
	want, out = set(int(v) for v in verts), []
	for loop in ob.data.loops:
		if loop.vertex_index in want:
			u, v = uv[loop.index].uv
			out.append(px[int(v % 1 * (h - 1)), int(u % 1 * (w - 1)), :3])
	return np.median(np.array(out), 0), px


def match_skin(head, body, ring_body, ring_head):
	"""Tint the body's skin to the head's at the neck, so a baked head texture has no colour step there."""
	_mat, head_node = _picture(head)
	mat, body_node = _picture(body)
	if head_node is None or body_node is None:
		return
	source = bpy.data.images.get(body.get("faceoff_skin_source", "")) or body_node.image
	body["faceoff_skin_source"] = source.name
	want, _ = _sample(head_node.image, head, ring_head)
	have, px = _sample(source, body, ring_body)
	ratio = np.clip(want / np.maximum(have, 1e-3), 0.4, 2.0)
	if body_node.image == source:                    # the head file's own picture is shared: the body gets its own
		tinted = bpy.data.images.new("FaceOff_BodySkin", source.size[0], source.size[1], alpha=True)
		own = mat.copy()
		body.data.materials[0] = own
		_mat2, body_node = _picture(body)
		body_node.image = tinted
	tinted = body_node.image
	px[:, :, :3] = np.clip(px[:, :, :3] * ratio, 0.0, 1.0)
	tinted.pixels.foreach_set(px.ravel())
	tinted.pack()


def _bake_rest(ob, world):
	"""Make the shape `world` (vertices in the world) the object's rest shape. The keys that shaped it are used up;
	the face shapes keep their own movement, also one that is on at the moment."""
	n = len(ob.data.vertices)
	m = np.array(ob.matrix_world.inverted())
	mix = world @ m[:3, :3].T + m[:3, 3]
	keys = ob.data.shape_keys
	if keys:
		moved = mix - _coords(keys.key_blocks[0].data, n)
		drop = [k.name for k in keys.key_blocks[1:] if k.value and not _expression(k.name)]
		for k in keys.key_blocks[1:]:
			if k.name not in drop:
				k.data.foreach_set("co", (_coords(k.data, n) + moved).astype(np.float32).ravel())
		keys.key_blocks[0].data.foreach_set("co", mix.astype(np.float32).ravel())
		for name in drop:
			SK.remove_key(ob, keys.key_blocks[name])
	ob.data.vertices.foreach_set("co", mix.astype(np.float32).ravel())


def _face_parts(head, but=()):
	"""The eyes, lashes and brows that belong to the head, and the hair it wears (not its export levels)."""
	mine = (None, head.get("faceoff_head_id"))           # with several heads in the file, not another head's parts
	return [o for o in bpy.data.objects if o is not head and o not in but and not o.get(OWN) and o.type == "MESH"
	        and o.get("faceoff_head_id") in mine
	        and (o.get("faceoff_default_head") or o.get("faceoff_hair") and o.parent is head and "faceoff_lod" not in o)
	        and o.visible_get()]


def _ride(ob, rig, bone):
	"""Hang the object on a bone where it stands."""
	world = ob.matrix_world.copy()
	ob.parent, ob.parent_type, ob.parent_bone = rig, "BONE", bone
	ob.matrix_world = world


def _skin_to(ob, rig, bone, posed=False):
	"""Weight all of the object to one bone. An object that only hangs on a bone comes out of the glTF writer in the
	wrong place when the skeleton is scaled, and Unreal makes a mesh of its own of it. posed: it stands where the
	bone's pose has it now; else where the bone's rest has it."""
	world = ob.matrix_world.copy()
	if posed:
		at = rig.matrix_world
		world = at @ rig.data.bones[bone].matrix_local @ rig.pose.bones[bone].matrix.inverted() @ at.inverted() @ world
	ob.parent, ob.parent_type, ob.parent_bone = rig, "OBJECT", ""
	ob.matrix_parent_inverse = rig.matrix_world.inverted()
	ob.matrix_basis = world
	ob.vertex_groups.clear()
	ob.vertex_groups.new(name=bone).add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
	for m in [m for m in ob.modifiers if m.type == "ARMATURE"]:
		ob.modifiers.remove(m)
	ob.modifiers.new("Armature", "ARMATURE").object = rig


def _joined(context, head):
	"""One rigged copy of head and body for export. Returns the objects made (rig first)."""
	body = body_of()
	data = _data(body["faceoff_default_body"])
	index = head_map(head, data)
	rig = body.parent
	made = []

	def copy(ob, data_too=True):
		c = ob.copy()
		if data_too and ob.data:
			c.data = ob.data.copy()
		_no_turn(c)
		context.scene.collection.objects.link(c)
		made.append(c)
		return c

	rig2 = copy(rig)
	h = copy(head)
	h.name = "Character"
	if h.data.shape_keys:
		_bake_rest(h, _head_now(head))
	h.vertex_groups.clear()
	names = [g.name for g in body.vertex_groups]
	groups = {nm: h.vertex_groups.new(name=nm) for nm in names if nm != HIDDEN}
	for hv, bv in enumerate(index):
		for g in body.data.vertices[int(bv)].groups:
			if names[g.group] != HIDDEN and g.weight > 0:
				groups[names[g.group]].add([hv], g.weight, "REPLACE")
	b = copy(body)
	b.modifiers.clear()
	b.parent = None
	import bmesh
	hidden = b.vertex_groups[HIDDEN].index
	bm = bmesh.new()
	bm.from_mesh(b.data)
	deform = bm.verts.layers.deform.active
	bmesh.ops.delete(bm, geom=[v for v in bm.verts if hidden in v[deform]], context="VERTS")
	bm.to_mesh(b.data)
	bm.free()
	b.vertex_groups.remove(b.vertex_groups[HIDDEN])
	with context.temp_override(active_object=h, selected_editable_objects=[h, b], selected_objects=[h, b]):
		bpy.ops.object.join()
	made.remove(b)
	bm = bmesh.new()
	bm.from_mesh(h.data)
	bmesh.ops.remove_doubles(bm, verts=[v for v in bm.verts if v.is_boundary], dist=1e-4)
	bm.to_mesh(h.data)
	bm.free()
	h.modifiers.clear()
	h.parent = rig2
	h.matrix_parent_inverse = rig2.matrix_world.inverted()
	h.modifiers.new("Armature", "ARMATURE").object = rig2
	# eyes, lashes, brows and hair ride on the head bone
	for ob in _face_parts(head, but=(h,)):
		c = copy(ob)
		_bake_rest(c, _head_now(ob))
		_skin_to(c, rig2, "head")
	return made


def _rejoin(context, head):
	"""Join the body to the head again when the head was fitted, moved or changed since: the neck would have a gap."""
	body = body_of()
	data = _data(body["faceoff_default_body"])
	ring = data["head_ring"]
	at_body = _world(body, _coords(body.data.vertices, len(body.data.vertices)))[head_map(head, data)[ring]]
	if np.abs(at_body - _head_now(head)[ring]).max() > 1e-5:
		shape(context, head, dict(body.get("faceoff_sliders") or {}))


def own_parts():
	"""What attach_own made and is still in the file: [rig, head, body, eyes and brows...], or []."""
	rank = {"rig": 0, "head": 1, "body": 2}
	found = sorted((o for o in bpy.data.objects if o.get(OWN)), key=lambda o: rank.get(o[OWN], 3))
	return found if [o[OWN] for o in found[:3]] == ["rig", "head", "body"] else []


def _own_copies(context):
	"""Copies of the person's own body with the head on it, for export: the head's shape baked in."""
	parts = own_parts()
	made, new = [], {}
	for ob in parts:
		c = ob.copy()
		c.data = ob.data.copy()
		_no_turn(c)
		context.scene.collection.objects.link(c)
		made.append(c)
		new[ob] = c
	for ob, c in new.items():
		if ob.parent in new:
			c.parent = new[ob.parent]
		for m in c.modifiers:
			if m.type == "ARMATURE" and m.object in new:
				m.object = new[m.object]
	made[1].name = "Character"
	context.view_layer.update()
	for ob, c in zip(parts, made):
		if ob.type == "MESH" and c is not made[2] and ob.data.shape_keys:
			_bake_rest(c, _head_now(ob))
	for c in made[3:]:
		_skin_to(c, made[0], c.parent_bone, posed=True)
	return made


def _for_games(made, head, body, path):
	"""The copies as an engine needs them, in the same way as 7 Export: Face-Off's helper shapes folded into the 52
	face shapes, the eyeballs with shapes that turn them, one plain material each with the eye, lash and hair colours
	in its picture. The two see-through shells round the eyes need a shader of their own and are left out. `made` is
	changed to what goes in the file. Returns the Prepared (its pictures go with export_textures.cleanup)."""
	from . import export_core as X
	from . import export_eyes as EX
	from . import export_textures as XT
	stem = os.path.splitext(os.path.basename(path))[0]
	prep = X.Prepared(scene=bpy.context.scene, name=X.export_name(stem)[0], armature=made[0])
	for ob in list(made[1:]):
		role = EX.role_of(ob)
		if role.startswith(EX.SEE_THROUGH):
			made.remove(ob)
			bpy.data.objects.remove(ob, do_unlink=True)
			continue
		if ob is made[1]:
			part = "head"
		elif ob is body:
			part = "body"
		elif ob.get("faceoff_hair"):
			part = "hair_" + ob["faceoff_hair"]
		elif role:
			part = "eyes_" + role[-1] if role.startswith("ball_") else role
		else:
			part = X.part_of(ob.name, "")
		while part in prep.objects:
			part += "_2"
		prep.objects[part] = ob
	shut = EX.shut_at(head)
	face = made[1].data.shape_keys
	act = face.animation_data if face else None
	for part, ob in prep.objects.items():
		if part == "body":
			continue
		if part != "head":
			ob.name = X.label(part)
		EX.fold_fixes(ob, shut)
		X.clean_shapes(ob)
		keys = ob.data.shape_keys
		if keys is not None and part != "head":
			keys.animation_data_clear()                      # drivers from the head; the same names take their place
			if act is not None and act.action is not None:
				ad = keys.animation_data_create()            # a face clip moves the lids, lashes and beard too
				ad.action = act.action
				if getattr(act, "action_slot", None) is not None:
					ad.action_slot = act.action_slot
	EX.add_look_shapes(prep)
	for slot in (body.material_slots if body is not None else ()):
		b = XT._principled(slot.material)
		if b is not None and not b.inputs["Alpha"].is_linked and b.inputs["Alpha"].default_value < 0.01:
			slot.material = slot.material.copy()             # many FBX files come in with an opacity of 0
			XT._principled(slot.material).inputs["Alpha"].default_value = 1.0
	skin = made[1].data.materials[0] if made[1].data.materials else None
	same = [(ob, i) for part, ob in prep.objects.items() if part.startswith("lid_")
	        for i, m in enumerate(ob.data.materials) if m is not None and m == skin]
	XT.apply(prep, "glb", X.ExportJob(target="glb", name=prep.name), os.path.dirname(os.path.abspath(path)))
	for ob, i in same:
		ob.data.materials[i] = made[1].data.materials[0]     # the lids' skin is the face's: one picture in the file
	return prep


def _own_actions(rig):
	"""Give the rig's copy its own copies of its clips, so that they can be changed. Returns them, or None when a clip
	moves the skeleton's object itself."""
	ad = rig.animation_data
	if ad is None:
		return []
	users = ([ad] if ad.action is not None else []) + [s for t in ad.nla_tracks for s in t.strips if s.action is not None]
	made = {}
	for u in users:
		act, slot = u.action, u.action_slot
		if act.name not in made:
			made[act.name] = act.copy()
		new = made[act.name]
		u.action = new
		if slot is not None:
			u.action_slot = next((x for x in new.slots if x.identifier == slot.identifier), new.slots[0])
	curves = [fc for a in made.values() for layer in a.layers for st in layer.strips
	          for bag in st.channelbags for fc in bag.fcurves]
	return None if any(not fc.data_path.startswith("pose.bones") for fc in curves) else curves


def _centimetres(scene, rig, meshes):
	"""An FBX in metres gives Unreal a root bone of scale 100 (export_unreal.centimetres). Not done when a clip moves
	the skeleton's object: its keys are in metres."""
	curves = _own_actions(rig)
	if curves is None:
		return
	size = 100.0 * sum(rig.matrix_world.to_scale()) / 3.0
	for fc in curves:
		if fc.data_path.endswith(".location"):
			for k in fc.keyframe_points:
				for point in (k.co, k.handle_left, k.handle_right):
					point.y *= size
	for pb in rig.pose.bones:
		pb.location *= size
	S = Matrix.Scale(100.0, 4)
	for ob in meshes:
		world = ob.matrix_world.copy()
		ob.parent = None
		ob.data.transform(S @ world, shape_keys=True)
		ob.matrix_world = Matrix.Identity(4)
	rig.data.transform(S @ rig.matrix_world)
	rig.matrix_world = Matrix.Identity(4)
	for ob in meshes:
		ob.parent = rig
		ob.matrix_parent_inverse = Matrix.Identity(4)
	scene.unit_settings.system = "METRIC"
	scene.unit_settings.scale_length = 0.01


def _takes(scene, rig, face):
	"""The clips as the FBX writer wants them: it writes one take for each strip on the skeleton's tracks, with what the
	face does at the same time, and leaves out a clip that is only the active one. Returns the writer's settings."""
	ad = rig.animation_data
	if ad is not None and ad.action is not None:
		act, slot = ad.action, ad.action_slot
		ad.action = None
		name = act.name[:-4] if act.name[-4:-3] == "." and act.name[-3:].isdigit() else act.name     # it is a copy's
		track = ad.nla_tracks.new()
		track.name = name
		strip = track.strips.new(name, int(act.frame_range[0]), act)
		if slot is not None:
			strip.action_slot = slot
	if ad is not None and any(not t.mute and t.strips for t in ad.nla_tracks):
		return {"bake_anim_use_nla_strips": True, "bake_anim_use_all_actions": False}
	keys = face.data.shape_keys
	act = keys.animation_data.action if keys and keys.animation_data else None
	if act is None:
		return {"bake_anim": False}
	scene.frame_start, scene.frame_end = int(act.frame_range[0]), max(int(act.frame_range[1]), int(act.frame_range[0]) + 1)
	return {"bake_anim_use_nla_strips": False, "bake_anim_use_all_actions": False}


@_at_rest
def export_body(context, head, path):
	"""The head on its body (the default one, or the person's own: attach_own) as one rigged character, to .glb or
	.fbx, feet on the ground."""
	own = bool(own_parts())
	if not own and body_of() is None:
		raise RuntimeError("Add a body first")
	ext = os.path.splitext(path)[1].lower()
	if ext not in (".glb", ".fbx"):
		raise RuntimeError("Export the character to a .glb or .fbx file")
	from . import export_core as X
	from . import export_textures as XT
	if not own:
		_rejoin(context, head)
	picked, active = list(context.selected_objects), context.view_layer.objects.active
	before, prep, lent = X.snapshot(), None, []
	units = context.scene.unit_settings
	kept = units.system, units.scale_length
	frames = context.scene.frame_start, context.scene.frame_end, context.scene.frame_current
	try:
		made = _own_copies(context) if own else _joined(context, head)
		rig, mesh = made[0], made[2 if own else 1]
		context.view_layer.update()
		prep = _for_games(made, head, mesh if own else None, path)
		# Unreal makes a bone of the skeleton's object, but not of one called exactly "Armature". A skeleton with
		# several root bones needs that bone: without it Unreal keeps the first root and drops the others
		one = sum(b.parent is None for b in rig.data.bones) == 1
		for ob, name in ((rig, "Armature" if one else prep.name + "_Rig"), (made[1], "Character")):
			other = bpy.data.objects.get(name)
			if other is not None and other is not ob:
				other.name = name + ".source"
				lent.append((other, name))
			ob.name = name
		floor = min((mesh.matrix_world @ v.co).z for v in mesh.data.vertices)
		rig.location.z -= floor
		for o in context.view_layer.objects:
			o.select_set(o in made)
		context.view_layer.objects.active = rig
		os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
		if ext == ".glb":
			bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_morph=True)
		else:
			context.view_layer.update()
			_centimetres(context.scene, rig, made[1:])
			takes = _takes(context.scene, rig, made[1])
			bpy.ops.export_scene.fbx(filepath=path, use_selection=True, add_leaf_bones=False,
			                         apply_scale_options="FBX_SCALE_ALL", path_mode="COPY", embed_textures=True, **takes)
	finally:
		if prep is not None:
			XT.cleanup(prep)
		X.cleanup_new(before)
		units.system, units.scale_length = kept
		context.scene.frame_start, context.scene.frame_end = frames[:2]
		context.scene.frame_set(frames[2])
		for ob, name in lent:
			ob.name = name
		for o in context.view_layer.objects:
			o.select_set(o in picked)
		context.view_layer.objects.active = active
	return path


def _named_bone(rig, word):
	"""The rig's bone for `word` ("head", "neck"): an exact name first ("head", "mixamorig:Head"), then any."""
	bones = [b for b in rig.data.bones if word in b.name.lower()]
	exact = [b for b in bones if b.name.lower().split(":")[-1].rstrip("_0123456789") == word]
	return min(exact or bones, key=lambda b: len(b.name), default=None)


def _cut(ob, z, keep_above, centre, reach, bones=()):
	"""Cut the mesh at height z and drop one side. Above the cut only what is near the neck's axis (`reach`) or moves
	mostly with one of `bones` (the head and what hangs on it: a cartoon head is wider than any reach) goes, so that
	raised arms stay."""
	import bmesh
	m = ob.matrix_world.copy()
	bm = bmesh.new()
	bm.from_mesh(ob.data)
	bm.transform(m)
	bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, z), plane_no=(0, 0, 1))

	groups = {g.index for g in ob.vertex_groups if g.name in set(bones)}
	deform = bm.verts.layers.deform.active

	def gone(v):
		if keep_above:
			return v.co.z < z - 1e-5
		if v.co.z <= z + 1e-5:
			return False
		if (v.co.xy - centre).length < reach:
			return True
		w = v[deform] if deform is not None else {}
		return sum(x for g, x in w.items() if g in groups) > 0.5 * max(sum(w.values()), 1e-9)

	bmesh.ops.delete(bm, geom=[v for v in bm.verts if gone(v)], context="VERTS")
	bm.transform(m.inverted())
	bm.to_mesh(ob.data)
	bm.free()
	ob.data.update()


def _radii(co, z, centre, band=0.012, bins=24):
	"""The neck's radius at height z, by direction."""
	near = co[(np.abs(co[:, 2] - z) < band)]
	d = near[:, :2] - np.array(centre)
	r = np.linalg.norm(d, axis=1)
	d, r = d[r < 0.14], r[r < 0.14]
	if not len(r):
		return None
	which = ((np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * bins).astype(int) % bins
	out = np.array([r[which == i].max() if (which == i).any() else np.nan for i in range(bins)])
	have = np.flatnonzero(~np.isnan(out))
	return np.interp(np.arange(bins), have, out[have], period=bins)


def remove_own():
	"""Take away what attach_own made and show the originals again."""
	for ob in [o for o in bpy.data.objects if o.get(OWN)]:
		data = ob.data
		bpy.data.objects.remove(ob, do_unlink=True)
		if data is not None and data.users == 0:
			(bpy.data.meshes if isinstance(data, bpy.types.Mesh) else bpy.data.armatures).remove(data)
	for ob in bpy.data.objects:
		if ob.get(HID):
			del ob[HID]
			ob.hide_set(False)
			ob.hide_render = False


@_at_rest
def attach_own(context, head, body):
	"""Put the head on the person's own rigged body, as copies; the originals are only hidden.

	The body is scaled and moved so that its head bone meets the head's neck (the head stays on the photos), both
	are cut at one height in the neck, and the head's neck is drawn in or out to the body's there. The two stay
	separate meshes on one skeleton, with a seam at the cut. Returns (head copy, body copy, rig copy)."""
	rig = next((m.object for m in body.modifiers if m.type == "ARMATURE" and m.object), None)
	if rig is None:
		raise RuntimeError("Choose a body mesh that has a skeleton (an Armature modifier)")
	head_bone, neck_bone = _named_bone(rig, "head"), _named_bone(rig, "neck")
	if head_bone is None or neck_bone is None:
		raise RuntimeError('The skeleton needs bones with "head" and "neck" in their names')
	kind = head.get("faceoff_default_head")
	if not kind:
		raise RuntimeError("Your own body works with Face-Off's default heads")
	data = _data(kind)
	index = head_map(head, data)
	names = list(data["bone_names"])
	at_head = _head_now(head)
	ring = data["head_ring"]
	# where the default body's head bone is under this head
	move = (at_head[ring] - data["base"][index[ring]]).mean(0)
	want_head = data["bones"][names.index("head")][0] + move
	want_neck = data["bones"][names.index("neck_01")][0] + move
	remove_own()                       # an earlier try goes; the originals are only hidden
	made = []
	for ob in (rig, body, head):
		c = ob.copy()
		c.data = ob.data.copy()
		_no_turn(c)
		context.scene.collection.objects.link(c)
		c.name = f"{ob.name}_character"
		made.append(c)
	rig2, body2, head2 = made
	context.view_layer.update()
	mine = rig.matrix_world @ head_bone.head_local
	floor = min((body.matrix_world @ v.co).z for v in body.data.vertices)
	scale = (want_head[2] - min(0.0, floor)) / max(mine.z - floor, 1e-6)
	rig2.scale = rig.scale * scale
	context.view_layer.update()
	rig2.location += Vector(want_head) - (rig2.matrix_world @ head_bone.head_local)
	body2.parent = rig2
	body2.matrix_parent_inverse = body.matrix_parent_inverse.copy() if body.parent is rig else rig.matrix_world.inverted()
	for m in body2.modifiers:
		if m.type == "ARMATURE":
			m.object = rig2
	context.view_layer.update()

	z = float(want_neck[2] + 0.5 * (want_head[2] - want_neck[2]))
	centre = Vector((float(want_head[0]), float(want_neck[1])))
	body_co = _world(body2, _coords(body2.data.vertices, len(body2.data.vertices)))
	want = _radii(body_co, z, centre)
	have = _radii(at_head, z, centre)
	if want is not None and have is not None:
		ratio = np.clip(want / have, 0.75, 1.3)
		keys = head2.data.shape_keys
		blocks = [k.data for k in keys.key_blocks] if keys else [head2.data.vertices]
		n = len(head2.data.vertices)
		d = at_head[:, :2] - np.array(centre)
		angle = (np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * len(ratio) - 0.5
		r = np.interp(angle, np.arange(len(ratio)), ratio, period=len(ratio))
		w = np.clip(1.0 - (at_head[:, 2] - z) / 0.05, 0.0, 1.0)
		shift = np.zeros((n, 3))
		shift[:, :2] = d * ((r - 1.0) * w)[:, None]
		shift = shift @ np.array(head2.matrix_world.inverted())[:3, :3].T
		for block in blocks:
			block.foreach_set("co", (_coords(block, n) + shift).astype(np.float32).ravel())
		if keys:
			head2.data.vertices.foreach_set("co", _coords(keys.key_blocks[0].data, n).astype(np.float32).ravel())

	_cut(body2, z, False, centre, 0.2, [neck_bone.name, head_bone.name] + [b.name for b in head_bone.children_recursive])
	_cut(head2, z, True, centre, 0.2)
	# the head follows the body's neck and head bones
	head2.vertex_groups.clear()
	neck_g = head2.vertex_groups.new(name=neck_bone.name)
	head_g = head2.vertex_groups.new(name=head_bone.name)
	world = _world(head2, _coords(head2.data.vertices, len(head2.data.vertices)))
	for i, p in enumerate(world):
		t = float(np.clip((p[2] - z) / max(want_head[2] + 0.02 - z, 1e-6), 0.0, 1.0))
		neck_g.add([i], 1.0 - t, "REPLACE")
		head_g.add([i], t, "REPLACE")
	head2.parent = rig2
	head2.matrix_parent_inverse = rig2.matrix_world.inverted()
	head2.modifiers.clear()
	head2.modifiers.new("Armature", "ARMATURE").object = rig2
	rig2[OWN], body2[OWN], head2[OWN] = "rig", "body", "head"
	# the eyes, lashes and brows ride on the head bone, as copies too
	parts = _face_parts(head, but=(head2,))
	for ob in parts:
		c = ob.copy()
		c.data = ob.data.copy()
		_no_turn(c)
		context.scene.collection.objects.link(c)
		c.name = f"{ob.name}_character"
		c[OWN] = "part"
		_ride(c, rig2, head_bone.name)
		keys = c.data.shape_keys
		for fc in (keys.animation_data.drivers if keys and keys.animation_data else ()):
			for v in fc.driver.variables:                # they follow the head on this body, not the hidden one
				for t in v.targets:
					if t.id is head.data.shape_keys:
						t.id = head2.data.shape_keys
	for ob in (rig, body, head, *parts):
		ob[HID] = True
		ob.hide_set(True)
		ob.hide_render = True
	return head2, body2, rig2
