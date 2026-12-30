# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""ARKit blendshapes for the head (P1-13): create, update, delete, reset, example keyframes, Live Link Face CSV,
clear animation.

The default heads carry the 52 ARKit shapes (MakeHuman Faceunits 01, CC0), each a shape key relative to the Basis.
Create and Update (re)write those keys from the head's file in faceoff/models, so a head that lost them gets them
back. A mesh that is not a default head gets the shapes carried over from a default head fitted to it
(shape_transfer.py); only when that fails does Create say they can't be created. Key names are exactly ARKit's (case matters in game engines and in CSV columns).

Animation is written with keyframe_insert, which works with Blender 4.x actions and Blender 5's slotted actions.
"""
import csv
import os

import bpy
import numpy as np

from . import engine as E
from . import shape_keys as SK
from .metrics import ARKIT_52

EXAMPLE_ACTION = "ExampleAnimAction"
NEUTRAL_LIMIT = 1e-4


class BlendshapeError(RuntimeError):
	pass


def _keys(head):
	return head.data.shape_keys


def present(head):
	"""The ARKit names this head has as shape keys."""
	k = _keys(head)
	return [n for n in ARKIT_52 if k is not None and n in k.key_blocks]


def fingerprint(head):
	"""Vertex count and a coarse position hash of the Basis: the shapes only fit a mesh with this topology."""
	return len(head.data.vertices)


def non_neutral(head):
	"""ARKit shapes that are not at zero."""
	k = _keys(head)
	return [n for n in present(head) if abs(k.key_blocks[n].value) > NEUTRAL_LIMIT]


def reset_values(head):
	"""Every ARKit shape to 0, so the model shows its neutral face."""
	k = _keys(head)
	for n in present(head):
		k.key_blocks[n].value = 0.0
	return len(present(head))


# vertices, edges, polygons and face corners of the default heads (tests/test_arkit_update.py holds them against the files)
DEFAULT_TOPOLOGY = {"male": (3384, 6677, 3289, 13156), "female": (3443, 6794, 3347, 13388)}


def library_kind(head):
	"""Which default head's shapes fit this mesh: the one it was made from, or for a mesh that is not marked (a
	copy, a head brought in from another file) the default head with exactly its numbers of vertices, edges,
	polygons and face corners. None when there is none."""
	kind = head.get("faceoff_default_head") or head.get("facefit_default_head")
	if kind:
		return kind
	me = head.data
	counts = (len(me.vertices), len(me.edges), len(me.polygons), len(me.loops))
	for kind, c in DEFAULT_TOPOLOGY.items():
		if c == counts:
			return kind
	return None


def _same_faces(a, b):
	"""Whether two meshes have the same faces over the same vertex numbers (the same topology, vertex for vertex)."""
	if len(a.loops) != len(b.loops) or len(a.polygons) != len(b.polygons):
		return False
	out = []
	for me in (a, b):
		v = np.empty(len(me.loops), np.int64)
		me.loops.foreach_get("vertex_index", v)
		st = np.empty(len(me.polygons), np.int64)
		me.polygons.foreach_get("loop_start", st)
		out.append((v, st))
	return bool(np.array_equal(out[0][0], out[1][0]) and np.array_equal(out[0][1], out[1][1]))


def _library_deltas(kind, n_verts, like=None):
	"""{name: (n, 3) offsets from the Basis} read from the default head file, then the file's data is dropped.
	like: a mesh that must have the default head's faces vertex for vertex (a head that is not marked as one)."""
	path = os.path.join(os.path.dirname(os.path.abspath(E.__file__)), "models", f"default_head_{kind}.blend")
	if not os.path.exists(path):
		raise BlendshapeError(f"the default head file is missing: {path}")
	before = set(bpy.data.objects)
	before_c = set(bpy.data.collections)
	with bpy.data.libraries.load(path, link=False) as (src, dst):
		dst.collections = ["Face-Off Head"]
	coll = dst.collections[0]
	try:
		src_head = next(o for o in coll.all_objects if o.name.startswith("FaceOff_Head")
		                and not o.name.startswith(("FaceOff_Head_Eyes", "FaceOff_Head_Brows")))
		me = src_head.data
		if len(me.vertices) != n_verts:
			raise BlendshapeError(f"the head has {n_verts} vertices but the default {kind} head has {len(me.vertices)}")
		if like is not None and not _same_faces(me, like):
			raise BlendshapeError(f"This mesh has as many vertices and faces as the default {kind} head, but they are "
			                      "joined up differently, so its shapes would not fit.")
		kb = me.shape_keys.key_blocks
		base = np.empty(n_verts * 3)
		kb[0].data.foreach_get("co", base)
		out = {}
		for n in ARKIT_52:
			if n in kb:
				a = np.empty(n_verts * 3)
				kb[n].data.foreach_get("co", a)
				out[n] = (a - base).reshape(-1, 3)
		return out
	finally:
		objs = [o for o in bpy.data.objects if o not in before]
		meshes = [o.data for o in objs if o.type == "MESH"]
		for o in objs:
			bpy.data.objects.remove(o, do_unlink=True)
		for m in meshes:
			if m.users == 0:
				bpy.data.meshes.remove(m)
		for c in [c for c in bpy.data.collections if c not in before_c]:
			bpy.data.collections.remove(c)


def can_create(head):
	"""(ok, why not)."""
	if head is None or head.type != "MESH":
		return False, "There is no head mesh."
	if library_kind(head) is None and head.get(TRANSFER_FAILED):
		return False, str(head[TRANSFER_FAILED])         # carrying them over was tried and failed (shape_transfer.py)
	return True, ""


TRANSFER_FAILED = "faceoff_arkit_failed"       # shape_transfer.FAILED: on a mesh, why its shapes could not be made


def create(head, update=False, session=None):
	"""Add the 52 ARKit shapes (or, with update=True, rewrite the ones that exist from the source and add the
	missing). Refused while the head shows a non-neutral expression. Returns how many shapes were written.
	A mesh that is not a default head gets them carried over from a default head fitted to it (shape_transfer.py;
	session: that mesh's session when it has one); when that fails the error says "can't be created" and why."""
	if head is not None and head.type == "MESH" and library_kind(head) is None:
		from . import shape_transfer
		return shape_transfer.create(head, session=session, update=update)
	ok, why = can_create(head)
	if not ok:
		raise BlendshapeError(why)
	bad = non_neutral(head)
	if bad:
		raise BlendshapeError("The head shows an expression (" + ", ".join(bad[:3]) + (", ..." if len(bad) > 3 else "")
		                      + "). Set the neutral expression first.")
	n_verts = len(head.data.vertices)
	marked = head.get("faceoff_default_head") or head.get("facefit_default_head")
	deltas = _library_deltas(library_kind(head), n_verts, like=None if marked else head.data)
	if not head.data.shape_keys:
		head.shape_key_add(name="Basis", from_mix=False)
	k = head.data.shape_keys
	ref = k.reference_key
	base = np.empty(n_verts * 3)
	ref.data.foreach_get("co", base)
	n = 0
	for name, d in deltas.items():
		kb = k.key_blocks.get(name)
		if kb is None:
			kb = head.shape_key_add(name=name, from_mix=False)
		elif not update:
			continue
		kb.relative_key = ref
		kb.slider_min, kb.slider_max = 0.0, 1.0
		kb.data.foreach_set("co", (base + d.ravel()))
		kb.value = 0.0
		n += 1
	head.data.update()
	E.EY.keys_rewritten(head)      # P9-01: the eyes' own corrections are made again for the rewritten shapes
	return n


def update(head, session=None):
	return create(head, update=True, session=session)


def delete(head):
	"""Remove every ARKit shape and unlink the animation."""
	k = _keys(head)
	if k is None:
		return 0
	clear_animation(head)
	n = 0
	for name in present(head):
		SK.remove_key(head, k.key_blocks[name])       # a driven one (eye look) loses its driver first
		k = _keys(head)
		if k is None:
			break
		n += 1
	return n


def clear_animation(head):
	"""Unlink the action from the shape keys (the action stays until the file closes, as in FaceBuilder)."""
	k = _keys(head)
	if k is not None and k.animation_data is not None:
		k.animation_data.action = None
		return True
	return False


def _new_action(head, name):
	k = _keys(head)
	ad = k.animation_data or k.animation_data_create()
	act = bpy.data.actions.new(name)
	ad.action = act
	return act


def _frames(head):
	"""frame numbers of every keyframe of the ARKit shapes."""
	k = _keys(head)
	out = set()
	if k is None or k.animation_data is None or k.animation_data.action is None:
		return out
	act = k.animation_data.action
	for fc in _fcurves(act, k):
		for p in fc.keyframe_points:
			out.add(int(round(p.co[0])))
	return out


def _fcurves(act, owner=None):
	if hasattr(act, "fcurves"):
		return list(act.fcurves)
	out = []
	for layer in act.layers:
		for strip in layer.strips:
			for cb in strip.channelbags:
				out.extend(cb.fcurves)
	return out


def animated_shapes(head):
	"""Names of ARKit shapes that have keyframes."""
	k = _keys(head)
	if k is None or k.animation_data is None or k.animation_data.action is None:
		return []
	names = set()
	for fc in _fcurves(k.animation_data.action, k):
		if fc.data_path.startswith('key_blocks["') and fc.data_path.endswith('"].value'):
			names.add(fc.data_path[len('key_blocks["'):-len('"].value')])
	return [n for n in ARKIT_52 if n in names]


def example_keyframes(head, start=1, step=4):
	"""Each shape 0 > 1 > 0 over 2 x step frames, one shape after another (the next starts when the last ends), so
	a render of the timeline shows every shape on its own. Returns the number of shapes."""
	names = present(head)
	if not names:
		raise BlendshapeError("The head has no ARKit shapes. Create them first.")
	_new_action(head, EXAMPLE_ACTION)
	k = _keys(head)
	t = start
	for name in names:
		kb = k.key_blocks[name]
		for f, v in ((t, 0.0), (t + step, 1.0), (t + 2 * step, 0.0)):
			kb.value = v
			kb.keyframe_insert("value", frame=f)
		t += 2 * step
	scene = bpy.context.scene
	scene.frame_start = min(scene.frame_start, start)
	scene.frame_end = max(scene.frame_end, t)
	return len(names)


def _canon(name):
	return "".join(ch for ch in name.lower() if ch.isalnum())


_LOOKUP = {_canon(n): n for n in ARKIT_52}


def read_csv(path):
	"""A Live Link Face CSV as (rows, columns): columns maps a CSV column index to an ARKit name; rows is a list of
	float lists (one per frame, column order as in the file). Columns that are not blendshapes (the timecode, the
	blendshape count, head and eye rotation) are returned in `ignored`. The first line is the header."""
	with open(path, newline="", encoding="utf-8-sig") as f:
		rd = csv.reader(f)
		try:
			header = next(rd)
		except StopIteration:
			raise BlendshapeError("The CSV file is empty.") from None
		cols, ignored = {}, []
		for i, h in enumerate(header):
			name = _LOOKUP.get(_canon(h.strip()))
			if name:
				cols[i] = name
			else:
				ignored.append(h.strip())
		if not cols:
			raise BlendshapeError("The CSV has no ARKit blendshape columns (expected Live Link Face's layout).")
		rows = []
		for r in rd:
			if not r or all(not c.strip() for c in r):
				continue
			row = {}
			for i, name in cols.items():
				try:
					row[name] = float(r[i])
				except (ValueError, IndexError):
					row[name] = 0.0
			rows.append(row)
	if not rows:
		raise BlendshapeError("The CSV has a header but no frames.")
	return rows, ignored


def load_csv(head, path, start=None, scene=None, **options):
	"""Key a Live Link Face CSV (or another animation file: see anim_io.py) on the head. P4-05 moved the work to
	anim_apply.load_file; this keeps the name and the report P1-13 gave. Options: head_rotation, eye_rotation,
	start_at_current."""
	from . import anim_apply
	return anim_apply.load_file(head, path, start=start, scene=scene, **options)
