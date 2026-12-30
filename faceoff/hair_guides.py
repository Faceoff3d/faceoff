# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
""""Use my guides" (P7-07): make a hair style from curves the user sculpted on the head in Blender.

Runs inside Blender; the panel (ui_hair.py) and `cli.py hair --make guides` (hair_headless.py) both call
make_from_object. The guides are hair curves (Add > Curve > Empty Hair on the head, then Sculpt Mode's hair brushes) or
an ordinary curve object drawn by hand. Each strand is read as the viewport shows it (modifiers included), carried from
the head it was drawn on to the male default head, on which every library style is stored (a strand keeps its place over
the skin), and handed to hair_grow.from_guides, which lays cards along the guides, fills the scalp between them and puts
an under-layer below. The result is a user style like any other: it goes on the head, follows the fit and takes a colour.
The guides themselves are left as they are and are hidden, so the new hair can be seen.

    find(session, name=None)          the guides object to use
    strands_world(ob)                 its strands in world space
    to_library_space(head, strands)   the strands on the male default head
    make_from_object(session, ob, name, spec) -> (style id, what was read)
"""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import interpolate_bezier

from . import engine as E
from . import hair as H
from . import hair_fit as HF
from . import hair_library as L
from . import hair_make as HMK

TYPES = ("CURVES", "CURVE")
ON_HEAD_M = 0.03          # a strand starts on the head when one of its ends is this near the skin
SHORTEST_M = 0.004        # shorter strands are left out
BEZIER_STEPS = 8
HOW = "select the head, Add > Curve > Empty Hair, then comb and add strands in Sculpt Mode"


def candidates(session):
	"""The curve objects of the scene, those that belong to the head first: ([on the head], [others])."""
	head = bpy.data.objects.get((session or {}).get("head", ""))
	on, others = [], []
	for ob in bpy.context.scene.objects:
		if ob.type not in TYPES:
			continue
		mine = head is not None and (ob.parent == head or getattr(ob.data, "surface", None) == head)
		(on if mine else others).append(ob)
	return on, others


def find(session, name=None):
	"""The guides object: the one named, else the active object when it is a curve, else the only one on the head, else
	the only one in the scene. HairError says what to do when there is none or more than one."""
	if name:
		ob = bpy.data.objects.get(name)
		if ob is None or ob.type not in TYPES:
			raise H.HairError(f"There are no curves called {name}.")
		return ob
	active = getattr(bpy.context.view_layer.objects, "active", None)
	if active is not None and active.type in TYPES:
		return active
	for group in candidates(session):
		if len(group) == 1:
			return group[0]
		if group:
			raise H.HairError("There is more than one curve object (" + ", ".join(o.name for o in group)
			                  + "): click the one with your guides first.")
	raise H.HairError(f"There are no guides yet: {HOW}.")


def _curve_strands(data):
	"""The splines of an ordinary curve object, as lists of points in the object's own space."""
	out = []
	for sp in data.splines:
		if sp.type == "BEZIER":
			pts = list(sp.bezier_points)
			if len(pts) < 2:
				continue
			line = []
			for a, b in zip(pts, pts[1:]):
				seg = interpolate_bezier(a.co, a.handle_right, b.handle_left, b.co, BEZIER_STEPS + 1)
				line += [tuple(v) for v in seg[(1 if line else 0):]]
		else:
			line = [tuple(p.co[:3]) for p in sp.points]
		if len(line) >= 2:
			out.append(np.array(line, float))
	return out


def _hair_strands(data):
	"""The curves of a hair curves datablock, as point arrays in the object's own space."""
	n = len(data.points)
	if not n:
		return []
	co = np.empty(n * 3, np.float32)
	data.attributes["position"].data.foreach_get("vector", co)
	co = co.reshape(n, 3).astype(float)
	out = []
	for c in data.curves:
		a, k = c.first_point_index, c.points_length
		if k >= 2:
			out.append(co[a:a + k])
	return out


def strands_world(ob):
	"""Every strand of the guides object in world space, as the viewport shows it (with its modifiers)."""
	if ob.mode != "OBJECT":
		raise H.HairError("Leave Sculpt or Edit Mode first (Tab), then use the guides.")
	if ob.type == "CURVES":
		ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
		local = _hair_strands(ev.data) or _hair_strands(ob.data)
		M = ev.matrix_world
	else:
		local = _curve_strands(ob.data)
		M = ob.matrix_world
	M = np.array(M)
	return [s @ M[:3, :3].T + M[:3, 3] for s in local]


def _posed(head):
	"""The head's vertex positions (solver frame) as it is shown now: at rest, plus the fitted shape by its value."""
	X = E.rest_coords(head)
	keys = head.data.shape_keys
	kb = keys.key_blocks.get(E.KEY) if keys else None
	if kb is not None and not kb.mute and kb.value:
		X = X + kb.value * (E.key_coords(head, E.KEY) - X)
	return X


def to_library_space(head, strands):
	"""World-space strands drawn on `head` as strands on the male default head (hair_library's space), root first. A
	strand with neither end on the head, or too short to show, is left out. Returns (strands, how many were left out)."""
	Mi = np.array(E.canon_world(head)) @ np.linalg.inv(np.array(head.matrix_world))
	local = [np.asarray(s, float) @ Mi[:3, :3].T + Mi[:3, 3] for s in strands]
	X = _posed(head)
	tris = HF.head_tris(head)
	surf = HF.Surface(X, tris, HF.head_open_edges(head))
	keep = []
	if local:
		ends = np.array([p for s in local for p in (s[0], s[-1])])
		dist = np.abs(surf.query(ends)[0]).reshape(-1, 2)
		for s, (d0, d1) in zip(local, dist):
			if min(d0, d1) > ON_HEAD_M or np.linalg.norm(np.diff(s, axis=0), axis=1).sum() < SHORTEST_M:
				continue
			keep.append(s if d0 <= d1 + 0.002 else s[::-1])          # the root is the end on the skin
	dropped = len(local) - len(keep)
	if not keep:
		return [], dropped
	P = np.concatenate(keep)
	m = HF._male()
	Q = np.zeros_like(P)
	done = np.zeros(len(P), bool)
	mh = HF.mh_of(head)
	if mh is not None:                     # a default or MakeHuman head: the same triangle on the male head
		b = HF.bind(P, X, tris)
		tri = m["vmap"][mh[b["tri"]]]
		done = (tri >= 0).all(1)
		if done.any():
			Q[done] = L.rebuild({"tri": tri[done], "bary": b["bary"][done], "offset": b["offset"][done]}, m["co"])
	if not done.all():                     # any other head: the male head laid on it, turned back
		sc, R, t = HF.align(m["co"], E.rest_coords(head))[:3]
		Q[~done] = (P[~done] - t) @ R / sc
	out, a = [], 0
	for s in keep:
		d = Q[a:a + len(s)] - s
		a += len(s)
		for _ in range(6):                 # neighbouring points may sit on different triangles: smooth the move, not the strand
			if len(d) > 2:
				d[1:-1] = 0.25 * d[:-2] + 0.5 * d[1:-1] + 0.25 * d[2:]
		out.append(s + d)
	return out, dropped


def make_from_object(session, ob, name, spec, folder=None, style_id=None):
	"""Make a user style from the guides object `ob` drawn on the session's head. spec: colour, seed, density, clump,
	fill, spread_mm (hair_grow.guide_rules). Returns (style id, {"guides": used, "left_out": n, "object": name}). The
	caller puts the style on the head (hair.add_style)."""
	head = bpy.data.objects.get(session.get("head", ""))
	if head is None:
		raise H.HairError("Add the head first.")
	raw = strands_world(ob)
	if not raw:
		raise H.HairError(f"{ob.name} has no strands yet: comb and add some in Sculpt Mode (the Add brush).")
	strands, left = to_library_space(head, raw)
	if not strands:
		raise H.HairError(f"No strand of {ob.name} starts on the head and is longer than {SHORTEST_M * 1000:.0f} mm.")
	sid = HMK.make_from_guides(strands, spec, name, style_id=style_id, folder=folder)
	return sid, {"guides": len(strands), "left_out": left, "object": ob.name}


def hide(ob):
	"""Put the guides out of sight (the eye in the outliner brings them back)."""
	ob.hide_render = True
	try:
		ob.hide_set(True)
	except RuntimeError:          # not in this view layer
		ob.hide_viewport = True
