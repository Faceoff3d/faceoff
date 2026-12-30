# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Skin weights for the face bones (P8-03). At most four bones a vertex, adding up to 1.

    bind_all(session, mode)   the head skin from the template weights; eyeballs 100 % on their eye bone; every
                              other part of the head 100 % on `head`
    mode "shapes"             the skin hangs on head and neck_01 only (the ARKit shapes move jaw and lids)
    mode "bones"              the skin takes every bone of the tier
    symmetry_report(head, W, names)
                              left against right: each vertex's weights against its mirror vertex's, with _l and _r
                              bones swapped (vertices with no mirror within 0.1 mm are counted, not compared)
    weights_of(ob, names)     the weights as bound now, read back from the vertex groups
"""
import bpy
import numpy as np

from . import engine as E
from . import eyes as EY
from . import rig as R
from . import rig_standard as RS

MODIFIER = "FaceOff Face Bones"
BOUND = "faceoff_rig_bound"            # on a mesh: its bone weights are Face-Off's to change and remove
ALL = tuple(b["name"] for b in RS.load_standard()["bones"])


def bound_objects(session):
	"""Every mesh of this head that the skeleton moves: head, followers, hair."""
	names = [session["head"]] + list(session.get("followers") or [])
	names += [r.get("object") for r in (session.get("hair") or {}).values()]
	out = []
	for n in names:
		ob = bpy.data.objects.get(n) if n else None
		if ob is not None and ob.type == "MESH" and ob not in out:
			out.append(ob)
	return out


def skin_weights(head, tier, mode):
	"""(weights (n, k), bone names) as the head is bound: out-of-use bones merged into `head`, four a vertex."""
	W, names = R.template_weights(head)
	W = W.copy()
	use = [b["name"] for b in RS.bones_for_tier(tier)]
	if mode == "shapes":
		use = [n for n in use if n in ("head", "neck_01")]
	else:
		use = [n for n in use if not n.startswith("eye_")]
	h = names.index("head")
	for i, n in enumerate(names):
		if n not in use and i != h:
			W[:, h] += W[:, i]
			W[:, i] = 0.0
	if W.shape[1] > 4:
		drop = np.argsort(W, axis=1)[:, :-4]
		np.put_along_axis(W, drop, 0.0, axis=1)
	W[W < 0.001] = 0.0
	W /= W.sum(1, keepdims=True)
	return W, names


def _clear_groups(ob):
	for g in [g for g in ob.vertex_groups if g.name in ALL]:
		ob.vertex_groups.remove(g)


def _write(ob, W, names):
	_clear_groups(ob)
	for j, name in enumerate(names):
		ids = np.where(W[:, j] > 0)[0]
		if not len(ids):
			continue
		g = ob.vertex_groups.new(name=name)
		for i in ids.tolist():
			g.add([i], float(W[i, j]), "REPLACE")


def _rigid(ob, bone):
	_clear_groups(ob)
	ob.vertex_groups.new(name=bone).add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")


def _modifier(ob, arm):
	m = ob.modifiers.get(MODIFIER)
	if m is None:
		if any(x.type == "ARMATURE" and x.object == arm for x in ob.modifiers):
			return                                   # the character's own armature modifier already does it
		m = ob.modifiers.new(MODIFIER, "ARMATURE")
		ob.modifiers.move(len(ob.modifiers) - 1, 0)   # before masks and subdivision
	m.object = arm


_pairs = {}


def mirror_pairs(X, tol=1e-4):
	"""For each vertex the index of its mirror across x = 0 (or -1 when none lies within tol)."""
	from mathutils.kdtree import KDTree
	kd = KDTree(len(X))
	for i, p in enumerate(X.tolist()):
		kd.insert(p, i)
	kd.balance()
	out = np.full(len(X), -1)
	for i, p in enumerate((X * np.array([-1.0, 1.0, 1.0])).tolist()):
		_co, j, d = kd.find(p)
		if j is not None and d <= tol:
			out[i] = j
	return out


def symmetry_report(head, W, names):
	"""{"pairs", "unpaired", "max_diff", "symmetric"}: the largest difference between a vertex's weights and its
	mirror vertex's (bones _l and _r swapped). symmetric: every pair within 0.02."""
	X = E.rest_coords(head)
	key = (head.name, len(X), round(float(np.abs(X).sum()), 6))
	if key not in _pairs:
		_pairs.clear()
		_pairs[key] = mirror_pairs(X)
	pair = _pairs[key]
	swap = [names.index(n[:-1] + ("r" if n.endswith("_l") else "l")) if n.endswith(("_l", "_r")) else i
	        for i, n in enumerate(names)]
	ok = pair >= 0
	diff = np.abs(W[ok] - W[pair[ok]][:, swap]).max(1) if ok.any() else np.zeros(0)
	worst = float(diff.max()) if len(diff) else 0.0
	return {"pairs": int(ok.sum()), "unpaired": int((~ok).sum()), "max_diff": round(worst, 4),
	        "symmetric": worst <= 0.02}


def weights_of(ob, names):
	"""(n, len(names)) weights of the mesh's vertex groups of these bone names."""
	W = np.zeros((len(ob.data.vertices), len(names)))
	col = {g.index: names.index(g.name) for g in ob.vertex_groups if g.name in names}
	for v in ob.data.vertices:
		for g in v.groups:
			if g.group in col:
				W[v.index, col[g.group]] = g.weight
	return W


def bind_all(session, mode="shapes"):
	"""Returns {"vertices", "max_per_vertex", "objects", "symmetry"}."""
	R.leave_edit_mode()
	arm = R.find(session)
	head = E.head_object(session)
	own = bool(arm.get("faceoff_rig_own", True))
	W, names = skin_weights(head, arm[R.TIER], mode)
	done = []
	for ob in bound_objects(session):
		role = str(ob.get(EY.PROP, ""))
		if not own and BOUND not in ob and any(m.type == "ARMATURE" and m.object == arm for m in ob.modifiers):
			continue                                 # already skinned by the character: its weights are left alone
		ob[BOUND] = True
		if ob == head:
			_write(ob, W, names)
		elif role.startswith("ball_"):
			_rigid(ob, "eye_" + role[-1].lower())
		else:
			_rigid(ob, "head")
		_modifier(ob, arm)
		done.append(ob.name)
	if not own:                                  # the character's own eyes, teeth and tongue go to the new bones
		from . import rig_character
		done += rig_character.bind(session, arm)
	sym = symmetry_report(head, W, names) if own else None
	return {"vertices": int(len(W)), "max_per_vertex": int((W > 0).sum(1).max()), "objects": done, "symmetry": sym}


def report_line(rep):
	"""'Weights: 3,384 vertices, max 4 per vertex, symmetric' for the panel."""
	line = f"Weights: {rep['vertices']:,} vertices, max {rep['max_per_vertex']} per vertex"
	sym = rep.get("symmetry")
	if sym is not None:
		line += ", symmetric" if sym["symmetric"] else f", left and right differ up to {sym['max_diff']:.2f}"
	return line


def unbind_all(session, arm):
	for ob in bound_objects(session):
		if BOUND not in ob:
			continue
		del ob[BOUND]
		m = ob.modifiers.get(MODIFIER)
		if m is not None:
			ob.modifiers.remove(m)
		_clear_groups(ob)
