# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The face skeleton on a fitted head (P8-02), inside Blender. Design: docs/face_skeleton.md.

    build_rig(session, tier)    add the bones of the standard (faceoff/data/face_skeleton.json), bind, drive
    update_rig(session)         bones back to where the fitted head is (engine.apply calls it through after_apply)
    remove_rig(session)         take armature, modifiers, vertex groups and drivers off again

Bone ends are the stored rest points of the default heads (data/face_rig/<kind>.npz) moved by the fit's own
deformation; the eye bones sit at the eyeball centres of Phase 9. Any other head gets points and weights from the
male default head laid on it. Everything the rig remembers is on the armature object, so Blender's undo holds it
and the session format does not change.
"""
import json
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import engine as E
from . import eyes as EY
from . import rig_standard as RS

NAME = "FaceOff_Rig"
MARK = "faceoff_rig"                 # on the armature object: the name of its head
TIER = "faceoff_rig_tier"
MODE = "faceoff_drive_mode"          # "shapes" (default) or "bones"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "face_rig")
_cache = {}


def stored(kind):
	"""{"bones", "weights", "points": {rule: xyz}, "rest"} of one default head."""
	if kind not in _cache:
		d = np.load(os.path.join(DATA, kind + ".npz"))
		_cache[kind] = {"bones": [str(b) for b in d["bones"]], "weights": d["weights"], "rest": d["rest"].astype(float),
		                "points": dict(zip([str(r) for r in d["rules"]], d["points"]))}
	return _cache[kind]


def find(session):
	"""The armature that carries this head's face bones, or None."""
	for ob in bpy.data.objects:
		if ob.type == "ARMATURE" and ob.get(MARK) == session["head"]:
			return ob
	return None


def _head_data(head):
	"""(rest points {rule: xyz}, weights (n, bones), bone names) in this head's own rest frame."""
	X = E.rest_coords(head)
	kind = head.get("faceoff_default_head")
	if kind in ("male", "female") and len(stored(kind)["weights"]) == len(X):
		d = stored(kind)
		shift = np.median(X - d["rest"], axis=0)
		return {r: p + shift for r, p in d["points"].items()}, d["weights"].astype(float), d["bones"]
	# another mesh: the male default head laid on it (the same alignment the hair uses)
	from mathutils.kdtree import KDTree
	from . import hair_fit
	d = stored("male")
	s, R, t, rms = hair_fit.align(d["rest"], X)
	src = s * d["rest"] @ R.T + t
	kd = KDTree(len(src))
	for i, p in enumerate(src.tolist()):
		kd.insert(p, i)
	kd.balance()
	names = d["bones"]
	W = np.zeros((len(X), len(names)))
	head_col = names.index("head")
	for i, p in enumerate(X.tolist()):
		near = kd.find_n(p, 4)
		inv = np.array([1.0 / max(n[2], 1e-5) for n in near])
		W[i] = (inv[:, None] * d["weights"][[n[1] for n in near]]).sum(0) / inv.sum()
		if near[0][2] > 0.012 * s:          # nothing of the template is near: it moves with the head, not the jaw
			keep = W[i, names.index("neck_01")]
			W[i] = 0.0
			W[i, head_col], W[i, names.index("neck_01")] = 1.0 - keep, keep
	return {r: s * R @ p + t for r, p in d["points"].items()}, W, names


def template_weights(head):
	_, W, names = _head_data(head)
	return W, names


def _fitted(session, P):
	"""Rest points moved as the head is: the starting shape of the surface near them, then the fit's offsets."""
	head = E.head_object(session)
	X0 = E.rest_coords(head)
	start = E.FX.rest(session, X0.copy()) - X0
	Q = P.copy()
	if np.abs(start).max() > 1e-9:
		for i, p in enumerate(P):
			d = np.linalg.norm(X0 - p, axis=1)
			near = np.argsort(d)[:24]
			w = 1.0 / np.maximum(d[near], 1e-4) ** 2
			Q[i] += (w[:, None] * start[near]).sum(0) / w.sum()
	return E.displace_points(session, P, Q)


def bone_points(session, tier):
	"""{bone: (head, tail)} in the solver's frame for the head as fitted now."""
	head = E.head_object(session)
	points, _, _ = _head_data(head)
	rules = sorted(points)
	moved = dict(zip(rules, _fitted(session, np.array([points[r] for r in rules]))))
	seat = (session.get("eyes") or {}).get("seat") or {}
	template_eyes = {}
	from . import rig_character
	own_eyes = rig_character.eye_centres(session) or {}
	for side, sign in (("L", 1.0), ("R", -1.0)):
		ball = EY.find(session, "ball_" + side)
		if side in seat:
			template_eyes[side] = np.array(seat[side]["centre"], float)
		elif ball is not None:                     # a head not fitted yet: where the eyeball stands
			bpy.context.view_layer.update()
			template_eyes[side] = E.to_canon(session, np.array(ball.matrix_world.translation))
		elif side in own_eyes:                     # an older pair in one mesh: a sphere through this side's half
			template_eyes[side] = own_eyes[side]
		else:        # no eyes at all: half way between the lid joints, a radius behind them
			s = side.lower()
			mid = 0.5 * (moved[f"mpfb_joint:joint-{s}-upperlid"] + moved[f"mpfb_joint:joint-{s}-lowerlid"])
			template_eyes[side] = mid + np.array([0.0, 0.012, 0.0])
	out = {}
	for b in RS.bones_for_tier(tier):
		ends = []
		for end in ("head", "tail"):
			rule = b[end + "_rule"]
			if rule.startswith("eye_centre:"):
				ends.append(template_eyes[rule[-1]].copy())
			elif rule.startswith("offset:"):
				ends.append(ends[0] + np.array([float(v) for v in rule[7:].split(",")]))
			else:
				ends.append(moved[rule].copy())
		if b["mirror_of"] is None:                   # a central bone stays on the middle plane
			ends[0][0] = ends[1][0] = 0.0
		out[b["name"]] = (ends[0], ends[1])
	for name, (h, t) in list(out.items()):          # lid tails: left and right reach alike from their own eye centre
		if name.startswith("eyelid_") and name.endswith("_l"):
			other = name[:-1] + "r"
			h2, t2 = out[other]
			a, b2 = t - h, t2 - h2
			m = np.array([(a[0] - b2[0]) / 2, (a[1] + b2[1]) / 2, (a[2] + b2[2]) / 2])
			out[name], out[other] = (h, h + m), (h2, h2 + m * np.array([-1.0, 1.0, 1.0]))
	return out


@E.contextmanager
def _editing(arm):
	"""Edit mode on the armature, with the active object and its mode put back afterwards."""
	vl = bpy.context.view_layer
	before = vl.objects.active
	mode = before.mode if before is not None else "OBJECT"
	if before is not None and mode != "OBJECT":
		bpy.ops.object.mode_set(mode="OBJECT")
	hidden = (arm.hide_viewport, arm.hide_get())
	arm.hide_viewport = False
	arm.hide_set(False)
	vl.objects.active = arm
	bpy.ops.object.mode_set(mode="EDIT")
	try:
		yield arm.data.edit_bones
	finally:
		bpy.ops.object.mode_set(mode="OBJECT")
		arm.hide_viewport = hidden[0]
		arm.hide_set(hidden[1])
		vl.objects.active = before
		if before is not None and mode != "OBJECT":
			bpy.ops.object.mode_set(mode=mode)


def _place(session, arm, tier, own):
	"""Set bone ends and rolls. own = the armature is Face-Off's (neck_01 and head are placed too)."""
	points = bone_points(session, tier)
	head = E.head_object(session)
	if own:
		EY._match_scale(arm, head)
	bpy.context.view_layer.update()
	# solver frame -> scene -> armature space
	k, pivot = EY._scale_of(head)
	off = E.home_offset(head)
	Mi = np.array(arm.matrix_basis.inverted() if own else arm.matrix_world.inverted())

	def local(p):
		w = pivot + k * (p - pivot) + off
		return Vector((Mi[:3, :3] @ w + Mi[:3, 3]).tolist())

	left = Vector((Mi[:3, :3] @ np.array([1.0, 0.0, 0.0])).tolist()).normalized()
	std = RS.bones_for_tier(tier)
	added = str(arm.get("faceoff_rig_added", "")).split(",")
	with _editing(arm) as bones:
		for b in std:
			if b["name"] not in added:
				continue
			eb = bones.get(b["name"]) or bones.new(b["name"])
			h, t = points[b["name"]]
			eb.head, eb.tail = local(h), local(t)
			eb.use_connect = False
			eb.use_deform = b["deform"]
			if b["parent"] is not None:
				eb.parent = bones.get(b["parent"])
			eb.align_roll(left.cross((eb.tail - eb.head).normalized()))


def leave_edit_mode():
	"""Object mode, when a mesh is being edited: Blender writes no weights and keeps no shape written into a mesh in
	Edit mode, which left the bones half bound."""
	ob = bpy.context.view_layer.objects.active
	if ob is not None and ob.type == "MESH" and ob.mode == "EDIT":
		bpy.ops.object.mode_set(mode="OBJECT")


def build_rig(session, tier="basic", mode="shapes"):
	"""Add (or rebuild) the face bones. Returns a report dict."""
	from . import face_drive, weights
	leave_edit_mode()
	head = E.head_object(session)
	remove_rig(session)
	arm = None
	m = next((m for m in head.modifiers if m.type == "ARMATURE" and m.object), None)
	if m is not None and "head" in m.object.data.bones:
		arm, own = m.object, False                        # a character with its own skeleton: add under its head bone
	else:
		own = True
		data = bpy.data.armatures.new(NAME)
		data.display_type = "STICK"
		arm = bpy.data.objects.new(NAME, data)
		arm.show_in_front = True
		EY._adopt(session, arm, "rig", head)
		arm.hide_viewport = arm.hide_render = False
		arm.visible_shadow = False
	arm[MARK], arm[TIER], arm[MODE] = head.name, tier, "shapes"
	arm["faceoff_rig_own"] = own
	std = [b["name"] for b in RS.bones_for_tier(tier)]
	arm["faceoff_rig_added"] = ",".join(std if own else [n for n in std if n not in arm.data.bones])
	_place(session, arm, tier, own)
	if not own:
		from . import rig_character
		bpy.context.view_layer.update()
		jaw = rig_character.measure_jaw(session, arm) if "jaw" in str(arm["faceoff_rig_added"]).split(",") else None
		if jaw is not None:
			arm[rig_character.JAW_MAP] = json.dumps(jaw)
		eyes = rig_character.measure_eyes(session)
		if eyes is not None:
			arm[rig_character.EYE_MAP] = json.dumps(eyes)
	turn = head.constraints.get(E.TURN_CONSTRAINT)
	if own and turn is not None and arm.constraints.get(E.TURN_CONSTRAINT) is None:
		c = arm.constraints.new("CHILD_OF")               # the head already turns on a pivot: so does the skeleton
		c.name, c.target, c.inverse_matrix = E.TURN_CONSTRAINT, turn.target, turn.inverse_matrix.copy()
	report = weights.bind_all(session, "shapes")
	face_drive.add_drivers(session)
	_move_look(session)
	if mode != "shapes":
		face_drive.set_mode(session, mode)
	report.update({"tier": tier, "mode": arm[MODE], "bones": [b["name"] for b in RS.bones_for_tier(tier)]})
	return report


def _move_look(session):
	"""The eyes' look constraints and drivers go to the eye bones (or back to the eyeballs): eye_look.apply
	works on whichever exists."""
	from . import eye_look
	if (session.get("eyes") or {}).get("model") == "ball":
		eye_look.apply(session)


def update_rig(session):
	"""Bones back onto the fitted head. Returns False when there is no rig."""
	arm = find(session)
	if arm is None:
		return False
	own = bool(arm.get("faceoff_rig_own", True))
	_place(session, arm, arm[TIER], own)
	if not own:                                      # the teeth may have been refitted: measure the jaw again
		from . import face_drive, rig_character
		if rig_character.JAW_MAP in arm:
			bpy.context.view_layer.update()
			arm[rig_character.JAW_MAP] = json.dumps(rig_character.measure_jaw(session, arm))
			face_drive.add_drivers(session)
	return True


def before_apply(session):
	"""engine.apply writes shapes anew: the corrective shapes of "jaw and lids by bone" go back to the originals."""
	if find(session) is not None:
		from . import face_drive
		face_drive.restore_originals(session)


def after_apply(session):
	arm = find(session)
	if arm is None:
		return
	from . import face_drive, weights
	update_rig(session)
	weights.bind_all(session, arm[MODE])            # new eye parts or hair are bound too
	if arm[MODE] == "bones":
		face_drive.make_correctives(session)


def bind_new(session):
	"""Bind meshes that appeared after the bones were added (hair)."""
	arm = find(session)
	if arm is not None:
		from . import weights
		weights.bind_all(session, arm[MODE])


def remove_rig(session):
	"""No armature of ours, no armature modifier, no vertex group and no driver left."""
	arm = find(session)
	if arm is None:
		return False
	from . import eye_look, face_drive, weights
	leave_edit_mode()
	face_drive.restore_originals(session)
	face_drive.remove_drivers(session)
	if (session.get("eyes") or {}).get("model") == "ball":
		eye_look.remove_look(session)
	weights.unbind_all(session, arm)
	from . import rig_character
	rig_character.restore(session)
	if arm.get("faceoff_rig_own", True):
		EY.remove_object(session, arm)
	else:
		added = str(arm.get("faceoff_rig_added", "")).split(",")
		with _editing(arm) as bones:
			for name in added:
				if name in bones:
					bones.remove(bones[name])
		for p in (MARK, TIER, MODE, "faceoff_rig_own", "faceoff_rig_added", rig_character.JAW_MAP, rig_character.EYE_MAP):
			if p in arm:
				del arm[p]
	_move_look(session)
	return True
