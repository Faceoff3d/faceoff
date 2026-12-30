# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face bones on a character that has its own skeleton and skin (Phase 8), inside Blender.

The character's skin is left alone. Only the parts a new bone must carry change hands:
    its eye mesh       each side rigid on eye_l / eye_r; the mesh's own eyeLook shapes are muted
    teeth and tongue   each vertex goes to `jaw` by the share its jawOpen shape shows; each jaw* shape gets a
                       companion (face_drive.BONE_FIX) driven by its value that takes the bone's share out again,
                       so bone, shape and companion together give the old shape. The shapes themselves are not
                       changed, so writing them again (Update in the ARKit panel) cannot move the teeth twice
The jaw bone's travel is measured from the teeth's own shapes, so the teeth end up where they did before.
Everything changed is written down on the object and put back by restore().
"""
import json

import bpy
import numpy as np

from . import engine as E
from . import eyes as EY
from . import face_pose as P

SAVED = "faceoff_rig_saved"            # on a mesh: {"weights": {group: [[vertex, weight]]}, "new": [...], "muted": [...]}
EYE_MAP = "faceoff_eye_map"            # on the armature: how far its own eyeLook shapes turn the eyes (degrees)
JAW_MAP = "faceoff_jaw_map"            # on the armature: the jaw's travel measured on this character's teeth
ORIG = "faceoff_char_"                  # mesh attribute of the work-in-progress build: a jaw* shape as it was


def _co(block, n):
	co = np.empty(n * 3, np.float32)
	block.data.foreach_get("co", co)
	return co.reshape(n, 3).astype(float)


def shaped(ob):
	"""(world coordinates with the fit applied, world matrix) of a mesh at rest."""
	me = ob.data
	n = len(me.vertices)
	keys = me.shape_keys.key_blocks if me.shape_keys else None
	if keys:
		base = _co(keys[0], n)
		X = base.copy()
		kb = keys.get(E.KEY)
		if kb is not None:
			X += kb.value * (_co(kb, n) - base)
	else:
		X = np.array([v.co for v in me.vertices])
	M = E.world_matrix(ob)
	return X @ M[:3, :3].T + M[:3, 3], M


def delta(ob, key):
	"""A shape's offsets in world axes, or None."""
	me = ob.data
	keys = me.shape_keys.key_blocks if me.shape_keys else None
	if not keys or key not in keys:
		return None
	n = len(me.vertices)
	a = me.attributes.get(ORIG + key)
	if a is not None:                         # a file from the work-in-progress build: the shape was rewritten in place
		d = np.empty(n * 3, np.float32)
		a.data.foreach_get("vector", d)
		d = d.reshape(n, 3).astype(float)
	else:
		d = _co(keys[key], n) - _co(keys[0], n)
	return d @ E.world_matrix(ob)[:3, :3].T


def parts(session):
	"""(eye mesh or None, [teeth and tongue meshes])."""
	mouth = []
	for name in session.get("followers") or []:
		ob = bpy.data.objects.get(name)
		low = name.lower()
		if ob is not None and ob.type == "MESH" and ("teeth" in low or "tooth" in low or "tongue" in low):
			mouth.append(ob)
	return EY.old_eye_mesh(session), mouth


def _sphere_centre(P3):
	A = np.c_[2 * P3, np.ones(len(P3))]
	sol = np.linalg.lstsq(A, (P3 ** 2).sum(1), rcond=None)[0]
	return sol[:3]


def eye_centres(session):
	"""{"L": xyz, "R": xyz} in the solver's frame, from a sphere through each half of the eye mesh, or None."""
	eye, _ = parts(session)
	if eye is None:
		return None
	X, _M = shaped(eye)
	out = {}
	for side, mask in (("L", X[:, 0] > X[:, 0].mean()), ("R", X[:, 0] <= X[:, 0].mean())):
		if mask.sum() < 8:
			return None
		c = _sphere_centre(X[mask])
		if np.linalg.norm(c - X[mask].mean(0)) > 0.02:          # not a ball (a flat card): the middle of its box
			c = (X[mask].min(0) + X[mask].max(0)) / 2
		out[side] = E.to_canon(session, c)
	return out


def jaw_shares(ob, arm, mapping):
	"""How much of the jaw bone's travel each vertex shows in the mesh's own jawOpen shape, 0 to 1."""
	d = delta(ob, "jawOpen")
	X = shaped(ob)[0]
	pivot = np.array(arm.matrix_world @ arm.data.bones["jaw"].head_local)
	m = mapping["jawOpen"]
	a = m["turn"][0]
	R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
	scale = float(arm.scale[0]) if arm.get("faceoff_rig_own", True) else 1.0
	travel = (X - pivot) @ R.T + pivot + np.array(m["move"]) * scale - X
	w = np.clip((d * travel).sum(1) / np.maximum((travel ** 2).sum(1), 1e-12), 0.0, 1.0)
	w[w < 0.02] = 0.0
	w[w > 0.98] = 1.0
	return w


def measure_eyes(session):
	"""{"in_deg", "out_deg", "up_deg", "down_deg"} from the eye mesh's own eyeLook shapes: the turn about each eye's
	centre that comes closest to each shape. A character's eyes need not turn as far as the default heads'."""
	eye, _ = parts(session)
	centres = eye_centres(session)
	if eye is None or centres is None:
		return None
	X = shaped(eye)[0]
	left = X[:, 0] > X[:, 0].mean()
	found = {}
	for side, name, mask in (("L", "Left", left), ("R", "Right", ~left)):
		c = E.to_world(session, centres[side])
		for way in ("In", "Out", "Up", "Down"):
			d = delta(eye, "eyeLook" + way + name)
			if d is None:
				continue
			axes = [0, 1] if way in ("In", "Out") else [1, 2]      # the plane the turn lies in
			a, b = (X[mask] - c)[:, axes], (X[mask] + d[mask] - c)[:, axes]
			ang = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
			found.setdefault(way.lower() + "_deg", []).append(abs(float(np.degrees(ang))))
	if len(found) < 4:
		return None
	return {k: round(float(np.mean(v)), 3) for k, v in found.items()}


def lower_jaw(ob):
	"""The vertices of a mouth mesh that move most with jawOpen: the jaw's travel is measured on these."""
	d = delta(ob, "jawOpen")
	if d is None:
		return None
	length = np.linalg.norm(d, axis=1)
	return length > 0.5 * length.max() if length.max() > 1e-4 else None


def measure_jaw(session, arm):
	"""A map like data/arkit_bone_map.json's "jaw", from the teeth (or tongue) of this character; None without."""
	_, mouth = parts(session)
	mouth.sort(key=lambda o: "tongue" in o.name.lower())            # the teeth are rigid: measure on them first
	for ob in mouth:
		low = lower_jaw(ob)
		if low is None:
			continue
		X = shaped(ob)[0][low]
		pivot = np.array(arm.matrix_world @ arm.data.bones["jaw"].head_local)
		out = {}
		for key in P.JAW_KEYS:
			d = delta(ob, key)
			turn, move = [0.0, 0.0, 0.0], np.zeros(3)
			if d is not None:
				a, b = X - pivot, X + d[low] - pivot
				if key == "jawOpen":
					ma, mb = a.mean(0), b.mean(0)
					p, q = (a - ma)[:, 1:], (b - mb)[:, 1:]
					ang = float(np.arctan2((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum(), (p * q).sum()))
					R = np.array([[1, 0, 0], [0, np.cos(ang), -np.sin(ang)], [0, np.sin(ang), np.cos(ang)]])
					turn, move = [ang, 0.0, 0.0], mb - R @ ma
					move[0] = 0.0
				else:
					move = (b - a).mean(0)
			scale = float(E.head_object(session).get("faceoff_scale") or 1.0)
			out[key] = {"turn": turn, "move": [float(v) / scale for v in move]}
		return out
	return None


def _save(ob):
	if SAVED in ob:
		return json.loads(ob[SAVED])
	names = [g.name for g in ob.vertex_groups]
	weights = {n: [] for n in names}
	for v in ob.data.vertices:
		for g in v.groups:
			weights[names[g.group]].append([v.index, g.weight])
	return {"weights": weights, "new": [], "muted": [], "shapes": []}


def _give(ob, arm, record, ids, bone):
	"""The vertices `ids` hang on `bone` alone (of the skeleton's bones)."""
	for g in ob.vertex_groups:
		if g.name in arm.data.bones and g.name != bone:
			g.remove(ids)
	group = ob.vertex_groups.get(bone)
	if group is None:
		group = ob.vertex_groups.new(name=bone)
		record["new"].append(bone)
	group.add(ids, 1.0, "REPLACE")


def _blend(ob, arm, record, share):
	"""Each vertex on `head` and `jaw` by its share."""
	_give(ob, arm, record, list(range(len(ob.data.vertices))), "head")
	jaw = ob.vertex_groups.get("jaw")
	if jaw is None:
		jaw = ob.vertex_groups.new(name="jaw")
		record["new"].append("jaw")
	head = ob.vertex_groups["head"]
	for i, w in enumerate(share.tolist()):
		if w > 0:
			jaw.add([i], w, "REPLACE")
			head.add([i], 1.0 - w, "REPLACE")


def _correct(ob, arm, record, share, mapping, scale):
	"""A companion for each jaw* shape so that the bone (weighted by `share`), the shape and the companion at 1
	land where the shape alone did. Written again for the shapes and the jaw as they are now."""
	from . import face_drive
	me = ob.data
	n = len(me.vertices)
	keys = me.shape_keys.key_blocks
	base = _co(keys[0], n)
	rest = base.copy()
	fit = keys.get(E.KEY)
	if fit is not None:
		rest += fit.value * (_co(fit, n) - base)
	to_arm = np.array(arm.matrix_world.inverted() @ ob.matrix_world)
	A, t0 = to_arm[:3, :3], to_arm[:3, 3]
	pivot = np.array(arm.data.bones["jaw"].head_local)
	V = rest @ A.T + t0
	for key in P.JAW_KEYS:
		if key not in keys:
			continue
		old = me.attributes.get(ORIG + key)
		if old is not None:                         # the work-in-progress build rewrote the shape: put it back first
			d = np.empty(n * 3, np.float32)
			old.data.foreach_get("vector", d)
			keys[key].data.foreach_set("co", (base + d.reshape(n, 3)).astype(np.float32).ravel())
			me.attributes.remove(old)
		delta_local = _co(keys[key], n) - base
		m = mapping[key]
		c, s = np.cos(m["turn"][0]), np.sin(m["turn"][0])
		R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
		move = np.array(m["move"]) * scale
		M = np.eye(3)[None] + share[:, None, None] * (R - np.eye(3))[None]
		offset = share[:, None] * (pivot - R @ pivot + move)
		target = (rest + delta_local) @ A.T + t0
		before = np.linalg.solve(M, (target - offset)[:, :, None])[:, :, 0]
		corrective = (before - V) @ np.linalg.inv(A).T
		face_drive.write_fix(ob, key, corrective - delta_local)
		if key not in record["shapes"]:
			record["shapes"].append(key)
	me.update()


TUCK_GAP = 0.0003                      # how far under the skin a tucked eye vertex goes


def _outer_hit(tree, c, u):
	"""Distance from c along u to where the ray leaves the skin (a face turned away from c), or None."""
	start, travelled = np.array(c, float), 0.0
	for _ in range(8):
		hit = tree.ray_cast(start.tolist(), u.tolist())
		if hit[0] is None:
			return None
		travelled += hit[3]
		if float(np.dot(np.array(hit[1]), u)) > 0:
			return travelled
		start = np.array(hit[0]) + u * 1e-5
		travelled += 1e-5
	return None


def tuck_eyes(session, arm):
	"""A turned eye of a character is a rigid turn of a mesh that need not be a ball, about a centre found by a
	sphere fit, so at the far look of each shape part of it can come out through the skin at the lid corners (the
	character's own eyeLook shapes did too). For each eyeLook shape: turn the eye as the bone does at 1, against the
	skin as that shape leaves it, and give every vertex that ends outside the skin a companion offset (in the
	unturned eye) that brings it TUCK_GAP under it, driven by the head's value of that shape. Returns {shape:
	vertices tucked}."""
	from mathutils import Matrix, Vector
	from mathutils.bvhtree import BVHTree
	from . import face_drive
	eye, _ = parts(session)
	head = E.head_object(session)
	K = json.loads(arm[EYE_MAP])
	face_drive.remove_fixes(eye)
	Xw, M = shaped(eye)
	H, _ = shaped(head)
	faces = [tuple(p.vertices) for p in head.data.polygons]
	to_local = np.linalg.inv(M[:3, :3])
	left = Xw[:, 0] > Xw[:, 0].mean()
	hk = head.data.shape_keys
	out = {}
	for side, name, sign, mask in (("l", "Left", 1.0, left), ("r", "Right", -1.0, ~left)):
		c = np.array(arm.matrix_world @ arm.data.bones["eye_" + side].head_local)
		for way in ("In", "Out", "Up", "Down"):
			key = "eyeLook" + way + name
			if hk is None or key not in hk.key_blocks:
				continue
			dh = delta(head, key)
			tree = BVHTree.FromPolygons((H + (dh if dh is not None else 0.0)).tolist(), faces)
			yaw = sign * {"Out": K["out_deg"], "In": -K["in_deg"]}.get(way, 0.0)
			pitch = {"Up": K["up_deg"], "Down": -K["down_deg"]}.get(way, 0.0)
			turn = Vector((-np.radians(pitch), 0.0, np.radians(yaw)))
			R = np.array(Matrix.Rotation(turn.length, 3, turn.normalized()))
			offsets = np.zeros_like(Xw)
			n = 0
			for i in np.where(mask)[0]:
				p = (Xw[i] - c) @ R.T + c
				d = p - c
				length = float(np.linalg.norm(d))
				if length < 1e-6:
					continue
				u = d / length
				h = _outer_hit(tree, c, u)
				if h is not None and length > h - TUCK_GAP:
					target = c + u * (h - TUCK_GAP)
					offsets[i] = (target - c) @ R + c - Xw[i]           # the same move before the turn
					n += 1
			if n:
				face_drive.write_fix(eye, key, offsets @ to_local.T, source=hk)   # the head's value, as the eye bone's
			out[key] = n
	return out


def _mute(ob, record, names):
	keys = ob.data.shape_keys.key_blocks if ob.data.shape_keys else []
	for kb in keys:
		if kb.name in names and not kb.mute:
			kb.mute = True
			record["muted"].append(kb.name)


def bind(session, arm):
	"""Returns the names of the meshes handed to the new bones."""
	done = []
	eye, mouth = parts(session)
	skinned = lambda ob: any(m.type == "ARMATURE" and m.object == arm for m in ob.modifiers)   # noqa: E731
	added = str(arm.get("faceoff_rig_added", "")).split(",")
	if eye is not None and skinned(eye) and "eye_l" in added and "eye_r" in added:
		record = _save(eye)
		X, _M = shaped(eye)
		left = X[:, 0] > X[:, 0].mean()
		_give(eye, arm, record, np.where(left)[0].tolist(), "eye_l")
		_give(eye, arm, record, np.where(~left)[0].tolist(), "eye_r")
		_mute(eye, record, set(EY.LOOK_KEYS))
		eye[SAVED] = json.dumps(record)
		if EYE_MAP in arm:
			tuck_eyes(session, arm)
		done.append(eye.name)
	if "jaw" in added and JAW_MAP in arm:
		for ob in mouth:
			if delta(ob, "jawOpen") is None or not skinned(ob):
				continue
			record = _save(ob)                          # once handed over, the record keeps what was there first
			mapping = json.loads(arm[JAW_MAP])
			share = jaw_shares(ob, arm, mapping)
			_blend(ob, arm, record, share)
			_correct(ob, arm, record, share, mapping, float(E.head_object(session).get("faceoff_scale") or 1.0))
			ob[SAVED] = json.dumps(record)
			done.append(ob.name)
	return done


def restore(session):
	"""Weights, groups and shape mutes back exactly as they were."""
	names = list(session.get("followers") or [])
	for name in names:
		ob = bpy.data.objects.get(name)
		if ob is None or SAVED not in ob:
			continue
		record = json.loads(ob[SAVED])
		for new in record["new"]:
			g = ob.vertex_groups.get(new)
			if g is not None:
				ob.vertex_groups.remove(g)
		everyone = list(range(len(ob.data.vertices)))
		for group, pairs in record["weights"].items():
			g = ob.vertex_groups.get(group) or ob.vertex_groups.new(name=group)
			g.remove(everyone)
			for i, w in pairs:
				g.add([i], w, "REPLACE")
		for key in record["muted"]:
			kb = ob.data.shape_keys.key_blocks.get(key)
			if kb is not None:
				kb.mute = False
		me = ob.data
		from . import face_drive
		face_drive.remove_fixes(ob)
		keys = me.shape_keys.key_blocks if me.shape_keys else None
		for key in record.get("shapes", []):
			a = me.attributes.get(ORIG + key)       # the work-in-progress build rewrote the shapes in place
			if a is None or keys is None or key not in keys:
				continue
			n = len(me.vertices)
			d = np.empty(n * 3, np.float32)
			a.data.foreach_get("vector", d)
			keys[key].data.foreach_set("co", (_co(keys[0], n) + d.reshape(n, 3)).astype(np.float32).ravel())
			me.attributes.remove(me.attributes[ORIG + key])
		me.update()
		del ob[SAVED]
