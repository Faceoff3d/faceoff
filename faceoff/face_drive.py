# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Bones and ARKit shapes as one face (P8-04), inside Blender.

    add_drivers(session)       the jaw bone (and lid bones in "bones" mode) follow the head's ARKit values.
                               The eye bones are driven by eye_look.py, as the eyeballs were.
    set_mode(session, mode)    "shapes": the shapes own the skin, bones carry rigid parts (default)
                               "bones": jaw and lid bones bend the skin, and the overlapping shapes become
                               correctives (shape minus what the bone does)
    make_correctives / restore_originals
                               a corrective is a companion shape, FaceOff_BoneFix_<shape>, driven by the shape's own
                               value (as Phase 9's FaceOff_EyeFix_ shapes are): the ARKit shape itself is never
                               changed, so whatever writes it again later (Update in the ARKit panel, a fit, a CSV)
                               cannot make the jaw move twice; the companion still takes the bone's share out
    bake_clip_bones(arm, frames, mapping, name)
                               bone keys for a clip given as [(seconds, {ARKit: value})], pushed to an NLA track
"""
import json
import math

import numpy as np
from mathutils import Matrix, Vector

from . import engine as E
from . import eyes as EY
from . import face_pose as P
from . import rig as R
from . import shape_keys as SK

ORIG = "faceoff_orig_"                 # the work-in-progress build rewrote the shapes and kept them here
BONE_FIX = "FaceOff_BoneFix_"           # + an ARKit name: the companion corrective of "jaw and lids by bone"
LIDS = ("eyelid_upper_l", "eyelid_upper_r", "eyelid_lower_l", "eyelid_lower_r")
CORRECTIVE = P.JAW_KEYS + ("eyeBlinkLeft", "eyeBlinkRight")


def _kind(head):
	k = head.get("faceoff_default_head")
	return k if k in ("male", "female") else "male"


def _keys(session):
	return E.head_object(session).data.shape_keys


def _rest_basis(arm, bone):
	return arm.data.bones[bone].matrix_local.to_3x3().normalized()


def _driven_bones(arm):
	wanted = ["jaw"] + [b for b in LIDS if arm.get(R.MODE) == "bones" and b in arm.data.bones]
	added = str(arm.get("faceoff_rig_added", "")).split(",")
	return [b for b in wanted if b in added]                  # a bone the character already had is not driven


def _paths(bone):
	return {f'pose.bones["{bone}"].rotation_euler', f'pose.bones["{bone}"].location'}


def remove_drivers(session):
	arm = R.find(session)
	if arm is None:
		return
	paths = set()
	names = ("jaw",) + LIDS
	if (session.get("eyes") or {}).get("model") != "ball":
		names += ("eye_l", "eye_r")
	ours = [b for b in names if b in str(arm.get("faceoff_rig_added", "")).split(",")]
	for b in ours:
		paths |= _paths(b)
	SK.remove_drivers(arm, lambda fc: fc.data_path in paths)
	for b in ours:
		pb = arm.pose.bones.get(b)
		if pb is not None:
			pb.rotation_euler, pb.location = (0, 0, 0), (0, 0, 0)


def _expression(arm, bone, keys, terms, prop, index):
	"""Drive one channel by a weighted sum of shape values (a plain expression: runs without Python scripts)."""
	pb = arm.pose.bones[bone]
	fc = pb.driver_add(prop, index)
	drv = fc.driver
	drv.type = "SCRIPTED"
	parts = []
	for n, (key, factor) in enumerate(terms):
		var = drv.variables.new()
		var.name = f"v{n}"
		var.type = "SINGLE_PROP"
		var.targets[0].id_type = "KEY"
		var.targets[0].id = keys
		var.targets[0].data_path = f'key_blocks["{key}"].value'
		parts.append(f"v{n}*({factor:.6f})")
	drv.expression = "+".join(parts)


def jaw_map(arm, head):
	"""The jaw's travel: measured on a character's own teeth when it has them, else the default head's."""
	from . import rig_character
	mapping = dict(P.load_map(_kind(head)))
	if rig_character.JAW_MAP in arm:
		mapping["jaw"] = json.loads(arm[rig_character.JAW_MAP])
	if rig_character.EYE_MAP in arm:
		mapping["eyes"] = json.loads(arm[rig_character.EYE_MAP])
	return mapping


def _eye_drivers(session, arm, keys):
	"""Eye bones from the eyeLook values on a head without Face-Off eyeballs (eye_look.py drives the others)."""
	added = str(arm.get("faceoff_rig_added", "")).split(",")
	if (session.get("eyes") or {}).get("model") == "ball":
		return
	K = jaw_map(arm, E.head_object(session))["eyes"]
	for side, name, sign in (("l", "Left", 1.0), ("r", "Right", -1.0)):
		bone = "eye_" + side
		if bone not in added:
			continue
		arm.pose.bones[bone].rotation_mode = "XYZ"
		Bi = _rest_basis(arm, bone).transposed()
		world = {"eyeLookOut" + name: (2, sign * K["out_deg"]), "eyeLookIn" + name: (2, -sign * K["in_deg"]),
		         "eyeLookUp" + name: (0, -K["up_deg"]), "eyeLookDown" + name: (0, K["down_deg"])}
		local = {}
		for key, (axis, degrees) in world.items():
			if key in keys.key_blocks:
				v = [0.0, 0.0, 0.0]
				v[axis] = math.radians(degrees)
				local[key] = Bi @ Vector(v)
		for i in range(3):
			terms = [(key, v[i]) for key, v in local.items() if abs(v[i]) > 1e-6]
			if terms:
				_expression(arm, bone, keys, terms, "rotation_euler", i)


def add_drivers(session):
	arm = R.find(session)
	keys = _keys(session)
	remove_drivers(session)
	if arm is None or keys is None:
		return
	head = E.head_object(session)
	mapping = jaw_map(arm, head)
	bones = _driven_bones(arm)
	for bone in bones:
		arm.pose.bones[bone].rotation_mode = "XYZ"
		Bi = _rest_basis(arm, bone).transposed()
		if bone == "jaw":
			sources = {key: (mapping["jaw"][key]["turn"], mapping["jaw"][key]["move"])
			           for key in P.JAW_KEYS if key in keys.key_blocks}
		else:
			key = "eyeBlink" + ("Left" if bone.endswith("_l") else "Right")
			sources = {key: ([mapping["lids"][bone], 0.0, 0.0], [0.0, 0.0, 0.0])} if key in keys.key_blocks else {}
		for prop, which, scale in (("rotation_euler", 0, 1.0), ("location", 1, 1.0)):
			local = {key: Bi @ Vector(v[which]) * scale for key, v in sources.items()}
			for i in range(3):
				terms = [(key, v[i]) for key, v in local.items() if abs(v[i]) > 1e-6]
				if terms:
					_expression(arm, bone, keys, terms, prop, i)
	_eye_drivers(session, arm, keys)


# ---------------------------------------------------------------- correctives
def _read(points, n):
	co = np.empty(n * 3, np.float32)
	points.foreach_get("co", co)
	return co.reshape(n, 3).astype(float)


def base_key(name):
	"""The ARKit shape a bone companion corrects ("FaceOff_BoneFix_jawOpen" -> "jawOpen"); other names as they are."""
	return name[len(BONE_FIX):] if name.startswith(BONE_FIX) else name


def remove_fixes(ob):
	"""Take every bone companion shape off a mesh. Returns how many."""
	keys = ob.data.shape_keys
	if keys is None:
		return 0
	gone = [kb for kb in keys.key_blocks if kb.name.startswith(BONE_FIX)]
	for kb in gone:
		SK.remove_key(ob, kb)
	return len(gone)


def write_fix(ob, key, offsets, source=None):
	"""The companion of shape `key`: offsets (n, 3) from the Basis in the mesh's own coordinates, driven by the
	value of shape `key` of `source` (a shape-key datablock; default the mesh's own), with a plain expression, so
	it runs with Python scripts off."""
	me = ob.data
	keys = me.shape_keys
	name = BONE_FIX + key
	kb = keys.key_blocks.get(name)
	if kb is None:
		kb = ob.shape_key_add(name=name, from_mix=False)
	kb.relative_key = keys.reference_key
	kb.slider_min, kb.slider_max = -1.0, 1.0
	n = len(me.vertices)
	kb.data.foreach_set("co", (_read(keys.reference_key.data, n) + offsets).astype(np.float32).ravel())
	if source is None or source == keys:
		EY._ensure_drive(kb, keys, {"v": key}, "v")
	else:
		EY._drive(kb, source, {"v": key}, "v")
	return kb


def restore_originals(session):
	"""Take the companion correctives off (and put back shapes an earlier build rewrote in place)."""
	head = E.head_object(session)
	me, keys = head.data, head.data.shape_keys
	if keys is None:
		return 0
	done = remove_fixes(head)
	n = len(me.vertices)
	base = _read(keys.reference_key.data, n)
	for key in CORRECTIVE:
		a = me.attributes.get(ORIG + key)
		if a is None:
			continue
		d = np.empty(n * 3, np.float32)
		a.data.foreach_get("vector", d)
		if key in keys.key_blocks:
			keys.key_blocks[key].data.foreach_set("co", (base + d.reshape(n, 3)).astype(np.float32).ravel())
			done += 1
		me.attributes.remove(me.attributes[ORIG + key])
	me.update()
	return done


def _transforms(arm, mapping, key, bones):
	"""{bone: 4x4 in armature space} that the drivers produce with `key` at 1 and nothing else."""
	pose = P.bone_pose_from_values({key: 1.0}, mapping, eyes=False, lids=True)
	out = {}
	for b in bones:
		turn, move = pose.get(b, ((0, 0, 0), (0, 0, 0)))
		turn, move = Vector(turn), Vector(move)
		p = arm.data.bones[b].head_local
		rot = Matrix.Rotation(turn.length, 4, turn.normalized()) if turn.length > 1e-9 else Matrix.Identity(4)
		out[b] = np.array(Matrix.Translation(p + move) @ rot @ Matrix.Translation(-p))
	return out


def make_correctives(session):
	"""Each shape that overlaps a bone gets a companion: what the bone does, taken off again, so bone, shape and
	companion together give the shape. Made for the shapes as they are now."""
	arm = R.find(session)
	head = E.head_object(session)
	me, keys = head.data, head.data.shape_keys
	if arm is None or keys is None:
		return 0
	restore_originals(session)
	n = len(me.vertices)
	base = _read(keys.reference_key.data, n)
	fitted = base.copy()
	for name in (E.KEY, EY.SEAT_KEY):
		kb = keys.key_blocks.get(name)
		if kb is not None:
			fitted += kb.value * (_read(kb.data, n) - base)
	names = [g.name for g in head.vertex_groups]
	bones = [b.name for b in arm.data.bones if b.name in names]
	W = np.zeros((n, len(bones)))
	index = {head.vertex_groups[b].index: j for j, b in enumerate(bones)}
	for v in me.vertices:
		for g in v.groups:
			if g.group in index:
				W[v.index, index[g.group]] = g.weight
	total = W.sum(1, keepdims=True)
	W = np.divide(W, total, out=np.zeros_like(W), where=total > 0)
	mapping = P.load_map(_kind(head))
	to_arm = np.array(arm.matrix_basis.inverted() @ head.matrix_basis)
	from_arm = np.linalg.inv(to_arm)
	P0 = fitted @ to_arm[:3, :3].T + to_arm[:3, 3]
	done = 0
	for key in CORRECTIVE:
		kb = keys.key_blocks.get(key)
		if kb is None or (key.startswith("eyeBlink") and "eyelid_upper_l" not in arm.data.bones):
			continue
		delta = _read(kb.data, n) - base
		extra = 0.0
		if key.startswith("eyeBlink"):
			# the eyes' own companions of a shut lid (P9) act in both modes, and the bone turns them with the skin
			O = {k.name: _read(k.data, n) - _read(k.relative_key.data, n) for k in keys.key_blocks[1:]
			     if k.name == key or k.name.startswith((EY.FIX_PREFIX, EY.BLINK_FIX))}
			for name, value in EY.with_fixes({key: 1.0}, O).items():
				if name != key and name in O:
					extra = extra + value * O[name]
		T = _transforms(arm, mapping, key, bones)
		M = sum(W[:, j, None, None] * T.get(b, np.eye(4))[None] for j, b in enumerate(bones))
		M[total[:, 0] <= 0] = np.eye(4)
		M[:, 3] = (0, 0, 0, 1)
		target = (fitted + delta + extra) @ to_arm[:3, :3].T + to_arm[:3, 3]
		before = np.einsum("nij,nj->ni", np.linalg.inv(M), np.c_[target, np.ones(n)])[:, :3]
		corrective = (before - P0) @ from_arm[:3, :3].T - extra
		write_fix(head, key, corrective - delta)
		done += 1
	me.update()
	return done


def set_mode(session, mode):
	if mode not in ("shapes", "bones"):
		raise ValueError(mode)
	from . import weights
	arm = R.find(session)
	if arm is None:
		raise RuntimeError("Add the face bones first.")
	if mode == "bones" and not arm.get("faceoff_rig_own", True):
		raise RuntimeError("This character has its own skeleton and skin weights; 'Jaw and lids by bone' is not "
		                   "offered on it.")
	R.leave_edit_mode()
	restore_originals(session)
	remove_drivers(session)
	arm[R.MODE] = mode
	weights.bind_all(session, mode)
	add_drivers(session)
	if mode == "bones":
		make_correctives(session)
	return mode


# ---------------------------------------------------------------- clips
def push_track(owner, name):
	"""The keys just inserted on `owner` (an object or a shape-key datablock) become the NLA track `name`."""
	ad = owner.animation_data
	if ad is None or ad.action is None:
		return None
	action = ad.action
	action.name = f"{name}_{owner.name}"
	slot = ad.action_slot
	ad.action = None
	track = ad.nla_tracks.new()
	track.name = name
	strip = track.strips.new(name, 1, action)
	strip.action_slot = slot
	track.mute = False
	return track


def bake_clip_bones(arm, frames, mapping, name, fps=30, bones=("jaw", "eye_l", "eye_r")):
	"""Keys on the jaw and eye bones for a clip given as [(seconds, {ARKit key: value})], from the same numbers the
	drivers use (face_pose.bone_pose_from_values), pushed to the armature's NLA track `name`; the pose is put back
	to rest afterwards. Only face bones are keyed, so the clip can lie over a body clip. Returns the track."""
	rest = {b: arm.data.bones[b].matrix_local.to_3x3().normalized().transposed() for b in bones if b in arm.data.bones}
	for seconds, pose in frames:
		f = 1 + round(seconds * fps)
		for bone, (turn, move) in P.bone_pose_from_values(pose, mapping).items():
			if bone not in rest:
				continue
			pb = arm.pose.bones[bone]
			pb.rotation_mode = "XYZ"
			pb.rotation_euler = tuple(rest[bone] @ Vector(turn))
			pb.location = rest[bone] @ Vector(move)
			pb.keyframe_insert("rotation_euler", frame=f)
			pb.keyframe_insert("location", frame=f)
	track = push_track(arm, name)
	for b in rest:
		pb = arm.pose.bones[b]
		pb.rotation_euler, pb.location = (0, 0, 0), (0, 0, 0)
	return track
