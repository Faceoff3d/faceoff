# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Eyes in an export (P9-06), on the temporary copies made by export_core. Inside Blender.

The eyeballs can be turned two ways:

    "bones"   (Godot and Unreal by default) two bones, eye_l and eye_r, under "head", at the eyeballs' rotation
              centres and pointing forward; each eyeball is wholly on its bone. Clips that use eyeLook values get
              rotation keys on the bones. The engine turns them (faceoff_eyes.gd, or the recipe
              FaceOffEyesUnreal.md).
    "shapes"  (the other targets) each eyeball gets its own four eyeLook shapes, true rotations at the angle one
              unit of the ARKit value stands for, so a program that only knows ARKit shapes moves the eyes too.

The lids need two shapes of Face-Off's own folded in first (fold_fixes): the lid snap onto the eyeball, and the
correction of each ARKit shape that keeps the lids clear of the eye.
"""
import json
import math
import os

import numpy as np
from mathutils import Matrix, Quaternion, Vector

from . import eyes as EY
from . import eye_materials as EM
from . import face_drive as FD
from .metrics import ARKIT_52 as ARKIT

BONES = {"L": "eye_l", "R": "eye_r"}
SIDE_NAME = {"L": "Left", "R": "Right"}
LOOKS = ("In", "Out", "Up", "Down")
SEE_THROUGH = ("shadow_", "tear_")          # need a shader of their own in the engine
DETAILS = ("lashes", "lid_", "lining_", "caruncle_")


def role_of(ob):
	"""The role of one of Face-Off's eye objects ("ball_L", "lashes", "lid_R" ...), or "" for anything else."""
	return str(ob.get(EY.PROP, ""))


def limits():
	with open(os.path.join(EM.DATA, "eye_limits.json"), encoding="utf-8") as f:
		return json.load(f)


# ---------------------------------------------------------------- the lids
def shut_at(head):
	"""{"L": b, "R": b}: the eyeBlink value from which each eye of this head is held shut (1 where it is not)."""
	if head.data.shape_keys is None:
		return {s: 1.0 for s in "LR"}
	_, O = EY.read_keys(head)
	return {s: EY.stop_at(O, s) for s in "LR"}


def fold_fixes(ob, shut=None):
	"""Put Face-Off's own eye shapes where the engine can use them: the lid snap (FaceOff_EyeSeat) goes into the
	base mesh (and so under every shape), and each FaceOff_EyeFix_<name> into the ARKit shape <name>. The blink
	corrections go into eyeBlinkLeft / Right as they stand at a blink of 1, so that 1 is the eye as Face-Off shows
	it shut (shut: shut_at(head), the same for the head and every part of it). On the way there the engine moves
	the lid in a straight line: one shape cannot hold the drivers' curves.
	Returns how many shapes were folded in."""
	me = ob.data
	sk = me.shape_keys
	if sk is None:
		return 0
	n = len(me.vertices)

	def co(kb):
		a = np.empty(n * 3, np.float32)
		kb.data.foreach_get("co", a)
		return a

	blocks = list(sk.key_blocks)
	names = {kb.name for kb in blocks}
	rest = np.zeros(n * 3, np.float32)
	adds = {}
	used = 0
	for kb in blocks[1:]:
		if kb.name == EY.SEAT_KEY:
			if not kb.mute and kb.value:
				rest += kb.value * (co(kb) - co(kb.relative_key))
				used += 1
		elif kb.name.startswith(EY.FIX_PREFIX):
			base = EY.base_key(kb.name)
			if base in ARKIT and base in names:
				adds[base] = adds.get(base, 0) + (co(kb) - co(kb.relative_key))
				used += 1
		elif kb.name.startswith(EY.BLINK_FIX):
			side = "L" if kb.name.endswith("Left") else "R"
			base = "eyeBlink" + SIDE_NAME[side]
			if base in ARKIT and base in names:
				# the value its driver gives at a blink of 1: the half-way shape follows 4 c (1 - c), c held at shut
				m = (shut or {}).get(side, 1.0)
				held = kb.name.startswith((EY.BLINK_OVER, EY.BLINK_STOP))
				adds[base] = adds.get(base, 0) + (1.0 if held else 4.0 * m * (1.0 - m)) * (co(kb) - co(kb.relative_key))
				used += 1
	if not used:
		return 0
	for kb in blocks:
		if kb.name == EY.SEAT_KEY or kb.name.startswith((EY.FIX_PREFIX, EY.BLINK_FIX, FD.BONE_FIX)):
			continue
		kb.data.foreach_set("co", co(kb) + rest + adds.get(kb.name, 0))
	me.vertices.foreach_set("co", co(sk.reference_key))
	me.update()
	return used


# ---------------------------------------------------------------- the eyeballs
def balls(prep):
	"""{"L": copy, "R": copy} of the Face-Off eyeballs among the parts being exported."""
	out = {}
	for ob in prep.objects.values():
		role = role_of(ob)
		if role.startswith("ball_"):
			out[role[-1]] = ob
	return out


def centre(ob):
	"""The eyeball's rotation centre in the export's world (its origin)."""
	return ob.matrix_world.translation.copy()


def turn(side, look, lim):
	"""The rotation (in the export's world: the face looks along -Y, +X is the character's left) that one unit of
	eyeLook<look><side> stands for."""
	left = 1.0 if side == "L" else -1.0
	if look in ("In", "Out"):
		deg = lim["key_" + look.lower()] * (1.0 if look == "Out" else -1.0) * left
		return Matrix.Rotation(math.radians(deg), 3, "Z")
	deg = lim["key_" + look.lower()] * (-1.0 if look == "Up" else 1.0)
	return Matrix.Rotation(math.radians(deg), 3, "X")


def add_look_shapes(prep):
	"""The shape-key way: eyeLook{In,Out,Up,Down}{Left,Right} on each eyeball, a true rotation about its centre."""
	lim = limits()
	made = 0
	for side, ob in balls(prep).items():
		me = ob.data
		n = len(me.vertices)
		co = np.empty(n * 3, np.float32)
		me.vertices.foreach_get("co", co)
		co = co.reshape(n, 3).astype(float)
		M = np.array(ob.matrix_world)
		world = co @ M[:3, :3].T + M[:3, 3]
		c = np.array(centre(ob))
		if me.shape_keys is None:
			ob.shape_key_add(name="Basis", from_mix=False)
		inv = np.linalg.inv(M[:3, :3])
		for name in (k for k in ARKIT if k.startswith("eyeLook") and k.endswith(SIDE_NAME[side])):
			look = name[len("eyeLook"):-len(SIDE_NAME[side])]
			R = np.array(turn(side, look, lim))
			turned = (world - c) @ R.T + c
			kb = ob.shape_key_add(name=name, from_mix=False)
			kb.value = 0.0                  # Blender gives a new key the value 1
			kb.data.foreach_set("co", ((turned - M[:3, 3]) @ inv.T).astype(np.float32).ravel())
			made += 1
	return made


def add_bones(prep, arm_object, head_bone="head"):
	"""The bone way: eye_l and eye_r under the head bone, each eyeball wholly on its own. Returns the bone names."""
	import bpy
	found = balls(prep)
	if not found:
		return []
	arm = arm_object.data
	vl = prep.scene.view_layers[0]
	vl.objects.active = arm_object
	with bpy.context.temp_override(scene=prep.scene, view_layer=vl, active_object=arm_object, object=arm_object):
		bpy.ops.object.mode_set(mode="EDIT")
		for side, ob in found.items():
			eb = arm.edit_bones.new(BONES[side])
			c = centre(ob)
			eb.head, eb.tail = c, c + Vector((0.0, -0.02, 0.0))
			eb.align_roll(Vector((0.0, 0.0, -1.0)))         # local X to the character's left, as Phase 8's eye bones
			eb.parent = arm.edit_bones[head_bone]
		bpy.ops.object.mode_set(mode="OBJECT")
	for side, ob in found.items():
		for g in list(ob.vertex_groups):
			ob.vertex_groups.remove(g)
		ob.vertex_groups.new(name=BONES[side]).add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
	return [BONES[s] for s in sorted(found)]


def bake_bone_clips(prep, clips, fps):
	"""Rotation keys on the eye bones for every clip that uses an eyeLook value, as one NLA track of the same name
	(the glTF and FBX writers then put shapes and bones into one animation). Returns the clips that got keys."""
	ao = prep.armature
	if ao is None or "eye_l" not in ao.data.bones and "eye_r" not in ao.data.bones:
		return []
	lim = limits()
	done = []
	for name, clip in clips.items():
		if not any(k.startswith("eyeLook") for _, pose in clip["keys"] for k in pose):
			continue
		for side, bone in BONES.items():
			pb = ao.pose.bones.get(bone)
			if pb is None:
				continue
			pb.rotation_mode = "QUATERNION"
			rest = ao.data.bones[bone].matrix_local.to_3x3()
			for t, pose in clip["keys"]:
				yaw = sum(pose.get("eyeLook" + look + SIDE_NAME[side], 0.0) * lim["key_" + look.lower()]
				          * (1.0 if look == "Out" else -1.0) * (1.0 if side == "L" else -1.0) for look in ("Out", "In"))
				pitch = pose.get("eyeLookUp" + SIDE_NAME[side], 0.0) * lim["key_up"] \
					- pose.get("eyeLookDown" + SIDE_NAME[side], 0.0) * lim["key_down"]
				world = Matrix.Rotation(math.radians(yaw), 3, "Z") @ Matrix.Rotation(math.radians(-pitch), 3, "X")
				local = rest.inverted() @ world @ rest
				pb.rotation_quaternion = local.to_quaternion() if pose else Quaternion()
				pb.keyframe_insert("rotation_quaternion", frame=int(round(float(t) * fps)))
		ad = ao.animation_data
		action, slot = ad.action, ad.action_slot
		action.name = name + "_eyes"
		ad.action = None
		track = ad.nla_tracks.new()
		track.name = name
		strip = track.strips.new(name, 0, action)        # frame 0, like the shape tracks of build_clips
		strip.action_slot = slot
		for pb in ao.pose.bones:
			pb.rotation_quaternion = Quaternion()
		done.append(name)
	return done


# ---------------------------------------------------------------- what the engine's script is told
def look_of(session):
	"""The eye colour as plain numbers for an engine shader (colours as sRGB 0..1)."""
	def srgb(c):
		return [round(float(12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055), 5) for v in c]

	out = {}
	blk = EY.block(session)
	R = blk["radius_mm"] / 1000.0
	for side in "LR":
		p = EM.params(session, side)
		sc = EM.SCLERAS.get(p.get("sclera"), EM.SCLERAS["clear"])
		out[side] = {"iris_inner": [round(v / 255.0, 5) for v in p["inner"][:3]],
		             "iris_outer": [round(v / 255.0, 5) for v in p["outer"][:3]],
		             "ring_darkness": float(p["ring"]), "ring_width": float(p.get("ring_width", 0.12)),
		             "pupil_mm": float(min(max(p["pupil_mm"], EM.PUPIL_MM[0]), EM.PUPIL_MM[1])),
		             "sclera_tint": srgb(sc["tint"]), "veins": float(sc["veins"]), "iris_scale": EM.iris_scale(session),
		             "eye_radius": R, "iris_plane": float(EY.shape(R)["iris_plane"])}
	return out
