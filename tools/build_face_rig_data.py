# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Write faceoff/data/face_skeleton.json (the standard, P8-01) and faceoff/data/face_rig/<male|female>.npz
(bone end points and skin weights of the default heads, P8-02 and P8-03).

Needs MPFB (extensions.blender.org). Run with the owner's Blender, not with --factory-startup:
    blender.exe -b -P tools/build_face_rig_data.py

The default head files are not changed: their vertices are matched to MakeHuman's through
faceoff/data/hair/mh_index_<kind>.json. Weights are MPFB's rigs/standard/weights.mixamo_unity.json (CC0);
joint points are the centres of MakeHuman's joint cubes on the same human the default head was cut from.
"""
import json
import os
import sys

import bpy
import numpy as np
from bl_ext.blender_org import mpfb
from bl_ext.blender_org.mpfb.services import HumanService

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "faceoff", "data")
RIGS = os.path.join(os.path.dirname(mpfb.__file__), "data", "rigs", "standard")
MACRO = {"age": 0.5, "muscle": 0.5, "weight": 0.5, "proportions": 0.5, "height": 0.5, "cupsize": 0.5, "firmness": 0.5,
         "race": {"caucasian": 0.34, "african": 0.33, "asian": 0.33}}


def joint(name):
	return "mpfb_joint:joint-" + name


def bone(name, parent, tier, head, tail, mirror, godot, mixamo, mpfb_default, unreal):
	return {"name": name, "parent": parent, "tier": tier, "deform": True, "head_rule": head, "tail_rule": tail,
	        "roll_rule": "x_to_character_left", "mirror_of": mirror,
	        "aliases": {"godot": godot, "mixamo": mixamo, "mpfb_default": mpfb_default, "unreal": unreal}}


def standard():
	bones = [bone("neck_01", None, "basic", joint("neck"), joint("head"), None, "Neck", "mixamorig:Neck", "neck01",
	              "neck_01"),
	         bone("head", "neck_01", "basic", joint("head"), joint("head-2"), None, "Head", "mixamorig:Head", "head",
	              "head"),
	         bone("jaw", "head", "basic", joint("mouth"), "mpfb_vertices:991", None, "Jaw", "mixamorig:Jaw", "jaw",
	              "jaw")]
	for s, side, other in (("l", "Left", "r"), ("r", "Right", "l")):
		bones.append(bone("eye_" + s, "head", "basic", "eye_centre:" + s.upper(), "offset:0,-0.02,0", "eye_" + other,
		                  side + "Eye", f"mixamorig:{side}Eye", "eye." + s.upper(), "eye_" + s))
	for lid, mixamo, mpfb_name in (("upper", "Top", "orbicularis03."), ("lower", "Bottom", "orbicularis04.")):
		for s, side, other in (("l", "Left", "r"), ("r", "Right", "l")):
			name = f"eyelid_{lid}_{s}"
			bones.append(bone(name, "head", "basic_eyelids", "eye_centre:" + s.upper(), joint(f"{s}-{lid}lid"),
			                  f"eyelid_{lid}_{other}", None, f"mixamorig:{side}Orbicularis{mixamo}",
			                  mpfb_name + s.upper(), name))
	return {"version": 1, "tiers": ["basic", "basic_eyelids"], "bones": bones}


SOURCE = {"mixamorig:Head": "head", "mixamorig:Jaw": "jaw", "mixamorig:LeftEye": "eye_l",
          "mixamorig:RightEye": "eye_r", "mixamorig:LeftOrbicularisTop": "eyelid_upper_l",
          "mixamorig:RightOrbicularisTop": "eyelid_upper_r", "mixamorig:LeftOrbicularisBottom": "eyelid_lower_l",
          "mixamorig:RightOrbicularisBottom": "eyelid_lower_r"}


def evaluated(ob):
	"""All of MakeHuman's vertices with the macro targets applied (modifiers off), in the world."""
	for m in ob.modifiers:
		m.show_viewport = False
	dg = bpy.context.evaluated_depsgraph_get()
	me = ob.evaluated_get(dg).data
	co = np.empty(len(me.vertices) * 3)
	me.vertices.foreach_get("co", co)
	M = np.array(ob.matrix_world)
	return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


std = standard()
with open(os.path.join(DATA, "face_skeleton.json"), "w", encoding="utf-8") as f:
	json.dump(std, f, indent=1)
names = [b["name"] for b in std["bones"]]
weights = json.load(open(os.path.join(RIGS, "weights.mixamo_unity.json")))
assert weights["license"] == "CC0", weights["license"]
os.makedirs(os.path.join(DATA, "face_rig"), exist_ok=True)
for kind, gender in (("male", 1.0), ("female", 0.0)):
	for o in list(bpy.data.objects):
		bpy.data.objects.remove(o, do_unlink=True)
	human = HumanService.create_human(macro_detail_dict=dict(MACRO, gender=gender))
	bpy.context.view_layer.update()
	X = evaluated(human)
	mh = np.array(json.load(open(os.path.join(DATA, "hair", f"mh_index_{kind}.json"))))
	with bpy.data.libraries.load(os.path.join(ROOT, "faceoff", "models", f"default_head_{kind}.blend")) as (src, dst):
		dst.objects = ["FaceOff_Head"]
	head = dst.objects[0]
	me = head.data
	H = np.empty(len(me.vertices) * 3)
	(me.shape_keys.reference_key.data if me.shape_keys else me.vertices).foreach_get("co", H)
	Mw = np.array(head.matrix_basis)
	H = H.reshape(-1, 3) @ Mw[:3, :3].T + Mw[:3, 3]
	shift = np.median(H - X[mh], axis=0)
	err = np.linalg.norm(H - (X[mh] + shift), axis=1)
	print(f"[rig] {kind}: shift {np.round(shift, 5)}, match median {np.median(err) * 1000:.3f} mm, "
	      f"max {err.max() * 1000:.3f} mm")
	assert np.median(err) < 0.001, "the human does not match the default head"

	def group_centre(name):
		g = human.vertex_groups[name].index
		ids = [v.index for v in human.data.vertices if any(x.group == g for x in v.groups)]
		return X[ids].mean(0) + shift

	points = {}
	for b in std["bones"]:
		for rule in (b["head_rule"], b["tail_rule"]):
			if rule.startswith("mpfb_joint:"):
				points[rule] = group_centre(rule.split(":", 1)[1])
			elif rule.startswith("mpfb_vertices:"):
				points[rule] = X[[int(i) for i in rule.split(":", 1)[1].split(",")]].mean(0) + shift
	where = {int(v): i for i, v in enumerate(mh)}
	W = np.zeros((len(mh), len(names)), np.float32)
	for group, pairs in weights["weights"].items():
		col = names.index(SOURCE.get(group, "neck_01"))
		for vert, w in pairs:
			if vert in where:
				W[where[vert], col] += w
	# MakeHuman's rig lays the jaw and lid groups over a full head group: Blender would then give the chin only
	# half to the jaw. The jaw and lids take their share from the head first.
	parts = [i for i, n in enumerate(names) if n == "jaw" or n.startswith("eyelid_")]
	h = names.index("head")
	W[:, h] *= 1.0 - np.clip(W[:, parts].sum(1), 0.0, 1.0)
	total = W.sum(1)
	print(f"[rig] {kind}: {int((total < 1e-6).sum())} vertices without a weight")
	W[total < 1e-6, names.index("head")] = 1.0
	W /= W.sum(1, keepdims=True)
	rules = sorted(points)
	np.savez_compressed(os.path.join(DATA, "face_rig", f"{kind}.npz"), bones=np.array(names), weights=W,
	                    rules=np.array(rules), points=np.array([points[r] for r in rules]), rest=H.astype(np.float32))
	print(f"[rig] {kind}: {len(mh)} vertices;", {n: int((W[:, i] > 0.001).sum()) for i, n in enumerate(names)})
	for r in rules:
		print("[rig]  ", r, np.round(points[r], 4))
