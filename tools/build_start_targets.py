# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Build the starting-shape data of Face-Off's two default heads (P2-05) from MakeHuman's targets, through MPFB.

Run with the owner's Blender, where MPFB and its MakeHuman targets are installed (so NOT --factory-startup):

    "C:\\Program Files\\Blender Foundation\\Blender 5.0\\blender.exe" -b -P tools/build_start_targets.py

Writes, beside the head files (which are only read, never written):

    faceoff/models/start_targets_male.npz, start_targets_female.npz
        per slider and side ("incr", and "decr" for a slider that goes both ways) two arrays:
        "<name>.<side>.i" the head's vertex numbers (uint16) and "<name>.<side>.d" their moves in metres
        (float32, the head's own coordinates) at the slider's full value
    faceoff/models/start_targets.json
        the sliders (name, plain label, group, least, most, shown in the panel or reached only by Guess from
        photos, the MakeHuman files each side is made of) and, per head, its vertex count and the mapping error

How: the default heads carry no MakeHuman vertex numbers (tools/build_default_heads.py cuts the body off and
deletes the mouth and nose cavities). This tool makes the same human again with the same macro values and finds,
for every vertex of the shipped head, the MakeHuman vertex at the same place (they are the same points; the
tool stops when any is further than 0.01 mm). A face target is then loaded through MPFB at full value and its
move read at those vertices; a left and a right target are added into one slider, so the two sides can never
be guessed apart. For Age, Weight, Muscle and Proportions the whole human is made again at the macro's two ends
and the difference to the default taken, less the head's mean move (a macro changes how tall the body is; the
head must stay where it stands).

Licence: MakeHuman's targets were released as CC0 by the MakeHuman project. MPFB itself (GPL) only runs here,
at build time; nothing of it is shipped. Nothing in the owner's Blender profile is written.
"""
import json
import os

import bpy
import numpy as np
from bl_ext.blender_org.mpfb.services import HumanService, LocationService, TargetService
from mathutils import kdtree

HERE = os.path.dirname(os.path.abspath(__file__))

# The macro values the heads were built with (tools/build_default_heads.py, KINDS; that script builds when it is
# imported, so they are repeated here). Were they to differ, the vertex match below would fail and say so.
_RACE = {"caucasian": 0.34, "african": 0.33, "asian": 0.33}
KINDS = {
	"male": {"macro": {"gender": 1.0, "age": 0.5, "muscle": 0.5, "weight": 0.5, "proportions": 0.5, "height": 0.5,
	                   "cupsize": 0.5, "firmness": 0.5, "race": dict(_RACE)}},
	"female": {"macro": {"gender": 0.0, "age": 0.5, "muscle": 0.5, "weight": 0.5, "proportions": 0.5, "height": 0.5,
	                     "cupsize": 0.5, "firmness": 0.5, "race": dict(_RACE)}},
}

OUT = os.path.join(os.path.dirname(HERE), "faceoff", "models")
TARGETS = LocationService.get_mpfb_data("targets")
MAP_LIMIT_MM = 0.01
SMALL = 2e-6              # metres: a vertex a target moves less than this is not stored

# MakeHuman's own sample points of a macro: the default heads stand at 0.5 of each
MACROS = [
	# name, label, tip, key in MPFB's macro dictionary, value at -1, value at +1
	("age", "Age", "Younger (towards a child of about ten) or older (towards ninety)", "age", 0.1875, 1.0),
	("weight", "Weight", "Thinner or heavier", "weight", 0.0, 1.0),
	("muscle", "Muscle", "Less or more muscle", "muscle", 0.0, 1.0),
	("proportions", "Proportions", "MakeHuman's body proportions, from uncommon to idealised", "proportions", 0.0, 1.0),
]

# The face sliders. (name, label, group, shown in the panel, decr files, incr files); a file is "folder/name"
# without ".target.gz"; "{s}" stands for l and r (both are added into the one slider). A slider with no decr
# file goes from 0 to 1. Ears: size and place only (shape-changing ear targets make pointed ears on noisy pins).


def pair(folder, stem, lo="decr", hi="incr"):
	return [f"{folder}/{stem}-{lo}"], [f"{folder}/{stem}-{hi}"]


def sides(folder, stem, lo="decr", hi="incr"):
	return [f"{folder}/{s}-{stem}-{lo}" for s in "lr"], [f"{folder}/{s}-{stem}-{hi}" for s in "lr"]


FACE = [
	("head_wider", "Head wider", "head", True, *pair("head", "head-scale-horiz")),
	("head_taller", "Head taller", "head", True, *pair("head", "head-scale-vert")),
	("head_deeper", "Head deeper", "head", True, *pair("head", "head-scale-depth")),
	("face_fuller", "Face fuller", "head", True, *pair("head", "head-fat")),
	("jaw_wider", "Jaw wider", "jaw", True, *pair("chin", "chin-bones")),
	("chin_wider", "Chin wider", "jaw", True, *pair("chin", "chin-width")),
	("chin_longer", "Chin longer", "jaw", True, *pair("chin", "chin-height")),
	("chin_forward", "Chin forward", "jaw", True, *pair("chin", "chin-prominent")),
	("nose_wider", "Nose wider", "nose", True, *pair("nose", "nose-scale-horiz")),
	("nose_longer", "Nose longer", "nose", True, *pair("nose", "nose-scale-vert")),
	("nose_forward", "Nose further out", "nose", True, *pair("nose", "nose-scale-depth")),
	("mouth_wider", "Mouth wider", "mouth", True, *pair("mouth", "mouth-scale-horiz")),
	("lips_fuller", "Lips fuller", "mouth", True, *pair("mouth", "mouth-scale-vert")),
	("mouth_higher", "Mouth higher", "mouth", True, *pair("mouth", "mouth-trans", "down", "up")),
	("eyes_larger", "Eyes larger", "eyes", True, *sides("eyes", "eye-scale")),
	("eyes_apart", "Eyes further apart", "eyes", True, *sides("eyes", "eye-trans", "in", "out")),
	("brows_higher", "Brows higher", "brows", True, *pair("eyebrows", "eyebrows-trans", "down", "up")),
	("cheekbones", "Cheekbones stronger", "cheeks", True, *sides("cheek", "cheek-bones")),
	("cheeks_fuller", "Cheeks fuller", "cheeks", True, *sides("cheek", "cheek-volume")),
	("ears_larger", "Ears larger", "ears", True, *sides("ears", "ear-scale")),
	# reached only by Guess from photos
	("head_back_deeper", "Back of the head deeper", "head", False, *pair("head", "head-back-scale-depth")),
	("head_oval", "Oval face", "head", False, [], ["head/head-oval"]),
	("head_round", "Round face", "head", False, [], ["head/head-round"]),
	("head_square", "Square face", "head", False, [], ["head/head-square"]),
	("head_rectangular", "Long face", "head", False, [], ["head/head-rectangular"]),
	("head_triangular", "Face wider below", "head", False, [], ["head/head-triangular"]),
	("head_inverted", "Face wider above", "head", False, [], ["head/head-invertedtriangular"]),
	("head_diamond", "Diamond face", "head", False, [], ["head/head-diamond"]),
	("jaw_forward", "Lower jaw forward", "jaw", False, *pair("chin", "chin-prognathism")),
	("jaw_lower", "Jaw corner lower", "jaw", False, *pair("chin", "chin-jaw-drop")),
	("nose_hump", "Nose hump", "nose", False, *pair("nose", "nose-hump")),
	("nose_tip_up", "Nose tip up", "nose", False, *pair("nose", "nose-point", "down", "up")),
	("nostrils_wider", "Nostrils wider", "nose", False, *pair("nose", "nose-nostrils-width")),
	("mouth_forward", "Mouth forward", "mouth", False, *pair("mouth", "mouth-trans", "backward", "forward")),
	("eyes_higher", "Eyes higher", "eyes", False, *sides("eyes", "eye-trans", "down", "up")),
	("brows_angle", "Brows slanted up", "brows", False, *pair("eyebrows", "eyebrows-angle", "down", "up")),
	("forehead_taller", "Forehead taller", "forehead", False, *pair("forehead", "forehead-scale-vert")),
	("forehead_forward", "Forehead forward", "forehead", False, *pair("forehead", "forehead-trans", "backward", "forward")),
	("temples_wider", "Temples wider", "forehead", False, *pair("forehead", "forehead-temple")),
	("ears_higher", "Ears higher", "ears", False, *sides("ears", "ear-trans", "down", "up")),
	("ears_back", "Ears further back", "ears", False, *sides("ears", "ear-trans", "forward", "backward")),
]


# A slider's range is -1 to 1 (0 to 1 without a decr file) unless it is here: at MakeHuman's full value these
# two turn a few faces of the default heads inside out (the nostrils' rim, the lips' inner edge), so they stop
# short of it (measured by tests/test_start_shape.py: no slider alone may fold the head).
RANGES = {"nose_forward": (-0.9, 1.0), "mouth_forward": (-1.0, 0.6)}


def log(*a):
	print("[start]", *a, flush=True)


def clear():
	for o in list(bpy.data.objects):
		bpy.data.objects.remove(o, do_unlink=True)
	for c in list(bpy.data.collections):
		bpy.data.collections.remove(c)
	bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)


def key_array(kb, n):
	co = np.empty(n * 3)
	kb.data.foreach_get("co", co)
	return co.reshape(n, 3)


def mixed(ob):
	"""The human's vertices with every target at its value (what baking the targets gives)."""
	me = ob.data
	n = len(me.vertices)
	base = key_array(me.shape_keys.reference_key, n)
	out = base.copy()
	for kb in me.shape_keys.key_blocks[1:]:
		if kb.value:
			out += kb.value * (key_array(kb, n) - base)
	return out


def human(macro):
	clear()
	return HumanService.create_human(macro_detail_dict=macro)


def head_rest(kind):
	"""The shipped head's rest positions, read from its file (the file is not written)."""
	path = os.path.join(OUT, f"default_head_{kind}.blend")
	with bpy.data.libraries.load(path, link=False) as (src, dst):
		dst.objects = ["FaceOff_Head"]
	ob = dst.objects[0]
	n = len(ob.data.vertices)
	X = key_array(ob.data.shape_keys.reference_key, n) if ob.data.shape_keys else None
	if X is None:
		X = np.empty(n * 3)
		ob.data.vertices.foreach_get("co", X)
		X = X.reshape(n, 3)
	M = np.array(ob.matrix_world)
	X = X @ M[:3, :3].T + M[:3, 3]
	me = ob.data
	bpy.data.objects.remove(ob, do_unlink=True)
	bpy.data.meshes.remove(me)
	return X


def match(H, B):
	"""For every head vertex the human's vertex at the same place, and how far apart they are."""
	kd = kdtree.KDTree(len(B))
	for i, p in enumerate(B):
		kd.insert(p, i)
	kd.balance()
	idx = np.empty(len(H), int)
	dist = np.empty(len(H))
	for i, p in enumerate(H):
		_, idx[i], dist[i] = kd.find(p)
	return idx, dist


def target_move(bm, files, idx):
	"""The summed move of these target files at full value, at the head's vertices."""
	n = len(bm.data.vertices)
	base = key_array(bm.data.shape_keys.reference_key, n)
	out = np.zeros((len(idx), 3))
	for f in files:
		path = os.path.join(TARGETS, *f.split("/")) + ".target.gz"
		if not os.path.exists(path):
			raise RuntimeError(f"MakeHuman target not found: {path}")
		name = "fo_" + os.path.basename(f)
		TargetService.load_target(bm, path, weight=0.0, name=name)
		kb = bm.data.shape_keys.key_blocks[name]
		out += (key_array(kb, n) - base)[idx]
		bm.shape_key_remove(kb)
	return out


def sparse(D):
	rows = np.where(np.abs(D).max(1) > SMALL)[0]
	return rows.astype(np.uint16), D[rows].astype(np.float32)


def build(kind, spec, sliders):
	H = head_rest(kind)
	bm = human(spec["macro"])
	B0 = mixed(bm)
	idx, dist = match(H, B0)
	err = float(dist.max()) * 1000
	log(f"{kind}: {len(H)} head vertices matched to MakeHuman's {len(B0)}; furthest {err:.6f} mm, "
	    f"mean {dist.mean() * 1000:.6f} mm, {len(set(idx.tolist()))} different vertices")
	if err > MAP_LIMIT_MM or len(set(idx.tolist())) != len(H):
		raise RuntimeError(f"{kind}: the head is not this human (a vertex is {err:.4f} mm from its match; limit {MAP_LIMIT_MM})")
	arrays, info = {}, {}

	def keep(name, side, D):
		i, d = sparse(D)
		arrays[f"{name}.{side}.i"], arrays[f"{name}.{side}.d"] = i, d
		info[f"{name}.{side}"] = {"verts": int(len(i)), "most_mm": round(float(np.linalg.norm(D, axis=1).max()) * 1000, 2)}

	for name, label, group, shown, lo, hi in FACE:
		if lo:
			keep(name, "decr", target_move(bm, lo, idx))
		keep(name, "incr", target_move(bm, hi, idx))
	# what stays put when a macro changes: the head's own middle (the mean of its vertices above the neck)
	up = H[:, 2] > H[:, 2].max() - 0.24
	for name, label, tip, key, least, most in MACROS:
		for side, value in (("decr", least), ("incr", most)):
			macro = {**spec["macro"], "race": dict(spec["macro"]["race"])}
			macro[key] = value
			D = mixed(human(macro))[idx] - H
			D -= D[up].mean(0)
			keep(name, side, D)
	clear()
	path = os.path.join(OUT, f"start_targets_{kind}.npz")
	np.savez_compressed(path, **arrays)
	log(f"{kind}: {len(arrays) // 2} target sides; wrote {path} ({os.path.getsize(path)} bytes)")
	return {"verts": int(len(H)), "file": os.path.basename(path), "map_error_mm": round(err, 6),
	        "map_error_mean_mm": round(float(dist.mean()) * 1000, 6), "sides": info}


def slider_list():
	out = []
	for name, label, tip, key, least, most in MACROS:
		out.append({"name": name, "label": label, "tip": tip, "group": "body", "least": -1.0, "most": 1.0, "shown": True,
		            "macro": True, "decr": [f"macrodetails ({key} {least})"], "incr": [f"macrodetails ({key} {most})"]})
	for name, label, group, shown, lo, hi in FACE:
		least, most = RANGES.get(name, (-1.0 if lo else 0.0, 1.0))
		out.append({"name": name, "label": label, "tip": "", "group": group, "least": least, "most": most,
		            "shown": bool(shown), "macro": False, "decr": [f + ".target.gz" for f in lo],
		            "incr": [f + ".target.gz" for f in hi]})
	return out


def main():
	sliders = slider_list()
	kinds = {kind: build(kind, spec, sliders) for kind, spec in KINDS.items()}
	doc = {"_about": "Face-Off's starting-shape sliders (P2-05): MakeHuman modelling targets (CC0) read at the "
	                 "vertices of the default heads. Written by tools/build_start_targets.py; read by "
	                 "faceoff/start_shape.py. The moves themselves are in start_targets_<kind>.npz.",
	       "version": 1, "licence": "CC0-1.0", "source": "MakeHuman targets as shipped with MPFB (data/targets)",
	       "groups": ["body", "head", "jaw", "nose", "mouth", "eyes", "brows", "cheeks", "forehead", "ears"],
	       "kinds": kinds, "sliders": sliders}
	path = os.path.join(OUT, "start_targets.json")
	with open(path, "w", encoding="utf-8", newline="\n") as f:
		json.dump(doc, f, indent=1)
		f.write("\n")
	log(f"{len(sliders)} sliders ({sum(1 for s in sliders if s['shown'])} shown); wrote {path}")
	log("done")


main()
