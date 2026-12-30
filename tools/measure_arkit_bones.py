# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Write faceoff/data/arkit_bone_map.json (P8-04): how far the jaw and lid bones turn for an ARKit value of 1,
measured on each default head's own shapes. The default heads have no teeth, so the jaw is measured on the
skin the jaw bone weighs most; the residual says how far a rigid jaw is from that skin shape.

    blender.exe -b --factory-startup -P tools/measure_arkit_bones.py
"""
import json
import os
import sys

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from faceoff import eyes as EY  # noqa: E402
from faceoff import face_pose as P  # noqa: E402
from faceoff import rig as R  # noqa: E402


def read(kb, n):
	co = np.empty(n * 3)
	kb.data.foreach_get("co", co)
	return co.reshape(n, 3)


def rot_x(a):
	return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def fit_x(A, B, pivot, w):
	"""Best turn about the left-right axis through pivot, then a move in y and z (mirror-symmetric shapes)."""
	a, b = A - pivot, B - pivot
	ma, mb = (w[:, None] * a).sum(0) / w.sum(), (w[:, None] * b).sum(0) / w.sum()
	p, q = (a - ma)[:, 1:], (b - mb)[:, 1:]
	ang = np.arctan2((w * (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])).sum(), (w * (p * q).sum(1)).sum())
	move = mb - rot_x(ang) @ ma
	move[0] = 0.0
	res = np.linalg.norm(a @ rot_x(ang).T + move - b, axis=1)
	return float(ang), move, float(np.sqrt((w * res ** 2).sum() / w.sum()))


def rigid_move(A, B, w):
	return (w[:, None] * (B - A)).sum(0) / w.sum()


out = {"version": 1, "heads": {}}
for kind in ("male", "female"):
	with bpy.data.libraries.load(os.path.join(ROOT, "faceoff", "models", f"default_head_{kind}.blend")) as (src, dst):
		dst.objects = ["FaceOff_Head"]
	me = dst.objects[0].data
	n = len(me.vertices)
	d = R.stored(kind)
	keys = me.shape_keys.key_blocks
	base = read(keys[0], n)
	W = {name: d["weights"][:, i].astype(float) for i, name in enumerate(d["bones"])}
	jaw = np.where(W["jaw"] > 0.8, W["jaw"], 0.0)
	head = {"jaw": {}, "lids": {}, "eyes": {k.lower() + "_deg": EY.KEY_ANGLE[k] for k in ("In", "Out", "Up", "Down")},
	        "residual_mm": {}, "jaw_vertices": int((jaw > 0).sum())}
	pivot = d["points"]["mpfb_joint:joint-mouth"]
	for key in P.JAW_KEYS:
		K = read(keys[key], n)
		if key == "jawOpen":
			ang, move, res = fit_x(base, K, pivot, jaw)
			head["jaw"][key] = {"turn": [round(ang, 6), 0.0, 0.0], "move": [round(float(v), 6) for v in move]}
		else:                                  # sideways and forward are mostly slides: a move, no turn
			move = rigid_move(base, K, jaw)
			res = float(np.sqrt((jaw * np.linalg.norm(base + move - K, axis=1) ** 2).sum() / jaw.sum()))
			head["jaw"][key] = {"turn": [0.0, 0.0, 0.0], "move": [round(float(v), 6) for v in move]}
		head["residual_mm"][key] = round(res * 1000, 3)
	for lid in ("upper", "lower"):
		for side, name in (("l", "Left"), ("r", "Right")):
			bone = f"eyelid_{lid}_{side}"
			K = read(keys["eyeBlink" + name], n)
			w = np.where(W[bone] > 0.5, W[bone], 0.0)
			s = side
			centre = 0.5 * (d["points"][f"mpfb_joint:joint-{s}-upperlid"] + d["points"][f"mpfb_joint:joint-{s}-lowerlid"])
			centre = centre + np.array([0.0, 0.012, 0.0])
			a, b = (base - centre)[:, 1:], (K - centre)[:, 1:]
			ang = float(np.arctan2((w * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum(), (w * (a * b).sum(1)).sum()))
			head["lids"][bone] = round(ang, 6)
	out["heads"][kind] = head
	print("[map]", kind, json.dumps(head))
with open(P.MAP, "w", encoding="utf-8") as f:
	json.dump(out, f, indent=1)
