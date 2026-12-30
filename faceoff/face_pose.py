# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""ARKit values -> face bone turns (P8-04). Pure Python and numpy, no bpy: Blender, the tests and the engine
scripts all read the same numbers from data/arkit_bone_map.json.

World axes: the face looks along -Y, +X is the character's left, +Z is up. A turn is a rotation vector
(radians) about the bone's head, a move is metres.
"""
import json
import math
import os

MAP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "arkit_bone_map.json")
JAW_KEYS = ("jawOpen", "jawLeft", "jawRight", "jawForward")


def load_map(kind="male", path=MAP):
	with open(path, encoding="utf-8") as f:
		d = json.load(f)
	return d["heads"].get(kind) or d["heads"]["male"]


def bone_pose_from_values(values, mapping, eyes=True, lids=False):
	"""{bone: (turn (3,), move (3,))} for a dict of ARKit values."""
	v = lambda k: float(values.get(k, 0.0))      # noqa: E731
	out = {}
	turn, move = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
	for key in JAW_KEYS:
		m = mapping["jaw"][key]
		for i in range(3):
			turn[i] += v(key) * m["turn"][i]
			move[i] += v(key) * m["move"][i]
	out["jaw"] = (turn, move)
	if eyes:
		K = mapping["eyes"]
		for side, name, sign in (("l", "Left", 1.0), ("r", "Right", -1.0)):
			yaw = sign * (v("eyeLookOut" + name) * K["out_deg"] - v("eyeLookIn" + name) * K["in_deg"])
			pitch = v("eyeLookUp" + name) * K["up_deg"] - v("eyeLookDown" + name) * K["down_deg"]
			out["eye_" + side] = ([-math.radians(pitch), 0.0, math.radians(yaw)], [0.0, 0.0, 0.0])
	if lids:
		for side, name in (("l", "Left"), ("r", "Right")):
			for lid in ("upper", "lower"):
				bone = f"eyelid_{lid}_{side}"
				out[bone] = ([v("eyeBlink" + name) * mapping["lids"][bone], 0.0, 0.0], [0.0, 0.0, 0.0])
	return out
