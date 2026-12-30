# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The face skeleton standard (P8-01): faceoff/data/face_skeleton.json. Pure Python, no bpy."""
import json
import os

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "face_skeleton.json")
ENGINES = ("godot", "mixamo", "mpfb_default", "unreal")


def load_standard(path=PATH):
	with open(path, encoding="utf-8") as f:
		return json.load(f)


def bones_for_tier(tier, standard=None):
	"""The tier's bones, parents before their children."""
	s = standard or load_standard()
	if tier not in s["tiers"]:
		raise ValueError(f"unknown tier {tier!r}")
	allowed = s["tiers"][:s["tiers"].index(tier) + 1]
	return [b for b in s["bones"] if b["tier"] in allowed]


def alias(bone, engine, standard=None):
	"""The bone's name in an engine, or None when that engine has no such bone."""
	for b in (standard or load_standard())["bones"]:
		if b["name"] == bone:
			return b["aliases"][engine]
	raise ValueError(f"unknown bone {bone!r}")


def validate_standard(standard=None):
	"""A list of what is wrong, in plain words (empty = sound)."""
	s = standard or load_standard()
	bones = {b["name"]: b for b in s["bones"]}
	out = []
	if len(bones) != len(s["bones"]):
		out.append("two bones have the same name")
	for name, b in bones.items():
		if b["parent"] is not None and b["parent"] not in bones:
			out.append(f"{name}: its parent {b['parent']} does not exist")
		m = b["mirror_of"]
		if m is not None and (m not in bones or bones[m]["mirror_of"] != name):
			out.append(f"{name}: its mirror partner {m} does not point back")
		if m is None and name.endswith(("_l", "_r")):
			out.append(f"{name}: a left or right bone with no mirror partner")
		if b["tier"] not in s["tiers"]:
			out.append(f"{name}: unknown tier {b['tier']}")
		seen, p = {name}, b["parent"]
		while p in bones:
			if p in seen:
				out.append(f"{name}: its parents go round in a circle")
				break
			seen.add(p)
			p = bones[p]["parent"]
	return out
