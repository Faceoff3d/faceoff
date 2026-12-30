# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Survey of MPFB's rigs for the face skeleton standard (P8-01). System Python, read only.

    python -I tools/survey_mpfb_rigs.py [--mpfb <MPFB data folder>] [--out docs/mpfb_rig_survey.md]

Reads MPFB's rig and weight files (standard/rig.default.json, rig.game_engine.json, rig.mixamo_unity.json,
rigify/rig.human.json and the weights beside them; MPFB ships Rigify weights only as weights.human_toes.json,
which is read for rig.human, whose face is the same) and its base mesh (3dobjs/base.obj, the joint cubes in
mesh_metadata/basemesh_vertex_groups.json) and writes a Markdown report: bone counts, the bones under the head
with their parents and how each end is placed (CUBE with the cube's name, VERTEX, MEAN of n vertices), weighted
vertex counts, and which bones carry weight in the face, with the licence fields of the weight files.

"The face" here is the skin of MakeHuman's body mesh above the mouth joint cube (`joint-mouth`) and in front of
the ear joint plane: brows, lids, nose, cheeks and upper lip; "the head" is all the skin the default rig's `head`
bone and the bones under it weight.
"""
import argparse
import json
import os

DEFAULT = os.path.join(os.environ.get("APPDATA", ""), "Blender Foundation", "Blender", "5.0", "extensions",
                       "blender_org", "mpfb", "data")
RIGS = (("default", "standard/rig.default.json", "standard/weights.default.json"),
        ("game_engine", "standard/rig.game_engine.json", "standard/weights.game_engine.json"),
        ("mixamo_unity", "standard/rig.mixamo_unity.json", "standard/weights.mixamo_unity.json"),
        ("rigify human", "rigify/rig.human.json", "rigify/weights.human_toes.json"))
HEAD_NAMES = ("head", "Head", "mixamorig:Head", "spine.006", "DEF-spine.006", "ORG-spine.006")


def load(path):
	with open(path, encoding="utf-8") as f:
		return json.load(f)


def base_mesh(folder):
	"""(vertex positions of base.obj, MakeHuman's Y-up), joint cube centres, the body's vertex range."""
	V = []
	with open(os.path.join(folder, "3dobjs", "base.obj"), encoding="utf-8") as f:
		for line in f:
			if line.startswith("v "):
				V.append([float(x) for x in line.split()[1:4]])
	groups = load(os.path.join(folder, "mesh_metadata", "basemesh_vertex_groups.json"))
	cubes = {}
	for name, ranges in groups.items():
		if name.startswith("joint-"):
			idx = [i for a, b in ranges for i in range(a, b + 1)]
			cubes[name] = [sum(V[i][k] for i in idx) / len(idx) for k in range(3)]
	body = [i for a, b in groups["body"] for i in range(a, b + 1)]
	return V, cubes, body


def end_text(end):
	s = end.get("strategy")
	if s == "CUBE":
		return f"CUBE `{end.get('cube_name')}`"
	if s == "VERTEX":
		return f"VERTEX {end.get('vertex_index')}"
	if s == "MEAN":
		return f"MEAN of {len(end.get('vertex_indices') or [])}"
	return s or "?"


def under(rig, top):
	"""The bones below `top`, parents before children."""
	out, todo = [], [top]
	while todo:
		p = todo.pop(0)
		kids = sorted(n for n, b in rig.items() if b.get("parent") == p)
		out += kids
		todo += kids
	return out


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--mpfb", default=DEFAULT)
	ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
	                                              "docs", "mpfb_rig_survey.md"))
	a = ap.parse_args()
	folder = a.mpfb
	manifest = os.path.join(os.path.dirname(folder), "blender_manifest.toml")
	version = "?"
	if os.path.exists(manifest):
		for line in open(manifest, encoding="utf-8"):
			if line.startswith("version"):
				version = line.split("=")[1].strip().strip('"')
	V, cubes, body = base_mesh(folder)
	body_set = set(body)
	rigs = {name: load(os.path.join(folder, "rigs", r)) for name, r, _w in RIGS}
	rigs = {name: r["bones"] if "bones" in r else r for name, r in rigs.items()}      # Rigify keeps them one level down
	weights = {name: load(os.path.join(folder, "rigs", w)) if w and os.path.exists(os.path.join(folder, "rigs", w))
	           else None for name, _r, w in RIGS}
	# the head: what the default rig's head and the bones under it weight; the face: its front part above the mouth
	dw = weights["default"]["weights"]
	head_bones = ["head"] + under(rigs["default"], "head")
	head_set = {int(i) for b in head_bones for i, w in dw.get(b, []) if w > 0} & body_set
	mouth_y = cubes["joint-mouth"][1]
	ear_z = (cubes["joint-l-eye"][2] + cubes["joint-head"][2]) / 2       # MakeHuman: +Z forward, +Y up
	face = {i for i in head_set if V[i][1] > mouth_y and V[i][2] > ear_z}
	out = ["# MPFB rig survey (P8-01)", "",
	       f"Written by `tools/survey_mpfb_rigs.py` from MPFB {version} (`{folder}`). MPFB's code is GPL-3.0-or-later;"
	       " its weight files carry the licence fields shown below. Re-run the script to refresh this page.", "",
	       f"Base mesh: {len(V):,} vertices in `3dobjs/base.obj`, {len(body):,} of them the body (the rest are helpers)."
	       f" The head (skin weighted by the default rig's `head` and the bones under it): {len(head_set):,} vertices."
	       f" The face (that skin above the `joint-mouth` cube and in front of the eyes' joint plane):"
	       f" {len(face):,} vertices.", ""]
	out += ["## Summary", "", "| Rig | Bones | Bones under the head | Of those weighted | Bones weighting the face "
	        "(vertices; the largest weight when under 0.5) | Weights licence |", "|---|---|---|---|---|---|"]
	detail = []
	for name, _r, wfile in RIGS:
		rig = rigs[name]
		top = next((h for h in HEAD_NAMES if h in rig), None)
		below = under(rig, top) if top else []
		W = (weights[name] or {}).get("weights", {})
		counted = {b: len([1 for i, w in W.get(b, []) if w > 0]) for b in rig}
		in_face = {b: len([1 for i, w in W.get(b, []) if w > 0 and int(i) in face]) for b in rig}
		top_w = {b: max([w for i, w in W.get(b, []) if int(i) in face], default=0.0) for b in rig}
		face_bones = ", ".join(f"`{b}` ({n:,}" + (f", at most {top_w[b]:.2f})" if top_w[b] < 0.5 else ")")
		                       for b, n in sorted(in_face.items(), key=lambda x: -x[1]) if n)
		lic = (weights[name] or {}).get("license", "no weight file")
		out.append(f"| `{name}` | {len(rig)} | {len(below)} (under `{top}`) | "
		           f"{sum(1 for b in below if counted.get(b))} | {face_bones or 'none'} | {lic} |")
		detail += [f"## `{name}`", "",
		           f"`{_r}`" + (f", weights `{wfile}` (licence {lic}, copyright field: "
		                       f"\"{(weights[name] or {}).get('copyright', '')}\")" if weights[name] else
		                       ", no weight file in MPFB for this rig"),
		           "", f"{len(rig)} bones. The head bone `{top}` weights {counted.get(top, 0):,} vertices, "
		           f"{in_face.get(top, 0):,} of them in the face.", "",
		           "| Bone | Parent | Head | Tail | Weighted vertices | In the face |", "|---|---|---|---|---|---|"]
		for b in [top] + below:
			bone = rig[b]
			detail.append(f"| `{b}` | `{bone.get('parent') or '-'}` | {end_text(bone.get('head', {}))} | "
			              f"{end_text(bone.get('tail', {}))} | {counted.get(b, 0):,} | {in_face.get(b, 0):,} |")
		detail.append("")
	out += ["", "Face-Off's standard (`faceoff/data/face_skeleton.json`) takes its joint points from the cubes named "
	        "above and its weights from `weights.mixamo_unity.json` (CC0), the one set with exactly a head, a jaw, two "
	        "eyes and four lids in the face (`tools/build_face_rig_data.py`).", ""]
	text = "\n".join(out + detail)
	with open(a.out, "w", encoding="utf-8") as f:
		f.write(text)
	print(f"wrote {a.out}")
	for line in out[out.index("## Summary"):]:
		print(line)


if __name__ == "__main__":
	main()
