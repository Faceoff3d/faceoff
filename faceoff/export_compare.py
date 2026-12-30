# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Holds what an exported file was found to hold (export_check.py) against what it should hold (the "expect" block of
export_report.json). Plain Python, no bpy and no numpy: the export's own check (export_presets.verify, in Blender) and
`cli.py check` (system Python) both use it.

    compare(expect, found, ext, target="")  -> [problems in words]; empty when the file holds what it should
"""

# what must hold after re-import: positions in millimetres, the bounding box in per cent of its longest side
LIMITS = {"basis_err_max_mm": 0.1, "shape_err_max_mm": 0.1, "bbox_err_pct": 1.0}
CLIP_SLACK_S = 1.0 / 30 + 1e-3      # one frame
PEAK_SLACK = 0.02                   # how far a shape's largest value in a clip may be off


def bones_problems(want, got):
	if got == want:
		return []
	missing = sorted(set(want) - set(got))
	extra = sorted(set(got) - set(want))
	moved = sorted(f"{b} under {got[b] or 'nothing'}" for b in set(want) & set(got) if want[b] != got[b])
	words = [f"missing {', '.join(missing)}"] if missing else []
	words += [f"not expected {', '.join(extra)}"] if extra else []
	words += [f"wrong parent: {', '.join(moved)}"] if moved else []
	return ["bones differ: " + "; ".join(words)]


def clips_problems(want, got):
	out = []
	missing = sorted(set(want) - set(got))
	extra = sorted(set(got) - set(want))
	if missing:
		out.append(f"face clips missing: {', '.join(missing)}")
	if extra:
		out.append(f"face clips that should not be there: {', '.join(extra)}")
	for name in sorted(set(want) & set(got)):
		w, g = want[name], got[name]
		if abs(g["seconds"] - w["seconds"]) > CLIP_SLACK_S:
			out.append(f"clip {name} is {g['seconds']:.2f} s long, expected {w['seconds']:.2f} s")
		wp, gp = w.get("peaks", {}), g.get("peaks")
		if gp is None:
			continue
		off = sorted(s for s in set(wp) | set(gp) if abs(wp.get(s, 0.0) - gp.get(s, 0.0)) > PEAK_SLACK)
		if off:
			s = off[0]
			out.append(f"clip {name} moves {len(off)} shape(s) wrongly, e.g. {s}: {gp.get(s, 0.0):.2f}, "
			           f"expected {wp.get(s, 0.0):.2f}")
	return out


def size_problems(want_m, got_cm, what):
	"""want_m: the expected box in metres; got_cm: the box found, in centimetres, in any axis order."""
	want = sorted(v * 100 for v in want_m)
	got = sorted(got_cm)
	err = max(abs(a - b) for a, b in zip(want, got)) / max(want[-1], 1e-9) * 100
	if err <= LIMITS["bbox_err_pct"]:
		return []
	return [f"{what} is {got[-1]:.1f} cm at its longest, expected {want[-1]:.1f} cm"]


def compare(expect, found, ext, target=""):
	if "error" in found:
		return [found["error"]]
	out = []
	for k, lim in LIMITS.items():
		if k == "shape_err_max_mm" and ext == ".obj":
			continue
		if found.get(k, 0) > lim:
			out.append(f"{k} is {found[k]}, limit {lim}")
	if found.get("triangles") != expect["triangles"]:
		out.append(f"{found.get('triangles')} triangles, expected {expect['triangles']}")
	if found.get("bbox_m"):
		out += size_problems(expect["bbox_m"], [v * 100 for v in found["bbox_m"]], "the head")
	if expect.get("pictures") and ext != ".blend" and not found.get("images"):
		out.append("no texture picture arrived")
	if ext != ".obj":
		got = found.get("shape_keys", [])
		names = [k for k in got if k in set(expect["shapes"])]
		if names != expect["shapes"]:
			lost = [k for k in expect["shapes"] if k not in got]
			out.append(f"shape keys differ ({len(names)} of {len(expect['shapes'])}, order or names"
			           + (f"; missing {', '.join(lost[:4])}" if lost else "") + ")")
		for k, v in expect.get("shape_disp_mm", {}).items():
			g = found.get("shape_disp_mm", {}).get(k)
			if g is not None and abs(g - v) > LIMITS["shape_err_max_mm"]:
				out.append(f"shape {k} moves {g} mm, expected {v} mm")
				break
		out += bones_problems(expect.get("bones", {}), found.get("bones", {}))
		out += clips_problems(expect.get("clips", {}), found.get("clips", {}))
	fbx = found.get("fbx")
	if fbx:
		out += size_problems(expect["bbox_m"], fbx["size_cm"], "the head in the file (with its units and scales)")
		if target == "unreal_fbx" and (abs(fbx["unit_cm"] - 1) > 1e-4 or fbx["scaled_nodes"]):
			out.append(f"not written in centimetres with every node at scale 1 (unit {fbx['unit_cm']} cm, scaled: "
			           f"{', '.join(fbx['scaled_nodes'][:3]) or 'none'}): Unreal would give it a root bone that is not 1")
	return out
