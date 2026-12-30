# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Export presets and validation (P5-06).

    PRESETS                    the built-in presets: id -> {label, target, file kind, options...}
    job_for(preset, name, out) an ExportJob for a preset
    job_from_values(values)    an ExportJob for a user's own preset (kept by presets.py, kind "export")
    verify(res, job, expected) re-imports every exported mesh file in a fresh Blender (export_check.py) and holds
                               the numbers against the export's "expect" block (export_compare.py); the outcome goes
                               into res.checks and export_report.json
"""
import json
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

from . import blender_run as BR
from . import export_compare as C
from . import export_core as X

PRESETS = {
	"metahuman": {"label": "MetaHuman (Unreal 5.8)", "target": "metahuman", "kind": "metahuman",
	              "note": "Head and skin for MetaHuman Creator. Needs UE 5.8."},
	"godot4": {"label": "Godot 4 (GLB)", "target": "godot", "kind": "glb",
	           "note": "One GLB with the 52 expressions as blend shapes. Drag it into a Godot 4 project."},
	"unreal5_fbx": {"label": "Unreal Engine 5 (FBX)", "target": "unreal_fbx", "kind": "fbx",
	                "note": "Skeletal mesh with morph targets, in centimetres, and a setup script."},
	"unreal5_gltf": {"label": "Unreal Engine 5 (glTF)", "target": "unreal_gltf", "kind": "glb",
	                 "note": "One binary glTF, everything joined into one mesh."},
	"fbx_games": {"label": "FBX for games", "target": "fbx", "kind": "fbx",
	              "note": "Head with all expressions, set up like the usual FBX for games."},
	"glb": {"label": "GLB", "target": "glb", "kind": "glb", "note": "One binary glTF file."},
	"obj": {"label": "OBJ (neutral head)", "target": "obj", "kind": "obj", "note": "Geometry and textures only."},
}
LIMITS = C.LIMITS      # what must hold after re-import: see export_compare.py


def job_for(preset, name="", out_dir="", **kw):
	p = PRESETS[preset]
	opts = dict(kw.pop("options", {}))
	if preset == "obj":
		opts.setdefault("per_expression", False)
	if preset == "metahuman":
		kw["verify"] = False             # the files follow MetaHuman's layout, not the head's: nothing to compare
		kw["expressions"] = False        # MetaHuman brings its own face rig; the head goes over at rest
		kw["clips"] = None
		kw["parts"] = ("head",)       # the eyeballs are read from the session: all of them, not one per part
	d = dict(target=p["target"], name=name, out_dir=out_dir, options=opts, verify=False)
	d.update(kw)
	return X.ExportJob.from_dict(d)


# the choices a user preset holds (an "export" preset of presets.py); "preset" is one of the built-in ids above
PRESET_KEYS = ("preset", "expressions", "clips", "textures", "verify", "texture_size", "jpeg", "eye_movement", "hair_lods",
               "godot_check", "per_expression", "eye_details", "eye_texture_size", "scripts")


def job_from_values(values, name="", out_dir=""):
	"""An ExportJob from a user preset's values (missing ones take the built-in preset's own way). An older preset that
	held only a folder, or a saved ExportJob (schema 0: {"target": ...}), is read too."""
	v = dict(values or {})
	preset = v.get("preset")
	if preset not in PRESETS:
		preset = next((k for k, p in PRESETS.items() if p["target"] == v.get("target")), "godot4")
	options = {k: v[k] for k in ("godot_check", "per_expression") if v.get(k)}
	if v.get("jpeg"):
		options["format"] = "jpeg"
	clips = v.get("clips")
	kw = {"expressions": bool(v.get("expressions", True)), "textures": bool(v.get("textures", True)),
	      "clips": clips if isinstance(clips, dict) else "default" if clips else None,
	      "verify": bool(v.get("verify", True)), "texture_size": int(v.get("texture_size") or 0),
	      "eye_movement": str(v.get("eye_movement") or ""), "options": options}
	if v.get("scripts") is False:
		options["scripts"] = False
	if isinstance(v.get("eye_details"), bool):
		kw["eye_details"] = v["eye_details"]
	if v.get("eye_texture_size"):
		kw["eye_texture_size"] = int(v["eye_texture_size"])
	if isinstance(v.get("hair_lods"), bool):
		kw["hair_lods"] = v["hair_lods"]
	return job_for(preset, name=name, out_dir=out_dir or v.get("output_dir", ""), **kw)


def _mesh_files(res):
	return [f for f in res.files if f.lower().endswith((".glb", ".gltf", ".fbx", ".obj", ".blend"))
	        and os.path.basename(os.path.dirname(f)) != "expressions" and f not in res.extra_meshes]


def run_check(path, npz, tmp, timeout=120):
	"""export_check.py on one file in a fresh background Blender; returns its report ({"error": ...} when it could not)."""
	import bpy
	out = os.path.join(tmp, os.path.basename(path) + ".json")
	script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "export_check.py")
	try:
		subprocess.run(BR.command(bpy.app.binary_path, None, script, path)[:-1] + [path, npz, out],
		               capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
	except (OSError, subprocess.TimeoutExpired):
		pass                      # the files are written; only the check did not finish
	if not os.path.exists(out):
		return {"error": "the check did not finish"}
	with open(out, encoding="utf-8") as f:
		return json.load(f)


def verify(res, job, expected, timeout=120):
	"""Check every mesh file the export wrote by importing it into a fresh background Blender: positions, triangles,
	size, shape names and how far they move, bones, face clips with their lengths and what they move, textures. With
	options["godot_check"], GLB and FBX files are also imported by Godot."""
	from . import export_godot as G
	t0 = time.time()
	head = expected["head"]
	expect = res.expect
	tmp = tempfile.mkdtemp(prefix="faceoff_check_")
	problems, per_file, godot = [], {}, {}
	try:
		npz = os.path.join(tmp, "expected.npz")
		# the check looks at where the imported points stand, so a head the owner moved, turned or scaled is
		# compared where it stands
		M = np.array(head.get("matrix", np.eye(4)), dtype=np.float64)

		def placed(co):
			return np.asarray(co, np.float64) @ M[:3, :3].T + M[:3, 3]

		np.savez(npz, head_basis=placed(head["basis"]), **{"key_" + k: placed(v) for k, v in head["keys"].items()})
		for f in _mesh_files(res):
			base = os.path.basename(f)
			r = per_file[base] = run_check(f, npz, tmp, timeout)
			ext = os.path.splitext(f)[1].lower()
			problems += [f"{base}: {p}" for p in C.compare(expect, r, ext, job.target)]
			if "unit_scale" in r and not (0.99 < r["unit_scale"] < 1.01 or 99 < r["unit_scale"] < 101):
				problems.append(f"{base}: unexpected scale {r['unit_scale']}")
			if job.options.get("godot_check") and ext in (".glb", ".gltf", ".fbx"):
				jaw = placed(head["keys"]["jawOpen"]) if "jawOpen" in head["keys"] else None
				found, num = G.compare_in_godot(f, expect, placed(head["basis"]), jaw)
				godot[base] = num
				problems += [f"{base} in Godot: {p}" for p in found]
				if "unverified" in num:
					res.warnings.append(f"{base} was not checked in Godot: {num['unverified']}.")
		# the hair files hang on the head's skeleton: their bones must be the same
		empty = os.path.join(tmp, "none.npz")
		np.savez(empty, bbox=np.array(expect["bbox_m"]))
		for f in res.extra_meshes:
			base = os.path.basename(f)
			r = per_file[base] = run_check(f, empty, tmp, timeout)
			found = [r["error"]] if "error" in r else C.bones_problems(expect["bones"], r.get("bones", {}))
			problems += [f"{base}: {p}" for p in found]
		problems += [f"{os.path.basename(f)} is missing" for f in res.files if not os.path.exists(f)]
	finally:
		shutil.rmtree(tmp, ignore_errors=True)
	res.checks = {"ok": not problems, "problems": problems, "files": per_file, "seconds": round(time.time() - t0, 1)}
	if godot:
		res.checks["godot"] = godot
	return res.checks
