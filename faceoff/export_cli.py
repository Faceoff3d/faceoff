# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Command line for the export (system Python), called from cli.py:

    python -I faceoff/cli.py export --session <dir>/session.json --preset godot4 --out <dir> [--name N]
                                    [--no-expressions] [--clips] [--no-textures] [--no-verify] [--per-expression]
                                    [--texture-size PX] [--jpeg] [--eyes bones|shapes] [--no-hair-lods]
                                    [--godot-check] [--list]
    python -I faceoff/cli.py check --file <exported file> [--expect export_report.json]

export starts Blender without a window on the session's .blend (the fitted head), runs the export core there and prints
the result line. The owner's .blend is only read. --preset is a built-in one or the name of one you saved in the panel.
check holds a file exported earlier against the report written beside it: it opens the file in an empty Blender and
compares triangles, size, shape names and movement, bones, face clips and textures, and looks for the report's files.
Exit code 1 when the export or a check failed.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_run  # noqa: E402
import export_compare  # noqa: E402
PRESET_IDS = ("metahuman", "godot4", "unreal5_fbx", "unreal5_gltf", "fbx_games", "glb", "obj")


def add_arguments(sub):
	e = sub.add_parser("export", help="export the fitted character for a game engine")
	e.add_argument("--session", help="session.json of the fit")
	e.add_argument("--preset", default="godot4", help=", ".join(PRESET_IDS) + ", or one you saved in the panel")
	e.add_argument("--out", help="folder for the files")
	e.add_argument("--name")
	e.add_argument("--no-expressions", action="store_true")
	e.add_argument("--clips", action="store_true", help="add three short face clips")
	e.add_argument("--no-textures", action="store_true")
	e.add_argument("--no-verify", action="store_true")
	e.add_argument("--per-expression", action="store_true", help="OBJ: one file per expression")
	e.add_argument("--texture-size", type=int, choices=(512, 1024, 2048, 4096), help="resize the textures")
	e.add_argument("--jpeg", action="store_true", help="colour textures as JPEG (those with transparency stay PNG)")
	e.add_argument("--eyes", choices=("bones", "shapes"), help="turn the eyeballs by bones or by eyeLook shapes")
	e.add_argument("--no-eye-details", action="store_true", help="eyeballs only: no lashes, lid edges or linings")
	e.add_argument("--eye-texture-size", type=int, choices=(256, 512, 1024, 2048), help="width of the iris picture")
	e.add_argument("--no-scripts", action="store_true", help="Godot: only the GLB, without the eye and import scripts")
	e.add_argument("--no-hair-lods", action="store_true", help="only the hair level shown in Blender")
	e.add_argument("--godot-check", action="store_true", help="also import the GLB or FBX in Godot and compare")
	e.add_argument("--list", action="store_true", help="list the presets")
	e.add_argument("--engine", help="MetaHuman: the Unreal Engine 5.8 folder (found by itself when not given)")
	c = sub.add_parser("check", help="check a file exported earlier against its export_report.json")
	c.add_argument("--file", required=True)
	c.add_argument("--expect", help="the report (default: export_report.json beside the file)")
	return e


def overrides(a):
	"""The choices given on the command line, as preset values: only what was asked for, so that a preset of the
	user's own keeps the rest."""
	v = {}
	for flag, key, value in (("no_expressions", "expressions", False), ("clips", "clips", True),
	                         ("no_textures", "textures", False), ("no_verify", "verify", False),
	                         ("per_expression", "per_expression", True), ("jpeg", "jpeg", True),
	                         ("no_eye_details", "eye_details", False), ("no_scripts", "scripts", False),
	                         ("no_hair_lods", "hair_lods", False), ("godot_check", "godot_check", True)):
		if getattr(a, flag):
			v[key] = value
	if a.texture_size:
		v["texture_size"] = a.texture_size
	if a.eye_texture_size:
		v["eye_texture_size"] = a.eye_texture_size
	if a.eyes:
		v["eye_movement"] = a.eyes
	return v


def check(a, blender_exe):
	import numpy as np
	path = os.path.abspath(a.file)
	report = os.path.abspath(a.expect or os.path.join(os.path.dirname(path), "export_report.json"))
	for p in (path, report):
		if not os.path.isfile(p):
			sys.exit(f"not found: {p}")
	with open(report, encoding="utf-8") as f:
		rep = json.load(f)
	expect = rep.get("expect")
	if not expect:
		sys.exit(f"{report} does not say what the files should hold (it was written by an older Face-Off): export again")
	folder = os.path.dirname(report)
	problems = [f"{n} is missing" for n in rep.get("file_list", []) if not os.path.exists(os.path.join(folder, n))]
	with tempfile.TemporaryDirectory(prefix="faceoff_check_") as tmp:
		npz, out = os.path.join(tmp, "expected.npz"), os.path.join(tmp, "found.json")
		np.savez(npz, bbox=np.array(expect["bbox_m"]))
		cmd = blender_run.command(blender_exe, None, os.path.join(HERE, "export_check.py"), path)[:-1] + [path, npz, out]
		try:
			subprocess.run(cmd, capture_output=True, timeout=300, stdin=subprocess.DEVNULL)
			with open(out, encoding="utf-8") as f:
				found = json.load(f)
		except (OSError, subprocess.TimeoutExpired, ValueError):
			found = {"error": "Blender did not finish the check"}
	base = os.path.basename(path)
	if base in rep.get("extra_meshes", []):          # a hair file: only its bones have to be the head's
		problems += [found["error"]] if "error" in found else \
			export_compare.bones_problems(expect["bones"], found.get("bones", {}))
	else:
		problems += export_compare.compare(expect, found, os.path.splitext(path)[1].lower(), rep.get("target", ""))
	for p in problems:
		print("FAIL", p)
	if not problems:
		print(f"PASS {base}: {len(found.get('shape_keys', [])) - 1 if found.get('shape_keys') else 0} shapes, "
		      f"{len(found.get('bones', {}))} bones, {len(found.get('clips', {}))} clips, "
		      f"{max(found.get('bbox_m', [0])) * 100:.1f} cm at its longest")
	return 1 if problems else 0


def run(a, blender_exe, read_session):
	if a.cmd == "check":
		return check(a, blender_exe)
	if a.list:
		for k in PRESET_IDS:
			print(k)
		return 0
	if not a.session or not a.out:
		sys.exit("export needs --session and --out")
	sess = read_session(a.session)
	out = os.path.abspath(a.out)
	os.makedirs(out, exist_ok=True)
	values = overrides(a)
	job = {"session": os.path.abspath(a.session), "preset": a.preset, "out": out, "name": a.name or "", "values": values,
	       "engine": os.path.abspath(a.engine) if a.engine else ""}
	old = os.path.join(out, "export_report.json")
	if os.path.exists(old):
		os.remove(old)          # a failed run writes no report: an earlier one must not pass for this one
	jp = os.path.join(out, "export_job.json")
	with open(jp, "w", encoding="utf-8") as f:
		json.dump(job, f, indent=1)
	log = os.path.join(out, "export_blender.log")
	with open(log, "w", encoding="utf-8", errors="replace") as f:
		r = subprocess.run(blender_run.command(blender_exe, sess["blend"], os.path.join(HERE, "export_headless.py"), jp),
		                   stdout=f, stderr=subprocess.STDOUT)
	with open(log, encoding="utf-8", errors="replace") as f:
		text = f.read()
	for line in text.splitlines():
		if line.startswith("[export]"):
			print(line[len("[export] "):])
	if r.returncode != 0 or "Traceback (most recent call last)" in text:
		print("FAILED; end of", log)
		print("\n".join(text.splitlines()[-25:]))
		return 1
	if not os.path.exists(os.path.join(out, "export_report.json")):
		return 1
	with open(os.path.join(out, "export_report.json"), encoding="utf-8") as f:
		rep = json.load(f)
	return 0 if rep.get("ok") and rep.get("checks", {}).get("ok", True) is not False else 1
