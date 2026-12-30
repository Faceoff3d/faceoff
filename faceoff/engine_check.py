# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Engine checks of an exported head with face bones (P8-05). Plain Python, no bpy: used by `cli.py check-godot`,
`cli.py check-fbx`, `cli.py check-perf`, the panel's Check in Godot button and the tests.

    find_godot()               Godot's console program: GODOT_EXE, then `godot` on PATH, then the WinGet folder
    check_godot(glb)           tools/godot_check/check_face.gd run headless on the GLB -> (ok, report, verdict)
    check_fbx(fbx, blender)    the FBX brought into an empty Blender, held against <file>.faceoff_check.json
    perf(glb)                  tools/godot_check/perf_scene.gd: 20 heads playing face_talk (opens a window)

What an export should hold is written beside it by the export itself (<file>.faceoff_check.json, test_clips.CHECK).
The Godot project is tools/godot_check in the source folder; the installed add-on has no copy of it, and says so.
"""
import glob
import json
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.join(os.path.dirname(HERE), "tools", "godot_check")
CHECK = ".faceoff_check.json"


def expectation(path):
	"""The export's own record of what it holds, or None."""
	p = os.path.splitext(os.path.abspath(path))[0] + CHECK
	if not os.path.exists(p):
		return None
	with open(p, encoding="utf-8") as f:
		return json.load(f)


def find_godot():
	"""The path of Godot's console program, or None."""
	env = os.environ.get("GODOT_EXE")
	if env and os.path.exists(env):
		return env
	for name in ("godot", "godot4", "Godot_v4.7.2-stable_win64_console"):
		p = shutil.which(name)
		if p:
			return p
	local = os.environ.get("LOCALAPPDATA", "")
	found = sorted(glob.glob(os.path.join(local, "Microsoft", "WinGet", "Packages", "GodotEngine.GodotEngine*",
	                                      "Godot_v4*_console.exe")))
	return found[-1] if found else None


def available():
	"""(True, "") or (False, why the Godot check cannot run here)."""
	if not os.path.exists(os.path.join(PROJECT, "check_face.gd")):
		return False, "The Godot check (tools/godot_check) comes with the Face-Off source folder, not the add-on."
	if find_godot() is None:
		return False, "Godot 4 was not found. Install it, or set GODOT_EXE to its console program."
	return True, ""


def _marked(text, mark):
	line = next((x for x in text.splitlines() if x.startswith(mark)), None)
	return None if line is None else json.loads(line[len(mark):])


def check_godot(glb, godot=None, timeout=300):
	"""Run check_face.gd on the GLB. Returns (ok, report dict, verdict line)."""
	godot = godot or find_godot()
	if godot is None or not os.path.exists(os.path.join(PROJECT, "check_face.gd")):
		return False, {}, "CHECK FAIL: " + available()[1]
	command = [godot, "--headless", "--path", PROJECT, "--script", "check_face.gd", "--", os.path.abspath(glb)]
	p = subprocess.run(command, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
	text = p.stdout + "\n" + p.stderr
	report = _marked(text, "FACE ") or {}
	verdict = next((x.strip() for x in text.splitlines() if x.startswith("CHECK ")), None)
	if verdict is None:
		tail = "\n".join(text.strip().splitlines()[-12:])
		return False, report, "CHECK FAIL: Godot gave no verdict:\n" + tail
	return verdict == "CHECK PASS", report, verdict


def check_body(glb, bones=0, shapes=52, clip="", profile=True, godot=None, timeout=300):
	"""Run check_body.gd on a whole character (body.export_body). Returns (ok, report dict, verdict line)."""
	godot = godot or find_godot()
	if godot is None or not os.path.exists(os.path.join(PROJECT, "check_body.gd")):
		return False, {}, "CHECK FAIL: " + available()[1]
	want = json.dumps({"bones": bones, "shapes": shapes, "clip": clip, "profile": profile})
	command = [godot, "--headless", "--path", PROJECT, "--script", "check_body.gd", "--", os.path.abspath(glb), want]
	p = subprocess.run(command, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
	text = p.stdout + "\n" + p.stderr
	report = _marked(text, "BODY ") or {}
	verdict = next((x.strip() for x in text.splitlines() if x.startswith("CHECK ")), None)
	if verdict is None:
		return False, report, "CHECK FAIL: Godot gave no verdict:\n" + "\n".join(text.strip().splitlines()[-12:])
	return verdict == "CHECK PASS", report, verdict


FBX_SCRIPT = os.path.join(HERE, "rig_check_fbx.py")


def check_fbx(fbx, blender, timeout=600):
	"""Bring the FBX into an empty Blender and compare bones (and parents), shape names and clip names with the
	export's record. Returns (ok, report dict, verdict line)."""
	try:
		from . import blender_run
	except ImportError:                     # run as a plain module with faceoff/ on sys.path (cli.py)
		import blender_run
	command = blender_run.command(blender, None, FBX_SCRIPT, os.path.abspath(fbx))
	p = subprocess.run(command, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
	                   encoding="utf-8", errors="replace")
	report = _marked(p.stdout, "FBXREPORT ")
	if report is None:
		return False, {}, "CHECK FAIL: Blender could not read the FBX:\n" + (p.stdout + p.stderr)[-1200:]
	return judge_fbx(report, expectation(fbx))


def judge_fbx(report, want):
	"""(ok, report, verdict) for what rig_check_fbx.py found against the export's record."""
	fails = []
	if want is None:
		fails.append("no record beside the FBX (" + CHECK + "): only the general checks were made")
		want = {"bones": {"neck_01": "", "head": "neck_01", "jaw": "head", "eye_l": "head", "eye_r": "head"},
		        "clips": {c: 0 for c in ("test_rom", "test_eyes", "test_jaw", "face_idle", "face_talk", "face_smile")},
		        "shapes": []}
	arms = report.get("parents") or {}
	if len(arms) != 1:
		fails.append(f"{len(arms)} armatures, not 1")
	got = next(iter(arms.values()), {})
	if got != want["bones"]:
		fails.append(f"bones {sorted(got)} (parents {got}) differ from the export's {want['bones']}")
	shapes = report.get("shape_names") or {}
	head = want.get("head")
	names = shapes.get(head) if head in shapes else max(shapes.values(), key=len, default=[])
	if want["shapes"] and sorted(names) != sorted(want["shapes"]):
		missing = sorted(set(want["shapes"]) - set(names))
		fails.append(f"the head has {len(names)} shapes; missing {missing[:3]}")
	if len([n for n in names if not n.startswith("FaceOff")]) != 52:
		fails.append(f"{len(names)} shapes on the head, not 52")
	stacks = " ".join(report.get("actions", []))
	lost = [c for c in want["clips"] if c not in stacks]
	if lost:
		fails.append("clips missing: " + ", ".join(lost))
	report["clips_found"] = [c for c in want["clips"] if c in stacks]
	verdict = "CHECK PASS" if not fails else "CHECK FAIL: " + "; ".join(fails)
	return not fails, report, verdict


def perf(glb, godot=None, timeout=120):
	"""20 heads playing face_talk for 10 s in a window. Returns the PERF numbers, or {"error": ...}."""
	godot = godot or find_godot()
	if godot is None or not os.path.exists(os.path.join(PROJECT, "perf_scene.gd")):
		return {"error": available()[1] or "no perf_scene.gd"}
	command = [godot, "--path", PROJECT, "--script", "perf_scene.gd", "--", os.path.abspath(glb)]
	p = subprocess.run(command, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
	return _marked(p.stdout, "PERF ") or {"error": (p.stdout + p.stderr)[-800:]}
