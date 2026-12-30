# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""`cli.py rig`, `check-godot`, `check-fbx` (Phase 8). System Python.

    python -I faceoff/cli.py rig --session <dir>/session.json [--tier basic|basic_eyelids] [--mode shapes|bones]
                                 [--export head.glb] [--remove]
    python -I faceoff/cli.py check-godot --glb head.glb       Godot headless (engine_check.check_godot): PASS or the problems
    python -I faceoff/cli.py check-fbx --fbx head.fbx         the FBX back into an empty Blender, held against the export
    python -I faceoff/cli.py check-perf --glb head.glb        20 heads in Godot for 10 s (opens a window)
The checks hold the file against <file>.faceoff_check.json, which the export writes beside it. Exit code 0 = PASS.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_run  # noqa: E402
import engine_check  # noqa: E402

COMMANDS = ("rig", "check-godot", "check-fbx", "check-perf")

def add_arguments(sub):
	r = sub.add_parser("rig", help="add face bones to the session's head, or export it with test clips")
	r.add_argument("--session", required=True)
	r.add_argument("--tier", choices=("basic", "basic_eyelids"))
	r.add_argument("--mode", choices=("shapes", "bones"))
	r.add_argument("--export", help="a .glb or .fbx to write, with the six test clips")
	r.add_argument("--remove", action="store_true")
	g = sub.add_parser("check-godot", help="load an exported GLB in Godot and report what it holds")
	g.add_argument("--glb", required=True)
	f = sub.add_parser("check-fbx", help="bring an exported FBX back into an empty Blender and report what it holds")
	f.add_argument("--fbx", required=True)
	pf = sub.add_parser("check-perf", help="20 heads from a GLB playing face_talk in Godot for 10 s (opens a window)")
	pf.add_argument("--glb", required=True)


def _show(ok, report, verdict):
	print(json.dumps(report, indent=1))
	print(verdict)
	if not ok:
		sys.exit(1)


def run(a, blender, read_session):
	if a.cmd == "check-godot":
		_show(*engine_check.check_godot(a.glb))
		return
	if a.cmd == "check-fbx":
		_show(*engine_check.check_fbx(a.fbx, blender()))
		return
	if a.cmd == "check-perf":
		rep = engine_check.perf(a.glb)
		print(json.dumps(rep, indent=1))
		if "error" in rep:
			sys.exit(1)
		return
	sess = read_session(a.session)
	folder = os.path.dirname(os.path.abspath(a.session))
	job = {"session": os.path.abspath(a.session), "tier": a.tier, "mode": a.mode, "remove": a.remove,
	       "export": os.path.abspath(a.export) if a.export else None}
	jp = os.path.join(folder, "rig_job.json")
	json.dump(job, open(jp, "w", encoding="utf-8"), indent=1)
	rp = os.path.join(folder, "rig_report.json")
	ok, text = blender_run.run(blender(), blender_run.blend_of(a.session, sess), os.path.join(HERE, "rig_headless.py"),
	                           jp, result_file=rp, log_path=os.path.join(folder, "rig_blender.log"))
	if not ok:
		sys.exit("FAILED: " + blender_run.reason(text) + "\n" + "\n".join(text.splitlines()[-20:]))
	rep = json.load(open(rp, encoding="utf-8"))
	if rep.get("error"):
		sys.exit("NOT DONE: " + rep["error"])
	print(rep["text"])
