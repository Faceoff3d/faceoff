# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""`cli.py anim`: load an animation file onto a session's head and/or save its animation as a Live Link Face CSV.
System Python; the work is done in Blender (anim_headless.py).

    python -I faceoff/cli.py anim --session <dir>/session.json --load take.csv [--head-rotation] [--start 1]
    python -I faceoff/cli.py anim --session <dir>/session.json --save out.csv [--fps 60]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_run  # noqa: E402


def add_arguments(sub):
	a = sub.add_parser("anim", help="load or save the head's animation (Live Link Face CSV, ARKit shape values)")
	a.add_argument("--session", required=True)
	a.add_argument("--load", help="an animation file: .csv, .txt, .json or .npz")
	a.add_argument("--head-rotation", action="store_true", help="also turn the head object")
	a.add_argument("--start", type=float, help="first frame (default: the scene's current frame)")
	a.add_argument("--save", help="write the head's animation to this Live Link Face CSV")
	a.add_argument("--fps", type=float, default=60.0, help="rows a second for --save")


def run(a, blender, read_session):
	sess = read_session(a.session)
	folder = os.path.dirname(os.path.abspath(a.session))
	job = {"session": os.path.abspath(a.session), "load": a.load and os.path.abspath(a.load), "head_rotation": a.head_rotation,
	       "start": a.start, "save": a.save and os.path.abspath(a.save), "fps": a.fps}
	jp = os.path.join(folder, "anim_job.json")
	json.dump(job, open(jp, "w", encoding="utf-8"))
	rp = os.path.join(folder, "anim_report.json")
	ok, text = blender_run.run(blender(), blender_run.blend_of(a.session, sess), os.path.join(HERE, "anim_headless.py"), jp, result_file=rp)
	if not ok:
		print("FAILED: " + blender_run.reason(text) + chr(10) + chr(10).join(text.splitlines()[-20:]))
		sys.exit(1)
	rep = json.load(open(rp, encoding="utf-8"))
	if rep.get("error"):
		print("NOT DONE:", rep["error"])
		sys.exit(1)
	if rep.get("text"):
		print(rep["text"])
	if "saved_rows" in rep:
		print(f"saved {rep['saved_rows']} rows to {a.save}")
