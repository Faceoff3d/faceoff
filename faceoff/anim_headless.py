# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Animation job inside Blender (no window), started by anim_cli.py:

    blender -b <file.blend> -P anim_headless.py -- <job.json>

Job: session (session.json path), load (animation file, optional), head_rotation, start, save (CSV path, optional),
fps (rows a second for the CSV). Writes <session folder>/anim_report.json and saves the .blend with the keys.
"""
import json
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from faceoff import anim_apply as A  # noqa: E402
from faceoff import blendshapes as B  # noqa: E402
from faceoff import engine as E  # noqa: E402


def main():
	job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
	s = E.load(job["session"])
	head = E.head_object(s)
	rep = {}
	try:
		if not B.present(head):
			B.create(head)
		if job.get("load"):
			rep["load"] = A.load_file(head, job["load"], start=job.get("start"), head_rotation=bool(job.get("head_rotation")))
			rep["text"] = A.describe(rep["load"])
		if job.get("save"):
			rep["saved_rows"] = A.save_csv(head, job["save"], fps=job.get("fps") or 60)
	except B.BlendshapeError as e:
		rep["error"] = str(e)
	if "error" not in rep:
		bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath)
	json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(job["session"])), "anim_report.json"), "w"), indent=1)


main()
