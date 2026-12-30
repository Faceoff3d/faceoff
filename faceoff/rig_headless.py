# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The Blender side of `cli.py rig`: job file after "--", report written beside the session."""
import json
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from faceoff import engine as E  # noqa: E402
from faceoff import face_drive as FD  # noqa: E402
from faceoff import rig as R  # noqa: E402
from faceoff import test_clips as TC  # noqa: E402


def main():
	job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
	s = E.load(job["session"])
	rep = {}
	try:
		if job["remove"]:
			rep["text"] = "face bones removed" if R.remove_rig(s) else "there were no face bones"
		else:
			if job["tier"] or R.find(s) is None:
				R.build_rig(s, job["tier"] or "basic")
			if job["mode"]:
				FD.set_mode(s, job["mode"])
			arm = R.find(s)
			rep["text"] = f"{len(arm.data.bones)} face bones, drive: {arm[R.MODE]}"
			if job["export"]:
				out = TC.export(s, job["export"])
				rep["text"] += f"; wrote {out['path']} with {out['shapes']} shapes and {len(out['clips'])} clips"
		E.save(s)
		bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath)
	except (RuntimeError, ValueError, OSError) as e:
		rep["error"] = str(e)
	json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(job["session"])), "rig_report.json"), "w"))


main()
