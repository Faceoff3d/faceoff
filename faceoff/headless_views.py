# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off generated-view job inside Blender (no window). workflow_cli.py starts it:

    blender -b <file.blend> -P headless_views.py -- <job.json>

job: {"session": path, "paths": [pictures], "texture": false}. Adds the pictures as generated views (low weight, tagged,
out of the texture), fits, checks them against the photos, saves the session and the .blend, and writes
<job>.result.json: per generated view its weight, its consistency message and the photos' misses.
"""
import json
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from faceoff import blender_run as BR  # noqa: E402
from faceoff import engine as E  # noqa: E402
from faceoff import views_generated as VG  # noqa: E402


def main():
	jp = sys.argv[sys.argv.index("--") + 1]
	job = json.load(open(jp, encoding="utf-8"))
	s = E.load(job["session"])
	s["out_dir"] = os.path.dirname(os.path.abspath(job["session"]))
	names = VG.add_generated_views(s, job["paths"])
	rep = E.solve(s)
	res = {"added": names, "ok": bool(rep.get("ok")), "summary": VG.summary(s),
	       "miss_px": {v["name"]: v.get("rms_px") for v in s["views"]}}
	blend = BR.write_target(s["out_dir"], s.get("blend"))       # never a .blend outside the session's own folder
	s["blend"] = blend
	E.save(s, path=job["session"])
	bpy.ops.wm.save_as_mainfile(filepath=blend, copy=True)
	json.dump(res, open(jp + ".result.json", "w"), default=str)


main()
