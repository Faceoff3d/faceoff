# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off snapshot jobs inside Blender (no window). workflow_cli.py starts it:

    blender -b <file.blend> -P headless_snapshots.py -- <job.json>

The job is a dictionary:
    verb      "save", "restore" or "compare"
    session   path of the session.json the snapshots belong to
    id        the snapshot (restore); name  the name for a new one (save, optional)
    a, b      compare: snapshot ids or "current"; npz  where to write what the compare picture needs
Writes <session>, the .blend beside it (a snapshot is also kept inside the .blend as a text block) and
<job>.result.json with what happened (the table, the largest difference, the timings).
"""
import json
import os
import sys
import time

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from faceoff import blender_run as BR  # noqa: E402
from faceoff import engine as E  # noqa: E402
from faceoff import metrics as M  # noqa: E402
from faceoff import snapshots as SN  # noqa: E402


def write_report(s, notes):
	"""After a restore the files beside the session must say what the restored fit says: report.json (the report the
	snapshot kept, its metrics, the photos) and the overlay of each photo that `cli.py show` draws."""
	out = s["out_dir"]
	rep = dict(s.get("report") or {"ok": s.get("U") is not None})
	if rep.get("ok"):
		rep["metrics"] = M.fit_metrics(s)
	rep["notes"] = list(notes)
	for v in s["views"]:
		json.dump(E.overlay_data(s, v["name"]), open(os.path.join(out, f"overlay_{v['name']}.json"), "w"))
	for fn in os.listdir(out):                  # a check picture of a photo the restored fit no longer has
		if fn.startswith("overlay_") and fn.endswith(".json") and fn[8:-5] not in {v["name"] for v in s["views"]}:
			os.remove(os.path.join(out, fn))
	rep["session"] = os.path.join(out, "session.json")
	rep["blend"] = BR.write_target(out, s.get("blend"))
	rep["photos"] = [{"name": v["name"], "found": v.get("found"), "enabled": v["enabled"], "turn_deg": v.get("yaw"),
	                  "use_expression": v.get("use_expression"), "pins": len(v["pins"]),
	                  "has_camera": bool(v.get("cam"))} for v in s["views"]]
	json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)


def main():
	jp = sys.argv[sys.argv.index("--") + 1]
	job = json.load(open(jp, encoding="utf-8"))
	s = E.load(job["session"])
	s["out_dir"] = os.path.dirname(os.path.abspath(job["session"]))
	res = {"verb": job["verb"]}
	t0 = time.perf_counter()
	if job["verb"] == "save":
		res["meta"] = SN.save(s, job.get("name"))
	elif job["verb"] == "restore":
		res["notes"] = SN.restore(s, job["id"])
		write_report(s, res["notes"])
	elif job["verb"] == "delete":
		SN.delete(s, job["id"])
	elif job["verb"] == "rename":
		SN.rename(s, job["id"], job["name"])
	elif job["verb"] == "compare":
		r = SN.compare(s, job["a"], job.get("b", "current"))
		SN.dump_for_picture(r, s, job["npz"])
		res.update(rows=r["rows"], labels=r["labels"], max_mm=r["max_mm"], mean_mm=r["mean_mm"])
	res["seconds"] = round(time.perf_counter() - t0, 3)
	if job["verb"] != "compare":
		blend = BR.write_target(s["out_dir"], s.get("blend"))       # never a .blend outside the session's own folder
		s["blend"] = blend
		E.save(s, path=job["session"])
		bpy.ops.wm.save_as_mainfile(filepath=blend, copy=True)
	json.dump(res, open(jp + ".result.json", "w"), default=str)
	E.log("snapshot", job["verb"], "done")


main()
