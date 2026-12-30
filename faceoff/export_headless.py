# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Runs one export inside Blender without a window. export_cli.py starts it:

    blender -b <session .blend> --factory-startup -P export_headless.py -- <export_job.json>

The .blend is only read; the files go to the job's folder."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from faceoff import engine as E  # noqa: E402
from faceoff import export_core as X  # noqa: E402
from faceoff import export_presets as P  # noqa: E402


def job_from(d):
	"""The ExportJob of a command line: a built-in preset, or one of the user's own, with what was given on top."""
	name = d["preset"]
	if name in P.PRESETS:
		values = {"preset": name}
	else:
		from faceoff import presets
		if name not in presets.names("export"):
			print(f"[export] There is no export preset '{name}'. Built in: {', '.join(P.PRESETS)}"
			      + (f"; yours: {', '.join(presets.names('export'))}" if presets.names("export") else ""))
			return None
		values = presets.load("export", name)
		values.pop("output_dir", None)
	values.update(d["values"])
	job = P.job_from_values(values, name=d["name"], out_dir=d["out"])
	if d["engine"]:
		job.options["engine"] = d["engine"]
	return job


def main():
	with open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8") as f:
		d = json.load(f)
	job = job_from(d)
	if job is None:
		return
	s = E.load(d["session"])
	res = X.run(s, job)
	print("[export]", res.message)
	for w in res.warnings:
		print("[export] warning:", w)
	for p in (res.checks or {}).get("problems", []):
		print("[export] check:", p)
	for name, num in ((res.checks or {}).get("godot") or {}).items():
		print("[export] godot:", name, ", ".join(f"{k} {v}" for k, v in num.items()))
	for f in res.files:
		print("[export] file:", f)


main()
