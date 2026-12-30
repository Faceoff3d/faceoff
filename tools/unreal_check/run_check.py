# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Import Face-Off exports into Unreal Engine 5 without a window, in a throwaway project, and report what arrived.

    py -3.12 -I tools/unreal_check/run_check.py --work <empty scratch folder> --fbx head.fbx [--fbx more.fbx]
        [--glb character.glb] [--setup <Name>_unreal_setup.py] [--engine "C:\\Program Files\\Epic Games\\UE_5.8"]

The project, Unreal's local cache and the result (result.json, unreal.log) all go into --work. No existing Unreal
project is opened. The first run takes a few minutes.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# seconds into the test_eyes clip (faceoff/test_clips.py: one look a second, each at its full value half-way)
EYE_TIMES = {"left": 0.5, "right": 1.5, "up": 2.5, "down": 3.5}


def find_engine(given=""):
	for p in (given, os.environ.get("FACEOFF_UE", "")):
		if p and os.path.isdir(p):
			return p
	root = r"C:\Program Files\Epic Games"
	found = sorted(d for d in (os.listdir(root) if os.path.isdir(root) else []) if d.startswith("UE_"))
	return os.path.join(root, found[-1]) if found else ""


def run(work, files, setups=(), engine="", timeout=1800):
	"""files: {name: path of a .fbx or .glb}; setups: {name: (setup script, /Game/... folder it imports into)}.
	Returns the report dictionary."""
	engine = find_engine(engine)
	exe = os.path.join(engine, "Engine", "Binaries", "Win64", "UnrealEditor-Cmd.exe")
	if not os.path.exists(exe):
		raise RuntimeError("Unreal Engine 5 was not found (set FACEOFF_UE to its folder).")
	work = os.path.abspath(work)
	proj = os.path.join(work, "FaceOffCheck")
	os.makedirs(os.path.join(proj, "Content"), exist_ok=True)
	uproject = os.path.join(proj, "FaceOffCheck.uproject")
	with open(uproject, "w", encoding="utf-8") as f:
		json.dump({"FileVersion": 3, "EngineAssociation": "", "Plugins": [
			{"Name": n, "Enabled": True} for n in ("PythonScriptPlugin", "EditorScriptingUtilities", "SkeletalMeshModelingTools")]}, f, indent=1)
	result = os.path.join(work, "result.json")
	if os.path.exists(result):
		os.remove(result)
	items = [{"name": n, "file": os.path.abspath(p).replace("\\", "/"), "eye_times": EYE_TIMES} for n, p in files.items()]
	items += [{"name": n, "setup_script": os.path.abspath(p).replace("\\", "/"), "dest": d} for n, (p, d) in dict(setups or {}).items()]
	job = os.path.join(work, "job.json")
	with open(job, "w", encoding="utf-8") as f:
		json.dump({"items": items, "result": result.replace("\\", "/")}, f, indent=1)
	env = dict(os.environ, FACEOFF_UE_JOB=job)
	env["UE-LocalDataCachePath"] = os.path.join(work, "ddc")
	log = os.path.join(work, "unreal.log")
	script = os.path.join(HERE, "check_import.py").replace("\\", "/")
	with open(log, "w", encoding="utf-8", errors="replace") as f:
		subprocess.run([exe, uproject, "-run=pythonscript", f"-script={script}", "-unattended", "-nopause", "-nosplash",
		                "-nullrhi", "-stdout", "-FullStdOutLogOutput"], stdout=f, stderr=subprocess.STDOUT, env=env,
		               timeout=timeout, stdin=subprocess.DEVNULL)
	if not os.path.exists(result):
		tail = "\n".join(open(log, encoding="utf-8", errors="replace").read().splitlines()[-30:])
		raise RuntimeError("Unreal wrote no result. End of its log:\n" + tail)
	with open(result, encoding="utf-8") as f:
		return json.load(f)


def main():
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--work", required=True)
	ap.add_argument("--fbx", action="append", default=[])
	ap.add_argument("--glb", action="append", default=[])
	ap.add_argument("--setup", action="append", default=[], help="a <Name>_unreal_setup.py written by the Unreal FBX export")
	ap.add_argument("--engine", default="")
	a = ap.parse_args()
	files = {os.path.splitext(os.path.basename(p))[0] + ("_gltf" if p.lower().endswith(".glb") else ""): p
	         for p in a.fbx + a.glb}
	setups = {}
	for p in a.setup:
		name = os.path.basename(p)[:-len("_unreal_setup.py")]
		setups[name + "_setup"] = (p, "/Game/Characters/" + name)
	rep = run(a.work, files, setups, a.engine)
	rep.pop("rotator_signs", None)
	for name, r in rep.items():
		if "error" in r:
			print(name, "ERROR", r["error"].splitlines()[-1])
			continue
		for m in r["meshes"]:
			print(name, "mesh", m["name"], "morphs", len(m["morphs"]), "size_cm", m["size_cm"], "bones",
			      {k: v["parent"] for k, v in m["bones"].items()})
		print(name, "animations", {k: (v["length"], len(v["curves"])) for k, v in r["animations"].items()}, "textures", list(r["textures"]))
	return 0 if all("error" not in r for r in rep.values()) else 1


if __name__ == "__main__":
	sys.exit(main())
