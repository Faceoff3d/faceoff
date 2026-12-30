# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The Godot 4 hair z-fighting check (P7-07 test 4): does a Face-Off scalp layer draw cleanly over the head in Godot's
Compatibility renderer at 1 m and 10 m?

    python -I tools/godot_hair_check/run_check.py [style id] [--godot <Godot console exe>] [--blender <blender.exe>]

1. Blender writes the male default head with the style fitted on it (export_hair_glb.py), plus a control layer of the
   same shell pulled down to 0.02 mm off the skin.
2. Godot renders it (render_hair.gd): front-top and side, 1 m and 10 m, the camera's default clip range (0.05 to 4000 m)
   and a tight one around the head (the best depth precision there is), three sub-millimetre camera shifts each.
3. Here: the hair's pixels are those that change when the layer is shown; a pixel z-fights when the default-range
   picture differs from the tight-range picture there (the head shows through where the layer should be, or the
   other way round). The share of such pixels is reported per distance; the limit is 0.5 % of the hair's pixels for
   the style. The control shows whether the method would see z-fighting at all.

Writes tests/output/godot_hair_check/<style>/report.json and the pictures. Exit code 1 when the style fails.
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"
GODOT = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\GodotEngine.GodotEngine_Microsoft.Winget.Source_8wekyb3d8bbwe"
                           r"\Godot_v4.7.2-stable_win64_console.exe")
LIMIT = 0.005          # share of the hair's pixels that may differ
DIFF = 30              # sum of |RGB| differences that counts as a different pixel


def opt(argv, name, default):
	if name in argv:
		i = argv.index(name)
		v = argv[i + 1]
		del argv[i:i + 2]
		return v
	return default


def load(folder, name):
	from PIL import Image
	return np.asarray(Image.open(os.path.join(folder, name)).convert("RGB"), np.int32)


def main():
	argv = sys.argv[1:]
	godot = opt(argv, "--godot", os.environ.get("FACEOFF_GODOT", GODOT))
	blender = opt(argv, "--blender", os.environ.get("FACEOFF_BLENDER", BLENDER))
	sid = argv[0] if argv else "fo_low_fade"
	out = os.path.join(ROOT, "tests", "output", "godot_hair_check", sid)
	pics = os.path.join(out, "pictures")
	os.makedirs(pics, exist_ok=True)
	glb = os.path.join(out, f"{sid}.glb")
	r = subprocess.run([blender, "-b", "--factory-startup", "-P", os.path.join(HERE, "export_hair_glb.py"), "--", sid, glb],
	                   capture_output=True, text=True, timeout=600)
	line = next((ln for ln in r.stdout.splitlines() if ln.startswith("[godot_hair]")), None)
	if not os.path.isfile(glb) or line is None:
		print(r.stdout[-3000:], r.stderr[-2000:])
		sys.exit("the Blender export failed")
	print(line)
	r = subprocess.run([godot, "--path", HERE, "--rendering-method", "gl_compatibility", "--resolution", "512x512",
	                    "--script", "render_hair.gd", "--", glb, pics], capture_output=True, text=True, timeout=600)
	info = [json.loads(ln.split(" ", 1)[1]) for ln in r.stdout.splitlines() if ln.startswith("HAIRCHECK ")]
	if not any("done" in i for i in info):
		print(r.stdout[-3000:], r.stderr[-3000:])
		sys.exit("Godot did not finish")
	version = subprocess.run([godot, "--version"], capture_output=True, text=True).stdout.strip()
	report = {"style": sid, "godot": version, "renderer": info[0].get("renderer"), "limit": LIMIT, "export": line,
	          "results": {}}
	ok = True
	for d in (1, 10):
		for layer in ("Hair", "Control"):
			worst, pixels = 0.0, 0
			for view in ("front", "side"):
				none = load(pics, f"{view}_{d}m_None_tight_0.png")
				ref0 = load(pics, f"{view}_{d}m_{layer}_tight_0.png")
				mask = np.abs(ref0 - none).sum(2) > DIFF
				pixels += int(mask.sum())
				for j in range(3):
					tight = load(pics, f"{view}_{d}m_{layer}_tight_{j}.png")
					default = load(pics, f"{view}_{d}m_{layer}_default_{j}.png")
					bad = (np.abs(default - tight).sum(2) > DIFF) & mask
					worst = max(worst, float(bad.sum()) / max(int(mask.sum()), 1))
			report["results"][f"{layer.lower()}_{d}m"] = {"layer_pixels": pixels, "worst_share_differing": round(worst, 5)}
			if layer == "Hair" and worst > LIMIT:
				ok = False
	report["pass"] = ok
	with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
		json.dump(report, f, indent=1)
	for k, v in report["results"].items():
		print(f"{k}: {v['worst_share_differing'] * 100:.3f} % of {v['layer_pixels']} layer pixels differ")
	print(("PASS" if ok else "FAIL") + f" ({version}, {report['renderer']}) -> {os.path.join(out, 'report.json')}")
	return 0 if ok else 1


if __name__ == "__main__":
	sys.exit(main())
