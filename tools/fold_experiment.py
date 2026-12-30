# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Fit a head to a photo set with different settings and measure folding.

    blender -b -P tools/fold_experiment.py -- <male|female> <photo> [<photo> ...]
    blender -b <copy.blend> -P tools/fold_experiment.py -- --session <copy of session.json>

The first form fits a default head to the photos. The second re-fits a saved session from scratch (its own
head, photos and pins; use a COPY, though nothing is saved). For each variant: faces turned inside out by
the fit, faces bent past 60 degrees, the largest control offset, and each photo's average miss in pixels.
The measuring itself is in faceoff/metrics.py, which the command line's report and the tests use too.
"""
import json
import os
import sys

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from faceoff import engine as E  # noqa: E402
from faceoff import metrics as M  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
if args[0] == "--session":
	base = E.load(args[1])
	base.pop("file", None)
else:
	kind, photos = args[0], args[1:]
	with bpy.data.libraries.load(os.path.join(ROOT, "faceoff", "models", f"default_head_{kind}.blend"), link=False) as (src, dst):
		dst.collections = ["Face-Off Head"]
	bpy.context.scene.collection.children.link(dst.collections[0])
	head = bpy.data.objects["FaceOff_Head"]
	base = E.new_session(head, out_dir=os.path.join(os.environ["TEMP"], "ff_fold"))
	E.add_photos(base, photos)
# every variant starts from the untouched head
base["U"] = None
for v in base["views"]:
	v["cam"], v["expr"] = None, {}
saved = json.dumps(base)


def folded(s):
	"""Faces turned inside out and faces bent past 60 degrees (faceoff/metrics.py), and where they are."""
	ob = E.head_object(s)
	cos = M.fold_cosines(s)
	pc = np.array([p.center[:] for p in ob.data.polygons])
	bad = pc[cos < 0]
	if len(bad):
		print("WHERE inside-out faces: z", np.round(np.percentile(bad[:, 2], [5, 50, 95]), 3), "y", np.round(np.percentile(bad[:, 1], [5, 50, 95]), 3), "|x|", np.round(np.percentile(np.abs(bad[:, 0]), [5, 50, 95]), 3))
	b = E.basis(s); U = np.array(s["U"])
	for i in np.argsort(-np.linalg.norm(U, axis=1))[:6]:
		print("WHERE control", np.round(b.C[i], 3), "moved", np.round(U[i] * 100, 1), "cm")
	counts = M.fold_counts(s)
	return counts["inside_out"], counts["bent"]


VARIANTS = {
	"controls anywhere (before P0-08)": {"controls_visible_only": False},
	"controls on the visible surface": {"controls_visible_only": True},
}
for name, st in VARIANTS.items():
	s = json.loads(saved)
	s["settings"].update(st)
	for v in s["views"]:
		if v.get("auto_focal"):
			v["focal_35mm"] = s["settings"]["default_focal_35mm"]
			v["f"] = E.focal_units(v["focal_35mm"], v["size"])
	rep = E.solve(s)
	inside_out, bent = folded(s)
	U = np.array(s["U"])
	print(f"RESULT {name}: {E.basis(s).m} control points, {E._cache.get('hidden', 0)} hidden vertices kept free of them, "
	      f"largest offset {np.linalg.norm(U, axis=1).max() * 1000:.2f} mm, mean {np.linalg.norm(U, axis=1).mean() * 1000:.2f} mm")
	fit_f = sorted(round(v["focal_35mm"]) for v in s["views"] if v.get("cam"))
	miss = {v["name"]: v.get("rms_px") for v in s["views"] if v.get("rms_px") is not None}
	print(f"RESULT {name:36s} inside-out {inside_out:4d}  bent>60deg {bent:4d}  max offset {np.abs(U).max() * 100:5.1f} cm  "
	      f"lens {fit_f} miss px {json.dumps({k: round(x, 1) for k, x in miss.items()})}", flush=True)
