# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Hair job inside Blender (no window), started by hair_cli.py:

    blender -b <file.blend> -P hair_headless.py -- <job.json>

Job: session (session.json path), slot, style, remove, lift, volume, preset, rgb, root_shade, shine, match_hair,
guides ({"object", "name", "spec"}: make a style from the curves in the .blend first, hair_guides.py).
Does what the Hair panel does (faceoff/hair.py), saves the session and the .blend, and writes hair_report.json beside the
session: what is in each slot now and a fingerprint of each hair object's vertex positions (to the micrometre).
"""
import hashlib
import json
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from faceoff import engine as E  # noqa: E402
from faceoff import hair as H  # noqa: E402
from faceoff import hair_guides as HG  # noqa: E402


def fingerprint(ob):
	"""(sha1 of the positions in micrometres, vertex count) of a hair object's fitted shapes: its Basis and its FaceOff key.
	They are read from the shape keys, not from the mesh's own vertices, which Blender may or may not have synchronised."""
	n = len(ob.data.vertices)
	h = hashlib.sha1()
	keys = ob.data.shape_keys
	blocks = [keys.reference_key] + ([keys.key_blocks[E.KEY]] if keys and E.KEY in keys.key_blocks else []) if keys else []
	if not blocks:
		co = np.empty(n * 3, dtype=np.float32)
		ob.data.vertices.foreach_get("co", co)
		h.update(np.round(co.astype(np.float64) * 1e6).astype(np.int64).tobytes())
	for kb in blocks:
		co = np.empty(n * 3, dtype=np.float32)
		kb.data.foreach_get("co", co)
		h.update(np.round(co.astype(np.float64) * 1e6).astype(np.int64).tobytes())
	return h.hexdigest(), n


def run(job, s):
	"""Apply a job to a loaded session; returns the report. Shared with the tests."""
	slot = job["slot"]
	rep = {}
	try:
		H.restore(s, save=False)
		if job.get("remove"):
			rep["text"] = f"removed the {H.LABELS[slot].lower()} style" if H.remove_style(s, slot, save=False) else "there was no style in that slot"
		else:
			made = None
			if job.get("guides"):
				g = job["guides"]
				ob = HG.find(s, g.get("object"))
				sid, made = HG.make_from_object(s, ob, g["name"], g.get("spec") or {})
				H.add_style(s, slot, sid, save=False)
				HG.hide(ob)
				rep["guides"] = dict(made, id=sid)
			if job.get("style"):
				H.add_style(s, slot, job["style"], save=False)
			if job.get("lift") is not None or job.get("volume") is not None:
				H.adjust(s, slot, lift_mm=job.get("lift"), volume=job.get("volume"), save=False)
			if any(job.get(k) is not None for k in ("preset", "rgb", "root_shade", "shine", "match_hair")):
				H.set_colour(s, slot, preset=job.get("preset"), rgb=job.get("rgb"), root_shade=job.get("root_shade"),
				             shine=job.get("shine"), match_hair=job.get("match_hair"), save=False)
			if job.get("quality") is not None or job.get("lod") is not None:
				H.set_quality(s, slot, quality=job.get("quality"), lod=job.get("lod"), save=False)
			if job.get("make_lods"):
				rep["lods"] = H.make_lods(s, slot, save=False)
			rec = H.block(s).get(slot)
			rep["text"] = f"{H.LABELS[slot]}: {rec['id']}, lift {rec['lift_mm']:g} mm, volume {rec['volume']:g}, colour {rec['colour']['preset']}"
			if made:
				rep["text"] = (f"made {rep['guides']['id']} from {made['guides']} guides of {made['object']}"
				               + (f" ({made['left_out']} left out)" if made["left_out"] else "") + chr(10) + rep["text"])
	except (H.HairError, ValueError) as e:
		rep["error"] = str(e)
	rep["hair"] = json.loads(json.dumps(H.block(s)))
	rep["fingerprints"] = {}
	for sl, rec in H.block(s).items():
		ob = bpy.data.objects.get(rec["object"])
		if ob is not None:
			rep["fingerprints"][sl] = fingerprint(ob)
	return rep


def main():
	job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
	s = E.load(job["session"])
	rep = run(job, s)
	if "error" not in rep:
		E.save(s)
		bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath)
	json.dump(rep, open(os.path.join(os.path.dirname(os.path.abspath(job["session"])), "hair_report.json"), "w"), indent=1)


if __name__ == "__main__":
	main()
