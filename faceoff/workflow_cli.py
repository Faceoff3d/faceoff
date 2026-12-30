# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off command line for the photo checker and snapshots (P6-01, P6-03). cli.py hands these commands over:

    python -I faceoff/cli.py check-photos <photos or folders> [--out dir]
        a table, photo_check.json and photo_check.jpg (the contact sheet) in dir (default ./photo_check)
    python -I faceoff/cli.py snapshot save    --session <dir>/session.json [--name "text"]
    python -I faceoff/cli.py snapshot list    --session <dir>/session.json
    python -I faceoff/cli.py snapshot restore --session <dir>/session.json --id <id, start of an id, or name>
    python -I faceoff/cli.py snapshot rename  --session <dir>/session.json --id <id> --name "new name"
    python -I faceoff/cli.py snapshot delete  --session <dir>/session.json --id <id>
    python -I faceoff/cli.py snapshot compare --session <dir>/session.json --a <id> [--b <id or current>]
        prints the table and writes compare_<a>_<b>.jpg beside the session: front and side of both heads and the
        difference map (blue is the same, red is 5 mm or more)

save, restore and compare run Blender without a window on the session's .blend; list, rename and delete only read
and write the snapshot files. Like the other cli.py commands, do not run these on a session that is open in the panel.
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_run  # noqa: E402
import checker  # noqa: E402
import cli  # noqa: E402
import session_format as F  # noqa: E402
import snapshot_store as S  # noqa: E402


def resolve(folder, ref):
	"""A snapshot id from an id, the start of an id or an exact name."""
	if ref == "current":
		return ref
	metas = S.listing(folder)
	hit = [m for m in metas if m["id"] == ref] or [m for m in metas if m["id"].startswith(ref)] or \
		[m for m in metas if m["name"] == ref]
	if len(hit) != 1:
		sys.exit(f"{'no snapshot' if not hit else 'more than one snapshot'} matches {ref!r}; run snapshot list")
	return hit[0]["id"]


def _need(value, verb, what):
	if not value:
		sys.exit(f"snapshot {verb} needs {what}; run snapshot list to see the snapshots")


def blender_job(session_path, job, script="headless_snapshots.py"):
	spath = os.path.abspath(session_path)
	sess, _ = F.load_file(spath)
	blend, notes = blender_run.resolve(spath, sess)
	for n in notes:
		print("note:", n)
	job = dict(job, session=spath)
	jp = os.path.join(os.path.dirname(spath), "snapshot_job.json")
	json.dump(job, open(jp, "w"))
	log = os.path.join(os.path.dirname(spath), "snapshot_blender.log")
	ok, text = blender_run.run(cli.blender(), blend, os.path.join(HERE, script), jp, result_file=jp + ".result.json", log_path=log)
	if not ok:
		print("FAILED:", blender_run.reason(text))
		print("end of", log)
		print(chr(10).join(text.splitlines()[-25:]))
		sys.exit(1)
	return json.load(open(jp + ".result.json"))


def draw_compare(npz, path, rows, labels, max_mm):
	"""compare_<a>_<b>.jpg: front and side of both heads, then the difference map, drawn from the head's triangles
	(Blender: x to the right, the head faces -y, z up; the view direction is the way the camera looks)."""
	import numpy as np
	from PIL import Image, ImageDraw
	d = np.load(npz)
	tri, Xa, Xb, diff, full = d["tri"], d["Xa"], d["Xb"], d["diff_mm"], float(d["full_mm"])
	t = np.clip(diff / full, 0, 1)
	heat = np.stack([np.clip(4 * t - 2, 0, 1), np.clip(np.minimum(4 * t, 4 - 4 * t), 0, 1), np.clip(2 - 4 * t, 0, 1)], 1)
	size = 360
	span = float(max(np.ptp(Xa[:, k]) for k in range(3))) * 1.1
	cz = float(Xa[:, 2].mean())
	cx, cy = float(Xa[:, 0].mean()), float(Xa[:, 1].mean())

	def panel(X, side, colours, title):
		if side:       # seen from the head's left: depth runs along x, the face is on the left of the picture
			u, depth, view = -(X[:, 1] - cy), X[:, 0], np.array([1.0, 0.0, 0.0])
		else:          # seen from the front
			u, depth, view = X[:, 0] - cx, X[:, 1], np.array([0.0, 1.0, 0.0])    # the camera in front looks along +y
		sc = size / span
		px_, py_ = u * sc + size / 2, size / 2 - (X[:, 2] - cz) * sc
		n = np.cross(X[tri[:, 1]] - X[tri[:, 0]], X[tri[:, 2]] - X[tri[:, 0]])
		n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
		facing = n @ -view                       # above 0: the triangle faces the viewer
		# the viewer looks along `view`; farther triangles are drawn first
		far = depth[tri].mean(1) * (1 if view.sum() > 0 else -1)
		im = Image.new("RGB", (size, size + 24), (40, 42, 46))
		dr = ImageDraw.Draw(im)
		for k in np.argsort(-far):
			if facing[k] <= 0:
				continue
			base = colours[tri[k]].mean(0)
			shade = 0.3 + 0.7 * min(1.0, facing[k])
			dr.polygon([(px_[i], py_[i]) for i in tri[k]], fill=tuple(int(255 * min(1, shade * b)) for b in base))
		dr.text((6, size + 6), title, fill=(235, 235, 240))
		return im

	grey = np.full((len(Xa), 3), 0.85)
	cols = ((f"A: {labels[0][:30]}", Xa, grey), (f"B: {labels[1][:30]}", Xb, grey),
	        ("Difference: blue 0, red %g mm" % full, Xb, heat))
	sheet = Image.new("RGB", (size * 3, (size + 24) * 2 + 40), (30, 31, 34))
	for i, (label, X, col) in enumerate(cols):
		sheet.paste(panel(X, False, col, label + " (front)"), (i * size, 0))
		sheet.paste(panel(X, True, col, label + " (side)"), (i * size, size + 24))
	ImageDraw.Draw(sheet).text((8, (size + 24) * 2 + 12),
	                           f"Largest difference {max_mm:.2f} mm. A is {labels[0]}, B is {labels[1]}.", fill=(235, 235, 240))
	sheet.save(path, quality=90)


def table(rows, labels):
	w = max(len(r[0]) for r in rows) + 2
	lines = [f"{'':{w}}{'A: ' + labels[0][:24]:30}{'B: ' + labels[1][:24]:30}"]
	lines += [f"{r[0]:{w}}{str(r[1]):30}{str(r[2]):30}" for r in rows]
	return "\n".join(lines)


def request_views(argv):
	"""cli.py request-views --session <session.json> [--out dir] [--anchors "text"] [--include-back]"""
	ap = argparse.ArgumentParser(prog="cli.py request-views")
	ap.add_argument("--session", required=True)
	ap.add_argument("--out")
	ap.add_argument("--anchors", default="", help="one line about the person for the prompts (age, skin, hair, brows, eyes, nose, lips); left out when not given")
	ap.add_argument("--name", default="", help="the person's name for the prompts (default: the session's name when it is a real one, else \"the person\")")
	ap.add_argument("--include-back", action="store_true")
	a = ap.parse_args(argv)
	import missing_views as MV
	sess, _ = F.load_file(os.path.abspath(a.session))
	sess.setdefault("out_dir", os.path.dirname(os.path.abspath(a.session)))
	photos = [v["path"] for v in sess["views"] if v.get("enabled", True) and v.get("kind") != "generated"]
	model = os.path.join(HERE, "models", "face_landmarker.task")
	work = checker.make_work()
	try:
		res = checker.keep_sources(checker.analyse(checker.detect(photos, model, work)), work)
	finally:
		shutil.rmtree(work, ignore_errors=True)
	try:
		made = MV.write_request(sess, res, a.out, a.anchors, a.include_back, name=a.name)
	except ValueError as e:
		sys.exit(str(e))
	print(made["coverage"]["line"])
	print("wanted: " + "; ".join(v["label"] for v in made["views"]))
	print("request folder:", made["folder"])
	print(chr(10).join("  " + f for f in made["files"]))
	print("Next: make the pictures in your Gemini app (see README.txt in that folder), "
	      "then: cli.py add-generated --session ... <pictures>")


def sess_views(session_path):
	sess, _ = F.load_file(os.path.abspath(session_path))
	return sess.get("views") or []


def add_generated(argv):
	"""cli.py add-generated --session <session.json> <pictures>"""
	ap = argparse.ArgumentParser(prog="cli.py add-generated")
	ap.add_argument("--session", required=True)
	ap.add_argument("pictures", nargs="+")
	a = ap.parse_args(argv)
	r = blender_job(a.session, {"paths": [os.path.abspath(p) for p in a.pictures]}, "headless_views.py")
	print("added:", ", ".join(r["added"]) or "nothing new")
	for name, weight, message, has_cam in r["summary"]:
		print(f"  {name}: weight {weight:g}. {message if has_cam else 'No face found: not used.'}")
	off = [v["name"] for v in sess_views(a.session) if not v.get("enabled", True)]
	print("miss px:", {k: v for k, v in r["miss_px"].items() if v is not None and k not in off})
	if off:
		print("not in this fit (switched off, so no miss is given): " + ", ".join(off))


def main(argv):
	if argv[0] == "check-photos":
		return checker.cli_main(argv[1:])
	if argv[0] == "request-views":
		return request_views(argv[1:])
	if argv[0] == "add-generated":
		return add_generated(argv[1:])
	if argv[0] == "batch":
		import batch
		return batch.cli_main(argv[1:])
	ap = argparse.ArgumentParser(prog="cli.py snapshot")
	ap.add_argument("verb", choices=["save", "list", "restore", "rename", "delete", "compare"])
	ap.add_argument("--session", required=True)
	ap.add_argument("--name")
	ap.add_argument("--id")
	ap.add_argument("--a")
	ap.add_argument("--b", default="current")
	a = ap.parse_args(argv[1:])
	spath = os.path.abspath(a.session)
	folder = os.path.join(os.path.dirname(spath), S.FOLDER)
	if a.verb == "list":
		metas = S.listing(folder)
		for m in metas:
			sm = m.get("summary") or {}
			print(f"{m['id']}  {m['created']}  {'auto ' if m.get('auto') else '     '}{m['name']}  "
			      f"({sm.get('pins', '?')} pins, {sm.get('photos_fitted', '?')} photos fitted)")
		print(f"{len(metas)} snapshot(s) in {folder}"
		      + (f". Over {S.WARN_ABOVE}: delete the ones you do not need." if len(metas) > S.WARN_ABOVE else ""))
	elif a.verb == "save":
		r = blender_job(spath, {"verb": "save", "name": a.name})
		print(f"saved {r['meta']['id']}  {r['meta']['name']}  ({r['seconds']} s)")
	elif a.verb == "restore":
		_need(a.id, "restore", "--id <snapshot id or name>")
		r = blender_job(spath, {"verb": "restore", "id": resolve(folder, a.id)})
		print(f"restored {a.id} ({r['seconds']} s)" + "".join("\n  note: " + n for n in r.get("notes", [])))
	elif a.verb == "rename":
		_need(a.id, "rename", "--id <snapshot id or name>")
		_need(a.name, "rename", "--name <the new name>")
		blender_job(spath, {"verb": "rename", "id": resolve(folder, a.id), "name": a.name})
		print("renamed")
	elif a.verb == "delete":
		_need(a.id, "delete", "--id <snapshot id or name>")
		blender_job(spath, {"verb": "delete", "id": resolve(folder, a.id)})       # the file and its copy in the .blend
		print("deleted")
	else:
		_need(a.a, "compare", "--a <snapshot id or name> (and --b for a second snapshot; without --b it is compared with the fit now)")
		ia, ib = resolve(folder, a.a), resolve(folder, a.b)
		npz = os.path.join(os.path.dirname(spath), f"compare_{ia}_{ib}.npz")
		r = blender_job(spath, {"verb": "compare", "a": ia, "b": ib, "npz": npz})
		pic = os.path.join(os.path.dirname(spath), f"compare_{ia}_{ib}.jpg")
		draw_compare(npz, pic, r["rows"], r["labels"], r["max_mm"])
		os.remove(npz)
		print(table(r["rows"], r["labels"]))
		print(f"largest difference {r['max_mm']:.3f} mm, average {r['mean_mm']:.3f} mm  ({r['seconds']} s)")
		print("compare picture:", pic)
