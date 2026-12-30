# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off job runner inside Blender (no window). cli.py starts it:

    blender -b <file.blend> -P headless.py -- <job.json>

The job is a dictionary:
    out          folder for the session, the checks and the saved .blend
    object       head mesh name (new sessions only)
    session      path of an existing session.json to continue (optional)
    photos       pictures to add (optional)
    settings     values to change: rigidity, symmetry, auto_weight, manual_weight, n_controls, and any other
                 setting of the session (cli.py --set; the Better fit settings are listed in docs/fit.md) (optional)
    hints        {"<photo>": "front" | "left" | "back" | "right"}: from where a photo without a face was taken (optional)
    start        {"<slider>": value}: starting-shape sliders to set (the others stay); {} puts every slider back to 0.
                 Built-in heads only (cli.py --start) (optional)
    guess_start  true to set the starting-shape sliders from the photos first (cli.py --guess-start) (optional)
    views        per-photo switches: {"<name>": {"enabled": bool, "use_expression": bool, "auto_focal": bool,
                 "focal_35mm": number}} (optional)
    clear_manual true, or a list of photo names, to remove hand pins first (optional)
    pins         hand pins to add: [{"view": name, "at": [x, y], "to": [x, y]}] in photo pixels (optional)
    reset        true to forget the fitted shape and cameras first (optional)
    pose_only    true to fit cameras only
    texture      true (or a dictionary of bake_texture options) to bake the head texture from the photos
    only         "texture_out": no fit; run the actions in "texture_out" on the made texture (texture_out.run) and
                 write <out>/texture_out_report.json
    render       true to render the character through every photo's camera
    expressions  "fit" (rebuild the ARKit shapes for the fitted face), "restore" (the originals), "learn" (from the
                 expression photos) or "forget" (remove what was learnt); writes <out>/expressions_check.png
    save_blend   path to save the .blend with the fit (default <out>/faceoff.blend; an old <out>/facefit.blend is kept)
Writes <out>/session.json, <out>/report.json, <out>/overlay_<photo>.json and, with render, match_<photo>.png.
report.json carries "metrics" (faceoff/metrics.py): folded faces, largest offset, each photo's miss.
"""
import json
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from faceoff import blender_run as BR  # noqa: E402
from faceoff import engine as E  # noqa: E402
from faceoff import metrics as M  # noqa: E402
from faceoff import views as V  # noqa: E402


def link_into_scene(names, scene=None):
	"""Put the head and its followers in the scene when the file holds them outside every scene (the default head
	files are asset files: their objects sit in a collection no scene uses). Without this Blender never evaluates
	their modifiers or animation, and the saved .blend opens with nothing in view."""
	scene = scene or bpy.context.scene
	for name in names:
		ob = bpy.data.objects.get(name)
		if ob is None or ob.users_scene:
			continue
		col = next((c for c in ob.users_collection if c is not scene.collection), None)
		if col is not None:                         # the object is in no scene, so neither is this collection
			scene.collection.children.link(col)
		else:
			scene.collection.objects.link(ob)


def main():
	job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
	out = os.path.abspath(job["out"])
	os.makedirs(out, exist_ok=True)
	spath = job.get("session")
	if spath and os.path.exists(spath):
		s = E.load(spath)
	else:
		s = E.new_session(job["object"], followers=job.get("followers"), out_dir=out,
		                  mediapipe_model=job.get("mediapipe_model"))
	s["out_dir"] = out
	link_into_scene([s["head"]] + list(s.get("followers") or []))
	if job.get("only") == "texture_out":       # P3-04, P3-05: game texture, repaint hand-off, extra maps
		from faceoff import texture_out
		rep = {"ok": True, "texture_out": texture_out.run(s, job.get("texture_out") or [])}
		json.dump(rep, open(os.path.join(out, "texture_out_report.json"), "w"), indent=1)
		bpy.ops.wm.save_as_mainfile(filepath=BR.write_target(out, s.get("blend")), copy=True)
		E.log("done: ok")
		return
	s["settings"].update(job.get("settings") or {})
	notes = []
	if job.get("reset"):
		E.reset_shape(s)
	if not s.get("bind") or s["bind"].get("verts") != len(E.head_object(s).data.vertices):
		E.bind(s)
	if job.get("photos"):
		E.add_photos(s, job["photos"])
	for name, ch in (job.get("views") or {}).items():
		v = E.get_view(s, name)
		for k in ("enabled", "use_expression", "auto_focal"):
			if k in ch:
				v[k] = bool(ch[k])
		if ch.get("use_expression"):
			s["settings"]["use_expressions"] = True      # asked for by name: expressions are allowed (P1-11)
		if "focal_35mm" in ch:
			# the same call the panel's Focal length field makes: the value is marked as the user's own ("user"), so
			# the panel does not label it "default" afterwards, and an older estimate is forgotten
			V.set_focal(s, name, float(ch["focal_35mm"]))
			v["cam"] = None
	for name, way in (job.get("hints") or {}).items():      # P2-00: cli.py --hint photo=direction
		E.direction_hint(s, name, way)
	cm = job.get("clear_manual")
	if cm is True:
		E.remove_manual_pins(s)
	elif cm:
		for name in cm:
			E.remove_manual_pins(s, name)
	if job.get("pins"):
		if any(not E.get_view(s, p["view"]).get("cam") for p in job["pins"]):
			E.solve(s, pose_only=True)
		for p in job["pins"]:
			pin = E.add_pin(s, p["view"], p["at"], p.get("to"))
			if pin is None:
				notes.append(f"pin at {p['at']} on {p['view']} missed the head; not added")
	if job.get("start") is not None or job.get("guess_start") or job.get("face") is not None:      # P2-05b: cli.py --start, --guess-start
		from faceoff import fit_start as FS
		if FS.kind_of(s) is None:
			raise RuntimeError(FS.ONLY_BUILT_IN + ": --start, --face and --guess-start cannot be used on this head.")
		changed = False
		if job.get("face") is not None and job["face"] != FS.face(s):
			changed = FS.set_face(s, job["face"])
		if job.get("start") is not None:
			changed = FS.set_values(s, {**FS.values(s), **job["start"]} if job["start"] else {}) or changed
		if job.get("guess_start"):
			was = FS.values(s)
			g = FS.guess(s, log=E.log)                 # from the plain head; sliders given by name are put back on top
			if job.get("start"):
				FS.set_values(s, {**g["values"], **job["start"]}, guessed=True)
				s["start"]["own"] = True               # or a guess would run again, over the sliders given by name
			changed = FS.values(s) != was or changed
		if (changed or FS.stale(s)) and not job.get("pose_only"):
			E.reset_shape(s)                           # as the panel does: Start over from the new starting shape, pins kept
	rep = E.solve(s, pose_only=bool(job.get("pose_only")))
	rep["notes"] = notes
	if (s.get("start") or {}).get("values") or job.get("start") is not None or job.get("guess_start"):
		rep["start"] = {"values": dict((s.get("start") or {}).get("values") or {}), "guessed": bool((s.get("start") or {}).get("guessed")),
		                "face": (s.get("start") or {}).get("face") or ""}
	if rep.get("ok"):
		rep["metrics"] = M.fit_metrics(s)
	for v in s["views"]:
		json.dump(E.overlay_data(s, v["name"]), open(os.path.join(out, f"overlay_{v['name']}.json"), "w"))
	if job.get("texture") and rep.get("ok"):
		rep["texture"] = E.bake_texture(s, **(job["texture"] if isinstance(job["texture"], dict) else {}))
	if job.get("expressions") and rep.get("ok"):      # P4-01, P4-02: "fit", "restore", "learn" or "forget"
		from faceoff import personal_shapes
		rep["expressions"] = personal_shapes.run_option(s, job["expressions"], out)
	if job.get("render") and rep.get("ok"):
		rep["matches"] = E.render_matches(s, out)
	blend = job.get("save_blend") or os.path.join(out, "faceoff.blend")
	old = os.path.join(out, "facefit.blend")      # a session made under the old name keeps its file
	if not job.get("save_blend") and os.path.exists(old) and not os.path.exists(blend):
		blend = old
	s["blend"] = blend
	E.save(s, path=os.path.join(out, "session.json"))
	bpy.ops.wm.save_as_mainfile(filepath=blend, copy=True)
	rep["session"] = os.path.join(out, "session.json")
	rep["blend"] = blend
	rep["photos"] = [{"name": v["name"], "found": v.get("found"), "enabled": v["enabled"], "turn_deg": v.get("yaw"),
	                  "use_expression": v.get("use_expression"), "pins": len(v["pins"]),
	                  "has_camera": bool(v.get("cam"))} for v in s["views"]]
	json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
	E.log("done:", "ok" if rep.get("ok") else rep.get("why"))


main()
