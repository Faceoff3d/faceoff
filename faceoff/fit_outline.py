# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off automatic outline fitting inside Blender (P2-01): what the fit asks of the photos' outlines.
A feature module of fit_extras.py (plan/phase_02_better_fit/RESEARCH.md 2.4); nobody calls it directly.

    before(...)        a full fit: the photos' outlines are found (segment.py, once per photo), given to the
                       solver with the rim candidates of the head, and the solver pairs and pulls (outline.py).
                       A quick re-fit or a pin drag: the last full fit's pairs are given ready-made, as sliding
                       pins, so nothing is paired again and the head does not jump when the mouse is let go
    after(...)         the outline miss of every photo into the photo and the report; the pairs kept in memory
    overlay(...)       the photo's outline and the pulls, for check pictures
    row_note(...)      "6 px, outline 4 px" beside a photo
    draw(...)          the photo's outline over the camera view (Show outline)
    reset(session)     Start over: the kept pairs are forgotten

Settings (the session's; the panel is ui_outline.py):
    outline_strength   0 (off) to 3. At 0 nothing here runs and the fit is the plain fit to the last digit. At 1
                       a photo's whole outline weighs a quarter of its face points
    hair_mm            the skull stays at least this far inside a hair outline

With the environment variable FACEOFF_OUTLINE_MEASURE set, the outlines are also found and measured at
strength 0 (they still do not pull). The tests and the tables in docs/fit.md use it for the "off" figures.

The pull is not allowed to touch the cameras (the face points place them), pairs only like with like (skull
with hair line, ear with ear, the rest of the face with the cheek, jaw and profile outline, the neck with
nothing), and holds the ears twice as stiff while it pulls. A hood or a hat switches the skull's part off for
that photo; an outline that is not a head round the face is not used at all. Both are said in the log, in the
photo's row and in the panel.
"""
import hashlib
import json
import os
import subprocess
import tempfile

import numpy as np

from . import fit_extras as FX
from . import outline as OL
from . import regions as RG
from . import solver as S

HERE = os.path.dirname(os.path.abspath(__file__))
SHARE = 0.25            # at strength 1 a photo's whole outline weighs this share of its face points
EXPRESSION = 0.5        # a photo fitted with an expression: an open mouth moves the jaw's outline, the pins do not follow it
ROUNDS = 3              # how often a full fit pairs the rim with the outline again
EAR_STIFF = 2.0         # the ears are this much stiffer while the outline pulls
LOOSE_STIFF = 3.0       # and the skull and the neck, which the outline does not hold from both sides
MAX_POINTS = 600        # outline points given to the solver, evenly thinned
TURNED = 3.0            # degrees: kept pairs are thrown away when the photo's camera has turned more than this
NEAR_HAND_PIN = 0.02    # metres: within this of a hand pin the outline pulls at 5% (hand pins win)
ORANGE, YELLOW, PULL = (1.0, 0.55, 0.0, 0.95), (1.0, 0.92, 0.25, 0.8), (1.0, 0.55, 0.0, 1.0)

_files = {}             # outline file -> (key, arrays)
_kept = {}              # (head, photo) -> the last full fit's pairs
_base = {}              # head -> {"U0": that fit's first shape, "U": the shape it ended with, "m"}
NEAR_FIT = 0.006        # metres: a session whose offsets are further than this from the last fit's is another state (an undo)
_state = {"segment_failed": False}


def _engine():
	from . import engine as E
	return E


def strength(session):
	try:
		return max(0.0, float((session.get("settings") or {}).get("outline_strength") or 0.0))
	except (TypeError, ValueError):
		return 0.0


def hair_m(session):
	try:
		return max(0.0, float((session.get("settings") or {}).get("hair_mm", 8.0))) / 1000.0
	except (TypeError, ValueError):
		return 0.008


def measures_when_off():
	return bool(_engine().env_setting("OUTLINE_MEASURE"))


def active(session):
	"""Whether the outlines are looked at in this session's fits at all."""
	return strength(session) > 0 or measures_when_off()


# ---------------------------------------------------------------- the photos' outlines
def outline_dir(session):
	return os.path.join(session.get("out_dir") or tempfile.gettempdir(), "outline")


def face_points(view):
	"""(the automatic face points of a photo in pixels, their MediaPipe numbers), or (None, None)."""
	w, h = view["size"]
	pts, lm = [], []
	for p in view["pins"]:
		if p.get("kind") == "auto" and p.get("lm") is not None:
			pts.append([round(p["uv"][0] * w + w / 2, 1), round(p["uv"][1] * w + h / 2, 1)])
			lm.append(int(p["lm"]))
	return (pts, lm) if len(pts) >= 8 else (None, None)


def _picture(view):
	"""What an outline was cut out of: the picture file and which of its faces."""
	return [view.get("path"), view.get("face_index")]


def _current(view, info):
	"""Whether this cut-out is of the picture the photo shows now (one stored without the note counts as current)."""
	return info.get("of") is None or info["of"] == _picture(view)


def _has_outline(view):
	o = view.get("outline")
	return isinstance(o, dict) and _current(view, o) and (o.get("file") is None or os.path.exists(o["file"]))


def ensure_outlines(session, names=None):
	"""Find the outline of every photo that has none yet (segment.py in the system Python, about half a second
	a photo). Sets view["outline"]; returns the names done now. Never raises: without OpenCV the fit carries on
	without outlines and the log says so, once."""
	E = _engine()
	todo = [v for v in session["views"] if (names is None or v["name"] in names) and not _has_outline(v)]
	if not todo or _state["segment_failed"]:
		return []
	out = outline_dir(session)
	os.makedirs(out, exist_ok=True)
	jp = os.path.join(out, "job.json")
	items = []
	for v in todo:
		pts, lm = face_points(v)
		# a folder of its own per picture: two heads, or two sessions beside one file, may both have a photo "1"
		tag = hashlib.sha1(json.dumps([os.path.normcase(str(v["path"])), v.get("face_index")]).encode()).hexdigest()[:8]
		items.append({"name": v["name"], "path": v["path"], "face": pts, "face_lm": lm, "yaw": v.get("yaw"),
		              "out": os.path.join(out, tag)})
	with open(jp, "w", encoding="utf-8") as f:
		json.dump({"out": out, "items": items}, f)
	py = E.env_setting("PYTHON", "python")
	try:
		r = subprocess.run([py, "-I", os.path.join(HERE, "segment.py"), jp], capture_output=True, text=True)
		failed = r.returncode != 0
		err = r.stderr[-300:]
	except OSError as e:
		failed, err = True, str(e)
	if failed:
		_state["segment_failed"] = True
		E.log("the photos' outlines could not be found (needs the system Python with OpenCV); the fit goes on without them: " + err)
		return []
	with open(os.path.join(out, "segment.json"), encoding="utf-8") as f:
		res = json.load(f)
	done = []
	for v, it in zip(todo, res):
		info = {"file": it.get("outline") if it.get("ok") else None, "mask": it.get("mask"), "points": it.get("points", 0),
		        "method": it.get("method"), "skull": bool(it.get("skull")) and bool(it.get("ok")),
		        "hair_share": it.get("hair_share"), "skin_share": it.get("skin_share"), "of": _picture(v)}
		if not it.get("ok"):
			info["note"] = "outline not used: " + (it.get("why") or "none was found")
			E.log(f"{v['name']}: {info['note']}")
		elif it.get("note"):
			info["note"] = it["note"]
			E.log(f"{v['name']}: {info['note']}")
		v["outline"] = info
		if it.get("ok"):
			done.append(v["name"])
	E.log(f"outlines found for {len(done)} of {len(todo)} photos")
	return done


def read_outline(view):
	"""{"uv", "n", "kind", "part"} of a photo's outline (at most MAX_POINTS, evenly thinned), or None."""
	info = view.get("outline")
	path = info.get("file") if isinstance(info, dict) else None
	if not path or not _current(view, info) or not os.path.exists(path):
		return None
	key = (path, os.path.getmtime(path))
	if _files.get(path, (None,))[0] != key:
		d = np.load(path)
		uv, n, kind = d["uv"], d["n"], d["kind"]
		part = d["part"] if "part" in d.files else np.where(kind == OL.HAIR, OL.P_SKULL, OL.P_UNKNOWN).astype(np.uint8)
		if len(uv) > MAX_POINTS:
			pick = np.linspace(0, len(uv) - 1, MAX_POINTS).round().astype(int)
			uv, n, kind, part = uv[pick], n[pick], kind[pick], part[pick]
		if len(_files) > 64:
			_files.clear()
		_files[path] = (key, {"uv": uv, "n": n, "kind": kind, "part": part})
	return _files[path][1]


def used_outline(view):
	"""A photo's outline as the fit uses it: without the neck and shoulders, and without the hair line when
	that is a hood or a hat. None when the photo has none."""
	o = read_outline(view)
	if o is None:
		return None
	keep = (o["part"] != OL.P_NECK) & (o["kind"] != OL.CLOTHES)
	if not (view.get("outline") or {}).get("skull", True):
		keep &= o["part"] != OL.P_SKULL
	return {k: x[keep] for k, x in o.items()}


# ---------------------------------------------------------------- the head's side
def _candidates(session, b, X0):
	"""What stays the same for a head from fit to fit, kept on its control layout: the vertices that may be on
	the rim, the triangles between them, their regions and body-fade, and the other vertices that hide the rim."""
	E = _engine()
	memo = S._memo(b)
	if "fit_outline" not in memo:
		ob = E.head_object(session)
		region = np.asarray(b.region)
		cand = region[E.visible_host(ob, X0, region)]
		occ = np.zeros((0, 3))          # the body below the neck is not fitted: it must not hide the jaw's underside
		ob.data.calc_loop_triangles()
		tri = np.empty(len(ob.data.loop_triangles) * 3, dtype=np.int32)
		ob.data.loop_triangles.foreach_get("vertices", tri)
		where = np.full(len(X0), -1, np.int64)
		where[cand] = np.arange(len(cand))
		tri = where[tri.reshape(-1, 3)]
		tri = tri[(tri >= 0).all(1)]
		creg = RG.classify(X0[cand], RG.landmarks(session, X0))
		memo["fit_outline"] = {"cand": cand, "occ": occ, "tri": tri, "creg": creg, "cfade": np.asarray(b.fade)[cand].copy()}
	return memo["fit_outline"]


def _auto_weight(view, sv):
	"""The summed weight of a photo's automatic pins, as the solver's view has them."""
	hand = {p["v"] for p in view["pins"] if p.get("kind") == "manual"}
	vert, w = np.asarray(sv.vert), np.asarray(sv.weight, float)
	if not hand:
		return float(w.sum())
	return float(w[~np.isin(vert, list(hand))].sum())


def _one_weight(session, view):
	"""par[0] of a photo: the share of its face points' weight the whole outline gets."""
	return strength(session) * SHARE * (EXPRESSION if view.get("use_expression") else 1.0)


def outline_data(session, view, sv, b, X0, normals):
	"""A photo's outline data for the solver (outline.py's dictionary), or None when it has no usable outline."""
	o = used_outline(view)
	if o is None or len(o["uv"]) < 8:
		return None
	c = _candidates(session, b, X0)
	cand = c["cand"]
	cw = c["cfade"].copy()
	hand = [p["v"] for p in view["pins"] if p.get("kind") == "manual"]
	if hand:      # hand pins win: the outline hardly pulls within 2 cm of one
		d = np.linalg.norm(X0[cand][:, None, :] - X0[hand][None, :, :], axis=2).min(1)
		cw *= np.where(d < NEAR_HAND_PIN, 0.05, 1.0)
	wsum = 1.0 if sv is None else _auto_weight(view, sv)
	data = {"cand": cand, "cn": normals[cand], "cw": cw, "occ": c["occ"], "tri": c["tri"], "creg": c["creg"],
	        "cfade": c["cfade"], "uv": o["uv"], "n": o["n"], "kind": o["kind"], "part": o["part"],
	        "wsum": np.array([wsum]), "hold": held_controls(session, b, X0),
	        "cstiff": correction_stiffness(session, b, X0),
	        "par": np.array([_one_weight(session, view) if wsum > 0 else 0.0, hair_m(session), 0.0])}
	Xr = FX.rest(session, X0)
	if Xr is not X0:                       # the starting shape (P2-05) lies under the candidates as well
		data["cbase"] = (np.asarray(Xr) - X0)[cand]
	return data


def _control_regions(session, b, X0):
	memo = S._memo(b)
	if "fit_outline_regions" not in memo:
		memo["fit_outline_regions"] = np.asarray(RG.classify(b.C, RG.landmarks(session, X0)), int)
	return memo["fit_outline_regions"]


def held_controls(session, b, X0):
	"""The control points that stay where the face points put them while the outline pulls: the eyes'. No
	outline says anything about them, and holding them is what keeps the whole head from sliding towards a
	camera to look bigger in its photo."""
	return np.where(_control_regions(session, b, X0) == RG.REGIONS.index("eyes"))[0]


def correction_stiffness(session, b, X0):
	"""Per control point: how many times as stiff the outline's correction is there. The ears flare easily; the
	skull and the neck are held by no two-sided pair and were dragged along with the ears (10 mm on average)."""
	reg = _control_regions(session, b, X0)
	out = np.ones(len(reg))
	out[reg == OL.R_EARS] = EAR_STIFF
	out[(reg == OL.R_SKULL) | (reg == OL.R_NECK)] = LOOSE_STIFF
	return out


def ear_stiffness(session, b, X0):
	"""Per control point: the ears EAR_STIFF times as stiff, the rest 1 (multiplied with regional stiffness)."""
	return [EAR_STIFF if r == OL.R_EARS else 1.0 for r in _control_regions(session, b, X0)]


# ---------------------------------------------------------------- pairs kept for quick re-fits and drags
def _key(session, view):
	return (session.get("head"), view["name"])


def _angle(Ra, Rb):
	c = (np.trace(np.asarray(Ra, float).T @ np.asarray(Rb, float)) - 1.0) / 2.0
	return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def kept_pairs(session, view, b=None):
	"""The last full fit's pairs of this photo ({"vert", "q", "n", "w"} as arrays, the weights at today's
	strength), or None: none were kept, the head or its control layout changed, the strength is 0 or the photo's
	camera has turned more than TURNED degrees since."""
	k = _kept.get(_key(session, view))
	s = strength(session)
	if k is None or s <= 0 or not view.get("cam"):
		return None
	if k["of"] != _picture(view) + [session.get("out_dir")]:      # another file's session, or another picture by now
		return None
	if b is not None and k["m"] != b.m:
		return None
	if _angle(k["R"], view["cam"]["R"]) > TURNED:
		_kept.pop(_key(session, view), None)
		return None
	return {"vert": k["vert"], "q": k["q"], "n": k["n"], "w": k["w"] * (s / k["strength"]), "target": k["target"]}


def _keep(session, view, sv, got, b, U, Xr):
	"""Keep a full fit's pairs of one photo for the quick re-fits and drags that follow, frozen where the fit
	left the head (outline.freeze). U: the fitted offsets; Xr: the rest shape under them."""
	if not got or not len(got.get("vert") or []):
		_kept.pop(_key(session, view), None)
		return 0
	vert = np.asarray(got["vert"], int)
	now = np.asarray(Xr)[vert] + b.weights(vert) @ U
	_kept[_key(session, view)] = {"of": _picture(view) + [session.get("out_dir")],
	                              "vert": vert, "q": OL.freeze(got["q"], got["n"], now, sv.R, sv.t, sv.f),
	                              "target": np.asarray(got["q"], float).reshape(-1, 2),
	                              "n": np.asarray(got["n"], float).reshape(-1, 2), "w": np.asarray(got["w"], float),
	                              "R": np.asarray(sv.R, float).copy(), "strength": strength(session), "m": b.m}
	return len(got["vert"])


def _give_quick(session, pairs, b, X0):
	"""A quick re-fit: the solver gets the first shape of the last full fit and every photo's kept pairs, and
	fits the same correction on top of it as that fit did (outline.solve_rounds), so the head stays where the
	full fit left it until a pin says otherwise. -> whether it was given (False: nothing kept, or the session's
	shape is no longer that fit's, after an undo for one)."""
	k0 = _base.get(session.get("head"))
	if k0 is None or k0["m"] != b.m or session.get("U") is None or len(session["U"]) != b.m:
		return False
	if float(np.abs(np.asarray(session["U"], float) - k0["U"]).max()) > NEAR_FIT:
		return False
	Xr = FX.rest(session, X0)
	common = {"u0": k0["U0"], "hold": held_controls(session, b, X0), "cstiff": correction_stiffness(session, b, X0)}
	n = 0
	for v, sv in pairs:
		o = dict(common, par=np.array([_one_weight(session, v), hair_m(session), 0.0]))
		k = kept_pairs(session, v, b)
		if k is not None:
			o.update(rv=k["vert"], rq=k["q"], rn=k["n"], rw=k["w"])
			if Xr is not X0:
				o["rbase"] = (np.asarray(Xr) - X0)[k["vert"]]
			n += len(k["vert"])
		sv.outline = o
	if not n:
		for _, sv in pairs:
			sv.outline = None
	return n > 0


def _give_ready_made(session, pairs, b, X0):
	"""A quick re-fit or a drag: every photo's kept pairs go after its own pins as sliding pins."""
	Xr = FX.rest(session, X0)
	n = 0
	for v, sv in pairs:
		k = kept_pairs(session, v, b)
		if k is None:
			continue
		was = {a: getattr(sv, a, None) for a in OL.KEPT}
		OL.add_pins(sv, was, k["vert"], k["q"], k["n"], k["w"], 0.0,
		            None if Xr is X0 else (np.asarray(Xr) - X0)[k["vert"]])
		n += len(k["vert"])
	return n


# ---------------------------------------------------------------- the hooks
def before(session, pairs, basis, X0, normals, quick=False, pose_only=False, stage="shape"):
	if stage in ("cameras", "hand") or not active(session):
		return None
	pulls = strength(session) > 0 and not pose_only
	options = {}
	if stage == "shape" and not quick:
		ensure_outlines(session, [v["name"] for v, _ in pairs])
		given = 0
		for v, sv in pairs:
			sv.outline = outline_data(session, v, sv, basis, X0, normals)
			given += sv.outline is not None
		if given:
			options["outline_rounds"] = ROUNDS
			options["want_pairs"] = pulls
		# (the full fit's own stiffness for the outline's correction travels with the outline data: "cstiff")
	elif pulls and stage == "shape":
		if _give_quick(session, pairs, basis, X0):
			options["outline_rounds"] = 0
	elif pulls and _give_ready_made(session, pairs, basis, X0) > 0:
		# a drag's linear answer never reaches outline.py: the kept pairs go straight onto the photos as sliding pins
		options["stiff"] = ear_stiffness(session, basis, X0)
	return options


def after(session, report, pairs, quick=False, pose_only=False):
	E = _engine()
	full = not quick and not pose_only
	got = report.get("pairs") or {}
	b = E.basis(session) if full else None
	u0 = report.pop("outline_u0", None)
	if full:
		_base.pop(session.get("head"), None)
		if u0 is not None and b is not None:
			_base[session.get("head")] = {"U0": np.asarray(u0, float), "U": np.asarray(session["U"], float), "m": b.m}
	elif quick and not pose_only and session.get("head") in _base and report.get("outline_rounds") == 0:
		_base[session["head"]]["U"] = np.asarray(session["U"], float)       # the quick re-fits walk on from here
	if full and got:
		U = np.asarray(session["U"], float)
		Xr = FX.rest(session, E.rest_coords(E.head_object(session)))
	lines = []
	for v, sv in pairs:
		r = (report.get("views") or {}).get(v["name"]) or {}
		w = v["size"][0]
		if "outline_pairs" in r:
			v["outline_px"] = None if r.get("outline") is None else round(r["outline"] * w, 2)
			v["skull_out_px"] = round(max(0.0, r.get("skull_out") or 0.0) * w, 2)
			n = _keep(session, v, sv, got.get(v["name"]), b, U, Xr) if full and got else 0
			px = (report.get("views_px") or {}).get(v["name"])
			if px is not None:
				px.update(outline_px=v["outline_px"], outline_points=r.get("outline_pairs"), skull_out_px=v["skull_out_px"],
				          outline_mesh_px=None if r.get("outline_mesh") is None else round(r["outline_mesh"] * w, 2),
				          outline_pins=n)
			if v["outline_px"] is not None:
				lines.append(f"{v['name']} {v['outline_px']:.1f}")
		elif full:
			v["outline_px"] = v["skull_out_px"] = None
			_kept.pop(_key(session, v), None)
	if full:
		off = [v["name"] for v, _ in pairs if isinstance(v.get("outline"), dict) and v["outline"].get("note")]
		if lines:
			E.log("outline miss, px: " + ", ".join(lines) + (" (the outlines do not pull: Outline strength is 0)"
			                                                if strength(session) <= 0 else ""))
		if off:
			report["outline_notes"] = {n: get_note(session, n) for n in off}


def get_note(session, name):
	for v in session["views"]:
		if v["name"] == name and isinstance(v.get("outline"), dict):
			return v["outline"].get("note")
	return None


def reset(session):
	_base.pop(session.get("head"), None)
	for k in [k for k in _kept if k[0] == session.get("head")]:
		_kept.pop(k, None)
	for v in session.get("views", ()):
		v["outline_px"] = v["skull_out_px"] = None


def row_note(view, text):
	o = view.get("outline")
	if not isinstance(o, dict):
		return text
	if view.get("cam") and view.get("outline_px") is not None:
		text += f", outline {view['outline_px']:.0f} px"
	if o.get("file") is None:
		text += ", no outline"
	elif not o.get("skull", True):
		text += ", hood or hat"
	return text


# ---------------------------------------------------------------- drawing
def _px(view, uv):
	w, h = view["size"]
	uv = np.asarray(uv, float).reshape(-1, 2)
	return np.stack([uv[:, 0] * w + w / 2, uv[:, 1] * w + h / 2], 1)


def pulls_px(session, view):
	"""Where this photo's kept outline pins pull: (k, 4) photo pixels, from each rim vertex as it is now to the
	point of the outline's line across from it. Empty when nothing pulls."""
	k = kept_pairs(session, view)
	if k is None or not len(k["vert"]):
		return np.zeros((0, 4))
	# kept until the fit or the camera changes: the 3D view asks on every redraw
	stamp = (_key(session, view), id(k["vert"]), id(session.get("U")), id(view["cam"]), float(k["w"].sum()))
	if _state.get("pulls_stamp") == stamp:
		return _state["pulls"]
	_state["pulls_stamp"], _state["pulls"] = stamp, _pulls_px(session, view, k)
	return _state["pulls"]


def _pulls_px(session, view, k):
	E = _engine()
	X = E.current_coords(session)
	cam = view["cam"]
	p, _ = S.project(X[k["vert"]], np.array(cam["R"], float), np.array(cam["t"], float), view["f"])
	foot = p - k["n"] * ((p - k["target"]) * k["n"]).sum(1)[:, None]      # the outline itself, not the frozen target
	return np.concatenate([_px(view, p), _px(view, foot)], 1)


def overlay(session, view, drawing):
	"""A check picture gains the photo's outline as the fit uses it and a line for every outline pin."""
	if not active(session):
		return drawing
	o = used_outline(view)
	if o is None:
		return drawing
	px = _px(view, o["uv"])
	skin = o["part"] != OL.P_SKULL
	drawing["outline"] = [[round(float(x), 1), round(float(y), 1), 3 if s else 1] for (x, y), s in zip(px, skin)]
	if view.get("cam"):
		pulls = pulls_px(session, view)
		debug = bool(_engine().env_setting("OUTLINE_DEBUG"))
		if not len(pulls) or debug:
			# nothing pulls (strength 0): show where the outline would pull, from the rim as it is now
			would, rim = would_pull_px(session, view)
			pulls = pulls if len(pulls) else would
			if debug:
				drawing["outline_rim"] = rim.round(1).tolist()
		if len(pulls):
			drawing["outline_pull"] = pulls.round(1).tolist()
	return drawing


def would_pull_px(session, view):
	"""((k, 4) photo pixels from each rim vertex to the outline's line across from it, within the measure's
	reach; (r, 3) the rim vertices themselves with their region), worked out here in Blender: for check
	pictures only, it is slow."""
	E = _engine()
	ob = E.head_object(session)
	X0 = E.rest_coords(ob)
	o = outline_data(session, view, None, E.basis(session), X0, E.rest_normals(ob))
	if o is None:
		return np.zeros((0, 4)), np.zeros((0, 3))
	X = E.current_coords(session)[o["cand"]]
	cam = view["cam"]
	R, t = np.array(cam["R"], float), np.array(cam["t"], float)
	found = OL._rim_of(o, X, R, t, view["f"])
	m = OL.match(o, X, R, t, view["f"], reach=OL.MEASURE_REACH, found=found)
	p, _ = S.project(X[m["i"]], R, t, view["f"])
	foot = p - m["n"] * m["sd"][:, None]
	rim = np.concatenate([_px(view, found[1]), (np.zeros(len(found[0])) if found[4] is None else found[4])[:, None]], 1)
	return np.concatenate([_px(view, p), _px(view, foot)], 1), rim


def screen_lines(view, rect, o):
	"""The outline as line pieces on screen: {"skin": [(x, y), ...], "hair": [...]}, two points per piece. Points
	further apart than three usual steps are not joined (the neck and the picture's frame are left out)."""
	x0, y0, x1, y1 = rect
	w, h = view["size"]
	px = _px(view, o["uv"])
	sx, sy = x0 + px[:, 0] / w * (x1 - x0), y1 - px[:, 1] / h * (y1 - y0)
	out = {"skin": [], "hair": []}
	if len(px) < 2:
		return out
	step = np.linalg.norm(np.diff(px, axis=0), axis=1)
	joined = step < 3.0 * max(float(np.median(step)), 1e-6)
	for i in np.where(joined)[0]:
		which = "hair" if o["part"][i] == OL.P_SKULL and o["part"][i + 1] == OL.P_SKULL else "skin"
		out[which] += [(float(sx[i]), float(sy[i])), (float(sx[i + 1]), float(sy[i + 1]))]
	return out


def draw(context, session, view, rect):
	"""Over the photo in the camera view: its outline in orange (the hair line in yellow) and a short tick for
	every outline pin, when Show outline is on."""
	if not getattr(context.scene, "faceoff_show_outline", False) or session is None:
		return
	o = used_outline(view)
	if o is None:
		return
	import gpu
	from gpu_extras.batch import batch_for_shader
	lines = screen_lines(view, rect, o)
	shader = gpu.shader.from_builtin("UNIFORM_COLOR")
	gpu.state.blend_set("ALPHA")
	shader.bind()
	gpu.state.line_width_set(2.0)
	for which, colour in (("hair", YELLOW), ("skin", ORANGE)):
		if lines[which]:
			shader.uniform_float("color", colour)
			batch_for_shader(shader, "LINES", {"pos": lines[which]}).draw(shader)
	if view.get("cam"):
		pulls = pulls_px(session, view)
		if len(pulls):
			x0, y0, x1, y1 = rect
			w, h = view["size"]
			ticks = []
			for ax, ay, bx, by in pulls:
				ticks += [(x0 + ax / w * (x1 - x0), y1 - ay / h * (y1 - y0)), (x0 + bx / w * (x1 - x0), y1 - by / h * (y1 - y0))]
			gpu.state.line_width_set(1.5)
			shader.uniform_float("color", PULL)
			batch_for_shader(shader, "LINES", {"pos": ticks}).draw(shader)
	gpu.state.blend_set("NONE")
	gpu.state.line_width_set(1)
