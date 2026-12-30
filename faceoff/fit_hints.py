# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Better fit, hints (P2-03b): after a fit, name the next most useful pins and each photo's confidence bar.

Not a feature module of its own: fit_extras.FEATURES (nobody's to edit) lists fit_confidence, which calls this file
from its own functions (after, overlay, row_note, draw, reset). The numbers come from the fit that has just been
made: every pin's miss in its photo (engine.projected against the pin's target), the outline pairs the solver
handed back when the outline is on (P2-01, `report["pairs"]`; kept for the quick re-fits that follow, which hand
back none), and the confidence of fit_confidence. hints.py ranks them.

What it writes:
    session["hints"]     [{"region", "photo", "v", "at", "to", "miss_px", "score"}], at most three, best first
                         (session_format.HINT_KEYS; at and to in image units, like a pin's uv)
    photo["conf_bar"]    the mean confidence of the vertices that face that photo's camera (the photo's bar)

It reads and never steers: no offset, camera or miss changes (tests/test_hints.py holds a fit with and without it
to the last bit).
"""
import numpy as np

from . import confidence as CF
from . import hints as HI

ATTENDED = 0.07        # a miss within this many picture widths of a hand pin is taken as seen to: the user has been there

_static = {}            # the last fit's regions, confidence per vertex and normals (see compute)
_kept = {}              # (head, photo) -> the last full fit's outline pairs {"vert", "q", "n", "w"} as arrays


def _engine():
	from . import engine as E
	return E


def _arrays(p):
	return {k: np.asarray(p[k], float if k != "vert" else int) for k in ("vert", "q", "n", "w")}


def keep_pairs(session, report):
	"""Remember a full fit's outline pairs (the report has them for this call only). Those of the fit before go: a
	photo without pairs now (the outline switched off, another picture) is judged by its pins alone."""
	for key in [k for k in _kept if k[0] == session.get("head")]:
		del _kept[key]
	got = (report or {}).get("pairs") or {}
	for name, p in got.items():
		try:
			_kept[(session.get("head"), name)] = _arrays(p)
		except (KeyError, TypeError, ValueError):
			_kept.pop((session.get("head"), name), None)


def _items(E, view, px, cos, loc, outline=False):
	"""What misses in this photo: [{"i": local vertex, "at", "to", "miss", "auto"}]. Pins first, then outline pairs.
	A miss close to a hand pin (ATTENDED) is left out: the user has taken hold of that spot, so the hint moves on."""
	w, h = view["size"]
	pins = view["pins"]
	if outline:           # the photo's outline stands in for MediaPipe's face-oval points (unreliable, weighted down)
		pins = [p for p in pins if p["kind"] == "manual" or p.get("lm") not in E.OVAL]
	if not pins:
		return []
	v = np.array([p["v"] for p in pins], int)
	i = np.where((v >= 0) & (v < len(loc)), loc[np.clip(v, 0, len(loc) - 1)], -1)
	ok = (i >= 0)
	ok[ok] = cos[i[ok]] > HI.MIN_SIGHT
	uv = np.array([p["uv"] for p in pins], float)
	to = np.stack([uv[:, 0] * w + w / 2.0, uv[:, 1] * w + h / 2.0], 1)
	at = px[np.where(ok, i, 0)]
	miss = np.hypot(*(at - to).T)
	auto = [p["kind"] != "manual" for p in pins]
	out = [{"i": int(i[k]), "at": at[k], "to": to[k], "miss": float(miss[k]), "auto": auto[k]} for k in np.where(ok)[0]]
	return attend(out, w)


def attend(items, width):
	"""Items without the misses that lie within ATTENDED of a hand pin's target (the hand pins themselves stay)."""
	hand = np.array([it["to"] for it in items if not it["auto"]], float).reshape(-1, 2)
	if not len(hand):
		return items
	keep = []
	for it in items:
		near = np.hypot(*(hand - np.asarray(it["to"], float)).T).min() < ATTENDED * width
		if not it["auto"] or not near:
			keep.append(it)
	return keep


def _pair_items(view, k, px, cos, loc):
	"""The outline pairs of this photo as items: the miss is along the pair's normal, the target is where the
	vertex would sit on the outline."""
	w, h = view["size"]
	out = []
	vert = k["vert"]
	i = loc[vert]
	ok = (i >= 0) & (k["w"] > 0)
	for j in np.where(ok)[0]:
		a = int(i[j])
		if cos[a] <= HI.MIN_SIGHT:
			continue
		now = (px[a] - np.array([w / 2.0, h / 2.0])) / w
		s = float(((k["q"][j] - now) * k["n"][j]).sum())              # signed, along the outline's normal
		to = px[a] + k["n"][j] * s * w
		out.append({"i": a, "at": px[a], "to": to, "miss": abs(s) * w, "auto": True})
	return out


def compute(session, report=None, quick=False):
	"""Hints and photo bars for the session as it is now. -> the list of hints, or None when it cannot be told yet
	(no confidence, no fitted photo, another control layout). Stores both in the session."""
	E = _engine()
	if not session.get("bind"):
		return None
	b = E.basis(session)
	conf = CF.usable(session, b)
	if b is None or conf is None:
		return None
	from . import regions as RG
	if not quick:
		keep_pairs(session, report)
	ob = E.head_object(session)
	key = (session.get("head"), b, conf["control"], len(ob.data.vertices))
	st = _static.get("k")
	if st is None or not all(x is y or x == y for x, y in zip(st[0][:1] + st[0][3:], key[:1] + key[3:])) or st[0][1] is not b or st[0][2] is not conf["control"]:                 # what a pin edit does not change: the regions, the normals, the confidence
		X0 = E.rest_coords(ob)
		P = X0[b.region]
		code = HI.region_codes(RG.classify(P, RG.landmarks(session, X0)), P[:, 0], RG.REGIONS)
		loc = np.full(len(X0), -1, int)
		loc[b.region] = np.arange(len(b.region))
		st = _static["k"] = (key, code, CF.vertex_confidence(b, conf["control"]), loc, E.rest_normals(ob)[b.region])
	_, code, conf_v, loc, N = st
	X = E.current_coords(session)[b.region]          # (the head only: the projection below is of these)
	photos = []
	for view in session["views"]:
		if not (view.get("cam") and view.get("enabled", True)):
			view.pop("conf_bar", None)
			continue
		R, t = np.array(view["cam"]["R"]), np.array(view["cam"]["t"])
		try:
			if view.get("expr") or view.get("neck"):          # the photo's own expression and neck turn: the engine's way
				px = E.projected(session, view)[0][b.region]
			else:                                              # the shape alone: one projection of what is already in hand
				uv, _ = E.S.project(X, R, t, view["f"])
				px = np.stack([uv[:, 0] * view["size"][0] + view["size"][0] / 2.0,
				               uv[:, 1] * view["size"][0] + view["size"][1] / 2.0], 1)
		except Exception:                              # noqa: BLE001 - a photo that cannot be projected is left out
			continue
		to_cam = -R.T @ t - X
		to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1)[:, None], 1e-12)
		cos = (N * to_cam).sum(1)
		view["conf_bar"] = round(HI.facing_of(conf_v, cos), 4)
		k = _kept.get((session.get("head"), view["name"]))
		items = _items(E, view, px, cos, loc, outline=k is not None)
		if k is not None:
			items = attend(items + _pair_items(view, k, px, cos, loc), view["size"][0])
		photos.append({"name": view["name"], "size": tuple(view["size"]), "px": px, "cos": cos, "items": items})
	if not photos:
		session["hints"] = []
		return []
	found = HI.rank(photos, code, conf_v, RG.REGIONS, vid=b.region)
	session["hints"] = found
	return found


def after(session, report, pairs, quick=False, pose_only=False):
	"""After a fit: the hints and the photo bars (never raises into the fit)."""
	if not session.get("views") or not session.get("bind"):
		return
	if pose_only:
		return
	compute(session, report, quick=quick)


def reset(session):
	for key in [k for k in _kept if k[0] == session.get("head")]:
		del _kept[key]
	session["hints"] = []
	for v in session.get("views") or ():
		v.pop("conf_bar", None)


def of_photo(session, name):
	"""The hints that belong to this photo."""
	return [h for h in (session or {}).get("hints") or [] if h.get("photo") == name]


def overlay(session, view, drawing):
	"""The check picture's hints: a white ring at "to" and a line from "at" (cli.draw_better_fit)."""
	rows = [(n, x) for n, x in enumerate((session or {}).get("hints") or [], 1) if x.get("photo") == view["name"]]
	if rows:
		w, h = view["size"]
		drawing["hints"] = [{"n": n, "at": [x["at"][0] * w + w / 2.0, x["at"][1] * w + h / 2.0],
		                     "to": [x["to"][0] * w + w / 2.0, x["to"][1] * w + h / 2.0], "label": HI.miss_label(x)}
		                    for n, x in rows]
	return drawing


def row_note(view, text):
	"""'6 px' -> '6 px, held well': how firmly the photos hold what this photo sees."""
	c = view.get("conf_bar")
	return text if c is None or not view.get("cam") else f"{text}, held {HI.level_word(c)}"


# ---------------------------------------------------------------- in Blender: the dashed circles over the photo
RING_PX = 16.0          # radius of a hint's circle on screen, before the interface scale
HINT_COLOUR = (1.0, 1.0, 1.0, 0.95)


def shown(context=None):
	"""Whether the hints are drawn (the switch "Pin here next" of the Better fit box; on at first)."""
	try:
		import bpy
		return bool((context or bpy.context).scene.faceoff_hints)
	except AttributeError:
		return True


def ring_points(centre, radius, segments=24):
	"""A circle as a flat list of point pairs for LINES (every other segment: a dashed ring)."""
	a = np.linspace(0.0, 2.0 * np.pi, segments + 1)
	pts = np.stack([centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)], 1)
	return [tuple(pts[i + j]) for i in range(0, segments, 2) for j in (0, 1)]


def screen_hints(session, view, rect):
	"""[(n, hint, (at on screen), (to on screen))] for the hints of this photo, rect the photo's frame on screen."""
	from . import ui as UI
	w, h = view["size"]
	out = []
	for n, x in enumerate((session or {}).get("hints") or [], 1):
		if x.get("photo") != view["name"]:
			continue
		at = UI.photo_to_screen(view, rect, x["at"][0] * w + w / 2.0, x["at"][1] * w + h / 2.0)
		to = UI.photo_to_screen(view, rect, x["to"][0] * w + w / 2.0, x["to"][1] * w + h / 2.0)
		out.append((n, x, at, to))
	return out


def draw(context, session, view, rect):
	"""The pin tool's draw handler asks for this over the photo: a dashed circle where each hint of this photo wants a
	pin, a dashed line from where the point is now, and the words."""
	if not shown(context) or not session or not session.get("hints"):
		return
	import blf
	import gpu
	from gpu_extras.batch import batch_for_shader
	from . import appearance as AP
	rows = screen_hints(session, view, rect)
	if not rows:
		return
	scale = context.preferences.system.ui_scale
	shader = gpu.shader.from_builtin("UNIFORM_COLOR")
	gpu.state.blend_set("ALPHA")
	gpu.state.line_width_set(2.5)
	shader.bind()
	shader.uniform_float("color", HINT_COLOUR)
	for n, x, at, to in rows:
		pts = ring_points(to, RING_PX * scale)
		batch_for_shader(shader, "LINES", {"pos": pts}).draw(shader)
		if np.hypot(at[0] - to[0], at[1] - to[1]) > RING_PX * scale:
			dashes = AP.dash_segments([at, to], AP.DASH_PX * scale, AP.GAP_PX * scale)
			if dashes:
				batch_for_shader(shader, "LINES", {"pos": dashes}).draw(shader)
	gpu.state.line_width_set(1.0)
	gpu.state.blend_set("NONE")
	blf.size(0, 13 * scale)
	for n, x, at, to in rows:
		text = f"{n}  {HI.miss_label(x)}"
		blf.color(0, 0.0, 0.0, 0.0, 0.9)
		for dx, dy in ((1, -1), (-1, -1), (1, 1), (-1, 1)):             # a dark edge: readable on hair and on sky
			blf.position(0, to[0] + (RING_PX + 7) * scale + dx, to[1] - 5 * scale + dy, 0)
			blf.draw(0, text)
		blf.color(0, *HINT_COLOUR)
		blf.position(0, to[0] + (RING_PX + 7) * scale, to[1] - 5 * scale, 0)
		blf.draw(0, text)
