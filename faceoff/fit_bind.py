# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off point binding by the head's turn: one of the Better fit features (fit_extras.FEATURES).

The face finder's points do not sit on the same spot of a face from every side: the ones round the jaw and cheeks
slide with the outline as the head turns, and a few of the others drift. Bound once, from a flat front view, to one
mesh vertex each, every turned photo then asked the head to move a vertex to where another part of the face was
seen, and the fit bent the head to do it.

So a head is also rendered as a camera sees it, straight on and turned by several amounts to each side, the face
finder looks at each render, and for every face point the spot it fell on, on the surface, is kept (as its
distance from the point's own vertex). A fit then asks of each photo only that the spot seen from that side
lands on the photo's point: the finder's habits at that turn are met on both sides of the comparison and cancel.
Between the turns looked at, the spot is blended.

The finder does not drift evenly between straight on and 35 degrees. Blended across that gap, three photos 14 degrees
apart disagreed by about 4.6 px, which so narrow an angle turns into millimetres of depth: they gave a worse head
than no fit (made-up heads, 14 December 2026). So the head is also looked at from closer turns, and those are used
when the photos of a fit are all near the front (fit_single.near_front). Every other fit uses TURNS alone: the
closer turns gained nothing measurable there.

    turn_renders(session, ob, prep)     engine.bind_prepare: the extra renders
    turn_bind(session, prep, found)     engine.bind_finish: the spots, into session["bind"]["turns"]
    before(...)                         each automatic pin's vertex is moved to the spot for its photo's turn
    overlay(...)                        check pictures show the automatic pins' "now" at that spot

A session bound before (no "turns" in its binding) is fitted exactly as before. Hand pins are on the vertex the
user put them on, always.
"""
import os
import tempfile

import numpy as np

TURNS = (0.0, 35.0, -35.0)      # camera turns the head is looked at from, degrees
CLOSE_TURNS = (10.0, -10.0, 20.0, -20.0)      # more of them, for photos that are all near the front
ALL_TURNS = TURNS + CLOSE_TURNS
LENS = 70.0                     # mm (35 mm-equivalent) of those renders: a usual portrait lens
FRAME = 0.36                    # metres across the render at the head, as the front binding render
SIZE = 1024
NOSE_TIP = 4                    # MediaPipe face point 4: depths are told against it
REACH = 0.03                   # a spot further than this (metres) from its point's vertex is a ray that went past
_cache = {}


def _engine():
	from . import engine as E
	return E


# ---------------------------------------------------------------- binding
def turn_files():
	"""The pictures turn_renders writes, for tidying up after a job that was stopped."""
	return [os.path.join(tempfile.gettempdir(), f"faceoff_bind_{os.getpid()}_turn{k}.png") for k in range(len(ALL_TURNS))]


def turn_renders(session, ob, prep, only=None):
	"""Render the head from each of ALL_TURNS (or only number `only`) through a portrait lens. Called inside bind_prepare
	(the head at rest, at scale 1). -> [{"png", "turn", "R", "t", "f"}] with the camera in the solver's frame."""
	from . import eyes as EY
	from . import outline_camera as OC
	E = _engine()
	import bpy
	co, top = prep["co"], prep["top"]
	head = co[co[:, 2] > top - 0.2]
	centre = np.array([prep["mid_x"], 0.5 * (head[:, 1].min() + head[:, 1].max()), prep["cz"]])
	parts = [ob] + [bpy.data.objects[f] for f in session["followers"] if "hair" not in f.lower() and f in bpy.data.objects
	                and EY.in_bind_render(bpy.data.objects[f])]
	f = LENS / 36.0
	out = []
	for k, (yaw, png) in enumerate(zip(ALL_TURNS, turn_files())):
		if only is not None and k != only:
			continue
		R, t = OC.camera(centre, yaw, 0.0, 0.0, FRAME * f)
		tmp = E._TempScene(parts, (SIZE, SIZE))
		try:
			tmp.cam.type = "PERSP"
			tmp.cam.sensor_width, tmp.cam.lens = 36.0, LENS
			tmp.cam.clip_start = 0.02
			tmp.cam_ob.matrix_world = E.camera_world(session, R, t)
			tmp.render(png)
		finally:
			tmp.close()
		out.append({"png": png, "turn": yaw, "R": R.tolist(), "t": t.tolist(), "f": f})
	return out


def turn_bind(session, prep, found):
	"""`found`: detect.py's answers for prep["turns"], in order. Casts every face point of every turn onto the mesh and
	stores its distance from the point's own vertex in session["bind"]["turns"] (sorted by the turn the finder itself
	reads). A render in which no face was found is left out."""
	from mathutils import Vector
	from mathutils.bvhtree import BVHTree
	from . import fit_single as F1
	co, lm_vert = prep["co"], session["bind"]["lm_vert"]
	bvh = BVHTree.FromPolygons([Vector(c) for c in co], prep["polys"])
	turns = []
	for shot, det in zip(prep.get("turns") or [], found):
		try:
			os.remove(shot["png"])
		except OSError:
			pass
		if not det.get("found"):
			continue
		R, t, f = np.asarray(shot["R"], float), np.asarray(shot["t"], float), shot["f"]
		eye = Vector(-R.T @ t)
		lms, offs, xy, z, deep = [], [], [], [], []
		for i, (px, py, pz) in enumerate(det["px"][:468]):
			if i >= len(lm_vert) or lm_vert[i] < 0:
				continue
			way = R.T @ np.array([(px - SIZE / 2) / SIZE / f, (py - SIZE / 2) / SIZE / f, 1.0])
			hit = bvh.ray_cast(eye, Vector(way / np.linalg.norm(way)))
			if hit[0] is None:
				continue
			off = np.array(hit[0]) - co[lm_vert[i]]
			if np.linalg.norm(off) <= REACH:
				lms.append(i)
				offs.append([round(float(x), 5) for x in off])
				xy.append([round(px / SIZE, 6), round(py / SIZE, 6)])
				z.append(pz / SIZE)
				deep.append(float(R[2] @ np.array(hit[0]) + t[2]))       # how far from the camera the spot really is
		if len(lms) >= 100:
			turn = {"yaw": float(det.get("yaw") or 0.0), "turn": shot["turn"], "lm": lms, "off": offs}
			if NOSE_TIP in lms:
				# what the finder's depth says beyond the truth on this head, against the nose tip (image units)
				k = lms.index(NOSE_TIP)
				z, deep = np.array(z), np.array(deep)
				turn["xy"] = xy
				turn["db"] = [round(float(x), 6) for x in f * (deep - deep[k]) / deep[k] - F1.GAMMA * (z - z[k])]
			turns.append(turn)
	turns.sort(key=lambda x: x["yaw"])
	if turns:
		session["bind"]["turns"] = turns
	_cache.clear()
	return len(turns)


# ---------------------------------------------------------------- the fit
def _turns(session):
	"""The turns of the binding that this fit uses: the close ones only when its photos are all near the front."""
	turns = ((session or {}).get("bind") or {}).get("turns") or []
	from . import fit_single as F1
	if F1.near_front(session):
		return turns
	return [x for x in turns if x.get("turn") not in CLOSE_TURNS]


def _table(session):
	"""(turn angles (k,), spots (k, 468, 3), which are there (k, 468)) of this binding, or None."""
	turns = _turns(session)
	if not turns:
		return None
	stored = session["bind"]["turns"]
	key = (id(stored), len(turns), turns[0]["yaw"], turns[-1]["yaw"])
	if _cache.get("key") != key:
		spots = np.zeros((len(turns), 468, 3))
		there = np.zeros((len(turns), 468), bool)
		for k, x in enumerate(turns):
			spots[k, x["lm"]] = x["off"]
			there[k, x["lm"]] = True
		_cache["key"] = key
		_cache["value"] = (np.array([x["yaw"] for x in turns], float), spots, there)
	return _cache["value"]


def _blend(yaws, there, view):
	"""(a, b, wa, wb): the two turns either side of this photo's and how much of each, per face point."""
	y = float(view.get("yaw") or 0.0)
	j = int(np.searchsorted(yaws, y))
	a, b = max(j - 1, 0), min(j, len(yaws) - 1)
	s = 0.0 if a == b else float(np.clip((y - yaws[a]) / max(yaws[b] - yaws[a], 1e-9), 0.0, 1.0))
	wa = (1.0 - s) * there[a]
	wb = s * there[b]
	wa = np.where(there[b], wa, there[a] * 1.0)           # seen from one of the two only: that one
	wb = np.where(there[a], wb, there[b] * 1.0)
	return a, b, wa, wb


def spots(session, view):
	"""(468, 3): where each face point sits, from its vertex, for a photo turned as this one is (zero where the
	binding has nothing), or None for a session bound without turns."""
	tab = _table(session)
	if tab is None:
		return None
	yaws, off, there = tab
	a, b, wa, wb = _blend(yaws, there, view)
	return off[a] * wa[:, None] + off[b] * wb[:, None]


def depth_fix(session, view):
	"""(468,): to be added to the finder's depth differences of this photo (image units): what the finder was seen
	to get wrong on this head from the same turn, at the size the face has in the photo. None when the binding
	holds no depths."""
	turns = [x for x in _turns(session) if x.get("db")]
	auto = [p for p in view.get("pins") or [] if p.get("kind") == "auto" and p.get("lm") is not None and p["lm"] < 468]
	if not turns or len(auto) < 8:
		return None
	yaws = np.array([x["yaw"] for x in turns], float)
	db, xy, there = np.zeros((len(turns), 468)), np.zeros((len(turns), 468, 2)), np.zeros((len(turns), 468), bool)
	for k, x in enumerate(turns):
		db[k, x["lm"]], xy[k, x["lm"]], there[k, x["lm"]] = x["db"], x["xy"], True
	a, b, wa, wb = _blend(yaws, there, view)
	lm = np.array([p["lm"] for p in auto])
	lm, at = lm[there[a, lm] | there[b, lm]], np.array([p["uv"] for p in auto], float)[there[a, lm] | there[b, lm]]
	if len(lm) < 8:
		return None

	def spread(p):
		return float(np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean()))
	seen_at = xy[a, lm] * wa[lm, None] + xy[b, lm] * wb[lm, None]
	return (db[a] * wa + db[b] * wb) * (spread(at) / max(spread(seen_at), 1e-9))


def pin_offsets(session, view, sv):
	"""(pins of the solver view, 3): the move of each automatic pin from its vertex, or None."""
	off = spots(session, view)
	if off is None:
		return None
	at = {}
	for i, (vert, uv) in enumerate(zip(sv.vert, sv.uv)):
		at[(int(vert), float(uv[0]), float(uv[1]))] = i
	out = np.zeros((len(sv.vert), 3))
	for p in view.get("pins") or []:
		if p.get("kind") != "auto" or p.get("lm") is None or p["lm"] >= 468:
			continue
		i = at.get((int(p["v"]), float(p["uv"][0]), float(p["uv"][1])))
		if i is not None:
			out[i] = off[p["lm"]]
	return out


def before(session, pairs, basis, X0, normals, quick=False, pose_only=False, stage="shape"):
	for view, sv in pairs:
		off = pin_offsets(session, view, sv)
		if off is not None:
			sv.base = off if getattr(sv, "base", None) is None else np.asarray(sv.base, float) + off
	return None


def overlay(session, view, drawing):
	"""The automatic pins' "now" is where their spot (not their vertex) is seen, as the fit and its miss have it."""
	off = spots(session, view)
	if off is None or not drawing.get("pins") or not view.get("cam"):
		return drawing
	from . import solver as S
	E = _engine()
	X = E.current_coords(session)
	R, t = np.array(view["cam"]["R"], float), np.array(view["cam"]["t"], float)
	w, h = view["size"]
	pins = [p for p in drawing["pins"] if p["kind"] == "auto" and p.get("lm") is not None and p["lm"] < 468]
	if pins:
		uv, _ = S.project(np.array([X[p["v"]] + off[p["lm"]] for p in pins]), R, t, view["f"])
		for p, (u, v) in zip(pins, uv):
			p["now"] = [round(float(u * w + w / 2), 1), round(float(v * w + h / 2), 1)]
	return drawing
