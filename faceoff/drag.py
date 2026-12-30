# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off live drag, the Blender side: the head follows a pin while it is dragged.

	live = begin(session, view, pin indices)     once, when the drag starts to move (asks the solver server)
	px, depth = update(live, (dx, dy))           on every mouse move: writes the shape keys and the photo's camera
	cancel(session)                              put shape and cameras back as the session has them

begin() asks the kept-alive solver server (drag_solver.py) how the fit answers when these pins move: a small
matrix G. update() is then a few small matrix products and one write per mesh, a millisecond or two, so the mesh
keeps up with the mouse. Nothing in the session changes during a drag: on release the pin tool runs the usual
quick re-fit, which writes the real result, and makes one undo step.

The answer is a straight line, good for a short move. The pin tool starts a fresh one from where the drag has got
to (begin(..., start=live)) when the pin has gone further than REFRESH_PX, but not more often than every
REFRESH_SECONDS, because a fresh start costs about as much as a sixth of a re-fit.
"""
import numpy as np

import bpy

from . import drag_solver as D
from . import engine as E
from . import solver as S
from . import solver_client as C

REFRESH_PX = 30.0
REFRESH_SECONDS = 0.35
BLEND_PX = 6.0              # the step the solver would take anyway comes in over the first pixels, not as a jump
ANSWER_SECONDS = 20
_followers = {"basis": None, "weights": {}}


class Live:
	"""One drag in progress (made by begin)."""


def _ask(b, views, U, view_name, rows, kw):
	"""The linear answer for this drag, from the solver server (started if it is not running)."""
	if E.env_setting("INPROCESS"):
		return D.gain(b, views, U, view_name, rows, **kw), None
	if E.env_setting("SERVER", "1") == "0":
		raise C.WorkerError("the kept-alive solver is switched off (FACEOFF_SERVER=0)")
	py, threads = E.env_setting("PYTHON", "python"), E.prefs.solver_threads()
	w = C._state["worker"]
	if w is None or not w.alive():
		if w is not None:
			C._drop(w)
		w = C._state["worker"] = C.Worker(py, threads)
		C._state["starts"] += 1
	bid = C.basis_id(b)
	d, meta = S.job_arrays(None, views, U, **kw)
	d["rows"] = np.asarray(rows, int)
	meta.update(op="drag", basis=bid, view=view_name)
	for attempt in (0, 1):
		if bid not in w.sent:
			ans, _ = w.call({"op": "basis", "id": bid}, S.basis_arrays(b))
			if not ans.get("ok"):
				raise C.WorkerError("the solver server refused the basis: " + str(ans.get("error")))
			w.sent.add(bid)
		ans, out = w.call(meta, d, timeout=ANSWER_SECONDS)
		if ans.get("need_basis") and attempt == 0:
			w.sent.discard(bid)
			continue
		if not ans.get("ok"):
			raise C.WorkerError("the solver server could not answer the drag: " + str(ans.get("error") or ans))
		return {k: np.array(out[k]) for k in ("G", "base", "cam_G", "cam_base")}, ans.get("seconds")
	raise C.WorkerError("the solver server kept asking for the basis")


def _rows(sv, view, pins):
	"""Which rows of the solver's view are these pins (the solver leaves out automatic points turned away)."""
	rows, used = [], set()
	for i in pins:
		p = view["pins"][i]
		hit = np.where((sv.vert == p["v"]) & (np.abs(sv.uv - np.array(p["uv"], float)).max(1) < 1e-12))[0]
		hit = [int(r) for r in hit if int(r) not in used]
		if not hit:
			raise ValueError("a dragged pin is not part of the fit")
		rows.append(hit[0])
		used.add(hit[0])
	return rows


def _follower_weights(b, name, fo):
	"""Each follower vertex's weights on the control points (an eyeball moves as one piece). Kept per basis."""
	if _followers["basis"] is not b:
		_followers["basis"] = b
		_followers["weights"] = {}
	key = (name, len(fo.data.vertices))
	if key not in _followers["weights"]:
		P = E.rest_coords(fo)
		if "eye" in name.lower():
			W = np.zeros((len(P), b.m))
			for side in (P[:, 0] < 0, P[:, 0] >= 0):
				if side.any():
					c = P[side].mean(0, keepdims=True)
					W[side] = b.weights_for_points(c, E._fade_for(c))
		else:
			W = b.weights_for_points(P, E._fade_for(P))
		_followers["weights"][key] = (P, W)
	return _followers["weights"][key]


def _part(ob, world0, idx, gain_w, base_w):
	"""One mesh that follows the drag: its shape key and, in the mesh's own coordinates, where it starts and
	how it answers."""
	if not ob.data.shape_keys or ob.data.shape_keys.key_blocks.get(E.KEY) is None:
		E.write_key(ob, world0)
	Mi = np.linalg.inv(E.canon_world(ob))       # the solver's frame: the head at scale 1 (P1-03)
	p = Live()
	p.ob, p.key = ob, ob.data.shape_keys.key_blocks[E.KEY]
	p.local0 = world0 @ Mi[:3, :3].T + Mi[:3, 3]
	p.idx = idx
	p.gain = np.einsum("ij,njk->nik", Mi[:3, :3], gain_w)
	p.base = base_w @ Mi[:3, :3].T
	return p


def begin(session, view, pins, start=None):
	"""Start following a drag of these pins (indices into view["pins"]) of this photo. start: the Live this one
	carries on from (a fresh straight line part-way through a long drag). Raises when the mesh cannot follow
	(the photo is not part of the fit, the solver server cannot be reached): the pin is then dragged alone."""
	ob = E.head_object(session)
	b = E.basis(session)
	if b is None or not view.get("cam"):
		raise ValueError("this photo is not fitted yet")
	X0 = E.rest_coords(ob)
	if start is not None:
		U0, cam = start.U, start.cam
	else:
		U0 = np.zeros((b.m, 3)) if session.get("U") is None or len(session["U"]) != b.m else np.array(session["U"], float)
		cam = (np.array(view["cam"]["R"], float), np.array(view["cam"]["t"], float), float(view["f"]))
	keep = view["cam"], view["f"]
	view["cam"], view["f"] = {"R": cam[0].tolist(), "t": cam[1].tolist()}, cam[2]      # where the drag has got to
	try:
		pairs, _ = E._build_views(session, X0, E.rest_normals(ob), cull=True)
	finally:
		view["cam"], view["f"] = keep
	mine = [sv for v, sv in pairs if v is view]
	if not mine:
		raise ValueError("this photo is not used for the shape (it is switched off or has under 4 pins)")
	kw = E.M.solver_kw(session, [sv for _, sv in pairs])     # the settings, the model settings and the hand edits
	# P2-00: what the Better fit features add (ready-made outline pins, regions, the starting shape); none: nothing
	kw.update(E.FX.before(session, pairs, b, X0, E.rest_normals(ob), quick=True, pose_only=False, stage="drag"))
	ans, seconds = _ask(b, [sv for _, sv in pairs], U0, view["name"], _rows(mine[0], view, pins), kw)
	G, base = ans["G"], ans["base"]
	m = b.m
	b.displace(U0, b.region)                           # makes sure the head's weights are kept
	Wr = b._wcache["region"]
	live = Live()
	live.view, live.width, live.size = view, float(view["size"][0]), view["size"]
	live.U0, live.G, live.base, live.U = U0, G, base, U0
	live.cam0, live.cam_G, live.cam_base, live.cam = cam, ans["cam_G"], ans["cam_base"], cam
	live.region = b.region
	live.world0 = E.FX.rest(session, X0).copy()
	live.world0[b.region] += Wr @ U0
	live.gain_w = (Wr @ G.reshape(m, 6)).reshape(-1, 3, 2)
	live.base_w = Wr @ base
	live.world = live.world0
	live.parts = [_part(ob, live.world0, b.region, live.gain_w, live.base_w)]
	for name in session["followers"]:
		fo = bpy.data.objects.get(name)
		if fo is None or fo.type != "MESH" or E.EY.owns(fo):
			continue
		P, W = _follower_weights(b, name, fo)
		live.parts.append(_part(fo, E.FX.rest(session, P, fo) + W @ U0, slice(None), (W @ G.reshape(m, 6)).reshape(-1, 3, 2),
		                        W @ base))
	# the photo's own expression is drawn on top of the shape, as engine.projected does
	live.expr = None
	if view.get("expr"):
		live.expr = np.zeros_like(X0)
		for k, e in view["expr"].items():
			kc = E.key_coords(ob, k)
			if kc is not None:
				live.expr += e * (kc - X0)
	if view.get("neck"):
		live.expr = E.M.neck_offsets(session, view, X0) + (0.0 if live.expr is None else live.expr)
	live.facing = start.facing if start is not None else E.projected(session, view)[1]
	live.cam_ob = bpy.data.objects.get("FF_" + view["name"])
	live.session = session
	live.server_seconds = seconds
	return live


def update(live, d_px):
	"""The pins have moved d_px = (dx, dy) photo pixels since begin(): move the head, its followers and the
	photo's camera. Returns where every head vertex now is in the photo, (n, 2) pixels, and how far in front of
	the camera it is (n,)."""
	d_px = np.asarray(d_px, float)
	d = d_px / live.width
	k = min(1.0, float(np.hypot(*d_px)) / BLEND_PX)
	for p in live.parts:
		co = p.local0.copy()
		co[p.idx] += p.gain @ d + k * p.base
		p.key.data.foreach_set("co", co.ravel())
		p.ob.data.update()
	live.U = live.U0 + live.G @ d + k * live.base
	R, t, f = D.camera_after(*live.cam0, live.cam_G @ d + k * live.cam_base)
	live.cam = (R, t, f)
	if live.cam_ob is not None:
		live.cam_ob.matrix_world = E.camera_world(live.session, R, t)      # with the head's size and place
		live.cam_ob.data.lens = f * 36.0
	world = live.world0.copy()
	world[live.region] += live.gain_w @ d + k * live.base_w
	live.world = world
	X = world if live.expr is None else world + live.expr
	Xc = X @ R.T + t
	z = np.maximum(Xc[:, 2], 1e-6)
	w, h = live.size
	px = np.stack([f * Xc[:, 0] / z * w + w / 2, f * Xc[:, 1] / z * w + h / 2], 1)
	return px, Xc[:, 2]


def cancel(session):
	"""A drag was given up: the shape keys and the cameras go back to what the session holds."""
	E.apply(session)
