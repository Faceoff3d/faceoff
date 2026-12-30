# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off starting shape in the fit (P2-05): one of the Better fit features (fit_extras.FEATURES).

The session holds the slider values in session["start"] = {"values": {slider: number}, "guessed": bool}. This
module turns them into moves of the head's vertices (start_shape.offsets) and hands them to the fit through the
hooks of fit_extras:

    before()   every solver view gets View.base = the starting shape at its pins' vertices
    rest()     the rest shape under the fitted offsets: the head plus the starting shape; a follower (the
               brows) is carried by the head vertices nearest to it, an eyeball mesh moves as one piece a side

The control layout is made from the plain head and never changes with a slider. A session with no values (every
session from before format 10, and every head that is not a built-in one) gets nothing set, and its fit is
the fit as it was.

guess() is "Guess from photos": cameras with the shape held, then the sliders with the cameras held (a small
bounded least squares, start_shape.guess_step), a few times over. No solver change.
"""
import numpy as np

from . import start_shape as SS

ONLY_BUILT_IN = "Only for the built-in heads"
ROUNDS = 4
_cache = {}


def _engine():
	from . import engine as E
	return E


def kind_of(session, ob=None):
	""""male" or "female" when the session's head is a built-in head that has starting-shape data, else None."""
	if not SS.available():
		return None
	try:
		ob = ob if ob is not None else _engine().head_object(session)
	except Exception:                    # noqa: BLE001 - the head is gone
		return None
	kind = ob.get("faceoff_default_head") or ob.get("facefit_default_head")
	if kind not in SS.kinds() or ob.type != "MESH" or len(ob.data.vertices) != SS.kinds()[kind]:
		return None
	return kind


def values(session):
	return SS.clean(((session or {}).get("start") or {}).get("values") or {})


def set_values(session, new, guessed=False):
	"""Store the sliders (the caller shows them on the head with engine.apply). "fitted", the values the fitted
	shape was made from, stays as it is: stale() compares the two. -> True when a value changed."""
	new = SS.clean(new)
	old = values(session)
	start = dict(session.get("start") or {})
	start.update({"values": new, "guessed": bool(guessed), "own": not guessed})      # own: chosen, the plain head too
	if not new:
		start.pop("face", None)                 # every slider at 0 is the head as shipped
	session["start"] = start
	return new != old


def face(session):
	"""The starting face chosen for the head (start_shape.FACES): "" is the head as shipped."""
	return ((session or {}).get("start") or {}).get("face") or ""


def set_face(session, name):
	"""Begin from this starting face: the sliders take its values, and a guess is held near it. -> True when a value
	changed. ValueError on a face the head does not have."""
	kind = kind_of(session)
	if kind is None:
		raise ValueError(ONLY_BUILT_IN + ".")
	if name not in SS.faces(kind):
		raise ValueError(f"The {kind} head has no starting face {name!r}. It has: {', '.join(k or 'standard' for k in SS.faces(kind))}.")
	changed = set_values(session, SS.face_values(kind, name), guessed=False)
	session["start"].pop("face", None)
	if name:
		session["start"]["face"] = name
	return changed


def stale(session):
	"""True when the head has a fitted shape that was made from another starting shape than the sliders show:
	the fit should be made again from the new one (Start over, pins kept)."""
	if not session or session.get("U") is None:
		return False
	return SS.clean((session.get("start") or {}).get("fitted") or {}) != values(session)


def after(session, report, pairs, quick=False, pose_only=False):
	"""A full fit starts from the untouched head on the starting shape of the moment: note which it was."""
	if not quick and not pose_only and isinstance(session.get("start"), dict):
		session["start"]["fitted"] = dict(values(session))


def offsets(session):
	"""The starting shape as moves of the head's vertices in the solver's frame (n, 3), or None when there is
	none (no slider set, or not a built-in head)."""
	vals = values(session)
	if not vals:
		return None
	E = _engine()
	ob = E.head_object(session)
	kind = kind_of(session, ob)
	if kind is None:
		return None
	M = E.canon_world(ob)[:3, :3]
	key = (kind, tuple(sorted(vals.items())), M.tobytes())
	if _cache.get("off_key") != key:
		_cache["off_key"] = key
		_cache["off"] = SS.offsets(kind, vals) @ M.T
	return _cache["off"]


def _carry(X0_head, P, k=4):
	"""For each point of a follower the k head vertices nearest to it and their weights (nearer counts more)."""
	idx = np.empty((len(P), k), int)
	w = np.empty((len(P), k))
	for a in range(0, len(P), 256):
		d = np.linalg.norm(P[a:a + 256, None, :] - X0_head[None, :, :], axis=2)
		near = np.argsort(d, axis=1)[:, :k]
		dn = np.take_along_axis(d, near, axis=1)
		ww = 1.0 / np.maximum(dn, 1e-6) ** 2
		idx[a:a + 256], w[a:a + 256] = near, ww / ww.sum(1, keepdims=True)
	return idx, w


def rest(session, X0, ob=None):
	off = offsets(session)
	if off is None:
		return X0
	if ob is None:
		return X0 + off if len(X0) == len(off) else X0
	E = _engine()
	head = E.head_object(session)
	if ob is head or ob.name == head.name:
		return X0 + off if len(X0) == len(off) else X0
	H = E.rest_coords(head)
	key = (ob.name, len(X0), round(float(X0.sum()), 6), round(float(H.sum()), 6))
	if "eye" in ob.name.lower():
		# an eyeball stays round: each side goes with the head vertices round its middle
		out = X0.copy()
		for side in (X0[:, 0] < 0, X0[:, 0] >= 0):
			if side.any():
				c = X0[side].mean(0, keepdims=True)
				idx, w = _carry(H, c, k=12)
				out[side] += (off[idx[0]] * w[0][:, None]).sum(0)
		return out
	carry = _cache.setdefault("carry", {})
	if key not in carry:
		if len(carry) > 16:
			carry.clear()
		carry[key] = _carry(H, X0)
	idx, w = carry[key]
	return X0 + (off[idx] * w[:, :, None]).sum(1)


def before(session, pairs, basis, X0, normals, quick=False, pose_only=False, stage="shape"):
	off = offsets(session)
	if off is None or len(off) != len(X0):
		return None
	for _, sv in pairs:
		base = off[sv.vert]
		sv.base = base if getattr(sv, "base", None) is None else np.asarray(sv.base) + base
	return None


def reset(session):
	"""Start over keeps the sliders (they are the head the fit starts from); only what is kept in memory goes."""
	_cache.clear()


def guess(session, rounds=ROUNDS, mu=None, names=None, log=None):
	"""Guess from photos: set the sliders from the pins of the photos in the fit. The cameras are placed with
	the shape held, then the sliders are fitted with the cameras held, `rounds` times. Starts from the plain
	head, or from the starting face chosen for it, every time, so the same photos and pins give the same guess. The fitted offsets are not touched: fit
	again afterwards (engine.solve). -> {"ok", "values", "rounds": [{"before", "after"}], "photos",
	"left_out": the slider sides the pins could not see}"""
	E = _engine()
	from . import fit_extras as FX
	from . import model_settings as M
	E.need(session)
	kind = kind_of(session)
	if kind is None:
		raise RuntimeError(ONLY_BUILT_IN + ".")
	E.adopt_rest_rotation(session)
	E.adopt_offset(session)
	if not session.get("bind"):
		E.bind(session)
	ob = E.head_object(session)
	b = E.basis(session)
	X0 = E.rest_coords(ob)
	normals = E.rest_normals(ob)
	Mrot = E.canon_world(ob)[:3, :3]
	Minv = np.linalg.inv(Mrot)
	was = dict(session.get("start") or {"values": {}, "guessed": False})
	fitted = was.get("fitted")
	chosen = face(session)
	prior = SS.face_values(kind, chosen)
	U0 = np.zeros((b.m, 3))
	vals, steps, used, left, seen = dict(prior), [], [], [], {}
	try:
		for r in range(max(1, int(rounds))):
			session["start"] = {"values": vals, "guessed": True}
			if fitted is not None:
				session["start"]["fitted"] = fitted
			if chosen:
				session["start"]["face"] = chosen
			pairs, _ = E._build_views(session, X0, normals, cull=r > 0, fresh_cameras=r == 0, fresh_amounts=r == 0)
			if not pairs:
				raise RuntimeError("No photo has enough pins to guess from. Add photos with a face first (step 2).")
			svs = [sv for _, sv in pairs]
			extra = FX.before(session, pairs, b, X0, normals, quick=False, pose_only=True, stage="cameras")
			_, rep = E._run_solver(b, svs, U0, shape=False, iters=20, **{**M.channel_kw(svs), **extra})
			if not rep.get("ok"):
				raise RuntimeError("The cameras could not be placed: " + str(rep.get("why")))
			views = []
			for v, sv in pairs:
				if v["name"] not in rep["views"] or not len(sv.vert):
					continue
				v["cam"] = {"R": np.asarray(sv.R).tolist(), "t": np.asarray(sv.t).tolist()}
				v["f"] = sv.f
				P = X0[sv.vert]
				if getattr(sv, "base", None) is not None:
					P = P + sv.base
				if sv.expr_basis is not None:
					P = P + np.tensordot(sv.expr, sv.expr_basis, axes=1)
				# the sliders' moves are in the head's own coordinates: turn the camera to them
				R = np.asarray(sv.R, float)
				views.append({"vert": sv.vert, "uv": sv.uv, "w": sv.weight, "R": R @ Mrot, "f": sv.f,
				              "t": np.asarray(sv.t, float), "P": P @ Minv.T})
			used = [v["name"] for v, sv in pairs if v["name"] in rep["views"]]
			vals, step = SS.guess_step(kind, views, vals, mu=SS.MU if mu is None else mu, names=names,
			                           prior=prior)
			steps.append({"before": round(step["before"], 6), "after": round(step["after"], 6)})
			left = step.get("left_out") or []
			seen = step.get("seen") or {}
			if log:
				log(f"guess round {r + 1}: miss {step['before']:.5f} -> {step['after']:.5f}, {len(vals)} sliders set")
	except Exception:
		session["start"] = was
		_cache.clear()
		raise
	_cache.clear()
	set_values(session, vals, guessed=True)
	return {"ok": True, "values": vals, "rounds": steps, "photos": used, "left_out": left, "seen": seen}
