# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off model settings (P1-11): what the fit may move besides the head's shape, and how stiffly.

	Allow expressions      off: every photo is fitted as a neutral face (no expression shape key is used).
	                       on: the photos marked with the monkey may use the head's expression keys
	Expressions stiffness  how hard the expression amounts are held near zero (2 is the default)
	Lock eyelids           the eyelid keys (eyeBlink..., eyeSquint...) are left out: the lids stay as modelled
	Eyelids stiffness      the eyelid keys' own stiffness
	Lock neck              the neck keeps its modelled angle in every photo
	Neck stiffness         how hard each photo's neck turn is held near zero
	Show expression from   put one photo's fitted expression on the head (or Neutral: none)

How it reaches the solver. solver.solve already fits "expression amounts" per photo: numbers that each scale a
field of offsets at the pins. This module decides which amounts a photo has (view_channels) and gives each its
own penalty and lower limit (channel_kw, the solver's expr_scale and expr_min), so nothing in the solver's
layout changes and a fit with the default settings gives exactly the numbers it gave before.

The neck. Cameras are placed against the head, so a head turned on its neck is, for the face, only another
camera: the turn shows in the NECK, which sits at another angle to the head than it was modelled. Each photo
therefore has a neck turn of three small angles (radians, about x, y and z through a point at the top of the
neck). It moves what the shape fit holds still (everything below the chin, blended in over the same 5 cm) and
is treated as a small turn: offset = angles x (point - pivot). It is fitted only when a photo has a pin on that
part, because nothing else can see it; with no such pin the photo has no neck amounts and its fit is unchanged.

Hand edits (grab.py) are passed on from here as well (solver_kw), so every fit keeps them.

No Blender in the maths; the functions that set shape key values import bpy when called.
"""
import numpy as np

from . import session_format as F

EYELID_PREFIXES = ("eyeBlink", "eyeSquint")
NECK = ("neck_x", "neck_y", "neck_z")
NECK_LIMIT = 1.0             # radians either way; the linear turn is good to about 0.35 (20 degrees)
NECK_PENALTY = 2.0           # a neck amount (radians) costs this many times an expression amount (0 to 1)
BAND_BELOW_CHIN = 0.07       # the shape fit holds still what is lower than this below the chin (engine.basis)
BAND = 0.05


def setting(session, name):
	return session["settings"].get(name, F.DEFAULT_SETTINGS[name])


def is_eyelid(key):
	return key.startswith(EYELID_PREFIXES)


# ---------------------------------------------------------------- the neck
def neck_weights(z, chin_z):
	"""How much of a photo's neck turn each point takes, from its height: 0 from 2 cm below the chin upwards
	(the head), 1 from 7 cm below it downwards. It is 1 minus the fade of the shape fit."""
	lo = chin_z - BAND_BELOW_CHIN
	f = np.clip((np.asarray(z, float) - lo) / BAND, 0.0, 1.0)
	return 1.0 - f * f * (3.0 - 2.0 * f)


def neck_pivot(X0, chin_z):
	"""The point the neck turns about: in the middle of the neck where it meets the head."""
	top = chin_z - BAND_BELOW_CHIN + BAND
	near = np.abs(X0[:, 2] - top) < 0.015
	y = float(np.median(X0[near, 1])) if near.any() else float(np.median(X0[:, 1]))
	return np.array([0.0, y, top])


def neck_basis(X0, vert, chin_z):
	"""(3, len(vert), 3): how the points `vert` move per radian of neck turn about x, y and z, or None when
	none of them is on the neck."""
	n = neck_weights(X0[vert, 2], chin_z)
	if not (n > 1e-6).any():
		return None
	arm = X0[vert] - neck_pivot(X0, chin_z)
	return np.stack([n[:, None] * np.cross(axis, arm) for axis in np.eye(3)])


def neck_offsets(session, view, X0):
	"""How far this photo's neck turn moves every vertex (n, 3); zeros without one."""
	w = view.get("neck")
	bind = session.get("bind")
	if not w or not bind or not any(w):
		return np.zeros_like(X0)
	n = neck_weights(X0[:, 2], bind["chin_z"])
	return n[:, None] * np.cross(np.array(w, float), X0 - neck_pivot(X0, bind["chin_z"]))


# ---------------------------------------------------------------- what a photo's fit may move
def view_channels(session, view, X0, vert, expr_names, eb, e0):
	"""The amounts fitted for one photo besides its camera. eb (k, pins, 3), e0 (k,): the expression keys'
	offsets at the photo's pins and their starting amounts as engine._build_views made them (None when the photo
	has no expression). Returns (eb, e0, channels): the arrays for solver.View and {"names", "scale", "min"},
	one entry per amount; all None when the photo has none."""
	names, scale, least = [], [], []
	if eb is not None:
		if not setting(session, "use_expressions"):
			eb = e0 = None
		else:
			lock = setting(session, "lock_eyelids")
			keep = [i for i, k in enumerate(expr_names) if not (lock and is_eyelid(k))]
			if len(keep) != len(expr_names):
				eb, e0 = eb[keep], e0[keep]
			if not keep:
				eb = e0 = None
			names = [expr_names[i] for i in keep]
			scale = [setting(session, "eyelid_rigidity" if is_eyelid(k) else "expression_rigidity") / 2.0 for k in names]
			least = [0.0] * len(names)
	bind = session.get("bind")
	if bind and not setting(session, "lock_neck"):
		nb = neck_basis(X0, vert, bind["chin_z"])
		if nb is not None:
			w = np.array(view.get("neck") or [0.0, 0.0, 0.0], float)
			eb = nb if eb is None else np.concatenate([eb, nb])
			e0 = w if e0 is None else np.concatenate([e0, w])
			names += list(NECK)
			scale += [NECK_PENALTY * setting(session, "neck_rigidity") / 2.0] * 3
			least += [-NECK_LIMIT] * 3
	if eb is None:
		return None, None, None
	return eb, e0, {"names": names, "scale": scale, "min": least}


def channel_kw(solver_views):
	"""solver.solve's expr_scale and expr_min for these views: only what differs from the solver's own (every
	penalty times 1, no amount below 0), so an ordinary fit is sent exactly as before."""
	scale, least = {}, {}
	for sv in solver_views:
		ch = getattr(sv, "channels", None)
		if not ch:
			continue
		if any(x != 1.0 for x in ch["scale"]):
			scale[sv.name] = [float(x) for x in ch["scale"]]
		if any(x != 0.0 for x in ch["min"]):
			least[sv.name] = [float(x) for x in ch["min"]]
	out = {}
	if scale:
		out["expr_scale"] = scale
	if least:
		out["expr_min"] = least
	return out


def hand_kw(session):
	"""solver.solve's `hand`: the control offsets set by hand (grab.py), which every fit keeps to."""
	edits = session.get("hand_edits") or {}
	if not edits:
		return {}
	idx = sorted(int(k) for k in edits)
	return {"hand": {"idx": idx, "target": [[float(c) for c in edits[str(i)]] for i in idx],
	                 "weight": float(setting(session, "hand_edit_weight"))}}


def solver_kw(session, solver_views):
	"""Everything solver.solve is told for a fit of the shape with this session's settings."""
	st = session["settings"]
	# head_stiffness: a built-in head is held stiffer than the panel's number says (session_format.DEFAULT_HEAD_SETTINGS)
	kw = {"rigidity": st["rigidity"] * st.get("head_stiffness", 1.0), "symmetry": st["symmetry"],
	      "expr_penalty": st["expression_penalty"]}
	kw.update(channel_kw(solver_views))
	kw.update(hand_kw(session))
	return kw


def store_channels(view, sv):
	"""After a fit: the photo's expression amounts and neck turn, from the solver's view."""
	ch = getattr(sv, "channels", None)
	expr, neck = {}, None
	if sv.expr is not None and ch:
		for k, e in zip(ch["names"], sv.expr):
			if k in NECK:
				neck = neck or [0.0, 0.0, 0.0]
				neck[NECK.index(k)] = round(float(e), 5)
			elif e > 1e-4:
				expr[k] = round(float(e), 4)
	view["expr"] = expr
	if neck is not None and any(neck):
		view["neck"] = neck
	else:
		view.pop("neck", None)


def on_reset(session):
	"""Start over: the neck turns and the hand edits go with the shape."""
	session["hand_edits"] = {}
	for v in session["views"]:
		v.pop("neck", None)


def photo_marked(session, view, flag="use_expression"):
	"""A photo's switch `flag` was changed by hand. Marking a photo as having an expression only means something
	with expressions allowed, so that allows them."""
	if flag == "use_expression" and view.get("use_expression"):
		session["settings"]["use_expressions"] = True


def allow_expressions(session, on):
	"""The switch Allow expressions. Turning it on while no photo is marked marks every photo (as the tool this
	follows does: allowed means every photo, until one is switched off) and remembers that it did
	("expression_marked": the photos it marked). Turning it off takes exactly those marks away again, so the
	photos are marked as they were before; marks the user or the face finder made are never touched."""
	session["settings"]["use_expressions"] = bool(on)
	views = session["views"]
	if on:
		if not any(v.get("use_expression") for v in views):
			session["expression_marked"] = [v["name"] for v in views]
			for v in views:
				v["use_expression"] = True
	else:
		marked = session.pop("expression_marked", None)
		for v in views:
			if marked and v["name"] in marked:
				v["use_expression"] = False
	return [v["name"] for v in views if v.get("use_expression")]


def unfitted_expressions(session):
	"""Names of the photos marked as having an expression while expressions are not allowed (for a note)."""
	if not session or setting(session, "use_expressions"):
		return []
	return [v["name"] for v in session["views"] if v.get("use_expression")]


# ---------------------------------------------------------------- showing a photo's expression on the head
def expression_amounts(session):
	"""The amounts to show: {} for Neutral, else the chosen photo's fitted expression; None when nothing was
	chosen yet (the head's keys are then left alone)."""
	name = session.get("expression_view")
	if name is None or name == "":
		return None
	if name == F.NEUTRAL:
		return {}
	for v in session["views"]:
		if v["name"] == name:
			return dict(v.get("expr") or {})
	return {}


def apply_expression_view(session):
	"""Set the head's (and its followers') expression keys to the chosen photo's amounts. Called after every
	fit (engine.apply), so the head keeps showing what that photo's fit now says."""
	amounts = expression_amounts(session)
	if amounts is None:
		return 0
	import bpy
	from . import engine as E
	done = 0
	for name in [session["head"]] + list(session.get("followers") or []):
		ob = bpy.data.objects.get(name)
		keys = ob.data.shape_keys if ob is not None and ob.type == "MESH" else None
		for kb in (keys.key_blocks if keys else ()):
			if kb.name.startswith(E.EXPRESSION_PREFIXES):
				kb.value = float(amounts.get(kb.name, 0.0))
				done += 1
	return done


def show_expression(session, name):
	"""Choose whose expression the head shows: F.NEUTRAL or a photo's name."""
	session["expression_view"] = name
	return apply_expression_view(session)
