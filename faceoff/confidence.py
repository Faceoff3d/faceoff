# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Fit confidence (P2-03a): from one number per control point to a colour per vertex and a figure per photo.
Numpy only, no Blender: the tests and the command line use it as it is.

Where the numbers come from: solver._confidence works them out at the end of a full fit (RESEARCH.md 7.2) and
fit_confidence.py keeps them in session["confidence"]. conf is 0 where only the stiffness holds a control point
and 1 where the photos pin it down.

The levels (green, amber, red) are LEVELS, below. Section 7.2 hoped for 0.66 and 0.33; the formula it specifies
does not reach that high on a real head. Measured on Desktop\assets (male head, photos 2 to 7, 2 December 2026,
236 control points) it tops out at 0.52, the front of the face holds 0.46 to 0.50 and the unseen back 0.05 to 0.10,
with a gap between the held part (0.40 and up) and the rest (under 0.35) in the histogram. So the limits were put
where the head's own numbers part, not where section 7.2 guessed. docs/fit.md has the table.
"""
import numpy as np

# green: held by photos; amber: held weakly (one photo at a slant, or only by symmetry or a neighbour's pull);
# red: held by stiffness alone. Decided from measured levels, see the module's docstring and docs/fit.md.
LEVELS = {"green": 0.40, "amber": 0.15}
# a control point is "held by symmetry" where the confidence is this much above the same without the symmetry rows
SYMMETRY_GAP = 0.3
BLEND = 0.04            # the colours run into each other over this width round a limit (a net, not a map)
RED, AMBER, GREEN = 0, 1, 2
NAMES = ("red", "amber", "green")

SCHEMES = {
	"traffic": ("Green, amber, red", ((0.88, 0.17, 0.12), (0.97, 0.68, 0.05), (0.18, 0.78, 0.28))),
	"blue_orange": ("Blue to orange", ((0.96, 0.46, 0.03), (0.78, 0.78, 0.74), (0.12, 0.40, 0.92))),
}
DEFAULT_SCHEME = "traffic"
EXPLAIN = {
	GREEN: "Held by the photos.",
	AMBER: "Held weakly: seen at a slant, by one photo, or only by symmetry.",
	RED: "Held only by stiffness: no photo sees it. A pin or a photo of this part would help.",
}


def levels(c):
	"""0 red, 1 amber, 2 green for each confidence in c (any shape)."""
	c = np.asarray(c, float)
	return (c >= LEVELS["amber"]).astype(np.int8) + (c >= LEVELS["green"]).astype(np.int8)


def name(c):
	"""The level of one confidence as a word."""
	return NAMES[int(levels(c))]


def colours(c, scheme=DEFAULT_SCHEME, alpha=1.0):
	"""(n, 4) float32 colours for confidences c (n,): flat in each level, running into the next over BLEND."""
	red, amber, green = SCHEMES.get(scheme, SCHEMES[DEFAULT_SCHEME])[1]
	a, g, w = LEVELS["amber"], LEVELS["green"], BLEND
	c = np.clip(np.asarray(c, float), 0.0, 1.0)
	xs = [0.0, a - w, a + w, g - w, g + w, 1.0]
	cols = [red, red, amber, amber, green, green]
	out = np.empty((len(c), 4), np.float32)
	for k in range(3):
		out[:, k] = np.interp(c, xs, [col[k] for col in cols])
	out[:, 3] = alpha
	return out


def usable(session, basis=None):
	"""session["confidence"] when it can be used on this head's control layout, else None. A shape fitted with
	another layout (the control count changed since) is ignored, not guessed at."""
	conf = (session or {}).get("confidence")
	if not isinstance(conf, dict) or not conf.get("control"):
		return None
	if basis is not None and len(conf["control"]) != basis.m:
		return None
	return conf


def _weights(basis):
	"""Interpolation rows for the head's vertices without the fade (a vertex near the neck is not "unheld" for
	being faded out), kept on the basis."""
	kept = basis._wcache.get("confidence")
	if kept is None:
		P = basis.verts[basis.region]
		kept = np.vstack([basis.weights_for_points(P[s:s + 8192]) for s in range(0, len(P), 8192)])
		basis._wcache["confidence"] = kept
	return kept


def vertex_confidence(basis, control):
	"""(len(basis.region),) confidence of each vertex of the head, smooth because it goes through the same
	weights as the shape (a vertex is a blend of its eight nearest control points)."""
	c = np.asarray(control, float)
	if len(c) != basis.m:
		raise ValueError(f"{len(c)} confidence numbers for {basis.m} control points")
	return _weights(basis) @ c


def symmetry_held(conf):
	"""(m,) of True where a control point is held by symmetry: the confidence is well above the same without the
	symmetry rows (the tooltip says "held by symmetry")."""
	c, f = np.asarray(conf["control"], float), np.asarray(conf.get("free", conf["control"]), float)
	return (c - f) > SYMMETRY_GAP


def photo_confidence(conf_v, facing):
	"""A photo's bar: the mean confidence of the vertices that face its camera. conf_v (k,), facing (k,) bool or
	0..1 weights; 0.0 when nothing faces it."""
	w = np.asarray(facing, float)
	return float((np.asarray(conf_v, float) * w).sum() / w.sum()) if w.sum() > 0 else 0.0


def summary(conf_v):
	"""Shares of the head's vertices at each level: {"red": .., "amber": .., "green": ..}."""
	lv = levels(conf_v)
	return {n: round(float((lv == i).mean()), 4) for i, n in enumerate(NAMES)}
