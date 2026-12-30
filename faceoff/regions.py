# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off head regions (numpy only): which part of the head a point belongs to, found from where the bound
face points sit on the mesh. Used for regional stiffness (P2-04: a region can be made stiffer or softer than
the rest) and to name the regions in the fit hints (P2-03).

    names()                                  the regions, in the order the panel shows them
    classify(points, lm)                     region index per point; lm: {face point number: (x, y, z)} at rest
    landmarks(session, X0)                   that dictionary from a session's binding
    control_stiffness(session, basis)        per control point multiplier for solver.solve(stiff=...), or None
    paint_multiplier(p)                      the multiplier a painted weight stands for (0 -> 0.25x, 0.5 -> 1x, 1 -> 10x)

The head stands upright (z up) and faces -y, like every Face-Off head.
"""
import numpy as np

REGIONS = ("jaw", "cheeks", "mouth", "nose", "eyes", "forehead", "ears", "skull", "neck")
LABELS = {"jaw": "Jaw and chin", "cheeks": "Cheeks", "mouth": "Mouth", "nose": "Nose", "eyes": "Eyes",
          "forehead": "Forehead and brows", "ears": "Ears", "skull": "Skull", "neck": "Neck"}
# MediaPipe face point numbers used as anchors
NEED = (152, 10, 1, 2, 6, 234, 454, 33, 133, 263, 362, 61, 291, 17, 105, 334, 129, 358)


SOFTEN = 0.1       # share of the neighbours' mean in a control's multiplier (0.5 diluted a 10x ear to 4x: measured, docs/fit.md)


def names():
	return REGIONS


def landmarks(session, X0):
	lm = (session.get("bind") or {}).get("lm_vert") or []
	return {i: np.asarray(X0[lm[i]], float) for i in NEED if i < len(lm) and lm[i] >= 0}


def classify(P, lm):
	"""Region index (into REGIONS) for each point of P (n, 3). Missing anchors are guessed from the others."""
	P = np.asarray(P, float)
	x, y, z = P[:, 0], P[:, 1], P[:, 2]

	def g(i, default):
		return np.asarray(lm[i], float) if i in lm else np.asarray(default, float)
	chin = g(152, [0, P[:, 1].min(), P[:, 2].min() + 0.08])
	top = g(10, [0, chin[1], chin[2] + 0.19])
	fh = top[2] - chin[2]                              # face height, about 0.19 m
	side_l, side_r = g(234, [-0.07, chin[1] + 0.08, chin[2] + 0.11]), g(454, [0.07, chin[1] + 0.08, chin[2] + 0.11])
	side_x = (abs(side_l[0]) + abs(side_r[0])) / 2
	side_y = (side_l[1] + side_r[1]) / 2
	nose_tip, nose_low, bridge = g(1, [0, chin[1] - 0.02, chin[2] + 0.42 * fh]), g(2, [0, chin[1], chin[2] + 0.36 * fh]), \
		g(6, [0, chin[1], chin[2] + 0.66 * fh])
	wing = (abs(g(129, [-0.02, 0, 0])[0]) + abs(g(358, [0.02, 0, 0])[0])) / 2
	eye_a = (g(33, [-0.045, chin[1], chin[2] + 0.64 * fh]) + g(133, [-0.018, chin[1], chin[2] + 0.64 * fh])) / 2
	eye_b = (g(263, [0.045, chin[1], chin[2] + 0.64 * fh]) + g(362, [0.018, chin[1], chin[2] + 0.64 * fh])) / 2
	mouth_a, mouth_b = g(61, [-0.025, chin[1], chin[2] + 0.25 * fh]), g(291, [0.025, chin[1], chin[2] + 0.25 * fh])
	mouth_z = (mouth_a[2] + mouth_b[2]) / 2
	mouth_w = abs(mouth_b[0] - mouth_a[0]) / 2
	lip_low = g(17, [0, chin[1], mouth_z - 0.012])
	brow_z = (g(105, [0, 0, chin[2] + 0.74 * fh])[2] + g(334, [0, 0, chin[2] + 0.74 * fh])[2]) / 2
	out = np.full(len(P), REGIONS.index("cheeks"))
	front = y < side_y + 0.015
	out[(z > top[2]) | ~front] = REGIONS.index("skull")
	out[front & (z > brow_z - 0.006) & (z <= top[2])] = REGIONS.index("forehead")
	out[front & (z < mouth_z - 0.002)] = REGIONS.index("jaw")
	# the jaw's sides rise towards the ears: below a line from the mouth corners' height to the ear lobes
	t = np.clip((np.abs(x) - mouth_w) / max(side_x - mouth_w, 1e-6), 0, 1)
	out[front & (z < mouth_z - 0.002 + t * 0.035) & (np.abs(x) > mouth_w)] = REGIONS.index("jaw")
	out[(np.abs(x) < mouth_w + 0.008) & (z < nose_low[2] - 0.002) & (z > lip_low[2] - 0.008) & (y < mouth_a[1] + 0.02)] = \
		REGIONS.index("mouth")
	out[(np.abs(x) < wing * 1.35) & (z >= nose_low[2] - 0.004) & (z < bridge[2] + 0.004) & (y < bridge[1] + 0.012)] = \
		REGIONS.index("nose")
	for e in (eye_a, eye_b):
		out[np.linalg.norm(P - e, axis=1) < 0.024] = REGIONS.index("eyes")
	ear_lo, ear_hi = mouth_z - 0.005, brow_z + 0.02
	out[(np.abs(x) > side_x * 0.93) & (y > side_y - 0.008) & (y < side_y + 0.05) & (z > ear_lo) & (z < ear_hi)] = \
		REGIONS.index("ears")
	# under the jaw: below the chin at the front, below a rising line at the back
	out[z < chin[2] - 0.004 + np.clip(y - chin[1], 0, 0.2) * 0.25] = REGIONS.index("neck")
	return out


def stiffness_values(session):
	"""{region: multiplier} with only the regions that differ from 1, from the nine settings "region_<name>"
	(session format 10; the branch this file came from kept them in one dictionary, "region_stiffness")."""
	st = session.get("settings") or {}
	out = {}
	for k in REGIONS:
		try:
			x = float(st.get("region_" + k, 1.0))
		except (TypeError, ValueError):
			x = 1.0
		if abs(x - 1.0) > 1e-6:
			out[k] = float(np.clip(x, 0.25, 10.0))
	return out


def paint_multiplier(p):
	"""Stiffness multiplier for painted weights p (0 to 1): 0 is 0.25x (soft), 0.5 is 1x (as everywhere), 1 is 10x
	(nearly locked). The two halves are separate curves so that both ends of the sliders' range can be reached."""
	p = np.clip(np.asarray(p, float), 0.0, 1.0)
	return np.where(p < 0.5, 0.25 ** (1.0 - 2.0 * p), 10.0 ** (2.0 * p - 1.0))


def paint_log_per_control(W, p):
	"""Per control point, the weighted mean of log(multiplier) over the vertices that follow it: sum(W_vj log m_v) /
	sum(W_vj). W (n, m): the interpolation weights of the head's vertices (Basis.weights); p (n,): painted weights."""
	W = np.asarray(W, float)
	lm = np.log(paint_multiplier(p))
	den = W.sum(0)
	return np.where(den > 1e-12, (W.T @ lm) / np.maximum(den, 1e-12), 0.0)


def control_log_regions(session, basis, X0=None):
	"""log of the region sliders' multiplier at each control point (zeros when no region is set)."""
	vals = stiffness_values(session)
	out = np.zeros(len(basis.C))
	if not vals:
		return out
	reg = classify(basis.C, landmarks(session, basis.verts if X0 is None else X0))
	for k, x in vals.items():
		out[reg == REGIONS.index(k)] = np.log(x)
	return out


def control_stiffness(session, basis, X0=None, paint_log=None, rigidity=None):
	"""Per control point: what multiplies Stiffness there (1 = as everywhere). None when nothing is set, so the
	solver takes exactly the path it took before regions existed.
	paint_log: (m,) log multiplier from a painted group (paint_log_per_control), added to the regions' own.
	rigidity: the global Stiffness; the product with it is kept inside 0.05 to 20, or, when Stiffness is itself
	outside that, not taken further out than Stiffness is."""
	ls = control_log_regions(session, basis, X0)
	if paint_log is not None:
		ls = ls + np.asarray(paint_log, float)
	if float(np.abs(ls).max(initial=0.0)) < 1e-9:
		return None
	# soften the borders: a control point takes half of its neighbours' mean (in log, so 0.5 and 2 balance)
	nb = np.eye(len(ls)) - np.asarray(basis.L)
	s = np.clip(np.exp((1.0 - SOFTEN) * ls + SOFTEN * (nb @ ls)), 0.25, 10.0)
	if rigidity:
		# the Stiffness control goes past 0.05..20 (0.001 to 1000): a region never widens that, and never moves the
		# parts no region was set for (clipped to 0.05..20 alone, one region at 1000 dropped the whole head to 20)
		s = np.clip(s, min(0.05, rigidity) / rigidity, max(20.0, rigidity) / rigidity)
	return None if float(np.abs(s - 1.0).max()) < 1e-9 else s
