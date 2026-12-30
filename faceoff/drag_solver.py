# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off live drag, the maths (system Python, pure numpy; run by solver_server.py for the request "drag").

While a pin is dragged the mesh must follow the mouse, and a full re-fit (about a quarter of a second) is far too
slow for every mouse move. So at the start of a drag the solver server, which already holds the basis, works out
one linear answer:

	U(d) = U0 + base + G @ d

d is how far the dragged pin (or the selected pins, together) has moved in the picture, in units of the picture
width. G (m, 3, 2) is how every control offset answers that move and `base` (m, 3) is the step the solver would
take anyway at d = 0 (the pin just added, or an automatic point just taken over). Both come from one
Gauss-Newton step of the whole fit (cameras, expressions and shape) on solver.solve's own normal equations, so
the mesh under the mouse is close to what the re-fit gives when the button is let go. The dragged photo's
camera answers in the same way (cam_G, cam_base), because the re-fit moves it too.

After this, each mouse move costs Blender one small matrix product (see drag.py).
"""

import numpy as np

try:
	from . import solver as S
except ImportError:                                   # run from the folder itself (the solver server)
	import os
	import sys
	sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
	import solver as S


def gain(basis, views, U, view_name, rows, damping=1e-7, step=1e-4, **kw):
	"""How the fit answers when the pins `rows` of the photo `view_name` are moved together by d (2,), in units
	of the picture width:  U = U0 + base + G @ d, and that photo's camera = its camera + cam_base + cam_G @ d
	(camera: 3 numbers of rotation, 3 of position, 1 of log focal length, as solver.solve steps them).
	views: solver.View objects with their cameras; U (m, 3): the control offsets now; kw: rigidity, symmetry and
	the other settings of solver.solve. Returns {"G" (m, 3, 2), "base" (m, 3), "cam_G" (7, 2), "cam_base" (7,)}."""
	rows = np.asarray(rows, int)
	out = {}

	def probe(equations, used, off_cam, off_U):
		names = [v.name for v in used]
		if view_name not in names:
			raise ValueError(f"the photo {view_name} is not part of the fit")
		vi = names.index(view_name)
		v = used[vi]
		_, (H, g), _ = equations()
		uv = v.uv
		rhs = []
		for axis in range(2):
			# moving the pins changes only the right-hand side g = J'r, and that in a straight line: take its slope
			v.uv = uv.copy()
			v.uv[rows, axis] += step
			_, (_, g2), _ = equations()
			rhs.append(-(g2 - g) / step)
		v.uv = uv
		d = np.arange(len(g))
		A = H.copy()
		A[d, d] += damping * (H[d, d] + 1e-9)
		sol = np.linalg.solve(A, np.column_stack(rhs + [-g]))
		m = (len(g) - off_U) // 3
		c = off_cam[vi]
		out.update(G=sol[off_U:, :2].reshape(m, 3, 2), base=sol[off_U:, 2].reshape(m, 3),
		           cam_G=sol[c:c + 7, :2].copy(), cam_base=sol[c:c + 7, 2].copy())
		return {"ok": True}

	for v in views:
		if v.R is None or v.t is None:
			raise ValueError(f"the photo {v.name} has no camera yet")
	S.solve(basis, views, U=np.asarray(U, float), probe=probe, **kw)
	if not out:
		raise ValueError("no photo has 4 or more pins")
	return out


def camera_after(R, t, f, step):
	"""A camera after the step (7,) that gain() gives: (R, t, f)."""
	return S.rodrigues(step[:3]) @ np.asarray(R, float), np.asarray(t, float) + step[3:6], float(f * np.exp(step[6]))


def gain_packed(d, basis, meta):
	"""The request as the solver server gets it: a solve job (solver.job_arrays) plus "view" and "rows"."""
	views = S.unpack_views(d, meta)                   # P2-00: with the Phase 2 hooks a view may carry
	return gain(basis, views, d["U"], meta["view"], d["rows"], **meta["kw"])


def _selftest():
	"""On solver.py's made-up head: after a fit, move one pin a little; U0 + base + G d must land close to what
	a real re-fit of the shape gives."""
	rng = np.random.default_rng(5)
	n = 2000
	P = rng.normal(size=(n, 3))
	P /= np.linalg.norm(P, axis=1)[:, None]
	P *= np.array([0.075, 0.095, 0.115])
	P[:, 2] += 1.8
	basis = S.Basis(P, np.arange(n), n_controls=120)
	views = []
	for name, yaw in (("front", 0), ("left", 28), ("right", -24)):
		Rw = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float) @ S.rodrigues(np.array([0, 0, np.radians(yaw)]))
		t = -Rw @ np.array([0, 0, 1.8]) + np.array([0.0, 0.0, 0.5])
		uv, _ = S.project(P, Rw, t, 0.9)
		pick = rng.choice(np.where((P - np.array([0, 0, 1.8])) @ Rw[2] < -0.02)[0], 120, replace=False)
		views.append(S.View(name, pick, uv[pick] + rng.normal(scale=0.0005, size=(120, 2)), np.ones(120), f=0.9))
	U, rep = S.solve(basis, views, iters=30)
	assert rep["ok"]
	views[0].weight[7] = 20.0                           # a hand pin
	U, _ = S.solve(basis, views, U=U, iters=30)
	move = np.array([0.006, -0.004])
	ans = gain(basis, views, U, "front", [7])
	live = U + ans["base"] + ans["G"] @ move
	views[0].uv[7] += move
	exact, _ = S.solve(basis, views, U=U, iters=30)
	went = np.linalg.norm(basis.displace(exact - U), axis=1)
	gap = np.linalg.norm(basis.displace(exact - live), axis=1)
	print(f"the re-fit moved the surface up to {went.max() * 1000:.2f} mm; the linear answer is within "
	      f"{gap.max() * 1000:.3f} mm of it (median {np.median(gap) * 1000:.4f} mm)")
	assert went.max() > 0.001 and gap.max() < 0.2 * went.max(), "the linear drag answer is not close to the re-fit"
	print("selftest OK")


if __name__ == "__main__":
	_selftest()
