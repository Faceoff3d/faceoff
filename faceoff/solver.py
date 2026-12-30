# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off solver: fit a head mesh to pins placed on several photos. Pure numpy (runs inside Blender and outside).

The idea, in plain words:
- every photo is a camera (position, rotation, focal length) looking at the same head;
- a pin says "this mesh vertex should appear at this spot in that photo";
- the head may bend: a few hundred control points on the head each carry a small 3D offset, and every
  vertex follows the control points near it (smooth, partition-of-unity weights);
- a photo with an expression (a smile) may also use the mesh's own expression shape keys, so the smile
  is explained by the expression and not baked into the neutral shape;
- we look for the cameras, the control offsets and the expression amounts that put every pinned vertex
  on its pin, while keeping the offsets small (rigidity), smooth and nearly mirror-symmetric.

Conventions:
- world: the mesh's own coordinates (metres);
- camera: x right, y DOWN, z forward (OpenCV style);  Xc = R @ X + t;
- image: u, v measured from the image centre in units of the image WIDTH, v down:
  u = (px - w/2) / w,  v = (py - h/2) / w;  projection: u = f * x / z, v = f * y / z, f in the same unit
  (f = 35 mm-equivalent focal length / 36 for a landscape picture).

Self-test:  python -I faceoff/solver.py
"""
import numpy as np


# ---------------------------------------------------------------- rotations
def rodrigues(w):
	"""Axis-angle vector -> 3x3 rotation matrix."""
	th = float(np.linalg.norm(w))
	if th < 1e-12:
		return np.eye(3)
	k = np.asarray(w, float) / th
	K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
	return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def nearest_rotation(M):
	U, _, Vt = np.linalg.svd(M)
	R = U @ Vt
	if np.linalg.det(R) < 0:
		U[:, -1] *= -1
		R = U @ Vt
	return R


def project(X, R, t, f):
	"""World points (n, 3) -> image (n, 2), plus camera-space z."""
	Xc = X @ R.T + t
	z = Xc[:, 2]
	return f * Xc[:, :2] / z[:, None], z


# ---------------------------------------------------------------- deformation basis
def farthest_points(P, m, scale=None, first=0):
	"""Indices of m well-spread points of P (n, 3). scale (n,) > 1 makes a region sparser."""
	n = len(P)
	m = min(m, n)
	sel = [int(first)]
	d = np.full(n, np.inf)
	for _ in range(m - 1):
		dd = np.linalg.norm(P - P[sel[-1]], axis=1)
		d = np.minimum(d, dd)
		score = d if scale is None else d / scale
		sel.append(int(np.argmax(score)))
	return np.array(sel)


def interpolation_weights(P, C, sigma, k=8):
	"""Rows: points P (n, 3); columns: control points C (m, 3). Gaussian weights of the k nearest controls,
	each row summing to 1, so a point between controls moves with them (no dimples)."""
	n, m = len(P), len(C)
	k = min(k, m)
	W = np.zeros((n, m))
	for s in range(0, n, 4096):
		blk = P[s:s + 4096]
		d2 = ((blk[:, None, :] - C[None, :, :]) ** 2).sum(-1)
		idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
		rows = np.arange(len(blk))[:, None]
		w = np.exp(-d2[rows, idx] / (2 * sigma * sigma)) + 1e-12
		w /= w.sum(1, keepdims=True)
		W[s + rows, idx] = w
	return W


def control_laplacian(C, k=6):
	"""Graph Laplacian over the control points (m, m): row i is  u_i - mean(u of its k neighbours)."""
	m = len(C)
	k = min(k, m - 1)
	d2 = ((C[:, None, :] - C[None, :, :]) ** 2).sum(-1)
	np.fill_diagonal(d2, np.inf)
	idx = np.argsort(d2, axis=1)[:, :k]
	L = np.eye(m)
	for i in range(m):
		L[i, idx[i]] -= 1.0 / k
	return L


def mirror_pairs(C, tol):
	"""For each control point, the index of its mirror image across x = 0 (or -1)."""
	Cm = C * np.array([-1.0, 1.0, 1.0])
	d2 = ((Cm[:, None, :] - C[None, :, :]) ** 2).sum(-1)
	j = np.argmin(d2, axis=1)
	ok = d2[np.arange(len(C)), j] < tol * tol
	return np.where(ok, j, -1)


class Basis:
	"""The bendable head: control points, their smoothness and symmetry, and vertex weights."""

	def __init__(self, verts, region_idx, n_controls=260, sparse_scale=None, fade=None, host=None):
		"""verts (n, 3): rest positions of the whole mesh. region_idx: vertices that may move (the head).
		sparse_scale (len(region_idx),): > 1 where controls may be sparser (back of the head).
		fade (n,) in 0..1: multiplies every vertex's motion (0 = pinned in place, used to leave the body alone).
		host (len(region_idx),) of flags: the region vertices a control point may sit on (default all). The
		engine passes the vertices that can be seen from outside, so no control hides in a mouth cavity; the
		other region vertices still move, each following its 8 nearest controls like any vertex."""
		self.verts = np.asarray(verts, float)
		self.region = np.asarray(region_idx)
		P = self.verts[self.region]
		ok = np.ones(len(P), bool) if host is None else np.asarray(host, bool)
		if not ok.any():
			raise ValueError("no vertex of the head may host a control point")
		# start from the vertex nearest the region's centre front so the layout is repeatable
		first = int(np.argmin(np.where(ok, P[:, 1] + np.abs(P[:, 0]), np.inf)))
		half = (P[:, 0] >= -1e-6) & ok
		hp = np.where(half)[0]
		sel = farthest_points(P[hp], max(8, n_controls // 2), None if sparse_scale is None else sparse_scale[hp],
		                      first=int(np.where(hp == first)[0][0]) if first in hp else 0)
		Ch = P[hp[sel]]
		# mirror the half layout so the control points are exactly symmetric
		mid = np.abs(Ch[:, 0]) < 0.004
		Ch[mid, 0] = 0.0
		self.C = np.vstack([Ch, Ch[~mid] * np.array([-1.0, 1.0, 1.0])])
		m = len(self.C)
		nn = np.sort(((self.C[:, None] - self.C[None]) ** 2).sum(-1), axis=1)[:, 1]
		self.spacing = float(np.sqrt(np.median(nn)))
		self.sigma = 0.9 * self.spacing
		self.L = control_laplacian(self.C)
		self.mirror = mirror_pairs(self.C, 1e-4)
		self.fade = np.ones(len(self.verts)) if fade is None else np.asarray(fade, float)
		self.m = m
		self._wcache = {}

	def weights(self, idx):
		"""Interpolation rows for mesh vertices idx, with the fade applied."""
		idx = np.asarray(idx)
		return interpolation_weights(self.verts[idx], self.C, self.sigma) * self.fade[idx][:, None]

	def weights_for_points(self, P, fade=None):
		W = interpolation_weights(np.asarray(P, float), self.C, self.sigma)
		return W if fade is None else W * np.asarray(fade)[:, None]

	def displace(self, U, idx=None):
		"""Offsets (len(idx), 3) for vertices idx (default: every vertex), for control offsets U (m, 3)."""
		if idx is self.region:
			# the head itself is asked for after every fit and for every photo's drawing: keep its weights
			if "region" not in self._wcache:
				self._wcache["region"] = np.vstack([self.weights(self.region[s:s + 8192])
				                                    for s in range(0, len(self.region), 8192)])
			return self._wcache["region"] @ U
		if idx is None:
			idx = np.arange(len(self.verts))
		out = np.zeros((len(idx), 3))
		for s in range(0, len(idx), 8192):
			out[s:s + 8192] = self.weights(idx[s:s + 8192]) @ U
		return out


# ---------------------------------------------------------------- camera start
def initial_pose(X, uv, f):
	"""Closed-form start for one camera from 3D points X (n, 3) and their image spots uv (n, 2):
	fit a scaled-orthographic camera, then turn it into a perspective one at focal f."""
	n = len(X)
	if n < 4:
		return None
	Xm, um = X.mean(0), uv.mean(0)
	A, *_ = np.linalg.lstsq(X - Xm, uv - um, rcond=None)   # (3, 2): uv - um = (X - Xm) @ A
	a, b = A[:, 0], A[:, 1]
	s = (np.linalg.norm(a) + np.linalg.norm(b)) / 2
	if s < 1e-9:
		return None
	r1, r2 = a / np.linalg.norm(a), b / np.linalg.norm(b)
	R = nearest_rotation(np.vstack([r1, r2, np.cross(r1, r2)]))
	tz = f / s
	t = np.array([um[0] * tz / f, um[1] * tz / f, tz]) - R @ Xm
	return R, t


# ---------------------------------------------------------------- the solve
class View:
	"""One photo. Arrays are per pin of this photo."""

	def __init__(self, name, vert, uv, weight, f, aspect=1.0, R=None, t=None, lock_focal=True,
	             expr_basis=None, expr=None, shape_weight=1.0, expr_w=None):
		self.name = name
		self.vert = np.asarray(vert, int)              # mesh vertex of each pin
		self.uv = np.asarray(uv, float).reshape(-1, 2)  # where it should appear
		self.weight = np.asarray(weight, float)
		self.f = float(f)
		self.f0 = float(f)
		self.aspect = aspect
		self.R = None if R is None else np.asarray(R, float)
		self.t = None if t is None else np.asarray(t, float)
		self.lock_focal = lock_focal
		self.expr_basis = expr_basis                    # (k, n_pins, 3) shape-key offsets at the pin vertices, or None
		self.expr = None if expr_basis is None else (np.zeros(len(expr_basis)) if expr is None else np.asarray(expr, float))
		self.shape_weight = shape_weight
		self.expr_w = None if expr_w is None else np.asarray(expr_w, float)   # penalty multiplier, one per amount in expr;
		                                                                    # multiplies with solve's expr_scale. The engine uses expr_scale
		# ---- Phase 2 hooks (P2-00). All optional; None is the fit as it was before the phase, to the last digit.
		# The contract is plan/phase_02_better_fit/RESEARCH.md section 2.4 (I-1). Set them as attributes.
		self.proj = None        # (n_pins, 2, 2): a pin's miss is multiplied by this first. A sliding pin has n n'
		self.n_real = None      # int: only the first n_real pins count in this photo's reported miss and pin count
		self.pin_cam = None     # (n_pins,) of 0 or 1: 0 = this pin gives the camera and the expression amounts no say
		self.base = None        # (n_pins, 3): added to the pins' rest positions (the starting shape)
		self.outline = None     # dictionary of arrays for outline.py (pairing is done inside the solver)
		self.depth = None       # {"row" (k,) pin rows, "ref" pin row, "dz" (k,), "w" (k,)}: depth against the pin `ref`
		self.cam_prior = None   # {"centre" (3,), "depth" d, "w" weight}: holds that point's distance from the camera near d


def _memo(basis):
	"""A small store kept on the basis for what stays the same from fit to fit (the solver server keeps its
	basis between fits, so a re-fit does not work these out again)."""
	memo = getattr(basis, "_memo", None)
	if memo is None:
		memo = {}
		try:
			basis._memo = memo
		except AttributeError:
			pass
	return memo


def _keep(memo, key, value, most=48):
	if len(memo) >= most:
		memo.clear()
	memo[key] = value


def _pin_weights(basis, memo, vert):
	"""basis.weights(vert), kept: between two re-fits most photos' pins are on the same vertices."""
	key = ("W", vert.tobytes())
	if key not in memo:
		_keep(memo, key, basis.weights(vert))
	return memo[key]


def _pin_positions(view, basis, X0, Wp, U):
	P = X0[view.vert] + Wp @ U
	if getattr(view, "base", None) is not None:          # P2-00: the starting shape under the pins
		P = P + view.base
	if view.expr_basis is not None:
		P = P + np.tensordot(view.expr, view.expr_basis, axes=1)
	return P


def solve(basis, views, U=None, rigidity=1.0, symmetry=1.0, expr_penalty=1.0, focal_prior=4.0,
          iters=25, shape=True, huber=0.012, log=None, probe=None, expr_scale=None, expr_min=None, hand=None,
          stiff=None, axis_stiff=None, anchor=None, outline_rounds=3, want_confidence=False, want_pairs=False,
          head_stiffness=1.0):
	"""Fit cameras, control offsets U (m, 3) and expression amounts to the pins.

	rigidity: 0.001 (hardly held) .. 1000 (rigid), useful from 0.05 (very soft) to 20 (nearly rigid); 1 is the default.
	head_stiffness: the part of rigidity that is there because the head is a built-in one. It changes nothing in the fit;
	the confidence is measured without it: a stiffer head is not a head the photos show less of.
	symmetry: 0 (free) .. 10 (mirror image); 1 is the default.
	shape=False fits the cameras only.
	expr_scale, expr_min: per photo name, a list with one number per expression amount of that photo: its
	penalty times this, and the least it may be (0 when not given). model_settings.py uses them (P1-11).
	hand: {"idx": control points, "target": their offsets (k, 3), "weight"}: offsets set by hand that the fit
	keeps to (grab.py, P1-09).
	Phase 2 (P2-00; every one off by default, and the fit is then what it was, to the last digit):
	stiff: (m,) multiplier on rigidity per control point (regional stiffness); None = 1 everywhere.
	anchor: (m,) extra multiplier on the offset penalty alone (not on the smoothness one), per control point (P2-04: a
	stiff region is held at its rest shape instead of being pulled along by its neighbours); None = 1 everywhere.
	axis_stiff: {"d": (3,), "k": 3.0}: offsets along the world direction d cost k times as much (one photo).
	outline_rounds: how often the head outline is paired again; only read when a view carries outline data.
	want_confidence: adds control_conf, control_conf_free and control_sd_mm (m numbers each) to the report.
	want_pairs: with outline data, adds pairs[photo] = {"vert", "q", "n", "w"} to the report.
	The per-photo hooks are attributes of View (proj, n_real, pin_cam, base, outline, depth, cam_prior).
	Returns (U, report). Views are updated in place (R, t, f, expr).
	"""
	if probe is None and any(getattr(v, "outline", None) is not None for v in views):
		_outline = _outline_module(log)
		if _outline is not None:              # outline.py pairs the rim with the outline and calls back here
			return _outline.solve_rounds(solve, basis, views, U=U, outline_rounds=outline_rounds, iters=iters, shape=shape,
			                             want_pairs=want_pairs, want_confidence=want_confidence, rigidity=rigidity,
			                             symmetry=symmetry, expr_penalty=expr_penalty, focal_prior=focal_prior, huber=huber,
			                             log=log, expr_scale=expr_scale, expr_min=expr_min, hand=hand, stiff=stiff,
			                             axis_stiff=axis_stiff, anchor=anchor, head_stiffness=head_stiffness)
	X0 = basis.verts
	m = basis.m
	U = np.zeros((m, 3)) if U is None else np.array(U, float)
	# a photo whose pins are partly outline pins (n_real set) and that has its camera may have fewer than 4,
	# as long as the shape is not fitted or another photo holds it (P2-02: a photo without a face)
	few = [v for v in views if len(v.vert) < 4 and _few_ok(v)]
	if few and (not shape or any(len(v.vert) >= 4 for v in views)):
		views = [v for v in views if len(v.vert) >= 4 or _few_ok(v)]
	else:
		views = [v for v in views if len(v.vert) >= 4]
	if not views:
		return U, {"ok": False, "why": "no photo has 4 or more pins"}
	memo = _memo(basis)
	Ws = [_pin_weights(basis, memo, v.vert) for v in views]

	# camera starts
	for v, Wp in zip(views, Ws):
		if v.R is None or v.t is None:
			start = initial_pose(_pin_positions(v, basis, X0, Wp, U), v.uv, v.f)
			if start is None:
				return U, {"ok": False, "why": f"could not place the camera for {v.name}"}
			v.R, v.t = start

	n_cam = 7
	n_expr = [0 if v.expr is None else len(v.expr) for v in views]
	off_cam = [i * n_cam for i in range(len(views))]
	off_expr = np.cumsum([len(views) * n_cam] + n_expr)[:-1]
	off_U = len(views) * n_cam + sum(n_expr)
	n_par = off_U + (3 * m if shape else 0)

	# regularisers on U (constant matrices). Units: metres -> scaled so the weights are comparable to image units.
	scale = 1.0 / 0.18                      # a head is about 0.18 m across; image error is in units of image width
	lam_r = 0.018 * rigidity * scale         # keep offsets small
	lam_s = 0.24 * rigidity * scale          # keep them smooth
	lam_y = 0.14 * symmetry * scale          # keep them mirror-symmetric
	pair = [(i, j) for i, j in enumerate(basis.mirror) if j >= 0 and i <= j]
	sign = np.array([-1.0, 1.0, 1.0])
	# P2-00: regional stiffness and the stiffer direction. plain = neither, and the lines below are the old ones
	if stiff is not None:
		stiff = np.asarray(stiff, float).reshape(-1)
		if len(stiff) != m:
			raise ValueError(f"stiff has {len(stiff)} numbers, the head has {m} control points")
	ax_d = ax_k = None
	if axis_stiff:
		ax_d = np.asarray(axis_stiff["d"], float)
		ax_d = ax_d / max(float(np.linalg.norm(ax_d)), 1e-12)
		ax_k = float(axis_stiff.get("k", 3.0))
	if anchor is not None:
		anchor = np.asarray(anchor, float).reshape(-1)
		if len(anchor) != m:
			raise ValueError(f"anchor has {len(anchor)} numbers, the head has {m} control points")
	plain = stiff is None and ax_d is None and anchor is None
	s_ctrl = np.ones(m) if stiff is None else stiff
	s_off = s_ctrl if anchor is None else s_ctrl * anchor        # the offset penalty's own multiplier

	# The normal equations H = J'J and g = J'r are built block by block, never the whole Jacobian J at once:
	# a photo's pins touch only that photo's camera and the control points near its pins (a third of them or
	# fewer), and the penalties on U are the same matrix at every step. Same sums as the full J'J, at a
	# fraction of the work, which is what lets a re-fit after a pin edit finish in a fraction of a second.
	active = [np.where(np.abs(Wp).sum(0) > 0)[0] for Wp in Ws]            # control points each photo's pins follow
	W_act = [Wp[:, act] for Wp, act in zip(Ws, active)]
	U_cols = [off_U + (3 * act[:, None] + np.arange(3)).ravel() for act in active]
	with_sym = bool(pair) and lam_y > 0
	HU = None

	def symmetry_matrix():
		"""Y'Y of the symmetry rows (3m x 3m)."""
		Y = np.zeros((3 * len(pair), 3 * m))
		for q, (i, j) in enumerate(pair):
			for a in range(3):
				Y[3 * q + a, 3 * i + a] += lam_y
				Y[3 * q + a, 3 * j + a] -= lam_y * sign[a]
		return Y.T @ Y

	if shape:
		key = ("HU", lam_r, lam_s, lam_y) if plain else \
			("HU", lam_r, lam_s, lam_y, s_ctrl.tobytes(), s_off.tobytes(), None if ax_d is None else (ax_d.tobytes(), ax_k))
		if key not in memo:                      # the same for every fit with these settings: kept with the basis
			if plain:
				HU = lam_r ** 2 * np.eye(3 * m) + lam_s ** 2 * np.kron(basis.L.T @ basis.L, np.eye(3))
			else:                                # stiffer regions: their offsets and their bending cost more;
				SL = s_ctrl[:, None] * basis.L   # a stiffer direction: offsets along it cost k times as much
				B3 = np.eye(3) if ax_d is None else np.eye(3) + (ax_k ** 2 - 1.0) * np.outer(ax_d, ax_d)
				HU = lam_r ** 2 * np.kron(np.diag(s_off ** 2), B3) + lam_s ** 2 * np.kron(SL.T @ SL, np.eye(3))
			if with_sym:
				HU += symmetry_matrix()
			_keep(memo, key, HU)
		HU = memo.get(key, HU)

	hand_idx = None
	if shape and hand and len(hand["idx"]):
		hand_idx = np.asarray(hand["idx"], int)
		hand_target = np.asarray(hand["target"], float).reshape(-1, 3)
		hand_cols = off_U + (3 * hand_idx[:, None] + np.arange(3)).ravel()
		lam_h = float(hand.get("weight", 20.0)) * scale

	def residuals_and_jacobian(want_j=True):
		"""-> (r, (H, g) or None, stats): every residual in one vector (its squared length is the cost), and
		with want_j the normal equations at the current cameras, expressions and U."""
		rows_r = []
		stats = []
		H = np.zeros((n_par, n_par)) if want_j else None
		g = np.zeros(n_par) if want_j else None
		Hab = [[np.zeros((m, m)) for _ in range(3)] for _ in range(3)] if want_j and shape else None
		for vi, (v, Wp) in enumerate(zip(views, Ws)):
			P = _pin_positions(v, basis, X0, Wp, U)
			Xc = P @ v.R.T + v.t
			z = np.maximum(Xc[:, 2], 1e-6)
			pr = v.f * Xc[:, :2] / z[:, None]
			e = pr - v.uv
			pj = getattr(v, "proj", None)
			if pj is not None:                       # P2-00: a sliding pin counts only across its line
				e = np.einsum("nij,nj->ni", pj, e)
			en = np.linalg.norm(e, axis=1)
			hub = np.where(en > huber, np.sqrt(huber / np.maximum(en, 1e-12)), 1.0)   # outliers pull less
			w = np.sqrt(v.weight) * hub
			if getattr(v, "n_real", None) is None:
				stats.append((float(np.sqrt((en ** 2).mean())), float(en.max())))
			else:                                    # P2-00: outline pins are left out of the photo's reported miss
				er = en[:v.n_real]
				stats.append((float(np.sqrt((er ** 2).mean())), float(er.max())) if len(er) else (0.0, 0.0))
			rw = (e * w[:, None]).ravel()
			rows_r.append(rw)
			dep = getattr(v, "depth", None)
			if dep is not None:                      # P2-00: depth of pins against one pin (one-photo mode, P2-06)
				d_row, d_ref = np.asarray(dep["row"], int), int(dep["ref"])
				d_g = 1.0 + np.asarray(dep["dz"], float) / v.f
				d_w = np.asarray(dep["w"], float) * scale
				rd = d_w * (Xc[d_row, 2] - d_g * Xc[d_ref, 2])
				rows_r.append(rd)
			if not want_j:
				continue
			n = len(P)
			c = off_cam[vi]
			cc = np.concatenate([np.arange(c, c + n_cam), np.arange(off_expr[vi], off_expr[vi] + n_expr[vi])])
			Jc = np.zeros((n, 2, len(cc)))           # camera and expression columns: per pin, per image axis
			fx, fy = v.f / z, v.f / z
			dP = np.zeros((n, 2, 3))                 # d(pr) / d(Xc)
			dP[:, 0, 0] = fx
			dP[:, 0, 2] = -v.f * Xc[:, 0] / z ** 2
			dP[:, 1, 1] = fy
			dP[:, 1, 2] = -v.f * Xc[:, 1] / z ** 2
			if pj is not None:
				dP = np.einsum("nij,njk->nik", pj, dP)
			RX = P @ v.R.T
			# rotation (left perturbation): d(Xc) = dw x RX = -[RX]x dw
			skew = np.zeros((n, 3, 3))
			skew[:, 0, 1], skew[:, 0, 2] = RX[:, 2], -RX[:, 1]
			skew[:, 1, 0], skew[:, 1, 2] = -RX[:, 2], RX[:, 0]
			skew[:, 2, 0], skew[:, 2, 1] = RX[:, 1], -RX[:, 0]
			Jc[:, :, 0:3] = np.einsum("nij,njk->nik", dP, skew)
			Jc[:, :, 3:6] = dP
			if not v.lock_focal:
				Jc[:, :, 6] = Xc[:, :2] / z[:, None] * v.f           # d / d(log f)
				if pj is not None:
					Jc[:, :, 6] = np.einsum("nij,nj->ni", pj, Jc[:, :, 6])
			dW = np.einsum("nij,jk->nik", dP, v.R)   # d(pr) / d(world point)
			if v.expr is not None:
				Jc[:, :, n_cam:] = np.einsum("nik,enk->nie", dW, v.expr_basis)
			Jc *= w[:, None, None]
			if getattr(v, "pin_cam", None) is not None:   # P2-00: these pins shape the head but do not move the camera
				Jc *= np.asarray(v.pin_cam, float)[:, None, None]
			J2 = Jc.reshape(2 * n, -1)
			H[np.ix_(cc, cc)] += J2.T @ J2
			g[cc] += J2.T @ rw
			if shape and v.shape_weight > 0:
				# Shape columns: d(pin n) / d(U[j, a]) = W[n, j] * A[n, :, a], with A the pin's 2 x 3 image-by-world
				# derivative. Their part of J'J is  sum over pins of  W[n, j] W[n, k] * (A[n]' A[n])[a, b]: six
				# small weighted products of W with itself per photo, in place of one very wide J.
				A = dW * (w * v.shape_weight)[:, None, None]
				Wa, act = W_act[vi], active[vi]
				M = np.einsum("nia,nib->nab", A, A)
				sub = np.ix_(act, act)
				for a in range(3):
					for b in range(a, 3):
						Hab[a][b][sub] += (Wa * M[:, a, b][:, None]).T @ Wa
				T = np.einsum("nic,nia->nca", Jc, A)                  # camera and expression against shape
				cross = np.stack([T[:, :, a].T @ Wa for a in range(3)], axis=2).reshape(len(cc), -1)
				H[np.ix_(cc, U_cols[vi])] += cross
				H[np.ix_(U_cols[vi], cc)] += cross.T
				g[U_cols[vi]] += (Wa.T @ np.einsum("nia,ni->na", A, e * w[:, None])).ravel()
			if dep is not None:
				# r = w (Zc_i - (1 + dz_i / f) Zc_ref): the camera's turn, its distance, the focal length, the
				# expression amounts and the shape, each through the depth row of the same derivatives as a pin
				Jd = np.zeros((len(d_row), len(cc)))
				Jd[:, 0:3] = d_w[:, None] * (skew[d_row, 2, :] - d_g[:, None] * skew[d_ref, 2, :])
				Jd[:, 5] = d_w * (1.0 - d_g)
				if not v.lock_focal:
					Jd[:, 6] = d_w * Xc[d_ref, 2] * (d_g - 1.0)
				if v.expr is not None:
					ez = np.einsum("k,enk->ne", v.R[2], v.expr_basis)
					Jd[:, n_cam:] = d_w[:, None] * (ez[d_row] - d_g[:, None] * ez[d_ref])
				H[np.ix_(cc, cc)] += Jd.T @ Jd
				g[cc] += Jd.T @ rd
				if shape and v.shape_weight > 0:
					Wa, act = W_act[vi], active[vi]
					Wd = d_w[:, None] * (Wa[d_row] - d_g[:, None] * Wa[d_ref]) * v.shape_weight
					sub = np.ix_(act, act)
					WW = Wd.T @ Wd
					for a in range(3):
						for b in range(a, 3):
							Hab[a][b][sub] += WW * (v.R[2, a] * v.R[2, b])
					cross = ((Jd.T @ Wd)[:, :, None] * v.R[2][None, None, :]).reshape(len(cc), -1)
					H[np.ix_(cc, U_cols[vi])] += cross
					H[np.ix_(U_cols[vi], cc)] += cross.T
					g[U_cols[vi]] += np.outer(Wd.T @ rd, v.R[2]).ravel()
		if want_j and shape:
			HUU = np.empty((m, 3, m, 3))
			for a in range(3):
				for b in range(a, 3):
					HUU[:, a, :, b] = Hab[a][b]
					HUU[:, b, :, a] = Hab[a][b]
			H[off_U:, off_U:] += HUU.reshape(3 * m, 3 * m)
		# priors
		pr_r = []
		for vi, v in enumerate(views):
			if not v.lock_focal:
				k = focal_prior * 0.05
				r = np.array([k * np.log(v.f / v.f0)])
				pr_r.append(r)
				if want_j:
					H[off_cam[vi] + 6, off_cam[vi] + 6] += k * k
					g[off_cam[vi] + 6] += k * r[0]
			if v.expr is not None:
				lam_e = 0.01 * expr_penalty
				if v.expr_w is not None:                          # the photo's own multiplier per amount (View.expr_w)
					lam_e = lam_e * v.expr_w
				if expr_scale and v.name in expr_scale:           # each amount its own penalty (model_settings.py)
					lam_e = lam_e * np.asarray(expr_scale[v.name], float)
				pr_r.append(lam_e * v.expr)
				if want_j:
					q = np.arange(off_expr[vi], off_expr[vi] + len(v.expr))
					H[q, q] += lam_e * lam_e
					g[q] += lam_e * lam_e * v.expr
			cp = getattr(v, "cam_prior", None)
			if cp is not None:                                # P2-00: the head's distance from this camera stays near d
				RXc = v.R @ np.asarray(cp["centre"], float)
				k = float(cp["w"]) / float(cp["depth"])
				r = np.array([k * (RXc[2] + v.t[2] - float(cp["depth"]))])
				pr_r.append(r)
				if want_j:
					jc = k * np.array([RXc[1], -RXc[0], 0.0, 0.0, 0.0, 1.0, 0.0])
					q = np.arange(off_cam[vi], off_cam[vi] + n_cam)
					H[np.ix_(q, q)] += np.outer(jc, jc)
					g[q] += jc * r[0]
		if shape:
			if plain:
				pr_r.append((lam_r * U).ravel())
				pr_r.append((lam_s * (basis.L @ U)).ravel())
			else:
				Ua = U if ax_d is None else U + (ax_k - 1.0) * np.outer(U @ ax_d, ax_d)
				pr_r.append((lam_r * s_off[:, None] * Ua).ravel())
				pr_r.append((lam_s * s_ctrl[:, None] * (basis.L @ U)).ravel())
			if with_sym:
				pr_r.append(np.concatenate([lam_y * (U[i] - U[j] * sign) for i, j in pair]))
			if want_j:
				H[off_U:, off_U:] += HU
				g[off_U:] += HU @ U.ravel()
			if hand_idx is not None:                          # offsets set by hand are kept to (grab.py)
				rh = lam_h * (U[hand_idx] - hand_target)
				pr_r.append(rh.ravel())
				if want_j:
					H[hand_cols, hand_cols] += lam_h * lam_h
					g[hand_cols] += lam_h * rh.ravel()
		r = np.concatenate(rows_r + pr_r)
		return r, ((H, g) if want_j else None), stats

	def apply(delta):
		nonlocal U
		for vi, v in enumerate(views):
			c = off_cam[vi]
			v.R = nearest_rotation(rodrigues(delta[c:c + 3]) @ v.R)
			v.t = v.t + delta[c + 3:c + 6]
			if not v.lock_focal:
				v.f = float(np.clip(v.f * np.exp(np.clip(delta[c + 6], -0.3, 0.3)), 0.3, 6.0))
			if v.expr is not None:
				least = 0.0 if not expr_min or v.name not in expr_min else np.asarray(expr_min[v.name], float)
				v.expr = np.clip(v.expr + delta[off_expr[vi]:off_expr[vi] + len(v.expr)], least, 1.0)
		if shape:
			U = U + delta[off_U:].reshape(m, 3)

	def snapshot():
		return [(v.R.copy(), v.t.copy(), v.f, None if v.expr is None else v.expr.copy()) for v in views], U.copy()

	def restore(s):
		nonlocal U
		for v, (R, t, f, e) in zip(views, s[0]):
			v.R, v.t, v.f, v.expr = R, t, f, e
		U = s[1]

	if probe is not None:                    # drag_solver.py: the normal equations as they stand, nothing is fitted
		return U, probe(residuals_and_jacobian, views, off_cam, off_U)
	mu = 1e-3
	diag = np.arange(n_par)
	r, (H, g), stats = residuals_and_jacobian()
	cost = float(r @ r)
	for it in range(iters):
		improved = False
		for _ in range(8):
			try:
				A = H.copy()                        # H + mu * (diag(H) + 1e-9 I), without building those matrices
				A[diag, diag] += mu * (H[diag, diag] + 1e-9)
				delta = -np.linalg.solve(A, g)
			except np.linalg.LinAlgError:
				mu *= 10
				continue
			keep = snapshot()
			apply(delta)
			r2, _, st2 = residuals_and_jacobian(want_j=False)
			c2 = float(r2 @ r2)
			if c2 < cost:
				improved = True
				gain = (cost - c2) / max(cost, 1e-18)
				cost = c2
				mu = max(mu / 3, 1e-7)
				break
			restore(keep)
			mu *= 6
		if not improved:
			break
		r, (H, g), stats = residuals_and_jacobian()
		if log:
			log(f"iter {it + 1}: cost {cost:.6f}")
		if gain < 1e-7:
			break
	report = {"ok": True, "cost": cost, "iterations": it + 1,
	          "views": {v.name: {"rms": s[0], "max": s[1],
	                             "pins": int(len(v.vert) if getattr(v, "n_real", None) is None else v.n_real), "focal": v.f}
	                    for v, s in zip(views, stats)},
	          "offset_mean_mm": float(np.linalg.norm(U, axis=1).mean() * 1000), "offset_max_mm": float(np.linalg.norm(U, axis=1).max() * 1000)}
	if want_confidence and shape:
		YY = symmetry_matrix() if with_sym else None
		if head_stiffness > 1e-6 and head_stiffness != 1.0:
			# how firmly the photos hold a point is measured against the head's ordinary stiffness, without head_stiffness
			sym = 0.0 if YY is None else YY
			ref = (HU - sym) / head_stiffness ** 2 + sym
			H = H.copy()
			H[off_U:, off_U:] += ref - HU
			HU = ref
		report.update(_confidence(H, HU, YY, off_U, m, cost, len(r), n_par))
	return U, report


def _few_ok(v):
	"""A photo with under 4 pins that the fit may still use: it has its camera and outline pins (n_real is set)."""
	return len(v.vert) >= 1 and getattr(v, "n_real", None) is not None and v.R is not None and v.t is not None


_outline_state = {"tried": False, "module": None}


def _outline_module(log=None):
	"""outline.py, or None when it is not there (a view's outline data is then ignored, with a line in the log)."""
	if not _outline_state["tried"]:
		_outline_state["tried"] = True
		try:
			try:
				from . import outline as mod
			except ImportError:
				import outline as mod
			_outline_state["module"] = mod
		except ImportError:
			_outline_state["module"] = None
	if _outline_state["module"] is None and log:
		log("outline.py is not there: the photos' outlines are left out of this fit")
	return _outline_state["module"]


def _confidence(H, HU, YY, off_U, m, cost, n_rows, n_par):
	"""How firmly the photos hold each control point (P2-03a; RESEARCH.md 7.2). H: the normal equations at the
	answer, without damping. HU: the penalties' own part. YY: the symmetry rows' part of both, or None.
	-> {"control_conf": 0 held only by stiffness .. 1 pinned down, "control_conf_free": the same with the
	symmetry rows left out of both (where the first is well above this, the point is held by symmetry),
	"control_sd_mm": a rough spread in millimetres; an estimate that ranks, not a measurement}."""
	Hcc, HcU, HUU = H[:off_U, :off_U], H[:off_U, off_U:], H[off_U:, off_U:]
	# the cameras and expression amounts are taken out, not held as known (Schur complement); a locked focal
	# length has an empty row and column there, hence the pseudo-inverse
	took = HcU.T @ (np.linalg.pinv(Hcc, hermitian=True) @ HcU) if off_U else 0.0

	def spread(A):
		try:
			inv = np.linalg.inv(A)
		except np.linalg.LinAlgError:
			inv = np.linalg.pinv(A, hermitian=True)
		return np.maximum(np.diag(inv).reshape(m, 3).sum(1), 0.0)

	def conf(sub):
		tr, tr0 = spread(HUU - took - sub), spread(HU - sub)
		return tr, np.clip(1.0 - np.sqrt(tr / np.maximum(tr0, 1e-30)), 0.0, 1.0)

	tr, c = conf(0.0)
	free = c if YY is None else conf(YY)[1]
	sigma2 = cost / max(n_rows - n_par, 1)
	return {"control_conf": [round(float(x), 4) for x in c], "control_conf_free": [round(float(x), 4) for x in free],
	        "control_sd_mm": [round(float(x), 3) for x in 1000.0 * np.sqrt(sigma2 * tr / 3.0)]}


# ---------------------------------------------------------------- running in another Python
# Blender's bundled numpy multiplies large matrices a few hundred times slower than the system numpy
# (70 s against 0.25 s for one step, measured 1 Dec 2026), so engine.py sends each solve to the system
# Python. A job and its answer are numpy .npz archives, as files or as bytes in memory:
#   - solver_server.py keeps one system Python running and takes jobs over a local connection (the fast
#     route, used for every fit; the basis is sent once and kept there);
#   - python -I solver.py --job <in.npz> <out.npz> runs one job and ends (the fallback).
# Both run solve_packed(), so they give the same numbers.
BASIS_KEYS = ("verts", "C", "sigma", "L", "mirror", "fade")


class PackedBasis:
	"""A Basis rebuilt from its saved parts (same control points, so offsets mean the same thing)."""

	def __init__(self, verts, C, sigma, L, mirror, fade):
		self.verts, self.C, self.sigma, self.L, self.mirror, self.fade = verts, C, float(sigma), L, mirror, fade
		self.m = len(C)

	def weights(self, idx):
		idx = np.asarray(idx)
		return interpolation_weights(self.verts[idx], self.C, self.sigma) * self.fade[idx][:, None]


def basis_arrays(basis):
	"""The parts of a Basis that a solve needs, as arrays (what PackedBasis is rebuilt from)."""
	return {"verts": basis.verts, "C": basis.C, "sigma": np.array(basis.sigma), "L": basis.L, "mirror": basis.mirror,
	        "fade": basis.fade}


def basis_from(d):
	return PackedBasis(*(d[k] for k in BASIS_KEYS))


def job_arrays(basis, views, U, **kw):
	"""A solve job as (arrays, meta): what pack_job writes. With basis=None the basis is left out (the solver
	server already has it); U must then be given."""
	d = {} if basis is None else basis_arrays(basis)
	d["U"] = np.zeros((basis.m, 3)) if U is None else np.asarray(U, float)
	kw = {k: _plain(x) for k, x in kw.items()}        # arrays among the options (stiff, axis_stiff) travel as lists
	meta = {"kw": kw, "views": []}
	for i, v in enumerate(views):
		d[f"v{i}_vert"], d[f"v{i}_uv"], d[f"v{i}_weight"] = v.vert, v.uv, v.weight
		has_cam = v.R is not None and v.t is not None
		if has_cam:
			d[f"v{i}_R"], d[f"v{i}_t"] = v.R, v.t
		if v.expr_basis is not None:
			d[f"v{i}_eb"], d[f"v{i}_e"] = v.expr_basis, v.expr
			if v.expr_w is not None:
				d[f"v{i}_ew"] = v.expr_w
		meta["views"].append({"name": v.name, "f": v.f, "f0": v.f0, "lock_focal": bool(v.lock_focal), "cam": has_cam,
		                      "expr": v.expr_basis is not None, "ew": v.expr_w is not None})
		extra = _pack_hooks(d, f"v{i}_", v)             # P2-00: nothing is added for a view without hooks
		if extra:
			meta["views"][-1]["p2"] = extra
	return d, meta


def _plain(x):
	"""A solve option as JSON can carry it."""
	if isinstance(x, np.ndarray):
		return x.tolist()
	if isinstance(x, dict):
		return {k: _plain(v) for k, v in x.items()}
	if isinstance(x, (list, tuple)):
		return [_plain(v) for v in x]
	if isinstance(x, np.generic):
		return x.item()
	return x


HOOK_ARRAYS = ("proj", "pin_cam", "base")          # View attributes that are one array
HOOK_DICTS = {"outline": "o_", "depth": "d_", "cam_prior": "c_"}      # View attributes that are dictionaries of arrays


def _pack_hooks(d, pre, v):
	"""The Phase 2 attributes of a View into the job's arrays; -> what to note in the view's meta (or {})."""
	extra = {}
	for k in HOOK_ARRAYS:
		a = getattr(v, k, None)
		if a is not None:
			d[pre + k] = np.asarray(a, float)
			extra[k] = True
	if getattr(v, "n_real", None) is not None:
		extra["n_real"] = int(v.n_real)
	for k, tag in HOOK_DICTS.items():
		a = getattr(v, k, None)
		if a is not None:
			for name, x in a.items():
				d[pre + tag + name] = np.asarray(x)
			extra[k] = sorted(a)
	return extra


def _unpack_hooks(d, pre, v, extra):
	for k in HOOK_ARRAYS:
		if extra.get(k):
			setattr(v, k, d[pre + k])
	if "n_real" in extra:
		v.n_real = int(extra["n_real"])
	for k, tag in HOOK_DICTS.items():
		if k in extra:
			setattr(v, k, {name: d[pre + tag + name] for name in extra[k]})


def unpack_views(d, meta):
	"""The View objects of a job (what job_arrays packed)."""
	views = []
	for i, mv in enumerate(meta["views"]):
		v = View(mv["name"], d[f"v{i}_vert"], d[f"v{i}_uv"], d[f"v{i}_weight"], f=mv["f"], lock_focal=mv["lock_focal"],
		         R=d[f"v{i}_R"] if mv["cam"] else None, t=d[f"v{i}_t"] if mv["cam"] else None,
		         expr_basis=d[f"v{i}_eb"] if mv["expr"] else None, expr=d[f"v{i}_e"] if mv["expr"] else None)
		v.f0 = mv["f0"]
		if mv.get("ew"):
			v.expr_w = d[f"v{i}_ew"]
		if mv.get("p2"):
			_unpack_hooks(d, f"v{i}_", v, mv["p2"])
		views.append(v)
	return views


def to_bytes(meta, arrays=None):
	"""One message for the solver server: an .npz archive in memory, its "meta" entry JSON."""
	import io
	import json
	buf = io.BytesIO()
	np.savez(buf, meta=np.array(json.dumps(meta)), **(arrays or {}))
	return buf.getvalue()


def from_bytes(data):
	"""-> (meta, the open archive) of a message made by to_bytes. Nothing in it is unpickled."""
	import io
	import json
	d = np.load(io.BytesIO(data))
	return json.loads(str(d["meta"])), d


def pack_job(path, basis, views, U, **kw):
	"""Write a solve job to the file path."""
	import json
	d, meta = job_arrays(basis, views, U, **kw)
	np.savez(path, meta=np.array(json.dumps(meta)), **d)


def solve_packed(d, basis=None, meta=None):
	"""Solve a job (d: the loaded archive; meta: its "meta" if already read). basis: a PackedBasis kept
	from before, or None to rebuild it from the job. Returns the answer as a dictionary of arrays."""
	import json
	if meta is None:
		meta = json.loads(str(d["meta"]))
	if basis is None:
		basis = basis_from(d)
	views = unpack_views(d, meta)
	U, rep = solve(basis, views, U=d["U"], **meta["kw"])
	o = {"U": U, "report": np.array(json.dumps(rep))}
	if rep.get("ok"):
		for i, v in enumerate(views):
			o[f"v{i}_R"], o[f"v{i}_t"], o[f"v{i}_f"] = v.R, v.t, np.array(v.f)
			if v.expr is not None:
				o[f"v{i}_e"] = v.expr
	return o


def run_job(inp, out):
	np.savez(out, **solve_packed(np.load(inp)))


def unpack_result(out, views):
	"""Read run_job's answer file back into the caller's View objects; returns (U, report)."""
	with np.load(out) as d:               # closed again, so the caller can remove the file
		return read_result(d, views)


def read_result(d, views):
	"""The same for an answer that is already open (the solver server's)."""
	import json
	rep = json.loads(str(d["report"]))
	if rep.get("ok"):
		for i, v in enumerate(views):
			v.R, v.t, v.f = d[f"v{i}_R"], d[f"v{i}_t"], float(d[f"v{i}_f"])
			if f"v{i}_e" in d:
				v.expr = d[f"v{i}_e"]
	return d["U"], rep


# ---------------------------------------------------------------- self-test
def _selftest():
	rng = np.random.default_rng(3)
	# a bumpy ellipsoid "head"
	n = 3000
	P = rng.normal(size=(n, 3))
	P /= np.linalg.norm(P, axis=1)[:, None]
	P *= np.array([0.075, 0.095, 0.115])
	P[:, 2] += 1.8
	basis = Basis(P, np.arange(n), n_controls=160)
	# the "true" person: a smooth, mostly symmetric change (wider jaw, longer nose side)
	C = basis.C
	Ut = np.zeros((basis.m, 3))
	low = C[:, 2] < 1.76
	Ut[low, 0] = np.sign(C[low, 0]) * 0.008
	front = C[:, 1] < -0.06
	Ut[front, 1] -= 0.006
	Ptrue = P + basis.displace(Ut)
	views = []
	truth = []
	for name, yaw, f in (("front", 0, 0.9), ("left", 28, 0.9), ("right", -24, 1.4)):
		R = rodrigues(np.array([0, 0, np.radians(yaw)]))            # turn the head about its up axis
		Rc = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)     # camera in front, looking along +y
		Rw = Rc @ R
		t = np.array([0.01, 1.8 * 1.0, 0.55]) * 0 + (-Rw @ np.array([0, 0, 1.8]) + np.array([0.004, -0.006, 0.5]))
		uv, z = project(Ptrue, Rw, t, f)
		vis = np.where((Ptrue - np.array([0, 0, 1.8])) @ Rw[2] < -0.02)[0]   # facing the camera
		pick = rng.choice(vis, 140, replace=False)
		noise = rng.normal(scale=0.0006, size=(len(pick), 2))
		views.append(View(name, pick, uv[pick] + noise, np.ones(len(pick)), f=f))
		truth.append((Rw, t))
	U, rep = solve(basis, views, rigidity=0.3, symmetry=0.5, iters=40)
	assert rep["ok"], rep
	got = P + basis.displace(U)
	def aligned_error(A, B):
		"""Mean distance after the best move, turn and uniform scale of A onto B: a photo cannot tell a
		bigger head from a nearer one, so likeness is shape up to that."""
		a, b = A - A.mean(0), B - B.mean(0)
		Uu, S, Vt = np.linalg.svd(a.T @ b)
		Rr = nearest_rotation((Uu @ Vt).T)
		s = S.sum() / (a ** 2).sum()
		return float(np.linalg.norm(s * a @ Rr.T - b, axis=1).mean() * 1000)

	seen = P[:, 1] < 0.0   # the cameras only see the front half; the back keeps its rest shape
	err0 = aligned_error(P[seen], Ptrue[seen])
	err1 = aligned_error(got[seen], Ptrue[seen])
	print("pin rms per view:", {k: round(v["rms"], 5) for k, v in rep["views"].items()})
	print(f"mean vertex error before {err0:.2f} mm, after {err1:.2f} mm, iterations {rep['iterations']}")
	assert err1 < 0.45 * err0, "the fit did not recover the shape"
	assert max(v["rms"] for v in rep["views"].values()) < 0.003
	# pose-only must not move the shape
	v2 = [View(v.name, v.vert, v.uv, v.weight, f=v.f0) for v in views]
	U2, rep2 = solve(basis, v2, shape=False)
	assert np.abs(U2).max() == 0 and rep2["ok"]
	print("selftest OK")


if __name__ == "__main__":
	import os
	import sys
	sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # -I leaves it out, and outline.py is found there
	if len(sys.argv) == 4 and sys.argv[1] == "--job":
		run_job(sys.argv[2], sys.argv[3])
	else:
		_selftest()
