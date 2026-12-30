# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off expression fitting (P4-01): move expression shapes from the average head onto a fitted head.
System Python (numpy; scipy is used when it is there and makes large heads faster). No Blender in this file.

The idea, in plain words:
- an expression shape is "the average head with the jaw open". Every triangle of the average head is stretched and
  turned a little by it. Deformation transfer (Sumner and Popovic, 2004) asks the fitted head's triangles to be
  stretched and turned the same way, and finds the vertex positions that do so best (one sparse least-squares
  solve per shape). Where the fitted head is larger the motion is larger, so a longer jaw swings further and a
  taller eye opening gets a longer blink.
- that alone does not make eyelids or lips meet, because the fitted opening has its own height. So contacts are
  read from the average head: two points that are apart on the neutral face and touch in the expression (the
  lids in a blink) must touch on the fitted head too; two points that touch on the neutral face and still touch
  in the expression (the lips in a smile) keep the gap they have on the fitted neutral face.
- a shape that is meant to be used on top of another (ARKit's mouthClose closes the lips of an open jaw) is fitted
  as the pair and the other shape is taken off again, so the pair closes the lips on the fitted head.
- each shape only changes the vertices it moves on the average head (and two rings around them); the rest of the
  head is untouched.
- no triangle may end inside out. The average head's own blink, look-down, squint and (used alone) mouth-close shapes
  turn a few triangles over in the lid crease and between the lips, and a fit can leave others; untangle() moves the
  corners of each such triangle the shortest way that turns it back (a few tenths of a millimetre), leaving the points
  that must touch (lid edges, lips) where they are.

    transfer(N0, N1, tris, deltas, names, ...)   -> (new deltas, report)
    transfer_packed(npz in, npz out)             the same through two files (what Blender starts)
    python -I faceoff/exprfit.py                 self-test (a narrow-eyed head)
    python -I faceoff/exprfit.py --job in.npz out.npz

Units are metres. Shapes are offsets from the neutral head, one (n, 3) array each.
"""
import json
import sys
import time

import numpy as np

try:
	import scipy.sparse as sp
	import scipy.sparse.linalg as spla
	from scipy.spatial import cKDTree
except ImportError:                      # the dense route below gives the same answer, more slowly on a large head
	sp = spla = cKDTree = None

MOVED = 1e-6            # a vertex a shape moves by less than this (1 micrometre) is not part of the shape
RINGS = 2               # how far around the moved vertices the fitted shape may differ from zero
CONTACT = 0.002         # two points nearer than this (2 mm) in the expression are touching
APART = 0.003           # ... and they were apart on the neutral face when further than this
CONTACT_WEIGHT = 10.0   # how hard touching points are held together, against the stretch of one triangle
SPOILT_WEIGHT = 3.0     # a triangle the fit crushed only turns: this many times a sound triangle's say
REPAIRS = 2             # how many times a shape is solved again to undo a triangle it turned over
UPRIGHT = 0.1           # untangle: a triangle is turned back until its normal is at least this cosine from the neutral one
UNTANGLE_ROUNDS = 400
COMBINED = {"mouthClose": ("jawOpen",)}      # fitted together with these, which are then taken off again


# ---------------------------------------------------------------- mesh helpers
def vertex_rings(n, tris):
	"""Neighbours of each vertex as a list of arrays (through triangle edges)."""
	e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
	e = np.concatenate([e, e[:, ::-1]])
	e = np.unique(e, axis=0)
	order = np.argsort(e[:, 0], kind="stable")
	e = e[order]
	starts = np.searchsorted(e[:, 0], np.arange(n + 1))
	return e[:, 1], starts


def grow(mask, tris, rings):
	"""The vertex mask widened by `rings` rings of triangles."""
	m = mask.copy()
	for _ in range(rings):
		hit = m[tris].any(1)
		m[tris[hit].ravel()] = True
	return m


def tri_normals(X, tris):
	# written out: np.cross spends more time on its axes than on the sums, and this is called some 700 times a fit
	a = X.take(tris[:, 0], 0)
	u, v = X.take(tris[:, 1], 0) - a, X.take(tris[:, 2], 0) - a
	out = np.empty_like(u)
	out[:, 0] = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
	out[:, 1] = u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2]
	out[:, 2] = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
	return out


def source_gradients(N0, E, tris):
	"""Per triangle, how the expression E stretches and turns the neutral triangle: the 3 x 3 matrix S with
	S @ (edge of N0) = edge of E, and the same for Sumner's normal (the cross product over the root of its length)."""
	def frame(X):
		e1 = X[tris[:, 1]] - X[tris[:, 0]]
		e2 = X[tris[:, 2]] - X[tris[:, 0]]
		c = np.cross(e1, e2)
		ln = np.linalg.norm(c, axis=1)
		nrm = c / np.sqrt(np.maximum(ln, 1e-30))[:, None]
		return np.stack([e1, e2, nrm], axis=2), ln
	F0, a0 = frame(N0)
	F1, _ = frame(E)
	ok = a0 > 1e-14
	S = np.tile(np.eye(3), (len(tris), 1, 1))
	S[ok] = F1[ok] @ np.linalg.inv(F0[ok])
	return S, ok


def target_frames(N1, tris):
	"""Per triangle of the fitted head: R^-1 (2 x 2) and Q (3 x 2), with [edge1, edge2] = Q R and Q's columns two
	unit vectors in the triangle's plane; and the triangle's area."""
	e1 = N1[tris[:, 1]] - N1[tris[:, 0]]
	e2 = N1[tris[:, 2]] - N1[tris[:, 0]]
	l1 = np.linalg.norm(e1, axis=1)
	ok = l1 > 1e-9
	q1 = e1 / np.maximum(l1, 1e-30)[:, None]
	r12 = (q1 * e2).sum(1)
	v = e2 - r12[:, None] * q1
	l2 = np.linalg.norm(v, axis=1)
	ok &= l2 > 1e-9
	q2 = v / np.maximum(l2, 1e-30)[:, None]
	Q = np.stack([q1, q2], axis=2)
	Ri = np.zeros((len(tris), 2, 2))
	Ri[:, 0, 0] = 1.0 / np.maximum(l1, 1e-30)
	Ri[:, 0, 1] = -r12 / np.maximum(l1 * l2, 1e-30)
	Ri[:, 1, 1] = 1.0 / np.maximum(l2, 1e-30)
	area = 0.5 * l1 * l2
	# a sliver's gradient is noise: let it count no more than a triangle a twentieth as tall as it is wide
	ok &= l2 > 0.02 * l1
	return Ri, Q, area, ok


def near_pairs(E, verts, radius):
	"""Every pair (i, j), i < j, of points of E nearer than radius with at least one of the two among `verts`."""
	verts = np.asarray(verts, int)
	if not len(verts):
		return np.zeros((0, 2), int)
	if cKDTree is not None:
		# only points inside the box around `verts` can be near one of them: the tree is built of those alone
		lo, hi = E[verts].min(0) - radius, E[verts].max(0) + radius
		cand = np.flatnonzero(((E >= lo) & (E <= hi)).all(1))
		m = cKDTree(E[verts]).sparse_distance_matrix(cKDTree(E[cand]), radius, output_type="coo_matrix")
		i, j = verts[m.row], cand[m.col]
	else:
		ii, jj = [], []
		for s0 in range(0, len(verts), 512):
			blk = verts[s0:s0 + 512]
			d2 = ((E[blk][:, None, :] - E[None, :, :]) ** 2).sum(-1)
			a, c = np.where(d2 < radius * radius)
			ii.append(blk[a])
			jj.append(c)
		i, j = np.concatenate(ii), np.concatenate(jj)
	keep = i != j
	if not keep.any():
		return np.zeros((0, 2), int)
	i, j = i[keep].astype(np.int64), j[keep].astype(np.int64)
	n = len(E)
	code = np.sort(np.minimum(i, j) * n + np.maximum(i, j))
	code = code[np.concatenate([[True], code[1:] != code[:-1]])]           # np.unique, several times quicker here
	return np.stack([code // n, code % n], 1)


def two_ring_keys(n, tris):
	"""Sorted codes i * n + j of every pair of vertices that are neighbours or share a neighbour."""
	nb, starts = vertex_rings(n, tris)
	src = np.repeat(np.arange(n), np.diff(starts))
	if sp is not None:
		A = sp.csr_matrix((np.ones(len(nb), np.int32), (src, nb)), shape=(n, n))
		A2 = (A + A @ A).tocoo()
		return np.unique(A2.row.astype(np.int64) * n + A2.col)
	keys = [src.astype(np.int64) * n + nb]
	for v in range(n):
		ring = nb[starts[v]:starts[v + 1]].astype(np.int64)
		keys.append((ring[:, None] * n + ring[None, :]).ravel())
	return np.unique(np.concatenate(keys))


def contact_pairs(N0, E, verts, near_keys, contact=CONTACT, apart=APART):
	"""Pairs of vertices that touch in the expression E and are not neighbours on the mesh; at least one of each
	pair is among `verts` (the vertices the shape moves), the other may be any vertex of the head.
	Returns (pairs (k, 2), new (k,) flags): new = they were apart on the neutral face (eyelids in a blink);
	not new = they touch on the neutral face as well (closed lips)."""
	pr = near_pairs(E, verts, contact)
	if len(pr):
		# not neighbours, nor neighbours of neighbours (those are held by the triangles between them)
		code = pr[:, 0].astype(np.int64) * len(N0) + pr[:, 1]
		at = np.minimum(np.searchsorted(near_keys, code), len(near_keys) - 1)
		pr = pr[near_keys[at] != code]
	if not len(pr):
		return np.zeros((0, 2), int), np.zeros(0, bool)
	d0 = np.linalg.norm(N0[pr[:, 0]] - N0[pr[:, 1]], axis=1)
	dE = np.linalg.norm(E[pr[:, 0]] - E[pr[:, 1]], axis=1)
	new = d0 > np.maximum(apart, 3.0 * dE)          # they came together from at least three times as far
	old = d0 <= contact
	sel = new | old
	return pr[sel], new[sel]


def closing_amount(N0, delta, apart=APART, steps=6, hidden=None):
	"""Some shapes on the average head go too far: at 1 the upper eyelid has passed through the lower one and hangs
	below it, and the lids actually meet at about 0.6. Returns that amount (below 1) when the shape drives at least
	ten pairs of points, apart on the neutral face, through each other by more than 2 mm; otherwise 1.
	The amount is where half of those pairs have met: the lid edges are then shut along their whole length, the upper
	one resting just over the lower (at the first touch a slit is still open in the middle; judged by eye)."""
	size = np.linalg.norm(delta, axis=1)
	# to start 3 mm from another point and end 2 mm past it, a point (or the pair between them) travels 5 mm
	if size.max() < apart + 0.002:
		return 1.0
	movers = np.where(size > 0.5 * (apart + 0.002))[0]
	if len(movers) < 10:
		return 1.0
	# look at a few amounts on the way; the radius is wide enough that a pair cannot slip through between two looks
	reach = 0.001 + 0.5 * float(size.max()) * 2.0 / steps
	box = np.where(((N0 >= N0[movers].min(0) - size.max() - reach) & (N0 <= N0[movers].max(0) + size.max() + reach)).all(1))[0]
	inside = np.searchsorted(box, movers)
	found = []
	for a in np.linspace(1.0 / steps, 1.0, steps):
		pr = near_pairs((N0 + a * delta)[box], inside, reach)
		found.append(box[pr])
	pr = np.concatenate(found)
	code = np.unique(pr[:, 0] * len(N0) + pr[:, 1])
	pr = np.stack([code // len(N0), code % len(N0)], 1)
	if hidden is not None and len(pr):
		# a lip rolling into a mouth cavity passes its hidden walls; that is not the shape going too far
		pr = pr[~(hidden[pr[:, 0]] | hidden[pr[:, 1]])]
	if len(pr) < 10:
		return 1.0
	p = N0[pr[:, 0]] - N0[pr[:, 1]]
	r = delta[pr[:, 0]] - delta[pr[:, 1]]
	d0 = np.linalg.norm(p, axis=1)
	al = -(p * r).sum(1) / np.maximum((r * r).sum(1), 1e-30)
	dmin = np.linalg.norm(p + al[:, None] * r, axis=1)
	dend = np.linalg.norm(p + r, axis=1)
	through = (d0 > apart) & (dmin < 0.001) & (al > 0.05) & (al < 0.95) & (dend > 0.002)
	if through.sum() < 10:
		return 1.0
	return float(np.clip(np.median(al[through]), 0.2, 1.0))


# ---------------------------------------------------------------- one shape
class Fitter:
	"""Holds what is the same for every shape of one head: the two neutral faces, the triangles and their frames."""

	def __init__(self, N0, N1, tris, rings=RINGS, contact_weight=CONTACT_WEIGHT, contacts=True, locked=None):
		self.N0, self.N1 = np.asarray(N0, float), np.asarray(N1, float)
		self.tris = np.asarray(tris, int)
		self.n = len(self.N0)
		self.rings, self.contact_weight, self.contacts = rings, contact_weight, contacts
		self.locked = None if locked is None else np.asarray(locked, bool)     # vertices that never get a fitted offset
		self.near_keys = two_ring_keys(self.n, self.tris)
		self.Ri, self.Q, self.area, self.tri_ok = target_frames(self.N1, self.tris)
		# Triangles the fit itself crushed or turned over flip at the smallest stretch. They are asked only to turn
		# with the expression (no stretch), and are held to that as firmly as if they still had their full size.
		_, _, area0, ok0 = target_frames(self.N0, self.tris)
		n0, n1 = tri_normals(self.N0, self.tris), tri_normals(self.N1, self.tris)
		cos = (n0 * n1).sum(1) / (np.linalg.norm(n0, axis=1) * np.linalg.norm(n1, axis=1) + 1e-30)
		e1 = np.linalg.norm(self.N1[self.tris[:, 1]] - self.N1[self.tris[:, 0]], axis=1)
		sound = (self.area > 1e-14) & (e1 > 1e-9)
		self.spoilt = ok0 & sound & ((cos < 0.7) | (self.area < 0.3 * area0) | ~self.tri_ok)
		self.area0 = area0
		self.tri_ok = self.tri_ok | self.spoilt
		a0 = 0.5 * np.linalg.norm(np.cross(self.N0[self.tris[:, 1]] - self.N0[self.tris[:, 0]],
		                                   self.N0[self.tris[:, 2]] - self.N0[self.tris[:, 0]]), axis=1)
		self.mean_area = float(np.median(a0[a0 > 0])) if (a0 > 0).any() else 1.0
		# a triangle row is a slope (offset over length), a contact row an offset: the edge length makes them comparable
		self.cw = contact_weight / np.sqrt(2.0 * self.mean_area)

	def fit(self, delta):
		"""One shape (n, 3) offsets on the average head -> (offsets on the fitted head, facts about the solve)."""
		delta = np.asarray(delta, float)
		moved = np.linalg.norm(delta, axis=1) > MOVED
		info = {"moved": int(moved.sum()), "contacts_new": 0, "contacts_kept": 0}
		out = np.zeros_like(delta)
		if not moved.any():
			return out, info
		free = grow(moved, self.tris, self.rings)
		if self.locked is not None:
			free &= ~self.locked
		tsel = np.where(free[self.tris].any(1) & self.tri_ok)[0]
		t = self.tris[tsel]
		E = self.N0 + delta
		S0, s_ok = source_gradients(self.N0, E, t)
		Ri, Q = self.Ri[tsel], self.Q[tsel]
		nt = len(t)
		cb, cc = Ri[:, 0, :], Ri[:, 1, :]                            # coefficients of vertex b and c, per direction j
		ca = -(cb + cc)
		rows = np.repeat(np.arange(2 * nt), 3)
		cols = np.stack([t[:, 0], t[:, 1], t[:, 2]], 1)              # (T, 3)
		cols = np.repeat(cols[:, None, :], 2, axis=1).reshape(-1)    # per triangle: j = 0 (a, b, c), j = 1 (a, b, c)
		# contacts
		crow_i, crow_j, crhs = np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
		if self.contacts:
			pr, new = contact_pairs(self.N0, E, np.where(moved)[0], self.near_keys)
			if len(pr):
				i, j = pr[:, 0], pr[:, 1]
				# new contact: the fitted points end as close as the average head's do. Kept contact: the gap the
				# fitted neutral face has there stays as it is (the offsets differ by what they differ on the average head)
				tgt_new = (E[i] - E[j]) - (self.N1[i] - self.N1[j])
				tgt_old = delta[i] - delta[j]
				crhs = np.where(new[:, None], tgt_new, tgt_old) * self.cw
				crow_i, crow_j = i, j
				info["contacts_new"], info["contacts_kept"] = int(new.sum()), int((~new).sum())
		idx = np.full(self.n, -1)
		fv = np.where(free)[0]
		idx[fv] = np.arange(len(fv))
		nf = len(fv)
		nc = len(crow_i)
		n1 = tri_normals(self.N1, t)
		src_flip = (tri_normals(self.N0, t) * tri_normals(E, t)).sum(1) < 0
		stiff = self.spoilt[tsel].copy()
		for attempt in range(REPAIRS + 1):
			S = S0.copy()
			w = np.sqrt(self.area[tsel] / self.mean_area) * s_ok
			if stiff.any():
				U_, _, Vt_ = np.linalg.svd(S[stiff])
				det = np.linalg.det(U_ @ Vt_)
				U_[:, :, 2] *= det[:, None]
				S[stiff] = U_ @ Vt_                                  # the turning part of the stretch-and-turn
				w[stiff] = SPOILT_WEIGHT * np.sqrt(np.maximum(self.area0[tsel][stiff], self.area[tsel][stiff]) / self.mean_area)
			# rows: for each triangle and each of the 2 in-plane directions j, sum_v c[v, j] * d[v] = ((S - I) Q)[:, j]
			G = (S - np.eye(3)) @ Q                                  # (T, 3, 2)
			vals = (np.stack([ca, cb, cc], axis=2) * w[:, None, None]).reshape(-1)       # (T, j, vertex)
			rhs = (G * w[:, None, None]).transpose(0, 2, 1).reshape(2 * nt, 3)           # row (t, j) -> the 3 coordinates
			R = np.concatenate([rows, 2 * nt + np.repeat(np.arange(nc), 2)])
			Cc = np.concatenate([cols, np.stack([crow_i, crow_j], 1).reshape(-1)]).astype(int)
			Vv = np.concatenate([vals, np.tile([self.cw, -self.cw], nc)])
			B = np.vstack([rhs, crhs])
			keep = idx[Cc] >= 0                                      # fixed vertices have offset 0: their columns drop out
			R, Cc, Vv = R[keep], idx[Cc[keep]], Vv[keep]
			nr = 2 * nt + nc
			eps = 1e-9
			if sp is not None:
				A = sp.csr_matrix((Vv, (R, Cc)), shape=(nr, nf))
				M = (A.T @ A + eps * sp.identity(nf)).tocsc()
				X = spla.splu(M).solve(A.T @ B)
			else:
				A = np.zeros((nr, nf))
				np.add.at(A, (R, Cc), Vv)
				X = np.linalg.solve(A.T @ A + eps * np.eye(nf), A.T @ B)
			out[:] = 0.0
			out[fv] = X
			# a triangle the answer turns over, that the average head's shape does not, is held to a turn and solved again
			flip = ((n1 * tri_normals(self.N1 + out, t)).sum(1) < 0) & ~src_flip & ~stiff
			if not flip.any():
				break
			stiff |= flip
			info["repaired"] = info.get("repaired", 0) + int(flip.sum())
		info["free"] = int(nf)
		return out, info


# ---------------------------------------------------------------- no triangle inside out
def untangle(N1, delta, tris, protect=None, limit=UPRIGHT, rounds=UNTANGLE_ROUNDS):
	"""Turn back every triangle that `delta` (offsets at value 1) turns inside out on the neutral head N1: a triangle whose
	normal ends more than 90 degrees from where it is on the neutral face. Each round, the corners of each such triangle
	move along the direction that turns it back fastest, just far enough (so the change is as small as it can be: tenths of
	a millimetre), until its normal is `limit` (a cosine) on the right side. Vertices in `protect` (points that must
	touch: lid edges, lips) stay unless all three corners of a triangle are protected, or the triangle cannot be turned
	back without them. Returns (new delta, triangles that were inside out, triangles still inside out)."""
	n1 = tri_normals(N1, tris)
	a1 = np.linalg.norm(n1, axis=1)
	sound = a1 > 1e-14
	unit = n1 / np.maximum(a1, 1e-30)[:, None]
	P = N1 + delta
	N = tri_normals(P, tris)
	first = int((((N * unit).sum(1) < 0) & sound).sum())
	if not first:
		return delta, 0, 0
	d = np.array(delta, float)
	protect = np.zeros(len(N1), bool) if protect is None else protect
	near = grow(np.isin(np.arange(len(N1)), tris[((N * unit).sum(1) < limit * np.linalg.norm(N, axis=1)) & sound]), tris, 3)
	sel = np.where(near[tris].any(1) & sound)[0]             # only the neighbourhood is looked at again each round
	t, u, area = tris[sel], unit[sel], a1[sel]
	best, since = float("inf"), 0
	for it in range(rounds):
		P = N1 + d
		N = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
		f = (N * u).sum(1)
		ln = np.linalg.norm(N, axis=1)
		bad = np.where(f < limit * ln)[0]
		if not len(bad):
			break
		short = float((limit * ln[bad] - f[bad]).sum())       # how far the triangles still are from upright, together
		since = 0 if short < 0.99 * best else since + 1
		best = min(best, short)
		if since > 80:                              # going round in circles: what is left stays
			break
		step = np.zeros((len(N1), 3))
		count = np.zeros(len(N1))
		a, b, c = t[bad, 0], t[bad, 1], t[bad, 2]
		ub = u[bad]
		grads = (np.cross(ub, P[c] - P[b]), np.cross(P[c] - P[a], ub), np.cross(ub, P[b] - P[a]))       # of f, by corner
		free = np.stack([~protect[a], ~protect[b], ~protect[c]], 1)
		free[~free.any(1)] = True
		want = 1.5 * limit * np.maximum(ln[bad], 0.3 * area[bad]) - f[bad]
		tot = sum((g * g).sum(1) * free[:, k] for k, g in enumerate(grads))
		ok = tot > 1e-30
		for k, v in enumerate((a, b, c)):
			m = ok & free[:, k]
			np.add.at(step, v[m], (want[m] / tot[m])[:, None] * grads[k][m])
			np.add.at(count, v[m], 1.0)
		moved = count > 0
		d[moved] += (0.5 if it < rounds // 2 else 0.25) * step[moved] / count[moved][:, None]
	wrong = ((tri_normals(N1 + d, tris) * unit).sum(1) < 0) & sound
	left = int(wrong.sum())
	if left and protect.any():
		# what is left is held by the points that must touch (the lid edge itself): the corners of those triangles,
		# and only those, give way too (on an MPFB body mesh a tenth of a millimetre; the lids close as before)
		loose = protect.copy()
		loose[tris[wrong]] = False
		if (loose != protect).any():
			d2, _, left2 = untangle(N1, d, tris, loose, limit, rounds)
			if left2 < left:
				d, left = d2, left2
	if left >= first:
		return delta, first, first                 # it did not help (never seen): leave the shape as it was
	return d, first, left


# ---------------------------------------------------------------- measurements
def fold_counts(base, shaped, tris):
	"""(triangles the shape turns inside out, triangles it turns by more than 60 degrees), against `base`."""
	a, b = tri_normals(base, tris), tri_normals(shaped, tris)
	c = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)
	return int((c < 0).sum()), int((c < 0.5).sum())


def closing_gap(N0, N1, d_src, d_new, tris, near_keys=None, plain=None):
	"""For a shape that brings points together (a blink): how far apart those points end on the average head, on
	the fitted head with the average head's offsets, and on the fitted head with the fitted offsets. Millimetres,
	mean and worst over the touching pairs. None when the shape brings nothing together."""
	n = len(N0)
	if near_keys is None:
		near_keys = two_ring_keys(n, tris)
	moved = np.where(np.linalg.norm(d_src, axis=1) > MOVED)[0]
	pr, new = contact_pairs(N0, N0 + d_src, moved, near_keys)
	pr = pr[new]
	if not len(pr):
		return None
	i, j = pr[:, 0], pr[:, 1]

	def gap(X):
		g = np.linalg.norm(X[i] - X[j], axis=1) * 1000
		return [round(float(g.mean()), 3), round(float(g.max()), 3)]
	d_plain = d_src if plain is None else plain
	src = gap(N0 + d_src)
	plain = gap(N1 + d_plain)
	fitted = gap(N1 + d_new)
	err = np.linalg.norm(((N1 + d_new)[i] - (N1 + d_new)[j]) - ((N0 + d_src)[i] - (N0 + d_src)[j]), axis=1) * 1000
	errp = np.linalg.norm(((N1 + d_plain)[i] - (N1 + d_plain)[j]) - ((N0 + d_src)[i] - (N0 + d_src)[j]), axis=1) * 1000
	g_src = np.linalg.norm((N0 + d_src)[i] - (N0 + d_src)[j], axis=1)
	g_fit = np.linalg.norm((N1 + d_new)[i] - (N1 + d_new)[j], axis=1)
	g_plain = np.linalg.norm((N1 + d_plain)[i] - (N1 + d_plain)[j], axis=1)
	return {"pairs": int(len(pr)), "average_head_mm": src, "plain_mm": plain, "fitted_mm": fitted,
	        # how much wider or narrower than on the average head the gap between two meeting points is, at worst
	        "gap_off_fitted_mm": round(float(np.abs(g_fit - g_src).max() * 1000), 3),
	        "gap_off_plain_mm": round(float(np.abs(g_plain - g_src).max() * 1000), 3),
	        "open_mm": round(float(np.linalg.norm(N1[i] - N1[j], axis=1).mean() * 1000), 3),
	        "off_closed_plain_mm": round(float(errp.max()), 3), "off_closed_fitted_mm": round(float(err.max()), 3)}


# ---------------------------------------------------------------- all shapes
def transfer(N0, N1, tris, deltas, names, combined=None, contacts=True, locked=None, progress=None, fix_overshoot=True,
             hidden=None, tidy=True):
	"""Fit every shape. deltas: (k, n, 3) offsets on the average head N0; N1: the fitted neutral head; tris (t, 3).
	Returns (new deltas (k, n, 3), report). report["shapes"][name] holds the fold counts and closing gaps."""
	t0 = time.time()
	names = list(names)
	deltas = np.asarray(deltas, float)
	combined = COMBINED if combined is None else combined
	fitter = Fitter(N0, N1, tris, contacts=contacts, locked=locked)
	out = np.zeros_like(deltas)
	report = {"shapes": {}}
	order = [n for n in names if n not in combined] + [n for n in names if n in combined]
	done, amount = {}, {}
	for q, name in enumerate(order):
		k = names.index(name)
		d = deltas[k]
		partners = [p for p in combined.get(name, ()) if p in done and p in names]
		if partners:
			extra_src = sum(deltas[names.index(p)] * amount[p] for p in partners)
			both, info = fitter.fit(d + extra_src)
			new = both - sum(done[p] for p in partners)
			# where the shape itself does nothing on the average head it must do nothing here either
			quiet = ~grow(np.linalg.norm(d, axis=1) > MOVED, fitter.tris, RINGS)
			new[quiet] = 0.0
			info["fitted_with"] = partners
			amount[name] = 1.0
			want = d                                              # what the shape is on the average head
			src_pose, new_pose, plain_pose = d + extra_src, both, d + sum(deltas[names.index(p)] for p in partners)
		else:
			amount[name] = closing_amount(fitter.N0, d, hidden=hidden) if fix_overshoot else 1.0
			want = d * amount[name]
			new, info = fitter.fit(want)
			src_pose, new_pose, plain_pose = want, new, d
		if amount[name] < 1.0:
			info["closes_at"] = round(amount[name], 3)             # the average head's shape went too far: it is used up to here
		if tidy:
			# no triangle inside out with the shape alone at 1 (also a shape meant to be used on top of another)
			protect = np.zeros(fitter.n, bool)
			if fitter.contacts:
				pr, _ = contact_pairs(fitter.N0, fitter.N0 + want, np.where(np.linalg.norm(want, axis=1) > MOVED)[0], fitter.near_keys)
				protect[pr.ravel()] = True
			fixed, was, left = untangle(fitter.N1, new, fitter.tris, protect)
			if partners:
				# ... and none with the shapes it is used on top of either (jawOpen + mouthClose): turn about until both hold
				# The shape alone comes first (it is what the plan's test asks); of the answers that hold alone, the one
				# that turns the fewest triangles over together with its partners is kept
				with_them = sum(done[p] for p in partners)
				best = (left, fold_counts(fitter.N1, fitter.N1 + fixed + with_them, fitter.tris)[0], fixed)
				trial = fixed
				for _ in range(3):
					if best[1] == 0:
						break
					pair, _, _ = untangle(fitter.N1, trial + with_them, fitter.tris, protect)
					trial, _, left2 = untangle(fitter.N1, pair - with_them, fitter.tris, protect)
					both_now = fold_counts(fitter.N1, fitter.N1 + trial + with_them, fitter.tris)[0]
					if (left2, both_now) < best[:2]:
						best = (left2, both_now, trial)
				left, _, fixed = best
				was = max(was, 1) if best[1] or was else was
				new_pose = fixed + with_them
			elif was:
				new_pose = fixed
			if was:
				info["untangled"] = [was, left]
			new = fixed
		done[name] = new
		out[k] = new
		info["inside_out_alone"] = fold_counts(fitter.N1, fitter.N1 + new, fitter.tris)[0]
		io_s, bent_s = fold_counts(fitter.N0, fitter.N0 + src_pose, fitter.tris)
		io_p, bent_p = fold_counts(fitter.N1, fitter.N1 + plain_pose, fitter.tris)
		io_f, bent_f = fold_counts(fitter.N1, fitter.N1 + new_pose, fitter.tris)
		info.update(inside_out={"average_head": io_s, "plain": io_p, "fitted": io_f},
		            bent={"average_head": bent_s, "plain": bent_p, "fitted": bent_f},
		            change_max_mm=round(float(np.linalg.norm(new - d, axis=1).max() * 1000), 3),
		            size_max_mm=round(float(np.linalg.norm(new, axis=1).max() * 1000), 3))
		gap = closing_gap(fitter.N0, fitter.N1, src_pose, new_pose, fitter.tris, fitter.near_keys, plain=plain_pose)
		if gap:
			info["closing"] = gap
		report["shapes"][name] = info
		if progress:
			progress(q + 1, len(order), name)
	report["seconds"] = round(time.time() - t0, 3)
	report["sparse"] = sp is not None
	report["inside_out_fitted"] = int(sum(s["inside_out"]["fitted"] for s in report["shapes"].values()))
	# each shape alone at 1 against the fitted neutral face: what a slider, a CSV or a tracker can ask for
	report["inside_out_alone"] = int(sum(s["inside_out_alone"] for s in report["shapes"].values()))
	report["inside_out_plain"] = int(sum(s["inside_out"]["plain"] for s in report["shapes"].values()))
	report["inside_out_average_head"] = int(sum(s["inside_out"]["average_head"] for s in report["shapes"].values()))
	return out, report


def transfer_packed(inp, out):
	"""The job Blender writes: N0, N1, tris, deltas, names (JSON), and optionally `locked` and `hidden` (flags per
	vertex: may not move; cannot be seen from outside the head)."""
	with np.load(inp) as z:
		d = {k: z[k] for k in z.files}
	meta = json.loads(str(d["meta"]))

	def progress(done, of, name):
		print(f"PROGRESS {done} {of} Fitting expressions: {name}", flush=True)
	new, rep = transfer(d["N0"], d["N1"], d["tris"], d["deltas"], meta["names"],
	                    contacts=meta.get("contacts", True), locked=d["locked"] if "locked" in d else None,
	                    progress=progress, hidden=d["hidden"].astype(bool) if "hidden" in d else None)
	np.savez(out, deltas=new.astype(np.float32), report=np.array(json.dumps(rep)))
	print(json.dumps({"seconds": rep["seconds"], "shapes": len(meta["names"])}), flush=True)


# ---------------------------------------------------------------- self-test
def _eye_patch(opening):
	"""A flat patch of skin (in the x-z plane, facing -y) with an almond-shaped eye opening of the given height.
	Returns (vertices, triangles, upper-edge vertex ids, lower-edge vertex ids)."""
	nx, nz = 41, 41
	xs = np.linspace(-0.03, 0.03, nx)
	zs = np.linspace(-0.03, 0.03, nz)
	X, Z = np.meshgrid(xs, zs)
	half = 0.5 * opening * np.clip(1 - (X / 0.015) ** 2, 0, None)      # the opening's half height at each x
	# push the rows apart smoothly so the middle row splits into an upper and a lower lid edge
	up = Z >= 0
	Zw = Z + np.where(up, 1, -1) * half * np.exp(-np.abs(Z) / 0.008)
	V = []
	ids = -np.ones((nz, nx, 2), int)       # the middle row has two copies inside the opening: [.., 0] upper, [.., 1] lower
	mid = nz // 2
	for r in range(nz):
		for c in range(nx):
			if r == mid and half[r, c] > 0:
				ids[r, c, 0] = len(V)
				V.append((X[r, c], 0.0, half[r, c]))
				ids[r, c, 1] = len(V)
				V.append((X[r, c], 0.0, -half[r, c]))
			else:
				ids[r, c, :] = len(V)
				V.append((X[r, c], 0.0, Zw[r, c] if r != mid else 0.0))
	T = []
	for r in range(nz - 1):
		for c in range(nx - 1):
			lay_lo = 0 if r == mid else 1            # cells above the middle row use its upper copy, below its lower
			lay_hi = 1 if r + 1 == mid else 0
			a, b = ids[r, c, lay_lo], ids[r, c + 1, lay_lo]
			e, f = ids[r + 1, c, lay_hi], ids[r + 1, c + 1, lay_hi]
			T += [(a, b, f), (a, f, e)]
	upper = [ids[mid, c, 0] for c in range(nx) if half[mid, c] > 0]
	lower = [ids[mid, c, 1] for c in range(nx) if half[mid, c] > 0]
	return np.array(V, float), np.array(T, int), np.array(upper), np.array(lower)


def _selftest():
	# the average head: an eye 10 mm tall; its blink brings the upper lid down onto the lower lid
	N0, tris, upper, lower = _eye_patch(0.010)
	N1, _, _, _ = _eye_patch(0.006)               # the fitted head: a narrow eye, 6 mm tall
	blink = np.zeros_like(N0)
	for v in range(len(N0)):
		x, _, z = N0[v]
		if z > 0 or v in upper:
			h = 0.010 * max(0.0, 1 - (x / 0.015) ** 2)
			blink[v, 2] = -h * np.exp(-(max(z - 0.5 * h, 0.0) / 0.012) ** 2) * 0.97   # stops just short of the lower lid
	names = ["eyeBlinkLeft"]
	new, rep = transfer(N0, N1, tris, blink[None], names)
	r = rep["shapes"]["eyeBlinkLeft"]
	mid = len(upper) // 2
	gap_src = float(np.linalg.norm((N0 + blink)[upper[mid]] - (N0 + blink)[lower[mid]]) * 1000)
	plain = (N1 + blink)[upper[mid], 2] - (N1 + blink)[lower[mid], 2]
	fitted = (N1 + new[0])[upper[mid], 2] - (N1 + new[0])[lower[mid], 2]
	print(f"average head: lids {gap_src:.2f} mm apart when closed")
	print(f"narrow eye, plain offsets: upper lid {plain * 1000:+.2f} mm from the lower (negative = it went through)")
	print(f"narrow eye, fitted: {fitted * 1000:+.2f} mm; touching pairs {r['closing']['pairs']}, "
	      f"off the closed position by {r['closing']['off_closed_fitted_mm']:.3f} mm at worst (plain {r['closing']['off_closed_plain_mm']:.2f} mm)")
	print(f"triangles inside out: plain {r['inside_out']['plain']}, fitted {r['inside_out']['fitted']}; {rep['seconds']} s")
	assert plain * 1000 < -2.0, "the test head should show the fault: plain offsets push the lid through"
	assert abs(fitted * 1000 - gap_src) < 0.5, "the fitted blink does not close the narrow eye within 0.5 mm"
	assert r["closing"]["off_closed_fitted_mm"] < 0.5
	assert r["inside_out"]["fitted"] == 0
	# an unchanged head gives the shapes back
	same, _ = transfer(N0, N0, tris, blink[None], names)
	worst = float(np.abs(same[0] - blink).max() * 1000)
	print(f"same head in, same shape out: worst difference {worst:.4f} mm")
	assert worst < 0.05
	print("selftest OK")
	return {"plain_gap_mm": round(plain * 1000, 3), "fitted_gap_mm": round(fitted * 1000, 3),
	        "average_gap_mm": round(gap_src, 3), "off_closed_fitted_mm": r["closing"]["off_closed_fitted_mm"],
	        "inside_out_fitted": r["inside_out"]["fitted"], "same_head_difference_mm": round(worst, 5)}


if __name__ == "__main__":
	if len(sys.argv) == 4 and sys.argv[1] == "--job":
		transfer_packed(sys.argv[2], sys.argv[3])
	else:
		_selftest()
