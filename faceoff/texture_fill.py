# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off texture gap fill and seams (system Python: numpy, scipy).

Works on the bake's list of texels (the pixels of the texture that lie on the head's skin):

  Grid          a coarse copy of the texture for everything that only needs broad strokes (blurs, fills)
  mirror_map    for every texel, the texel at the mirrored place on the other side of the head
  mirror_fill   skin no photo saw takes the colour of the other side
  smooth_fill   what is still unseen takes the surrounding skin tone (push-pull pyramid), plus the old
                texture's fine grain so it does not look like plastic
  pad_islands   the islands are grown into the unused texture so no seam shows when the texture is shrunk
  smooth_on_mesh  a value known at some vertices spread smoothly over the whole mesh; because it lives on the
                  mesh and not in the picture, it is the same on both sides of every UV seam
  seam_pairs, seam_step  the UV seams of the mesh and the colour step across them in a finished texture
"""
import numpy as np
from scipy import ndimage


class Grid:
	"""The texels (rows ty, columns tx of an H x W texture) gathered into cells of step x step pixels."""

	def __init__(self, ty, tx, H, W, step=4):
		self.step = step
		self.h, self.w = -(-H // step), -(-W // step)
		self.cell = (ty // step) * self.w + tx // step
		self.gy = (ty + 0.5) / step - 0.5
		self.gx = (tx + 0.5) / step - 0.5
		self.n = self.h * self.w
		self._taps = None

	def splat(self, vals, weight):
		"""Sum of weight * vals and of weight per cell. vals (N,) or (N, C)."""
		weight = np.asarray(weight, np.float64)
		ws = np.bincount(self.cell, weight, self.n).reshape(self.h, self.w)
		vals = np.asarray(vals, np.float64)
		if vals.ndim == 1:
			return np.bincount(self.cell, weight * vals, self.n).reshape(self.h, self.w), ws
		return np.stack([np.bincount(self.cell, weight * vals[:, c], self.n).reshape(self.h, self.w)
		                 for c in range(vals.shape[1])], -1), ws

	def sample(self, grid):
		"""The grid's value at every texel (bilinear)."""
		if self._taps is None:
			x = np.clip(self.gx, 0, self.w - 1)
			y = np.clip(self.gy, 0, self.h - 1)
			x0 = np.minimum(x.astype(np.int64), max(self.w - 2, 0))
			y0 = np.minimum(y.astype(np.int64), max(self.h - 2, 0))
			fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
			x1, y1 = np.minimum(x0 + 1, self.w - 1), np.minimum(y0 + 1, self.h - 1)
			self._taps = ((y0 * self.w + x0, (1 - fx) * (1 - fy)), (y0 * self.w + x1, fx * (1 - fy)),
			              (y1 * self.w + x0, (1 - fx) * fy), (y1 * self.w + x1, fx * fy))
		flat = np.asarray(grid, np.float32).reshape(self.n, -1)
		out = sum(flat[i] * w[:, None] for i, w in self._taps)
		return out[:, 0] if grid.ndim == 2 else out

	def blur_cells(self, vals, weight, sigma_px):
		"""Weighted blur of per-texel values over the skin only, left on the grid: (blurred values per cell,
		blurred weight per cell)."""
		s, ws = self.splat(vals, weight)
		sig = max(sigma_px / self.step, 0.5)
		wb = ndimage.gaussian_filter(ws, sig, mode="constant")
		if s.ndim == 2:
			return ndimage.gaussian_filter(s, sig, mode="constant") / np.maximum(wb, 1e-9), wb
		sb = np.stack([ndimage.gaussian_filter(s[..., c], sig, mode="constant") for c in range(s.shape[2])], -1)
		return sb / np.maximum(wb, 1e-9)[..., None], wb

	def blur(self, vals, weight, sigma_px):
		"""Weighted blur of per-texel values over the skin only. Returns (blurred values per texel, how much
		weight stood behind each)."""
		vb, wb = self.blur_cells(vals, weight, sigma_px)
		return self.sample(vb), self.sample(wb) / self.step ** 2


def mirror_map(P0, tolerance=None):
	"""For texel positions P0 (N, 3) on the unfitted head: the index of the texel nearest the mirrored position
	(left and right swapped), and whether there is one close enough. The mirror plane is the middle of the head's
	width."""
	from scipy.spatial import cKDTree
	centre = 0.5 * (P0[:, 0].min() + P0[:, 0].max())
	tree = cKDTree(P0)
	Q = P0 * np.array([-1.0, 1.0, 1.0]) + np.array([2 * centre, 0, 0])
	dist, idx = tree.query(Q, workers=-1)
	if tolerance is None:
		step = np.median(tree.query(P0[:: max(1, len(P0) // 2000)], k=2)[0][:, 1])
		tolerance = 4 * step
	return idx, dist < tolerance


def mirror_fill(col, cover, idx, ok):
	"""Texels no photo covers take the mirrored texel's colour. Returns (colours, cover, how much of each texel
	came from the mirror side 0..1)."""
	c2 = np.where(ok, cover[idx], 0.0) * (1 - cover)
	tot = cover + c2
	out = (col * cover[:, None] + col[idx] * c2[:, None]) / np.maximum(tot, 1e-9)[:, None]
	return out, np.clip(tot, 0, 1), c2


def push_pull(col, w):
	"""Fill a picture (h, w, C) whose confidence is w (h, w, 0..1) from its confident parts, coarse to fine."""
	h, wd = w.shape
	if min(h, wd) <= 2:
		tot = max(float(w.sum()), 1e-9)
		return np.broadcast_to((col * w[..., None]).sum((0, 1)) / tot, col.shape).copy()
	H2, W2 = h + h % 2, wd + wd % 2
	cp = np.zeros((H2, W2, col.shape[2]))
	wp = np.zeros((H2, W2))
	cp[:h, :wd], wp[:h, :wd] = col * w[..., None], w
	cs = cp.reshape(H2 // 2, 2, W2 // 2, 2, -1).sum((1, 3))
	ws = wp.reshape(H2 // 2, 2, W2 // 2, 2).sum((1, 3))
	coarse = push_pull(cs / np.maximum(ws, 1e-9)[..., None], np.clip(ws, 0, 1))
	up = np.stack([ndimage.zoom(coarse[..., c], (H2 / coarse.shape[0], W2 / coarse.shape[1]), order=1, mode="nearest")
	               for c in range(col.shape[2])], -1)[:h, :wd]
	return col * w[..., None] + up * (1 - w[..., None])


def smooth_fill(grid, col, cover):
	"""The surrounding skin tone for every texel: the covered colours spread over the gaps. Returns (N, 3)."""
	s, ws = grid.splat(col, cover)
	cnt = np.bincount(grid.cell, None, grid.n).reshape(grid.h, grid.w)
	conf = np.clip(ws / np.maximum(cnt, 1), 0, 1)
	conf = np.where(conf > 0.6, conf, 0.0)     # half-seen cells at a hair line are not a colour to spread
	filled = push_pull(s / np.maximum(ws, 1e-9)[..., None], conf)
	soft = np.stack([ndimage.gaussian_filter(filled[..., c], 3.0, mode="nearest") for c in range(3)], -1)
	filled = filled * conf[..., None] + soft * (1 - conf[..., None])
	return grid.sample(filled)


def pad_islands(img, used, pad, also=(), in_place=False):
	"""Grow the used part of a texture (H, W, 3) by pad pixels into the unused part, with the nearest colour.
	also: more pictures of the same layout to treat the same way, in place. in_place: change img itself and
	make no copy (a 4096 picture is 200 MB). Returns (picture, texels added)."""
	if pad <= 0:
		return img, 0
	dist, near = ndimage.distance_transform_edt(~used, return_indices=True)
	sel = (~used) & (dist <= pad)
	del dist
	iy, ix = near[0][sel], near[1][sel]
	del near
	out = img if in_place else img.copy()
	out[sel] = img[iy, ix]
	for other in also:
		other[sel] = other[iy, ix]
	return out, int(sel.sum())


def smooth_on_mesh(n_verts, tris, values, weight, prior, smooth=1.0, prior_weight=0.02):
	"""Spread values known at some vertices over the mesh.
	values (V, C) with weight (V,) saying how well each is known (0 = not at all); prior (C,) or (V, C) is what a
	vertex far from every known one drifts to. Minimises  sum w |r - value|^2 + smooth * sum over edges |r_a - r_b|^2
	+ prior_weight * sum |r - prior|^2.  Returns (V, C)."""
	from scipy import sparse
	from scipy.sparse.linalg import splu
	L = _laplacian(n_verts, tris)
	A = (smooth * L + sparse.diags(np.asarray(weight, float) + prior_weight)).tocsc()
	lu = splu(A)
	values = np.asarray(values, float)
	prior = np.asarray(prior, float)
	rhs = values * np.asarray(weight, float)[:, None] + prior_weight * (prior[None, :] if prior.ndim == 1 else prior)
	return np.stack([lu.solve(rhs[:, c]) for c in range(values.shape[1])], 1)


_lap = {}


def _laplacian(n_verts, tris):
	key = (n_verts, tris.shape, tris.ctypes.data)
	if key not in _lap:
		from scipy import sparse
		e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
		e = np.unique(np.sort(e, axis=1), axis=0)
		a, b = e[:, 0], e[:, 1]
		one = np.ones(len(e))
		_lap.clear()
		_lap[key] = sparse.coo_matrix((np.concatenate([one, one, -one, -one]),
		                               (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]))), shape=(n_verts, n_verts)).tocsc()
	return _lap[key]


class MeshField:
	"""Broad (blurred) versions of per-texel values, worked out on the mesh's vertices and not in the picture: the
	same on both sides of every UV seam and in every UV layout. tv (N, 3): the vertices of each texel's triangle,
	bw (N, 3): its position inside it."""

	def __init__(self, n_verts, tris, tv, bw):
		self.n, self.tris, self.tv = n_verts, tris, tv
		self.bw = np.asarray(bw, np.float64)
		self._bw32 = [np.ascontiguousarray(self.bw[:, c], np.float32) for c in range(3)]
		self._tv = [np.ascontiguousarray(tv[:, c]) for c in range(3)]
		self.count = sum(np.bincount(tv[:, c], self.bw[:, c], n_verts) for c in range(3))

	def gather(self, vals, weight):
		"""Per vertex: the weighted mean of the texels around it (V, C), the share of them with weight (V,), and
		the mean of all (C,)."""
		vals = np.asarray(vals, np.float64)
		if vals.ndim == 1:
			vals = vals[:, None]
		weight = np.asarray(weight, np.float64)
		sel = np.flatnonzero(weight > 0)        # most photos see a small part of the head: only those texels are added up
		if len(sel) > 0.7 * len(weight):
			sel = slice(None)
		vals, weight, tv, bw = vals[sel], weight[sel], self.tv[sel], self.bw[sel]
		num = np.zeros((self.n, vals.shape[1]))
		cov = np.zeros(self.n)
		for c in range(3):
			b = bw[:, c] * weight
			cov += np.bincount(tv[:, c], b, self.n)
			for ch in range(vals.shape[1]):
				num[:, ch] += np.bincount(tv[:, c], b * vals[:, ch], self.n)
		mean = num.sum(0) / max(cov.sum(), 1e-9)
		val = np.where(cov[:, None] > 1e-9, num / np.maximum(cov, 1e-9)[:, None], mean[None, :])
		return val, np.where(self.count > 0, cov / np.maximum(self.count, 1e-9), 0.0), mean

	def low(self, vals, weight, smooth=6.0):
		"""The broad version of vals where weight says they are known: (per vertex (V, C), share known (V,))."""
		val, share, mean = self.gather(vals, weight)
		return smooth_on_mesh(self.n, self.tris, val, share, mean, smooth=smooth, prior_weight=1e-4), share

	def at_texels(self, vert_vals):
		"""Per-vertex values (V,) or (V, C) at every texel, float32: each texel's three corners, weighted. Added up
		corner by corner in float32: the plain way builds an (N, 3, C) float64 array first, which at 2048 took a
		quarter of a second a call, and the clean join calls this some twenty-five times."""
		v = np.asarray(vert_vals, np.float32)
		out = None
		for c in range(3):
			part = v[self._tv[c]]
			part *= self._bw32[c] if v.ndim == 1 else self._bw32[c][:, None]
			out = part if out is None else np.add(out, part, out=out)
		return out


def vertex_mirror(X0, tris):
	"""For each vertex of the unfitted head the vertex at the mirrored place, and whether there is one close by."""
	from scipy.spatial import cKDTree
	used = np.unique(tris)
	P = X0[used]
	centre = 0.5 * (P[:, 0].min() + P[:, 0].max())
	tree = cKDTree(P)
	dist, j = tree.query(P * np.array([-1.0, 1.0, 1.0]) + np.array([2 * centre, 0, 0]))
	step = np.median(tree.query(P, k=2)[0][:, 1])
	idx = np.arange(len(X0))
	ok = np.zeros(len(X0), bool)
	idx[used] = used[j]
	ok[used] = dist < 1.5 * step
	return idx, ok


def seam_pairs(tris, tri_uv, only=None):
	"""The UV seams: mesh edges whose two triangles place them at different spots of the texture.
	tris (T, 3) vertex numbers, tri_uv (T, 3, 2); only: triangle numbers to look at.
	Returns an array (S, 2, 3, 2): per seam and side, the UVs of the edge's two ends and of the triangle's third
	corner (which says where that side's inside is). The ends are in the same order on both sides."""
	sel = np.arange(len(tris)) if only is None else np.asarray(only)
	rows = []
	for c in range(3):
		a, b, o = tris[sel, c], tris[sel, (c + 1) % 3], (c + 2) % 3
		flip = a > b
		ua, ub = tri_uv[sel, c], tri_uv[sel, (c + 1) % 3]
		lo = np.where(flip, b, a)
		hi = np.where(flip, a, b)
		u0 = np.where(flip[:, None], ub, ua)
		u1 = np.where(flip[:, None], ua, ub)
		rows.append((lo, hi, u0, u1, tri_uv[sel, o]))
	lo = np.concatenate([r[0] for r in rows])
	hi = np.concatenate([r[1] for r in rows])
	u0 = np.concatenate([r[2] for r in rows])
	u1 = np.concatenate([r[3] for r in rows])
	u2 = np.concatenate([r[4] for r in rows])
	key = lo.astype(np.int64) * (int(tris.max()) + 1) + hi
	order = np.argsort(key, kind="stable")
	key = key[order]
	same = np.where(key[1:] == key[:-1])[0]
	i, j = order[same], order[same + 1]
	apart = (np.abs(u0[i] - u0[j]).max(1) > 1e-5) | (np.abs(u1[i] - u1[j]).max(1) > 1e-5)
	i, j = i[apart], j[apart]
	return np.stack([np.stack([u0[i], u1[i], u2[i]], 1), np.stack([u0[j], u1[j], u2[j]], 1)], 1)


def _seam_points(pairs, W, H, samples, inset):
	"""Pixel positions (S, 2 sides, samples, 2) just inside each side of every seam."""
	px = pairs * np.array([W, -H]) + np.array([0.0, H])
	a, b, c = px[:, :, 0], px[:, :, 1], px[:, :, 2]
	d = b - a
	nrm = np.stack([-d[..., 1], d[..., 0]], -1)
	nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-9)
	nrm *= np.sign(((c - a) * nrm).sum(-1, keepdims=True))        # towards the triangle's inside
	t = np.linspace(0.15, 0.85, samples)[None, None, :, None]
	return a[:, :, None, :] + d[:, :, None, :] * t + nrm[:, :, None, :] * inset


def seam_step(img, pairs, samples=6, inset=2.0, only=None):
	"""Mean CIE76 Delta E between the two sides of the UV seams in a texture img (H, W, 3) 0..1: per seam edge, the
	mean colour just inside one side against the mean colour just inside the other. None without seams.
	only: bool (H, W); a seam edge counts when every point looked at, on both sides, lies where it is True."""
	from skin_mask import rgb_to_lab
	if len(pairs) == 0:
		return None
	H, W = img.shape[:2]
	p = _seam_points(pairs, W, H, samples, inset)
	x = np.clip(p[..., 0], 0, W - 1).astype(int)
	y = np.clip(p[..., 1], 0, H - 1).astype(int)
	lab = rgb_to_lab(np.clip(img[y, x], 0, 1)).mean(2)        # each side's colour along the seam edge (not its grain)
	step = np.linalg.norm(lab[:, 0] - lab[:, 1], axis=-1)
	if only is not None:
		step = step[only[y, x].all((1, 2))]
		if len(step) < 5:
			return None
	return float(step.mean())


def equalise_seams(img, pairs, reach=10.0, only=None, limit=0.1, also=()):
	"""Even the colour out across the UV seams of a texture img (H, W, 3), in place: per seam edge the difference
	between the mean colour just inside its two sides is shared out, half to each side, in full for the first
	pixels and fading to nothing `reach` pixels in. Grain is untouched (only each side's mean moves).
	only: bool (H, W), seam edges all of whose points lie where it is True (skin; painted hair is left alone).
	limit: the largest change per channel (a seam between two different things is not a colour step to remove).
	also: more pictures of the same layout to change by the same amounts. Returns the number of edges evened."""
	if len(pairs) == 0 or reach <= 0:
		return 0
	H, W = img.shape[:2]
	near = _seam_points(pairs, W, H, 6, 2.0)
	x = np.clip(near[..., 0], 0, W - 1).astype(int)
	y = np.clip(near[..., 1], 0, H - 1).astype(int)
	mean = img[y, x].mean(2)                                   # (S, 2, 3)
	diff = np.clip(mean[:, 0] - mean[:, 1], -limit, limit)      # side 0 minus side 1
	use = np.ones(len(pairs), bool) if only is None else only[y, x].all((1, 2))
	if not use.any():
		return 0
	px = pairs[use] * np.array([W, -H]) + np.array([0.0, H])
	diff = diff[use]
	# what each seam edge asks of each texel near it is gathered as a list (texel, change, how strongly) and added
	# up per texel afterwards: only the texels near a seam are ever held, not three whole pictures
	at, val, wt = [], [], []
	length = np.linalg.norm(px[:, :, 1] - px[:, :, 0], axis=-1).max(1)
	for s in range(len(px)):
		n_t = max(int(np.ceil(length[s] * 1.5)), 2)
		t = np.linspace(0.0, 1.0, n_t)[:, None, None]
		k = (np.arange(0.25, reach, 0.5))[None, :, None]
		for side, sign in ((0, -0.5), (1, 0.5)):
			a, b, c = px[s, side]
			d = b - a
			nrm = np.array([-d[1], d[0]])
			nrm = nrm / max(np.linalg.norm(nrm), 1e-9)
			if ((c - a) * nrm).sum() < 0:
				nrm = -nrm
			p = a + d * t + nrm * k                              # (n_t, n_k, 2)
			xi = p[..., 0].astype(int).ravel()
			yi = p[..., 1].astype(int).ravel()
			fall = np.broadcast_to(np.clip((reach - k[..., 0]) / (0.7 * reach), 0, 1), p.shape[:2]).ravel().astype(np.float32)
			ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
			xi, yi, fall = xi[ok], yi[ok], fall[ok]
			at.append(yi.astype(np.int64) * W + xi)
			val.append((sign * diff[s]).astype(np.float32)[None, :] * fall[:, None])
			wt.append(fall)
	at, val, wt = np.concatenate(at), np.concatenate(val), np.concatenate(wt)
	if len(at) == 0:
		return int(use.sum())
	texel, slot = np.unique(at, return_inverse=True)
	slot = slot.ravel()
	del at
	den = np.bincount(slot, wt, len(texel))
	top = np.zeros(len(texel), np.float32)
	np.maximum.at(top, slot, wt)
	change = np.stack([np.bincount(slot, val[:, c], len(texel)) for c in range(3)], 1)
	del val, wt, slot
	change = (change / np.maximum(den, 1e-12)[:, None] * top[:, None]).astype(np.float32)
	ty, tx = texel // W, texel % W
	if only is not None:
		change[~only[ty, tx]] = 0
	img[ty, tx] += change
	for other in also:
		other[ty, tx] += change
	return int(use.sum())


def largest_gap(H, W, ty, tx, gap):
	"""The size, in texels, of the largest joined-up patch of the texels marked gap."""
	im = np.zeros((H, W), bool)
	im[ty[gap], tx[gap]] = True
	lab, n = ndimage.label(im)
	return int(np.bincount(lab.ravel())[1:].max()) if n else 0
