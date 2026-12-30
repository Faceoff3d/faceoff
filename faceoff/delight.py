# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off colour match and delighting (system Python: numpy, scipy).

  gain_compensation  one gain per photo and colour channel so all photos agree where they overlap
  match_views        each photo is pulled, broadly, to the colour all photos agree on where it overlaps them, so no
                     step shows where one photo hands over to the next (the join down the forehead and nose)
  handover_step      the colour step that is left where two photos share a texel about equally (CIE76 Delta E)
  ambient_occlusion  how open each vertex of the head is to the sky (creases, eye sockets and nostrils are less)
  remove_lighting    each photo's lighting is estimated from the head's own shape (nine spherical-harmonic numbers
                     per colour channel, fitted on the skin) and divided out, so the skin colour is left
  damp_highlights    a photo that is much brighter than the others at a texel (a shine) counts less there
  damp_shadows       where a photo shows the skin much darker than well-lit skin (a hood's or a chin's cast shadow,
                     a patch of beard shadow, a strand of hair the mask let through) it counts less, or not at all
  even_sides         what lighting is left: the left and right halves are brought to their common brightness, and
                     some of the broad shading is flattened
  asymmetry          how different the two halves' broad brightness is
  photo_tone, tone_gain  the skin colour as the photos show it, and the one gain per channel that brings the
                     joined texture back to it (the clean-up must not leave the skin redder than the photos)

"Broad" means blurred over a few per cent of the texture: pores, moles, brows and lips are untouched.
"""
import numpy as np

from skin_mask import rgb_to_lab

LUMA = np.array([0.299, 0.587, 0.114])


# ---------------------------------------------------------------- colour match
def gain_compensation(cols, ws, prior=0.05):
	"""One gain per photo and channel that makes every pair of photos agree, on average, where both see the skin
	(the gain compensation of panorama stitching). A weak pull keeps the gains near 1. Returns (V, 3)."""
	V = len(cols)
	gains = np.ones((V, 3))
	if V < 2:
		return gains
	pairs = []
	for i in range(V):
		for j in range(i + 1, V):
			both = (ws[i] > 0.15) & (ws[j] > 0.15)
			n = int(both.sum())
			if n > 200:
				pairs.append((i, j, n, cols[i][both].mean(0), cols[j][both].mean(0)))
	if not pairs:
		return gains
	n_mean = np.mean([p[2] for p in pairs])
	for c in range(3):
		A = np.zeros((V, V))
		b = np.zeros(V)
		m2 = np.mean([p[3][c] ** 2 for p in pairs])
		for i, j, n, mi, mj in pairs:
			A[i, i] += n * mi[c] ** 2
			A[j, j] += n * mj[c] ** 2
			A[i, j] -= n * mi[c] * mj[c]
			A[j, i] -= n * mi[c] * mj[c]
		lam = prior * n_mean * m2
		A += lam * np.eye(V)
		b += lam
		gains[:, c] = np.linalg.solve(A, b)
	return np.clip(gains, 0.5, 2.0)


def match_views(field, cols, ws, strength=1.0, smooth=2.0, rounds=3):
	"""cols: list of (N, 3) colours per photo; ws: list of (N,) weights; field: texture_fill.MeshField.
	Each photo's broad colour is pulled to the broad colour all photos agree on where it sees the skin.
	Returns the corrected colours."""
	cols = list(cols)        # every photo that is changed gets a new array below; the caller's are left alone
	if strength <= 0 or len(cols) < 2:
		return cols
	wsum = np.maximum(sum(ws), 1e-9)
	for _ in range(rounds):
		consensus = sum(c * w[:, None] for c, w in zip(cols, ws)) / wsum[:, None]
		for i, (c, w) in enumerate(zip(cols, ws)):
			if w.sum() <= 0:
				continue
			target, _ = field.low(consensus, w, smooth)
			own, share = field.low(c, w, smooth)
			gain = np.clip(target / np.maximum(own, 1e-3), 0.6, 1.7)
			gain = np.where((share > 1e-3)[:, None], gain, 1.0)
			cols[i] = (c * (1 + strength * (field.at_texels(gain) - 1))).astype(c.dtype)
	return cols


def handover_step(grid, cols, ws, sigma=16.0):
	"""Mean Delta E between the two strongest photos' (lightly blurred) colours where they share the skin about
	equally (measured on the grid's cells). None when no two photos meet."""
	if len(cols) < 2:
		return None
	low, sup = zip(*[grid.blur_cells(c, w, sigma) for c, w in zip(cols, ws)])
	share = np.stack([grid.splat(w, np.ones(len(w)))[0] for w in ws], -1)       # each photo's weight per cell
	order = np.argsort(-share, axis=-1)[..., :2]
	w1 = np.take_along_axis(share, order[..., :1], -1)[..., 0]
	w2 = np.take_along_axis(share, order[..., 1:2], -1)[..., 0]
	meet = (w2 > 0.5 * w1) & (w2 > 0.02 * grid.step ** 2)
	if meet.sum() < 20:
		return None
	low = np.stack(low, -2)                                                     # (h, w, V, 3)
	a = np.take_along_axis(low, order[..., :1, None], -2)[..., 0, :][meet]
	b = np.take_along_axis(low, order[..., 1:2, None], -2)[..., 0, :][meet]
	de = np.linalg.norm(rgb_to_lab(np.clip(a, 0, 1)) - rgb_to_lab(np.clip(b, 0, 1)), axis=1)
	return float(de.mean())


# ---------------------------------------------------------------- the head's shape: normals and openness
def vertex_normals(X, tris):
	"""Smooth outward normals per vertex (area weighted). Vertices no triangle uses get (0, 0, 0)."""
	fn = np.cross(X[tris[:, 1]] - X[tris[:, 0]], X[tris[:, 2]] - X[tris[:, 0]])
	vn = np.zeros_like(X, dtype=np.float64)
	for c in range(3):
		np.add.at(vn, tris[:, c], fn)
	return vn / np.maximum(np.linalg.norm(vn, axis=1)[:, None], 1e-12)


def ambient_occlusion(X, tris, n_dirs=64, res=128):
	"""How open each vertex is, 0 (shut in) to 1 (open): the cosine-weighted share of directions from which nothing
	of the head stands in front of it. Done with depth pictures of the head from n_dirs sides, so it needs no ray
	casting library. Returns (V,) with 1 for vertices no triangle uses."""
	used = np.unique(tris)
	vn = vertex_normals(X, tris)
	# points spread over the surface for the depth pictures: corners, edge middles and centres of the triangles
	A, B, C = X[tris[:, 0]], X[tris[:, 1]], X[tris[:, 2]]
	pts = np.concatenate([X[used], (A + B) / 2, (B + C) / 2, (C + A) / 2, (A + B + C) / 3,
	                      (4 * A + B + C) / 6, (A + 4 * B + C) / 6, (A + B + 4 * C) / 6])
	centre = pts.mean(0)
	radius = float(np.linalg.norm(pts - centre, axis=1).max()) * 1.02
	cell = 2 * radius / res
	tol = 2.5 * cell
	k = np.arange(n_dirs) + 0.5
	phi = np.arccos(1 - 2 * k / n_dirs)
	th = np.pi * (1 + 5 ** 0.5) * k
	dirs = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
	acc = np.zeros(len(used))
	tot = np.zeros(len(used))
	Pv = X[used] - centre
	Pp = pts - centre
	for dvec in dirs:
		u = np.cross(dvec, [0.0, 0.0, 1.0] if abs(dvec[2]) < 0.9 else [1.0, 0.0, 0.0])
		u /= np.linalg.norm(u)
		v = np.cross(dvec, u)
		gx = np.clip(((Pp @ u + radius) / cell).astype(int), 0, res - 1)
		gy = np.clip(((Pp @ v + radius) / cell).astype(int), 0, res - 1)
		zb = np.full(res * res, -np.inf)
		np.maximum.at(zb, gy * res + gx, Pp @ dvec)
		vx = np.clip(((Pv @ u + radius) / cell).astype(int), 0, res - 1)
		vy = np.clip(((Pv @ v + radius) / cell).astype(int), 0, res - 1)
		cosv = np.clip(vn[used] @ dvec, 0, 1)
		seen = (Pv @ dvec) >= zb[vy * res + vx] - tol
		acc += cosv * seen
		tot += cosv
	ao = np.ones(len(X))
	ao[used] = acc / np.maximum(tot, 1e-9)
	# one round of smoothing over the mesh: the depth pictures are coarse
	e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
	s = np.zeros(len(X))
	n = np.zeros(len(X))
	np.add.at(s, e[:, 0], ao[e[:, 1]])
	np.add.at(s, e[:, 1], ao[e[:, 0]])
	np.add.at(n, e[:, 0], 1)
	np.add.at(n, e[:, 1], 1)
	ao = np.where(n > 0, 0.5 * ao + 0.5 * s / np.maximum(n, 1), ao)
	top = np.percentile(ao[used], 90)
	return np.clip(ao / max(top, 1e-6), 0.0, 1.0)


# ---------------------------------------------------------------- lighting
def sh9(n):
	"""The nine second-order spherical-harmonic functions of unit normals (N, 3). Returns (N, 9)."""
	x, y, z = n[:, 0], n[:, 1], n[:, 2]
	return np.stack([np.full(len(n), 0.282095), 0.488603 * y, 0.488603 * z, 0.488603 * x, 1.092548 * x * y,
	                 1.092548 * y * z, 0.315392 * (3 * z * z - 1), 1.092548 * x * z, 0.546274 * (x * x - y * y)], 1)


def fit_light(Y, ratio, rounds=4):
	"""Least-squares lighting: ratio (M, 3) = photo colour / skin colour, Y (M, 9). Texels that do not fit (brows,
	lips, shine, a cast shadow) count less each round. Returns the coefficients (9, 3)."""
	M = len(Y)
	wt = np.ones(M)
	ridge = np.diag([0, 1, 1, 1, 4, 4, 4, 4, 4]) * 1e-3 * M
	coef = np.zeros((9, 3))
	for _ in range(rounds):
		A = Y.T @ (Y * wt[:, None]) + ridge
		coef = np.linalg.solve(A, Y.T @ (ratio * wt[:, None]))
		res = np.abs(Y @ coef - ratio).mean(1)
		k = max(1.5 * float(np.median(res)), 0.03)
		wt = np.where(res < k, 1.0, k / np.maximum(res, 1e-9))
	return coef


def remove_lighting(cols, ws, normals, ao=None, strength=0.8, rounds=3, ao_power=0.5, max_fit=60000, seed=5, chroma=0.5):
	"""Divide each photo's lighting out of its colours.
	cols, ws   per photo: colours (N, 3) and weights (N,) on the texels
	normals    (N, 3) unit normals of the fitted head at the texels (the same frame as the cameras)
	ao         (N,) openness 0..1, or None
	strength   0 keeps the photos as they are, 1 removes all of the estimated lighting
	chroma     how much of the light's COLOUR is taken out (its brightness always is): a shadow's blue cast is real,
	           but a fit that is a little off must not tint the skin
	Returns (colours per photo, list of what was found per photo, what each photo's colours were divided by (N, 3))."""
	V = len(cols)
	Y = sh9(normals).astype(np.float32)
	occ = np.ones(len(normals), np.float32) if ao is None else np.clip(ao, 0.3, 1.0).astype(np.float32) ** ao_power
	rng = np.random.default_rng(seed)
	picks = []
	for w in ws:
		ok = np.where(w > 0.2 * max(float(w.max()), 1e-9))[0]
		picks.append(rng.choice(ok, max_fit, replace=False) if len(ok) > max_fit else ok)
	wsum = np.maximum(sum(ws), 1e-9)
	seen = wsum > 1e-6
	mean = sum(c * w[:, None] for c, w in zip(cols, ws)) / wsum[:, None]
	flat = np.median(mean[seen], axis=0) if seen.any() else np.full(3, 0.6)
	albedo = None
	shade = [np.ones((len(normals), 3), np.float32) for _ in range(V)]
	coefs = [None] * V
	for r in range(rounds if V > 1 else 1):
		for i in range(V):
			p = picks[i]
			if len(p) < 500:
				continue
			a = flat[None, :] if albedo is None else np.maximum(albedo[p], 0.02)
			ratio = cols[i][p] / occ[p, None] / a
			coefs[i] = fit_light(Y[p].astype(np.float64), ratio.astype(np.float64))
			shade[i] = np.clip(Y @ coefs[i].astype(np.float32), 0.15, 4.0) * occ[:, None]
		albedo = sum(c / s * w[:, None] for c, s, w in zip(cols, shade, ws)) / wsum[:, None]
		albedo = np.where(seen[:, None], albedo, flat[None, :])
	# one level for all photos: skin in good light keeps its brightness, shaded skin is lifted to it
	pooled = np.concatenate([(shade[i][picks[i]] / occ[picks[i], None]) @ LUMA.astype(np.float32) for i in range(V) if coefs[i] is not None] or [np.ones(1)])
	level = max(float(np.percentile(pooled, 75)), 1e-3)
	out, info, shading = [], [], []
	for i in range(V):
		s = np.clip(shade[i] / level, 0.2, 5.0)
		lum = np.maximum(s @ LUMA.astype(np.float32), 1e-3)[:, None]
		s = (lum * (s / lum) ** chroma) ** strength        # the light's brightness in full, its colour only in part
		out.append((cols[i] / s).astype(np.float32))
		shading.append(s.astype(np.float32))
		if coefs[i] is None:
			info.append(None)
			continue
		cl = coefs[i] @ LUMA
		d = np.array([cl[3], cl[1], cl[2]])        # x, y, z
		amb = max(abs(cl[0]) * 0.282095, 1e-6)
		info.append({"direction": [round(float(x), 3) for x in d / max(np.linalg.norm(d), 1e-9)],
		             "strength": round(float(np.linalg.norm(d) * 0.488603 / amb), 3),
		             "coefficients": [[round(float(x), 4) for x in row] for row in coefs[i]]})
	# the skin may come out lighter, but its overall hue stays the photos' own: a lighting fit that is off (a hood's
	# shadow taken for a lamp) must not turn the skin pink
	m_in = sum((c * w[:, None]).sum(0) for c, w in zip(cols, ws)).astype(np.float64)
	m_out = sum((c * w[:, None]).sum(0) for c, w in zip(out, ws)).astype(np.float64)
	if m_in.min() > 0 and m_out.min() > 0:
		r = m_in / m_out
		k = (r / ((LUMA * m_out * r).sum() / (LUMA * m_out).sum())).astype(np.float32)
		out = [c * k for c in out]
		shading = [s_ / k for s_ in shading]
	return out, info, shading


def damp_highlights(cols, ws, slack=0.07, scale=0.08):
	"""Weights with shine taken down: where one photo is much brighter at a texel than the photos' darker common
	colour there (shine only ever adds light), it counts less. Returns (weights per photo, how much weight was
	taken off per texel 0..1)."""
	if len(cols) < 2:
		return ws, np.zeros(len(ws[0]), np.float32)
	wsum = np.maximum(sum(ws), 1e-9)
	lums = [c @ LUMA.astype(c.dtype) for c in cols]
	# the common colour, leaning to the darker photos: each photo counts by its weight over its brightness
	dark = [w / np.maximum(l, 0.05) for l, w in zip(lums, ws)]
	ref = sum(l * d for l, d in zip(lums, dark)) / np.maximum(sum(dark), 1e-9)
	out = []
	for l, w in zip(lums, ws):
		over = np.maximum(l - ref - slack, 0) / scale
		out.append((w / (1 + over * over)).astype(w.dtype))
	lost = 1 - sum(out) / wsum
	return out, np.clip(lost, 0, 1).astype(np.float32)


def lit_level(cols, ws, protect=None):
	"""The brightness of well-lit skin in the photos (after the lighting was taken out): the 60th percentile of the
	brightness of the skin the photos see well, away from the features. None when there is too little."""
	pool = []
	for c, w in zip(cols, ws):
		ok = w > 0.3 * max(float(w.max()), 1e-9)
		if protect is not None:
			ok &= ~protect
		if ok.any():
			pool.append(c[ok] @ LUMA.astype(c.dtype))
	pool = np.concatenate(pool) if pool else np.zeros(0)
	return float(np.percentile(pool, 60)) if len(pool) > 500 else None


def damp_shadows(grid, field, cols, ws, protect=None, strength=1.0, start=0.84, full=0.66, sigma=3.0, grey_start=0.8, grey_full=0.6,
                 crisp=(0.35, 0.65)):
	"""Weights with cast shadows taken down. The lighting removal only knows a distant light on the head's own
	shape; a shadow thrown by a hood, the chin or the nose stays, as skin much darker than the rest. So: the
	brightness of well-lit skin is measured (lit_level, and broadly over the mesh from the brightest photo at
	each place, held near that level); where a photo's skin, lightly blurred, is below `start` times it the photo
	starts to count less there, and below `full` times it not at all. The same for skin that is much greyer than
	well-lit skin and no lighter (beard shadow, a grey background at the head's outline): from `grey_start` times
	the skin's colourfulness down to `grey_full`. Then another photo, the mirror side or the fill takes over. protect (N,) bool: texels that are dark by nature (brows, eyes, lips, nostrils), left alone. As floats 0..1 it
	fades: a hard edge there showed as a sharp pale patch beside the nose, where one texel kept a photo and the next
	did not.
	crisp: the decision is made sharp. Skin that is only somewhat darker or greyer (stubble, beard shadow) would
	otherwise lose PART of its weight, and where no other photo sees it the photo then shows through the fill half
	transparent: a smudge. Below crisp[0] of the way to "not at all" a texel keeps its full weight (the stubble
	stays, sharp, as the photo shows it), above crisp[1] it loses all of it; None keeps the soft ramp.
	Returns (weights per photo, how much weight was taken off per texel 0..1)."""
	N = len(ws[0])
	if strength <= 0:
		return ws, np.zeros(N, np.float32)
	hold = None
	if protect is not None and protect.dtype != bool:        # 0..1: how much each texel is left alone
		hold, protect = protect, protect > 0.5
	level = lit_level(cols, ws, protect)
	if level is None:
		return ws, np.zeros(N, np.float32)
	lums = [(c @ LUMA.astype(c.dtype)).astype(np.float32) for c in cols]
	top = np.zeros(N, np.float32)
	for l, w in zip(lums, ws):
		top = np.maximum(top, np.where(w > 0.05, l, 0))
	known = (top > 0) if protect is None else (top > 0) & ~protect
	ref = np.full(N, level, np.float32)
	if known.sum() > 100:
		broad, _ = field.low(top[:, None], known.astype(np.float64), smooth=4.0)
		ref = np.clip(field.at_texels(broad[:, 0]), 0.9 * level, 1.05 * level)
	wsum = np.maximum(sum(ws), 1e-9)
	# how coloured well-lit skin is: beard shadow and a grey background at the head's outline are much greyer
	sats = [((c.max(1) - c.min(1)) / np.maximum(c.max(1), 0.05)).astype(np.float32) for c in cols]
	ok = [(w > 0.3 * max(float(w.max()), 1e-9)) & (l > 0.9 * level) for l, w in zip(lums, ws)]
	pool = np.concatenate([s[m] for s, m in zip(sats, ok)])
	sat_level = float(np.median(pool)) if len(pool) > 500 else None
	out = []
	for l, w, sat in zip(lums, ws, sats):
		if w.sum() <= 0:
			out.append(w)
			continue
		seen = (w > 0).astype(np.float32)
		lb, _ = grid.blur(l, seen, sigma)
		dark = np.clip((start - np.minimum(lb, l + 0.04) / ref) / (start - full), 0, 1)      # a pore or a mole is not a shadow
		if sat_level is not None and sat_level > 0.08:
			sb, _ = grid.blur(sat, seen, 2 * sigma)
			grey = np.clip((grey_start - sb / sat_level) / (grey_start - grey_full), 0, 1)
			grey = grey * np.clip((1.0 - lb / ref) / 0.06, 0, 1)        # only where it is no lighter than the skin: shine is pale too
			dark = np.maximum(dark, grey)
		if crisp:
			dark = np.clip((dark - crisp[0]) / max(crisp[1] - crisp[0], 1e-6), 0, 1)
		dark = dark * dark * (3 - 2 * dark) * strength
		if hold is not None:
			dark = dark * (1 - hold)
		elif protect is not None:
			dark = np.where(protect, 0, dark)
		out.append((w * (1 - dark) ** 2).astype(w.dtype))
	lost = 1 - sum(out) / wsum
	return out, np.clip(lost, 0, 1).astype(np.float32)


def light_sphere(coef, size=64):
	"""A small picture (size, size, 3) uint8 of a ball lit by the fitted lighting, for a preview."""
	yy, xx = np.mgrid[:size, :size]
	x = (xx + 0.5) / size * 2 - 1
	z = 1 - (yy + 0.5) / size * 2
	r2 = x * x + z * z
	y = -np.sqrt(np.clip(1 - r2, 0, 1))        # the ball is seen from the front (the head faces -Y)
	n = np.stack([x, y, z], -1).reshape(-1, 3)
	s = sh9(n) @ np.asarray(coef)
	s = s / max(float(np.percentile(s, 98)), 1e-6)
	img = np.clip(s, 0, 1).reshape(size, size, 3)
	img[r2 > 1] = 0.2
	return (img * 255).astype(np.uint8)


# ---------------------------------------------------------------- the photos' own skin colour
def photo_tone(cols, ws):
	"""The skin colour (3,) as the photos themselves show it: the weighted mean colour of the skin each photo sees
	well, all photos together. None when no photo sees any."""
	num, den = np.zeros(3), 0.0
	for c, w in zip(cols, ws):
		top = float(w.max()) if len(w) else 0.0
		if top <= 0:
			continue
		ok = w > 0.3 * top
		num += (c[ok].astype(np.float64) * w[ok][:, None]).sum(0)
		den += float(w[ok].sum())
	return num / den if den > 0 else None


def tone_gain(col, cover, target, limit=(0.8, 1.25)):
	"""The gain per channel that gives the joined skin colours col (N, 3), where cover (N,) says the photos cover
	the skin, the hue of `target` (photo_tone) at their own brightness. Returns {"gain": (3,), "dE": the colour
	difference it takes away (CIE76, at equal brightness), "target": the target colour at that brightness}, or
	None when there is nothing to compare."""
	if target is None:
		return None
	seen = cover > 0.5
	if seen.sum() < 100:
		return None
	mean = col[seen].astype(np.float64).mean(0)
	target = np.asarray(target, np.float64)
	if mean.min() <= 1e-4 or target.min() <= 1e-4:
		return None
	want = target * float(mean @ LUMA) / float(target @ LUMA)        # the photos' hue at the texture's brightness
	gain = np.clip(want / mean, limit[0], limit[1])
	de = float(np.linalg.norm(rgb_to_lab(np.clip(mean, 0, 1)[None]) - rgb_to_lab(np.clip(want, 0, 1)[None])))
	return {"gain": gain, "dE": de, "target": want}


# ---------------------------------------------------------------- what lighting is left
def asymmetry(field, col, cover, vmirror, vok, smooth=6.0):
	"""Mean difference in broad brightness (0..1) between the skin and its mirror image, over the vertices both
	of whose sides the photos cover. None when there are too few."""
	low, share = field.low(col, cover, smooth)
	lum = low @ LUMA
	both = vok & (share > 0.5) & (share[vmirror] > 0.5)
	if both.sum() < 20:
		return None
	return float(np.abs(lum[both] - lum[vmirror][both]).mean())


def even_sides(field, col, cover, vmirror=None, vok=None, strength=0.7, flatten=0.5, smooth=6.0):
	"""Even out the broad light and shade of the joined skin colours col (N, 3) with cover (N,): the two halves
	are brought to their common broad brightness, and the broad colour is pulled towards the skin's middle colour
	by `flatten` (a shadowed jaw, a grey patch of beard shadow). vmirror, vok: texture_fill.vertex_mirror, or None
	to skip the left/right evening. Worked out on the mesh (field: texture_fill.MeshField)."""
	if strength <= 0:
		return col
	low, share = field.low(np.maximum(col, 1e-4), cover, smooth)
	low = np.maximum(low, 1e-3)
	lum = low @ LUMA
	target = lum.copy()
	if vmirror is not None:
		both = vok & (share > 0.05) & (share[vmirror] > 0.05)
		target[both] = np.sqrt(lum[both] * lum[vmirror][both])
	gain = (target / lum)[:, None] * np.ones(3)
	known = share > 0.5
	if known.any() and flatten > 0:
		level = np.median(low[known], axis=0)
		gain = gain * (level[None, :] / (low * (target / lum)[:, None])) ** flatten
	gain = np.clip(gain ** strength, 0.6, 1.8)
	gain = np.where((share > 1e-3)[:, None], gain, 1.0)
	return col * field.at_texels(gain)
