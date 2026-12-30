# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Grown styles that hair_grow's combed cards cannot make (P7-07): a round afro, twists, locs, braids, cornrows,
ringlets and tied knots. Plain Python and numpy, no bpy.

They are rules of type "grow" with a "shape", so everything that takes grown rules (hair_make, `cli.py hair --params`,
tools/build_hair_originals.py) takes these too. The result has the form of hair_grow.generate: an under-layer on the
scalp first, then the pieces ("cards"), one mesh, one material.

    shape       "afro"      a puffed shell (that is the under-layer) with a fuzz of short curls on it
                "twists", "locs", "braids"   tubes that start on the scalp and hang under their own weight
                "cornrows"  tubes that lie on the scalp from the hairline to the nape, with short tails
                "ringlets"  ribbons wound into curls
                "knot"      hair drawn to one point and coiled there (top knot, low bun)

Rules, besides the hairline rules of hair_scalp.scalp_fields (hairline_raise, recession, soft_mm, sideburn):
    under_mm, under_density     the under-layer's hair
    count, spacing_mm           how many pieces at most, and how far apart their roots are at least
    length_mm, radius_mm        a piece's length, and a tube's radius at the root
    sides, segments             a tube's sides, quads along a piece
    lift                        0..1, how steeply a piece leaves the scalp
    gravity, comb               how hard a piece is pulled down, and along the combing (back and away from the face)
    curl_mm, turns, card_mm     ringlets
    height_mm                   afro: how far the top stands off the head
    at                          knot: [azimuth in degrees from the front, height as a share of the face height]
    rows, tail_mm               cornrows
"""
import numpy as np

try:
	from . import hair_grow as G
	from . import hair_scalp as S
except ImportError:      # run as a plain module (cli.py, tools)
	import hair_grow as G
	import hair_scalp as S

SHAPES = ("afro", "twists", "locs", "braids", "cornrows", "ringlets", "knot")
FACE_X = 0.076           # hanging hair keeps this far from the middle of the face
# A piece is pushed out of the head only when the skin is this near: further off, a point "under" the nearest
# triangle is beside an ear or a shoulder, not inside the head, and pushing it would fling the piece out
PUSH_REACH = 0.012
HANG_X = 0.089           # heavy hair falls close by the head: no piece swings out further than this
HANG_BACK = 0.122        # nor further behind the middle of the skull than this


# ---------------------------------------------------------------- roots and pieces' centre lines
def _scalp_samples(head, ctx, lm, p, rng, m=24000):
	"""Random points (and normals) of the hair-bearing scalp."""
	co, tris, nrm = ctx["co"], ctx["tris"], ctx["nrm"]
	cent = co[tris].mean(1)
	tid = np.flatnonzero(head["_common"] & (cent[:, 2] > lm["chin"] + 0.25 * lm["F"]))
	w = ctx["area"][tid] / ctx["area"][tid].sum()
	pick = tid[rng.choice(len(tid), m, p=w)]
	r1, r2 = rng.random_sample(m), rng.random_sample(m)
	s1 = np.sqrt(r1)
	bary = np.stack([1 - s1, s1 * (1 - r2), s1 * r2], 1)
	T = tris[pick]
	P = (bary[:, :, None] * co[T]).sum(1)
	N = G._unit((bary[:, :, None] * nrm[T]).sum(1))
	rules = dict(S.HAIRLINE_ONLY, seed=p.get("seed", 0))
	for k in ("hairline_raise", "recession", "sideburn"):
		rules[k] = p.get(k, 0.0)
	pres, _ = S.scalp_fields(P, lm, rules)
	return P[pres > 0.8], N[pres > 0.8]


def _spread(P, N, count, spacing, rng):
	"""Roots no nearer each other than spacing (m), at most count of them."""
	got = np.zeros((0, 3))
	chosen = []
	for i in rng.permutation(len(P)):
		if len(got) and ((got - P[i]) ** 2).sum(1).min() < spacing * spacing:
			continue
		chosen.append(i)
		got = np.vstack([got, P[i]])
		if len(chosen) >= count:
			break
	return P[chosen], N[chosen]


def _keep_off_face(P, lm, p):
	"""Move points that would hang over the face out to its sides."""
	h = (P[:, 2] - lm["chin"]) / lm["F"]
	face = (h < float(p.get("face_h", 0.80))) & (h > -0.45) & (P[:, 1] < lm["cy"] - 0.035) & (np.abs(P[:, 0]) < FACE_X)
	if face.any():
		side = np.where(P[face, 0] >= 0, 1.0, -1.0)
		P[face, 0] += (side * FACE_X - P[face, 0]) * 0.7
		P[face, 1] += 0.004
	return P


def _walk(roots, normals, lengths, ctx, lm, p, rng, K, sub=3, target=None):
	"""Centre lines (n, K+1, 3): each leaves the scalp, then is pulled down and combed, and never goes into the head.
	With target (a point) they are drawn over the scalp to it instead."""
	n = len(roots)
	lift = float(p.get("lift", 0.4))
	gravity = float(p.get("gravity", 0.5))
	comb = float(p.get("comb", 0.5))
	messy = float(p.get("messy", 0.15))
	r = float(p.get("radius_mm", 3.0)) / 1000.0
	base = 0.002 + 0.8 * r
	layer = rng.uniform(0.0, float(p.get("layer_mm", 6.0)) / 1000.0, n)
	own = G._unit(rng.normal(size=(n, 3)))
	side = np.where(roots[:, 0] >= float(p.get("part", 0.0)) * 0.05, 1.0, -1.0)
	# front pieces are combed aside to clear the face; those further back go straight back and down (sideways they
	# catch on the ears and fly out)
	aside = np.clip((lm["cy"] + 0.02 - roots[:, 1]) / 0.07, 0.08, 1.0) if gravity > 0.5 and target is None else np.ones(n)
	way = np.stack([side * (0.6 + 0.2 * own[:, 0]) * aside, 0.8 * np.ones(n), np.zeros(n)], 1)
	way = G._unit(way - (way * normals).sum(1, keepdims=True) * normals + own * messy)
	up = np.clip(normals[:, 2], 0.15, 1.0) if gravity > 0.5 and target is None else np.ones(n)     # heavy hair does
	d = G._unit(normals * (lift * up)[:, None] + way * (1.0 - lift * up)[:, None])                # not stick out sideways
	P = roots + normals * base
	pts = np.zeros((n, K + 1, 3))
	pts[:, 0] = P
	steps = K * sub
	Nc = normals.copy()
	clear = np.zeros(n, bool)          # the piece has left the head: only its weight moves it
	for k in range(1, steps + 1):
		s = k / steps
		if target is None:
			pull = way - (way * Nc).sum(1, keepdims=True) * Nc * (1.0 - s)
			pull = np.where(clear[:, None], 0.0, pull)
			d = G._unit(d + (np.array([0.0, 0.0, -1.0]) * gravity + pull * comb * (1.0 - s) + own * messy * 0.3) * (6.0 / steps))
			d[clear, :2] *= 1.0 - min(2.0 * gravity / steps * 3.0, 0.5)
			d = G._unit(d)
			P = P + d * (lengths / steps)[:, None]
		else:
			to = target - P
			dist = np.linalg.norm(to, axis=1)
			t = G._unit(to - (to * Nc).sum(1, keepdims=True) * Nc)
			d = G._unit(t + to / np.maximum(dist, 1e-6)[:, None] * 0.35)
			P = P + d * np.minimum(lengths / steps, dist * 0.5)[:, None]
		P = _keep_off_face(P, lm, p)
		if gravity > 0.5 and target is None:
			P[:, 0] = np.clip(P[:, 0], -HANG_X, HANG_X)
			P[:, 1] = np.minimum(P[:, 1], lm["cy"] + HANG_BACK)
		hmin = base + layer * min(1.0, 2.0 * s)
		foot, skin_n = G._on_skin(P, ctx)
		h = ((P - foot) * skin_n).sum(1)
		near = ((P - foot) ** 2).sum(1) < np.maximum(PUSH_REACH, hmin + 0.004) ** 2
		push = np.where(near, np.minimum(np.maximum(hmin - h, 0.0), 0.012), 0.0)
		P = P + skin_n * push[:, None]
		if target is not None:
			P = P - skin_n * np.where(near, np.maximum(h - hmin - 0.004, 0.0), 0.0)[:, None]
		# a piece pressed on the head slides along it
		clear = (s > 0.3) & (gravity > 0.5) & (((P - foot) ** 2).sum(1) > 0.015 ** 2)
		if gravity > 0.5 and target is None and s > 0.12:        # heavy hair lies along the head, it does not fly off
			away = np.maximum((d * skin_n).sum(1), 0.0) * near * (~clear)
			d = G._unit(d - skin_n * (0.8 * away)[:, None])
		into = np.minimum((d * skin_n).sum(1), 0.0) * (push > 0)
		d = G._unit(d - skin_n * into[:, None])
		if gravity > 0.5 and target is None:            # an ear's top must not throw a hanging piece out sideways
			flat = (s > 0.25) & (push > 0) & (P[:, 2] < lm["chin"] + 0.62 * lm["F"])
			d[flat, 0] *= 0.4
			d = G._unit(d)
		Nc = skin_n
		if k % sub == 0:
			pts[:, k // sub] = P
	return pts


def _cornrows(ctx, lm, p, rng):
	"""Rows that lie on the scalp from the front hairline over the top to the nape, then hang as short tails."""
	rows = int(p.get("rows", 9))
	K = int(p.get("segments", 14))
	r = float(p.get("radius_mm", 5.0)) / 1000.0
	co, tris = ctx["co"], ctx["tris"]
	T = tris[co[tris].mean(1)[:, 2] > lm["chin"] + 0.2 * lm["F"]]
	a, e1, e2 = co[T[:, 0]], co[T[:, 1]] - co[T[:, 0]], co[T[:, 2]] - co[T[:, 0]]
	centre = np.array([0.0, lm["cy"], lm["chin"] + 0.56 * lm["F"]])

	def surface(dirs):
		out = np.full((len(dirs), 3), np.nan)
		for i, d in enumerate(dirs):
			pv = np.cross(d, e2)
			det = (e1 * pv).sum(1)
			det = np.where(np.abs(det) < 1e-12, 1e-12, det)
			tv = centre - a
			u = (tv * pv).sum(1) / det
			qv = np.cross(tv, e1)
			v = (qv @ d) / det
			t = (e2 * qv).sum(1) / det
			hit = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (t > 0)
			if hit.any():
				out[i] = centre + d * t[hit].max()
		return out

	rules = dict(S.HAIRLINE_ONLY, seed=p.get("seed", 0))
	lines, tails = [], []
	spread = float(p.get("spread_deg", 66.0))
	for k in range(rows):
		lam = np.radians(-spread + 2.0 * spread * k / max(rows - 1, 1))
		th = np.radians(np.linspace(0.0, 215.0, 130))          # 0 = straight ahead, 90 = up, 180 = straight back
		dirs = np.stack([np.sin(lam) * np.ones_like(th), -np.cos(lam) * np.cos(th), np.cos(lam) * np.sin(th)], 1)
		P = surface(dirs)
		ok = np.isfinite(P).all(1)
		pres = np.zeros(len(th))
		pres[ok], _ = S.scalp_fields(P[ok], lm, rules)
		on = np.flatnonzero(pres > 0.6)
		if len(on) < 8:
			continue
		line = G.resample(P[on[0]:on[-1] + 1][ok[on[0]:on[-1] + 1]], K + 1)
		lines.append(line)
	lines = np.array(lines)
	n = len(lines)
	foot, nn = G._on_skin(lines.reshape(-1, 3), ctx)
	nn = nn.reshape(n, K + 1, 3)
	height = np.full(K + 1, 0.0014 + 0.55 * r)
	height[0] = 0.0012
	lines = foot.reshape(n, K + 1, 3) + nn * height[None, :, None]
	tail = float(p.get("tail_mm", 45.0)) / 1000.0
	TK = 4
	for i in range(n):
		start = lines[i, -1]
		d = lines[i, -1] - lines[i, -2]
		d = d / max(np.linalg.norm(d), 1e-9)
		out = [start]
		P = start.copy()
		for k in range(TK):
			d = d + np.array([0.0, 0.25, -0.7])
			d = d / np.linalg.norm(d)
			P = P + d * tail / TK * rng.uniform(0.85, 1.15)
			f, sn = G._on_skin(P[None], ctx)
			h = float((P - f[0]) @ sn[0])
			if np.linalg.norm(P - f[0]) < ctx["reach"] and h < 0.008:
				P = P + sn[0] * (0.008 - h)
			out.append(P.copy())
		tails.append(out[1:])
	full = np.concatenate([lines, np.array(tails)], axis=1)
	nout = G._on_skin(full.reshape(-1, 3), ctx)[1].reshape(n, K + TK + 1, 3)
	return full, nout


def _facing(pts, nout, lm):
	"""The way each piece's flat side faces: the skin's normal on the head, straight out from the head's upright axis
	where it hangs below the crown (so a strip does not turn edge-on)."""
	radial = G._unit(np.stack([pts[..., 0], pts[..., 1] - lm["cy"], np.zeros(pts.shape[:-1])], -1))
	w = S._ramp(pts[..., 2], lm["chin"] + 0.85 * lm["F"], lm["chin"] + 0.45 * lm["F"])[..., None]
	return G._unit(nout * (1.0 - w) + radial * w)


# ---------------------------------------------------------------- tubes
def _tubes(pts, nout, radius, p, rng, rects, size, rect_kind):
	"""A closed-ended tube along each centre line. radius (K+1) is the radius at each point. Returns co, loop_total,
	loops, uv, hair_t, ring (for each vertex the number of its ring: piece * (K+1) + point)."""
	n, K1, _ = pts.shape
	K = K1 - 1
	sides = max(int(p.get("sides", 3)), 2)
	t = G._tangents(pts)
	w = G._unit(G._side_vectors(nout, t))
	u = G._unit(np.cross(t, w))
	twist = np.radians(float(p.get("twist", 0.0)))
	flat = float(p.get("flat", 1.0))
	phase = rng.uniform(0, 2 * np.pi, n)
	if sides == 2:
		phase = np.zeros(n)          # a flat strip lies across the head (a twist turns it as it goes down)
	ang = (2 * np.pi * np.arange(sides) / sides)[None, None, :] + (phase[:, None] + twist * np.arange(K1)[None, :])[..., None]
	rr = radius[None, :] * rng.uniform(0.88, 1.14, n)[:, None]
	V = pts[:, :, None, :] + rr[..., None, None] * (np.cos(ang)[..., None] * w[:, :, None, :]
	                                                + flat * np.sin(ang)[..., None] * u[:, :, None, :])
	V = V.reshape(-1, 3)
	x0, y0, x1, y1 = rects[rect_kind]
	u0, u1 = (x0 + 1.5) / size, (x1 - 1.5) / size
	vr, vt = 1.0 - (y1 - 1.5) / size, 1.0 - (y0 + 1.5) / size
	lt, loops, uv = [], [], []
	for c in range(n):
		for i in range(K):
			a, b = (c * K1 + i) * sides, (c * K1 + i + 1) * sides
			v0, v1 = vr + (vt - vr) * i / K, vr + (vt - vr) * (i + 1) / K
			for j in range(sides if sides > 2 else 1):       # two sides: one flat strip
				k = (j + 1) % sides
				lt.append(4)
				loops += [a + j, a + k, b + k, b + j]
				s0, s1 = (u0 + (u1 - u0) * j / sides, u0 + (u1 - u0) * (j + 1) / sides) if sides > 2 else (u0, u1)
				uv += [(s0, v0), (s1, v0), (s1, v1), (s0, v1)]
		if sides <= 2:
			continue
		lt.append(sides)
		loops += [(c * K1 + K) * sides + j for j in range(sides)]
		uv += [(u0 + (u1 - u0) * (0.5 + 0.4 * np.cos(2 * np.pi * j / sides)),
		        vt - (vt - vr) * 0.03 * (1 + np.sin(2 * np.pi * j / sides))) for j in range(sides)]
	hair_t = np.repeat(np.tile(np.linspace(0.0, 1.0, K1), n), sides)
	ring = np.repeat(np.arange(n * K1), sides)
	return {"co": V, "loop_total": np.array(lt, np.int32), "loops": np.array(loops, np.int64), "uv": np.array(uv, np.float64),
	        "hair_t": hair_t, "ring": ring}


def _merge(a, b):
	if a is None:
		return b
	nv = len(a["co"])
	out = {k: np.concatenate([a[k], b[k]]) for k in ("co", "loop_total", "uv", "hair_t")}
	out["loops"] = np.concatenate([a["loops"], b["loops"] + nv])
	out["rings"] = a["rings"] + b["rings"]
	out["ring"] = np.concatenate([a["ring"], b["ring"] + sum(g.shape[0] * g.shape[1] for g in a["rings"])])
	return out


def _anchors(pts, head, ctx, margin):
	"""The triangle each ring of each piece (n, K+1, 3) is bound to. On the head it is the one under the ring. A ring that
	hangs free takes a near triangle whose plane it is clearly above: fitting holds every vertex at least the clearance
	over its own triangle's plane, so a ring "under" its triangle would be dragged up to it."""
	Q = pts.reshape(-1, 3)
	ti, w = G._closest_skin(Q, head, ctx)
	foot = (w[:, :, None] * ctx["co"][ctx["tris"][ti]]).sum(1)
	far = np.flatnonzero(np.linalg.norm(Q - foot, axis=1) > 0.012)
	if len(far):
		ids = np.flatnonzero(head["_common"])
		T = ctx["co"][ctx["tris"][ids]]
		cent = T.mean(1)
		nn = G._unit(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]))
		level = (cent * nn).sum(1)
		for i in range(0, len(far), 200):
			F = Q[far[i:i + 200]]
			dist = np.sqrt(((F[:, None, :] - cent[None]) ** 2).sum(2))
			height = F @ nn.T - level[None]
			best = (dist + 20.0 * np.maximum(margin - height, 0.0)).argmin(1)
			ti[far[i:i + 200]], w[far[i:i + 200]] = ids[best], 1.0 / 3.0
	return ti, w


def _warp(P, male, female, common):
	"""Points carried from around the male head to around the female head by a smooth field: the weighted mean move of
	the head vertices both have."""
	a = male["co"].astype(float)
	mhf = np.full(19158, -1, np.int64)
	mhf[female["mh"].astype(np.int64)] = np.arange(len(female["mh"]))
	mm = male["mh"].astype(np.int64)
	sel = np.flatnonzero((mhf[mm] >= 0) & common)
	sel = sel[::3]
	A, D = a[sel], female["co"].astype(float)[mhf[mm[sel]]] - a[sel]
	out = P.copy()
	for i in range(0, len(P), 500):
		d2 = ((P[i:i + 500, None, :] - A[None, :, :]) ** 2).sum(2)
		near = d2.min(1, keepdims=True)
		wg = np.exp(-(d2 - near) / (2.0 * 0.022 ** 2))
		out[i:i + 500] += (wg @ D) / wg.sum(1, keepdims=True)
	return out


def _push_out(P, head, ctx, gap=0.004, reach=0.015):
	"""The last word on hair inside the skin: points that are under the nearest triangle of the whole head (the neck
	and shoulder skin too, which the pushes above do not look at) are put `gap` metres out along its normal."""
	co, tris = ctx["co"], ctx["tris"]
	P = P.copy()
	per = [t[:8] for t in head["_inc"]]
	used = np.array([i for i, t in enumerate(per) if len(t)], np.int64)
	V = co[used]
	for _ in range(3):
		moved = False
		for a in range(0, len(P), 400):
			Q = P[a:a + 400]
			d2 = (Q * Q).sum(1)[:, None] - 2.0 * Q @ V.T + (V * V).sum(1)[None, :]
			nv = used[np.argpartition(d2, 10, axis=1)[:, :10]]
			cand = np.array([(lambda c: (c * 80)[:80])([t for v in row for t in per[int(v)]]) for row in nv], np.int64)
			bary, dist = G._closest_on_tris(Q, cand, co, tris)
			rows, best = np.arange(len(Q)), dist.argmin(1)
			T = tris[cand[rows, best]]
			w = bary[rows, best]
			foot = (w[:, :, None] * co[T]).sum(1)
			n = G._unit((w[:, :, None] * ctx["nrm"][T]).sum(1))
			bad = (((Q - foot) * n).sum(1) < 0.0008) & (dist[rows, best] < reach)
			if bad.any():
				Q[bad] = foot[bad] + n[bad] * gap
				moved = True
		if not moved:
			break
	return P


def _bind_rings(made, male, female, margin, hmin=0.0016):
	"""Hold the vertices off the male head and bind them to it; carry them to the female head smoothly and bind them to
	that one too. made["rings"] lists the pieces' centre lines in groups (n, K+1, 3), in the order of made["ring"].
	Returns (male binding with positions, female binding)."""
	out = []
	P = None
	for head in (male, female):
		lm = S.landmarks(head["co"])
		ctx = G._guide_context(head, lm)
		close = dict(ctx, reach=PUSH_REACH)
		if head is male:
			P = _push_out(G._hold_out(made["co"], close, np.full(len(made["co"]), hmin), passes=2), head, ctx)
			Q, groups = P, made["rings"]
		else:
			used = np.flatnonzero(male["_common"][:])
			common = np.zeros(len(male["co"]), bool)
			common[male["tris"].astype(np.int64)[used]] = True
			Q = _push_out(G._hold_out(_warp(P, male, female, common), close, np.full(len(P), hmin), passes=1), head, ctx)
			groups = [_warp(g.reshape(-1, 3), male, female, common).reshape(g.shape) for g in made["rings"]]
		got = [_anchors(g, head, ctx, margin) for g in groups]
		ti, w = np.concatenate([t for t, _ in got]), np.concatenate([x for _, x in got])
		# reach 1e-9: move nothing here. The vertices are held off the skin already, and a hanging ring lies "under" the
		# plane of the triangle it is anchored to
		out.append(G._frame_offsets(Q, ti[made["ring"]], w[made["ring"]], head, ctx, reach=1e-9))
	return out[0], out[1][:3]


# ---------------------------------------------------------------- pictures
def _paint_tubes(diffuse, strand, rects, colour, rng):
	"""Four opaque pictures wrapped round the tubes: plait, two-strand twist, loc, curl grain (rects 0 to 3)."""
	colour = np.asarray(colour, float)
	for k in range(4):
		x0, y0, x1, y1 = rects[k]
		w, h = x1 - x0, y1 - y0
		u, v = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
		noise = rng.random_sample((h, w))
		if k == 0:          # plait: chevrons down the braid
			f = (v * 16.0 + np.abs(((u * 3.0) % 1.0) - 0.5) * 1.6) % 1.0
			lum = 0.42 + 0.58 * np.sin(np.pi * f) ** 0.7
		elif k == 1:        # twist: two ropes wound round
			f = (v * 11.0 + u * 2.0) % 1.0
			lum = 0.40 + 0.60 * np.sin(np.pi * f) ** 0.6
		elif k == 2:        # loc: matted, with faint rings
			coarse = rng.random_sample((h // 6 + 2, w // 6 + 2))
			c = coarse[(np.arange(h) // 6)[:, None], (np.arange(w) // 6)[None, :]]
			lum = 0.55 + 0.35 * c + 0.10 * np.sin(2 * np.pi * v * 26.0)
		else:
			lum = 0.6 + 0.4 * noise
		lum = np.clip(lum * (0.85 + 0.3 * noise), 0.0, 1.0)
		rgb = np.clip(colour[None, None, :] * (lum[..., None] / 0.8), 0.0, 1.0)
		diffuse[y0:y1, x0:x1, :3] = np.round(rgb * 255)
		diffuse[y0:y1, x0:x1, 3] = 255
		strand[y0:y1, x0:x1, 0] = np.round(lum * 255)
		strand[y0:y1, x0:x1, 1] = 255


# ---------------------------------------------------------------- the under-layer
def _under(style_id, p, heads):
	q = {k: p[k] for k in ("seed", "colour", "hairline_raise", "recession", "sideburn", "grain_mm") if k in p}
	mm = float(p.get("under_mm", 2.0))
	q.update(type="scalp", top_mm=mm, side_mm=mm, soft_mm=float(p.get("soft_mm", 5.0)), density=float(p.get("under_density", 1.0)))
	return S.generate(style_id, q, heads)


def _head_vertex(base, male):
	"""The head vertex under each vertex of a scalp shell (its binding holds one corner with weight 1)."""
	b = base["bind"]
	mhv = b["tri"][np.arange(len(b["tri"])), b["bary"].argmax(1)]
	inv = np.full(19158, -1, np.int64)
	inv[male["mh"].astype(np.int64)] = np.arange(len(male["mh"]))
	return inv[mhv]


def _puff(base, male, ctx, lm, p, rng):
	"""The scalp shell pushed out into a round mass: nothing at the hairline, height_mm in the middle."""
	used = _head_vertex(base, male)
	co = base["co"].astype(float)
	lt, loops = base["loop_total"], base["loops"]
	edges = {}
	i = 0
	for n in lt:
		ids = loops[i:i + n]
		i += n
		for k in range(n):
			e = (min(ids[k], ids[(k + 1) % n]), max(ids[k], ids[(k + 1) % n]))
			edges[e] = edges.get(e, 0) + 1
	rim = np.unique([v for e, c in edges.items() if c == 1 for v in e])
	# the vertices below the drawn hairline stay on the skin too: the mass must not start in the air over the forehead
	pres, _ = S.scalp_fields(male["co"].astype(float)[used], lm, dict(S.HAIRLINE_ONLY, seed=p.get("seed", 0)))
	rim = np.union1d(rim, np.flatnonzero(pres < 0.5))
	d = np.maximum(np.sqrt(((co[:, None, :] - co[rim][None, :, :]) ** 2).sum(2).min(1)) - 0.004, 0.0)
	height = float(p.get("height_mm", 50.0)) / 1000.0
	w = np.clip(d / float(p.get("rise_m", 0.035)), 0.0, 1.0)
	w = np.sqrt(1.0 - (1.0 - w) ** 2)
	centre = np.array([0.0, lm["cy"] + 0.005, lm["chin"] + 0.50 * lm["F"]])
	out = G._unit(co - centre)
	lump = 1.0 + 0.07 * S._noise(co, p.get("seed", 0) + 41, 45.0) + 0.04 * S._noise(co, p.get("seed", 0) + 43, 19.0)
	up = np.clip(out[:, 2], 0.0, 1.0)
	move = out * (w * height * lump * (0.78 + 0.22 * up))[:, None]
	move[:, 1] = np.where(move[:, 1] < 0.0, move[:, 1] * 0.45, move[:, 1])        # not a peak over the forehead
	P = co + move
	tri, bary, off = S._bind_to_head(P, male, used)
	base = dict(base, co=P.astype(np.float32), bind={"tri": tri, "bary": bary, "offset": off})
	return base, P, G._unit(out * w[:, None] + ctx["nrm"][used] * (1.0 - w)[:, None]), w


def _fuzz(P, N, w, base, p, rng, rects, size, ctx, head):
	"""Short curls scattered over a puffed shell, so its outline is soft."""
	lt, loops = base["loop_total"], base["loops"]
	tris, i = [], 0
	for n in lt:
		ids = loops[i:i + n]
		i += n
		for k in range(1, n - 1):
			tris.append((ids[0], ids[k], ids[k + 1]))
	tris = np.array(tris)
	a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
	area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * np.clip(w[tris].mean(1) - 0.35, 0.0, 1.0)
	m = 6000
	pick = rng.choice(len(tris), m, p=area / area.sum())
	s1, r2 = np.sqrt(rng.random_sample(m)), rng.random_sample(m)
	bary = np.stack([1 - s1, s1 * (1 - r2), s1 * r2], 1)
	Q = (bary[:, :, None] * P[tris[pick]]).sum(1)
	QN = G._unit((bary[:, :, None] * N[tris[pick]]).sum(1))
	count = int(p.get("count", 420))
	Q, QN = _spread(Q, QN, count, float(p.get("spacing_mm", 9.0)) / 1000.0, rng)
	n = len(Q)
	K = 2
	side = G._unit(np.cross(QN, G._unit(rng.normal(size=(n, 3)))))
	along = G._unit(QN * 0.7 + side * 0.9)
	L = float(p.get("length_mm", 11.0)) / 1000.0 * rng.uniform(0.7, 1.3, n)
	pts = (Q - QN * 0.002)[:, None, :] + along[:, None, :] * (np.linspace(0, 1, K + 1)[None, :] * L[:, None])[..., None]
	width = float(p.get("card_mm", 9.0)) / 1000.0
	across = G._unit(np.cross(along, side))
	half = across[:, None, :] * (width / 2.0)
	V = np.stack([pts - half, pts + half], 2).reshape(-1, 3)
	loops2, uv = [], []
	kinds = 4 + rng.randint(0, 4, n)
	for c_ in range(n):
		x0, y0, x1, y1 = rects[kinds[c_]]
		u0, u1 = (x0 + 0.5) / size, (x1 - 0.5) / size
		vr, vt = 1.0 - (y1 - 0.5) / size, 1.0 - (y0 + 0.5) / size
		for i in range(K):
			a_ = (c_ * (K + 1) + i) * 2
			b_ = (c_ * (K + 1) + i + 1) * 2
			loops2 += [a_, a_ + 1, b_ + 1, b_]
			v0, v1 = vr + (vt - vr) * i / K, vr + (vt - vr) * (i + 1) / K
			uv += [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
	made = {"co": V, "loop_total": np.full(n * K, 4, np.int32), "loops": np.array(loops2, np.int64), "uv": np.array(uv),
	        "hair_t": np.repeat(np.tile(np.linspace(0, 1, K + 1), n), 2), "ring": np.repeat(np.arange(n * (K + 1)), 2),
	        "rings": [pts]}
	return made, n


# ---------------------------------------------------------------- one style
def generate(style_id, p, heads=None):
	"""Everything a library entry holds, from rules of type "grow" that name a shape. The same p and seed give the same
	bytes."""
	shape = p.get("shape")
	if shape not in SHAPES:
		raise ValueError(f"unknown hair shape {shape!r}: choose one of {', '.join(SHAPES)}")
	heads = heads or S.load_heads()
	S._prepare(heads)
	seed = int(p.get("seed", 1))
	p = dict(p, seed=seed)
	male = heads["male"]
	lm = S.landmarks(male["co"])
	ctx = G._guide_context(male, lm)
	rng = np.random.RandomState((seed * 7919 + 29) & 0x7FFFFFFF)
	base = _under(style_id, p, heads)
	size = base["diffuse"].shape[0]
	free_px = int(np.floor(float(base["uv"][:, 0].min()) * size)) - 12
	if free_px < 160:
		raise ValueError(f"{style_id}: the under-layer leaves no room for the strand pictures")
	rects = G._atlas_rects(min(free_px, int(size * 0.32)), size)
	colour = p.get("colour", [0.13, 0.09, 0.07])
	diffuse, strand = base["diffuse"].copy(), base["strand"].copy()
	G._paint_atlas(diffuse, strand, rects, colour, rng)
	count = int(p.get("count", 80))
	spacing = float(p.get("spacing_mm", 11.0)) / 1000.0
	made, pieces = None, 0

	def roots():
		P, N = _scalp_samples(male, ctx, lm, p, rng)
		return _spread(P, N, count, spacing, rng)

	if shape == "afro":
		base, P, N, w = _puff(base, male, ctx, lm, p, rng)
		made, pieces = _fuzz(P, N, w, base, p, rng, rects, size, ctx, male)
	elif shape in ("twists", "locs", "braids"):
		_paint_tubes(diffuse, strand, rects, colour, rng)
		K = int(p.get("segments", 6))
		R, N = roots()
		L = float(p.get("length_mm", 80.0)) / 1000.0 * rng.uniform(0.85, 1.12, len(R))
		pts = _walk(R, N, L, ctx, lm, p, rng, K)
		if float(p.get("gravity", 0.5)) > 0.5:          # a heavy piece that caught on an ear and bent sharply: leave it out
			seg = G._unit(np.diff(pts, axis=1))
			straight = ((seg[:, 2:] * seg[:, 1:-1]).sum(2) > np.cos(np.radians(55))).all(1)
			R, pts = R[straight], pts[straight]
		nout = _facing(pts, G._on_skin(pts.reshape(-1, 3), ctx)[1].reshape(pts.shape), lm)
		r = float(p.get("radius_mm", 4.0)) / 1000.0
		radius = r * np.linspace(1.0, float(p.get("tip", 0.6)), K + 1)
		if shape == "braids":
			radius = radius * np.where(np.arange(K + 1) % 2 == 0, 0.86, 1.12)
		made = _tubes(pts, nout, radius, p, rng, rects, size, {"braids": 0, "twists": 1, "locs": 2}[shape])
		made["rings"] = [pts]
		pieces = len(R)
	elif shape == "cornrows":
		_paint_tubes(diffuse, strand, rects, colour, rng)
		pts, nout = _cornrows(ctx, lm, p, rng)
		K = int(p.get("segments", 14))
		r = float(p.get("radius_mm", 5.0)) / 1000.0
		K1 = pts.shape[1]
		radius = r * np.where(np.arange(K1) % 2 == 0, 0.92, 1.08)
		radius[0] = r * 0.45
		radius[K + 1:] = r * np.linspace(0.8, 0.4, K1 - K - 1)
		made = _tubes(pts, nout, radius, p, rng, rects, size, 0)
		made["rings"] = [pts]
		pieces = len(pts)
	elif shape == "ringlets":
		K = int(p.get("segments", 9))
		R, N = roots()
		L = float(p.get("length_mm", 80.0)) / 1000.0 * rng.uniform(0.8, 1.15, len(R))
		pts = _walk(R, N, L, ctx, lm, p, rng, K)
		nout = G._on_skin(pts.reshape(-1, 3), ctx)[1].reshape(pts.shape)
		pts = G._curl(pts, nout, p, rng)
		pts = _keep_off_face(pts.reshape(-1, 3), lm, p).reshape(pts.shape)
		nout = _facing(pts, nout, lm)
		cards = G._cards(pts, nout, np.full(pts.shape[:2], 0.002), ctx, dict(p, twist=float(p.get("twist", 80.0))), rng, rects, size)
		cards["ring"] = np.repeat(np.arange(len(R) * (K + 1)), 2)
		cards["rings"] = [pts]
		made, pieces = cards, len(R)
	else:                                                   # knot: hair drawn to one point and coiled there
		_paint_tubes(diffuse, strand, rects, colour, rng)
		az, hh = p.get("at", [180.0, 0.93])
		a = np.radians(float(az))
		centre = np.array([0.0, lm["cy"], lm["chin"] + 0.56 * lm["F"]])
		z = lm["chin"] + float(hh) * lm["F"]
		# the point of the skin at that azimuth and height
		cand = ctx["co"][ctx["near"]]
		ang = np.arctan2(cand[:, 0], -(cand[:, 1] - lm["cy"]))
		miss = (np.angle(np.exp(1j * (ang - a))) * 0.09) ** 2 + (cand[:, 2] - z) ** 2
		rad = np.hypot(cand[:, 0], cand[:, 1] - lm["cy"])
		at = cand[np.argmin(miss - 0.0005 * rad / rad.max())]
		_, n_at = G._on_skin(at[None], ctx)
		n_at = G._unit(n_at[0] * 0.8 + G._unit(at - centre) * 0.2)
		K = int(p.get("segments", 7))
		R, N = roots()
		far = np.linalg.norm(R - at, axis=1)
		R, N, far = R[far > 0.03], N[far > 0.03], far[far > 0.03]
		pts = _walk(R, N, far * 1.35, ctx, lm, dict(p, radius_mm=1.0, layer_mm=3.0), rng, K, target=at + n_at * 0.012)
		cards = G._cards(pts, G._on_skin(pts.reshape(-1, 3), ctx)[1].reshape(pts.shape), np.full(pts.shape[:2], 0.0016), ctx,
		                 dict(p, curl_mm=0.0, twist=8.0), rng, rects, size)
		cards["ring"] = np.repeat(np.arange(len(R) * (K + 1)), 2)
		cards["rings"] = [pts]
		# the knot: one thick rope wound outwards and then in again
		e1 = G._unit(np.cross(n_at, np.array([1.0, 0.0, 0.0])))
		e2 = np.cross(n_at, e1)
		M = 36
		s = np.linspace(0.0, 1.0, M + 1)
		ring_r = float(p.get("knot_mm", 26.0)) / 1000.0
		r = float(p.get("radius_mm", 11.0)) / 1000.0
		th = 2 * np.pi * 2.6 * s
		rr = ring_r * (1.0 - 0.75 * s)
		coil = at + n_at * (r * 0.3 + 2.0 * r * s)[:, None] + rr[:, None] * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
		coil = coil[None]
		radius = r * np.concatenate([[0.55], np.ones(M - 4), [0.95, 0.8, 0.6, 0.35]])
		knot = _tubes(coil, np.tile(n_at, (1, M + 1, 1)), radius, dict(p, sides=6, twist=18.0), rng, rects, size, 1)
		knot["rings"] = [coil]
		made, pieces = _merge(cards, knot), len(R) + 1

	half = float(p.get("card_mm", 10.0)) / 2.0 if shape in ("ringlets", "afro", "knot") else float(p.get("radius_mm", 4.0))
	bound, female = _bind_rings(made, male, heads["female"], (1.25 * half + 1.0) / 1000.0)
	under = base["bind"]
	res = G._assemble(base, made, bound, diffuse, strand, pieces, p)
	res["bind_female"] = {k: np.concatenate([under[k], female[i]]) for i, k in enumerate(("tri", "bary", "offset"))}
	return res
