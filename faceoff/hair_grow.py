# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Grow hair (P7-07, generator 2 of the task file): strands grown from the scalp by rule, turned into cards.

Plain Python and numpy, no bpy, so it runs the same in Blender ("Make a style..." in the Hair step), on the command line
(`cli.py hair --make grow`, or `--params file.json`) and in tools/build_hair_originals.py. Nothing is copied from another
style: the roots, the strands, the cards and the strand pictures all come from the rules and the seed.

A grown style is two layers in one mesh:
  * the under-layer: a scalp shell made by faceoff/hair_scalp.py from the same hairline and fade rules, the hair cut
    to at most shell_mm (so the scalp never shows through between the cards, and short sides or a fade cost no cards);
  * the cards: where the rules give hair longer than card_min_mm, roots are spread evenly over the scalp (seeded dart
    throwing), each root grows a strand (direction field of the style, a lift at the root, the hair held off the skin
    and above the under-layer, an optional curl), and each strand becomes a ribbon of `segments` quads lying across
    the head (a little twisted for curly hair). The ribbons take one of 8 strand pictures (4 straight, 4 wavy) drawn
    into a free part of the under-layer's picture (the head's UV layout leaves its left part empty), so the whole
    style is one mesh with one material, like every library entry.

    generate(style_id, p, heads=None) -> dict          the same keys as hair_scalp.generate
    write_entry(style_id, name, kind, tags, res, folder)

A second kind of rules, type "guides" ("Use my guides", faceoff/hair_guides.py), takes the strands from curves the user
sculpted in Blender instead: from_guides() below turns them into the same two layers. Its "generator" block holds the
guides themselves (in the male default head's space, GUIDE_POINTS points each), so it can be made again exactly.
    guides          [[[x, y, z] ...] ...]  metres, root first
    spread_mm       how far from a guide the scalp is filled; fill (true: cards are added between the guides)
    cards, card_mm, segments, twist, shell_mm, density, max_triangles

Parameters ("generator" block, type "grow"), besides the hairline and fade rules of hair_scalp.scalp_fields (top_mm,
side_mm, fade_top, fade_zone, fade_h, side_h, back_h, hairline_raise, recession, soft_mm):
    direction       "side" (away from a part), "back", "forward" or "up" (each card its own way: curls)
    part            -1..1, where the side part is (x, share of 55 mm; the character's left is +)
    front           0..1, how much longer the hair is at the front (a fringe or a quiff)
    curl_mm, turns  radius and turns of the curl along a strand (0 = straight)
    cards, card_mm, segments     how many cards at most, their width at the root, quads per card
    lift            0..1, how steeply the hair leaves the scalp
    volume_mm       how far the tips stand off the skin, at most (on top of the under-layer)
    messy           0..1, scatter of the direction from card to card
    twist           degrees, the most a card is turned about its strand
    shell_mm        the under-layer's length; card_min_mm: shorter hair than this is left to the under-layer
    shape           "afro", "twists", "locs", "braids", "cornrows", "ringlets" or "knot": hair_locks.py builds these,
                    with its own settings (listed there); without it the cards are combed as above
"""
import json
import os
import zlib

import numpy as np

try:
	from . import hair_scalp as S
except ImportError:      # run as a plain module (cli.py, tools)
	import hair_scalp as S

CARD_TYPES = 8
GUIDE_POINTS = 8        # points kept per guide in the rules of type "guides"
MAX_GUIDES = 800        # more strands than this (hair multiplied by a modifier) are thinned evenly
CLEAR_MM = 1.0          # every card vertex at least this far off the skin (the fit's check asks 0.2 mm)
SUB = 4                 # integration steps per card segment


# ---------------------------------------------------------------- the head
def _context(head, lm):
	"""Positions, vertex normals and the vertices a hair can be near (the upper head) of the male default head."""
	if "_grow" in head:
		return head["_grow"]
	co = head["co"].astype(float)
	nrm = S._vertex_normals(co, head["loop_total"], head["loops"])
	near = np.flatnonzero(co[:, 2] > lm["chin"] + 0.15 * lm["F"])
	tris = head["tris"].astype(np.int64)
	a, b, c = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
	area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2.0
	ctx = {"co": co, "nrm": nrm, "near": near, "tris": tris, "area": area}
	head["_grow"] = ctx
	return ctx


def _nearest(P, ctx, chunk=400):
	"""Nearest head vertex (of the upper head) to each point."""
	V = ctx["co"][ctx["near"]]
	out = np.empty(len(P), np.int64)
	for i in range(0, len(P), chunk):
		d = ((P[i:i + chunk, None, :] - V[None, :, :]) ** 2).sum(2)
		out[i:i + chunk] = d.argmin(1)
	return ctx["near"][out]


def _hold_out(P, ctx, hmin, passes=2):
	"""Move points out along the nearest vertex's normal until they stand hmin (m, per point) off the skin."""
	P = P.copy()
	for _ in range(passes):
		if "head" in ctx:             # guides: the skin itself, and long hair far from it is not "under" it
			foot, n = _on_skin(P, ctx)
			h = ((P - foot) * n).sum(1)
			push = np.where(((P - foot) ** 2).sum(1) > ctx["reach"] ** 2, 0.0, np.maximum(hmin - h, 0.0))
		else:
			nv = _nearest(P, ctx)
			n = ctx["nrm"][nv]
			h = ((P - ctx["co"][nv]) * n).sum(1)
			push = np.maximum(hmin - h, 0.0)
		if not push.any():
			break
		P += n * push[:, None]
	return P


def _unit(v):
	return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- roots
def length_field(P, lm, p):
	"""(presence, length in mm) of the style's hair at points P: the scalp rules, the front made longer by `front`."""
	pres, length = S.scalp_fields(P, lm, p)
	front = float(p.get("front", 0.0))
	if front:
		h = (P[:, 2] - lm["chin"]) / lm["F"]
		fw = S._ramp(-(P[:, 1] - lm["cy"]), 0.0, 0.09) * S._ramp(h, 0.70, 0.90)
		length = length * (1.0 + front * fw)
	return pres, length


def _roots(head, ctx, lm, p, rng):
	"""Evenly spread roots where the hair is longer than card_min_mm: (points, normals, lengths in mm)."""
	co, tris, nrm = ctx["co"], ctx["tris"], ctx["nrm"]
	cent = co[tris].mean(1)
	ok = head["_common"] & (cent[:, 2] > lm["chin"] + 0.25 * lm["F"])
	tid = np.flatnonzero(ok)
	w = ctx["area"][tid] / ctx["area"][tid].sum()
	m = 24000
	pick = tid[rng.choice(len(tid), m, p=w)]
	r1, r2 = rng.random_sample(m), rng.random_sample(m)
	s1 = np.sqrt(r1)
	bary = np.stack([1 - s1, s1 * (1 - r2), s1 * r2], 1)
	T = tris[pick]
	P = (bary[:, :, None] * co[T]).sum(1)
	N = _unit((bary[:, :, None] * nrm[T]).sum(1))
	pres, length = length_field(P, lm, p)
	keep = (pres > 0.5) & (length >= float(p.get("card_min_mm", 8.0)))
	P, N, length = P[keep], N[keep], length[keep]
	if not len(P):
		return P, N, length
	# dart throwing: a root is kept when no kept root is nearer than the spacing the card count asks for
	area = float(ctx["area"][tid].sum()) * keep.mean()
	cards = int(p.get("cards", 400))
	spacing = 0.80 * np.sqrt(area / max(cards, 1))
	order = rng.permutation(len(P))
	chosen = []
	got = np.zeros((0, 3))
	for i in order:
		if len(got) and ((got - P[i]) ** 2).sum(1).min() < spacing * spacing:
			continue
		chosen.append(i)
		got = np.vstack([got, P[i]])
		if len(chosen) >= cards:
			break
	chosen = np.array(chosen)
	return P[chosen], N[chosen], length[chosen]


# ---------------------------------------------------------------- strands
def _direction(P, N, p, own):
	"""The way the hair is combed at points P (normals N), along the skin. own: each card's own scatter (n, 3)."""
	X, Y, Z = np.eye(3)
	top = np.clip(N[:, 2], 0.0, 1.0)[:, None]
	mode = p.get("direction", "side")
	if mode == "side":
		part_x = float(p.get("part", 0.5)) * 0.055
		side = np.where(P[:, 0] >= part_x, 1.0, -1.0)[:, None]
		face = np.clip(-N[:, 1], 0.0, 1.0)[:, None]          # the front of the head: sideways and up, not down
		v = side * X * (0.35 + 0.65 * top) - Z * (1.0 - top) * np.clip(1.0 - 1.5 * face, 0.15, 1.0) 			+ Y * (0.30 * top + 0.4 * face)
	elif mode == "back":
		v = Y * 1.0 - Z * 0.7 * (1.0 - top)
	elif mode == "forward":
		v = -Y * 1.0 - Z * 0.7 * (1.0 - top)
	else:                                      # up: each card its own way
		v = own * 1.0
	v = v + own * float(p.get("messy", 0.15))
	v = v - (v * N).sum(1, keepdims=True) * N
	bad = np.linalg.norm(v, axis=1) < 1e-6
	if bad.any():
		v[bad] = np.cross(N[bad], X)
	return _unit(v)


def _strands(roots, normals, lengths, ctx, p, rng):
	"""Centre lines (n, K+1, 3), their outward normals and the height each point must keep off the skin."""
	n = len(roots)
	K = int(p.get("segments", 4))
	shell_lift = (S.SHELL_MM + 0.4 * min(float(p.get("shell_mm", 3.0)), float(p.get("top_mm", 3.0)))) / 1000.0
	root_h = shell_lift + 0.0008
	vol = float(p.get("volume_mm", 4.0)) / 1000.0
	layer = rng.uniform(0.0, 1.0, n) * vol * 0.35            # cards at different heights: they cross, not coincide
	lift0 = float(p.get("lift", 0.3))
	own = _unit(rng.normal(size=(n, 3)))
	L = lengths / 1000.0 * rng.uniform(0.85, 1.1, n)
	pts = np.zeros((n, K + 1, 3))
	P = roots + normals * root_h
	pts[:, 0] = P
	Nc = normals.copy()
	steps = K * SUB
	for k in range(1, steps + 1):
		s = (k - 0.5) / steps
		d = _direction(P, Nc, p, own)
		lift = lift0 * (1.0 - s) ** 2
		step = _unit(d * (1.0 - lift) + Nc * lift)
		P = P + step * (L / steps)[:, None]
		hmin = root_h + layer * s + vol * S._smooth(np.full(n, s)) * (0.4 + 0.6 * lift0)
		P = _hold_out(P, ctx, hmin, passes=1)
		Nc = ctx["nrm"][_nearest(P, ctx)]
		if k % SUB == 0:
			pts[:, k // SUB] = P
	# outward normal per point (from the nearest skin vertex)
	nout = ctx["nrm"][_nearest(pts.reshape(-1, 3), ctx)].reshape(n, K + 1, 3)
	hmin_all = root_h + layer[:, None] * np.linspace(0, 1, K + 1)[None]
	return pts, nout, hmin_all


def _tangents(pts):
	t = np.zeros_like(pts)
	t[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
	t[:, 0] = pts[:, 1] - pts[:, 0]
	t[:, -1] = pts[:, -1] - pts[:, -2]
	return _unit(t)


def _curl(pts, nout, p, rng):
	r = float(p.get("curl_mm", 0.0)) / 1000.0
	if r <= 0:
		return pts
	n, K1, _ = pts.shape
	turns = float(p.get("turns", 1.0))
	s = np.linspace(0.0, 1.0, K1)[None, :]
	ph = rng.uniform(0, 2 * np.pi, n)[:, None]
	rr = r * rng.uniform(0.75, 1.25, n)[:, None] * np.minimum(1.0, s * 3.0)
	t = _tangents(pts)
	b1 = _unit(nout - (nout * t).sum(2, keepdims=True) * t)
	b2 = np.cross(t, b1)
	ang = ph + 2 * np.pi * turns * s
	return pts + rr[..., None] * (np.cos(ang)[..., None] * b1 + np.sin(ang)[..., None] * b2)


# ---------------------------------------------------------------- cards
def _atlas_rects(free_px, size):
	"""Pixel rectangles (x0, y0, x1, y1) of the 8 strand pictures inside the free columns 0..free_px of the picture:
	4 across, 2 down (top row straight, bottom row wavy)."""
	pad = 6
	cw = (free_px - pad) // 4
	ch = (size - pad) // 2
	out = []
	for k in range(CARD_TYPES):
		c, r = k % 4, k // 4
		x0, y0 = pad + c * cw, pad + r * ch
		out.append((x0, y0, x0 + cw - pad, y0 + ch - pad))
	return out


def _side_vectors(nout, t):
	"""The way across each card for sculpted strands: across the head, but where a strand stands straight out from the
	skin (a spike) that is undefined, so the card's other points say; no card flips over along its length."""
	side = np.cross(nout, t)
	ok = np.linalg.norm(side, axis=-1) > 0.25
	for c in range(len(side)):
		if ok[c].any():
			mean = side[c][ok[c]].mean(0)
		else:
			mean = np.cross(t[c].mean(0), np.array([1.0, 0.0, 0.0]) if abs(t[c].mean(0)[0]) < 0.9 else np.array([0.0, 0.0, 1.0]))
		side[c][~ok[c]] = mean - (t[c][~ok[c]] @ mean)[:, None] * t[c][~ok[c]]
		for i in range(1, side.shape[1]):
			if side[c, i] @ side[c, i - 1] < 0:
				side[c, i] = -side[c, i]
	return side


def _cards(pts, nout, hmin, ctx, p, rng, rects, size):
	"""Ribbons along the strands: co, loop_total, loops, uv, hair_t."""
	n, K1, _ = pts.shape
	K = K1 - 1
	t = _tangents(pts)
	w = _unit(_side_vectors(nout, t) if p.get("type") == "guides" else np.cross(nout, t))
	tw = np.radians(float(p.get("twist", 10.0))) * rng.uniform(-1.0, 1.0, n)[:, None, None]
	w = np.cos(tw) * w + np.sin(tw) * nout
	width = float(p.get("card_mm", 9.0)) / 1000.0 * rng.uniform(0.8, 1.2, n)
	s = np.linspace(0.0, 1.0, K1)
	half = (width[:, None] * (1.0 - 0.55 * s)[None, :] / 2.0)[..., None]
	left, right = pts - w * half, pts + w * half
	V = np.stack([left, right], 2).reshape(-1, 3)              # card c, point i, side j -> (c*K1 + i)*2 + j
	hv = np.repeat(hmin.reshape(-1), 2)
	V = _hold_out(V, ctx, np.maximum(hv, S.SHELL_MM / 1000.0 + 0.0009), passes=2)
	curly = float(p.get("curl_mm", 0.0)) > 0.0
	kinds = rng.randint(0, 4, n) + (4 if curly else 0)
	loops, uv = [], []
	for c in range(n):
		x0, y0, x1, y1 = rects[kinds[c]]
		flip = rng.random_sample() < 0.5
		u0, u1 = (x0 + 0.5) / size, (x1 - 0.5) / size
		if flip:
			u0, u1 = u1, u0
		vr, vt = 1.0 - (y1 - 0.5) / size, 1.0 - (y0 + 0.5) / size        # root at the bottom of the picture
		for i in range(K):
			a = (c * K1 + i) * 2
			b = (c * K1 + i + 1) * 2
			loops += [a, a + 1, b + 1, b]
			v0, v1 = vr + (vt - vr) * i / K, vr + (vt - vr) * (i + 1) / K
			uv += [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
	hair_t = np.repeat(np.tile(s, n), 2)
	return {"co": V, "loop_total": np.full(n * K, 4, np.int32), "loops": np.array(loops, np.int64),
	        "uv": np.array(uv, np.float64), "hair_t": hair_t}


def _closest_on_tris(P, tri_ids, co, tris):
	"""Closest point weights (clamped barycentric) and distances of P to each of its candidate triangles."""
	T = tris[tri_ids]
	a, b, c = co[T[..., 0]], co[T[..., 1]], co[T[..., 2]]
	n = _unit(np.cross(b - a, c - a))
	q = P[:, None, :] - ((P[:, None, :] - a) * n).sum(-1, keepdims=True) * n
	v0, v1, v2 = b - a, c - a, q - a
	d00, d01, d11 = (v0 * v0).sum(-1), (v0 * v1).sum(-1), (v1 * v1).sum(-1)
	d20, d21 = (v2 * v0).sum(-1), (v2 * v1).sum(-1)
	den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-30, 1e-30, d00 * d11 - d01 * d01)
	v = (d11 * d20 - d01 * d21) / den
	w_ = (d00 * d21 - d01 * d20) / den
	bary = np.clip(np.stack([1.0 - v - w_, v, w_], -1), 0.0, None)
	bary = bary / np.maximum(bary.sum(-1, keepdims=True), 1e-12)
	foot = (bary[..., :, None] * np.stack([a, b, c], -2)).sum(-2)
	return bary, np.linalg.norm(P[:, None, :] - foot, axis=-1)


def bind_points(P, head, ctx):
	"""A binding (tri in MakeHuman indices, bary, offset) for any points near the head: the closest triangle that both
	default heads share, among those around the nearest vertex (the convention of hair_library.rebuild). Points closer
	to the skin than CLEAR_MM are moved out first. Returns (tri, bary, offset, new positions)."""
	co, tris = ctx["co"], ctx["tris"]
	inc, common = head["_inc"], head["_common"]
	nv = _nearest(P, ctx)
	cand = np.zeros((len(P), 8), np.int64)
	for i, v in enumerate(nv):
		ts = [t for t in inc[v] if common[t]]
		if not ts:
			ring = {u for t in inc[v] for u in tris[t]}
			ts = [t for u in ring for t in inc[u] if common[t]]
		if not ts:
			raise ValueError("a card vertex is near no triangle that both default heads have")
		ts = (ts * 8)[:8]
		cand[i] = ts
	bary, dist = _closest_on_tris(P, cand, co, tris)
	best = dist.argmin(1)
	ti = cand[np.arange(len(P)), best]
	w = bary[np.arange(len(P)), best]
	return _frame_offsets(P, ti, w, head, ctx)


def _frame_offsets(P, ti, w, head, ctx, reach=None):
	"""The binding of points P to the triangles ti with weights w (bind_points' second half); points under the clearance
	are moved out, with `reach` only those that near to the triangle. Returns (tri, bary, offset, new positions)."""
	co, tris = ctx["co"], ctx["tris"]
	T = tris[ti]
	a, b, c = co[T[:, 0]], co[T[:, 1]], co[T[:, 2]]
	e1, e2 = b - a, c - a
	nn = _unit(np.cross(e1, e2))
	tt = _unit(e1)
	bt = np.cross(nn, tt)
	sz = (np.linalg.norm(e1, axis=1) + np.linalg.norm(c - b, axis=1) + np.linalg.norm(e2, axis=1)) / 3.0
	foot = w[:, :1] * a + w[:, 1:2] * b + w[:, 2:] * c
	d = P - foot
	hn = (d * nn).sum(1)
	push = np.maximum(CLEAR_MM / 1000.0 - hn, 0.0)
	if reach:
		push = np.where(np.linalg.norm(d, axis=1) > reach, 0.0, push)
	P = P + nn * push[:, None]
	d = P - foot
	off = np.stack([(d * nn).sum(1), (d * tt).sum(1), (d * bt).sum(1)], 1) / sz[:, None]
	return head["mh"].astype(np.int64)[T], w, off, P


# ---------------------------------------------------------------- strand pictures
def _paint_atlas(diffuse, strand, rects, colour, rng):
	"""Draw the 8 strand pictures (seeded) into the RGBA and LA pictures, in place."""
	colour = np.asarray(colour, float)
	for k, (x0, y0, x1, y1) in enumerate(rects):
		w, h = x1 - x0, y1 - y0
		alpha = np.zeros((h, w))
		lum = np.zeros((h, w))
		wavy = k >= 4
		for _ in range(int(w * 1.7)):
			cx = rng.uniform(0, w)
			edge = abs(cx / w - 0.5) * 2.0
			top = rng.uniform(0.55, 1.0) * (1.0 - 0.45 * edge ** 2)       # strands at the card's edge end sooner
			ln = max(int(top * h), 4)
			ys = np.arange(ln)
			amp = rng.uniform(2.0, 0.09 * w) if wavy else rng.uniform(0.0, 1.2)
			fr = rng.uniform(1.5, 3.5) if wavy else rng.uniform(0.2, 0.8)
			xs = cx + amp * np.sin(2 * np.pi * fr * ys / h + rng.uniform(0, 2 * np.pi)) + rng.uniform(-3, 3) * ys / h
			xi = np.clip(np.round(xs).astype(int), 0, w - 1)
			yi = h - 1 - ys
			lv = rng.uniform(0.55, 1.0)
			alpha[yi, xi] = 1.0
			lum[yi, xi] = np.maximum(lum[yi, xi], lv)
			if rng.random_sample() < 0.6:                                # a thicker root half
				hh = ln // 2
				xj = np.clip(xi[:hh] + 1, 0, w - 1)
				alpha[yi[:hh], xj] = 1.0
				lum[yi[:hh], xj] = np.maximum(lum[yi[:hh], xj], lv * 0.9)
		lum = np.where(alpha > 0, lum * 0.9, 0.8)
		rgb = np.clip(colour[None, None, :] * (lum[..., None] / 0.8), 0.0, 1.0)
		rgb[alpha < 0.5] = colour
		diffuse[y0:y1, x0:x1, :3] = np.round(rgb * 255)
		diffuse[y0:y1, x0:x1, 3] = np.round(alpha * 255)
		strand[y0:y1, x0:x1, 0] = np.round(lum * 255)
		strand[y0:y1, x0:x1, 1] = np.round(alpha * 255)


# ---------------------------------------------------------------- one style
def shell_params(p):
	"""The under-layer's rules: the style's hairline and fade, the hair cut to shell_mm."""
	cut = float(p.get("shell_mm", 3.0))
	q = {k: v for k, v in p.items() if k not in ("type",)}
	q.update(type="scalp", top_mm=min(float(p.get("top_mm", 3.0)), cut),
	         side_mm=min(float(p.get("side_mm", p.get("top_mm", 3.0))), cut), density=float(p.get("density", 1.0)))
	return q


def generate(style_id, p, heads=None):
	"""Everything a library entry holds, from the rules in p (type "grow"). The same p and seed give the same bytes."""
	if p.get("type") == "guides":
		return from_guides(style_id, p, heads)
	if p.get("shape"):              # locks, braids, cornrows, ringlets, afro, knot: hair_locks builds those
		try:
			from . import hair_locks
		except ImportError:
			import hair_locks
		return hair_locks.generate(style_id, p, heads)
	heads = heads or S.load_heads()
	S._prepare(heads)
	seed = int(p.get("seed", zlib.crc32(style_id.encode())))
	p = dict(p, seed=seed)
	base = S.generate(style_id, shell_params(p), heads)
	male = heads["male"]
	lm = S.landmarks(male["co"])
	ctx = _context(male, lm)
	rng = np.random.RandomState((seed * 7919 + 17) & 0x7FFFFFFF)
	size = base["diffuse"].shape[0]
	free_px = int(np.floor(float(base["uv"][:, 0].min()) * size)) - 12
	if free_px < 160:
		raise ValueError(f"{style_id}: the under-layer leaves no room for the strand pictures")
	rects = _atlas_rects(min(free_px, int(size * 0.32)), size)       # 4 x 2 pictures of about 75 x 500 px
	roots, normals, lengths = _roots(male, ctx, lm, p, rng)
	diffuse, strand = base["diffuse"].copy(), base["strand"].copy()
	_paint_atlas(diffuse, strand, rects, p.get("colour", [0.13, 0.09, 0.07]), rng)
	cards = None
	if len(roots):
		pts, nout, hmin = _strands(roots, normals, lengths, ctx, p, rng)
		pts = _curl(pts, nout, p, rng)
		cards = _cards(pts, nout, hmin, ctx, p, rng, rects, size)
	return _assemble(base, cards, bind_points(cards["co"], male, ctx) if cards else None, diffuse, strand, len(roots), p)


def _assemble(base, cards, bound, diffuse, strand, n_cards, p):
	"""One mesh from the under-layer (first) and the cards, in the form generate() returns."""
	co, lt, loops, uv, ht = base["co"].astype(float), base["loop_total"], base["loops"], base["uv"], base["hair_t"]
	bind = dict(base["bind"])
	if cards is not None:
		tri, bary, off, cp = bound
		n0 = len(co)
		co = np.concatenate([co, cp])
		lt = np.concatenate([lt, cards["loop_total"]])
		loops = np.concatenate([loops, cards["loops"] + n0])
		uv = np.concatenate([uv, cards["uv"]])
		ht = np.concatenate([ht, cards["hair_t"]])
		bind = {"tri": np.concatenate([bind["tri"], tri]), "bary": np.concatenate([bind["bary"], bary]),
		        "offset": np.concatenate([bind["offset"], off])}
	return {"co": co.astype(np.float32), "loop_total": np.asarray(lt, np.int32), "loops": np.asarray(loops, np.int32),
	        "uv": np.asarray(uv, np.float32), "hair_t": np.asarray(ht, np.float32), "bind": bind,
	        "diffuse": diffuse, "strand": strand, "colour": base["colour"],
	        "visible": float((diffuse[..., 3] > 127).mean()), "triangles": int((np.asarray(lt) - 2).sum()),
	        "cards": n_cards, "under_faces": int(len(base["loop_total"])), "params": p}


# ---------------------------------------------------------------- the user's own guides ("Use my guides")
def resample(strand, k):
	"""A polyline (n, 3) as k points evenly spaced along its length."""
	s = np.asarray(strand, float)
	t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))])
	u = np.linspace(0.0, t[-1], k)
	return np.stack([np.interp(u, t, s[:, j]) for j in range(3)], 1)


def spread_out(points, k):
	"""Indices of k of the points, spread as evenly as they allow (farthest point sampling), in their own order."""
	points = np.asarray(points, float)
	if len(points) <= k:
		return np.arange(len(points))
	chosen = [int(np.argmin(points[:, 0] + points[:, 1] + points[:, 2]))]
	d = ((points - points[chosen[0]]) ** 2).sum(1)
	while len(chosen) < k:
		i = int(np.argmax(d))
		chosen.append(i)
		d = np.minimum(d, ((points - points[i]) ** 2).sum(1))
	return np.sort(np.array(chosen))


def guide_rules(strands, spec):
	"""The "generator" block for strands (each (n, 3) in the male default head's space, metres, root first) and the
	settings colour, seed, density, clump (0..1, how wide a card is), fill, spread_mm (None: from how far apart the
	guides are)."""
	strands = [np.asarray(s, float) for s in strands]
	if not strands:
		raise ValueError("there are no guides")
	roots = np.array([s[0] for s in strands])
	keep = spread_out(roots, MAX_GUIDES)
	spread = spec.get("spread_mm")
	if not spread:
		if len(keep) > 1:
			d = np.sqrt(((roots[keep][:, None, :] - roots[keep][None, :, :]) ** 2).sum(2))
			np.fill_diagonal(d, np.inf)
			spread = 1.8 * float(np.median(d.min(1))) * 1000.0
		else:
			spread = 15.0
		spread = min(max(spread, 10.0), 35.0)
	clump = min(max(float(spec.get("clump", 0.5)), 0.0), 1.0)
	guides = [[[round(float(v), 5) for v in q] for q in resample(strands[i], GUIDE_POINTS)] for i in keep]
	return {"type": "guides", "colour": [float(v) for v in spec.get("colour", [0.075, 0.062, 0.058])],
	        "seed": int(spec.get("seed", 1)), "density": min(max(float(spec.get("density", 1.0)), 0.1), 1.0),
	        "spread_mm": round(float(spread), 2), "fill": bool(spec.get("fill", True)), "card_mm": round(5.0 + 8.0 * clump, 2),
	        "segments": 5, "cards": 230, "max_triangles": 3000, "shell_mm": 3.0, "twist": 8.0, "guides": guides}


def _guide_context(head, lm):
	"""Like _context, but every vertex of the head (hair hangs below the chin) and a limit on how far out a point is
	pushed."""
	if "_guide" not in head:
		base = _context(head, lm)
		near = np.unique(head["tris"].astype(np.int64)[head["_common"]])
		head["_guide"] = dict(base, near=near, reach=0.03, head=head)
	return head["_guide"]


def _rotate(v, a, b):
	"""v (n, 3) turned by the smallest rotation that takes the unit vector a to the unit vector b."""
	x = np.cross(a, b)
	c = float(a @ b)
	if c < -0.999:
		return v
	return v * c + np.cross(x, v) + np.outer(v @ x, x) / (1.0 + c)


def _fill_roots(head, ctx, lm, p, rng, taken, want):
	"""Up to `want` more roots on the scalp within spread_mm of a guide, spread evenly around the ones already taken."""
	co, tris, nrm = ctx["co"], ctx["tris"], ctx["nrm"]
	cent = co[tris].mean(1)
	tid = np.flatnonzero(head["_common"] & (cent[:, 2] > lm["chin"] + 0.25 * lm["F"]))
	w = ctx["area"][tid] / ctx["area"][tid].sum()
	m = 24000
	pick = tid[rng.choice(len(tid), m, p=w)]
	r1, r2 = rng.random_sample(m), rng.random_sample(m)
	s1 = np.sqrt(r1)
	bary = np.stack([1 - s1, s1 * (1 - r2), s1 * r2], 1)
	T = tris[pick]
	P = (bary[:, :, None] * co[T]).sum(1)
	N = _unit((bary[:, :, None] * nrm[T]).sum(1))
	pres, _ = S.guide_fields(P, lm, dict(p, density=1.0))
	P, N, keep = P[pres > 0.5], N[pres > 0.5], (pres > 0.5).mean()
	if not len(P) or want < 1:
		return P[:0], N[:0]
	spacing = 0.80 * np.sqrt(float(ctx["area"][tid].sum()) * keep / (want + len(taken)))
	got = np.array(taken)
	chosen = []
	for i in rng.permutation(len(P)):
		if ((got - P[i]) ** 2).sum(1).min() < spacing * spacing:
			continue
		chosen.append(i)
		got = np.vstack([got, P[i]])
		if len(chosen) >= want:
			break
	return P[chosen], N[chosen]


def _closest_skin(P, head, ctx, chunk=500):
	"""For each point the closest triangle among those of its 8 nearest vertices, preferring one the point is on the
	outer side of when it is well off the skin: (triangle numbers, barycentric weights of the closest point)."""
	co, tris = ctx["co"], ctx["tris"]
	inc, common, near = head["_inc"], head["_common"], ctx["near"]
	if "_per" not in head:
		head["_per"] = {int(v): [t for t in inc[v] if common[t]][:8] for v in near}
	per = head["_per"]
	V = co[near]
	ti, w = np.zeros(len(P), np.int64), np.zeros((len(P), 3))
	for a in range(0, len(P), chunk):
		Q = P[a:a + chunk]
		d2 = ((Q[:, None, :] - V[None, :, :]) ** 2).sum(2)
		nv = near[np.argsort(d2, axis=1)[:, :8]]
		cand = np.array([(lambda c: (c * 64)[:64])([t for v in row for t in per[int(v)]]) for row in nv], np.int64)
		bary, dist = _closest_on_tris(Q, cand, co, tris)
		T = tris[cand]
		n = _unit(np.cross(co[T[..., 1]] - co[T[..., 0]], co[T[..., 2]] - co[T[..., 0]]))
		foot = (bary[..., :, None] * co[T]).sum(-2)
		under = (((Q[:, None, :] - foot) * n).sum(-1) < CLEAR_MM / 1000.0) & (dist > 0.01)
		best = (dist + under).argmin(1)
		rows = np.arange(len(Q))
		ti[a:a + chunk], w[a:a + chunk] = cand[rows, best], bary[rows, best]
	return ti, w


def _on_skin(P, ctx):
	"""The closest point of the skin to each point, and the outward normal there (blended from the vertices)."""
	ti, w = _closest_skin(P, ctx["head"], ctx)
	T = ctx["tris"][ti]
	return (w[:, :, None] * ctx["co"][T]).sum(1), _unit((w[:, :, None] * ctx["nrm"][T]).sum(1))


def _bind_far(P, head, ctx):
	"""bind_points for hair that may hang well off the skin."""
	ti, w = _closest_skin(P, head, ctx)
	return _frame_offsets(P, ti, w, head, ctx, reach=ctx["reach"])


def from_guides(style_id, p, heads=None):
	"""A style whose cards follow the guides in p (type "guides"), over an under-layer round their roots. The same p and
	seed give the same bytes. The result has the form of generate()."""
	heads = heads or S.load_heads()
	S._prepare(heads)
	seed = int(p.get("seed", zlib.crc32(style_id.encode())))
	p = dict(p, seed=seed)
	try:
		G = np.array(p["guides"], float)
		assert G.ndim == 3 and G.shape[0] >= 1 and G.shape[1] >= 2 and G.shape[2] == 3 and np.isfinite(G).all()
	except (KeyError, ValueError, TypeError, AssertionError):
		raise ValueError('"guides" must be a list of strands, each the same number of [x, y, z] points') from None
	shell = float(p.get("shell_mm", 3.0))
	base = S.generate(style_id, {"type": "guides", "colour": p.get("colour", [0.13, 0.09, 0.07]), "seed": seed,
	                             "density": float(p.get("density", 1.0)), "shell_mm": shell, "top_mm": shell,
	                             "spread_mm": float(p.get("spread_mm", 20.0)), "guides": p["guides"]}, heads)
	male = heads["male"]
	lm = S.landmarks(male["co"])
	ctx = _guide_context(male, lm)
	rng = np.random.RandomState((seed * 7919 + 17) & 0x7FFFFFFF)
	size = base["diffuse"].shape[0]
	free_px = int(np.floor(float(base["uv"][:, 0].min()) * size)) - 12
	if free_px < 160:
		raise ValueError(f"{style_id}: the under-layer leaves no room for the strand pictures")
	rects = _atlas_rects(min(free_px, int(size * 0.32)), size)
	K = int(p.get("segments", 5))
	budget = (int(p.get("max_triangles", 3000)) - base["triangles"]) // (2 * K)
	cards = max(1, min(int(p.get("cards", 230)), budget))

	root_h = (S.SHELL_MM + 0.4 * shell) / 1000.0 + 0.0008
	foot, gn = _on_skin(G[:, 0], ctx)
	height = ((G[:, 0] - foot) * gn).sum(1)
	groot = G[:, 0] + gn * (np.maximum(height, root_h) - height)[:, None]        # the guide's own root, out of the skin
	D = np.stack([resample(g, K + 1) - g[0] for g in G])
	chord = _unit(D[:, -1])

	used = spread_out(G[:, 0], cards)
	roots, normals, shapes = [groot[used]], [gn[used]], [D[used]]
	if p.get("fill", True) and cards > len(used):
		P, N = _fill_roots(male, ctx, lm, p, rng, G[:, 0], cards - len(used))
		new = np.zeros((len(P), K + 1, 3))
		for i in range(len(P)):
			d = np.sqrt(((G[:, 0] - P[i]) ** 2).sum(1))
			order = np.argsort(d, kind="stable")[:3]
			total = 0.0
			for j in order:
				# the nearest always counts: a strand that ends where it starts has no direction to compare (it divided by 0)
				if j != order[0] and (chord[j] @ chord[order[0]] < 0.3 or d[j] > 2.0 * d[order[0]] + 0.01):
					continue          # across a parting the neighbours go other ways: do not average them
				weight = 1.0 / (d[j] * d[j] + 1e-6)
				new[i] += weight * _rotate(D[j], gn[j], N[i])
				total += weight
			new[i] *= rng.uniform(0.9, 1.05) / total
		roots.append(P + N * root_h)
		normals.append(N)
		shapes.append(new)
	roots, shapes = np.concatenate(roots), np.concatenate(shapes)
	n = len(roots)
	pts = roots[:, None, :] + shapes
	layer = rng.uniform(0.0, 0.0012, n)                  # cards at different heights: they cross, not coincide
	hmin = root_h + layer[:, None] * np.linspace(0.0, 1.0, K + 1)[None, :]
	pts[:, 1:] = _hold_out(pts[:, 1:].reshape(-1, 3), ctx, hmin[:, 1:].reshape(-1), passes=3).reshape(n, K, 3)
	nout = _on_skin(pts.reshape(-1, 3), ctx)[1].reshape(n, K + 1, 3)
	diffuse, strand = base["diffuse"].copy(), base["strand"].copy()
	_paint_atlas(diffuse, strand, rects, p.get("colour", [0.13, 0.09, 0.07]), rng)
	made = _cards(pts, nout, hmin, ctx, p, rng, rects, size)
	return _assemble(base, made, _bind_far(made["co"], male, ctx), diffuse, strand, n, p)


def write_entry(style_id, name, kind, tags, res, folder, clearance_mm=0.3):
	"""Write a library entry folder from generate()'s result (hair_scalp.write_entry, marked as cards); the manifest."""
	man = S.write_entry(style_id, name, kind, tags, res, folder, clearance_mm=clearance_mm)
	man["geometry"]["type"] = "cards"
	man["geometry"]["under_faces"] = int(res["under_faces"])          # the first faces are the under-layer (hair_lod)
	man["source"]["original_file"] = "generated by faceoff/hair_grow.py"
	with open(os.path.join(folder, "hair.json"), "w", encoding="utf-8", newline="\n") as f:
		json.dump(man, f, indent=1)
		f.write("\n")
	return man
