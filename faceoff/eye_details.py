# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The small parts round the eye (P9-05): eyelashes, eye shadow, tear line, caruncle, lid margin. Inside Blender.

Every part is generated: a pure function of the lid rim and the eye centre (plan/phase_09_eyes/RESEARCH.md
section 7.2; the socket lining in eyes.py works the same way). Its shape keys are made by calling the generator
once more for every head key that moves the rim, with the rim where that key puts it. The lashes were MakeHuman's
cards bound to the head's triangles until 2 December 2026; they are now made here as well (lash_geometry,
lash_image), so any head with two lid openings can wear them and nothing is read from a file.

Every part is a follower of the head with a "faceoff_eye" role and "Eye" in its name, so the Eyes part switch
hides it and engine.apply leaves it to after_seat(), which eyes.after_apply calls after each seat. Each shape key
copies its value from the head's key of the same name through a driver, so a blink takes the parts along.

    after_seat(session, ctx)          build or update every part the session asks for
    lash_geometry(rimP, rim, c, ...)  the lash cards of one eye
    lash_image(style)                 the picture on them (drawn here)
    lash_styles(head)                 the styles this head can wear
    bind_to_head(P, X, polygons)      -> {"tri", "w", "off"} (for a part that is fitted to a head's triangles)
    bound_positions(bind, X)          -> positions for head coordinates X
    triangle_counts(session)          {role: triangles}
"""
import json
import os

import bpy
import numpy as np

from . import eyes as EY

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "eyes")
LASH_STYLES = ("eyelashes01", "eyelashes02", "eyelashes03", "eyelashes04")
LASH_LABELS = {"eyelashes01": "Natural", "eyelashes02": "Long", "eyelashes03": "Full", "eyelashes04": "Fine"}
SHADOW_OFF = 0.0003                 # the shadow shell floats this far off the eye
SHADOW_UPPER, SHADOW_LOWER = 0.22, 0.50      # how dark the shell is at the upper rim, and at the lower rim and corners
CARUNCLE_COLOUR = (0.27, 0.10, 0.085, 1.0)


# ---------------------------------------------------------------- binding
def _triangles(polygons):
	tris = []
	for p in polygons:
		for i in range(1, len(p) - 1):
			tris.append((p[0], p[i], p[i + 1]))
	return np.array(tris, int)


def bind_to_head(P, X, polygons):
	"""Bind the points P to the head surface (vertices X, polygons as vertex index lists): for each point the
	nearest triangle, the point's place in that triangle's plane (three weights that sum to 1; they may lie a
	little outside the triangle) and its height along the triangle's normal."""
	from mathutils import Vector
	from mathutils.bvhtree import BVHTree
	tris = _triangles(polygons)
	bvh = BVHTree.FromPolygons([Vector(v) for v in X.tolist()], tris.tolist())
	tri = np.zeros((len(P), 3), int)
	w = np.zeros((len(P), 3))
	off = np.zeros(len(P))
	for i, p in enumerate(P):
		_, _, k, _ = bvh.find_nearest(Vector(p.tolist()))
		a, b, c = X[tris[k]]
		n = np.cross(b - a, c - a)
		n /= max(np.linalg.norm(n), 1e-12)
		h = float(np.dot(p - a, n))
		q = p - h * n
		v0, v1, v2 = b - a, c - a, q - a
		d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
		den = d00 * d11 - d01 * d01
		wb = (d11 * d20 - d01 * d21) / den
		wc = (d00 * d21 - d01 * d20) / den
		tri[i], w[i], off[i] = tris[k], (1 - wb - wc, wb, wc), h
	return {"tri": tri, "w": w, "off": off}


def bound_positions(bind, X):
	"""Where bound points are for head coordinates X."""
	tri, w, off = np.asarray(bind["tri"]), np.asarray(bind["w"]), np.asarray(bind["off"])
	a, b, c = X[tri[:, 0]], X[tri[:, 1]], X[tri[:, 2]]
	n = np.cross(b - a, c - a)
	n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
	return w[:, :1] * a + w[:, 1:2] * b + w[:, 2:3] * c + off[:, None] * n


# ---------------------------------------------------------------- lashes
# Lashes are made here, from the lid rim and the head's edge beside it (no asset): a row of small curved cards
# along each lid. Each card is rooted on the lid's outer edge (bind_lash_roots), leaves the lid along the line from the eye's centre, and curls away from the opening (up
# on the upper lid, down on the lower one); cards are turned a little about their own length, alternately, so that
# the row is seen from the side as well as from the front. The picture on them is drawn here too: many fine hairs
# per card, each tapering to its tip, drawn with a soft edge. The lower lashes are shorter and fainter. As the eye
# shuts the upper lashes turn to hang down over the lower lid and the lower ones shorten under them, so a shut eye
# shows one soft fringe and not two rows of spikes crossing each other.
LASH_PARAMS = {       # upper length (m), curl (how far the tip rises, as a share of the length), hairs per card, hair width (px)
	"eyelashes01": {"length": 0.0068, "curl": 0.60, "hairs": 22, "width": 3.8},
	"eyelashes02": {"length": 0.0088, "curl": 0.72, "hairs": 24, "width": 4.4},
	"eyelashes03": {"length": 0.0074, "curl": 0.62, "hairs": 30, "width": 5.0},
	"eyelashes04": {"length": 0.0060, "curl": 0.52, "hairs": 20, "width": 3.2},
}
LASH_CARDS = {"game": ((12, 3), (8, 2)), "high": ((16, 4), (10, 3))}     # (cards, segments) on the upper and the lower lid
LASH_SPAN = ((0.10, 0.985), (0.30, 0.97))      # the part of each lid that carries lashes, 0 at the inner corner
LASH_TWIST = 0.30                   # radians a card is turned about its own length, one way and the other in turn
LASH_VARIANTS = 4                   # different cards side by side in the lash picture
LASH_IMAGE = (512, 256)
LASH_LINE = 0.12                    # the hairs stand so close at their roots that the first eighth of a card is a line
LOWER_LASHES = 0.46                 # the lower lashes' length against the upper ones'
LOWER_FAINT = 0.45                  # and how solid they are against them
LASH_DIP = 0.36                     # an upper lash leaves the lid a little towards the opening before it curls up
LASH_CURL = 0.45                    # how much of a style's curl the upper tips rise by
LASH_OVER = 0.0010                  # how far the hairs of a shut eye stand forward of their roots, over the lid edges


def lash_styles(head):
	"""The lash styles this head can wear: every head with two lid openings can wear all of them."""
	return list(LASH_STYLES) if len(EY.rims(head)) == 2 else []


def _lid_chain(r, upper):
	"""One lid's rim vertices from the inner corner to the outer one, both corners included (indices into the rim)."""
	n = len(r["idx"])
	a, b = r["inner"], r["outer"]
	fwd = [(a + i) % n for i in range((b - a) % n + 1)]
	back = [(a - i) % n for i in range((a - b) % n + 1)]
	return fwd if bool(r["upper"][fwd[len(fwd) // 2]]) == upper else back


def lash_layout(r, restP, level):
	"""Where the lash cards of one eye are rooted, worked out once from the rim's rest shape and kept, so that the
	same places are used for every shape key. Per lid: weights over the rim's vertices for the middle of each
	card's root and for its two ends (all three lie on the rim itself), and how far along the lid each card is."""
	key = ("lashes", level)
	cache = r.setdefault("samples", {})
	if key not in cache:
		out = []
		n = len(r["idx"])
		for lid, upper in enumerate((True, False)):
			ch = _lid_chain(r, upper)
			seg = np.linalg.norm(np.diff(restP[ch], axis=0), axis=1)
			arc = np.concatenate([[0.0], np.cumsum(seg)])
			total = float(arc[-1])

			def at(f):
				s = float(np.clip(f, 0.0, 1.0)) * total
				k = int(np.clip(np.searchsorted(arc, s, side="right") - 1, 0, len(ch) - 2))
				w = (s - arc[k]) / max(arc[k + 1] - arc[k], 1e-9)
				row = np.zeros(n)
				row[ch[k]] += 1 - w
				row[ch[k + 1]] += w
				return row
			cards, _ = LASH_CARDS[level][lid]
			f0, f1 = LASH_SPAN[lid]
			step = (f1 - f0) / cards
			f = f0 + (np.arange(cards) + 0.5) * step
			out.append({"mid": np.array([at(x) for x in f]), "a": np.array([at(x - 0.75 * step) for x in f]),
			            "b": np.array([at(x + 0.75 * step) for x in f]), "f": f})
		cache[key] = out
	return cache[key]


def _unit(V):
	return V / np.maximum(np.linalg.norm(V, axis=-1, keepdims=True), 1e-12)


def lash_opacity(faces, n, level):
	"""A colour per vertex of the lashes of one eye or both (n vertices): its red is how solid the hair is there."""
	(cu, su), (cl, sl) = LASH_CARDS[level]
	upper, lower = cu * 2 * (su + 1), cl * 2 * (sl + 1)
	col = np.ones((n, 4))
	for a in range(0, n, upper + lower):
		col[a + upper:a + upper + lower, :3] = LOWER_FAINT
	return col


def lash_geometry(rimP, r, c, level, style="eyelashes01", length=1.0, restP=None, sign=1.0, rows=None):
	"""The lash cards of one eye for the rim positions rimP. Returns positions, faces, UVs (one per vertex) and
	which vertices are roots. Vertices: the upper lid's cards, then the lower lid's; per card (segments + 1) rows
	of two, the first row on the lid's outer edge (rows: per lid the cards' root middles and two root corners, from
	bind_lash_roots; None: on the rim)."""
	par = LASH_PARAMS.get(style, LASH_PARAMS[LASH_STYLES[0]])
	layout = lash_layout(r, rimP if restP is None else restP, level)
	up = np.array([0.0, 0.0, 1.0])
	parts, faces, uvs, roots = [], [], [], []
	card, base = 0, 0
	open_ = EY.openness(rimP, r)
	for lid, lay in enumerate(layout):
		m, segs = LASH_CARDS[level][lid]
		f = lay["f"]
		root, A, B = (lay["mid"] @ rimP, lay["a"] @ rimP, lay["b"] @ rimP) if rows is None else rows[lid]
		n = _unit(root - c)
		tan = B - A
		half0 = 0.5 * np.linalg.norm(tan, axis=1)
		tan = _unit(tan - (tan * n).sum(1)[:, None] * n)
		o = up[None, :] - n[:, 2:3] * n                        # along the eye's surface, away from the opening
		o = _unit(o) * (1.0 if lid == 0 else -1.0)
		bell = np.sin(np.pi * np.clip((f ** 0.85 - 0.02) / 0.96, 0.0, 1.0)) ** 0.6      # longest a little outside the middle
		shut = 0.75 + 0.25 * open_ if lid == 0 else LOWER_LASHES * (0.3 + 0.7 * open_)     # shorter on a shut eye
		L = par["length"] * length * (0.58 + 0.42 * bell) * shut
		lean = _unit(n + tan * ((0.55 * (f - 0.42)) if lid == 0 else (0.35 * (f - 0.5)))[:, None])   # the outer lashes sweep outwards
		curl = LASH_CURL * par["curl"]
		tw = LASH_TWIST * open_ * np.where(np.arange(m) % 2, 1.0, -1.0)      # a shut lid's lashes lie in one tidy fringe
		across = np.cos(tw)[:, None] * tan + np.sin(tw)[:, None] * o
		P = np.empty((m, segs + 1, 2, 3))
		P[:, 0, 0], P[:, 0, 1] = A, B                         # the root row lies on the rim, untwisted
		for k in range(1, segs + 1):
			s = k / segs
			fwd = s * (1.0 - 0.18 * s)                         # along the lean
			if lid == 0:                    # dips towards the opening, then curls up; on a shut eye it hangs down
				rise = open_ * (-LASH_DIP * s + (LASH_DIP + curl) * s * s) + (1.0 - open_) * (-0.45 * s + 0.15 * s * s)
			else:
				rise = 0.25 * s * s                            # straight out of the lid, then down a little
			mid = root + L[:, None] * (fwd * lean + rise * o)
			if lid == 0:                # on a shut eye the hairs come out over the two lid edges, not from between them
				mid = mid + (1.0 - open_) * LASH_OVER * n
			half = (half0 * (1.0 + 0.3 * s))[:, None]
			P[:, k, 0], P[:, k, 1] = mid - half * across, mid + half * across
		parts.append(P.reshape(-1, 3))
		v0 = 0.0 if lid == 0 else LASH_LINE * 1.5              # the lower lid has no lash line: its cards start above it
		for j in range(m):
			v = card % LASH_VARIANTS
			u0, u1 = v / LASH_VARIANTS, (v + 1) / LASH_VARIANTS
			if sign < 0:                                       # the right eye wears the same cards mirrored
				u0, u1 = u1, u0
			for k in range(segs + 1):
				vv = v0 + (1.0 - v0) * k / segs
				uvs += [(u0, vv), (u1, vv)]
				roots += [k == 0, k == 0]
			for k in range(segs):
				a = base + 2 * k
				faces.append((a, a + 1, a + 3, a + 2))
			base += 2 * (segs + 1)
			card += 1
	return np.concatenate(parts), faces, np.array(uvs), np.array(roots, bool)


def bind_lash_roots(X, head, r, c, level):
	"""The lash roots of one eye tied to the head's surface at the lid's outer edge (lid_edge), from the rest shape X:
	a binding (bound_positions reads it) whose points are, per lid, the cards' root middles, first corners and second
	corners. A straight line between two points of the edge runs a little over or under a curved lid, so each point is
	put on the nearest edge of the mesh there (on an edge and not in a face: how a bent quad is cut into triangles is
	not the same everywhere). The same edges and shares then give the roots in every shape."""
	layout = lash_layout(r, X[r["idx"]], level)
	edge = lid_edge(X, head, r, c)
	P = np.concatenate([lay[k] @ edge for lay in layout for k in ("mid", "a", "b")])
	near = set(int(v) for v in r["idx"]) | set(int(v) for v in r["edge_nb"] if v >= 0)
	E = np.array(sorted({k for p in head.data.polygons if near.intersection(p.vertices) for k in p.edge_keys}))
	A, AB = X[E[:, 0]], X[E[:, 1]] - X[E[:, 0]]
	t = np.clip(((P[:, None] - A) * AB).sum(2) / np.maximum((AB * AB).sum(1), 1e-12), 0.0, 1.0)
	k = np.linalg.norm(P[:, None] - A - t[:, :, None] * AB, axis=2).argmin(1)
	t = t[np.arange(len(P)), k]
	return {"tri": E[k][:, [0, 1, 0]], "w": np.stack([1.0 - t, t, np.zeros(len(P))], 1), "off": np.zeros(len(P)),
	        "counts": [len(lay["mid"]) for lay in layout]}


def lash_rows(bind, X):
	"""bind_lash_roots' points for head coordinates X, as lash_geometry's rows."""
	P = bound_positions(bind, X)
	rows, at = [], 0
	for m in bind["counts"]:
		rows.append((P[at:at + m], P[at + m:at + 2 * m], P[at + 2 * m:at + 3 * m]))
		at += 3 * m
	return rows


def lash_image(style):
	"""The picture on the lash cards of one style, drawn here: LASH_VARIANTS cards side by side, each a few hairs
	that start at the bottom edge, lean a little each its own way and taper to a point. White with the hairs in the
	alpha channel; packed into the file. The same numbers every time (a fixed seed per style)."""
	name = "FaceOff_Lashes_" + style[-2:]
	img = bpy.data.images.get(name)
	if img is not None and img.get("faceoff_version") == MATERIAL_VERSION and tuple(img.size) == LASH_IMAGE:
		return img
	par = LASH_PARAMS.get(style, LASH_PARAMS[LASH_STYLES[0]])
	W, H = LASH_IMAGE
	cw = W // LASH_VARIANTS
	rng = np.random.default_rng(900 + int(style[-2:]))
	alpha = np.zeros((H, W), np.float32)
	y = (np.arange(H) + 0.5) / H
	x = np.arange(cw) + 0.5
	for v in range(LASH_VARIANTS):
		cell = np.zeros((H, cw), np.float32)
		hairs = par["hairs"]
		for i in range(hairs):
			x0 = cw * (0.12 + 0.76 * (i + 0.5 + rng.uniform(-0.3, 0.3)) / hairs)
			x1 = x0 + (x0 - cw / 2) * 0.35 + rng.uniform(-0.09, 0.09) * cw
			full = rng.uniform(0.72, 1.0)                      # this hair's length against the card's
			s = np.clip(y / full, 0.0, 1.0)
			xc = x0 + (x1 - x0) * s ** 1.4 + 0.04 * cw * np.sin(s * np.pi) * rng.uniform(-1, 1)
			wide = np.where(y <= full, par["width"] * rng.uniform(0.8, 1.15) * (1.0 - s) ** 0.75 + 1.6, 0.0)
			cell = np.maximum(cell, np.clip(0.5 * wide[:, None] - np.abs(x[None, :] - xc[:, None]) + 0.5, 0.0, 1.0))
		line = np.clip((LASH_LINE * 1.5 - y) / (LASH_LINE * 0.5), 0.0, 1.0)      # the lash line: solid at the roots, gone by 1.5 x
		cell = np.maximum(cell, 0.92 * line[:, None] * np.ones((1, cw), np.float32))
		cell[:, :1] = 0.0                                      # nothing on a card's edge: neighbours never bleed
		cell[:, -1:] = 0.0
		alpha[:, v * cw:(v + 1) * cw] = cell
	px = np.ones((H, W, 4), np.float32)
	px[..., 3] = alpha
	if img is None:
		img = bpy.data.images.new(name, W, H, alpha=True)
	elif tuple(img.size) != LASH_IMAGE:
		img.scale(W, H)
	img.alpha_mode = "STRAIGHT"
	img.pixels.foreach_set(px.ravel())
	img.update()
	try:
		img.pack()
	except RuntimeError:
		pass
	img["faceoff_version"] = MATERIAL_VERSION
	return img


def _lashes(session, ctx):
	d = EY.block(session)["details"]
	head = ctx["head"]
	styles = lash_styles(head)
	ob = EY.find(session, "lashes")
	if not d.get("lashes", True) or not styles:
		EY.remove_object(session, ob)
		return None
	style = d.get("lash_style") if d.get("lash_style") in styles else styles[0]
	L = float(np.clip(d.get("lash_length", 1.0), 0.3, 2.0))
	level, rm, Xs = ctx["level"], ctx["rims"], ctx["Xs"]

	binds = {sd: bind_lash_roots(Xs, head, rm[sd], ctx["centre"][sd], level) for sd in EY.SIDES}

	def build(O=None):
		parts, faces, uvs, n = [], [], [], 0
		for sd in EY.SIDES:
			idx = rm[sd]["idx"]
			X = Xs if O is None else Xs + O
			P, f, uv, _ = lash_geometry(X[idx], rm[sd], ctx["centre"][sd], level, style, L, Xs[idx], EY.SIGN[sd],
			                            lash_rows(binds[sd], X))
			faces += [tuple(i + n for i in q) for q in f]
			parts.append(P)
			uvs.append(uv)
			n += len(P)
		return np.concatenate(parts), faces, np.concatenate(uvs)
	P, faces, uvs = build()
	rim = np.unique(np.concatenate([v for sd in EY.SIDES for v in (rm[sd]["idx"], binds[sd]["tri"].ravel())]))
	moving = {name: O for name, O in ctx["keys"].items() if np.abs(O[rim]).max() > 0.00001}
	keys = EY.part_keys(lambda O: build(O)[0], moving, P, ctx["meet"])
	keys = {name: Q for name, Q in keys.items()
	        if np.abs(moving[name][rim]).max() > 0.00005 or np.abs(Q - P).max() > 0.00001}
	ob = EY._ensure_mesh(session, "lashes", "FaceOff_EyeLashes", head)
	EY.set_mesh(ob, P, faces, keys, head, lash_opacity(faces, len(P), level), uvs)
	ob["faceoff_lash_style"] = style
	assign_material(session, ob, "lashes")
	return ob


def lash_roots(ob):
	"""Which vertices of a lash object are roots (the first row of every card)."""
	out = np.ones(len(ob.data.vertices), bool)                # a card is a strip of quads, two vertices to a row:
	for p in ob.data.polygons:                                # the root row is the one no quad has as its far edge
		out[list(p.vertices[2:])] = False
	return out


# ---------------------------------------------------------------- generated parts
def _on_eye(P, c, R, level, height, gazes=None):
	"""Move points radially so that each is at least `height` off the eye, for every gaze in the list."""
	P = P.copy()
	for g in (gazes or [None]):
		for _ in range(2):
			s, G = EY.sdf(P, c, g, R, level, grad=True)
			low = s < height
			if not low.any():
				break
			P[low] += (height - s[low])[:, None] * G[low]
	return P


def _drop(P, c, R, level, height):
	"""Put points exactly `height` off the resting eye, along the line from its centre."""
	P = P.copy()
	for _ in range(3):
		s, G = EY.sdf(P, c, None, R, level, grad=True)
		P += (height - s)[:, None] * G
	return P


_GAZES = None


def limit_gazes():
	"""The resting gaze and the eight directions at the look limits: what a part that does not turn with the
	eye must stay clear of at the high level, where the cornea bulge moves under it."""
	global _GAZES
	if _GAZES is None:
		L = EY.LIMITS
		_GAZES = [None] + [EY.gaze(y, p) for y, p in ((L["out"], 0), (-L["out"], 0), (0, L["up"]), (0, -L["down"]),
		                                             (20, 14), (-20, 14), (20, -17), (-20, -17))]
	return _GAZES


def rim_samples(r, m, snap=False):
	"""(W, params): m points spread evenly along the rim's length, as weights over the rim's vertices (W @ rim
	positions gives the points). The rim's vertices crowd at the corners, so taking every second one would leave
	centimetre-long edges along the lids. snap=True takes the nearest rim vertex instead of a point between two.
	Worked out from the rest shape and kept, so the same points are used for every shape key."""
	key = (m, snap)
	cache = r.setdefault("samples", {})
	if key not in cache:
		arc = np.asarray(r["arc"])
		n = len(arc)
		if m >= n and snap:
			cache[key] = (np.eye(n), arc.copy())
			return cache[key]
		W, params, used = [], [], set()
		for k in range(m):
			u = k / m
			hi = int(np.searchsorted(arc, u, side="right")) % n
			lo = (hi - 1) % n
			a0, a1 = arc[lo], (arc[hi] if hi else 1.0)
			f = (u - a0) / max(a1 - a0, 1e-9)
			row = np.zeros(n)
			if snap:
				pick = lo if f < 0.5 else hi
				if pick in used:
					continue
				used.add(pick)
				row[pick] = 1.0
				params.append(arc[pick] if pick or f < 0.5 else 1.0)
			else:
				row[lo], row[hi] = 1 - f, f
				params.append(u)
			W.append(row)
		order = np.argsort(params)
		cache[key] = (np.array(W)[order], np.array(params)[order])
	return cache[key]


def _zip(sa, ua, sb, ub):
	"""Triangles between two closed rings whose vertices start at sa and sb and sit at the rising params ua, ub."""
	na, nb = len(ua), len(ub)
	i = j = 0
	faces = []
	while i < na or j < nb:
		ta = ua[i + 1] if i + 1 < na else 1.0 + ua[0]
		tb = ub[j + 1] if j + 1 < nb else 1.0 + ub[0]
		if i < na and (j >= nb or ta <= tb):
			faces.append((sa + i % na, sa + (i + 1) % na, sb + j % nb))
			i += 1
		else:
			faces.append((sa + i % na, sb + (j + 1) % nb, sb + j % nb))
			j += 1
	return faces


def _lift_clear(P, faces, fixed, c, R, level, gazes, margin=0.00005):
	"""How far each vertex has to rise (along the line from the eye) so that no edge or face of a shell cuts the
	eye between its vertices: flat triangles over a ball sag in the middle. Vertices before `fixed` (the rim ring)
	stay. Returns one height per vertex."""
	f = np.array(faces)
	_, G = EY.sdf(P, c, None, R, level, grad=True)
	h = np.zeros(len(P))
	free = np.arange(len(P)) >= fixed
	for _ in range(4):
		Q = P + h[:, None] * G
		a, b, d = Q[f[:, 0]], Q[f[:, 1]], Q[f[:, 2]]
		pts = np.concatenate([(a + b) / 2, (b + d) / 2, (d + a) / 2, (a + b + d) / 3])
		low = np.full(len(pts), 1.0)
		for g in (gazes or [None]):
			low = np.minimum(low, EY.sdf(pts, c, g, R, level))
		need = np.maximum(margin - low.reshape(4, -1).min(0), 0.0)
		if need.max() <= 0:
			break
		add = np.zeros(len(P))
		for k in range(3):
			np.maximum.at(add, f[:, k], need * 1.6)
		h += np.where(free, add, 0.0)
	return h


def shadow_geometry(rimP, r, c, R, level, strength=0.6, lift=None, inset=None):
	"""The eye shadow shell of one eye: a cap over the lid opening that darkens what is behind it (multiply), fixed
	to the head. Ring 0 on the rim, inner rings shrunk towards the middle of the opening and laid on the eye, then
	one point in the middle. Game: 16 points along the rim and a ring of 8, 32 triangles. High: every rim vertex,
	rings of 16 and 8, about 80 triangles, and clear of the cornea bulge at every look limit. `lift` is the heights
	_lift_clear found for the rest shape, used again for every shape key. Returns positions, faces, colours, lift."""
	# as the lids close the shell comes down onto the eye, so that it is never in front of a closed lid
	open_ = float(np.clip((EY.openness(rimP, r) - 0.15) / 0.35, 0.0, 1.0))
	open_ = open_ * open_ * (3 - 2 * open_)            # full height from a half-open eye up, none when it is shut
	# inset (per rim vertex, from inner_rim on the rest shape): on the rim's own zigzag the shell lay over the skin of
	# a flat lower lid and darkened it in hard-edged pieces; on a shut eye it is under the lids and stays on the rim
	if inset is not None:
		rimP = rimP + open_ * inset
	gz = limit_gazes() if level == "high" and open_ > 0.6 else None
	mid = _drop(rimP.mean(0)[None], c, R, level, SHADOW_OFF)[0]
	if level == "game":
		rings = [(rim_samples(r, 16), 1.0, 0.0), (rim_samples(r, 8), 0.5, 0.5)]
	else:
		rings = [(rim_samples(r, len(rimP), True), 1.0, 0.0), (rim_samples(r, 16), 0.72, 0.3), (rim_samples(r, 8), 0.40, 0.62)]
	# per vertex: red = how far in from the rim (0 on it, 1 in the middle), green = how much it belongs to the upper
	# lid (0 at the corners and along the lower lid, 1 at the middle of the upper lid), blue = the strength.
	# The material turns these into the darkness, so the fall-off is smooth however few triangles there are.
	upper = np.where(r["upper"], np.sin(np.pi * np.clip(r["t"], 0, 1)) ** 0.7, 0.0)
	P, col, start, params = [], [], [], []
	for k, ((W, u), shrink, depth) in enumerate(rings):
		# as the lids shut the inner rings draw back onto the rim: left round the middle of the opening they were thrown
		# out below a shut lid line (the middle of a curved rim lies inside the eye)
		Q = mid + (1.0 - (1.0 - shrink) * open_) * (W @ rimP - mid)
		if k:
			off = 0.00005 + (SHADOW_OFF + 0.0003 - 0.00005) * open_
			Q = _on_eye(_drop(Q, c, R, level, off), c, R, level, off, gz)
		else:
			Q = _on_eye(Q, c, R, level, 0.00005, None)
		start.append(len(P))
		params.append(u)
		P.extend(Q.tolist())
		col.extend([(depth, float(x), strength, 1.0) for x in W @ upper])
	centre = len(P)
	heart = open_ * mid + (1.0 - open_) * rimP[~r["upper"]].mean(0) if open_ < 1.0 else mid
	P.append(_on_eye(heart[None], c, R, level, 0.00005 + (SHADOW_OFF + 0.00035) * open_, gz)[0].tolist())
	col.append((1.0, float(upper.max()) * 0.5, strength, 1.0))
	faces = []
	for k in range(len(rings) - 1):
		faces += _zip(start[k], params[k], start[k + 1], params[k + 1])
	last, nl = start[-1], len(params[-1])
	for q in range(nl):
		faces.append((last + q, last + (q + 1) % nl, centre))
	P = np.array(P)
	margin = 0.0002 if level == "game" else 0.00025         # room for two shape keys at once, and for the moving bulge
	if lift is None:
		lift = _lift_clear(P, faces, 0, c, R, level, gz, margin)      # the rim ring rises too, by a tenth of a millimetre or two
	else:                                                   # a shape key: the rest shape's heights, and more where this shape sags
		lift = np.maximum(lift, _lift_clear(P, faces, 0, c, R, level, None, margin))
	if lift.any():
		_, G = EY.sdf(P, c, None, R, level, grad=True)
		P = P + (lift * open_)[:, None] * G
	return P, _face_forward(P, faces), np.array(col), lift


def _face_forward(P, faces):
	"""The faces wound so that each looks out of the head (forwards, -Y)."""
	f3 = np.array([f[:3] for f in faces])
	n = np.cross(P[f3[:, 1]] - P[f3[:, 0]], P[f3[:, 2]] - P[f3[:, 0]])
	return [tuple(f) if ny <= 0 else tuple(f[::-1]) for f, ny in zip(faces, n[:, 1])]


def _lower_chain(r):
	"""The rim's lower lid, from the inner corner to the outer one (indices into the rim)."""
	n = len(r["idx"])
	a, b = r["inner"], r["outer"]
	fwd = [(a + i) % n for i in range((b - a) % n + 1)]
	back = [(a - i) % n for i in range((a - b) % n + 1)]
	return fwd if not r["upper"][fwd[len(fwd) // 2]] else back


def tear_geometry(rimP, r, c, R, level):
	"""The tear line of one eye: a thin wet strip along the lower lid, from the rim down onto the eye and 0.8 mm
	up it. About 60 triangles."""
	ch = _lower_chain(r)
	A = rimP[ch]
	B = _drop(A, c, R, level, 0.00005)
	up = np.array([0.0, 0.0, 1.0])
	u = (B - c) / np.linalg.norm(B - c, axis=1)[:, None]
	t = up - (u @ up)[:, None] * u
	t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
	C = _drop(B + 0.0008 * t, c, R, level, 0.00005)
	m = len(ch)
	P = np.concatenate([A, B, C])
	faces = []
	for row in range(2):
		for j in range(m - 1):
			a0, a1 = row * m + j, row * m + j + 1
			faces.append((a0, a1, a1 + m, a0 + m))
	return P, _face_forward(P, faces)


def caruncle_geometry(rimP, r, c, R, level):
	"""The caruncle of one eye: a small pink mound in the inner corner, from the innermost rim vertices to a
	point a millimetre into the opening."""
	n = len(r["idx"])
	ids = [(r["inner"] + i) % n for i in range(-3, 4)]
	A = rimP[ids]
	out_dir = rimP[r["outer"]] - rimP[r["inner"]]
	out_dir /= np.linalg.norm(out_dir)
	tip = _on_eye(_drop((A.mean(0) + 0.0009 * out_dir)[None], c, R, level, 0.0002), c, R, level, 0.0002)[0]
	Bm = _on_eye(A + 0.55 * (tip - A), c, R, level, 0.00035)
	P = np.concatenate([A, Bm, tip[None]])
	m = len(ids)
	faces = [(j, j + 1, m + j + 1, m + j) for j in range(m - 1)] + [(m + j, m + j + 1, 2 * m) for j in range(m - 1)]
	return P, _face_forward(P, faces)


LID_HEIGHT = 0.0010                 # how far the lid margin's front edge stands off the eye: the lid's thickness
EDGE_FAR = 0.0018                   # the lid's outer edge is taken no further from the rim than this
EDGE_IN = 0.00012                   # the margin's front edge stands this far inside the opening, clear of the head's own
LOWER_EDGE, LEAST_EDGE = 0.65, 0.00062      # the lower lid's edge against the upper one's, and the least either has when open


def _skin_layout(head):
	"""(the head's skin material, the name of the UV map it reads: None for the mesh's own)."""
	from . import uvlayouts as UVL
	skin = head.material_slots[0].material if head.material_slots else None
	name = UVL.layout_name(UVL.shown_layout(skin))
	return skin, name if name and head.data.uv_layers.get(name) is not None else None


def _skin_neighbours(head, r):
	"""For each rim vertex, the skin vertex next to it that lies furthest from the lid opening (itself when it has
	none), and one UV for every vertex of the head, from the map the head's skin material reads. Kept on the rim."""
	_, layout = _skin_layout(head)
	if "skin_nb" not in r or r.get("skin_layout") != layout:
		me = head.data
		idx = [int(v) for v in r["idx"]]
		on_rim = set(idx)
		nb = {v: [] for v in idx}
		for e in me.edges:
			a, b = e.vertices
			if a in nb and b not in on_rim:
				nb[a].append(b)
			if b in nb and a not in on_rim:
				nb[b].append(a)
		r["skin_nb"] = nb
		uv = np.zeros((len(me.vertices), 2))
		if me.uv_layers:
			lv = np.empty(len(me.loops), np.int32)
			me.loops.foreach_get("vertex_index", lv)
			luv = np.empty(len(me.loops) * 2, np.float32)
			(me.uv_layers[layout] if layout else me.uv_layers[0]).data.foreach_get("uv", luv)
			uv[lv] = luv.reshape(-1, 2)
		r["skin_uv"], r["skin_layout"] = uv, layout
	return r["skin_nb"], r["skin_uv"]


def _edge_vertices(X, head, r, c):
	"""For each rim vertex, the vertex of the lid's outer edge beside it (-1: none). MakeHuman's lid turns in: the rim
	that lies on the eye is the inner of its two edges, and about a millimetre further out from the eye runs the outer
	one, which is what is seen. Picked once from the first shape asked for and kept, so every shape uses the same."""
	if "edge_nb" not in r:
		nb, _ = _skin_neighbours(head, r)
		idx = r["idx"]
		rimP = X[idx]
		mid = rimP.mean(0)
		radial = _unit(rimP - c)
		out = rimP - mid
		out = _unit(out - (out * radial).sum(1)[:, None] * radial)
		ahead = radial + out
		r["edge_nb"] = np.array([max(nb[int(v)], key=lambda q: float((X[q] - rimP[i]) @ ahead[i])) if nb[int(v)] else -1
		                         for i, v in enumerate(idx)])
	return r["edge_nb"]


def lid_edge(X, head, r, c):
	"""The lid's outer edge for the head coordinates X: per rim vertex a point on the head (on the edge of the mesh
	from the rim vertex to its outer one, EDGE_FAR at most). A rim vertex with none takes a point on the straight line
	between its neighbours' points: placed from itself it put a tooth in the edge, and a lash card there stood on end."""
	k = _edge_vertices(X, head, r, c)
	rimP = X[r["idx"]]
	D = np.where((k >= 0)[:, None], X[np.maximum(k, 0)] - rimP, 0.0)
	D = D * np.minimum(1.0, EDGE_FAR / np.maximum(np.linalg.norm(D, axis=1), 1e-9))[:, None]
	E = rimP + D
	have = np.nonzero(k >= 0)[0]
	n = len(rimP)
	for i in np.nonzero(k < 0)[0]:
		if len(have):
			back, on = (i - have) % n, (have - i) % n
			a, b = have[np.argmin(back)], have[np.argmin(on)]
			E[i] = E[a] + (E[b] - E[a]) * (back.min() / max(back.min() + on.min(), 1))
	return E


def inner_rim(rimP, edge, c):
	"""(the rim drawn inwards until it lies inside both of the lid's zigzags, its own and the outer edge's (edge:
	lid_edge's points); the direction out of the opening at each rim vertex)."""
	mid = rimP.mean(0)
	radial = _unit(rimP - c)
	out = rimP - mid
	out = _unit(out - (out * radial).sum(1)[:, None] * radial)
	along = ((rimP - mid) * out).sum(1)
	inside = np.minimum(along, ((edge - mid) * out).sum(1)) - EDGE_IN
	return rimP + (inside - along)[:, None] * out, out


def _smooth_loop(P, passes=2):
	for _ in range(passes):
		P = 0.25 * np.roll(P, 1, axis=0) + 0.5 * P + 0.25 * np.roll(P, -1, axis=0)
	return P


def lid_margin_geometry(X, head, r, c, R, level, gaze=None):
	"""The lid margin of one eye: a smooth edge over the head's own, which gives the lids their thickness. MakeHuman's
	lid turns in from an outer edge to a rim on the eye, both zigzags of some thirty vertices: bare, they read as a
	ring of pale flat pieces round the opening. Three rings: one on the head's outer lid edge (lid_edge; the head's
	own skin material and UVs), a front edge at that height but just inside the opening, and a back edge on the eye
	(the moist margin). The two inner edges are smoothed along the rim, which hides the zigzag.
	X: the head's coordinates for the shape wanted; gaze: where the eye looks in that shape (the high level's
	cornea bulge moves under the lid). Returns positions, faces, material slots, colours, UVs."""
	idx = r["idx"]
	_, uv = _skin_neighbours(head, r)
	rimP = X[idx]
	mid = rimP.mean(0)
	radial = rimP - c
	radial /= np.linalg.norm(radial, axis=1)[:, None]
	out = rimP - mid
	out -= (out * radial).sum(1)[:, None] * radial
	out /= np.maximum(np.linalg.norm(out, axis=1), 1e-9)[:, None]
	edge = lid_edge(X, head, r, c)
	nearest = _edge_vertices(X, head, r, c)
	# into the inner corner the piece narrows: at full width it stood there as an angular flap
	narrow = np.clip(r["t"] / 0.22, 0.15, 1.0)[:, None]
	skin, skin_uv = rimP + narrow * (edge - rimP) + 0.00005 * radial, uv[idx].copy()
	for i, v in enumerate(idx):
		k = int(nearest[i])
		if k >= 0:
			f = float(narrow[i, 0]) * min(1.0, EDGE_FAR / max(float(np.linalg.norm(X[k] - rimP[i])), 1e-9))
			skin_uv[i] = uv[v] + f * (uv[k] - uv[v])
	W, _ = rim_samples(r, 24) if level == "game" else rim_samples(r, len(idx), True)
	upper = W @ r["upper"].astype(float)
	# both edges lie down as the eye shuts, the lower one furthest: at their full thickness they stood out of the
	# closing lids and crossed each other in pale pieces along the line between them
	height = LID_HEIGHT * (1.0 - (0.7 - 0.2 * upper) * (1.0 - EY.openness(rimP, r)))
	along = W @ r["t"]                                        # 0 at the inner corner, 1 at the outer one
	height = height * (0.65 + 0.35 * np.clip(along / 0.2, 0.0, 1.0))              # and lies lower towards that corner
	height = height * (1.0 - 0.15 * np.clip((along - 0.75) / 0.2, 0.0, 1.0))      # and a little towards the outer one
	# the lower lid's edge is the lower of the two: at the upper one's height it stood off the skin as a row of pale
	# flat pieces from the inner corner along the eye
	height = height * (LOWER_EDGE + (1.0 - LOWER_EDGE) * np.clip(upper, 0.0, 1.0))
	height = np.maximum(height, LEAST_EDGE * EY.openness(rimP, r))
	# as high as the head's own edge, or its pale inner face shows over the piece
	height = np.maximum(height, EY.sdf(_smooth_loop(W @ (rimP + narrow * (edge - rimP))), c, None, R, level))
	inner, _ = inner_rim(rimP, edge, c)          # inside both of the head's zigzags, so that neither shows round the piece
	front = _smooth_loop(W @ inner)
	for _ in range(3):
		sv, G = EY.sdf(front, c, None, R, level, grad=True)
		front = front + (height - sv)[:, None] * G
	back = _smooth_loop(W @ (inner - 0.00005 * out))
	for _ in range(3):                       # on the eye as it is turned in this shape
		sv, G = EY.sdf(back, c, gaze, R, level, grad=True)
		back += (0.00006 - sv)[:, None] * G
	sv, G = EY.sdf(front, c, gaze, R, level, grad=True)          # and clear of the bulge of an eye turned under it
	front = front + np.maximum(height * 0.8 - sv, 0.0)[:, None] * G
	skinP = W @ skin
	m = len(W)
	P = np.concatenate([skinP, front, back])
	faces, slots = [], []
	for j in range(m):
		k = (j + 1) % m
		faces.append((j, k, m + k, m + j))
		slots.append(1 if upper[j] + upper[k] > 1.0 else 0)       # the upper lid's edge is dark from the lashes' roots on
		faces.append((m + j, m + k, 2 * m + k, 2 * m + j))
		# under the upper lid and in the outer corner the shadowed edge, along the lower lid skin: lit like skin in the
		# corner too, it showed as a pale ring round the side of the eye
		slots.append(1 if upper[j] + upper[k] > 1.0 or along[j] + along[k] > 1.7 else 0)
	col = np.ones((3 * m, 4))
	col[2 * m:, :3] = 0.45                    # the back edge is darker and wetter
	# the whole edge takes the skin's colour from a few millimetres up the lid: at the rim itself a baked texture
	# holds what the photos show there (white of the eye, lashes, their shadow), a pale or grimy band on the lid
	at_rim, away = W @ uv[idx], _smooth_loop(W @ skin_uv, 3)      # evened out: one odd spot made one odd facet
	uvs = np.concatenate([away, at_rim + 0.85 * (away - at_rim), at_rim + 0.7 * (away - at_rim)])
	return P, _face_forward(P, faces), slots, col, uvs


def _lid_margins(session, ctx):
	"""Build or remove the lid margins. Their shape keys are made by building them again for every head key that
	moves the rim, with the eye turned as that key turns it."""
	wanted = bool(EY.block(session)["details"].get("lining", True))
	head, R, level = ctx["head"], ctx["R"], ctx["level"]
	for side in EY.SIDES:
		role = "lid_" + side
		ob = EY.find(session, role)
		if not wanted:
			EY.remove_object(session, ob)
			continue
		r, c = ctx["rims"][side], ctx["centre"][side]
		P, faces, slots, col, uvs = lid_margin_geometry(ctx["Xs"], head, r, c, R, level)
		idx = r["idx"]
		used = np.concatenate([idx, r["edge_nb"][r["edge_nb"] >= 0]])
		moving = {name: O for name, O in ctx["keys"].items() if np.abs(O[used]).max() > 0.00001}
		keys = EY.part_keys(lambda O: lid_margin_geometry(ctx["Xs"] + O, head, r, c, R, level)[0], moving, P,
		                    ctx["meet"])
		for name, O in moving.items():             # a look shape: the margin on the eye as that look turns it
			if EY.base_key(name) in EY.LOOK_KEYS and name.endswith(EY.SIDE_NAME[side]):
				_, yaw, pitch = EY._key_gaze(EY.base_key(name))
				keys[name] = lid_margin_geometry(ctx["Xs"] + O, head, r, c, R, level, EY.gaze(yaw, pitch))[0]
		ob = EY._ensure_mesh(session, role, "FaceOff_EyeLid_" + side, head)
		EY.set_mesh(ob, P, faces, keys, head, col, uvs)
		_wear_skin(ob, head, slots)


def _wear_skin(ob, head, slots):
	"""A lid margin's materials: the head's skin (with its UV map under the same name) and the moist inner edge."""
	me = ob.data
	skin, layout = _skin_layout(head)
	if me.uv_layers:
		me.uv_layers[0].name = layout or "UVMap"
	wet = lid_material()
	if len(me.materials) != 2 or me.materials[0] != skin or me.materials[1] != wet:
		me.materials.clear()
		me.materials.append(skin)
		me.materials.append(wet)
	me.polygons.foreach_set("material_index", slots)
	me.update()


def sync_skin(session):
	"""The head's skin material or the UV map it reads changed (a texture was made, cleared, or shown in another
	layout): the lid margins, which are a ring of that skin, take both over. Never raises: the texture work that
	came before is done either way."""
	try:
		from . import engine as E
		blk = EY.block(session)
		head = E.head_object(session)
		rm = EY.rims(head)
		if blk["model"] != "ball" or len(rm) != 2:
			return
		Xs, centre = EY._seated(session)
		if Xs is None:
			return
		level = blk["level"] if blk["level"] in ("game", "high") else "game"
		R = float(np.clip(blk["radius_mm"], *EY.RADIUS_MM)) / 1000.0
		for side in EY.SIDES:
			ob = EY.find(session, "lid_" + side)
			if ob is None or not ob.data.uv_layers:
				continue
			_, _, slots, _, uvs = lid_margin_geometry(Xs, head, rm[side], centre[side], R, level)
			me = ob.data
			if len(uvs) != len(me.vertices) or len(slots) != len(me.polygons):
				continue                      # built with other settings: the next seat makes it again
			lv = np.empty(len(me.loops), np.int32)
			me.loops.foreach_get("vertex_index", lv)
			me.uv_layers[0].data.foreach_set("uv", np.asarray(uvs, float)[lv].ravel())
			_wear_skin(ob, head, slots)
	except Exception as e:                    # noqa: BLE001
		EY.log("the lid margins did not take over the head's skin:", e)


def lid_material():
	mat, new = _fresh("FaceOff_EyeLidMargin")
	if new:
		nt = mat.node_tree
		bsdf = _principled(mat)
		col = nt.nodes.new("ShaderNodeVertexColor")
		col.layer_name = "Col"
		col.location = (-500, 200)
		mix = nt.nodes.new("ShaderNodeMix")
		mix.data_type = "RGBA"
		mix.blend_type = "MULTIPLY"
		mix.location = (-250, 200)
		mix.inputs[0].default_value = 1.0
		mix.inputs[6].default_value = (0.11, 0.062, 0.048, 1.0)      # the edge of the upper lid where the lashes stand
		nt.links.new(col.outputs["Color"], mix.inputs[7])
		nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
		bsdf.inputs["Roughness"].default_value = 0.6                  # a glossy edge glinted pink and white along the lids
		bsdf.inputs["Specular IOR Level"].default_value = 0.15
	return mat


def _generated(session, ctx, role_base, name_base, wanted, make, colour=None):
	"""Build or remove one generated part per eye. make(rimP, rim, centre, lift) -> (P, faces[, colours[, lift]])."""
	for side in EY.SIDES:
		role = f"{role_base}_{side}"
		ob = EY.find(session, role)
		if not wanted:
			EY.remove_object(session, ob)
			continue
		r, c = ctx["rims"][side], ctx["centre"][side]
		idx = r["idx"]
		got = make(ctx["Xs"][idx], r, c, None)
		P, faces = got[0], got[1]
		col = got[2] if len(got) > 2 else (np.tile(np.array(colour), (len(P), 1)) if colour is not None else None)
		lift = got[3] if len(got) > 3 else None
		moving = {name: O for name, O in ctx["keys"].items() if np.abs(O[idx]).max() > 0.00001}
		keys = EY.part_keys(lambda O: make(ctx["Xs"][idx] + O[idx], r, c, lift)[0], moving, P, ctx["meet"],
		                    carry=role_base != "shadow")
		keys = {name: Q for name, Q in keys.items()                      # every key that moves the rim by 0.05 mm is kept
		        if np.abs(moving[name][idx]).max() > 0.00005 or np.abs(Q - P).max() > 0.00001}
		ob = EY._ensure_mesh(session, role, f"{name_base}_{side}", ctx["head"])
		EY.set_mesh(ob, P, faces, keys, ctx["head"], col)
		assign_material(session, ob, role)


def after_seat(session, ctx):
	"""Build or update the details for the seat just made (called by eyes.after_apply)."""
	blk = EY.block(session)
	d = blk["details"]
	R, level = ctx["R"], ctx["level"]
	_lashes(session, ctx)
	_lid_margins(session, ctx)
	strength = float(np.clip(d.get("shadow", 0.6), 0.0, 1.0))
	insets = {}
	for side in EY.SIDES:
		r, c = ctx["rims"][side], ctx["centre"][side]
		rest = ctx["Xs"][r["idx"]]
		inset = inner_rim(rest, lid_edge(ctx["Xs"], ctx["head"], r, c), c)[0] - rest
		insets[side] = inset * ~r["upper"][:, None]      # the upper lid overhangs the shell: pulled in there it showed a gap
	_generated(session, ctx, "shadow", "FaceOff_EyeShadow", strength > 0.001,
	           lambda P, r, c, lift: shadow_geometry(P, r, c, R, level, strength, lift,
	                                                 next(insets[s] for s in EY.SIDES if ctx["rims"][s] is r)))
	_generated(session, ctx, "tear", "FaceOff_EyeTear", bool(d.get("tear_line")),
	           lambda P, r, c, lift: tear_geometry(P, r, c, R, level))
	_generated(session, ctx, "caruncle", "FaceOff_EyeCaruncle", bool(d.get("caruncle", True)) and level == "high",
	           lambda P, r, c, lift: caruncle_geometry(P, r, c, R, level), CARUNCLE_COLOUR)


def set_detail_level(session, level):
	"""Game or High for every part: the tear line and the caruncle mound belong to High (the caruncle is only a
	colour on the lining at Game). Rebuilds everything."""
	EY.block(session)["details"]["tear_line"] = level == "high"
	return EY.set_level(session, level)


def triangle_counts(session):
	out = {}
	for ob in EY.eye_objects(session):
		if ob.type == "MESH":
			out[ob.get(EY.PROP)] = EY.triangles(ob)
	return out


def detail_triangles(session):
	"""Triangles of the details of one head (lashes, shadow, tear line, caruncle; not eyeballs or linings)."""
	return sum(n for role, n in triangle_counts(session).items() if not role.startswith(("ball_", "lining_")))


# ---------------------------------------------------------------- materials
def _image(name):
	from . import eye_materials as EM
	return EM.image(name)


def _blended(mat, shadows=False):
	try:
		mat.surface_render_method = "BLENDED"
	except (AttributeError, TypeError):
		mat.blend_method = "BLEND"
	for attr, v in (("use_transparency_overlap", False), ("use_backface_culling", False)):
		try:
			setattr(mat, attr, v)
		except AttributeError:
			pass


MATERIAL_VERSION = 14


def _fresh(name):
	"""(material, True when its nodes have to be made): a material of this name, emptied when it was made by an
	older version of this code (a file saved earlier keeps its old materials; they must not be reused as they are)."""
	mat = bpy.data.materials.get(name)
	if mat is not None and mat.get("faceoff_version") == MATERIAL_VERSION:
		return mat, False
	if mat is None:
		mat = bpy.data.materials.new(name)
	mat.use_nodes = True
	nt = mat.node_tree
	nt.nodes.clear()
	out = nt.nodes.new("ShaderNodeOutputMaterial")
	out.location = (300, 0)
	mat["faceoff_version"] = MATERIAL_VERSION
	return mat, True


def _principled(mat):
	nt = mat.node_tree
	bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
	nt.links.new(bsdf.outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL").inputs[0])
	return bsdf


def lash_material(style, level, density=1.0, colour=(0.045, 0.030, 0.022)):
	name = f"FaceOff_EyeLashes_{style[-2:]}_{level}"
	mat, new = _fresh(name)
	if new:
		nt = mat.node_tree
		bsdf = _principled(mat)
		bsdf.inputs["Roughness"].default_value = 0.55
		bsdf.inputs["Specular IOR Level"].default_value = 0.2
		tex = nt.nodes.new("ShaderNodeTexImage")
		tex.location = (-700, 100)
		tex.image = lash_image(style)
		tex.extension = "CLIP"
		noise = nt.nodes.new("ShaderNodeTexNoise")
		noise.location = (-700, -250)
		noise.inputs["Scale"].default_value = 90.0
		uv = nt.nodes.new("ShaderNodeUVMap")
		uv.location = (-950, -250)
		sx = nt.nodes.new("ShaderNodeMapping")          # stretch the noise along the strands, so whole strands go
		sx.location = (-850, -250)
		sx.inputs["Scale"].default_value = (1.0, 0.02, 1.0)
		nt.links.new(uv.outputs[0], sx.inputs[0])
		nt.links.new(sx.outputs[0], noise.inputs["Vector"])
		keep = nt.nodes.new("ShaderNodeMath")
		keep.name = "FaceOff Density"
		keep.operation = "LESS_THAN"
		keep.location = (-450, -250)
		nt.links.new(noise.outputs[0], keep.inputs[0])
		mul = nt.nodes.new("ShaderNodeMath")
		mul.operation = "MULTIPLY"
		mul.location = (-250, -100)
		thin = nt.nodes.new("ShaderNodeMath")            # the cards are drawn heavy: thin every strand and fade its edge
		thin.operation = "POWER"
		thin.inputs[1].default_value = 1.1
		thin.location = (-450, 0)
		nt.links.new(tex.outputs["Alpha"], thin.inputs[0])
		nt.links.new(thin.outputs[0], mul.inputs[0])
		nt.links.new(keep.outputs[0], mul.inputs[1])
		solid = nt.nodes.new("ShaderNodeVertexColor")    # how solid the hairs are here: the lower lashes are fainter
		solid.layer_name = "Col"
		solid.location = (-450, -450)
		soft = nt.nodes.new("ShaderNodeMath")
		soft.operation = "MULTIPLY"
		soft.location = (-100, -100)
		nt.links.new(mul.outputs[0], soft.inputs[0])
		nt.links.new(solid.outputs["Color"], soft.inputs[1])
		# soft edges at both levels: a hard cut (Game until 14 December 2026) broke the fine hairs into black spikes and
		# dashes. The engine shaders do their own cut.
		nt.links.new(soft.outputs[0], bsdf.inputs["Alpha"])
		try:
			mat.surface_render_method = "DITHERED"
		except (AttributeError, TypeError):
			mat.blend_method = "HASHED"
	nt = mat.node_tree
	bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
	bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
	# noise is about 0.5 +- 0.2: density 1 keeps everything, 0.5 about half the strands
	nt.nodes["FaceOff Density"].inputs[1].default_value = 0.25 + 0.75 * float(np.clip(density, 0.0, 1.0)) if density < 0.999 else 2.0
	return mat


def shadow_material():
	mat, new = _fresh("FaceOff_EyeShadow")
	if new:
		nt = mat.node_tree
		out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
		tr = nt.nodes.new("ShaderNodeBsdfTransparent")     # a tinted transparent surface multiplies what is behind it
		col = nt.nodes.new("ShaderNodeVertexColor")
		col.layer_name = "Col"
		col.location = (-900, 0)
		sep = nt.nodes.new("ShaderNodeSeparateColor")
		sep.location = (-700, 0)
		nt.links.new(col.outputs["Color"], sep.inputs[0])

		def math(op, a, b, x):
			n = nt.nodes.new("ShaderNodeMath")
			n.operation = op
			n.location = (x, -200)
			for i, v in enumerate((a, b)):
				if isinstance(v, (int, float)):
					n.inputs[i].default_value = v
				else:
					nt.links.new(v, n.inputs[i])
			return n.outputs[0]
		# how far the shadow reaches in: 0.45 of the way along the lower lid and at the corners, 0.9 under the upper lid
		width = math("ADD", 0.5, math("MULTIPLY", sep.outputs[1], 0.35, -500), -350)
		fall = nt.nodes.new("ShaderNodeMapRange")
		fall.interpolation_type = "SMOOTHSTEP"
		fall.location = (-200, 0)
		nt.links.new(sep.outputs[0], fall.inputs["Value"])
		fall.inputs["From Min"].default_value = 0.0
		nt.links.new(width, fall.inputs["From Max"])
		fall.inputs["To Min"].default_value = 1.0
		fall.inputs["To Max"].default_value = 0.0
		# how dark at the rim: SHADOW_LOWER along the lower lid, SHADOW_UPPER under the upper one, times the strength
		deep = math("ADD", 1.0 - SHADOW_LOWER, math("MULTIPLY", sep.outputs[1], SHADOW_LOWER - SHADOW_UPPER, -500), -350)
		deep = math("MULTIPLY", deep, math("MULTIPLY", sep.outputs[2], 1.0 / 0.6, -500), -200)
		amount = math("MINIMUM", math("MULTIPLY", deep, fall.outputs["Result"], -50), 0.92, 50)
		tint = nt.nodes.new("ShaderNodeMix")
		tint.data_type = "RGBA"
		tint.location = (150, -200)
		nt.links.new(amount, tint.inputs[0])
		tint.inputs[6].default_value = (1.0, 1.0, 1.0, 1.0)
		tint.inputs[7].default_value = (0.0, 0.0, 0.0, 1.0)
		nt.links.new(tint.outputs[2], tr.inputs["Color"])
		nt.links.new(tr.outputs[0], out.inputs[0])
		_blended(mat)
	return mat


def tear_material():
	mat, new = _fresh("FaceOff_EyeTear")
	if new:
		bsdf = _principled(mat)
		bsdf.inputs["Base Color"].default_value = (0.9, 0.9, 0.9, 1.0)
		bsdf.inputs["Roughness"].default_value = 0.02
		bsdf.inputs["Alpha"].default_value = 0.2
		bsdf.inputs["Specular IOR Level"].default_value = 1.0
		_blended(mat)
	return mat


def caruncle_material():
	mat, new = _fresh("FaceOff_EyeCaruncle")
	if new:
		nt = mat.node_tree
		bsdf = _principled(mat)
		col = nt.nodes.new("ShaderNodeVertexColor")
		col.layer_name = "Col"
		col.location = (-300, 200)
		nt.links.new(col.outputs["Color"], bsdf.inputs["Base Color"])
		bsdf.inputs["Roughness"].default_value = 0.35
		bsdf.inputs["Coat Weight"].default_value = 0.3
		bsdf.inputs["Coat Roughness"].default_value = 0.05
	return mat


def assign_material(session, ob, role):
	blk = EY.block(session)
	if role == "lashes":
		d = blk["details"]
		mat = lash_material(ob.get("faceoff_lash_style") or d.get("lash_style") or LASH_STYLES[0], blk["level"],
		                    d.get("lash_density", 1.0))
	elif role.startswith("shadow_"):
		mat = shadow_material()
	elif role.startswith("tear_"):
		mat = tear_material()
	elif role.startswith("caruncle_"):
		mat = caruncle_material()
	else:
		return
	me = ob.data
	if len(me.materials) != 1 or me.materials[0] is not mat:
		me.materials.clear()
		me.materials.append(mat)


# ---------------------------------------------------------------- the baked picture beside the lids
# A photo's eye never lines up with the lid rim to the millimetre, so the bake lays iris, white and painted lashes on
# the skin next to the rim: a blue or white band along a lid. Face-Off has its own eyes and lashes, so the picture
# there is made skin again, in the colour the skin has a few millimetres further out.
RIM_CLEAN = {True: (0.0012, 0.0024), False: (0.0020, 0.0033)}      # upper, lid: all skin to here, untouched past here (m)
RIM_REFERENCE = (0.0034, 0.0050)          # where the skin colour is taken from (m from the rim)
RIM_PALE = (1.10, 1.25)                   # of that colour's luminance: paler than this near a rim is made skin too
RIM_BINS = 24                             # places round each rim that have a colour of their own
RIM_PINK = (0.98, 0.92, 0.91)             # the very edge of a lid is a little redder than the skin beside it
LID_BAND = (0.0012, 0.0026, 0.0065, 0.0090)     # up the upper lid from its rim (m): evened none, full, full, none
LID_LEVELS = 8                            # heights up the lid that have a colour of their own
LID_EVEN = 0.75                           # the share of a streak that is taken out


def _raster(uv, size):
	"""The pixels inside one triangle (pixel coordinates, y down): their x, y and barycentric weights."""
	lo = np.maximum(np.floor(uv.min(0)).astype(int) - 1, 0)
	hi = np.minimum(np.ceil(uv.max(0)).astype(int) + 1, [size[0] - 1, size[1] - 1])
	if (hi < lo).any():
		return None
	gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
	p = np.stack([gx.ravel() + 0.5, gy.ravel() + 0.5], 1)
	a, b, c = uv
	den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
	if abs(den) < 1e-9:
		return None
	w0 = ((b[1] - c[1]) * (p[:, 0] - c[0]) + (c[0] - b[0]) * (p[:, 1] - c[1])) / den
	w1 = ((c[1] - a[1]) * (p[:, 0] - c[0]) + (a[0] - c[0]) * (p[:, 1] - c[1])) / den
	W = np.stack([w0, w1, 1.0 - w0 - w1], 1)
	inside = (W >= -0.02).all(1)
	return gx.ravel()[inside], gy.ravel()[inside], W[inside]


def _even_lid(img, ys, xs, dist, place, upper):
	"""The lid above the upper rim is folded away while the eye is open, so a few texels of it are stretched over the
	shut lid, and what the photos left in them (brow hair, a lash, the edge of a shadow) shows as streaks down it. Up
	the lid the colour may change as it likes; along the rim it is brought near its average at that height.
	ys, xs: texels; dist: metres from the rim; place: 0..1 round the rim; upper: 1 on the upper lid."""
	a, b, c, d = LID_BAND
	k = np.clip((dist - a) / (b - a), 0.0, 1.0) * np.clip((d - dist) / (d - c), 0.0, 1.0) * upper * LID_EVEN
	m = k > 0
	if m.sum() < 200:
		return 0
	ys, xs, k = ys[m], xs[m], k[m][:, None]
	now = img[ys, xs, :3].astype(float)
	level = (dist[m] - a) / (d - a) * (LID_LEVELS - 1)
	around = place[m] * RIM_BINS - 0.5
	cell = np.rint(level).astype(int) * RIM_BINS + np.rint(around).astype(int) % RIM_BINS
	table, weight = np.zeros((LID_LEVELS * RIM_BINS, 3)), np.zeros(LID_LEVELS * RIM_BINS)
	order = np.argsort(cell, kind="stable")
	found, start = np.unique(cell[order], return_index=True)
	for at, part in zip(found, np.split(order, start[1:])):
		table[at], weight[at] = np.median(now[part], axis=0), len(part)
	table, weight = table.reshape(LID_LEVELS, RIM_BINS, 3), weight.reshape(LID_LEVELS, RIM_BINS)
	total, mass = np.zeros_like(table), np.zeros_like(weight)
	for step in range(-6, 7):              # a wide average along the rim, cells with more texels counting more
		g = np.exp(-0.5 * (step / 3.0) ** 2)
		total += g * np.roll(table * weight[..., None], step, 1)
		mass += g * np.roll(weight, step, 1)
	even = total / np.maximum(mass, 1e-9)[..., None]
	l0, a0 = np.floor(level).astype(int), np.floor(around).astype(int)
	fl, fa = (level - l0)[:, None], (around - a0)[:, None]
	sum_, share = np.zeros((len(k), 3)), np.zeros((len(k), 1))
	for l, wl in ((l0, 1.0 - fl), (np.minimum(l0 + 1, LID_LEVELS - 1), fl)):
		for j, wa in ((a0 % RIM_BINS, 1.0 - fa), ((a0 + 1) % RIM_BINS, fa)):
			w = wl * wa * (mass[l, j] > 0)[:, None]
			sum_ += w * even[l, j]
			share += w
	k = k * (share > 0)
	img[ys, xs, :3] = now * (1.0 - k) + sum_ / np.maximum(share, 1e-9) * k
	return len(ys)


def clean_rim_pixels(img, tris, uvs, Xs, rm):
	"""img: (h, w, 3 or 4) floats, top row first; tris (n, 3) head vertex indices and uvs (n, 3, 2) in 0..1 (v up).
	Changes img in place beside the two lid rims. Returns the number of pixels changed."""
	h, w = img.shape[:2]
	changed = 0
	covered = np.zeros((h, w), bool)
	done = np.zeros((h, w), bool)
	px_of = np.stack([uvs[..., 0] * w, (1.0 - uvs[..., 1]) * h], -1)
	for sd in EY.SIDES:
		r = rm[sd]
		rimP = Xs[r["idx"]]
		A, B = rimP, np.roll(rimP, -1, axis=0)
		up = r["upper"].astype(float)
		upA, upB = up, np.roll(up, -1)
		reach = RIM_REFERENCE[1] + 0.008
		mid = rimP.mean(0)
		near = np.where((np.linalg.norm(Xs[tris] - mid, axis=2) < 0.5 * np.ptp(rimP[:, 0]) + reach).any(1))[0]
		xs, ys, pos = [], [], []
		for t in near:
			got = _raster(px_of[t], (w, h))
			if got is None or not len(got[0]):
				continue
			xs.append(got[0])
			ys.append(got[1])
			pos.append(got[2] @ Xs[tris[t]])
		if not xs:
			continue
		xs, ys, pos = np.concatenate(xs), np.concatenate(ys), np.concatenate(pos)
		# the distance to the rim, and the place round it, segment by segment
		best = np.full(len(pos), np.inf)
		place = np.zeros(len(pos))
		upper = np.zeros(len(pos))
		AB = B - A
		n = len(A)
		for k in range(n):
			s = np.clip((pos - A[k]) @ AB[k] / max(float(AB[k] @ AB[k]), 1e-12), 0.0, 1.0)
			d = np.linalg.norm(pos - A[k] - s[:, None] * AB[k], axis=1)
			m = d < best
			best[m] = d[m]
			place[m] = (k + s[m]) / n
			upper[m] = upA[k] + (upB[k] - upA[k]) * s[m]
		old = img[ys, xs, :3].astype(float)
		ref = (best >= RIM_REFERENCE[0]) & (best <= RIM_REFERENCE[1])
		if ref.sum() < 50:
			continue
		colour = np.zeros((RIM_BINS, 3))
		have = np.zeros(RIM_BINS, bool)
		at = (place * RIM_BINS).astype(int) % RIM_BINS
		for b in range(RIM_BINS):
			m = ref & (at == b)
			if m.sum() >= 8:
				colour[b], have[b] = np.median(old[m], axis=0), True
		colour[~have] = np.median(old[ref], axis=0)
		colour = (np.roll(colour, 1, 0) + 2.0 * colour + np.roll(colour, -1, 0)) / 4.0
		x = place * RIM_BINS - 0.5
		i0 = np.floor(x).astype(int)
		f = (x - i0)[:, None]
		skin = colour[i0 % RIM_BINS] * (1.0 - f) + colour[(i0 + 1) % RIM_BINS] * f
		skin *= 1.0 + (np.array(RIM_PINK) - 1.0) * np.clip(1.0 - best / 0.0012, 0.0, 1.0)[:, None]
		full = RIM_CLEAN[False][0] + (RIM_CLEAN[True][0] - RIM_CLEAN[False][0]) * upper
		none = RIM_CLEAN[False][1] + (RIM_CLEAN[True][1] - RIM_CLEAN[False][1]) * upper
		k = np.clip((none - best) / (none - full), 0.0, 1.0)
		k = k * k * (3.0 - 2.0 * k)
		# a little further out, what is much paler than the skin there is the white of the eye painted onto the skin
		# (a camera a millimetre off does it, mostly at the inner corner)
		lum = np.array([0.2126, 0.7152, 0.0722])
		usual = np.minimum(skin @ lum, np.median(old[ref] @ lum))       # (a place's own colour may be the pale patch)
		pale = np.clip(((old @ lum) / np.maximum(usual, 0.02) - RIM_PALE[0]) / (RIM_PALE[1] - RIM_PALE[0]), 0.0, 1.0)
		k = np.maximum(k, pale * np.clip((RIM_REFERENCE[1] + 0.001 - best) / 0.0015, 0.0, 1.0))[:, None]
		skin *= np.minimum(1.0, 1.05 * np.maximum(usual, 0.02) / np.maximum(skin @ lum, 0.02))[:, None] ** pale[:, None]
		m = k[:, 0] > 0
		img[ys[m], xs[m], :3] = old[m] * (1.0 - k[m]) + skin[m] * k[m]
		done[ys[m], xs[m]] = True
		changed += int(m.sum())
		changed += _even_lid(img, ys, xs, best, place, np.clip(2.0 * upper - 1.0, 0.0, 1.0))
	if not changed:
		return 0
	# the rim is the edge of the picture's island: what lies just outside it is read by the renderer's filtering too
	for t in range(len(tris)):
		got = _raster(px_of[t], (w, h))
		if got is not None:
			covered[got[1], got[0]] = True
	for _ in range(max(4, w // 256)):
		for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
			src = np.roll(done, (dy, dx), (0, 1))
			grow = src & ~done & ~covered
			gy, gx = np.where(grow)
			img[gy, gx, :3] = img[(gy - dy) % h, (gx - dx) % w, :3]
			done |= grow
	return changed
