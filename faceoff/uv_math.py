# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off UV layouts, the arithmetic that needs no Blender (numpy only): uvlayouts.py calls it with the mesh's
arrays, and the tests call it with made-up meshes.

  distance_from   how far every vertex is from one vertex, measured along the surface (along the mesh's edges)
  spherical_uv    the Spherical layout: longitude around the head, and down the picture the distance from the crown
                  ALONG THE SKIN

Why not latitude. The first Spherical layout took the angle of each point as seen from the middle of the head.
From there the underside of the chin, the front of the neck and the shoulders lie in the same directions, so
they were given the same place in the picture: the neck and shoulders showed the stubble under the jaw, smeared
(the judge of phase 3, "spherical smear"). The distance from the crown along the skin grows all the way down a
head, over the chin, in under it and down the neck, so no two rings of skin share a row of the picture.
"""
import heapq

import numpy as np

HEAD_REACH = 0.42       # metres from the crown along the skin that keep their full share of the picture (a head and its neck)
TAIL = 0.10             # everything further (shoulders, a whole body) is pressed into this much more
POLE = 0.003            # metres from the upright axis: a vertex nearer than this has no longitude of its own


def distance_from(n_verts, edges, lengths, source, smooth=3):
	"""Distance of every vertex from `source` along the mesh's edges (Dijkstra), evened out a little because a path
	along edges zigzags. edges (E, 2) vertex numbers, lengths (E,). Vertices that cannot be reached get inf."""
	edges = np.asarray(edges, np.int64)
	lengths = np.asarray(lengths, np.float64)
	order = np.argsort(np.concatenate([edges[:, 0], edges[:, 1]]), kind="stable")
	a = np.concatenate([edges[:, 0], edges[:, 1]])[order]
	b = np.concatenate([edges[:, 1], edges[:, 0]])[order]
	w = np.concatenate([lengths, lengths])[order]
	start = np.searchsorted(a, np.arange(n_verts + 1))
	b_l, w_l, start_l = b.tolist(), w.tolist(), start.tolist()
	dist = [float("inf")] * n_verts
	dist[source] = 0.0
	heap = [(0.0, int(source))]
	while heap:
		d, v = heapq.heappop(heap)
		if d > dist[v]:
			continue
		for k in range(start_l[v], start_l[v + 1]):
			o, nd = b_l[k], d + w_l[k]
			if nd < dist[o]:
				dist[o] = nd
				heapq.heappush(heap, (nd, o))
	g = np.array(dist)
	ok = np.isfinite(g)
	both = ok[edges[:, 0]] & ok[edges[:, 1]]
	e = edges[both]
	for _ in range(smooth):
		s = np.zeros(n_verts)
		n = np.zeros(n_verts)
		gz = np.where(ok, g, 0.0)
		np.add.at(s, e[:, 0], gz[e[:, 1]])
		np.add.at(s, e[:, 1], gz[e[:, 0]])
		np.add.at(n, e[:, 0], 1)
		np.add.at(n, e[:, 1], 1)
		g = np.where(ok & (n > 0), 0.5 * g + 0.5 * s / np.maximum(n, 1), g)
		g[source] = 0.0
	return g


def spherical_uv(co, loop_vert, poly_start, poly_total, edges, centre):
	"""The Spherical layout, before it is fitted into the picture.
	co (V, 3) vertex positions (the head faces -Y, up is +Z); loop_vert (L,) each loop's vertex; poly_start,
	poly_total (P,) each polygon's loops; edges (E, 2); centre (3,) the middle of the head.
	Returns (uv (L, 2), number of polygons that had to be closed up because the upright axis passes through them).

	u  the longitude around the upright axis through the middle of the head, the face in the middle, the cut down
	   the back. A polygon across the cut is moved whole to the right-hand edge.
	v  1 at the crown, falling with the distance from the crown along the skin; beyond HEAD_REACH the rest of the
	   mesh is pressed into a short tail, so a head that comes with a whole body still gets most of the picture."""
	co = np.asarray(co, np.float64)
	loop_vert = np.asarray(loop_vert, np.int64)
	poly_start = np.asarray(poly_start, np.int64)
	poly_total = np.asarray(poly_total, np.int64)
	edges = np.asarray(edges, np.int64)
	centre = np.asarray(centre, np.float64)
	d = co - centre
	radius = np.hypot(d[:, 0], d[:, 1])
	# the crown: the highest vertex close to the axis
	near = np.where(radius < max(0.02, 2.5 * float(np.sort(radius)[min(len(radius) - 1, 8)])))[0]
	crown = int(near[np.argmax(co[near, 2])])
	lengths = np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1)
	g = distance_from(len(co), edges, lengths, crown)
	lost = ~np.isfinite(g)
	if lost.any():       # a loose part (an eyeball, teeth): by its angle from the crown, as if on a ball
		r = np.maximum(np.linalg.norm(d[lost], axis=1), 1e-9)
		ball = float(np.median(np.linalg.norm(d[~lost], axis=1))) if (~lost).any() else 0.1
		g[lost] = np.arccos(np.clip(d[lost, 2] / r, -1, 1)) * ball
	g = np.where(g < HEAD_REACH, g, HEAD_REACH + TAIL * (1 - np.exp(-(g - HEAD_REACH) / TAIL)))
	v = 1.0 - g[loop_vert] / max(float(g.max()), 1e-9)
	u = np.arctan2(d[loop_vert, 0], -d[loop_vert, 1]) / (2 * np.pi) + 0.5        # the front of the head in the middle
	lp = np.repeat(np.arange(len(poly_start)), poly_total)
	# a vertex on the axis has no longitude: in each polygon it takes the middle of that polygon's other corners
	on_axis = radius[loop_vert] < POLE
	for p in np.unique(lp[on_axis]):
		sl = slice(int(poly_start[p]), int(poly_start[p] + poly_total[p]))
		rest = ~on_axis[sl]
		if rest.any():
			ang = u[sl][rest] * 2 * np.pi
			mid = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi) % 1.0
			u[sl] = np.where(rest, u[sl], mid)
	# how often each polygon winds round the axis: once means the axis passes through it (the crown's own polygon)
	nxt = np.arange(len(u)) + 1
	nxt[poly_start + poly_total - 1] = poly_start
	step = (u[nxt] - u + 0.5) % 1.0 - 0.5
	wind = np.rint(np.add.reduceat(step, poly_start)).astype(np.int64)
	closed = wind != 0
	if closed.any():     # it cannot be laid flat in this layout: it is closed up to a point, so it covers no texel
		first = poly_start[lp]
		shut = closed[lp]
		u = np.where(shut, u[first], u)
		v = np.where(shut, v[first], v)
	umin = np.minimum.reduceat(u, poly_start)
	umax = np.maximum.reduceat(u, poly_start)
	across = (umax - umin > 0.5)[lp]
	u = np.where(across & (u < 0.5), u + 1.0, u)
	return np.stack([u, v], 1), int(closed.sum())


def flipped_share(uv, poly_start, poly_total):
	"""The share of polygons that lie the other way up in a layout than most do (or have no area at all): where a
	layout folds back over itself, the folded part is turned over. 0 for a layout that never overlaps itself."""
	uv = np.asarray(uv, np.float64)
	poly_start = np.asarray(poly_start, np.int64)
	nxt = np.arange(len(uv)) + 1
	nxt[poly_start + np.asarray(poly_total, np.int64) - 1] = poly_start
	area = 0.5 * np.add.reduceat(uv[:, 0] * uv[nxt, 1] - uv[nxt, 0] * uv[:, 1], poly_start)
	sign = np.sign(np.median(area))
	return float((area * sign <= 1e-12).mean())
