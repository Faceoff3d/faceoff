# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off visibility (inside Blender): which vertices of a head can be seen from outside.

A mouth cavity, the inside of the nostrils and other hidden parts of a mesh must never carry one of the
solver's control points: nothing in a photo holds such a point in place, so it acts as an invisible lever and
folds the face around it. engine.basis() therefore lets only visible vertices host control points
(setting "controls_visible_only"); hidden vertices are not deleted and still move, following the visible
control points nearest to them.

The test: cast rays from the vertex in every direction. A vertex on the outside of a head sees open sky over
about half of them. A vertex is hidden when almost every ray hits the mesh again.

    hidden_vertices(coords, polygons, candidates)   -> indices of the hidden vertices among candidates
    visible_vertices(coords, polygons, candidates)  -> one flag per vertex, False where hidden

metrics.inside_vertices (the mouth-cavity count of a head) and tools/build_default_heads.py use the same test.
"""
import math

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

RAYS = 96          # directions tried per vertex, spread evenly over the sphere
CLOSED = 0.80      # hidden when this share of them hits the mesh
START = 0.002      # metres off the vertex before the ray starts, so it does not hit its own faces
REACH = 1.0        # metres a ray travels


def directions(rays=RAYS):
	"""Unit vectors spread evenly over the sphere (a golden-angle spiral); always the same, so results repeat."""
	golden = math.pi * (3 - math.sqrt(5))
	out = []
	for i in range(rays):
		y = 1 - 2 * (i + 0.5) / rays
		r = math.sqrt(1 - y * y)
		out.append(Vector((math.cos(golden * i) * r, y, math.sin(golden * i) * r)))
	return out


def hidden_vertices(coords, polygons, candidates=None, rays=RAYS, closed=CLOSED):
	"""Indices (sorted) of the vertices that cannot be seen from outside the mesh.
	coords (n, 3): vertex positions; polygons: a vertex-index tuple per face; candidates: the vertex indices
	to test (default all). Every face of the mesh blocks rays, whichever vertices are tested."""
	verts = [Vector((float(c[0]), float(c[1]), float(c[2]))) for c in coords]
	bvh = BVHTree.FromPolygons(verts, [tuple(p) for p in polygons])
	dirs = directions(rays)
	need = closed * rays
	give_up = rays - need          # this many misses and the vertex can no longer be hidden
	out = []
	for i in (range(len(verts)) if candidates is None else candidates):
		co = verts[int(i)]
		hits = misses = 0
		for d in dirs:
			if bvh.ray_cast(co + d * START, d, REACH)[0] is not None:
				hits += 1
			else:
				misses += 1
				if misses > give_up:
					break
		if hits >= need:
			out.append(int(i))
	return np.array(sorted(out), int)


def visible_vertices(coords, polygons, candidates=None, rays=RAYS, closed=CLOSED):
	"""One flag per vertex: False where the vertex is hidden inside the mesh. Vertices not among candidates
	are not tested and count as visible."""
	mask = np.ones(len(coords), bool)
	mask[hidden_vertices(coords, polygons, candidates, rays, closed)] = False
	return mask
