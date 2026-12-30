# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Where the parts of the face are on a head mesh (P1-02): eyelids, nostrils, mouth, nose, forehead, chin and jaw,
cheeks. Plain numpy, no Blender: head_model.py hands over positions and faces and gets one mask per part back.

Everything is read from the mesh itself. A head like Face-Off's default heads is open at the eyes, the mouth and
the nostrils, so its open edges form five rings above the chin: one across the middle (the mouth) and two mirrored
pairs (the eyes above, the nostrils below). Those rings are the landmarks; the parts are measured from them, in
units of the distance between the eyes, so the male and the female head and a head of another size get the same
parts. A mesh without exactly those openings (a closed head, a body with other holes) gets no derived parts:
`regions` returns None and the panel says so.

The seven parts never overlap and together cover every vertex of the front of the head (what is left when the
neck, the back of the head and the ears are taken away), so every vertex of the head belongs to a switch.
"""
import heapq

import numpy as np

DERIVED = ("eyelids", "nostrils", "mouth", "nose", "forehead", "chin", "cheeks")

EYELID_REACH = 0.19          # all in units of the distance between the centres of the eye openings (about 64 mm)
LIP_REACH = 0.26
BROW_LINE = 0.28             # the forehead starts this far above the top of the eye openings
NOSE_BASE = 0.06             # the nose starts this far below the nostril openings
NOSE_WING = 0.14             # how far the wings of the nose reach beyond the nostril openings
NOSE_BRIDGE = 0.55           # the bridge between the eyes: this share of the gap between the inner eye corners


def boundary_loops(faces):
	"""The rings of open edges of a mesh, each as a sorted array of vertex numbers. faces: one tuple of vertex
	numbers per face."""
	count = {}
	for f in faces:
		m = len(f)
		for i in range(m):
			a, b = f[i], f[(i + 1) % m]
			e = (a, b) if a < b else (b, a)
			count[e] = count.get(e, 0) + 1
	link = {}
	for (a, b), c in count.items():
		if c == 1:
			link.setdefault(a, []).append(b)
			link.setdefault(b, []).append(a)
	loops, seen = [], set()
	for start in sorted(link):
		if start in seen:
			continue
		ring, stack = [], [start]
		seen.add(start)
		while stack:
			v = stack.pop()
			ring.append(v)
			for w in link[v]:
				if w not in seen:
					seen.add(w)
					stack.append(w)
		loops.append(np.array(sorted(ring), int))
	return loops


def openings(X, faces, chin_z):
	"""{"eye_l", "eye_r", "mouth", "nostril_l", "nostril_r"}: the vertex numbers round each opening of the face,
	or None when the mesh above the chin does not have exactly a mouth, two eyes and two nostrils. Left and right
	are the mesh's own -x and +x."""
	head = X[X[:, 2] > chin_z]
	if not len(head):
		return None
	mid = float(np.median(head[:, 0]))
	across, sides = [], []
	for ring in boundary_loops(faces):
		P = X[ring]
		if P[:, 2].mean() <= chin_z:
			continue                                   # the open end of the neck, or anything on a body
		if P[:, 0].min() < mid < P[:, 0].max():
			across.append(ring)
		else:
			sides.append(ring)
	if len(across) != 1 or len(sides) != 4:
		return None
	sides.sort(key=lambda r: -float(X[r, 2].mean()))
	pairs = []
	for a, b in (sides[:2], sides[2:]):
		ca, cb = X[a].mean(0), X[b].mean(0)
		if (ca[0] - mid) * (cb[0] - mid) >= 0:         # both on one side: not a mirrored pair
			return None
		pairs.append((a, b) if ca[0] < cb[0] else (b, a))
	(eye_l, eye_r), (nos_l, nos_r) = pairs
	mouth = across[0]
	if not (X[eye_l, 2].mean() > X[nos_l, 2].mean() > X[mouth, 2].mean()):
		return None
	return {"eye_l": eye_l, "eye_r": eye_r, "mouth": mouth, "nostril_l": nos_l, "nostril_r": nos_r, "mid_x": mid}


def _edges(faces):
	out = set()
	for f in faces:
		m = len(f)
		for i in range(m):
			a, b = f[i], f[(i + 1) % m]
			out.add((a, b) if a < b else (b, a))
	return out


def surface_distance(X, faces, sources, reach):
	"""For every vertex the distance along the mesh's edges to the nearest of `sources` (infinite beyond `reach`)."""
	near = {}
	for a, b in _edges(faces):
		d = float(np.linalg.norm(X[a] - X[b]))
		near.setdefault(a, []).append((b, d))
		near.setdefault(b, []).append((a, d))
	dist = np.full(len(X), np.inf)
	heap = [(0.0, int(s)) for s in sources]
	for _, s in heap:
		dist[s] = 0.0
	heapq.heapify(heap)
	while heap:
		d, v = heapq.heappop(heap)
		if d > dist[v]:
			continue
		for w, e in near.get(v, ()):
			nd = d + e
			if nd < dist[w] and nd <= reach:
				dist[w] = nd
				heapq.heappush(heap, (nd, w))
	return dist


def regions(X, faces, chin_z, front):
	"""{part: bool mask over the vertices} for the seven derived parts, or None when the openings are not found.
	X: rest positions, +z up, the face looking along -y. front: the vertices that are not neck, back of head or
	ears (the derived parts only ever take these, so the three older parts keep theirs)."""
	op = openings(X, faces, chin_z)
	if op is None:
		return None
	front = np.asarray(front, bool)
	mid = op["mid_x"]
	eyes = np.concatenate([op["eye_l"], op["eye_r"]])
	nostrils = np.concatenate([op["nostril_l"], op["nostril_r"]])
	D = float(np.linalg.norm(X[op["eye_l"]].mean(0) - X[op["eye_r"]].mean(0)))
	if D <= 0:
		return None
	x, z = np.abs(X[:, 0] - mid), X[:, 2]
	left = np.ones(len(X), bool)
	out = {}

	def take(name, mask):
		out[name] = mask & front & left
		left[out[name]] = False

	ring = np.zeros(len(X), bool)                      # the nostril rims: the open edge and the vertices next to it
	ring[nostrils] = True
	rim = set(int(i) for i in nostrils)
	for a, b in _edges(faces):
		if a in rim or b in rim:
			ring[a] = ring[b] = True
	take("nostrils", ring)
	take("eyelids", surface_distance(X, faces, eyes, EYELID_REACH * D) < np.inf)

	mouth_z = float(X[op["mouth"], 2].mean())
	nose_lo = float(X[nostrils, 2].min()) - NOSE_BASE * D
	nose_mid = float(X[nostrils, 2].max())
	eye_z = float(X[eyes, 2].mean())
	wing = float(np.abs(X[nostrils, 0] - mid).max()) + NOSE_WING * D
	bridge = float(np.abs(X[eyes, 0] - mid).min()) * NOSE_BRIDGE
	lips = surface_distance(X, faces, op["mouth"], LIP_REACH * D) < np.inf
	philtrum = (x < wing) & (z > mouth_z) & (z < nose_lo)
	take("mouth", lips | philtrum)

	t = np.clip((z - nose_mid) / max(eye_z - nose_mid, 1e-9), 0.0, 1.0)
	take("nose", (z >= nose_lo) & (z <= eye_z) & (x < wing + (bridge - wing) * t))
	take("forehead", z > float(X[eyes, 2].max()) + BROW_LINE * D)
	take("chin", z < mouth_z)
	take("cheeks", np.ones(len(X), bool))
	return out

