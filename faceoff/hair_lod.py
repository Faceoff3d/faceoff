# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Game-ready hair (P7-06): three levels of detail per style and three quality presets. Plain Python and numpy.

Quality presets (the proposals of the task file; the owner has not answered, see docs/hair.md):

    preset  LOD0 / LOD1 / LOD2 triangles (scalp hair)    texture
    ps2     800 / 300 / 120                              512 px (LOD2 has none: one opaque colour)
    game    3,000 / 1,200 / 300                          1024 px
    high    the whole style / 6,000 / 800                1024 px (the library keeps at most 1024 px)

Beards get 0.6 of those numbers, moustaches 0.15, eyebrows 0.25 (and no LOD2: too small to be seen from where LOD2 is
used). A style that is smaller than the budget stays as it is.

How a level is made (tools/build_hair_lods.py, once per style, stored in <style>/lods.npz):
  * LOD0 and LOD1 keep whole pieces of the style (loose cards; a sheet that is one piece is cut into small
    patches), chosen greedily so that the kept pieces cover the most of the style's outline seen from 8 directions
    for every triangle spent. The pieces are ranked once; LOD1 is the same ranking cut shorter, so LOD1 is always
    part of LOD0. Kept vertices keep their binding to the heads, so a cut level fits any head like the full style.
  * LOD2 is a closed-looking opaque shell: the outermost hair seen from the head's centre on a coarse grid of
    directions, joined into quads (a height field), bound to the heads by the nearest hair vertex plus the
    difference in that triangle's frame. It has one flat colour (the style's colour picture is not used) and no
    alpha holes.
"""
import heapq
import os

import numpy as np

from . import hair_library as L

PRESETS = ("ps2", "game", "high")
LABELS = {"ps2": "PS2", "game": "Game", "high": "High"}
LEVEL_TRIS = {"ps2": (800, 300, 120), "game": (3000, 1200, 300), "high": (None, 6000, 800)}
TEXTURE_PX = {"ps2": 512, "game": 1024, "high": 1024}
KIND_SCALE = {"scalp": 1.0, "beard": 0.6, "moustache": 0.15, "stubble": 0.15, "brows": 0.25}
NO_SHELL = ("brows",)                        # LOD2 is left out for these kinds
LOD_RANGES_M = ((0.0, 8.0), (8.0, 20.0), (20.0, 1e9))      # proposal of the task file, not yet agreed with the owner
SHELL_FILE = "shell.png"                     # in the library folder; the one flat picture every shell uses
GRID = 96                                    # silhouette grid per view
UNIT_LIMIT = 900                             # most pieces the greedy pass sees

_cache = {"lods": {}, "entry": {}}


# ---------------------------------------------------------------- budgets
def budget(preset, level, kind, source_tris):
	"""Triangles allowed for this level (None = no limit). A level never has more than the style has; LOD1 at most
	0.4 of it, LOD2 none (shell) so is not limited by it."""
	t = LEVEL_TRIS[preset][level]
	if t is None:
		return None
	t = max(int(round(t * KIND_SCALE.get(kind, 1.0))), 12)
	if level == 0:
		return min(t, source_tris)
	if level == 1:
		return min(t, max(int(source_tris * 0.4), 12))
	return t


def tris_of(loop_total):
	return np.maximum(np.asarray(loop_total, np.int64) - 2, 0)


# ---------------------------------------------------------------- pieces and their ranking
def _icosphere(level=1):
	t = (1 + 5 ** 0.5) / 2
	v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
	     (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
	f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
	     (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
	     (8, 6, 7), (9, 8, 1)]
	v = [np.array(p, float) / np.linalg.norm(p) for p in v]
	for _ in range(level):
		mid, nf = {}, []

		def m(a, b):
			k = (min(a, b), max(a, b))
			if k not in mid:
				p = v[a] + v[b]
				v.append(p / np.linalg.norm(p))
				mid[k] = len(v) - 1
			return mid[k]
		for a, b, c in f:
			ab, bc, ca = m(a, b), m(b, c), m(c, a)
			nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
		f = nf
	return np.array(v)


def build_views():
	"""The 8 directions the ranking looks from: the four sides, the top, and three high diagonals."""
	d = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (1, -1, 1), (-1, -1, 1), (0, 1, 1)]
	return np.array([np.array(x, float) / np.linalg.norm(x) for x in d])


def check_views():
	"""Eight other directions (turned 22.5 degrees about the up axis) for the silhouette test, so the ranking is not
	judged on the very views it was made from."""
	out = []
	for k in range(8):
		a = np.radians(22.5 + 45.0 * k)
		el = 0.0 if k % 2 == 0 else np.radians(35.0)
		out.append((np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)))
	return np.array(out)


def _basis(d):
	up = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
	u = np.cross(up, d)
	u /= np.linalg.norm(u)
	return u, np.cross(d, u)


def _components(loops, loop_total, n):
	"""Piece number of every face: faces that share a vertex are one piece."""
	nf = len(loop_total)
	fid = np.repeat(np.arange(nf), loop_total)
	try:
		from scipy.sparse import coo_matrix
		from scipy.sparse.csgraph import connected_components
		# bipartite graph faces + vertices
		g = coo_matrix((np.ones(len(loops)), (fid, nf + loops)), shape=(nf + n, nf + n))
		_, lab = connected_components(g, directed=False)
		_, inv = np.unique(lab[:nf], return_inverse=True)
		return inv
	except ImportError:
		pass
	parent = np.arange(n)

	def find(x):
		while parent[x] != x:
			parent[x] = parent[parent[x]]
			x = parent[x]
		return x
	start = np.concatenate([[0], np.cumsum(loop_total)[:-1]])
	for s, k in zip(start.tolist(), loop_total.tolist()):
		r = find(int(loops[s]))
		for j in range(1, k):
			q = find(int(loops[s + j]))
			if q != r:
				parent[q] = r
	root = np.array([find(int(loops[s])) for s in start.tolist()])
	_, inv = np.unique(root, return_inverse=True)
	return inv


def pieces(co, loop_total, loops):
	"""(piece id per face, number of pieces): loose parts, the big ones cut into patches by position."""
	loop_total = np.asarray(loop_total, np.int64)
	comp = _components(np.asarray(loops, np.int64), loop_total, len(co))
	nf = len(loop_total)
	start = np.concatenate([[0], np.cumsum(loop_total)[:-1]])
	cent = np.add.reduceat(co[loops], start, axis=0) / loop_total[:, None]
	tri = tris_of(loop_total)
	ncomp = int(comp.max()) + 1 if nf else 0
	if ncomp >= UNIT_LIMIT or nf == 0:
		return comp, ncomp
	ext = float(np.ptp(cent, axis=0).max()) or 1.0
	cell = ext / 6.0
	both = comp
	for _ in range(14):                     # a cell size that gives enough pieces (patches of about 24 triangles or fewer)
		key = np.floor((cent - cent.min(0)) / cell).astype(np.int64)
		kk = key[:, 0] * 1000003 + key[:, 1] * 1009 + key[:, 2]
		both = np.unique(np.stack([comp, kk], 1), axis=0, return_inverse=True)[1].ravel()
		n = int(both.max()) + 1
		if n > UNIT_LIMIT:
			cell *= 1.3
			if n < UNIT_LIMIT * 1.5:
				break
		elif tri.sum() / n > 24 and n < UNIT_LIMIT * 0.6:
			cell /= 1.4
		else:
			break
	_, inv = np.unique(both, return_inverse=True)
	return inv.ravel(), int(inv.max()) + 1


def _cells(P, views, box):
	"""Grid cells (view * GRID^2 + cell) that points P fall in, each with its 8 neighbours."""
	out = []
	lo, hi = box
	for vi, d in enumerate(views):
		u, v = _basis(d)
		x, y = P @ u, P @ v
		cx = np.clip(((x - lo[vi][0]) / (hi[vi][0] - lo[vi][0]) * (GRID - 1)).round().astype(np.int64), 0, GRID - 1)
		cy = np.clip(((y - lo[vi][1]) / (hi[vi][1] - lo[vi][1]) * (GRID - 1)).round().astype(np.int64), 0, GRID - 1)
		for dx in (-1, 0, 1):
			for dy in (-1, 0, 1):
				ax, ay = np.clip(cx + dx, 0, GRID - 1), np.clip(cy + dy, 0, GRID - 1)
				out.append(vi * GRID * GRID + ay * GRID + ax)
	return np.unique(np.concatenate(out))


def _box(co, views):
	lo, hi = [], []
	for d in views:
		u, v = _basis(d)
		x, y = co @ u, co @ v
		pad = 0.01
		lo.append((x.min() - pad, y.min() - pad))
		hi.append((x.max() + pad, y.max() + pad))
	return np.array(lo), np.array(hi)


def rank_pieces(co, loop_total, loops):
	"""Face rank per face (0 = first piece to keep) and the number of pieces."""
	co = np.asarray(co, np.float64)
	loop_total = np.asarray(loop_total, np.int64)
	loops = np.asarray(loops, np.int64)
	pid, n = pieces(co, loop_total, loops)
	tri = tris_of(loop_total)
	views = build_views()
	box = _box(co, views)
	fid = np.repeat(np.arange(len(loop_total)), loop_total)
	order = np.argsort(pid[fid], kind="stable")
	pts_piece = pid[fid][order]
	pts = co[loops][order]
	bounds = np.searchsorted(pts_piece, np.arange(n + 1))
	cells = [_cells(pts[bounds[i]:bounds[i + 1]], views, box) for i in range(n)]
	ptris = np.bincount(pid, weights=tri, minlength=n)
	covered = np.zeros(len(views) * GRID * GRID, bool)
	heap = [(-len(c) / max(ptris[i], 1.0), i) for i, c in enumerate(cells)]
	heapq.heapify(heap)
	rank = np.full(n, -1, np.int64)
	k = 0
	rest = []
	while heap:
		g, i = heapq.heappop(heap)
		gain = int((~covered[cells[i]]).sum())
		new = -gain / max(ptris[i], 1.0)
		if gain == 0:
			rest.append(i)
			continue
		if heap and new > heap[0][0] + 1e-12:
			heapq.heappush(heap, (new, i))
			continue
		rank[i] = k
		k += 1
		covered[cells[i]] = True
	for i in sorted(rest, key=lambda j: -ptris[j]):
		rank[i] = k
		k += 1
	return rank[pid].astype(np.int32), n


def under_first(face_rank, n_under):
	"""The ranking with the first n_under faces (a grown style's under-layer, hair.json geometry.under_faces) ahead of
	every card, each part keeping its own order: a cut level keeps the scalp covered before it keeps cards."""
	face_rank = np.asarray(face_rank, np.int64)
	if not n_under or n_under >= len(face_rank):
		return face_rank.astype(np.int32)
	under = np.unique(face_rank[:n_under])
	cards = np.setdiff1d(np.unique(face_rank[n_under:]), under)
	new = np.empty(int(face_rank.max()) + 1, np.int64)
	new[under] = np.arange(len(under))
	new[cards] = len(under) + np.arange(len(cards))
	return new[face_rank].astype(np.int32)


def keep_count(face_rank, loop_total, max_tris):
	"""How many pieces (by rank) fit in max_tris triangles; at least the first one. None = all."""
	tri = tris_of(loop_total)
	per = np.bincount(face_rank, weights=tri)
	if max_tris is None:
		return len(per)
	cum = np.cumsum(per)
	return max(int(np.searchsorted(cum, max_tris, side="right")), 1)


def silhouette_cover(co, loop_total, loops, keep_faces, views=None):
	"""Share (0..1) of the cells the whole style covers, seen from `views` (the 8 check views by default), that the
	faces in keep_faces (bool per face) still cover. Both are drawn the same way (face corners and a one-cell
	margin), so a style compared with itself gives 1."""
	views = check_views() if views is None else views
	co = np.asarray(co, np.float64)
	loops = np.asarray(loops, np.int64)
	loop_total = np.asarray(loop_total, np.int64)
	box = _box(co, views)
	fid = np.repeat(np.arange(len(loop_total)), loop_total)
	full = _cells(co[loops], views, box)
	part = _cells(co[loops[keep_faces[fid]]], views, box) if keep_faces.any() else np.zeros(0, np.int64)
	return float(np.isin(full, part).sum()) / max(len(full), 1)


# ---------------------------------------------------------------- the shell (LOD2)
def shell_centre(kind, co, head_co):
	"""A point inside the head the shell is seen from."""
	head_co = np.asarray(head_co, float)
	top = head_co[:, 2].max()
	hc = head_co[head_co[:, 2] > top - 0.18].mean(0)
	if kind == "scalp":
		return np.array([hc[0], hc[1], top - 0.11])
	return np.array([hc[0], hc[1], float(np.clip(np.asarray(co)[:, 2].mean() + 0.02, top - 0.24, top - 0.04))])


RESOLUTIONS = ((24, 12), (20, 10), (16, 8), (14, 7), (12, 6), (10, 5), (8, 4), (6, 3), (5, 3), (4, 2))


def make_shell(co, centre, max_tris):
	"""The outermost hair seen from `centre` as a height field. Returns dict(co, loop_total, loops, uv, hair_t) or None
	when nothing is there. The grid is the finest of RESOLUTIONS that keeps within max_tris."""
	d = np.asarray(co, float) - centre
	r = np.linalg.norm(d, axis=1)
	ok = r > 1e-4
	d, r = d[ok], r[ok]
	if not len(r):
		return None
	az = np.arctan2(d[:, 0], -d[:, 1])
	el = np.arcsin(np.clip(d[:, 2] / r, -1, 1))
	lo, hi = np.radians(-75.0), np.radians(85.0)
	for naz, nel in RESOLUTIONS:
		ci = np.arange(naz) * (2 * np.pi / naz)
		cj = lo + (hi - lo) * np.arange(nel + 1) / nel
		radius = np.full((naz, nel + 1), np.nan)
		wa, we = 2 * np.pi / naz * 0.75, (hi - lo) / nel * 0.75
		for i in range(naz):
			da = np.abs((az - ci[i] + np.pi) % (2 * np.pi) - np.pi)
			for j in range(nel + 1):
				sel = (da * np.cos(cj[j]) <= wa) & (np.abs(el - cj[j]) <= we)
				if sel.any():
					radius[i, j] = r[sel].max()
		quad = np.zeros((naz, nel), bool)
		for i in range(naz):
			i2 = (i + 1) % naz
			quad[i] = np.isfinite(radius[i, :-1]) & np.isfinite(radius[i, 1:]) & np.isfinite(radius[i2, :-1]) \
				& np.isfinite(radius[i2, 1:])
		if quad.sum() * 2 <= max_tris and quad.any():
			break
	else:
		return None
	if not quad.any():
		return None
	use = {}
	co_out, uv_c = [], []

	def vert(i, j):
		i %= naz
		if (i, j) not in use:
			use[(i, j)] = len(co_out)
			dirn = np.array([np.sin(ci[i]) * np.cos(cj[j]), -np.cos(ci[i]) * np.cos(cj[j]), np.sin(cj[j])])
			co_out.append(centre + dirn * radius[i, j])
			uv_c.append((ci[i] / (2 * np.pi), j / nel))
		return use[(i, j)]
	loops, uv = [], []
	for i in range(naz):
		for j in range(nel):
			if quad[i, j]:
				q = [vert(i, j), vert(i + 1, j), vert(i + 1, j + 1), vert(i, j + 1)]
				loops += q
				uvq = [(i / naz, j / nel), ((i + 1) / naz, j / nel), ((i + 1) / naz, (j + 1) / nel), (i / naz, (j + 1) / nel)]
				uv += uvq
	co_out = np.array(co_out)
	rr = np.linalg.norm(co_out - centre, axis=1)
	t = (rr - rr.min()) / max(np.ptp(rr), 1e-9)
	return {"co": co_out.astype(np.float32), "loop_total": np.full(len(loops) // 4, 4, np.int32),
	        "loops": np.array(loops, np.int32), "uv": np.array(uv, np.float32), "hair_t": t.astype(np.float32)}


def bind_shell(shell, src_co, src_binds, head_co, head_tris, vmaps):
	"""Bindings for the shell: each shell vertex takes the binding of the nearest hair vertex and adds the difference
	between the two in that triangle's frame. src_binds: {"male": bind, "female": bind} (MakeHuman indices);
	head_co, head_tris: the male default head (default-head indices); vmaps: {"male": MH index -> default-head index
	of the male head}."""
	P = shell["co"].astype(float)
	S = np.asarray(src_co, float)
	d2 = ((P[:, None, :] - S[None, :, :]) ** 2).sum(2) if len(S) * len(P) < 4_000_000 else None
	if d2 is not None:
		near = d2.argmin(1)
	else:
		near = np.empty(len(P), np.int64)
		for i in range(0, len(P), 64):
			near[i:i + 64] = ((P[i:i + 64, None, :] - S[None, :, :]) ** 2).sum(2).argmin(1)
	bm = src_binds["male"]
	tri = vmaps["male"][bm["tri"][near]]
	a, b, c, n, t, bt, s = L.frames(head_co, tri)
	dv = P - S[near]
	delta = np.stack([(dv * n).sum(1), (dv * t).sum(1), (dv * bt).sum(1)], 1) / s[:, None]
	out = {}
	for kind, bind in src_binds.items():
		out[kind] = {"tri": bind["tri"][near], "bary": bind["bary"][near], "offset": bind["offset"][near] + delta}
	return out


# ---------------------------------------------------------------- reading a style's levels
def load_lods(entry):
	"""The stored levels of a style (<style>/lods.npz) as a dict, or None when it has none."""
	d = entry.get("_dir")
	if not d:
		return None
	key = (entry["id"], d)
	if key in _cache["lods"]:
		return _cache["lods"][key]
	path = os.path.join(d, "lods.npz")
	data = None
	if os.path.isfile(path):
		with np.load(path) as z:
			data = {k: z[k] for k in z.files}
	_cache["lods"][key] = data
	return data


def forget():
	_cache["lods"].clear()
	_cache["entry"].clear()


def has_lods(entry):
	return load_lods(entry) is not None


def _subset(mesh, binds, keep):
	"""Mesh and bindings of the faces in `keep` (bool per face), vertices renumbered."""
	lt = mesh["loop_total"]
	loop_keep = np.repeat(keep, lt)
	loops = mesh["loops"][loop_keep]
	used = np.unique(loops)
	remap = np.full(len(mesh["co"]), -1, np.int64)
	remap[used] = np.arange(len(used))
	m = {"co": mesh["co"][used], "loop_total": lt[keep], "loops": remap[loops].astype(np.int32),
	     "uv": mesh["uv"][loop_keep], "hair_t": mesh["hair_t"][used]}
	b = {k: {"tri": v["tri"][used], "bary": v["bary"][used], "offset": v["offset"][used], "head": v["head"],
	         "format": v["format"]} for k, v in binds.items()}
	return m, b


def level_arrays(entry, preset, level):
	"""(mesh, binds) of one level, or None when the style has no such level (no stored file, or eyebrows at LOD2).
	High LOD0 is the style itself and comes back as None too: use the entry as it is."""
	data = load_lods(entry)
	if data is None:
		return None
	kind = entry["kind"]
	mesh = L.load_mesh(entry)
	binds = {k: L.load_bind(entry, k) for k in L.HEAD_KINDS}
	src_tris = int(tris_of(mesh["loop_total"]).sum())
	if level == 2:
		if f"{preset}_co" not in data:
			return None
		m = {k: data[f"{preset}_{k}"] for k in ("co", "loop_total", "loops", "uv", "hair_t")}
		b = {k: {"tri": data[f"{preset}_{k}_tri"].astype(np.int64), "bary": data[f"{preset}_{k}_bary"].astype(np.float64),
		         "offset": data[f"{preset}_{k}_offset"].astype(np.float64), "head": k, "format": L.FORMAT}
		     for k in L.HEAD_KINDS}
		return m, b
	cap = budget(preset, level, kind, src_tris)
	if cap is None or cap >= src_tris:
		return None
	k = keep_count(data["face_rank"], mesh["loop_total"], cap)
	keep = data["face_rank"] < k
	return _subset(mesh, binds, keep)


def lod_entry(entry, quality="high", lod=0):
	"""The entry to build and fit for a quality preset and a level: the style's own entry for High LOD0 (and for
	any style that has no stored levels), else a copy that carries its own mesh and bindings in memory and is told
	apart by "_lod". Textures: the 512 px copies for PS2, the flat shell picture for LOD2."""
	quality = quality if quality in PRESETS else "high"
	lod = int(lod)
	if quality == "high" and lod == 0:
		return entry
	key = (entry["id"], entry.get("_dir"), quality, lod)
	if key in _cache["entry"]:
		return _cache["entry"][key]
	got = level_arrays(entry, quality, lod) if load_lods(entry) is not None else None
	out = entry
	if got is not None:
		mesh, binds = got
		out = dict(entry)
		out["_mesh"], out["_binds"], out["_lod"] = mesh, binds, f"{quality}{lod}"
		out["geometry"] = dict(entry["geometry"], vertices=len(mesh["co"]),
		                       triangles=int(tris_of(mesh["loop_total"]).sum()))
		mat = dict(entry["material"])
		if lod == 2:
			mat["diffuse"] = mat["strand"] = "../" + SHELL_FILE
			mat["flat"] = True
		elif quality == "ps2" and os.path.isfile(os.path.join(entry["_dir"], "textures", "ps2", "strand.png")):
			mat["diffuse"], mat["strand"] = "textures/ps2/diffuse.png", "textures/ps2/strand.png"
		out["material"] = mat
	elif lod == 0 and quality != "high":
		out = entry                  # style smaller than the budget: LOD0 is the style, textures aside
		if quality == "ps2" and os.path.isfile(os.path.join(entry["_dir"], "textures", "ps2", "strand.png")):
			out = dict(entry)
			mat = dict(entry["material"])
			mat["diffuse"], mat["strand"] = "textures/ps2/diffuse.png", "textures/ps2/strand.png"
			out["material"] = mat
			out["_lod"] = f"{quality}{lod}"
	_cache["entry"][key] = out
	return out


def summary(entry, quality):
	"""(LOD0, LOD1, LOD2 triangle counts or None, texture px) for the picker's line."""
	quality = quality if quality in PRESETS else "high"
	n = []
	for lv in range(3):
		e = lod_entry(entry, quality, lv)
		if lv == 2 and e is entry:
			n.append(None)
		else:
			n.append(int(e["geometry"]["triangles"]))
	px = int(entry.get("lods", {}).get(quality, {}).get("texture_px") or TEXTURE_PX[quality])
	return n, px
