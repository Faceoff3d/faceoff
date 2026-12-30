# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Fitting library hair to a head (P7-03): our own barycentric binding, a clearance pass, and shape keys.

Every library style carries a binding to each default head (faceoff/hair_library.py): per hair vertex a head
triangle (by MakeHuman index), barycentric weights and an offset in the triangle's frame divided by the triangle's
mean edge length. Rebuilding from the head's vertex positions puts the hair back on the surface wherever the head
moves, and the offset grows and shrinks with the head.

Heads, by head_kind():
    "male", "female"    Face-Off's default heads: their own binding through mh_index_<kind>.json (or a mesh point
                        attribute "mh_index", which wins)
    "hm08"              a full MakeHuman mesh (13380 or 19158 vertices, vertex i is MakeHuman vertex i): the male
                        binding through the identity map
    "other"             any other mesh (an MPFB character whose delete groups were applied, a scan, a remesh):
                        the fallback below

Fallback for "other" heads (a simplification of the plan's wrap, P7-03 step 2): the style is placed on the male
default head (faceoff/data/hair/head_male.npz), the male head is laid on the other head by a similarity transform
(scale, turn, move) found by matching the upper head (above the nose: scalp, brow, ears) with iterative closest
points, and each hair vertex is then bound again to the other head: its foot point on the male head is moved to the
nearest point of the other head's surface and the hair keeps its height above the scalp. Limits: no non-rigid wrap,
so on a skull of a quite different shape the hair follows only through that nearest-surface step (it slides along
the scalp rather than stretching with it); long hair below the head is carried by whatever surface is nearest; a
head that does not face -Y with its top up will align badly. The clearance pass removes what pokes through.

Clearance: every hair vertex closer to the head than fit.clearance_mm (1.5 mm), or inside it, is moved out along the
nearest triangle's normal to that distance, a few passes for creases. Points whose nearest head point lies on an open
edge (the neck cut, the eye and mouth openings) count as outside and are left alone.

Hair objects are never followers of the control-point field: engine.apply calls after_apply(session), which writes
each hair object's FaceOff key from the head's FaceOff key through the binding.
"""
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import engine as E
from . import hair_library as L
from . import shape_keys as SK

HM08_COUNTS = (13380, 19158)
MH_COUNT = 19158
PROP = "faceoff_hair"
SKIP_KEYS = (E.KEY, E.OLD_KEY)
_cache = {"bind": {}, "tris": {}, "align": {}, "male": None, "scratch": {}}


def log(*a):
	print("[Face-Off hair]", *a, flush=True)


def forget():
	for name, _ in _cache["scratch"].values():
		me = bpy.data.meshes.get(name)
		if me is not None and me.get("faceoff_sig"):
			bpy.data.meshes.remove(me)
	for v in _cache.values():
		if isinstance(v, dict):
			v.clear()
	_cache["male"] = None


# ---------------------------------------------------------------- heads
def _attr_index(ob):
	a = ob.data.attributes.get("mh_index") if ob and ob.type == "MESH" else None
	if a is None or a.domain != "POINT" or a.data_type != "INT":
		return None
	v = np.empty(len(ob.data.vertices), np.int64)
	a.data.foreach_get("value", v)
	return v


def _default_kind(ob):
	k = ob.get("faceoff_default_head") or ob.get("facefit_default_head")
	return k if k in L.HEAD_KINDS else None


def head_kind(ob):
	""""male"/"female" (a default head), "hm08" (a MakeHuman mesh, identity) or "other"."""
	n = len(ob.data.vertices)
	k = _default_kind(ob)
	if _attr_index(ob) is not None:
		return k or "hm08"
	if k:
		try:
			if len(L.mh_index(k)) == n:
				return k
		except OSError:
			pass
	if n in HM08_COUNTS:
		return "hm08"
	return "other"


def mh_of(ob):
	"""MakeHuman index of every head vertex (None for "other" heads)."""
	v = _attr_index(ob)
	if v is not None:
		return v
	kind = head_kind(ob)
	if kind in L.HEAD_KINDS:
		return L.mh_index(kind)
	if kind == "hm08":
		return np.arange(len(ob.data.vertices))
	return None


def index_map(ob):
	"""MakeHuman index -> vertex index of this head (-1 where the head has no such vertex)."""
	mh = mh_of(ob)
	out = np.full(MH_COUNT, -1, np.int64)
	if mh is not None:
		ok = (mh >= 0) & (mh < MH_COUNT)
		out[mh[ok]] = np.nonzero(ok)[0]
	return out


def head_tris(ob):
	"""The head's triangles (T,3) as vertex indices, cached per mesh layout."""
	me = ob.data
	sig = (ob.name, len(me.vertices), len(me.polygons), len(me.loops))
	t = _cache["tris"].get(sig)
	if t is None:
		me.calc_loop_triangles()
		t = np.empty(len(me.loop_triangles) * 3, np.int64)
		me.loop_triangles.foreach_get("vertices", t)
		t = t.reshape(-1, 3)
		_cache["tris"][sig] = t
	return t


def head_open_edges(ob):
	"""(T,3) open-edge flags of head_tris(ob), cached with them."""
	me = ob.data
	sig = ("open", ob.name, len(me.vertices), len(me.polygons), len(me.loops))
	o = _cache["tris"].get(sig)
	if o is None:
		o = _open_edges(head_tris(ob))
		_cache["tris"][sig] = o
	return o


# ---------------------------------------------------------------- geometry (numpy)
_norm, frames, barycentric = L._norm, L.frames, L.barycentric


def _bvh(head_co, head_tris):
	"""A BVH over the triangles at these positions (face i = triangle i). Built through a scratch mesh (only the
	vertices the triangles use) and bmesh: many times faster than BVHTree.FromPolygons on Python lists."""
	import bmesh
	head_tris = np.asarray(head_tris, np.int64)
	sig = (len(head_co), len(head_tris), head_tris[:4].tobytes(), head_tris[-4:].tobytes(), int(head_tris.sum()))
	hit = _cache["scratch"].get(sig)          # (mesh name, used vertices): no bpy references kept (undo, file load)
	me = bpy.data.meshes.get(hit[0]) if hit is not None else None
	if me is None or me.get("faceoff_sig") != repr(sig[:2]):
		used, local = np.unique(head_tris.ravel(), return_inverse=True)
		me = bpy.data.meshes.new("FaceOff hair scratch")
		me.vertices.add(len(used))
		me.loops.add(len(head_tris) * 3)
		me.loops.foreach_set("vertex_index", local.astype(np.int32))
		me.polygons.add(len(head_tris))
		me.polygons.foreach_set("loop_start", np.arange(0, len(head_tris) * 3, 3, dtype=np.int32))
		me.update(calc_edges=True)
		me["faceoff_sig"] = repr(sig[:2])
		hit = (me.name, used)
		_cache["scratch"][sig] = hit
	used = hit[1]
	me.vertices.foreach_set("co", np.asarray(head_co, np.float32)[used].ravel())
	bm = bmesh.new()
	try:
		bm.from_mesh(me)
		return BVHTree.FromBMesh(bm)
	finally:
		bm.free()


def _nearest(points, bvh, limit=None):
	"""Nearest surface point and triangle index for every point (one C call per point). With limit (metres), points
	with nothing that near get index -2."""
	n = len(points)
	loc = np.empty((n, 3))
	idx = np.empty(n, np.int64)
	fn = bvh.find_nearest
	for i, p in enumerate(points.tolist()):
		hit = fn(p) if limit is None else fn(p, limit)
		if hit[0] is None:
			loc[i] = p
			idx[i] = -1 if limit is None else -2
		else:
			loc[i] = hit[0]
			idx[i] = hit[2]
	return loc, idx


def bind(hair_co, head_co, head_tris):
	"""Bind hair vertices to the nearest head triangles: dict(tri (N,3 head vertex indices), bary, offset)."""
	hair_co = np.asarray(hair_co, float)
	head_co = np.asarray(head_co, float)
	head_tris = np.asarray(head_tris, np.int64)
	q, ti = _nearest(hair_co, _bvh(head_co, head_tris))
	tri = head_tris[ti]
	a, b, c, n, t, bt, s = frames(head_co, tri)
	bary = barycentric(q, a, b, c)
	foot = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c
	d = hair_co - foot
	off = np.stack([(d * n).sum(1), (d * t).sum(1), (d * bt).sum(1)], 1) / s[:, None]
	return {"tri": tri, "bary": bary, "offset": off}


def rebuild(binding, head_co, vmap=None, lift_mm=0.0, volume=1.0):
	"""Hair positions (N,3) from a binding and head vertex positions (hair_library.rebuild)."""
	return L.rebuild(binding, head_co, vmap, lift_mm, volume)


def _open_edges(head_tris):
	"""(T,3) bool: edge opposite corner k of each triangle is used by one triangle only (an open edge)."""
	T = len(head_tris)
	e = np.stack([head_tris[:, [1, 2]], head_tris[:, [2, 0]], head_tris[:, [0, 1]]], 1).reshape(-1, 2)
	e.sort(1)
	key = e[:, 0] * (int(head_tris.max()) + 1) + e[:, 1]
	_, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
	return (cnt[inv] == 1).reshape(T, 3)


class Surface:
	"""A head pose for distance queries: BVH, triangle and vertex normals, open edges and the vertices on them.
	The sign (inside or outside) comes from the triangle's normal when the nearest point lies inside a triangle,
	and from the vertex normals blended at that point when it lies on an edge or a corner (a triangle's own normal
	is not reliable there)."""

	def __init__(self, head_co, head_tris, open_edges=None, subset=None):
		"""subset: indices of the triangles to search (all when None); normals and open edges come from all."""
		self.co = np.asarray(head_co, float)
		self.tris = np.asarray(head_tris, np.int64)
		self.sub = None if subset is None else np.asarray(subset, np.int64)
		self.bvh = _bvh(self.co, self.tris if self.sub is None else self.tris[self.sub])
		self.open = _open_edges(self.tris) if open_edges is None else open_edges
		self._vn = None
		self._open_vert = None

	@property
	def vn(self):
		"""Vertex normals (area weighted), made when first needed."""
		if self._vn is None:
			t, co = (self.tris if self.sub is None else self.tris[self.sub]), self.co
			fn = np.cross(co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]])
			vn = np.zeros_like(co)
			for k in range(3):
				for j in range(3):
					vn[:, j] += np.bincount(t[:, k], fn[:, j], minlength=len(co))
			self._vn = _norm(vn)
		return self._vn

	@property
	def open_vert(self):
		if self._open_vert is None:
			ov = np.zeros(len(self.co), bool)
			for k, (i, j) in enumerate(((1, 2), (2, 0), (0, 1))):
				rows = self.open[:, k]
				ov[self.tris[rows, i]] = True
				ov[self.tris[rows, j]] = True
			self._open_vert = ov
		return self._open_vert

	def query(self, points, limit=None):
		"""(signed distance, nearest point, outward normal, on_open_edge) for points. With limit (metres), points
		with no surface that near are reported at +limit, outside."""
		points = np.asarray(points, float)
		loc, ti = _nearest(points, self.bvh, limit)
		far = ti == -2
		ok = ti >= 0
		ti = np.where(ok, ti, 0)
		if self.sub is not None:
			ti = self.sub[ti]
		self.last_ti = np.where(ok, ti, -1)
		tv = self.tris[ti]
		a, b, c = self.co[tv[:, 0]], self.co[tv[:, 1]], self.co[tv[:, 2]]
		fnrm = _norm(np.cross(b - a, c - a))
		w = barycentric(loc, a, b, c)
		rim = (w < 1e-4).any(1) & ok
		n = fnrm
		if rim.any():
			smooth = _norm((w[rim][:, :, None] * self.vn[tv[rim]]).sum(1))
			n = fnrm.copy()
			n[rim] = smooth
		d = points - loc
		dist = np.linalg.norm(d, axis=1)
		sgn = np.where((d * n).sum(1) < 0, -1.0, 1.0)
		corner = ((w > 1 - 1e-4) & self.open_vert[tv]).any(1)
		on_open = ((w < 1e-4) & self.open[ti]).any(1) | corner | ~ok
		sd = np.where(on_open, dist, sgn * dist)
		sd[far] = limit if limit is not None else 0.0
		return sd, loc, n, on_open


def _own_tri(b, tris):
	"""Index (into tris) of each hair vertex's own binding triangle."""
	key = {tuple(t): i for i, t in enumerate(tris.tolist())}
	return np.array([key.get(tuple(t), -1) for t in np.asarray(b["tri"]).tolist()], np.int64)


def _tri_dist(P, a, b, c):
	"""Distance from each point to its triangle (a, b, c), vectorised."""
	n = _norm(np.cross(b - a, c - a))
	h = ((P - a) * n).sum(1)
	q = P - h[:, None] * n
	w = barycentric(q, a, b, c)
	inside = (w >= 0).all(1)
	best = np.abs(h)
	out = ~inside
	if out.any():
		Po, ao, bo, co = P[out], a[out], b[out], c[out]
		dm = None
		for u, v in ((ao, bo), (bo, co), (co, ao)):
			e = v - u
			t = np.clip(((Po - u) * e).sum(1) / np.maximum((e * e).sum(1), 1e-20), 0.0, 1.0)
			dd = np.linalg.norm(Po - (u + t[:, None] * e), axis=1)
			dm = dd if dm is None else np.minimum(dm, dd)
		best = best.copy()
		best[out] = dm
	return best


def signed_distance(points, head_co, head_tris):
	"""Signed distance (metres) from each point to the head; negative = inside. Points whose nearest head point lies
	on an open edge (the neck cut) count as outside."""
	return Surface(head_co, head_tris).query(np.asarray(points, float))[0]


def clearance(hair_co, head_co, head_tris, mm=1.5, surface=None, passes=6, limit=None):
	"""Move every hair vertex inside the head or closer than mm out along the nearest surface normal to mm (a few
	passes, for creases). Returns (new positions, number of vertices moved)."""
	P, moved = _clear(np.array(hair_co, float), surface or Surface(head_co, head_tris), mm / 1000.0, passes, limit)
	return P, int(moved.sum())


def _clear(P, S, gap, passes=6, limit=None, out=None):
	"""The clearance passes on P (changed in place); returns (P, moved mask). A vertex still too near after the
	passes (wedged in a crease, behind an ear) is stepped out along `out` (its own triangle's normal; the nearest
	surface normal when not given) until it is clear."""
	moved = np.zeros(len(P), bool)
	if gap < 0:
		return P, moved
	todo = np.arange(len(P))
	for k in range(passes):
		if not len(todo):
			break
		sd, loc, n, on_open = S.query(P[todo], limit)
		bad = (sd < gap - 1e-7) & ~on_open
		if not bad.any():
			return P, moved
		idx = todo[bad]
		P[idx] = loc[bad] + n[bad] * (gap * (1.0 + 0.1 * k))       # a little further each pass: creases settle
		moved[idx] = True
		todo = idx
	for _ in range(12):
		if not len(todo):
			break
		sd, loc, n, on_open = S.query(P[todo], limit)
		bad = (sd < gap - 1e-7) & ~on_open
		if not bad.any():
			break
		idx = todo[bad]
		step = out[idx] if out is not None else n[bad]
		P[idx] = P[idx] + step * gap
		moved[idx] = True
		todo = idx
	return P, moved


# ---------------------------------------------------------------- the male default head, for "other" heads
def _male():
	"""Male default head rest positions, triangles and MakeHuman indices (faceoff/data/hair/head_male.npz)."""
	if _cache["male"] is None:
		import os
		with np.load(os.path.join(L.LIB_DIR, "head_male.npz")) as z:
			co, tris = z["co"].astype(float), z["tris"].astype(np.int64)
		mh = L.mh_index("male")
		vmap = np.full(MH_COUNT, -1, np.int64)
		vmap[mh] = np.arange(len(mh))
		_cache["male"] = {"co": co, "tris": tris, "vmap": vmap}
	return _cache["male"]


def _upper(co, below=0.13):
	"""Vertices of the upper head (scalp, forehead, ears): above the top minus `below` metres."""
	return co[co[:, 2] > co[:, 2].max() - below]


def _similarity(A, B):
	"""Scale s, rotation R, move t with s R A + t ~ B (Umeyama)."""
	ma, mb = A.mean(0), B.mean(0)
	A0, B0 = A - ma, B - mb
	U, S, Vt = np.linalg.svd(B0.T @ A0 / len(A))
	D = np.eye(3)
	D[2, 2] = np.sign(np.linalg.det(U @ Vt)) or 1.0
	R = U @ D @ Vt
	var = (A0 ** 2).sum() / len(A)
	s = float((S * np.diag(D)).sum() / max(var, 1e-12))
	return s, R, mb - s * R @ ma


def _kd(points):
	kd = KDTree(len(points))
	for i, p in enumerate(points.tolist()):
		kd.insert(p, i)
	kd.balance()
	return kd


def align(src_co, dst_co, iters=20):
	"""Similarity (s, R, t) laying the source head on the destination head: start from the upper heads' bounding
	boxes, then iterative closest points (source to destination) on the upper heads. Returns (s, R, t, rms metres)."""
	A, B = _upper(src_co), _upper(dst_co)
	wa = np.ptp(A[:, 0])
	wb = np.ptp(B[:, 0])
	s = wb / max(wa, 1e-9)
	R = np.eye(3)
	ca = np.array([(A[:, 0].min() + A[:, 0].max()) / 2, (A[:, 1].min() + A[:, 1].max()) / 2, A[:, 2].max()])
	cb = np.array([(B[:, 0].min() + B[:, 0].max()) / 2, (B[:, 1].min() + B[:, 1].max()) / 2, B[:, 2].max()])
	t = cb - s * ca
	kb = _kd(B)
	rms = None
	for _ in range(iters):
		# one way only (source point -> nearest destination point): a destination with an inner surface (a closed
		# shell, a scan with thickness) must not pull the source inwards
		A2 = s * A @ R.T + t
		j = np.array([kb.find(p)[1] for p in A2.tolist()])
		src, dst = A, B[j]
		d = np.linalg.norm(s * src @ R.T + t - dst, axis=1)
		keep = d < max(3.0 * np.median(d), 0.002)
		s, R, t = _similarity(src[keep], dst[keep])
		rms = float(np.sqrt((d[keep] ** 2).mean()))
	return s, R, t, rms


def transfer(entry, head_ob, rows=None):
	"""Bind a style to an "other" head: place it on the male default head, lay that head on this one (align), and
	re-bind each hair vertex to this head's nearest surface keeping its height above the scalp. Returns a binding
	with tri as this head's vertex indices."""
	m = _male()
	b = L.load_bind(entry, "male")
	if rows is not None:
		b = {k: (v[rows] if isinstance(v, np.ndarray) else v) for k, v in b.items()}
	tri = m["vmap"][b["tri"]]
	a, bb, c, n, t, bt, s = frames(m["co"], tri)
	w = b["bary"]
	foot = w[:, :1] * a + w[:, 1:2] * bb + w[:, 2:] * c
	P = rebuild({"tri": tri, "bary": w, "offset": b["offset"]}, m["co"])
	X = E.rest_coords(head_ob)
	key = (head_ob.name, len(X))
	al = _cache["align"].get(key)
	if al is None:
		al = align(m["co"], X)
		_cache["align"][key] = al
		log(f"{head_ob.name}: male default head laid on it, scale {al[0]:.3f}, upper head {al[3] * 1000:.1f} mm rms")
	sc, R, tt = al[0], al[1], al[2]
	P2 = sc * P @ R.T + tt
	F2 = sc * foot @ R.T + tt
	tris = head_tris(head_ob)
	q, ti = _nearest(F2, _bvh(X, tris))
	tri2 = tris[ti]
	a2, b2, c2, n2, t2, bt2, s2 = frames(X, tri2)
	bary2 = barycentric(q, a2, b2, c2)
	d = P2 - F2
	off = np.stack([(d * n2).sum(1), (d * t2).sum(1), (d * bt2).sum(1)], 1) / s2[:, None]
	return {"tri": tri2, "bary": bary2, "offset": off}


# ---------------------------------------------------------------- bindings per head
def binding_for(head_ob, entry):
	"""The style's binding to this head, tri as this head's vertex indices; cached per (head, vertex count, id)."""
	n = len(head_ob.data.vertices)
	key = (head_ob.name, n, entry["id"], entry.get("_dir"), entry.get("_lod"))
	b = _cache["bind"].get(key)
	if b is not None:
		return b
	kind = head_kind(head_ob)
	if kind == "other":
		b = transfer(entry, head_ob)
		b["how"] = "other"
	else:
		src = L.load_bind(entry, kind if kind in L.HEAD_KINDS else "male")
		vmap = index_map(head_ob)
		tri = vmap[src["tri"]]
		b = {"tri": tri, "bary": src["bary"], "offset": src["offset"], "how": kind}
		miss = (tri < 0).any(1)
		if miss.any():         # a MakeHuman head with some vertices deleted: those hair vertices go the "other" way
			rows = np.nonzero(miss)[0]
			o = transfer(entry, head_ob, rows)
			for k in ("tri", "bary", "offset"):
				b[k] = b[k].copy()
				b[k][rows] = o[k]
			b["how"] = kind + "+other"
			log(f"{head_ob.name}: {len(rows)} hair vertices of {entry['id']} bound through the fallback")
	b["kind"] = kind
	_cache["bind"][key] = b
	return b


# ---------------------------------------------------------------- objects
def new_mesh(entry, name):
	"""A mesh datablock for a style from mesh.npz: faces, UV map "UVMap", float point attribute "hair_t"."""
	m = L.load_mesh(entry)
	me = bpy.data.meshes.new(name)
	co = m["co"].astype(np.float32)
	lt = m["loop_total"].astype(np.int32)
	loops = m["loops"].astype(np.int32)
	me.vertices.add(len(co))
	me.vertices.foreach_set("co", co.ravel())
	me.loops.add(len(loops))
	me.loops.foreach_set("vertex_index", loops)
	ls = np.zeros(len(lt), np.int32)
	if len(lt):
		ls[1:] = np.cumsum(lt)[:-1]
	me.polygons.add(len(lt))
	me.polygons.foreach_set("loop_start", ls)
	me.update(calc_edges=True)
	uv = me.uv_layers.new(name="UVMap")
	uv.data.foreach_set("uv", m["uv"].astype(np.float32).ravel())
	at = me.attributes.new("hair_t", "FLOAT", "POINT")
	at.data.foreach_set("value", m["hair_t"].astype(np.float32))
	me.polygons.foreach_set("use_smooth", np.ones(len(lt), bool))
	me.validate()
	me.update()
	return me


def _to_local(ob, P):
	Mi = np.linalg.inv(E.canon_world(ob))
	return (P @ Mi[:3, :3].T + Mi[:3, 3]).astype(np.float32).ravel()


def _set_key(ob, name, P, value=None):
	me = ob.data
	kb = me.shape_keys.key_blocks.get(name) or ob.shape_key_add(name=name, from_mix=False)
	kb.data.foreach_set("co", _to_local(ob, P))
	if value is not None:
		kb.value = value
	return kb


def _drive_from_head(hair_ob, head_ob, name):
	"""Drive the hair's key `name` from the head's key of the same name (once: an existing driver is kept)."""
	keys = hair_ob.data.shape_keys
	hk = head_ob.data.shape_keys
	path = f'key_blocks["{name}"].value'
	ad = keys.animation_data
	if ad is not None and any(fc.data_path == path for fc in ad.drivers):
		return
	fc = keys.driver_add(path)
	drv = fc.driver
	drv.type = "AVERAGE"
	v = drv.variables.new()
	v.name = "v"
	v.type = "SINGLE_PROP"
	v.targets[0].id_type = "KEY"
	v.targets[0].id = hk
	v.targets[0].data_path = path


def expression_keys(head_ob):
	"""The head's shape keys a facial-hair style copies: all but the reference key and the fitted shape."""
	keys = head_ob.data.shape_keys
	if not keys:
		return []
	ref = keys.reference_key.name
	return [k.name for k in keys.key_blocks if k.name != ref and k.name not in SKIP_KEYS]


def fit_object(hair_ob, head_ob, entry, lift_mm=0.0, volume=1.0, keys=True):
	"""Fit a hair object (made by new_mesh) to a head. Writes the Basis from the head at rest, the FaceOff key from
	the head's FaceOff key (when it has one) and, when keys is True and the style follows expressions, a key for
	every other head key of the same name, driven by the head's key. keys="fit" writes only the FaceOff key (and the
	Basis when the hair has no shape keys yet: the head's rest shape does not change with a fit); keys=False only the
	Basis. Clearance on every pose. Returns {"moved", "moved_fit", "keys", "ms", "kind", "how"}."""
	t0 = time.perf_counter()
	b = binding_for(head_ob, entry)
	tris = head_tris(head_ob)
	mm = float(entry.get("fit", {}).get("clearance_mm", 1.5))
	opened = head_open_edges(head_ob)
	me = hair_ob.data
	if len(me.vertices) != len(b["tri"]):
		raise RuntimeError(f"{hair_ob.name} has {len(me.vertices)} vertices, the style {entry['id']} {len(b['tri'])}")

	gap = mm / 1000.0
	if "near" not in b:
		# vertices that can come near the skin: low over their own triangle at rest (bound to the nearest one), or
		# under it; the others are not searched again on later poses
		X0 = E.rest_coords(head_ob)
		s0 = frames(X0, b["tri"])[6]
		b["near"] = np.nonzero(b["offset"][:, 0] * s0 < 0.010)[0]

	def place(X, rows=None):
		"""Rebuild with the height over the own triangle held at the clearance at least (no search needed: the same
		triangle carries the vertex in every pose, so nothing jumps between poses)."""
		bb = b if rows is None else {"tri": b["tri"][rows], "bary": b["bary"][rows], "offset": b["offset"][rows]}
		a, b_, c, n, t, bt, sz = frames(X, bb["tri"])
		w, o = bb["bary"], bb["offset"]
		on = np.maximum(o[:, 0] * volume, gap / sz)
		P = w[:, :1] * a + w[:, 1:2] * b_ + w[:, 2:] * c + sz[:, None] * (on[:, None] * n + o[:, 1:2] * t + o[:, 2:] * bt)
		if lift_mm:
			P = P + n * (lift_mm / 1000.0)
		return P, int((o[:, 0] * volume * sz < gap).sum())

	def own_n(X, ids):
		return frames(X, b["tri"][ids])[3]

	def pose(X, rows=None, subset=None, rest=False, thorough=False, extra=None):
		"""Hair positions for head positions X (only `rows` when given), with the clearance.
		At rest the vertices near the skin are searched in full (the others stand higher over their own, nearest,
		triangle than the clearance) and the triangle nearest each one is kept. In other poses a vertex is searched
		(within 2 cm) only when that triangle is not its own one and has come within the clearance plus 3 mm of it:
		its own triangle cannot come nearer (place() holds it the clearance off), and a smooth change of the head
		changes which triangle is nearest little. (A third triangle coming close is not looked for: the tests measure
		every vertex against the whole head and find none.)
		Vertices the rest pose had to push out more than 12 mm (deep in the head, for example long hair through the
		neck) are always searched in full. thorough: search every vertex within 2 cm."""
		P, clamped = place(X, rows)
		if rest or "deep" not in b:
			sel = b["near"] if rows is None else np.nonzero(np.isin(rows, b["near"]))[0]
			S = Surface(X, tris, opened, subset)
			before = P[sel].copy()
			Q, mv = _clear(P[sel], S, gap, out=own_n(X, sel if rows is None else rows[sel]))
			P[sel] = Q
			if rows is None:
				b["deep"] = np.zeros(len(b["tri"]), bool)
				b["deep"][sel[np.linalg.norm(Q - before, axis=1) > 0.012]] = True
				b["own"] = _own_tri(b, tris)
				b["ti0"] = b["own"].copy()
				if len(sel):
					S.query(P[sel])
					got = S.last_ti >= 0
					b["ti0"][sel[got]] = S.last_ti[got]
			return P, clamped + int(mv.sum())
		ids = np.arange(len(P)) if rows is None else rows
		ti0 = b["ti0"][ids]
		t0 = np.maximum(ti0, 0)
		d = _tri_dist(P, X[tris[t0, 0]], X[tris[t0, 1]], X[tris[t0, 2]])
		d[ti0 < 0] = 0.0          # no known nearest triangle: search
		deep = b["deep"][ids]
		own = b["own"][ids]
		if thorough:
			check = np.nonzero(~deep)[0]
		else:
			want = (d < gap + 0.003) & (ti0 != own)
			if extra is not None:
				want |= extra
			check = np.nonzero(want & ~deep)[0]
		full = np.nonzero(deep)[0]
		if not len(check) and not len(full):
			return P, clamped
		S = Surface(X, tris, opened, subset if subset is not None else b.get("sub"))
		n = 0
		if len(check):
			Q, mv = _clear(P[check], S, gap, limit=0.02, out=own_n(X, ids[check]))
			P[check] = Q
			n += int(mv.sum())
		if len(full):
			Q, mv = _clear(P[full], S, gap, out=own_n(X, ids[full]))
			P[full] = Q
			n += int(mv.sum())
		return P, clamped + n

	moved = 0
	P0 = None
	if keys != "fit" or not me.shape_keys:
		X0 = E.rest_coords(head_ob)
		P0, moved = pose(X0, rest=True)
		cent = (X0[tris[:, 0]] + X0[tris[:, 1]] + X0[tris[:, 2]]) / 3.0
		b["sub"] = np.nonzero(((cent >= P0.min(0) - 0.04) & (cent <= P0.max(0) + 0.04)).all(1))[0]
		if not me.shape_keys:
			hair_ob.shape_key_add(name="Basis", from_mix=False)
		ref = me.shape_keys.reference_key
		local = _to_local(hair_ob, P0)
		ref.data.foreach_set("co", local)
		me.vertices.foreach_set("co", local)
	stats = {"moved": moved, "moved_fit": 0, "keys": 0, "kind": b["kind"], "how": b["how"]}
	hk = head_ob.data.shape_keys
	if keys:
		XF = E.key_coords(head_ob, E.KEY)
		if XF is not None:
			if b["kind"] == "other":       # bound by the fallback: the nearest triangle is often not the own one
				near_mask = np.zeros(len(b["tri"]), bool)
				near_mask[b["near"]] = True
				PF, stats["moved_fit"] = pose(XF, extra=near_mask)
			else:
				PF, stats["moved_fit"] = pose(XF)
			_set_key(hair_ob, E.KEY, PF, hk.key_blocks[E.KEY].value)
			_drive_from_head(hair_ob, head_ob, E.KEY)
		if keys is True and entry.get("follows_expressions"):
			names = expression_keys(head_ob)
			X0 = E.rest_coords(head_ob)
			cent = (X0[tris[:, 0]] + X0[tris[:, 1]] + X0[tris[:, 2]]) / 3.0
			for name in names:
				XK = E.key_coords(head_ob, name)
				hit = np.abs(XK - X0).max(1) > 1e-7
				Pk = P0.copy()
				rows = np.nonzero(hit[b["tri"]].any(1))[0] if hit.any() else ()
				if hit.any():
					lo = np.minimum(X0[hit].min(0), XK[hit].min(0))
					hi = np.maximum(X0[hit].max(0), XK[hit].max(0))
					sub = np.nonzero(((cent >= lo - 0.03) & (cent <= hi + 0.03)).all(1))[0]
				if len(rows):
					# only the hair on triangles this key moves (most keys move nothing under a given style); the
					# BVH search, against the triangles near what moves, only where pose() says it is needed
					# keys that move the skin a lot (jawOpen, smiles, cheekPuff; any key on a fallback binding) can fold
					# skin onto hair bound to its own moving triangle: search every vertex they move
					big = float(np.abs(XK - X0)[hit].max()) > (0.002 if b["kind"] == "other" else 0.010)
					Pk[rows], _ = pose(XK, rows, sub, thorough=big)
				_set_key(hair_ob, name, Pk, hk.key_blocks[name].value)
				_drive_from_head(hair_ob, head_ob, name)
			stats["keys"] = len(names)
			want = set(names) | {E.KEY, me.shape_keys.reference_key.name}
			for kb in [k for k in me.shape_keys.key_blocks if k.name not in want]:
				SK.remove_key(hair_ob, kb)
	me.update()
	stats["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
	return stats


def _variant(rec, entry):
	"""The slot's entry at its quality preset and level (hair_lod)."""
	from . import hair_lod as HLOD
	return HLOD.lod_entry(entry, (rec or {}).get("quality", "high"), (rec or {}).get("lod", 0))


def after_apply(session):
	"""Refit every hair object of the session (engine.apply calls this after each fit): the FaceOff key, and all
	keys only when the hair lacks some the head has."""
	blk = session.get("hair") or {}
	if not blk:
		return {}
	head = bpy.data.objects.get(session.get("head") or "")
	if head is None:
		return {}
	out = {}
	for slot, s in blk.items():
		ob = bpy.data.objects.get((s or {}).get("object") or "")
		entry = L.get((s or {}).get("id") or "")
		if ob is None or entry is None or ob.type != "MESH":
			continue
		keys = "fit"
		if entry.get("follows_expressions"):
			have = {k.name for k in ob.data.shape_keys.key_blocks} if ob.data.shape_keys else set()
			if not set(expression_keys(head)) <= have:
				keys = True
		try:
			out[slot] = fit_object(ob, head, _variant(s, entry), s.get("lift_mm", 0.0), s.get("volume", 1.0), keys=keys)
			for name in s.get("lods", ()):          # the export copies of the slot (P7-06)
				lo = bpy.data.objects.get(name)
				if lo is not None:
					from . import hair_lod as HLOD
					fit_object(lo, head, HLOD.lod_entry(entry, s.get("quality", "high"), lo.get("faceoff_lod", 0)),
					           s.get("lift_mm", 0.0), s.get("volume", 1.0), keys=keys)
		except (RuntimeError, ValueError, KeyError, OSError) as e:
			log(f"{slot}: {entry['id']} could not be fitted: {e}")
	return out
