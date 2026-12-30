# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""ARKit expression shapes for a mesh that is not a default head (P1-13, parity B1): the 52 shapes are carried over
from a default head that is fitted to the mesh for the purpose. Inside Blender.

How:
  1. Both meshes are bound to the same 468 face points (engine.bind: a front render, MediaPipe, a ray onto the
     mesh), so about 450 points of the default head have a partner on the other mesh.
  2. The default head is fitted to the mesh: first turned, moved and scaled as a whole so the partners lie together,
     then bent smoothly so they meet (a thin-plate warp through the partners, a little stiff so that a point that
     snapped to the wrong vertex does not dent it). Of the male and the female head the one that needs less bending
     is used.
  3. Each vertex of the mesh takes the movement of the nearest point of the fitted head's surface that faces the
     same way (so an upper lip never takes the lower lip's movement), fading out to nothing for vertices far from
     the fitted head (a body, hair, a collar).

The shapes are the default head's, carried over; like a default head's own they are not yet personal to the face
(on a fitted head the Update button fits them, personal_shapes.py). When no face is found on the mesh, or the mesh
is not shaped like a face, nothing is written, BlendshapeError says "Expression shapes can't be created for this
mesh" with the reason, and the mesh is marked so the panel keeps the warning.

`transfer` is the third step alone, for any two meshes that already lie on each other (tests, and a head someone
fitted by hand).
"""
import os
import shutil
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import blendshapes as B
from . import engine as E
from .metrics import ARKIT_52

KINDS = ("male", "female")
FROM = "faceoff_arkit_from"            # on the mesh: the default head its shapes were carried over from
FAILED = "faceoff_arkit_failed"        # on the mesh: why the last try failed (the panel's warning)
CANT = "Expression shapes can't be created for this mesh: "
MIN_PAIRS = 120                        # face points found on both meshes
MAX_MISFIT = 0.15                      # how far the partners are apart after the whole-head move, in eye distances
STIFF = 0.0005                         # the warp's stiffness in metres (0: through every partner exactly)
NEAR, FAR = 0.25, 0.60                 # full movement nearer than this, none beyond that (eye distances)
EYE_L, EYE_R = 33, 263                 # MediaPipe: the outer corners of the eyes
LAST = {}                              # what the last successful carry-over used (for the report line and the tests)


# ---------------------------------------------------------------- small maths
def similarity(P, Q):
	"""(s, R, t) with s * P @ R.T + t closest to Q (Umeyama)."""
	mp, mq = P.mean(0), Q.mean(0)
	A, Bq = P - mp, Q - mq
	U, S, Vt = np.linalg.svd(Bq.T @ A / len(P))
	d = np.ones(3)
	if np.linalg.det(U) * np.linalg.det(Vt) < 0:
		d[2] = -1.0
	R = U @ np.diag(d) @ Vt
	s = float((S * d).sum() / max((A ** 2).sum() / len(P), 1e-18))
	return s, R, mq - s * mp @ R.T


def _dist(A, Bm):
	return np.sqrt(np.maximum(((A[:, None, :] - Bm[None, :, :]) ** 2).sum(2), 0.0))


class Warp:
	"""A whole-head move followed by a smooth bend that takes the points P to Q (thin-plate, kernel r)."""

	def __init__(self, P, Q, stiff=STIFF):
		self.s, self.R, self.t = similarity(P, Q)
		self.P = self.move(P)
		n = len(P)
		K = stiff * np.eye(n) - _dist(self.P, self.P)        # -r: the kernel for which a larger `stiff` is smoother
		L = np.hstack([np.ones((n, 1)), self.P])
		M = np.zeros((n + 4, n + 4))
		M[:n, :n], M[:n, n:], M[n:, :n] = K, L, L.T
		rhs = np.zeros((n + 4, 3))
		rhs[:n] = Q - self.P
		sol = np.linalg.solve(M, rhs)
		self.w, self.a = sol[:n], sol[n:]

	def move(self, X):
		return self.s * X @ self.R.T + self.t

	def __call__(self, X):
		X = self.move(np.asarray(X, float))
		out = np.empty_like(X)
		for i in range(0, len(X), 2000):
			c = X[i:i + 2000]
			out[i:i + 2000] = c - _dist(c, self.P) @ self.w + self.a[0] + c @ self.a[1:]
		return out


def _triangles(me):
	me.calc_loop_triangles()
	t = np.empty(len(me.loop_triangles) * 3, np.int64)
	me.loop_triangles.foreach_get("vertices", t)
	return t.reshape(-1, 3)


def _weights(A, Bv, C, p):
	v0, v1, v2 = Bv - A, C - A, p - A
	d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
	den = d00 * d11 - d01 * d01
	if abs(den) < 1e-18:
		return np.array([1.0, 0.0, 0.0])
	b1, b2 = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
	w = np.clip(np.array([1.0 - b1 - b2, b1, b2]), 0.0, 1.0)
	return w / w.sum()


# ---------------------------------------------------------------- the carrying over
def transfer(src_co, src_tris, src_deltas, dst_co, dst_normals, near, far):
	"""{name: (n, 3) movement of the dst vertices} from the movements of a source surface that lies on dst.
	src_deltas: {name: (m, 3)}. A dst vertex takes the movement of the nearest source point whose face looks the
	same way; full nearer than `near`, fading to none at `far`. Also returns the per-vertex fade (0..1)."""
	tris = [tuple(int(i) for i in t) for t in src_tris]
	bvh = BVHTree.FromPolygons([Vector(c) for c in src_co], tris)
	n = len(dst_co)
	idx = np.zeros((n, 3), np.int64)
	wts = np.zeros((n, 3))
	fade = np.zeros(n)
	for k in range(n):
		p = Vector(dst_co[k])
		loc, normal, ti, dist = bvh.find_nearest(p)
		if loc is None or dist >= far:
			continue
		if normal.dot(Vector(dst_normals[k])) < 0.2:           # the nearest face looks the other way: a lip, a lid
			best = None
			for loc2, normal2, ti2, dist2 in bvh.find_nearest_range(p, max(2.5 * dist, 0.25 * near)):
				if normal2.dot(Vector(dst_normals[k])) >= 0.2 and (best is None or dist2 < best[3]):
					best = (loc2, normal2, ti2, dist2)
			if best is not None:
				loc, normal, ti, dist = best
		t = src_tris[ti]
		idx[k] = t
		wts[k] = _weights(src_co[t[0]], src_co[t[1]], src_co[t[2]], np.array(loc))
		x = min(max((far - dist) / max(far - near, 1e-12), 0.0), 1.0)
		fade[k] = x * x * (3 - 2 * x)
	out = {}
	for name, d in src_deltas.items():
		out[name] = (d[idx] * wts[:, :, None]).sum(1) * fade[:, None]
	return out, fade


# ---------------------------------------------------------------- the default heads, bound to the face points
def _load_default(kind):
	"""(collection, head object) of a default head brought into the file for a moment."""
	path = os.path.join(os.path.dirname(os.path.abspath(E.__file__)), "models", f"default_head_{kind}.blend")
	if not os.path.exists(path):
		raise B.BlendshapeError(f"the default head file is missing: {path}")
	with bpy.data.libraries.load(path, link=False) as (src, dst):
		dst.collections = ["Face-Off Head"]
	coll = dst.collections[0]
	head = next(o for o in coll.all_objects if o.name.startswith("FaceOff_Head")
	            and not o.name.startswith(("FaceOff_Head_Eyes", "FaceOff_Head_Brows")))
	return coll, head


def _unload(before):
	"""Take out of the file everything that was not in `before` (the borrowed default heads and all they brought)."""
	for o in [o for o in bpy.data.objects if o not in before["objects"]]:
		bpy.data.objects.remove(o, do_unlink=True)
	for name in ("collections", "meshes", "materials", "node_groups", "images"):
		coll = getattr(bpy.data, name)
		for x in [x for x in coll if x not in before[name]]:
			coll.remove(x)


def _snapshot():
	return {"objects": set(bpy.data.objects), "collections": set(bpy.data.collections),
	        "materials": set(bpy.data.materials), "images": set(bpy.data.images),
	        "node_groups": set(bpy.data.node_groups), "meshes": set(bpy.data.meshes)}


def _key_deltas(head):
	kb = head.data.shape_keys.key_blocks
	n = len(head.data.vertices)
	base = np.empty(n * 3)
	kb[0].data.foreach_get("co", base)
	M = E.canon_world(head)[:3, :3]
	out = {}
	for name in ARKIT_52:
		if name in kb:
			a = np.empty(n * 3)
			kb[name].data.foreach_get("co", a)
			out[name] = (a - base).reshape(-1, 3) @ M.T
	return out


def _prepare_render(session, tag):
	"""engine.bind_prepare with the render kept under its own name (several are looked at in one go)."""
	prep = E.bind_prepare(session, turns=False)          # only the front points are wanted here
	png = os.path.join(tempfile.gettempdir(), f"faceoff_bind_{os.getpid()}_{tag}.png")
	shutil.move(prep["png"], png)
	prep["png"] = png
	return prep


def _face_points(prep, det):
	"""Where the 468 face points lie ON the mesh ((468, 3), NaN where one was not found): the point itself, not the
	nearest vertex as engine.bind_finish keeps it, because a coarse mesh has few vertices to choose from and the
	fitting of one head to the other is only as good as these points."""
	out = np.full((468, 3), np.nan)
	if not det.get("found"):
		return out
	co, polys = prep["co"], prep["polys"]
	bvh = BVHTree.FromPolygons([Vector(c) for c in co], polys)
	front = float(co[:, 1].min())
	for i, (px, py, _) in enumerate(det["px"][:468]):
		x = prep["mid_x"] + (px / 1024 - 0.5) * prep["scale"]
		z = prep["cz"] - (py / 1024 - 0.5) * prep["scale"]
		hit = bvh.ray_cast(Vector((x, front - 1.0, z)), Vector((0, 1, 0)))
		if hit[0] is not None and hit[1].y <= -0.05:           # something there, and not the inside of a hole
			out[i] = hit[0]
	return out


_source_points = {}        # {(kind, the file's time stamp): face points on that default head}: the same every time


def _source_key(kind):
	path = os.path.join(os.path.dirname(os.path.abspath(E.__file__)), "models", f"default_head_{kind}.blend")
	return kind, os.path.getmtime(path) if os.path.exists(path) else 0.0


# ---------------------------------------------------------------- Create on a mesh that is not a default head
def create(head, session=None, update=False, kinds=KINDS):
	"""Carry the 52 ARKit shapes over to `head` from a default head fitted to it. session: the head's session when
	it has one (its eyes and brows are in the render that finds the face). Returns how many shapes were written;
	raises BlendshapeError (and marks the mesh) when it cannot be done. Takes some seconds: one or three small
	renders and one start of the face finder."""
	bad = B.non_neutral(head)
	if bad:
		raise B.BlendshapeError("The head shows an expression (" + ", ".join(bad[:3]) + (", ..." if len(bad) > 3 else "")
		                        + "). Set the neutral expression first.")
	try:
		n = _create(head, session, update, kinds)
	except B.BlendshapeError as e:
		head[FAILED] = str(e)
		raise
	if FAILED in head:
		del head[FAILED]
	return n


def _fail(why):
	return B.BlendshapeError(CANT + why)


def _create(head, session, update, kinds):
	if head is None or head.type != "MESH" or len(head.data.polygons) == 0:
		raise _fail("it has no faces.")
	mine = session is not None and session.get("head") == head.name
	s = _bare_session(head, session["followers"] if mine else [], session.get("mediapipe_model", "") if mine else "")
	preps, order = {}, []
	before = _snapshot()
	scene = bpy.context.scene
	try:
		try:
			preps["target"] = _prepare_render(s, "target")
		except RuntimeError as e:
			raise _fail(str(e)) from None
		order.append("target")
		sources = {}
		for kind in kinds:
			coll, src = _load_default(kind)
			sources[kind] = src
			if _source_key(kind) not in _source_points:        # the first time: find the face on the default head too
				scene.collection.children.link(coll)
				bpy.context.view_layer.update()
				preps[kind] = _prepare_render(_bare_session(src, [o.name for o in coll.all_objects if o is not src]), kind)
				order.append(kind)
		try:
			found = E._detect(s, [preps[k]["png"] for k in order], tempfile.gettempdir())
		except RuntimeError as e:
			raise _fail(str(e)) from None
		points = {}
		for k, det in zip(order, found):
			points[k] = _face_points(preps[k], det)
			if k != "target":
				if int(np.isfinite(points[k][:, 0]).sum()) < MIN_PAIRS:
					raise B.BlendshapeError(f"no face was found on the default {k} head")
				_source_points[_source_key(k)] = points[k]
		Tp = points["target"]
		if not found[0].get("found") or int(np.isfinite(Tp[:, 0]).sum()) < MIN_PAIRS:
			raise _fail("no face was found on it. It has to face forwards (-Y) and look like a face in a plain "
			            "render.")
		if not np.isfinite(Tp[[EYE_L, EYE_R]]).all():
			raise _fail("the corners of the eyes were not found on it.")
		eye = float(np.linalg.norm(Tp[EYE_L] - Tp[EYE_R]))
		best = None
		for kind in kinds:
			Sp = _source_points[_source_key(kind)]
			both = np.where(np.isfinite(Sp[:, 0]) & np.isfinite(Tp[:, 0]))[0]
			if len(both) < MIN_PAIRS:
				continue
			P, Q = Sp[both], Tp[both]
			sc, R, t = similarity(P, Q)
			misfit = float(np.sqrt((((sc * P @ R.T + t) - Q) ** 2).sum(1).mean())) / max(eye, 1e-9)
			if best is None or misfit < best["misfit"]:
				best = {"kind": kind, "misfit": misfit, "pairs": len(both), "P": P, "Q": Q, "scale": sc}
		if best is None:
			raise _fail("too few points of the face were found on it.")
		if best["misfit"] > MAX_MISFIT or not (0.05 < best["scale"] < 20.0):
			raise _fail("what was found on it is not shaped like a face (the points of the face lie "
			            f"{best['misfit']:.2f} eye distances from where a head has them).")
		src = sources[best["kind"]]
		S = E.rest_coords(src)
		warp = Warp(best["P"], best["Q"])
		S2 = warp(S)
		deltas = {}
		for name, d in _key_deltas(src).items():
			moving = np.where(np.abs(d).sum(1) > 0)[0]
			out = np.zeros_like(d)
			if len(moving):
				out[moving] = warp(S[moving] + d[moving]) - S2[moving]
			deltas[name] = out
		T = preps["target"]["co"]                        # the mesh as it shows (a fitted head: in its fitted shape)
		moved, fade = transfer(S2, _triangles(src.data), deltas, T, E.rest_normals(head), NEAR * eye, FAR * eye)
	finally:
		for p in preps.values():
			if os.path.exists(p["png"]):
				os.remove(p["png"])
		_unload(before)
	if int((fade > 0).sum()) < 50 or float(np.abs(moved.get("jawOpen", np.zeros((1, 3)))).max()) < 0.01 * eye:
		raise _fail("the fitted default head does not lie on it.")
	LAST.clear()
	LAST.update(kind=best["kind"], misfit=round(best["misfit"], 4), pairs=best["pairs"], reached=int((fade > 0).sum()))
	return _write(head, moved, update, best["kind"])


def _bare_session(head, followers, model=""):
	"""Just enough of a session for engine.bind_prepare and the face finder on a mesh (a new_session would also
	apply the preferences' head defaults, which are not for a borrowed head; and the head's own session is not
	touched: its face points stay as they are)."""
	return {"head": head.name, "followers": [f for f in followers if f in bpy.data.objects],
	        "settings": dict(E.DEFAULT_SETTINGS), "bind": None, "views": [], "mediapipe_model": model}


def _write(head, moved, update, kind):
	"""Write the movements as shape keys relative to the Basis (existing ones are kept unless update)."""
	n_verts = len(head.data.vertices)
	if not head.data.shape_keys:
		head.shape_key_add(name="Basis", from_mix=False)
	k = head.data.shape_keys
	ref = k.reference_key
	base = np.empty(n_verts * 3)
	ref.data.foreach_get("co", base)
	Mi = np.linalg.inv(E.canon_world(head)[:3, :3])
	n = 0
	for name in ARKIT_52:
		if name not in moved:
			continue
		kb = k.key_blocks.get(name)
		if kb is None:
			kb = head.shape_key_add(name=name, from_mix=False)
		elif not update:
			continue
		kb.relative_key = ref
		kb.slider_min, kb.slider_max = 0.0, 1.0
		kb.data.foreach_set("co", base + (moved[name] @ Mi.T).ravel())
		kb.value = 0.0
		n += 1
	head.data.update()
	head[FROM] = kind
	E.EY.keys_rewritten(head)
	return n
