# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off UV layouts (Blender): extra UV maps the texture can be baked into (P3-06).

The head keeps its own UV map, and that stays the default: rigs, materials and existing textures depend on it.
A layout made here is one more UV map on the mesh, named FaceOff_<layout>; the mesh's own map is never changed
and stays the active one. All three are Face-Off's own constructions from the mesh's shape:

  spherical   longitude around the middle of the head and the distance from the crown along the skin, the cut
              down the back (uv_math.py; the neck no longer lands on top of the chin)
  butterfly   one cut down the back of the head, then Blender's own unwrap: the face in the middle, least seams
  maxface     the face on about two thirds of the picture, the rest of the head packed beside it

Two layouts other programs offer are listed as not available, with the reason (UNAVAILABLE).
A layout is made once and kept in the .blend; it is never re-made silently (Blender's unwrap changes between
versions). remove_layout() deletes one so it can be made again.
"""
import json
import math
import os

import bmesh
import bpy
import numpy as np

from . import texture_settings as TS
from . import uv_math as UM

PREFIX = "FaceOff_"
LAYOUTS, UNAVAILABLE = TS.UV_LAYOUTS, TS.UV_UNAVAILABLE       # one list, kept with the texture settings
FACE_SHARE = 0.65        # of the picture's area, for the face in the maxface layout


def layout_name(layout):
	return None if layout in (None, "", "own") else PREFIX + layout


def remove_layout(ob, layout):
	uvl = ob.data.uv_layers.get(layout_name(layout) or "")
	if uvl is not None:
		ob.data.uv_layers.remove(uvl)


def ensure_layout(ob, layout, chin_z=None):
	"""The name of the UV map for a layout, made now if the head does not have it. "own" gives None."""
	name = layout_name(layout)
	if name is None:
		return None
	if layout not in MAKERS:
		raise RuntimeError(f"The UV layout '{layout}' is not available.")
	if ob.data.uv_layers.get(name) is None:
		me = ob.data
		keep_active = me.uv_layers.active.name if me.uv_layers.active else None
		keep_render = next((l.name for l in me.uv_layers if l.active_render), None)
		try:
			MAKERS[layout](ob, name, chin_z)
		except Exception:
			if me.uv_layers.get(name) is not None:       # no half-made layout is left behind
				me.uv_layers.remove(me.uv_layers[name])
			raise
		finally:        # the mesh's own map stays the one other materials use
			if keep_active and me.uv_layers.get(keep_active):
				me.uv_layers.active = me.uv_layers[keep_active]
			if keep_render and me.uv_layers.get(keep_render):
				me.uv_layers[keep_render].active_render = True
	return name


# ---------------------------------------------------------------- the mesh's shape
def _coords(ob):
	me = ob.data
	co = np.empty(len(me.vertices) * 3)
	me.vertices.foreach_get("co", co)
	return co.reshape(-1, 3)


def head_centre(co):
	"""The middle of the head: of the vertices in the top 22 cm of the mesh (a head may come with a neck and
	shoulders)."""
	top = co[:, 2].max()
	head = co[co[:, 2] > top - 0.22]
	return np.array([0.5 * (head[:, 0].min() + head[:, 0].max()), 0.5 * (head[:, 1].min() + head[:, 1].max()),
	                 0.5 * (head[:, 2].min() + head[:, 2].max())])


def face_polygons(ob, chin_z=None):
	"""Which polygons make up the face: in the front half of the head, looking forwards, above the chin.
	Returns a bool array over the polygons. The head faces -Y."""
	me = ob.data
	co = _coords(ob)
	c = head_centre(co)
	n = len(me.polygons)
	cen = np.empty(n * 3)
	nor = np.empty(n * 3)
	me.polygons.foreach_get("center", cen)
	me.polygons.foreach_get("normal", nor)
	cen, nor = cen.reshape(-1, 3), nor.reshape(-1, 3)
	top = co[:, 2].max()
	if chin_z is None:
		chin_z = top - 0.215
	half_w = 0.5 * (co[co[:, 2] > top - 0.22][:, 0].max() - co[co[:, 2] > top - 0.22][:, 0].min())
	return ((cen[:, 1] < c[1]) & (nor[:, 1] < -0.25) & (cen[:, 2] > chin_z - 0.005) & (np.abs(cen[:, 0] - c[0]) < 0.8 * half_w)
	        & (cen[:, 2] < top - 0.03))


def _new_layer(ob, name):
	me = ob.data
	if len(me.uv_layers) >= 8:
		raise RuntimeError("The head already has eight UV maps; remove one to add a Face-Off layout.")
	return me.uv_layers.new(name=name, do_init=False)


def _write(ob, name, uv):
	ob.data.uv_layers[name].data.foreach_set("uv", np.asarray(uv, np.float64).reshape(-1))
	ob.data.update()


def _read(ob, name):
	me = ob.data
	uv = np.empty(len(me.loops) * 2)
	me.uv_layers[name].data.foreach_get("uv", uv)
	return uv.reshape(-1, 2)


def _loops(ob):
	"""Per loop: its vertex and its polygon."""
	me = ob.data
	lv = np.empty(len(me.loops), np.int64)
	me.loops.foreach_get("vertex_index", lv)
	start = np.empty(len(me.polygons), np.int64)
	total = np.empty(len(me.polygons), np.int64)
	me.polygons.foreach_get("loop_start", start)
	me.polygons.foreach_get("loop_total", total)
	lp = np.repeat(np.arange(len(me.polygons)), total)
	return lv, lp, start, total


def _fit(uv, box=(0.0, 0.0, 1.0, 1.0), margin=0.01, sel=None):
	"""Scale and move UVs (all, or the loops in sel) to fill a box, keeping their shape."""
	s = uv if sel is None else uv[sel]
	lo, hi = s.min(0), s.max(0)
	bw, bh = box[2] - box[0] - 2 * margin, box[3] - box[1] - 2 * margin
	k = min(bw / max(hi[0] - lo[0], 1e-9), bh / max(hi[1] - lo[1], 1e-9))
	s = (s - (lo + hi) / 2) * k + np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
	if sel is None:
		return s
	out = uv.copy()
	out[sel] = s
	return out


# ---------------------------------------------------------------- spherical
def make_spherical(ob, name, chin_z=None):
	"""Longitude around the head across the picture; down it, the distance from the crown along the skin (uv_math.py
	says why it is not the latitude: seen from the middle of the head the neck lies behind the chin)."""
	me = ob.data
	co = _coords(ob)
	lv, lp, start, total = _loops(ob)
	edges = np.empty(len(me.edges) * 2, np.int64)
	me.edges.foreach_get("vertices", edges)
	uv, _ = UM.spherical_uv(co, lv, start, total, edges.reshape(-1, 2), head_centre(co))
	_new_layer(ob, name)
	_write(ob, name, _fit(uv))


# ---------------------------------------------------------------- butterfly and maxface (Blender's unwrap)
def _unwrap(ob, name, seam_edges):
	"""Unwrap the whole mesh into the UV map `name` with the given edges as the only seams. The work is done on a
	throwaway copy of the head, so the head's own seam marks, selection, mode and visibility are not touched;
	only the new UV map's coordinates are written back."""
	me = ob.data
	view_layer = bpy.context.view_layer
	prev_active = view_layer.objects.active
	if prev_active is not None and prev_active.mode != "OBJECT":
		raise RuntimeError("Leave Edit Mode before making a UV layout.")
	tmp_me = me.copy()
	tmp = bpy.data.objects.new("FaceOff_unwrap_tmp", tmp_me)
	bpy.context.scene.collection.objects.link(tmp)
	selected = [o for o in view_layer.objects if o.select_get()]
	try:
		seams = np.zeros(len(tmp_me.edges), bool)
		seams[list(seam_edges)] = True
		tmp_me.edges.foreach_set("use_seam", seams)
		tmp_me.polygons.foreach_set("hide", np.zeros(len(tmp_me.polygons), bool))
		tmp_me.uv_layers.active = tmp_me.uv_layers[name]
		for o in selected:
			o.select_set(False)
		view_layer.objects.active = tmp
		tmp.select_set(True)
		bpy.ops.object.mode_set(mode="EDIT")
		bpy.ops.mesh.reveal(select=False)
		bpy.ops.mesh.select_all(action="SELECT")
		try:
			bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", margin=0.01)
		except TypeError:
			bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0.01)
		bpy.ops.object.mode_set(mode="OBJECT")
		uv = np.empty(len(tmp_me.loops) * 2)
		tmp_me.uv_layers[name].data.foreach_get("uv", uv)
		me.uv_layers[name].data.foreach_set("uv", uv)
		me.update()
	finally:
		if tmp.mode != "OBJECT":
			bpy.ops.object.mode_set(mode="OBJECT")
		bpy.data.objects.remove(tmp)
		bpy.data.meshes.remove(tmp_me)
		for o in selected:
			o.select_set(True)
		view_layer.objects.active = prev_active


def back_cut(ob):
	"""The edges of the cut down the back of the head: from the crown along the mesh's centre line to its lower
	end. Found as the shortest way along edges that stays near the middle (so it works without an exact centre
	loop). Returns edge numbers."""
	me = ob.data
	co = _coords(ob)
	c = head_centre(co)
	bm = bmesh.new()
	bm.from_mesh(me)
	bm.verts.ensure_lookup_table()
	bm.edges.ensure_lookup_table()
	back = [v.index for v in bm.verts if co[v.index, 1] > c[1]]
	if not back:
		bm.free()
		raise RuntimeError("The head has no back to cut the layout along.")
	back_a = np.array(back)
	crown = int(back_a[np.argmin(np.abs(co[back_a, 0] - c[0]) * 4 + (co[:, 2].max() - co[back_a, 2]))])
	crown_front = int(np.argmin(np.abs(co[:, 0] - c[0]) * 4 + (co[:, 2].max() - co[:, 2]) + np.abs(co[:, 1] - c[1]) * 2))
	# the lowest back vertex near the middle: on the mesh's open lower edge if it has one
	border = [v.index for v in bm.verts if v.is_boundary and co[v.index, 1] > c[1]]
	pool = np.array(border if border else back)
	low = int(pool[np.argmin(np.abs(co[pool, 0] - c[0]) * 4 + (co[pool, 2] - co[:, 2].min()))])
	import heapq
	dist = {crown_front: 0.0}
	prev = {}
	heap = [(0.0, crown_front)]
	done = set()
	while heap:
		dcur, vi = heapq.heappop(heap)
		if vi in done:
			continue
		done.add(vi)
		if vi == low:
			break
		for e in bm.verts[vi].link_edges:
			o = e.other_vert(bm.verts[vi]).index
			if o in done or co[o, 1] < c[1] - 0.02:        # the cut stays on the back half
				continue
			mid = 0.5 * (co[vi] + co[o])
			cost = e.calc_length() * (1 + 400 * abs(mid[0] - c[0]))
			if dcur + cost < dist.get(o, 1e18):
				dist[o] = dcur + cost
				prev[o] = (vi, e.index)
				heapq.heappush(heap, (dcur + cost, o))
	edges = []
	vi = low
	while vi in prev:
		vi, ei = prev[vi]
		edges.append(ei)
	bm.free()
	if len(edges) < 3:
		raise RuntimeError("No way down the back of the head was found for the cut.")
	return edges


def _upright(ob, name, sel=None):
	"""Turn an unwrapped island so the head's up is the picture's up and its left is left (seen from the front)."""
	co = _coords(ob)
	lv = _loops(ob)[0]
	uv = _read(ob, name)
	idx = np.arange(len(uv)) if sel is None else np.where(sel)[0]
	p = uv[idx] - uv[idx].mean(0)
	t = np.stack([co[lv[idx], 0], co[lv[idx], 2]], 1)
	t = t - t.mean(0)
	# the best turn (and flip, if the unwrap came out mirrored) from the island to (x, z)
	m = p.T @ t
	U, _, Vt = np.linalg.svd(m)
	R = (U @ Vt).T
	uv = uv.copy()
	uv[idx] = p @ R.T
	return uv


def make_butterfly(ob, name, chin_z=None):
	_new_layer(ob, name)
	_unwrap(ob, name, back_cut(ob))
	_write(ob, name, _fit(_upright(ob, name)))


def make_maxface(ob, name, chin_z=None):
	me = ob.data
	face = face_polygons(ob, chin_z)
	if face.sum() < 20:
		raise RuntimeError("The face could not be told from the rest of the head for this layout.")
	lv, lp, start, total = _loops(ob)
	# the seams: around the face, and down the back
	bm = bmesh.new()
	bm.from_mesh(me)
	bm.edges.ensure_lookup_table()
	bm.faces.ensure_lookup_table()
	# only the largest joined-up piece is the face (not an eye socket's or the mouth's own little island)
	seen = np.zeros(len(face), bool)
	best = []
	for f0 in np.where(face)[0]:
		if seen[f0]:
			continue
		piece, stack = [], [int(f0)]
		seen[f0] = True
		while stack:
			fi = stack.pop()
			piece.append(fi)
			for e in bm.faces[fi].edges:
				for g in e.link_faces:
					if face[g.index] and not seen[g.index]:
						seen[g.index] = True
						stack.append(g.index)
		if len(piece) > len(best):
			best = piece
	face = np.zeros(len(face), bool)
	face[best] = True
	rim = [e.index for e in bm.edges if len(e.link_faces) == 2 and face[e.link_faces[0].index] != face[e.link_faces[1].index]]
	bm.free()
	_new_layer(ob, name)
	_unwrap(ob, name, set(rim) | set(back_cut(ob)))
	in_face = face[lp]
	uv = _upright(ob, name, in_face)
	me.uv_layers[name].data.foreach_set("uv", uv.reshape(-1))
	uv = _upright(ob, name, ~in_face)
	side = FACE_SHARE ** 0.5
	# the face: as large as it goes in the left part; the rest turned on its side into the strip that is left
	fb = uv[in_face]
	aspect = (fb[:, 0].max() - fb[:, 0].min()) / max(fb[:, 1].max() - fb[:, 1].min(), 1e-9)
	fw = side * 0.82       # the part of the width the face gets; the rest of the head stands beside it
	uv = _fit(uv, (0.0, 0.0, fw, 1.0), 0.008, in_face)
	rest = uv[~in_face]
	if (rest[:, 0].max() - rest[:, 0].min()) > (rest[:, 1].max() - rest[:, 1].min()):       # lying down: stand it up
		rest = np.stack([-rest[:, 1], rest[:, 0]], 1)
		uv[~in_face] = rest
	uv = _fit(uv, (fw, 0.0, 1.0, 1.0), 0.008, ~in_face)
	_write(ob, name, uv)


MAKERS = {"spherical": make_spherical, "butterfly": make_butterfly, "maxface": make_maxface}


# ---------------------------------------------------------------- measures
def layout_stats(ob, uv_name=None, size=(2048, 2048), chin_z=None):
	"""Numbers for a UV map (the mesh's active one when uv_name is None), over the face polygons:
	texels per square centimetre at the given texture size, the share of the picture the face takes, and how
	unevenly the face is stretched (each polygon's texel density against the face's middle value; 1 = even)."""
	me = ob.data
	name = uv_name or me.uv_layers.active.name
	co = _coords(ob)
	lv, lp, start, total = _loops(ob)
	uv = _read(ob, name)
	face = face_polygons(ob, chin_z)
	a3 = np.empty(len(me.polygons))
	me.polygons.foreach_get("area", a3)
	x, y = uv[:, 0], uv[:, 1]
	nxt = np.arange(len(uv)) + 1
	ends = start + total
	nxt[ends - 1] = start
	cross = x * y[nxt] - x[nxt] * y
	a2 = np.abs(np.add.reduceat(cross, start)) * 0.5
	f = face & (a3 > 1e-12)
	dens = a2[f] * size[0] * size[1] / (a3[f] * 1e4)        # texels per cm^2, per polygon
	mid = np.median(dens)
	stretch = np.maximum(dens / mid, mid / np.maximum(dens, 1e-12))
	return {"uv_map": name, "face_polygons": int(f.sum()),
	        "face_texels_per_cm2": round(float(a2[f].sum() * size[0] * size[1] / (a3[f].sum() * 1e4)), 1),
	        "face_share_pct": round(float(a2[f].sum() * 100), 1),
	        "stretch_mean": round(float(np.average(stretch, weights=a3[f])), 3),
	        "stretch_p95": round(float(np.percentile(stretch, 95)), 3)}


# ---------------------------------------------------------------- showing a texture made in a layout
NODE = "FaceOff UV"
EXTRA_PICTURES, NORMAL_MAP = ("FaceOff Normal", "FaceOff Roughness"), "FaceOff Normal Map"       # texture_out.py's nodes
PREV_NODE, PREV_SOCKET = "faceoff_prev_node", "faceoff_prev_socket"
TEXTURES = "faceoff_layout_textures"       # on the head object: which made texture belongs to which layout


def use_uv_map(mat, image_node, uv_name):
	"""Make a picture node of a material read the UV map `uv_name` (None: the mesh's own, by removing our node).
	Going back to the mesh's own map leaves the material as it was before a layout was used: what fed the picture
	node's Vector input before (a mapping node, say) is connected again, and the extra maps read the mesh's own
	map too."""
	nt = mat.node_tree
	node = nt.nodes.get(NODE)
	vector = image_node.inputs["Vector"]
	if uv_name is None:
		if node is not None:
			prev, sock = node.get(PREV_NODE), node.get(PREV_SOCKET)
			nt.nodes.remove(node)
			src = nt.nodes.get(prev) if prev else None
			out = next((o for o in src.outputs if o.identifier == sock), None) if src is not None else None
			if out is not None and not vector.links:
				nt.links.new(out, vector)
		nm = nt.nodes.get(NORMAL_MAP)
		if nm is not None:
			nm.uv_map = ""
		return
	if node is None:
		before = next((l for l in vector.links), None)
		node = nt.nodes.new("ShaderNodeUVMap")
		node.name = node.label = NODE
		node.location = (image_node.location.x - 220, image_node.location.y)
		if before is not None:       # remembered, so that going back to the mesh's own map can put it back
			node[PREV_NODE], node[PREV_SOCKET] = before.from_node.name, before.from_socket.identifier
	node.uv_map = uv_name
	if not any(l.from_node == node for l in vector.links):
		nt.links.new(node.outputs["UV"], vector)
	for name in EXTRA_PICTURES:       # the extra maps were made for the texture that is shown: they follow it
		n = nt.nodes.get(name)
		if n is not None and not any(l.from_node == node for l in n.inputs["Vector"].links):
			nt.links.new(node.outputs["UV"], n.inputs["Vector"])
	nm = nt.nodes.get(NORMAL_MAP)
	if nm is not None:
		nm.uv_map = uv_name


def shown_layout(mat):
	"""Which layout the material's texture is read in now: "own", or the layout our UV node names."""
	node = mat.node_tree.nodes.get(NODE) if mat is not None and mat.node_tree else None
	name = node.uv_map if node is not None else ""
	return name[len(PREFIX):] if name.startswith(PREFIX) else "own"


def textures(ob):
	"""{layout: path of the texture last made for it} for a head (kept on the object, so it is in the .blend and
	follows undo). Layouts whose file is gone are left out."""
	try:
		d = json.loads(ob.get(TEXTURES) or "{}")
	except (TypeError, ValueError):
		d = {}
	return {k: v for k, v in d.items() if isinstance(v, str) and os.path.exists(v)}


def remember_texture(ob, layout, path):
	"""Note that `path` is the texture made for `layout` ("own" or a Face-Off layout)."""
	d = textures(ob)
	d[layout or "own"] = path
	ob[TEXTURES] = json.dumps(d)


def forget_textures(ob):
	if TEXTURES in ob:
		del ob[TEXTURES]
