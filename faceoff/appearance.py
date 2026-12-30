# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off appearance: the net (the head's mesh drawn over the photo) and the pins, and how they look.

What is drawn over a photo, in this order:
	the net            the head's edges in the base colour, hidden where the head itself is in front of them
	facial features    the loops round the lips, eyes, brows and nose in a second colour
	midlines           the centre line of the face and the line through the eyes
	the outline        where the surface turns away from the camera (Face-Off's own extra)
	the pins           hand pins (red; green while dragged; cyan when selected), the automatic points, the spot
	                   on the surface each hand pin holds, and a dashed cyan line for how far that spot still is

The settings live on the scene (scene.faceoff_look, see ui_appearance.py). The edge sets are worked out once per
mesh (_topology) and once per fit and photo (_net_for); the GPU batches are rebuilt only when the fit, the photo,
the zoom or a setting changes, not on every redraw.

ui.py keeps the shared state (ui._state) and imports _topology, _net_for and draw_pins from here.
"""
from collections import deque

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

from . import engine as E

# base mesh colour, facial features colour: the eight schemes
SCHEMES = {
	"K": ((0.03, 0.03, 0.03), (0.0, 0.0, 0.85)),
	"R": ((0.3, 0.0, 0.0), (0.0, 0.4, 0.7)),
	"G": ((0.0, 0.2, 0.0), (0.4, 0.0, 0.4)),
	"B": ((0.0, 0.0, 0.3), (0.4, 0.75, 0.0)),
	"C": ((0.0, 0.3, 0.3), (0.4, 0.0, 0.0)),
	"M": ((0.3, 0.0, 0.3), (0.0, 0.55, 0.0)),
	"Y": ((0.2, 0.2, 0.0), (0.0, 0.0, 0.4)),
	"W": ((1.0, 1.0, 1.0), (0.0, 0.0, 0.4)),
}
SCHEME_NAMES = {"K": "Black", "R": "Red", "G": "Green", "B": "Blue", "C": "Cyan", "M": "Magenta", "Y": "Yellow",
                "W": "White"}
# every setting and its default; the groups are what the Reset buttons put back
WIRE_DEFAULTS = {"scheme": "K", "base_color": SCHEMES["K"][0], "feature_color": SCHEMES["K"][1],
                 "midline_color": (0.96, 0.008, 0.616), "outline_color": (0.3, 0.95, 1.0), "show_features": True,
                 "show_midlines": True, "show_outline": True, "opacity": 0.5, "adaptive_opacity": True,
                 "backface_culling": True}
PIN_DEFAULTS = {"pin_size": 7.0, "pin_sensitivity": 16.0}
TOOL_DEFAULTS = {"live_drag": True, "lock_view": True, "grab_size": 0.04}
DEFAULTS = {**WIRE_DEFAULTS, **PIN_DEFAULTS, **TOOL_DEFAULTS}
SURFACE_PIN_SCALE = 0.85          # the spot on the surface is drawn a little smaller than the pin

PIN = (1.0, 0.15, 0.15, 1.0)
PIN_DRAGGED = (0.1, 1.0, 0.2, 1.0)
PIN_SELECTED = (0.0, 1.0, 1.0, 1.0)
PIN_AUTO = (0.2, 1.0, 0.4, 0.7)
SURFACE_POINT = (0.0, 1.0, 1.0, 0.5)
MISS_LINE = (0.0, 1.0, 1.0, 0.5)          # cyan, half transparent, dashed (parity P13)
DASH_PX, GAP_PX = 6.0, 4.0
NOTE = (1.0, 0.0, 1.0, 1.0)

# MediaPipe face points along each facial feature, in order (True: the loop closes)
FEATURES = (
	((61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185), True),      # lips, outer
	((78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191), True),      # lips, inner
	((263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466), True),                 # eye
	((33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246), True),                    # eye
	((276, 283, 282, 295, 285, 336, 296, 334, 293, 300), True),                                               # brow
	((46, 53, 52, 65, 55, 107, 66, 105, 63, 70), True),                                                       # brow
	((168, 6, 197, 195, 5, 4, 1, 19, 94, 2), False),                                                          # nose, ridge
	((64, 48, 115, 220, 45, 4, 275, 440, 344, 278, 294), False),                                              # nose, tip
	((98, 97, 2, 326, 327), False),                                                                           # nose, base
)
CENTRE_LINE = (10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 13, 14, 17, 18, 200, 199, 175, 152)
EYE_LINE = (234, 33, 133, 168, 362, 263, 454)


def _ui():
	from . import ui
	return ui


def look_of(context):
	"""The appearance settings of this scene, or None before they are registered."""
	return getattr(context.scene, "faceoff_look", None)


def setting(look, name):
	return getattr(look, name) if look is not None else DEFAULTS[name]


def pin_colours():
	"""(pin, selected pin): the two colours kept in the preferences (P1-14), PIN and PIN_SELECTED when they
	cannot be read."""
	try:
		from . import prefs
		return (*prefs.get("pin_color"), PIN[3]), (*prefs.get("pin_selected_color"), PIN_SELECTED[3])
	except Exception:
		return PIN, PIN_SELECTED


def screen_scale(context):
	"""Pins and lines grow on large screens: min(width / 1920, height / 1080), never below 1."""
	win = context.window
	if win is None:
		return 1.0
	return max(1.0, min(win.width / 1920.0, win.height / 1080.0))


# ---------------------------------------------------------------- which edges belong to what
def _path(adj, a, b, limit=16):
	"""The shortest way along mesh edges from vertex a to vertex b, as a list of vertices (None if too far)."""
	if a == b:
		return [a]
	prev = {a: None}
	todo = deque([(a, 0)])
	while todo:
		v, d = todo.popleft()
		if d >= limit:
			continue
		for n in adj.get(v, ()):
			if n in prev:
				continue
			prev[n] = v
			if n == b:
				out = [b]
				while prev[out[-1]] is not None:
					out.append(prev[out[-1]])
				return out[::-1]
			todo.append((n, d + 1))
	return None


def chain_edges(adj, lm_vert, chain, closed):
	"""The mesh edges that join the bound face points of `chain` one after the other."""
	pts = [lm_vert[i] for i in chain if i < len(lm_vert) and lm_vert[i] >= 0]
	out = set()
	if len(pts) < 2:
		return out
	for a, b in zip(pts, pts[1:] + ([pts[0]] if closed else [])):
		path = _path(adj, a, b)
		for p, q in zip(path or (), (path or ())[1:]):
			out.add((p, q) if p < q else (q, p))
	return out


def special_edges(edges, lm_vert, x):
	"""For the edges (k, 2): which are facial features and which are midlines. lm_vert: the vertex of each
	MediaPipe face point (-1 where none), x: every vertex's sideways position (0 is the middle of the head)."""
	n = len(edges)
	is_feature, is_mid = np.zeros(n, bool), np.zeros(n, bool)
	if not n:
		return is_feature, is_mid
	index, adj = {}, {}
	for i, (a, b) in enumerate(edges.tolist()):
		index[(a, b) if a < b else (b, a)] = i
		adj.setdefault(a, []).append(b)
		adj.setdefault(b, []).append(a)
	if lm_vert:
		for chain, closed in FEATURES:
			for e in chain_edges(adj, lm_vert, chain, closed):
				is_feature[index[e]] = True
	centre = (np.abs(x[edges[:, 0]]) < 5e-4) & (np.abs(x[edges[:, 1]]) < 5e-4)
	if centre.sum() >= 20:              # the mesh has a centre loop
		is_mid |= centre
	elif lm_vert:
		for e in chain_edges(adj, lm_vert, CENTRE_LINE, False):
			is_mid[index[e]] = True
	if lm_vert:
		for e in chain_edges(adj, lm_vert, EYE_LINE, False):
			is_mid[index[e]] = True
	return is_feature, is_mid & ~is_feature


def _topology(ob, chin_z, lm_vert=None):
	"""Edges of the head (above the neck), each with its one or two faces, the faces as triangles, and which
	edges are facial features or midlines. Cached per mesh; the vertex order matches E.projected()."""
	st = _ui()._state
	lm_key = (len(lm_vert), sum(lm_vert)) if lm_vert else None
	key = (ob.name, len(ob.data.vertices), len(ob.data.polygons), round(chin_z or 0, 4), lm_key)
	if st["topo"] and st["topo"]["key"] == key:
		return st["topo"]
	me = ob.data
	n = len(me.vertices)
	co = np.empty(n * 3)
	me.vertices.foreach_get("co", co)
	world = E.canon_world(ob) @ np.c_[co.reshape(n, 3), np.ones(n)].T      # the frame chin_z is in (head scale 1)
	z = world[2]
	keep = z > (chin_z - 0.12) if chin_z is not None else np.ones(n, bool)
	faces_of = {}
	for p in me.polygons:
		vs = p.vertices
		for i in range(len(vs)):
			a, b = vs[i], vs[(i + 1) % len(vs)]
			faces_of.setdefault((a, b) if a < b else (b, a), []).append(p.index)
	edges, f0, f1 = [], [], []
	for (a, b), fs in faces_of.items():
		if keep[a] and keep[b]:
			edges.append((a, b))
			f0.append(fs[0])
			f1.append(fs[1] if len(fs) > 1 else -1)
	me.calc_loop_triangles()
	tris = np.empty(len(me.loop_triangles) * 3, np.int32)
	me.loop_triangles.foreach_get("vertices", tris)
	tri_poly = np.empty(len(me.loop_triangles), np.int32)
	me.loop_triangles.foreach_get("polygon_index", tri_poly)
	edges = np.array(edges, np.int32).reshape(-1, 2)
	try:
		is_feature, is_mid = special_edges(edges, lm_vert, world[0])
	except Exception as e:              # colours only: never let them stop the net
		E.log("facial features not found on the mesh:", e)
		is_feature, is_mid = np.zeros(len(edges), bool), np.zeros(len(edges), bool)
	st["topo"] = {"key": key, "edges": edges, "f0": np.array(f0, np.int64), "f1": np.array(f1, np.int64),
	              "tris": tris.reshape(-1, 3), "tri_poly": tri_poly, "n_polys": len(me.polygons),
	              "is_feature": is_feature, "is_mid": is_mid}
	return st["topo"]


def _net_for(s, px, facing):
	"""Split the head's edges, as seen through one photo's camera, into the net (faces turned to the camera)
	and the outline (where the surface turns away: jaw, cheeks, ears, top of the head). The net is also given
	in its three colours: base, features and midlines."""
	ob = E.head_object(s)
	bind = s.get("bind") or {}
	topo = _topology(ob, bind.get("chin_z"), bind.get("lm_vert"))
	t = topo["tris"]
	a, b, c = px[t[:, 0]], px[t[:, 1]], px[t[:, 2]]
	area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
	poly_area = np.bincount(topo["tri_poly"], weights=area, minlength=topo["n_polys"])
	# which winding means "towards the camera" depends on the mesh: take the one the vertex normals agree with
	poly_vfacing = np.bincount(topo["tri_poly"], weights=facing[t].mean(1) - 0.5, minlength=topo["n_polys"])
	sign = 1.0 if (np.sign(poly_area) * np.sign(poly_vfacing)).sum() >= 0 else -1.0
	front = poly_area * sign > 0
	e, f0, f1 = topo["edges"], topo["f0"], topo["f1"]
	if not len(e):
		none = np.zeros((0, 2), np.int32)
		return {"net": none, "outline": none, "base": none, "features": none, "midlines": none, "all": none,
		        "front_tris": t[:0], "topo": topo}
	fr0 = front[f0]
	fr1 = np.where(f1 >= 0, front[np.maximum(f1, 0)], False)
	both = fr0 & fr1
	outline = e[(fr0 != fr1) & (f1 >= 0)]
	border = e[(f1 < 0) & fr0]          # the cut at the neck
	feat, mid = topo["is_feature"], topo["is_mid"]
	return {"net": e[both], "outline": np.concatenate([outline, border]) if len(border) else outline,
	        "base": e[both & ~feat & ~mid], "features": e[both & feat], "midlines": e[both & mid],
	        "front_tris": t[front[topo["tri_poly"]]], "topo": topo}


def camera_depth(s, view):
	"""How far in front of this photo's camera every head vertex is (metres), expression included."""
	ob = E.head_object(s)
	X = E.current_coords(s)
	if view.get("expr"):
		X0 = E.rest_coords(ob)
		for k, e in view["expr"].items():
			kc = E.key_coords(ob, k)
			if kc is not None:
				X = X + e * (kc - X0)
	if view.get("neck"):
		X = X + E.M.neck_offsets(s, view, E.rest_coords(ob))
	cam = E.view_cam(view)
	R, t = np.array(cam["R"]), np.array(cam["t"])
	return (X @ R.T + t)[:, 2]


def _depth_for(st, s, view, proj):
	"""camera_depth, kept for as long as the photo's projection is the same array (a fit or a drag replaces it)."""
	kept = st.setdefault("depth", {}).get(view["name"])
	if kept is not None and kept[0] is proj:
		return kept[1]
	try:
		z = camera_depth(s, view)
	except Exception as e:
		E.log("depth not worked out, the net is drawn without hiding:", e)
		z = None
	st["depth"][view["name"]] = (proj, z)
	return z


# ---------------------------------------------------------------- what to draw (no GPU here: tests use it)
def adaptive_factor(look, view, rect):
	"""Adaptive opacity: the net fades when the photo is drawn smaller than it is (zoomed out)."""
	if not setting(look, "adaptive_opacity"):
		return 1.0
	return float(min(1.0, max(0.0, (rect[2] - rect[0]) / max(1.0, view["size"][0]))))


def look_signature(look):
	out = []
	for k in WIRE_DEFAULTS:
		v = setting(look, k)
		out.append(tuple(round(c, 4) for c in v) if not isinstance(v, (bool, int, float, str)) else v)
	return tuple(out)


def net_layers(look, view, rect, net, scale=1.0):
	"""The net as a list of layers to draw in order: (name, edges (k, 2), line width, colour rgba)."""
	alpha = setting(look, "opacity") * adaptive_factor(look, view, rect)
	base_c = tuple(setting(look, "base_color"))
	feat_c = tuple(setting(look, "feature_color")) if setting(look, "show_features") else base_c
	mid_c = tuple(setting(look, "midline_color")) if setting(look, "show_midlines") else base_c
	if setting(look, "backface_culling"):
		base, feat, mid = net["base"], net["features"], net["midlines"]
	else:                                # every edge of the head, also the far side
		topo = net["topo"]
		e, f, m = topo["edges"], topo["is_feature"], topo["is_mid"]
		base, feat, mid = e[~f & ~m], e[f], e[m]
	layers = [("base", base, 1.0 * scale, base_c + (alpha,)),
	          ("features", feat, (1.6 if feat_c != base_c else 1.0) * scale, feat_c + (alpha,)),
	          ("midlines", mid, (1.6 if mid_c != base_c else 1.0) * scale, mid_c + (alpha,))]
	if setting(look, "show_outline"):
		layers.append(("outline", net["outline"], 2.2 * scale, tuple(setting(look, "outline_color")) + (min(1.0, alpha * 1.9),)))
	return [l for l in layers if len(l[1])]


def screen_points(view, rect, proj, depth=None):
	"""Photo pixels (n, 2) -> region pixels (n, 3). z is 0, or with depth the height the GPU's depth test uses:
	+90 nearest the camera, -90 farthest. Also returns how many z units make 4 mm."""
	x0, y0, x1, y1 = rect
	w, h = view["size"]
	out = np.zeros((len(proj), 3), np.float32)
	out[:, 0] = x0 + proj[:, 0] / w * (x1 - x0)
	out[:, 1] = y1 - proj[:, 1] / h * (y1 - y0)
	bias = 0.0
	if depth is not None:
		ok = np.isfinite(depth)
		lo, hi = float(depth[ok].min()), float(depth[ok].max())
		span = max(hi - lo, 1e-6)
		out[:, 2] = 90.0 - 180.0 * (np.clip(depth, lo, hi) - lo) / span
		bias = 180.0 * 0.004 / span
	return out, bias


def pin_marks(view, rect, proj, show_auto, selected=(), dragged=()):
	"""Where the pins are on screen: lists of (x, y) for hand pins, selected pins, dragged pins, automatic points
	and surface spots, and the miss lines as point pairs (drawn dashed)."""
	UI = _ui()
	out = {"manual": [], "selected": [], "dragged": [], "auto": [], "surface": [], "lines": []}
	for i, p in enumerate(view["pins"]):
		manual = p["kind"] == "manual"
		if not manual and not show_auto:
			continue
		t = UI.photo_to_screen(view, rect, *E.px_from_uv(view, p["uv"]))
		group = "dragged" if i in dragged else "selected" if i in selected else "manual" if manual else "auto"
		out[group].append(t)
		if proj is not None and p["v"] < len(proj):
			n = UI.photo_to_screen(view, rect, *proj[p["v"]])
			if manual:
				out["surface"].append(n)
			if manual or abs(n[0] - t[0]) + abs(n[1] - t[1]) > 4:
				out["lines"] += [t, n]
	return out


# ---------------------------------------------------------------- drawing
def _ortho(width, height):
	"""Region pixels to the screen, with z from -100 (far) to 100 (near)."""
	return Matrix(((2.0 / width, 0, 0, -1), (0, 2.0 / height, 0, -1), (0, 0, -0.01, 0), (0, 0, 0, 1)))


def confidence_colours(context, s):
	"""P2-03a: one colour per vertex of the head for the net's confidence layer, or None when it is off (or there is
	nothing to show yet). The colours come from ui_confidence, which holds the switch."""
	try:
		from . import ui_confidence as UC
		colours = UC.net_colours(context, s)
		if colours is None:             # P2-04: Show stiffness, when Confidence is not drawing
			from . import ui_regions as UR
			colours = UR.net_colours(context, s)
		return colours
	except Exception as e:              # noqa: BLE001 - colours only: never let them stop the net
		E.log("confidence colours not drawn:", e)
		return None


def build_net_batches(look, view, rect, proj, net, depth, scale=1.0, colours=None):
	"""The GPU batches for one photo's net: {"tris": batch or None, "lines": [(batch, width, colour)], "smooth":
	[(batch, width)]}. With colours (a colour per head vertex, P2-03a) the net's base edges are drawn in them, one
	colour per vertex running along each edge (POLYLINE_SMOOTH_COLOR), in place of the flat base layer."""
	culling = bool(setting(look, "backface_culling")) and depth is not None
	pts, bias = screen_points(view, rect, proj, depth if culling else None)
	line_shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
	out = {"tris": None, "lines": [], "smooth": [], "depth": culling}
	if culling and len(net["front_tris"]):
		back = pts.copy()
		back[:, 2] -= bias               # the surface sits a little behind its own edges
		tri_shader = gpu.shader.from_builtin("UNIFORM_COLOR")
		out["tris"] = batch_for_shader(tri_shader, "TRIS", {"pos": back}, indices=net["front_tris"].astype(np.int32))
	for layer, edges, width, colour in net_layers(look, view, rect, net, scale):
		if layer == "base" and colours is not None:
			shader = gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR")
			col = np.array(colours, np.float32)[edges.ravel()]
			col[:, 3] *= min(1.0, max(0.5, colour[3] * 1.8))          # a little stronger than the grey net it replaces
			out["smooth"].append((batch_for_shader(shader, "LINES", {"pos": pts[edges.ravel()], "color": col}), width * 1.5))
			continue
		out["lines"].append((batch_for_shader(line_shader, "LINES", {"pos": pts[edges.ravel()]}), width, colour))
	return out


def draw_net_batches(batches, width, height):
	"""Draw what build_net_batches made into the bound framebuffer (the viewport, or a test's off-screen one)."""
	line_shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
	with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
		gpu.matrix.load_identity()
		gpu.matrix.load_projection_matrix(_ortho(width, height))
		if batches["tris"] is not None:
			# first the head's surface into the depth buffer only, so that the nose, the ears and the near cheek hide
			# the edges behind them
			gpu.state.active_framebuffer_get().clear(depth=1.0)
			gpu.state.depth_test_set("LESS_EQUAL")
			gpu.state.depth_mask_set(True)
			gpu.state.color_mask_set(False, False, False, False)
			tri_shader = gpu.shader.from_builtin("UNIFORM_COLOR")
			tri_shader.bind()
			tri_shader.uniform_float("color", (0.0, 0.0, 0.0, 1.0))
			batches["tris"].draw(tri_shader)
			gpu.state.color_mask_set(True, True, True, True)
			gpu.state.depth_mask_set(False)
		gpu.state.blend_set("ALPHA")
		if batches.get("smooth"):
			smooth = gpu.shader.from_builtin("POLYLINE_SMOOTH_COLOR")
			smooth.bind()
			smooth.uniform_float("viewportSize", (width, height))
			for batch, line_width in batches["smooth"]:
				smooth.uniform_float("lineWidth", line_width)
				batch.draw(smooth)
		line_shader.bind()
		line_shader.uniform_float("viewportSize", (width, height))
		for batch, line_width, colour in batches["lines"]:
			line_shader.uniform_float("lineWidth", line_width)
			line_shader.uniform_float("color", colour)
			batch.draw(line_shader)
		gpu.state.blend_set("NONE")
		gpu.state.depth_test_set("NONE")
		gpu.state.depth_mask_set(False)


def _draw_net(context, st, s, view, rect, proj, net, look):
	region = context.region
	scale = screen_scale(context)
	sig = (view["name"], tuple(round(c, 1) for c in rect), region.width, region.height, look_signature(look), scale)
	colours = confidence_colours(context, s)           # P2-03a: None unless Confidence is on and a fit has measured it
	kept = st.setdefault("draw", {})
	if kept.get("proj") is not proj or kept.get("net") is not net or kept.get("sig") != sig 			or kept.get("colours") is not colours:
		depth = _depth_for(st, s, view, proj) if setting(look, "backface_culling") else None
		kept.clear()
		kept.update(proj=proj, net=net, sig=sig, colours=colours,
		            batches=build_net_batches(look, view, rect, proj, net, depth, scale, colours))
		st["draw_builds"] = st.get("draw_builds", 0) + 1
	draw_net_batches(kept["batches"], region.width, region.height)


def disc_batch(shader, pts, size, segments=20):
	"""Round dots: one little fan of triangles for each point (a GPU point is a square), `size` pixels across."""
	P = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
	n = len(P)
	a = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
	ring = (np.stack([np.cos(a), np.sin(a)], axis=1) * (size / 2.0)).astype(np.float32)
	verts = np.empty((n, segments + 1, 2), dtype=np.float32)
	verts[:, 0] = P
	verts[:, 1:] = P[:, None, :] + ring[None]
	k = np.arange(segments)
	tri = np.stack([np.zeros(segments, dtype=np.int32), 1 + k, 1 + (k + 1) % segments], axis=1).astype(np.int32)
	idx = (tri[None] + (np.arange(n, dtype=np.int32) * (segments + 1))[:, None, None]).reshape(-1, 3)
	return batch_for_shader(shader, "TRIS", {"pos": verts.reshape(-1, 2)}, indices=idx)


def dash_segments(pairs, dash=DASH_PX, gap=GAP_PX):
	"""Cut each line given as two points (a flat list [a0, b0, a1, b1, ...]) into dashes: a flat list of points."""
	out = []
	period = dash + gap
	for i in range(0, len(pairs) - 1, 2):
		a = np.asarray(pairs[i], dtype=np.float64)
		b = np.asarray(pairs[i + 1], dtype=np.float64)
		length = float(np.hypot(*(b - a)))
		if length < 1e-6:
			continue
		starts = np.arange(0.0, length, period)
		ends = np.minimum(starts + dash, length)
		d = (b - a) / length
		for s0, s1 in zip(starts, ends):
			out.append(tuple(a + d * s0))
			out.append(tuple(a + d * s1))
	return out


def _points(shader, pts, size, colour):
	if pts:
		shader.uniform_float("color", colour)
		disc_batch(shader, pts, size).draw(shader)


def _draw_marks(context, st, view, rect, proj, look):
	sc = context.scene
	scale = screen_scale(context)
	size = setting(look, "pin_size") * scale
	drag = st.get("drag")
	marks = pin_marks(view, rect, proj, sc.faceoff_show_auto, st.get("selected") or (), (drag or {}).get("group") or ())
	shader = gpu.shader.from_builtin("UNIFORM_COLOR")
	gpu.state.blend_set("ALPHA")
	shader.bind()
	if marks["lines"]:
		dashes = dash_segments(marks["lines"], DASH_PX * scale, GAP_PX * scale)
		if dashes:
			gpu.state.line_width_set(1.5)
			shader.uniform_float("color", MISS_LINE)
			batch_for_shader(shader, "LINES", {"pos": dashes}).draw(shader)
	_points(shader, marks["auto"], max(2.0, size * 0.4), PIN_AUTO)
	_points(shader, marks["surface"], max(2.0, size * SURFACE_PIN_SCALE), SURFACE_POINT)
	hand = marks["manual"] + marks["selected"] + marks["dragged"]
	_points(shader, hand, size + 3 * scale, (0.0, 0.0, 0.0, 1.0))
	pin, pin_selected = pin_colours()
	_points(shader, marks["manual"], size, pin)
	_points(shader, marks["selected"], size, pin_selected)
	_points(shader, marks["dragged"], size, PIN_DRAGGED)
	box = st.get("box")
	if box:
		(ax, ay), (bx, by) = box["start"], box["end"]
		gpu.state.line_width_set(1.0)
		shader.uniform_float("color", (1.0, 1.0, 1.0, 0.9))
		batch_for_shader(shader, "LINE_LOOP", {"pos": [(ax, ay), (bx, ay), (bx, by), (ax, by)]}).draw(shader)
	gpu.state.blend_set("NONE")
	gpu.state.point_size_set(1)
	gpu.state.line_width_set(1)


HELP = ("Click the head: new pin   Drag: move   Drag beside the head: select   Shift: add to selection",
        "Right-click, Delete, X: remove   Tab: hide   Middle mouse: slide   Ctrl Z: undo   Enter, Esc: leave")


def clear_width(context):
	"""The part of the 3D view's width that no sidebar or toolbar lies over: (left, right) in region pixels."""
	area, region = context.area, context.region
	left, right = 0.0, float(region.width)
	for r in (area.regions if area else ()):
		if r.type in {"UI", "TOOLS"} and r.width > 1 and r.x >= region.x and r.x + r.width <= region.x + region.width + 1:
			if r.x - region.x < region.width / 2:
				left = max(left, float(r.x + r.width - region.x))
			else:
				right = min(right, float(r.x - region.x))
	return (left, right) if right - left > 50 else (0.0, float(region.width))


def _draw_text(context, text, y, colour, size=12):
	font = 0
	ui_scale = context.preferences.system.ui_scale
	blf.size(font, size * ui_scale)
	blf.color(font, *colour)
	w, _ = blf.dimensions(font, text)
	left, right = clear_width(context)
	blf.position(font, max(left + 8.0, (left + right - w) / 2), y, 0)
	blf.draw(font, text)


def draw_pins():
	"""The draw handler of every 3D view (registered by ui.py)."""
	context = bpy.context
	UI = _ui()
	st = UI._state
	sc = context.scene
	view = UI.active_view(context)
	if view is None or sc.camera is None or sc.camera.name != "FF_" + view["name"]:
		return
	rect = UI.frame_rect(context)
	if rect is None:
		return
	if st.get("hidden"):                  # Tab in pin mode: the photo alone
		if st["pin_mode"]:
			_draw_text(context, "Press TAB to show wireframe", 60, NOTE, 14)
		return
	look = look_of(context)
	proj = st["proj"].get(view["name"])
	net = st["net"].get(view["name"])
	if sc.faceoff_net and proj is not None and net is not None:
		try:
			_draw_net(context, st, UI.session(), view, rect, proj, net, look)
		except Exception as e:           # a drawing fault must not print on every redraw: say it once
			if st.get("draw_fault") != str(e):
				st["draw_fault"] = str(e)
				E.log("the net could not be drawn:", e)
			gpu.state.depth_test_set("NONE")
			gpu.state.color_mask_set(True, True, True, True)
			gpu.state.blend_set("NONE")
	_draw_marks(context, st, view, rect, proj, look)
	E.FX.draw(context, UI.session(), view, rect)      # P2-00: Better fit's own drawing over the photo (outline, hints)
	if st["pin_mode"]:
		line = 18 * context.preferences.system.ui_scale
		_draw_text(context, HELP[0], 14 + line, (1.0, 1.0, 1.0, 0.85))
		_draw_text(context, HELP[1], 14, (1.0, 1.0, 1.0, 0.85))
