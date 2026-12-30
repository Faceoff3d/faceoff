# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The head model's own settings (P1-01, P1-02, P1-03): resolution, parts, scale.

Session fields:
    "head_resolution"  "low" | "mid" | "high"; the solver always fits the mid head (the mesh itself)
    "parts"            {part id: bool}, hidden parts are masked, never deleted
    "scale", "scale_pivot"   absolute head size and the point it grows about (the neck base)

Expressions, the eyelid and neck locks and "Show expression from" (P1-11) are not here: they are settings of
the session, read and written by model_settings.py and shown by ui_model.py. (Session format 4 kept a copy
of them in a "model" dictionary that the fit only half used; format 5 moved it into the settings.)

The engine reads pin_ok, scale_matrix and modifiers_off from here and calls after_apply; the rest is called by the
panel (ui_head.py) and the tests. Indices never change: parts are hidden with a Mask modifier and resolutions are
modifiers on the mid mesh, so pins, shape keys and the solver stay valid. The low head is a mesh of its own
(`<head>_Low`, a hidden child of the head) with a fixed topology and the mid head's shape keys.
"""
import numpy as np

from . import part_regions as PR

RESOLUTIONS = (("low", "Low", "About a quarter of the mid head's polygons, always the same ones (expressions and export keep them)"),
               ("mid", "Mid", "The head Face-Off fits (default)"),
               ("high", "High", "One subdivision level on the mid head; the mid head's own vertices stay where they are"))
PARTS = (("neck", "Neck", "The neck below the jaw"),
         ("back", "Back of head", "The skull behind the ears"),
         ("ears", "Ears", "Both ears"),
         ("eyes", "Eyes", "The eyeballs, with their lashes and the lining of the sockets"),
         ("brows", "Eyebrows", "The eyebrows"),
         ("eyelids", "Eyelids", "The lids round both eye openings"),
         ("nose", "Nose", "The bridge, the tip and the wings of the nose"),
         ("nostrils", "Nostrils", "The rims of both nostril openings"),
         ("mouth", "Mouth", "The lips and the skin between them and the nose"),
         ("chin", "Chin and jaw", "The face below the mouth, down to the neck"),
         ("cheeks", "Cheeks", "Both cheeks, from the eyes down to the mouth"),
         ("forehead", "Forehead", "The face above the eyebrows, up over the top of the head"))
BASE_PARTS = ("neck", "back", "ears")              # found from the head's outline (part_groups)
MESH_PARTS = BASE_PARTS + PR.DERIVED               # every part that is a region of the head mesh (the rest are objects)
PARTS_NOTE = ("Not offered: a mouth socket (the default heads have no mouth cavity; it was taken out so that the "
              "fit cannot fold it). The linings of the eye sockets go with Eyes.")
NO_OPENINGS = ("This mesh is not open at the eyes, the mouth and the nostrils the way the default heads are, so "
               "these parts cannot be found on it: {parts}. Paint a vertex group named part_<name> to set one "
               "yourself ({groups}).")
UNAVAILABLE = "faceoff_parts_unavailable"         # on the head object: the derived parts this mesh cannot have ("a,b")
OWN = "faceoff_parts_own"                         # on the head object: the derived groups Face-Off made itself ("a,b")
PRESETS = {"head_and_neck": {}, "head_only": {"neck": False},
           "face_only": {"neck": False, "back": False, "ears": False}}
SCALE_LIMITS = (0.01, 100.0)
MODIFIER_PARTS = "FaceOff_Parts"
MODIFIER_RES = "FaceOff_Resolution"
GROUP_HIDDEN = "FaceOff_hidden"
_hidden_cache = {}


# ---------------------------------------------------------------- what the engine asks
def pin_ok(session, vert):
	"""True for each pin vertex that is not on a hidden part (those pins are kept in the session, not used)."""
	hidden = hidden_vertices(session)
	if not len(hidden):
		return np.ones(len(vert), bool)
	return ~np.isin(vert, hidden)


def hidden_vertices(session):
	"""Indices of the head's vertices on hidden parts (from the stored part groups), else an empty array."""
	import bpy
	parts = session.get("parts") or {}
	off = [k for k, v in parts.items() if not v and k in MESH_PARTS]
	if not off:
		return np.zeros(0, int)
	ob = bpy.data.objects.get(session["head"])
	if ob is None:
		return np.zeros(0, int)
	key = (ob.name, tuple(sorted(off)), len(ob.data.vertices))
	if key not in _hidden_cache:
		out = set()
		for k in off:
			vg = ob.vertex_groups.get("part_" + k)
			if vg is None:
				continue
			out.update(v.index for v in ob.data.vertices if any(g.group == vg.index for g in v.groups))
		_hidden_cache.clear()
		_hidden_cache[key] = np.array(sorted(out), int)
	return _hidden_cache[key]


def start_over(session, remove_pins=False):
	"""Forget the fitted shape and the cameras. remove_pins=True also drops every pin, the automatic ones too
	(the panel's "Start over without pins", ui_model.py, removes the hand pins and fits again)."""
	from . import engine as E
	E.reset_shape(session)
	if remove_pins:
		for v in session["views"]:
			v["pins"] = []


# ---------------------------------------------------------------- scale (P1-03)
def scale_matrix(k, pivot):
	M = np.eye(4)
	M[:3, :3] *= k
	M[:3, 3] = np.asarray(pivot) - k * np.asarray(pivot)
	return M


def pivot_for(session):
	"""The neck base: below the chin by the width of the fade, under the middle of the head."""
	from . import engine as E
	if session.get("scale_pivot"):
		return list(session["scale_pivot"])
	ob = E.head_object(session)
	X = E.rest_coords(ob)
	top = X[:, 2].max()
	chin = (session.get("bind") or {}).get("chin_z", top - 0.24)
	z = chin - 0.07
	near = X[np.abs(X[:, 2] - z) < 0.03]
	c = near.mean(0) if len(near) else X.mean(0)
	return [float(c[0]), float(c[1]), float(z)]


def get_scale(session):
	return float(session.get("scale", 1.0))


def set_scale(session, k):
	"""Absolute head size. The head and its followers grow about the neck base; the cameras are placed again so
	every photo still lines up (the fit itself stays in the unscaled frame, see engine.canon_world)."""
	import bpy
	from . import engine as E
	lo, hi = SCALE_LIMITS
	k = float(min(max(k, lo), hi))
	pivot = pivot_for(session)
	session["scale_pivot"] = pivot
	names = [session["head"]] + list(session["followers"])
	for n in names:
		ob = bpy.data.objects.get(n)
		if ob is None:
			continue
		canon = E.canon_world(ob)
		off = E.home_offset(ob)                  # a head beside another keeps its place (the pivot is in the frame at home)
		if off.any():
			ob["faceoff_offset"] = [float(c) for c in off]
		ob["faceoff_scale"], ob["faceoff_pivot"] = k, pivot
		M = scale_matrix(k, pivot) @ canon
		M[:3, 3] += off
		ob.matrix_world = _mat(M)
	session["scale"] = k
	if _has_arkit(session):
		session["blendshapes_outdated"] = True
	E.place_cameras(session)
	bpy.context.view_layer.update()
	return k


def _mat(M):
	from mathutils import Matrix
	return Matrix(M.tolist())


def _has_arkit(session):
	from . import blendshapes as B
	from . import engine as E
	return bool(B.present(E.head_object(session)))


def head_height(session):
	"""Chin to crown on the fitted head at scale 1, in metres."""
	from . import engine as E
	X = E.current_coords(session)
	chin = X[session["bind"]["lm_vert"][152], 2] if session["bind"]["lm_vert"][152] >= 0 else session["bind"]["chin_z"]
	return float(X[:, 2].max() - chin)


def set_by_head_height(session, height_cm):
	"""Scale so that the chin-to-crown height is height_cm. Returns the scale."""
	if not session.get("bind"):
		raise RuntimeError("Fit the head first: the chin has to be found before the height can be set.")
	return set_scale(session, height_cm / 100.0 / head_height(session))


# ---------------------------------------------------------------- parts (P1-02)
def part_groups(session):
	"""Make the part vertex groups on the head (once): neck, back, ears, from the rest shape. Groups hold whole
	regions by position in the unscaled frame; the mesh is not changed."""
	import bpy
	from . import engine as E
	ob = E.head_object(session)
	X = E.rest_coords(ob)
	top = float(X[:, 2].max())
	chin = (session.get("bind") or {}).get("chin_z", top - 0.24)
	head = X[X[:, 2] > chin]
	half = float(np.abs(head[:, 0]).max())
	# the ear plane: the median depth of the widest vertices at ear height
	ear_h = X[(np.abs(X[:, 0]) > 0.85 * half) & (X[:, 2] > chin) & (X[:, 2] < top - 0.04)]
	ear_y = float(np.median(ear_h[:, 1])) if len(ear_h) else float(head[:, 1].mean())
	groups = {
		"neck": X[:, 2] < chin - 0.005,
		"back": (X[:, 1] > ear_y + 0.012) & (X[:, 2] >= chin - 0.005),
		"ears": (np.abs(X[:, 0]) > 0.80 * half) & (np.abs(X[:, 1] - ear_y) < 0.045) & (X[:, 2] > chin + 0.01)
		        & (X[:, 2] < top - 0.05),
	}
	made = {}
	for k, mask in groups.items():
		vg = ob.vertex_groups.get("part_" + k) or ob.vertex_groups.new(name="part_" + k)
		vg.remove(range(len(X)))
		idx = np.where(mask)[0].tolist()
		if idx:
			vg.add(idx, 1.0, "REPLACE")
		made[k] = len(idx)
	made.update(derived_groups(session, again=True))
	return made


def _faces(me):
	"""One tuple of vertex numbers per face."""
	v = np.empty(len(me.loops), np.int64)
	me.loops.foreach_get("vertex_index", v)
	start = np.empty(len(me.polygons), np.int64)
	total = np.empty(len(me.polygons), np.int64)
	me.polygons.foreach_get("loop_start", start)
	me.polygons.foreach_get("loop_total", total)
	v = v.tolist()
	return [tuple(v[a:a + n]) for a, n in zip(start.tolist(), total.tolist())]


def _in_group(ob, name):
	"""bool mask: the vertices in the vertex group (all False when there is no such group)."""
	out = np.zeros(len(ob.data.vertices), bool)
	vg = ob.vertex_groups.get(name)
	if vg is not None:
		for v in ob.data.vertices:
			if any(g.group == vg.index for g in v.groups):
				out[v.index] = True
	return out


def derived_groups(session, again=False):
	"""Make the vertex groups of the parts that are measured from the openings of the face (part_regions.py):
	eyelids, nostrils, mouth, nose, forehead, chin and jaw, cheeks. They take only what the neck, the back of the
	head and the ears leave, never overlap, and together cover the rest of the head. A group that is already there
	is kept (so one painted by hand stays) unless again=True and Face-Off made it. On a mesh without the default
	heads' openings none can be made: their names are noted on the head and the panel greys them out."""
	from . import engine as E
	ob = E.head_object(session)
	X = E.rest_coords(ob)
	chin = (session.get("bind") or {}).get("chin_z", float(X[:, 2].max()) - 0.24)
	front = ~(_in_group(ob, "part_neck") | _in_group(ob, "part_back") | _in_group(ob, "part_ears"))
	found = PR.regions(X, _faces(ob.data), chin, front)
	own = set(_names(ob.get(OWN)))                     # the groups Face-Off made itself
	made, missing = {}, []
	for k in PR.DERIVED:
		vg = ob.vertex_groups.get("part_" + k)
		if vg is not None and k not in own:
			made[k] = int(_in_group(ob, "part_" + k).sum())      # painted by the user: left alone
			continue
		if found is None:
			if vg is not None:
				ob.vertex_groups.remove(vg)
				own.discard(k)
			missing.append(k)
			continue
		if vg is not None and not again:
			made[k] = int(_in_group(ob, "part_" + k).sum())
			continue
		vg = vg or ob.vertex_groups.new(name="part_" + k)
		vg.remove(range(len(X)))
		idx = np.where(found[k])[0].tolist()
		if idx:
			vg.add(idx, 1.0, "REPLACE")
		own.add(k)
		made[k] = len(idx)
	ob[OWN] = ",".join(sorted(own))
	ob[UNAVAILABLE] = ",".join(missing)
	return made


def _names(text):
	return [k for k in str(text or "").split(",") if k]


def unavailable(session):
	"""The parts that cannot be switched on this head's mesh (see derived_groups). Empty before the first switch
	is used: the groups are only made then."""
	import bpy
	ob = bpy.data.objects.get(session["head"])
	if ob is None:
		return []
	return [k for k in _names(ob.get(UNAVAILABLE)) if ob.vertex_groups.get("part_" + k) is None]      # painted since: there


def unavailable_note(session):
	"""What the panel says about the parts this mesh cannot have, or ''."""
	gone = unavailable(session)
	if not gone:
		return ""
	labels = {k: label for k, label, _ in PARTS}
	return NO_OPENINGS.format(parts=", ".join(labels[k].lower() for k in gone),
	                          groups=", ".join("part_" + k for k in gone))


def apply_parts(session):
	"""Hide the parts that are switched off: a Mask modifier on the head (indices untouched), the eyes and brows
	objects hidden. Everything comes back when the switch is turned on again."""
	import bpy
	from . import engine as E
	parts = {k: bool(session.get("parts", {}).get(k, True)) for k, _, _ in PARTS}
	ob = E.head_object(session)
	if not ob.vertex_groups.get("part_neck"):
		part_groups(session)
	elif any(ob.vertex_groups.get("part_" + k) is None for k in PR.DERIVED) and UNAVAILABLE not in ob:
		derived_groups(session)              # a head whose groups were made before the seven derived parts existed
	gone = set(unavailable(session))
	hide = [k for k in MESH_PARTS if not parts[k] and k not in gone]
	vg = ob.vertex_groups.get(GROUP_HIDDEN)
	if vg is None and hide:
		vg = ob.vertex_groups.new(name=GROUP_HIDDEN)
	if vg is not None:
		vg.remove(range(len(ob.data.vertices)))
		idx = set()
		for k in hide:
			g = ob.vertex_groups.get("part_" + k)
			if g is not None:
				idx.update(v.index for v in ob.data.vertices if any(x.group == g.index for x in v.groups))
		if idx:
			vg.add(sorted(idx), 1.0, "REPLACE")
	mod = ob.modifiers.get(MODIFIER_PARTS)
	if hide:
		if mod is None:
			mod = ob.modifiers.new(MODIFIER_PARTS, "MASK")
			ob.modifiers.move(len(ob.modifiers) - 1, 0)
		mod.mode = "VERTEX_GROUP"
		mod.vertex_group = GROUP_HIDDEN
		mod.invert_vertex_group = True
		mod.threshold = 0.5
		mod.show_viewport = mod.show_render = True
	elif mod is not None:
		ob.modifiers.remove(mod)
	for n in session["followers"]:
		f = bpy.data.objects.get(n)
		if f is None:
			continue
		part = "eyes" if "eye" in n.lower() and "brow" not in n.lower() else "brows" if "brow" in n.lower() else None
		if part:
			f.hide_viewport = f.hide_render = not parts[part]
	session["parts"] = parts
	_hidden_cache.clear()
	sync_low(session)                # the low head hides the same parts
	return parts


def set_part(session, part, on):
	parts = dict(session.get("parts") or {})
	parts[part] = bool(on)
	session["parts"] = parts
	return apply_parts(session)


def apply_preset(session, name):
	parts = {k: True for k, _, _ in PARTS}
	parts.update(PRESETS[name])
	session["parts"] = parts
	return apply_parts(session)


# ---------------------------------------------------------------- resolution (P1-01)
LOW_RATIO = 0.25
ROLE_LOW = "low"
GROUP_HIGH = "FaceOff_High"
MAP_I, MAP_W = "faceoff_map_i", "faceoff_map_w"       # on the low mesh: for each vertex, three mid vertices and their weights


def low_name(head_ob):
	return head_ob.name + "_Low"


def low_object(session):
	"""The low head of this session's head (a mesh of its own, child of the head, hidden), or None."""
	import bpy
	ob = bpy.data.objects.get(session["head"])
	if ob is None:
		return None
	for c in ob.children:
		if c.get("faceoff_role") == ROLE_LOW and c.type == "MESH":
			return c
	return None


def _decimated_rest(ob):
	"""A new mesh: the head's REST shape (the Basis, no other shape key, no other modifier) decimated once to
	LOW_RATIO, with its UV map and materials. Decimating the rest shape, and only once, is what gives the low head
	one fixed set of vertices and faces whatever the fit and the expression are. The head itself is shown at rest
	with a Decimate modifier for a moment and put back as it was (a copy of the mesh would leave a shape-key
	datablock without an owner behind, and Blender refuses to save a file with one)."""
	import bpy
	keep = (ob.show_only_shape_key, ob.active_shape_key_index)
	mod = None
	with modifiers_off(ob):
		try:
			if ob.data.shape_keys:
				ob.show_only_shape_key, ob.active_shape_key_index = True, 0      # the Basis and nothing else
			mod = ob.modifiers.new("FaceOff_tmp_decimate", "DECIMATE")
			mod.decimate_type = "COLLAPSE"
			mod.ratio = LOW_RATIO
			mod.use_symmetry = True
			mod.symmetry_axis = "X"
			dg = bpy.context.evaluated_depsgraph_get()
			dg.update()
			low = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
		finally:
			if mod is not None:
				ob.modifiers.remove(mod)
			ob.show_only_shape_key, ob.active_shape_key_index = keep
	return low


SETTLE_ROUNDS, SETTLE_STEPS = 3, 20          # _settle: how often the nearest points are found again, and steps between
SETTLE_BACK = 4.0                             # how much the low surface's own distance counts against the mid surface's
SETTLE_KEEP = 0.02                            # a light hold on where the decimation put a vertex (stops it sliding)


def _triangles(me):
	me.calc_loop_triangles()
	tris = np.empty(len(me.loop_triangles) * 3, np.int64)
	me.loop_triangles.foreach_get("vertices", tris)
	return tris.reshape(-1, 3)


def _edges_of(tris):
	return np.unique(np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)


def _nearest_on(X, faces, points):
	"""For each point the nearest point of the surface (X, faces) and the number of its face."""
	from mathutils import Vector
	from mathutils.bvhtree import BVHTree
	bvh = BVHTree.FromPolygons([Vector(c) for c in X], [tuple(int(i) for i in f) for f in faces])
	at, tri = np.empty((len(points), 3)), np.empty(len(points), np.int64)
	for k, p in enumerate(points):
		at[k], _, tri[k], _ = bvh.find_nearest(Vector(p))
	return at, tri


def _bary(points, A, B, C):
	"""The weights of each point (on its triangle A, B, C) on the triangle's three corners."""
	v0, v1, v2 = B - A, C - A, points - A
	d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
	d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
	den = d00 * d11 - d01 * d01
	den = np.where(np.abs(den) < 1e-18, 1.0, den)
	b1, b2 = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
	w = np.clip(np.stack([1.0 - b1 - b2, b1, b2], 1), 0.0, 1.0)
	return w / w.sum(1)[:, None]


def _settle(low_me, mid_me):
	"""Move the decimated vertices so that the low SURFACE lies closer to the mid surface. Decimation places a
	vertex well enough, but the flat triangles between them cut across curves (dents at the forehead, the cheek):
	here every point of the mid surface pulls the corners of the low triangle nearest to it, and every point of
	the low surface is pulled to the mid surface. The rims of the openings (eyes, mouth, nostrils, neck) stay, and
	a vertex whose triangle would turn over goes back. The faces and the number of vertices are the same."""
	X0, Xm = _coords(low_me), _coords(mid_me)
	T, Tm = _triangles(low_me), _triangles(mid_me)
	n = len(X0)
	uses = {}
	for p in low_me.polygons:
		for k in p.edge_keys:
			uses[k] = uses.get(k, 0) + 1
	held = np.zeros(n, bool)
	held[[i for k, c in uses.items() if c == 1 for i in k]] = True
	# points of the mid surface: its vertices, and on a small mesh its edge and triangle middles too
	S = Xm if len(Xm) > 20000 else np.concatenate([Xm, Xm[_edges_of(Tm)].mean(1), Xm[Tm].mean(1)])
	# points of the low surface, each as three vertices and their weights
	E_ = _edges_of(T)
	li = np.concatenate([np.repeat(np.arange(n)[:, None], 3, 1), E_[:, [0, 1, 1]], T])
	lw = np.concatenate([np.tile([1.0, 0.0, 0.0], (n, 1)), np.tile([0.5, 0.5, 0.0], (len(E_), 1)),
	                     np.full((len(T), 3), 1.0 / 3.0)])
	faces = [p.vertices[:] for p in mid_me.polygons]      # (a twisted quad is read as Blender's own searches read it)
	X = X0.copy()
	for _ in range(SETTLE_ROUNDS):
		at, ti = _nearest_on(X, T, S)
		near = T[ti]
		w = _bary(at, X[near[:, 0]], X[near[:, 1]], X[near[:, 2]])
		on_mid = _nearest_on(Xm, Tm, (X[li] * lw[:, :, None]).sum(1))[0]
		I = np.concatenate([near, li])
		W = np.concatenate([w, lw])
		SW = W * np.concatenate([np.ones(len(S)), np.full(len(li), SETTLE_BACK)])[:, None]
		target = np.concatenate([S, on_mid])
		diag = np.full(n, SETTLE_KEEP)
		np.add.at(diag, I.ravel(), SW.ravel())            # the weights of a row add up to 1: a safe (Jacobi) step
		for _step in range(SETTLE_STEPS):
			r = (X[I] * W[:, :, None]).sum(1) - target
			g = SETTLE_KEEP * (X - X0)
			np.add.at(g, I.ravel(), (SW[:, :, None] * r[:, None, :]).reshape(-1, 3))
			X = X - np.where(held[:, None], 0.0, g / diag[:, None])

	def off(P):
		return np.linalg.norm(_nearest_on(Xm, faces, P)[0] - P, axis=1)
	far = off(X) > off(X0).max()                  # no vertex ends further out than the decimation's worst
	X[far] = X0[far]

	def normals(P):
		return np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
	was = normals(X0)
	while True:
		turned = (normals(X) * was).sum(1) < 0
		back = np.unique(T[turned])
		back = back[np.any(X[back] != X0[back], axis=1)]
		if not len(back):
			break
		X[back] = X0[back]
	low_me.vertices.foreach_set("co", X.ravel())
	low_me.update()


def _coords(me, key=None):
	n = len(me.vertices)
	co = np.empty(n * 3)
	if key is not None:
		key.data.foreach_get("co", co)
	elif me.shape_keys:
		me.shape_keys.reference_key.data.foreach_get("co", co)
	else:
		me.vertices.foreach_get("co", co)
	return co.reshape(n, 3)


def _map_to_mid(low_co, mid_co, mid_me):
	"""For each low vertex the mid triangle it lies on (three vertex numbers) and its weights in it: the fixed
	mapping that carries every shape key from the mid head to the low head."""
	from mathutils import Vector
	from mathutils.bvhtree import BVHTree
	mid_me.calc_loop_triangles()
	tris = np.empty(len(mid_me.loop_triangles) * 3, np.int64)
	mid_me.loop_triangles.foreach_get("vertices", tris)
	tris = tris.reshape(-1, 3)
	bvh = BVHTree.FromPolygons([Vector(c) for c in mid_co], [tuple(int(i) for i in t) for t in tris])
	idx = np.zeros((len(low_co), 3), np.int64)
	wts = np.zeros((len(low_co), 3))
	for k, c in enumerate(low_co):
		loc, _, ti, _ = bvh.find_nearest(Vector(c))
		t = tris[ti]
		A, B, C = mid_co[t[0]], mid_co[t[1]], mid_co[t[2]]
		v0, v1, v2 = B - A, C - A, np.array(loc) - A
		d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
		den = d00 * d11 - d01 * d01
		if abs(den) < 1e-18:
			w = np.array([1.0, 0.0, 0.0])
		else:
			b1, b2 = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
			w = np.clip(np.array([1.0 - b1 - b2, b1, b2]), 0.0, 1.0)
			w /= w.sum()
		idx[k], wts[k] = t, w
	return idx, wts


def _read_map(low_me):
	ai, aw = low_me.attributes.get(MAP_I), low_me.attributes.get(MAP_W)
	if ai is None or aw is None:
		return None
	n = len(low_me.vertices)
	i, w = np.empty(n * 3), np.empty(n * 3)
	ai.data.foreach_get("vector", i)
	aw.data.foreach_get("vector", w)
	return np.rint(i).astype(np.int64).reshape(n, 3), w.reshape(n, 3)


def _low_group(low_ob):
	"""The node group that shows the low head in place of the mid head (minus the parts that are switched off)."""
	import bpy
	name = "FaceOff_Low_" + low_ob.name
	ng = bpy.data.node_groups.get(name)
	if ng is not None:
		bpy.data.node_groups.remove(ng)
	ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
	ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
	ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
	ng.is_modifier = True
	N, L = ng.nodes, ng.links
	N.new("NodeGroupInput")
	out = N.new("NodeGroupOutput")
	info = N.new("GeometryNodeObjectInfo")
	info.transform_space = "ORIGINAL"
	info.inputs["Object"].default_value = low_ob
	info.inputs["As Instance"].default_value = False
	hidden = N.new("GeometryNodeInputNamedAttribute")
	hidden.data_type = "FLOAT"
	hidden.inputs["Name"].default_value = GROUP_HIDDEN
	over = N.new("FunctionNodeCompare")
	over.data_type, over.operation = "FLOAT", "GREATER_THAN"
	over.inputs[1].default_value = 0.5
	cut = N.new("GeometryNodeDeleteGeometry")
	cut.domain, cut.mode = "POINT", "ALL"
	L.new(hidden.outputs[0], over.inputs[0])
	L.new(info.outputs["Geometry"], cut.inputs["Geometry"])
	L.new(over.outputs[0], cut.inputs["Selection"])
	L.new(cut.outputs["Geometry"], out.inputs[0])
	return ng


def _high_group():
	"""The node group of the high head: one subdivision level that keeps the mid head's own vertices where they
	are. A plain subdivision surface pulls every vertex inwards (3.5 mm at the ears and the nose tip); here the
	distance each mid vertex would move is measured and given back, spread smoothly over the new vertices."""
	import bpy
	ng = bpy.data.node_groups.get(GROUP_HIGH)
	if ng is not None:
		return ng
	ng = bpy.data.node_groups.new(GROUP_HIGH, "GeometryNodeTree")
	ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
	ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
	ng.is_modifier = True
	N, L = ng.nodes, ng.links
	gin, gout = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
	pos = N.new("GeometryNodeInputPosition")
	# 1: subdivide once, remembering where each vertex was (that value is carried linearly, the position smoothly)
	keep = N.new("GeometryNodeCaptureAttribute")
	keep.domain = "POINT"
	keep.capture_items.new("VECTOR", "was")
	L.new(gin.outputs[0], keep.inputs[0])
	L.new(pos.outputs[0], keep.inputs[1])
	sub1 = N.new("GeometryNodeSubdivisionSurface")
	sub1.inputs["Level"].default_value = 1
	L.new(keep.outputs[0], sub1.inputs[0])
	pos1 = N.new("GeometryNodeInputPosition")
	pulled = N.new("ShaderNodeVectorMath")
	pulled.operation = "SUBTRACT"
	L.new(keep.outputs[1], pulled.inputs[0])
	L.new(pos1.outputs[0], pulled.inputs[1])
	# 2: how far each MID vertex was pulled (the subdivided mesh lists the mid vertices first, in their order)
	index = N.new("GeometryNodeInputIndex")
	at = N.new("GeometryNodeSampleIndex")
	at.data_type, at.domain = "FLOAT_VECTOR", "POINT"
	L.new(sub1.outputs[0], at.inputs["Geometry"])
	L.new(pulled.outputs[0], at.inputs["Value"])
	L.new(index.outputs[0], at.inputs["Index"])
	# 3: subdivide again with that distance on the mid vertices, and give it back
	give = N.new("GeometryNodeCaptureAttribute")
	give.domain = "POINT"
	give.capture_items.new("VECTOR", "back")
	L.new(gin.outputs[0], give.inputs[0])
	L.new(at.outputs[0], give.inputs[1])
	sub2 = N.new("GeometryNodeSubdivisionSurface")
	sub2.inputs["Level"].default_value = 1
	L.new(give.outputs[0], sub2.inputs[0])
	move = N.new("GeometryNodeSetPosition")
	L.new(sub2.outputs[0], move.inputs["Geometry"])
	L.new(give.outputs[1], move.inputs["Offset"])
	L.new(move.outputs[0], gout.inputs[0])
	return ng


def build_low(session):
	"""Make (or make again) the low head: the rest shape decimated once, as a mesh of its own with the same shape
	keys as the mid head. Returns the object."""
	import bpy
	from . import engine as E
	ob = E.head_object(session)
	old = low_object(session)
	if old is not None:
		me = old.data
		bpy.data.objects.remove(old)
		if me.users == 0:
			bpy.data.meshes.remove(me)
	low_me = _decimated_rest(ob)
	low_me.name = low_name(ob)
	_settle(low_me, ob.data)                  # nearer the mid surface than the decimation alone leaves it
	idx, wts = _map_to_mid(_coords(low_me), _coords(ob.data), ob.data)
	for name, values in ((MAP_I, idx.astype(float)), (MAP_W, wts)):
		att = low_me.attributes.new(name, "FLOAT_VECTOR", "POINT")
		att.data.foreach_set("vector", values.ravel())
	low = bpy.data.objects.new(low_name(ob), low_me)
	for c in (ob.users_collection or [bpy.context.scene.collection]):
		c.objects.link(low)
	low.parent = ob                              # it grows and moves with the head
	low["faceoff_role"] = ROLE_LOW
	low["faceoff_mid_verts"] = len(ob.data.vertices)
	if ob.get("faceoff_head_id"):
		low["faceoff_head_id"] = ob["faceoff_head_id"]
	for k in ("faceoff_default_head", "facefit_default_head"):       # it goes when the default head is swapped
		if ob.get(k):
			low[k] = ob[k]
	low.hide_viewport = low.hide_render = True   # it is shown through the head's modifier, never beside the head
	low.hide_select = True
	sync_low(session)
	return low


def sync_low(session):
	"""Carry the mid head's shape keys, materials and hidden parts onto the low head through the fixed mapping.
	Called after every fit and whenever the shapes change; does nothing when there is no low head."""
	import bpy
	from . import engine as E
	from . import shape_keys as SK
	low = low_object(session)
	if low is None:
		return False
	ob = E.head_object(session)
	m = _read_map(low.data)
	if m is None or low.get("faceoff_mid_verts") != len(ob.data.vertices) or int(m[0].max()) >= len(ob.data.vertices):
		return False                              # made for another mesh: set_resolution builds it again
	idx, wts = m
	mid_keys = ob.data.shape_keys
	if not low.data.shape_keys:
		low.shape_key_add(name="Basis", from_mix=False)
	lk = low.data.shape_keys
	base_low = _coords(low.data)
	if mid_keys:
		base_mid = _coords(ob.data)
		names = [k.name for k in mid_keys.key_blocks[1:]]
		for k in [k for k in lk.key_blocks[1:] if k.name not in names]:
			SK.remove_key(low, k)             # its driver first: see shape_keys.py
		for name in names:
			src = mid_keys.key_blocks[name]
			delta = _coords(ob.data, src) - base_mid
			moved = base_low + (delta[idx] * wts[:, :, None]).sum(1)
			dst = lk.key_blocks.get(name) or low.shape_key_add(name=name, from_mix=False)
			dst.data.foreach_set("co", moved.ravel())
			dst.slider_min, dst.slider_max = src.slider_min, src.slider_max
			dst.relative_key = lk.reference_key
		_drive(low, ob)
	# materials: the same slots, so the low head shows the texture the mid head shows
	mats = [s_.material for s_ in ob.material_slots]
	if [m_ for m_ in low.data.materials] != mats:
		low.data.materials.clear()
		for m_ in mats:
			low.data.materials.append(m_)
	# hidden parts: a low vertex is hidden when the mid vertices it hangs on are
	hidden = hidden_vertices(session)
	vg = low.vertex_groups.get(GROUP_HIDDEN) or low.vertex_groups.new(name=GROUP_HIDDEN)
	vg.remove(range(len(low.data.vertices)))
	if len(hidden):
		flag = np.zeros(len(ob.data.vertices), bool)
		flag[hidden] = True
		gone = np.where((flag[idx] * wts).sum(1) > 0.5)[0]
		if len(gone):
			vg.add([int(i) for i in gone], 1.0, "REPLACE")
	low.data.update()
	return True


def _drive(low, ob):
	"""Each key of the low head takes its value from the same key of the mid head (sliders, Show expression from,
	animation), so the two always show the same face."""
	from . import shape_keys as SK
	lk, mk = low.data.shape_keys, ob.data.shape_keys
	have = set()
	if lk.animation_data:
		have = {d.data_path for d in lk.animation_data.drivers}
	for kb in lk.key_blocks[1:]:
		path = f'key_blocks["{kb.name}"].value'
		if path in have:
			continue
		d = lk.driver_add(path).driver
		d.type = "SUM"
		var = d.variables.new()
		var.name = "v"
		var.type = "SINGLE_PROP"
		var.targets[0].id_type = "KEY"
		var.targets[0].id = mk
		var.targets[0].data_path = path
	# a driver whose key is gone (a file made before keys were removed with their drivers)
	SK.remove_drivers(lk, lambda d: d.data_path.startswith('key_blocks["')
	                  and d.data_path[len('key_blocks["'):-len('"].value')] not in lk.key_blocks)


def remove_low(session):
	"""Take the low head and its node group out of the file (the head is deleted, or its mesh changed)."""
	import bpy
	low = low_object(session)
	if low is None:
		return False
	ng = bpy.data.node_groups.get("FaceOff_Low_" + low.name)
	me = low.data
	bpy.data.objects.remove(low)
	if me.users == 0:
		bpy.data.meshes.remove(me)
	if ng is not None and ng.users == 0:
		bpy.data.node_groups.remove(ng)
	return True


def set_resolution(session, level):
	"""low, mid or high. The mid mesh is what is fitted. Low is a mesh of its own with one fixed set of vertices
	and faces (the rest shape decimated once; Basis, the fitted key and every expression key carried over by a
	fixed mapping, see build_low), shown in place of the mid head by a modifier, so an expression never changes
	its vertex count and it can be exported with animation. High is one subdivision level that keeps the mid
	vertices in place. Every vertex index, shape key and pin of the mid head stays as it is."""
	import bpy
	from . import engine as E
	if level not in ("low", "mid", "high"):
		raise ValueError(level)
	ob = E.head_object(session)
	mod = ob.modifiers.get(MODIFIER_RES)
	if mod is not None:
		ob.modifiers.remove(mod)
	if level == "low":
		low = low_object(session)
		if low is None or low.get("faceoff_mid_verts") != len(ob.data.vertices) or _read_map(low.data) is None:
			low = build_low(session)
		else:
			sync_low(session)
		mod = ob.modifiers.new(MODIFIER_RES, "NODES")
		mod.node_group = _low_group(low)
	else:
		remove_low(session)                    # no hidden extra mesh is kept in the scene; Low makes it again, the same
		if level == "high":
			mod = ob.modifiers.new(MODIFIER_RES, "NODES")
			mod.node_group = _high_group()
	session["head_resolution"] = level       # the expression shapes need no update: the low head carries them itself
	return level


def after_apply(session):
	"""After every fit (engine.apply): the low head follows, and a head that still shows its resolution through
	the modifiers of an older Face-Off (a live Decimate, a plain Subdivision Surface) is moved to the new ones."""
	import bpy
	ob = bpy.data.objects.get(session["head"])
	if ob is None:
		return
	mod = ob.modifiers.get(MODIFIER_RES)
	if mod is not None and mod.type in ("DECIMATE", "SUBSURF"):
		set_resolution(session, "low" if mod.type == "DECIMATE" else "high")
	else:
		sync_low(session)


def counts(session):
	"""Vertex counts of the three resolutions of this head (read from the evaluated mesh)."""
	import bpy
	from . import engine as E
	ob = E.head_object(session)
	dg = bpy.context.evaluated_depsgraph_get()
	ev = ob.evaluated_get(dg)
	me = ev.to_mesh()
	n = (len(me.vertices), len(me.polygons))
	ev.to_mesh_clear()
	return {"mid": len(ob.data.vertices), "shown": n[0], "polygons_shown": n[1]}


class modifiers_off:
	"""with modifiers_off(ob): the object's modifiers are off in the viewport, so evaluated and mesh data agree
	(binding the head to the face points needs the vertex count of the mesh itself)."""

	def __init__(self, ob):
		self.ob, self.saved = ob, []

	def __enter__(self):
		for m in self.ob.modifiers:
			self.saved.append((m, m.show_viewport))
			m.show_viewport = False
		return self

	def __exit__(self, *a):
		for m, v in self.saved:
			m.show_viewport = v
		return False
