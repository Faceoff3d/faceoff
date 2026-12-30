# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off outline fitting: pull the mesh's own outline onto the head outline found in each photo.
Pure numpy; solver.solve calls solve_rounds() when a photo carries outline data, so the kept-alive solver
and the one-off solver process both use it.

In plain words: seen through a photo's camera, some mesh vertices lie on the rim of the head (the surface
turns away from the camera there and nothing of the head is drawn beyond them). Each such vertex is paired
with the nearest point of the photo's outline that belongs to the same part of the head and whose outward
direction agrees, and the solver gets a "sliding pin" for it: the vertex may slide along the outline freely,
only its distance across the outline is penalised. Because the pairing depends on the shape, it is redone a
few times (rounds), each time reaching less far and leaving the worst pairs out.

What keeps the pull from distorting the head (the first attempt's failures, docs/fit.md):
    the cameras          outline pins have no say over the cameras or the expression (pin_cam 0): the face
                         points place the camera, the outline only shapes
    pairing by part      skull vertices pair only with the hair line, ear vertices only with the ear's outline,
                         jaw, cheek, nose, forehead and mouth vertices only with the cheek, jaw and profile
                         outline; neck vertices, and the photo's neck and shoulders, are never paired
    the weight           a photo's whole outline weighs a set share of its face points, however many pairs
                         there are ("wsum"; fit_outline gives a quarter at strength 1)
    the rounds           first the face points alone; then the pairing rounds, reaching 4%, 3% and 2% of the
                         picture's width, the worst 15% of a photo's pairs left out each time
    hair                 where the photo's outline is hair, the skull is somewhere inside it, not on it: those
                         pairs are one-sided. The vertex is only pushed back when it comes closer to the hair
                         line than the hair thickness, never pulled outwards

A photo's outline data (View.outline, a dictionary of arrays; solver.py packs it for the other process):
    cand    (c,)   mesh vertices that may be on the rim (the head, cavities left out)
    cn      (c, 3) their rest normals
    cw      (c,)   0..1 per candidate: 0.05 near a hand pin (hand pins win), times the body-fade below the chin
    occ     (o, 3) rest positions of other vertices that hide the rim (fit_outline gives none: the body is not fitted)
    uv      (k, 2) the photo's outline points (image units)
    n       (k, 2) their outward normals
    kind    (k,)   class inside the outline there: 1 hair, 3 skin, 4 clothes (segment.py)
    par     [weight, hair thickness in metres, pin_cam]   pin_cam (optional, default 0): 1 lets the outline pins
                   move the photo's camera as well (a photo placed from its outline alone, P2-02); 0 = they only shape
    cbase   (c, 3) optional: the starting shape's offsets at the candidates (P2-05), added to their rest positions
    creg    (c,)   optional: region of each candidate (regions.classify)
    part    (k,)   optional: part of each outline point (segment.py): 0 unknown, 1 skull, 2 ear, 3 cheek and jaw,
                   4 neck and shoulders. With creg and part the pairing is by part; without, anything pairs
    tri     (t, 3) optional: triangles between the candidates (indices into cand). With them the rim is found
                   from the shape as it is now (edges between a face turned to the camera and one turned away);
                   without, from the rest normals
    cfade   (c,)   optional: the body-fade of each candidate; below 0.5 it is never paired or measured, and does
                   not hide the rim (the neck below the chin is where the default body has it, not fitted)
    cstiff  (m,)   optional: per control point, how many times as stiff the outline's correction is there (the
                   ears, which flare easily; the skull and the neck, which no two-sided pair holds)
    hold    (h,)   optional: control points the outline has nothing to say about (the eyes); they stay where the
                   photos' own pins put them while the outline pulls
    wsum    (1,)   optional: the summed weight of the photo's face points. With it one outline pin weighs
                   par[0] * wsum / (number of pairs), at most 6 * par[0]; without, par[0]

For a quick re-fit after a full fit that pulled (fit_outline gives these in place of the lists above, with par,
cstiff and hold): u0 (m, 3) the first stage's shape of that full fit (report["outline_u0"]), and per photo
rv (k,), rq (k, 2), rn (k, 2), rw (k,) its pairs ready-made (targets frozen with freeze()), rbase (k, 3) optional.

outline_rounds (an option of solver.solve): how often the rim is paired again. 0 = no pairing: the pins the
caller gave are fitted as they are (a quick re-fit with the last full fit's pairs given ready-made) and the
outline is only measured.

The measure, per photo, in image units (report["views"][name]), all with a fixed reach of 8% of the width:
    outline        photo to mesh: for every outline point of the ears, cheeks, jaw and profile, the distance
                   across the outline to the nearest rim vertex it may pair with, mean. This is
                   the one the limits use: leaving rim vertices out cannot lower it
    outline_mesh   mesh to photo: the same from the rim vertices to the outline points they may pair with
    skull_out      how far the skull pokes through the hair limit, most
"""
import numpy as np

HAIR, SKIN, CLOTHES = 1, 3, 4
P_UNKNOWN, P_SKULL, P_EAR, P_CHEEK, P_NECK = 0, 1, 2, 3, 4          # segment.py's parts
R_EARS, R_SKULL, R_NECK, N_REGIONS = 6, 7, 8, 9                      # regions.REGIONS
RIM = 0.30            # without triangles: a vertex is on the rim when |normal . view direction| is below this
REACH = (0.04, 0.03, 0.02)   # pair only within this share of the picture width, round by round
MEASURE_REACH = 0.08  # the measure's reach, whatever the fit used
TRIM = 0.15           # the worst share of a photo's pairs left out each round
AGREE = 0.5           # the rim's and the outline's outward directions must agree this well
MOST = 6.0            # one outline pin weighs at most this many times par[0]

# ALLOW[region, part]: may a rim vertex of this region pair with an outline point of this part
ALLOW = np.zeros((N_REGIONS, 5), bool)
ALLOW[:, P_UNKNOWN] = True
ALLOW[:, P_CHEEK] = True
ALLOW[R_SKULL] = False
ALLOW[R_EARS] = False
ALLOW[R_SKULL, P_SKULL] = ALLOW[R_SKULL, P_UNKNOWN] = True
ALLOW[R_SKULL, P_CHEEK] = True         # where the forehead's bare skin runs up past the top face point (a high hairline)
ALLOW[R_EARS, P_EAR] = ALLOW[R_EARS, P_UNKNOWN] = True
ALLOW[R_NECK] = False
ALLOW[R_NECK, P_CHEEK] = True          # the jaw's underside counts as neck in regions.py; cfade keeps the neck proper out


def _project(P, R, t, f):
	Xc = P @ R.T + t
	z = np.maximum(Xc[:, 2], 1e-6)
	return f * Xc[:, :2] / z[:, None], z, Xc


_topo = {}


def _topology(tri):
	"""The edges of a triangle list that lie between exactly two triangles: (edges (e, 2), face a (e,), face b (e,)).
	Kept for the last triangle list seen (every photo of a fit has the same one)."""
	key = (tri.shape, int(tri[:, 0].sum()), int(tri[:, 1].sum()), int(tri[:, 2].sum()))
	if _topo.get("key") != key:
		e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1).astype(np.int64)
		face = np.tile(np.arange(len(tri)), 3)
		code = e[:, 0] * (int(tri.max()) + 1) + e[:, 1]
		order = np.argsort(code, kind="stable")
		c = code[order]
		first = np.where(c[1:] == c[:-1])[0]
		if len(first):                          # an edge of three or more triangles is no rim edge
			lone = np.ones(len(first), bool)
			run = first[1:] == first[:-1] + 1
			lone[1:] &= ~run
			lone[:-1] &= ~run
			first = first[lone]
		_topo["key"] = key
		_topo["value"] = (e[order[first]], face[order[first]], face[order[first + 1]])
	return _topo["value"]


def _outer(idx, p, n2, z, allp, size):
	"""Of the rim candidates idx (indices into p), those on the OUTER rim: a little further out along the outward
	direction there is no head any more."""
	if not len(idx):
		return idx, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
	keep = np.ones(len(idx), bool)
	near = (0.6 * 0.035 * size) ** 2
	for step in (0.035 * size, 0.07 * size):
		q = p[idx] + n2 * step
		for s in range(0, len(idx), 256):
			d2 = ((q[s:s + 256, None, :] - allp[None, :, :]) ** 2).sum(-1)
			keep[s:s + 256] &= d2.min(1) > near
	return idx[keep], p[idx[keep]], n2[keep], z[idx[keep]]


def rim(P, N, R, t, f, occ=None, tri=None, solid=None):
	"""Which of the points P (c, 3) are on the head's outer rim through this camera. N (c, 3): their rest
	normals. tri (t, 3): triangles between them; with it the rim is where a triangle turned to the camera meets
	one turned away, with the shape as P has it; without it, where the rest normal is nearly square to the view.
	solid (c,) bool: which of the points can hide the rim (all of them when None).
	-> (indices into P, their image positions (r, 2), their outward image directions (r, 2), depth z (r,))."""
	p, z, Xc = _project(P, R, t, f)
	d = Xc / np.linalg.norm(Xc, axis=1)[:, None]
	if tri is not None and len(tri):
		a, b, c = Xc[tri[:, 0]], Xc[tri[:, 1]], Xc[tri[:, 2]]
		fn = np.cross(b - a, c - a)
		nc = np.zeros_like(Xc)
		for k in range(3):                       # vertex normals: the sum of the triangles' (area-weighted)
			for ax in range(3):
				nc[:, ax] += np.bincount(tri[:, k], weights=fn[:, ax], minlength=len(Xc))
		if (nc * (N @ R.T)).sum() < 0:           # the mesh's winding points inwards: turn both round
			nc, fn = -nc, -fn
		front = (fn * a).sum(1) < 0
		edges, fa, fb = _topology(tri)
		idx = np.unique(edges[front[fa] != front[fb]])
	else:
		nc = N @ R.T
		idx = np.where(np.abs((nc * d).sum(1)) < RIM)[0]
	n2 = nc[:, :2] - d[:, :2] * (nc * d).sum(1)[:, None]      # the normal with its along-the-ray part removed
	ln = np.linalg.norm(n2, axis=1)
	idx = idx[ln[idx] > 1e-9]
	if not len(idx):
		return idx, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
	hide = p if solid is None else p[solid]
	allp = hide if occ is None or not len(occ) else np.vstack([hide, _project(np.asarray(occ, float), R, t, f)[0]])
	size = float(np.linalg.norm(hide.max(0) - hide.min(0))) if len(hide) else 1.0
	return _outer(idx, p, n2[idx] / ln[idx, None], z, allp, size)


def _rim_of(o, P, R, t, f):
	"""The outer rim for a photo's outline data, with the vertices that are never paired left out (the neck,
	the faded body). -> (idx, p, n2, z, region per rim vertex or None)."""
	tri = o.get("tri")
	# only the fitted head hides the rim: the faded neck and the body under it are where the default body has
	# them, and stood between the camera and the jaw's underside in every turned photo
	solid = None if o.get("cfade") is None else np.asarray(o["cfade"], float) >= 0.5
	idx, p, n2, z = rim(P, np.asarray(o["cn"], float), R, t, f, o.get("occ"), None if tri is None else np.asarray(tri, int), solid)
	reg = None if o.get("creg") is None else np.asarray(o["creg"], int)[idx]
	ok = np.ones(len(idx), bool)
	if o.get("cfade") is not None:
		ok &= np.asarray(o["cfade"], float)[idx] >= 0.5
	return idx[ok], p[ok], n2[ok], z[ok], None if reg is None else reg[ok]


def _parts(o):
	"""(part per outline point or None, which points may be paired at all)."""
	kind = np.asarray(o["kind"])
	if o.get("part") is None:
		return None, kind != CLOTHES
	part = np.asarray(o["part"], int)
	return part, (part != P_NECK) & (kind != CLOTHES)


def _allowed(reg, part):
	"""(r, k) bool: may rim vertex r pair with outline point k."""
	if reg is None or part is None:
		return None
	return ALLOW[np.clip(reg, 0, N_REGIONS - 1)][:, np.clip(part, 0, 4)]


def _empty():
	return {"i": np.zeros(0, int), "q": np.zeros((0, 2)), "n": np.zeros((0, 2)), "sd": np.zeros(0),
	        "skin": np.zeros(0, bool), "d": np.zeros(0)}


def match(o, P, R, t, f, reach=REACH[0], trim=0.0, found=None):
	"""Pair rim vertices with the photo's outline. P (c, 3): current positions of o["cand"].
	-> dictionary of per-pair arrays: i (index into cand), q (2,) target, n (2,) direction, sd signed distance
	across the outline (positive outside), skin flag (two-sided), d the distance to the paired point; one-sided
	hair pairs carry their inset target and are there only while active. trim: the share of the two-sided pairs
	left out, the farthest first. found: a rim already worked out for these positions (_rim_of)."""
	par = np.asarray(o["par"], float)
	hair = float(par[1])
	idx, p, n2, z, reg = found if found is not None else _rim_of(o, P, R, t, f)
	uv, on, kind = np.asarray(o["uv"], float), np.asarray(o["n"], float), np.asarray(o["kind"])
	part, use = _parts(o)
	if not len(idx) or not use.any():
		return _empty()
	uv, on, kind = uv[use], on[use], kind[use]
	part = None if part is None else part[use]
	d2 = ((p[:, None, :] - uv[None, :, :]) ** 2).sum(-1)
	ok = n2 @ on.T > AGREE
	allow = _allowed(reg, part)
	if allow is not None:
		ok &= allow
	d2 = np.where(ok, d2, np.inf)
	j = np.argmin(d2, axis=1)
	dist = np.sqrt(d2[np.arange(len(idx)), j])
	sel = dist < reach
	idx, p, z, j, dist = idx[sel], p[sel], z[sel], j[sel], dist[sel]
	q, n = uv[j], on[j]
	skin = kind[j] == SKIN if part is None else (part[j] != P_SKULL) & ((part[j] != P_UNKNOWN) | (kind[j] == SKIN))
	sd = ((p - q) * n).sum(1)
	inset = hair * f / z                              # hair thickness in image units at that depth
	active = skin | (sd > -inset)
	if trim > 0 and skin.sum() > 8:                   # the farthest of the two-sided pairs are the likeliest wrong ones
		far = np.sort(dist[skin])[int(np.ceil((1.0 - trim) * skin.sum())) - 1]
		active &= ~skin | (dist <= far)
	q = np.where(skin[:, None], q, q - n * inset[:, None])
	sd_t = np.where(skin, sd, sd + inset)
	return {"i": idx[active], "q": q[active], "n": n[active], "sd": sd_t[active], "skin": skin[active], "d": dist[active]}


def _positions(basis, memo_w, o, U):
	cand = np.asarray(o["cand"])
	P = basis.verts[cand] + memo_w(cand) @ U
	return P if o.get("cbase") is None else P + np.asarray(o["cbase"], float)


def measure(o, P, R, t, f):
	"""Outline miss of one photo at these positions of its candidates, in image units (see the module's notes):
	{"outline", "outline_pairs", "outline_mesh", "skull_out", "skull_pairs"}."""
	found = _rim_of(o, P, R, t, f)
	idx, p, n2, z, reg = found
	uv, on, kind = np.asarray(o["uv"], float), np.asarray(o["n"], float), np.asarray(o["kind"])
	part, use = _parts(o)
	face = use & ((kind == SKIN) if part is None else ((part == P_EAR) | (part == P_CHEEK) | ((part == P_UNKNOWN) & (kind == SKIN))))
	out = {"outline": None, "outline_pairs": 0, "outline_mesh": None, "skull_out": 0.0, "skull_pairs": 0}
	if face.any() and len(idx):
		# photo to mesh: every outline point of the face's edge against the nearest rim vertex it may pair with
		q, n = uv[face], on[face]
		d2 = ((q[:, None, :] - p[None, :, :]) ** 2).sum(-1)
		allow = _allowed(reg, None if part is None else part[face])
		if allow is not None:
			d2 = np.where(allow.T, d2, np.inf)
		i = np.argmin(d2, axis=1)
		across = np.abs(((p[i] - q) * n).sum(1))
		across[~np.isfinite(d2[np.arange(len(q)), i])] = MEASURE_REACH
		out["outline"] = float(np.minimum(across, MEASURE_REACH).mean())
		out["outline_pairs"] = int(face.sum())
	m = match(o, P, R, t, f, reach=MEASURE_REACH, found=found)
	if m["skin"].any():
		out["outline_mesh"] = float(np.abs(m["sd"][m["skin"]]).mean())
	if (~m["skin"]).any():
		out["skull_out"] = float(max(0.0, m["sd"][~m["skin"]].max()))
		out["skull_pairs"] = int((~m["skin"]).sum())
	return out


def pair_weights(o, m):
	"""The weight of each pair of a match."""
	par = np.asarray(o["par"], float)
	k = len(m["i"])
	one = float(par[0])
	if o.get("wsum") is not None and k:
		one *= min(float(np.asarray(o["wsum"]).reshape(-1)[0]) / k, MOST)
	return one * np.asarray(o["cw"], float)[m["i"]]


def freeze(q, n, P, R, t, f):
	"""Pairs for a quick re-fit or a pin drag: each target moved along its direction to where the vertex is now
	(P (k, 3)), so that the sliding pin holds the outline where the full fit left it and pulls no further. The
	full fit weighs the outline's correction by itself; a quick re-fit cannot, and with the true targets it went
	on pulling (3 mm on the made-up head of test_fit_outline) the moment a pin was touched. -> targets (k, 2)."""
	q, n = np.asarray(q, float).reshape(-1, 2), np.asarray(n, float).reshape(-1, 2)
	p = _project(np.asarray(P, float), np.asarray(R, float), np.asarray(t, float), f)[0]
	return q + n * ((p - q) * n).sum(1)[:, None]


KEPT = ("vert", "uv", "weight", "expr_basis", "proj", "n_real", "pin_cam", "base")     # what a round changes on a View
HELD = ("lock_focal", "cam_prior")     # and what holds a camera's distance and lens while the outline pulls
HOLD = 10.0                            # the weight of that hold (solver's cam_prior)
HOLD_POINTS = 20.0                     # how firmly the held control points stay (solver's `hand` weight)
CORRECTION = 3.0                       # how many times as stiff the outline's correction is as the first fit


def hold_scale(v, centre):
	"""While the outline pulls, a photo's lens and its camera's distance stay where the face points put them.
	Without this the cheapest way to meet an outline that is wider than the head is to blow the whole head up
	and move every camera back, which the face points cannot see (measured: 18 mm mean offset, 2 December 2026)."""
	v.lock_focal = True
	if getattr(v, "cam_prior", None) is None and v.R is not None and v.t is not None:
		centre = np.asarray(centre, float)
		v.cam_prior = {"centre": centre, "depth": float(np.asarray(v.R, float)[2] @ centre + np.asarray(v.t, float)[2]),
		               "w": HOLD}


def add_pins(v, sv, vert, q, n, w, cam=0.0, base=None):
	"""Put sliding outline pins after a photo's own pins. v: the solver's View; sv: its attributes as the caller
	gave them ({name: value} for KEPT); vert (k,) mesh vertices, q (k, 2) targets, n (k, 2) directions, w (k,)
	weights; cam: whether they may move the camera; base (k, 3): the starting shape at those vertices or None.
	Used by solve_rounds, and by fit_outline for pairs given ready-made (a quick re-fit, a drag)."""
	k = len(vert)
	n0 = len(sv["vert"])
	v.n_real = n0 if sv["n_real"] is None else sv["n_real"]
	v.vert = np.concatenate([np.asarray(sv["vert"], int), np.asarray(vert, int)])
	v.uv = np.vstack([np.asarray(sv["uv"], float).reshape(-1, 2), np.asarray(q, float).reshape(-1, 2)])
	v.weight = np.concatenate([np.asarray(sv["weight"], float), np.asarray(w, float)])
	n = np.asarray(n, float).reshape(-1, 2)
	proj = np.tile(np.eye(2), (n0 + k, 1, 1))
	if sv["proj"] is not None:
		proj[:n0] = sv["proj"]
	proj[n0:] = n[:, :, None] * n[:, None, :]
	v.proj = proj
	v.pin_cam = np.concatenate([np.ones(n0) if sv["pin_cam"] is None else np.asarray(sv["pin_cam"], float), np.full(k, float(cam))])
	if sv["base"] is not None or base is not None:
		v.base = np.vstack([np.zeros((n0, 3)) if sv["base"] is None else sv["base"],
		                    np.zeros((k, 3)) if base is None else np.asarray(base, float)])
	if sv["expr_basis"] is not None:   # the outline does not follow the expression keys
		v.expr_basis = np.concatenate([sv["expr_basis"], np.zeros((sv["expr_basis"].shape[0], k, 3))], axis=1)


def solve_rounds(core, basis, views, U=None, outline_rounds=3, iters=25, shape=True, want_pairs=False,
                 want_confidence=False, **kw):
	"""solver.solve with outline pins: `core` is solver.solve itself (called without outline data).
	First the photos' own pins alone, then `outline_rounds` rounds that pair the rim with the outline at the
	current cameras and shape and fit again. Returns (U, report) with every outlined photo's outline miss in
	report["views"][name], and with want_pairs the last round's pairs in report["pairs"][name] =
	{"vert", "q", "n", "w"} (mesh vertex, target and direction in image units, weight)."""
	from_solver = __import__("sys").modules[core.__module__]
	weights = lambda idx: from_solver._pin_weights(basis, from_solver._memo(basis), np.asarray(idx))
	Uc = np.zeros((basis.m, 3)) if U is None else np.array(U, float)
	saved = [{k: getattr(v, k, None) for k in KEPT} for v in views]
	held = [{k: getattr(v, k, None) for k in HELD} for v in views]
	centre = np.asarray(basis.C, float).mean(0)          # the middle of the head (of its control points)
	outl = [getattr(v, "outline", None) for v in views]
	for v in views:
		v.outline = None                      # the core must not come back here
	weight = lambda o: float(np.asarray(o["par"])[0])
	# the outline pulls on the shape; with the shape held still it may place a camera (pin_cam 1: P2-02)
	pulls = any(o is not None and weight(o) > 0 and (shape or _cam(o) > 0) for o in outl)
	rounds = max(0, int(outline_rounds)) if pulls else 0
	rep = None
	pairs = {}
	ready = next((o for o in outl if o is not None and o.get("u0") is not None), None) if shape else None
	try:
		if ready is not None:
			# a quick re-fit after a full fit with outlines: the same correction on the same first shape, with
			# the full fit's pairs given ready-made (frozen), so the head stays where the full fit left it
			U0 = np.asarray(ready["u0"], float).reshape(basis.m, 3)
			for v, o, sv in zip(views, outl, saved):
				hold_scale(v, centre)
				if o is not None and o.get("rv") is not None and len(o["rv"]):
					add_pins(v, sv, o["rv"], o["rq"], o["rn"], o["rw"], 0.0, o.get("rbase"))
				if len(v.vert):
					under = weights(v.vert) @ U0
					v.base = under if getattr(v, "base", None) is None else np.asarray(v.base, float) + under
			D, rep = core(basis, views, U=Uc - U0, iters=iters, shape=True, want_confidence=want_confidence,
			              **_correction_kw(kw, outl, U0, basis.m))
			Uc = U0 + D
			if rep.get("ok"):
				size = np.linalg.norm(Uc, axis=1)
				rep["offset_mean_mm"], rep["offset_max_mm"] = float(size.mean() * 1000), float(size.max() * 1000)
				rep["outline_rounds"] = 0
			return Uc, rep
		if not rounds:
			Uc, rep = core(basis, views, U=Uc, iters=iters, shape=shape, want_confidence=want_confidence, **kw)
			if not rep.get("ok"):
				return Uc, rep
		elif any(len(sv["vert"]) >= 4 for sv in saved):
			# round 0: the photos' own pins alone, so that the first pairing meets a head that is nearly there
			Uc, rep = core(basis, views, U=Uc, iters=iters, shape=shape, **kw)
			if not rep.get("ok"):
				return Uc, rep
		# The pairing rounds fit a correction D on top of the shape U0 the photos' own pins gave: U0 goes under
		# every pin as its starting shape (the solver's `base`), and the solver's stiffness then weighs D alone,
		# CORRECTION times as stiff. Fitted as one shape, the outline's pull was met by moving the whole head
		# (19 mm on average, 2 December 2026), which costs the stiffness next to nothing.
		U0 = Uc.copy()
		D = np.zeros_like(Uc)
		kw2 = _correction_kw(kw, outl, U0, basis.m) if rounds and shape else dict(kw)
		for r in range(rounds):
			pairs = {}
			for v, o, sv in zip(views, outl, saved):
				for k, x in sv.items():
					setattr(v, k, x)
				if shape:
					hold_scale(v, centre)
				if o is not None and v.R is not None and v.t is not None and weight(o) > 0:
					m = match(o, _positions(basis, weights, o, U0 + D), v.R, v.t, v.f, reach=REACH[min(r, len(REACH) - 1)], trim=TRIM)
					if len(m["i"]):
						w = pair_weights(o, m)
						vert = np.asarray(o["cand"])[m["i"]]
						add_pins(v, sv, vert, m["q"], m["n"], w, _cam(o),
						         None if o.get("cbase") is None else np.asarray(o["cbase"], float)[m["i"]])
						pairs[v.name] = {"vert": vert.tolist(), "q": m["q"].round(6).tolist(), "n": m["n"].round(6).tolist(),
						                 "w": w.round(6).tolist()}
				if shape and len(v.vert):             # the first stage's shape lies under every pin
					under = weights(v.vert) @ U0
					v.base = under if getattr(v, "base", None) is None else np.asarray(v.base, float) + under
			D, rep = core(basis, views, U=D if shape else Uc, iters=max(4, iters // 3), shape=shape,
			              want_confidence=want_confidence and r == rounds - 1, **kw2)
			if not rep.get("ok"):
				return (U0 + D if shape else Uc), rep
		if rounds and shape:
			Uc = U0 + D
			size = np.linalg.norm(Uc, axis=1)
			rep["offset_mean_mm"], rep["offset_max_mm"] = float(size.mean() * 1000), float(size.max() * 1000)
			rep["correction_mean_mm"] = float(np.linalg.norm(D, axis=1).mean() * 1000)
		elif rounds:
			Uc = D
	finally:
		for v, o, sv, hv in zip(views, outl, saved, held):
			for k, x in {**sv, **hv}.items():
				setattr(v, k, x)
			v.outline = o
	for v, o in zip(views, outl):
		if o is None or v.R is None or v.name not in rep.get("views", {}):
			continue
		rep["views"][v.name].update(measure(o, _positions(basis, weights, o, Uc), v.R, v.t, v.f))
	rep["outline_rounds"] = rounds
	if want_pairs:
		rep["pairs"] = pairs
		if rounds and shape and pairs:
			rep["outline_u0"] = U0.round(9).tolist()       # the first stage's shape, for the quick re-fits that follow
	return Uc, rep


def _correction_kw(kw, outl, U0, m):
	"""The solver's options for the outline's correction D on top of U0: CORRECTION times as stiff, with the
	correction's own stiffness per control point ("cstiff"), the held control points kept at D = 0 ("hold": the
	eyes, which no outline says anything about; that is what stops the whole head sliding towards a camera to
	look bigger in its photo), and offsets set by hand turned into targets for D."""
	kw2 = dict(kw)
	kw2["rigidity"] = float(kw.get("rigidity", 1.0)) * CORRECTION
	cstiff = next((np.asarray(o["cstiff"], float) for o in outl if o is not None and o.get("cstiff") is not None), None)
	if cstiff is not None and len(cstiff) == m:
		kw2["stiff"] = cstiff if kw.get("stiff") is None else cstiff * np.asarray(kw["stiff"], float)
	hold = next((np.asarray(o["hold"], int) for o in outl if o is not None and o.get("hold") is not None), np.zeros(0, int))
	hand = kw.get("hand") if kw.get("hand") and len(kw["hand"]["idx"]) else None
	if hand is not None:
		idx = np.asarray(hand["idx"], int)
		hold = hold[~np.isin(hold, idx)]
		target = np.asarray(hand["target"], float).reshape(-1, 3) - U0[idx]
		kw2["hand"] = {**hand, "idx": np.concatenate([idx, hold]), "target": np.vstack([target, np.zeros((len(hold), 3))])}
	elif len(hold):
		kw2["hand"] = {"idx": hold, "target": np.zeros((len(hold), 3)), "weight": HOLD_POINTS}
	return kw2


def _cam(o):
	"""Whether this photo's outline pins may move its camera (par[2]; 0 when not given)."""
	par = np.asarray(o["par"], float)
	return float(par[2]) if len(par) > 2 else 0.0
