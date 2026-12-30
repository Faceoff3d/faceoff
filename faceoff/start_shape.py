# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off starting shape (P2-05): the sliders that shape a default head before the fit, and the sums behind
"Guess from photos". Plain numpy; nothing here needs Blender (fit_start.py is the part that does).

The data is MakeHuman's own modelling targets (CC0), read at the vertices of the two default heads by
tools/build_start_targets.py and kept beside them:

    models/start_targets.json            the sliders: name, plain label, group, least, most, shown in the panel
    models/start_targets_<kind>.npz      per slider and side the vertices it moves and how far (metres)

A slider goes from -1 to 1 (0 to 1 for the seven face outlines) and 0 is the head as shipped. Above 0 it adds
its "incr" moves times the value, below 0 its "decr" moves times the size of the value: the two are MakeHuman's
own two targets and are not exactly each other's opposite. The starting shape is the sum over the sliders,

    offsets(kind, values) = sum_k  value_k x moves_k            (n, 3), the head's own coordinates

and the fit adds its control offsets on top of it. The head files themselves hold none of this.
"""
import json
import os

import numpy as np

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
SPEC = os.path.join(MODELS, "start_targets.json")
HUBER = 0.012            # image units, as in the fit (solver.solve): a pin further off than this pulls less
MU = 0.0007              # image units: what a slider at full value costs in a guess, per unit of pin weight
SHARE = 0.05             # ... and the pins move at least this share of what the whole head moves
SEEN = 0.0005             # image units: a slider side joins a guess when at full value it moves the pins this far (rms)
_cache = {}

# The starting faces of a head: one or two ready-made settings of the sliders, to begin from the one nearer the person.
# "" is the head as shipped. The male head as shipped is narrow for a man: 146 mm across the skull, where the average man
# of the NIOSH survey (Zhuang and Bradtmiller 2005, 2,543 men) has 153. "broad" is the other end, 160 mm across the skull,
# 157 at the cheekbones and 138 at the jaw corners: about the survey's 87th, 97th and 93rd percentiles. The features keep nearly
# their size, so the face is large around them. Built from proportions, not from any one person.
FACES = {"male": {"broad": {
	"label": "Broad face", "values": {
		"head_wider": 0.45, "head_taller": 0.15, "head_deeper": 0.25, "head_round": 0.1, "head_square": 0.35, "face_fuller": 0.15,
		"jaw_wider": 0.4, "jaw_lower": 0.2, "chin_wider": 0.3, "chin_longer": 0.15, "cheekbones": 0.3, "temples_wider": 0.15,
		"nose_wider": 0.15, "mouth_wider": 0.1, "ears_larger": 0.1, "weight": 0.1, "muscle": 0.3}}}}
PLAIN_LABEL = "Standard face"


def faces(kind):
	"""{name: label} of the starting faces of a head, the shipped one ("") first."""
	return {"": PLAIN_LABEL, **{k: f["label"] for k, f in FACES.get(kind, {}).items()}}


def face_values(kind, face):
	"""The sliders of a starting face ({} for the head as shipped, and for a name the head does not have)."""
	return clean(FACES.get(kind, {}).get(face or "", {}).get("values"))


def split_head(choice):
	""""male_broad" -> ("male", "broad"); "male" -> ("male", ""). A head and its starting face as one word."""
	kind, _, face = str(choice).partition("_")
	return kind, face


def spec():
	"""The sliders' description (start_targets.json), read once."""
	if "spec" not in _cache:
		with open(SPEC, encoding="utf-8") as f:
			_cache["spec"] = json.load(f)
	return _cache["spec"]


def available():
	return os.path.exists(SPEC)


def sliders(shown=None):
	"""The sliders in panel order; shown=True only those of the panel, False those only a guess reaches."""
	return [s for s in spec()["sliders"] if shown is None or bool(s["shown"]) == shown]


def slider(name):
	if "by_name" not in _cache:
		_cache["by_name"] = {s["name"]: s for s in spec()["sliders"]}
	return _cache["by_name"].get(name)


def groups():
	return list(spec()["groups"])


def kinds():
	"""{kind: vertex count} of the heads that have starting-shape data."""
	return {k: int(d["verts"]) for k, d in spec()["kinds"].items()}


def load(kind):
	"""{"<slider>.<side>": (vertex numbers, moves)} of one head, read once."""
	key = ("data", kind)
	if key not in _cache:
		info = spec()["kinds"].get(kind)
		if info is None:
			raise KeyError(f"no starting-shape data for the head {kind!r}")
		out = {}
		with np.load(os.path.join(MODELS, info["file"])) as z:
			for name in z.files:
				if name.endswith(".i"):
					out[name[:-2]] = (z[name].astype(np.int64), z[name[:-2] + ".d"].astype(float))
		_cache[key] = out
	return _cache[key]


def clean(values):
	"""The slider values as they are stored: known sliders only, each inside its range, zeros left out."""
	out = {}
	for name, x in (values or {}).items():
		s = slider(name)
		if s is None:
			continue
		x = float(min(max(float(x), s["least"]), s["most"]))
		if abs(x) > 1e-9:
			out[name] = round(x, 4)
	return out


def moves(kind, name, side):
	"""One slider side as a full (n, 3) array (zeros where it moves nothing), or None when it has no such side."""
	got = load(kind).get(f"{name}.{side}")
	if got is None:
		return None
	D = np.zeros((kinds()[kind], 3))
	D[got[0]] = got[1]
	return D


def offsets(kind, values):
	"""The starting shape as moves of every vertex of the head (n, 3), in metres and the head's own coordinates."""
	data = load(kind)
	D = np.zeros((kinds()[kind], 3))
	for name, x in clean(values).items():
		got = data.get(f"{name}.{'incr' if x > 0 else 'decr'}")
		if got is not None:
			D[got[0]] += abs(x) * got[1]
	return D


def is_plain(values):
	return not clean(values)


# ---------------------------------------------------------------- Guess from photos
def columns(kind, names=None):
	"""The unknowns of a guess: one per slider side, each from 0 to its limit. -> [(name, side, most)]"""
	data = load(kind)
	out = []
	for s in spec()["sliders"]:
		if names is not None and s["name"] not in names:
			continue
		if f"{s['name']}.incr" in data and s["most"] > 0:
			out.append((s["name"], "incr", float(s["most"])))
		if f"{s['name']}.decr" in data and s["least"] < 0:
			out.append((s["name"], "decr", float(-s["least"])))
	return out


def to_unknowns(cols, values):
	v = clean(values)
	return np.array([max(0.0, v.get(n, 0.0)) if side == "incr" else max(0.0, -v.get(n, 0.0)) for n, side, _ in cols])


def to_values(cols, x):
	out = {}
	for (n, side, _), xi in zip(cols, x):
		out[n] = out.get(n, 0.0) + (xi if side == "incr" else -xi)
	return clean(out)


def bounded(H, g, x, hi, free=None, sweeps=300, tol=1e-6):
	"""min 1/2 x'Hx + g'x with 0 <= x <= hi (H symmetric, positive definite): one unknown at a time, clipped.
	free: which unknowns may move at all. A few dozen unknowns, so this is quick even in Blender's own numpy."""
	x = np.clip(np.asarray(x, float), 0.0, hi)
	r = H @ x + g                       # the gradient, kept up to date
	d = np.maximum(np.diag(H), 1e-30)
	order = [i for i in range(len(x)) if free is None or free[i]]
	for _ in range(sweeps):
		moved = 0.0
		for i in order:
			new = min(max(x[i] - r[i] / d[i], 0.0), hi[i])
			step = new - x[i]
			if step:
				r += H[:, i] * step
				x[i] = new
				moved = max(moved, abs(step))
		if moved < tol:
			break
	return x


def dense(kind, cols):
	"""The unknowns' moves as one array (unknowns, n, 3), kept for the next step."""
	key = ("dense", kind, tuple((n, s) for n, s, _ in cols))
	if key not in _cache:
		_cache[key] = np.stack([moves(kind, n, s) for n, s, _ in cols])
	return _cache[key]


def guess_step(kind, views, values, mu=MU, names=None, huber=HUBER, seen=SEEN, cameras_follow=True, prior=None):
	"""One bounded least-squares step of Guess from photos, with the cameras held:

	    min over a   sum over pins  w |proj(P + D a) - uv|^2  +  mu^2 W |a - prior|^2        each a inside its range

	linearised about the current values (W: the summed pin weight, so that more photos do not make the sliders
	freer than the same evidence on fewer). A slider side the pins hardly see (at full value it moves them less than
	`seen`, weighted rms: the ears, the back of the head) is left where it is: nothing in the
	photos could hold it, and noise would run it to its limit.
	prior: the slider values the guess is held near (a chosen starting face); None: the head as shipped.
	views: [{"vert" (k,), "uv" (k, 2), "w" (k,), "R", "t", "f", "P" (k, 3)}], P being where the pins' vertices
	are now (the head with the current starting shape, and the photo's expression).
	-> (new values, {"rows", "before", "after": the weighted rms miss in image units, "left_out": [slider sides]})."""
	cols = columns(kind, names)
	x0 = to_unknowns(cols, values)
	hi = np.array([c[2] for c in cols])
	D = dense(kind, cols)
	nc = len(cols)
	H = np.zeros((nc, nc))
	g = np.zeros(nc)
	rows = 0
	cost0 = wsum = ksum = 0.0
	parts = []
	for v in views:
		vert = np.asarray(v["vert"], int)
		if not len(vert):
			continue
		R, t, f = np.asarray(v["R"], float), np.asarray(v["t"], float), float(v["f"])
		Xc = np.asarray(v["P"], float) @ R.T + t
		z = Xc[:, 2]
		e = f * Xc[:, :2] / z[:, None] - np.asarray(v["uv"], float)
		en = np.linalg.norm(e, axis=1)
		w0 = np.asarray(v["w"], float)
		w = np.sqrt(w0) * np.where(en > huber, np.sqrt(huber / np.maximum(en, 1e-12)), 1.0)
		# the picture-by-world derivative of each pin: A (k, 2, 3)
		A = np.empty((len(vert), 2, 3))
		A[:, 0, :] = (f / z)[:, None] * (R[0][None, :] - (Xc[:, 0] / z)[:, None] * R[2][None, :])
		A[:, 1, :] = (f / z)[:, None] * (R[1][None, :] - (Xc[:, 1] / z)[:, None] * R[2][None, :])
		J = np.einsum("pij,cpj->pic", A, D[:, vert, :])
		Jw = (J * w[:, None, None]).reshape(-1, nc)
		ew = (e * w[:, None]).ravel()
		if cameras_follow:
			# what this photo's camera would take up by itself (a small turn and move) is not the sliders' to
			# explain: a bigger head and a nearer camera look alike. Taken out of the columns and of the miss.
			Ac = np.zeros((len(vert), 2, 3))
			Ac[:, 0, 0] = Ac[:, 1, 1] = f / z
			Ac[:, 0, 2], Ac[:, 1, 2] = -f * Xc[:, 0] / z ** 2, -f * Xc[:, 1] / z ** 2
			skew = np.zeros((len(vert), 3, 3))
			skew[:, 0, 1], skew[:, 0, 2] = Xc[:, 2], -Xc[:, 1]
			skew[:, 1, 0], skew[:, 1, 2] = -Xc[:, 2], Xc[:, 0]
			skew[:, 2, 0], skew[:, 2, 1] = Xc[:, 1], -Xc[:, 0]
			C = np.concatenate([np.einsum("pij,pjk->pik", Ac, skew), Ac], axis=2)       # (k, 2, 6): turn, move
			Cw = (C * w[:, None, None]).reshape(-1, 6)
			G = np.linalg.solve(Cw.T @ Cw + 1e-12 * np.eye(6), Cw.T)
			Jw = Jw - Cw @ (G @ Jw)
			ew = ew - Cw @ (G @ ew)
		H += Jw.T @ Jw
		g += Jw.T @ ew
		rows += len(ew)
		cost0 += float(ew @ ew)
		wsum += float((w ** 2).sum())
		ksum += float((w ** 2 * f / z).sum())        # image units per metre at the pins
		parts.append((Jw, ew))
	if not rows:
		return clean(values), {"rows": 0, "before": 0.0, "after": 0.0, "left_out": []}
	# how far a slider side at full value moves the pins, in image units (weighted rms)
	seen_by = np.sqrt(np.maximum(np.diag(H), 0.0) / max(wsum, 1e-30))
	# and how far it moves the whole head, in the same units: a slider that moves the head much more than the
	# pins (the ears: no face point is on them) is not held by the photos either
	whole = np.sqrt((D ** 2).sum(2).mean(1)) * (ksum / max(wsum, 1e-30))
	share = seen_by / np.maximum(whole, 1e-12)
	free = (seen_by >= seen) & (share >= SHARE)
	lam = mu * mu * wsum
	Hx = H + lam * np.eye(nc)
	gx = g - H @ x0 - (lam * to_unknowns(cols, prior) if prior else 0.0)
	x = bounded(Hx, gx, x0, hi, free)
	after = sum(float(((Jw @ (x - x0) + ew) ** 2).sum()) for Jw, ew in parts)
	return to_values(cols, x), {"rows": rows, "before": float(np.sqrt(cost0 / max(wsum, 1e-30))),
	                            "after": float(np.sqrt(after / max(wsum, 1e-30))),
	                            "left_out": [f"{n}.{sd}" for (n, sd, _), ok in zip(cols, free) if not ok],
	                            "seen": {f"{n}.{sd}": [round(float(a), 5), round(float(b), 3)] for (n, sd, _), a, b in zip(cols, seen_by, share)}}
