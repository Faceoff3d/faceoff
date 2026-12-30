# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Personal ARKit shapes (P4-01): the head's 52 expression shapes rebuilt for the fitted face, and put back.

The default heads' ARKit shapes are offsets made on the average head. After a fit they were simply added on top of
the fitted shape, so a blink made for the average eye did not close a taller or narrower eye, and an open jaw swung as
the average jaw does. fit() sends the average head, the fitted head and the shapes to exprfit.py (system Python),
which moves every shape onto the fitted head (deformation transfer, with eyelids and lips held together), and writes
the answer into the same shape keys: names, order, values and animation are untouched, so a Live Link Face CSV, the
sliders and exports work as before. The originals are kept in a file beside the session and restore() puts them back.

    state(session)            "none" (no shapes), "original", "personal" or "stale" (the fit changed since)
    fit(session)              rebuild the shapes for the fitted head, in one call (command line, tests)
    fit_job(session)          the same as a jobs.Job (progress, cancel)
    restore(session)          the original shapes again
    after_fit(session)        what the panel calls after Fit: rebuild when "Keep expressions fitted" is on
    shape_metrics(session)    per shape: faces turned inside out and bent, against the fitted neutral face
    lid_gaps(session)         how far the eyelids are apart with each blink shape at 1
    render_sheet(session, path, ...)   a picture of the head with chosen expressions, front and three-quarter
    render_preview(session, path)      the panel's Preview: the same expressions through the front photo's camera

Session: session["expressions"] = {"keep_fitted": bool, "personal": bool, "fitted_for": text, "check": number,
"report": {...}, "learnt": {...}} (format 5). The shape keys themselves live in the .blend, so Blender's undo
brings them back together with the session text.

Followers: an object that follows the head and has ARKit shapes of its own (eyebrows, eyelashes, teeth, tongue)
keeps its own motion and gains the change of the skin it sits on: brows and lashes point by point, teeth and
tongue as one rigid piece per shape. Eyeballs are left alone (they turn about their own centre).
"""
import hashlib
import json
import os
import subprocess
import tempfile

import bpy
import numpy as np

from . import blendshapes as B
from . import engine as E
from . import jobs as J
from . import session_format as F
from .metrics import ARKIT_52

RIGID_WORDS = ("teeth", "tooth", "tongue")
SKIP_WORDS = ("eye",)                      # eyeballs; "eyebrow" and "eyelash" are not skipped (see _kind)
CHECK_KEYS = ("jawOpen", "eyeBlinkLeft", "mouthSmileLeft")


last_report = {}            # exprfit's full report of the last fit (per shape); the session keeps only a summary


class ShapesError(RuntimeError):
	pass


# ---------------------------------------------------------------- session state
def settings(session):
	"""session["expressions"], made with its defaults when the session has none yet."""
	ex = session.get("expressions")
	if not isinstance(ex, dict):
		ex = F.new_expressions()
		session["expressions"] = ex
	for k, v in F.new_expressions().items():
		ex.setdefault(k, v)
	return ex


def _fit_id(session):
	"""A short name for the fitted shape: changes whenever the fit does."""
	U = session.get("U")
	if U is None:
		return ""
	return hashlib.sha1(np.asarray(U, np.float64).round(9).tobytes()).hexdigest()[:16]


def _check(head):
	"""A number that changes when someone else rewrites the shape keys (Create, Update, a sculpt)."""
	k = head.data.shape_keys
	if k is None:
		return 0.0
	tot = 0.0
	n = len(head.data.vertices)
	a = np.empty(n * 3, np.float32)
	for name in CHECK_KEYS:
		kb = k.key_blocks.get(name)
		if kb is not None:
			kb.data.foreach_get("co", a)
			tot += float(np.abs(a.astype(np.float64)).sum())
	return round(tot, 6)


def state(session):
	head = bpy.data.objects.get(session.get("head", ""))
	if head is None or not B.present(head):
		return "none"
	ex = settings(session)
	if not ex["personal"] or abs(_check(head) - ex["check"]) > 1e-5:
		return "original"
	return "personal" if ex["fitted_for"] == _fit_id(session) else "stale"


NOTICE = {"original": "The expression shapes are those of the average head, and this head has been fitted since. "
                      "Press Update to fit them to this head.",
          "stale": "The fit has changed since the expression shapes were made. Press Update."}


def notice(session):
	"""What to tell the user when the ARKit shapes do not belong to the head as it is now fitted, or "". The shapes
	of a head that has no fit yet, and shapes fitted to the present fit, need nothing. Shapes the user put back on
	purpose (Restore original expressions) are left alone until the fit changes again."""
	if not session or session.get("U") is None:
		return ""
	st = state(session)
	if st == "original" and settings(session).get("fitted_for") == "original:" + _fit_id(session):
		return ""
	return NOTICE.get(st, "")


def update(session):
	"""What the Update button does. A head that has been fitted gets its shapes fitted to it (fit(), the same as
	"Fit expressions to this head"); a head with no fit gets the original shapes written again. Returns
	("fitted", exprfit's report) or ("written", how many shapes)."""
	head = E.head_object(session)
	if can_fit(session)[0]:
		return "fitted", fit(session)
	n = B.update(head)
	ex = settings(session)
	ex.update(personal=False, fitted_for="", check=_check(head), report=None, learnt={})
	session.pop("blendshapes_outdated", None)
	return "written", n


def _store_path(session):
	folder = session.get("out_dir") or tempfile.gettempdir()
	safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(session.get("id") or session.get("head") or "head"))
	return os.path.join(folder, f"expressions_{safe}.npz")


# ---------------------------------------------------------------- reading and writing keys
def _kind(name):
	low = name.lower()
	if any(w in low for w in RIGID_WORDS):
		return "rigid"
	if "brow" in low or "lash" in low:
		return "skin"
	if any(w in low for w in SKIP_WORDS):
		return None
	return "skin"


def _objects(session):
	"""[(object, kind)]: the head first, then every follower that has ARKit shapes and is not an eyeball."""
	head = E.head_object(session)
	out = [(head, "head")]
	for n in session.get("followers") or []:
		ob = bpy.data.objects.get(n)
		if ob is None or ob.type != "MESH" or not B.present(ob) or E.EY.owns(ob):      # Face-Off's own eye parts are made
			continue                                                                   # again from the head's shapes (P9-05)
		kind = _kind(n)
		if kind:
			out.append((ob, kind))
	return out


def _local_deltas(ob, names):
	"""(k, n, 3) float64 offsets of the object's shape keys from its Basis, in the object's own coordinates."""
	n = len(ob.data.vertices)
	kb = ob.data.shape_keys.key_blocks
	base = np.empty(n * 3)
	ob.data.shape_keys.reference_key.data.foreach_get("co", base)
	out = np.zeros((len(names), n * 3))
	a = np.empty(n * 3)
	for i, name in enumerate(names):
		if name in kb:
			kb[name].data.foreach_get("co", a)
			out[i] = a - base
	return out.reshape(len(names), n, 3)


def _write_local(ob, names, deltas):
	n = len(ob.data.vertices)
	kb = ob.data.shape_keys.key_blocks
	base = np.empty(n * 3)
	ob.data.shape_keys.reference_key.data.foreach_get("co", base)
	for i, name in enumerate(names):
		if name in kb:
			kb[name].data.foreach_set("co", base + np.asarray(deltas[i], np.float64).reshape(-1))
	ob.data.update()


def _rot(ob):
	"""The 3 x 3 part of the object's matrix at head scale 1: local offsets @ _rot(ob).T are world offsets."""
	return E.canon_world(ob)[:3, :3]


def _to_world(ob, d):
	return d @ _rot(ob).T


def _to_local(ob, d):
	return d @ np.linalg.inv(_rot(ob)).T


def _triangles(me):
	me.calc_loop_triangles()
	t = np.empty(len(me.loop_triangles) * 3, np.int32)
	me.loop_triangles.foreach_get("vertices", t)
	return t.reshape(-1, 3)


# ---------------------------------------------------------------- the originals
def _load_store(session):
	path = _store_path(session)
	if not os.path.exists(path):
		return None
	try:
		with np.load(path) as d:
			return {k: d[k] for k in d.files}
	except (OSError, ValueError):
		return None


def originals(session, ob, names):
	"""The object's original shapes (k, n, 3), local offsets: from the kept file, else from the default head's own
	file, else (when the keys have not been rebuilt) from the keys as they are. None when they cannot be found."""
	store = _load_store(session)
	key = "o:" + ob.name
	if store is not None and key in store and store[key].shape[1] == len(ob.data.vertices):
		have = json.loads(str(store["names:" + ob.name]))
		if all(n in have for n in names):
			return np.stack([store[key][have.index(n)] for n in names]).astype(np.float64)
	if state(session) in ("original", "none"):
		return _local_deltas(ob, names)
	if ob.name == session["head"] and B.library_kind(ob):
		lib = B._library_deltas(B.library_kind(ob), len(ob.data.vertices))
		return np.stack([lib.get(n, np.zeros((len(ob.data.vertices), 3))) for n in names])
	return None


def _save_store(session, entries):
	path = _store_path(session)
	os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
	np.savez(path, **entries)
	return path


# ---------------------------------------------------------------- followers
def _closest_on_head(P, X, tris):
	"""For points P: (triangle index, barycentric weights (n, 3)) of the nearest point on the head surface X."""
	from mathutils import Vector
	from mathutils.bvhtree import BVHTree
	from mathutils.geometry import barycentric_transform
	bvh = BVHTree.FromPolygons([Vector(c) for c in X], [tuple(int(i) for i in t) for t in tris])
	ti = np.zeros(len(P), int)
	w = np.zeros((len(P), 3))
	e = (Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1)))
	for q, p in enumerate(P):
		hit = bvh.find_nearest(Vector(p))
		if hit[0] is None:
			w[q] = (1, 0, 0)
			continue
		t = tris[hit[2]]
		b = barycentric_transform(hit[0], Vector(X[t[0]]), Vector(X[t[1]]), Vector(X[t[2]]), *e)
		ti[q] = hit[2]
		w[q] = np.clip(np.array(b), 0, 1)
		w[q] /= w[q].sum()
	return ti, w


def _rigid(P, Q):
	"""The turn R and move t that best carry points P onto Q (Kabsch)."""
	pc, qc = P.mean(0), Q.mean(0)
	U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
	d = np.sign(np.linalg.det(Vt.T @ U.T))
	R = Vt.T @ np.diag([1, 1, d]) @ U.T
	return R, qc - R @ pc


def follower_shapes(session, ob, kind, names, head_old, head_new, own):
	"""The follower's shapes after the head's changed from head_old to head_new (world offsets, (k, n_head, 3)).
	own: the follower's original shapes (k, n, 3), world offsets. Returns world offsets (k, n, 3)."""
	head = E.head_object(session)
	X0 = E.rest_coords(head)
	tris = _triangles(head.data)
	P0 = E.rest_coords(ob)
	P1 = E.key_coords(ob, E.KEY)
	if P1 is None:
		P1 = P0
	ti, w = _closest_on_head(P0, X0, tris)
	t = tris[ti]
	out = own.copy()
	for i in range(len(names)):
		moved = np.linalg.norm(own[i], axis=1) > 1e-7
		if not moved.any():
			continue
		skin_old = (head_old[i][t] * w[:, :, None]).sum(1)
		skin_new = (head_new[i][t] * w[:, :, None]).sum(1)
		if kind == "rigid":
			# the piece moves as one: take the skin's change around it as a turn and a move of the moved part
			src = P1[moved] + own[i][moved]
			R, tr = _rigid(src, src + (skin_new - skin_old)[moved])
			out[i][moved] = (src @ R.T + tr) - P1[moved]
		else:
			out[i][moved] = own[i][moved] + (skin_new - skin_old)[moved]
	return out


# ---------------------------------------------------------------- fit
def _job_paths():
	base = os.path.join(tempfile.gettempdir(), f"faceoff_exprfit_{os.getpid()}")
	return base + "_in.npz", base + "_out.npz"


def can_fit(session):
	"""(ok, why not)."""
	head = bpy.data.objects.get(session.get("head", ""))
	if head is None:
		return False, "There is no head."
	if not B.present(head):
		return False, "The head has no ARKit shapes. Create them first."
	if session.get("U") is None:
		return False, "Fit the head to the photos first."
	return True, ""


def hidden_mask(session):
	"""Per head vertex: True when it cannot be seen from outside (a mouth cavity, the inside of a nostril)."""
	head = E.head_object(session)
	X0 = E.rest_coords(head)
	b = E.basis(session)
	mask = np.zeros(len(X0), bool)
	if b is not None:
		mask[b.region[~E.visible_host(head, X0, b.region)]] = True
	return mask


def prepare(session):
	"""On the main thread: read the two neutral faces and the original shapes, write exprfit.py's job file.
	Returns what command() and finish() need. Nothing in the scene is changed."""
	ok, why = can_fit(session)
	if not ok:
		raise ShapesError(why)
	head = E.head_object(session)
	names = B.present(head)
	objs = _objects(session)
	orig = {}
	for ob, kind in objs:
		own_names = [n for n in names if n in ob.data.shape_keys.key_blocks]
		o = originals(session, ob, own_names)
		if o is None:
			raise ShapesError(f"The original shapes of {ob.name} were not found (the file {os.path.basename(_store_path(session))} "
			                  "beside the session is missing). Press Update in Expressions (ARKit), then try again.")
		orig[ob.name] = (own_names, o)
	N0 = E.rest_coords(head)
	N1 = E.current_coords(session)
	deltas = _to_world(head, orig[head.name][1])
	inp, out = _job_paths()
	np.savez(inp, N0=N0, N1=N1, tris=_triangles(head.data), deltas=deltas, hidden=hidden_mask(session),
	         meta=np.array(json.dumps({"names": names})))
	return {"in": inp, "out": out, "names": names, "orig": orig, "objects": [(ob.name, kind) for ob, kind in objs],
	        "head_world_orig": deltas, "fit_id": _fit_id(session)}


def command(prep):
	return [E.env_setting("PYTHON", "python"), "-I", os.path.join(E.HERE, "exprfit.py"), "--job", prep["in"], prep["out"]]


def _env():
	# four maths threads, as for the solver: the default count is many times slower on small matrices
	return dict(os.environ, OPENBLAS_NUM_THREADS=E.prefs.solver_threads())


def finish(session, prep):
	"""Write the fitted shapes into the keys of the head and its followers, keep the originals, record the result."""
	with np.load(prep["out"]) as d:
		rep = json.loads(str(d["report"]))
		new_world = d["deltas"].astype(np.float64)
	head = E.head_object(session)
	names = prep["names"]
	store = {}
	personal = {}
	for name, kind in prep["objects"]:
		ob = bpy.data.objects[name]
		own_names, o = prep["orig"][name]
		store["o:" + name] = o.astype(np.float32)
		store["names:" + name] = np.array(json.dumps(own_names))
		if kind == "head":
			new_local = _to_local(ob, new_world)
		else:
			idx = [names.index(n) for n in own_names]
			fw = follower_shapes(session, ob, kind, own_names, prep["head_world_orig"][idx], new_world[idx], _to_world(ob, o))
			new_local = _to_local(ob, fw)
		personal[name] = (own_names, new_local)
		store["p:" + name] = new_local.astype(np.float32)
	for name, (own_names, new_local) in personal.items():
		_write_local(bpy.data.objects[name], own_names, new_local)
	_save_store(session, store)
	ex = settings(session)
	shapes = rep["shapes"]
	worst = max(shapes.items(), key=lambda kv: kv[1]["inside_out"]["fitted"] - kv[1]["inside_out"]["average_head"])
	ex.update(personal=True, fitted_for=prep["fit_id"], check=_check(head), learnt={})
	ex["report"] = {
		"shapes": len(names), "seconds": rep["seconds"],
		"inside_out": {"average_head": rep["inside_out_average_head"], "plain": rep["inside_out_plain"], "fitted": rep["inside_out_fitted"]},
		"new_folds_worst": [worst[0], int(max(0, worst[1]["inside_out"]["fitted"] - worst[1]["inside_out"]["average_head"]))],
		"closing": {k: v["closing"] for k, v in shapes.items() if k.startswith("eyeBlink") and v.get("closing")},
		"closes_at": {k: v["closes_at"] for k, v in shapes.items() if v.get("closes_at")},
	}
	session.pop("blendshapes_outdated", None)
	E.HM.sync_low(session)                 # the low head carries the same shapes
	for p in (prep["in"], prep["out"]):
		if os.path.exists(p):
			os.remove(p)
	E.EY.keys_rewritten(head, session)      # P9-01: the eyes' own corrections are made again for the new shapes
	_dark_mouth(head)
	E.log(f"expressions fitted to the head: {len(names)} shapes in {rep['seconds']} s")
	last_report.clear()
	last_report.update(rep)
	return rep


def _dark_mouth(head):
	"""A head with no mouth cavity of its own shows a dark inside through open lips (mouth_inside.py), not the lit back
	of its own skull. Never raises: a picture or a fit must not fail over a material."""
	try:
		from . import mouth_inside as MI
		if not MI.has_cavity(head):
			MI.dark_inside(head)
	except Exception as e:           # noqa: BLE001
		E.log("mouth inside not darkened:", e)


def _tidy(prep):
	"""Take the job's two files out of the temp folder (also after a failure or a Cancel: they were left there)."""
	for p in (prep or {}).get("in"), (prep or {}).get("out"):
		if p and os.path.exists(p):
			try:
				os.remove(p)
			except OSError:
				pass


def fit(session):
	"""Rebuild the shapes for the fitted head (one call; blocks for about two seconds). Returns exprfit's report."""
	prep = prepare(session)
	try:
		r = subprocess.run(command(prep), capture_output=True, text=True, env=_env(),
		                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
		if r.returncode != 0:
			raise ShapesError("fitting the expressions failed (needs the system Python with numpy): " + r.stderr[-600:])
		return finish(session, prep)
	finally:
		_tidy(prep)


def fit_job(session):
	"""The same as a job: the panel stays responsive, the bar moves per shape, Cancel leaves everything as it was."""
	backup = F.dumps(session)

	def start(job):
		job.data["prep"] = prepare(session)

	def done(job):
		job.data["report"] = finish(session, job.data["prep"])
	job = J.Job("fit expressions", [
		J.Immediate("Reading the head", start, weight=0.1),
		J.ProcessStep("Fitting expressions", lambda job: command(job.data["prep"]), weight=2.0, env=_env(),
		              what="fitting the expressions (needs the system Python with numpy)"),
		J.Immediate("Writing the shapes", done, weight=0.1, cancellable=False)],
		restore=lambda: (E.restore_session(session, backup), _tidy(job.data.get("prep"))), data={})
	return job


def restore(session):
	"""Put the original shapes back on the head and its followers. Returns how many shapes were written."""
	head = E.head_object(session)
	names = B.present(head)
	n = 0
	todo = []
	for ob, kind in _objects(session):
		own_names = [x for x in names if x in ob.data.shape_keys.key_blocks]
		store = _load_store(session)
		key = "o:" + ob.name
		o = None
		if store is not None and key in store and store[key].shape[1] == len(ob.data.vertices):
			have = json.loads(str(store["names:" + ob.name]))
			if all(x in have for x in own_names):
				o = np.stack([store[key][have.index(x)] for x in own_names]).astype(np.float64)
		if o is None and kind == "head" and B.library_kind(ob):
			lib = B._library_deltas(B.library_kind(ob), len(ob.data.vertices))
			o = np.stack([lib.get(x, np.zeros((len(ob.data.vertices), 3))) for x in own_names])
		if o is None:
			if kind == "head":
				raise ShapesError("The original shapes were not found: the file " + os.path.basename(_store_path(session))
				                  + " beside the session is missing.")
			continue
		todo.append((ob, own_names, o))
	for ob, own_names, o in todo:
		_write_local(ob, own_names, o)
		n += len(own_names) if ob == head else 0
	ex = settings(session)
	# "original:<fit>": the user chose the original shapes for this fit, so notice() stays quiet until it changes
	ex.update(personal=False, fitted_for="original:" + _fit_id(session), check=_check(head), report=None, learnt={})
	E.HM.sync_low(session)                 # the low head carries the same shapes
	E.EY.keys_rewritten(head, session)      # P9-01: the eyes' own corrections are made again for the restored shapes
	return n


def after_fit(session, quick=False, pose_only=False):
	"""Called by the panel after a fit. When the shapes have been fitted to this head before and "Keep expressions
	fitted" is on, a full fit rebuilds them for the new face (about two seconds). A quick re-fit after a pin edit
	and a camera-only fit leave them; state() then says "stale" and the panel offers the button. Shapes that were
	never fitted are never touched. Never raises: a fit must not fail because of this.
	Returns a short note for the status line, or ""."""
	try:
		if quick or pose_only or not settings(session)["keep_fitted"] or state(session) != "stale":
			return ""
		if B.non_neutral(E.head_object(session)):
			return " Expressions not updated: the head shows an expression."
		learnt = bool(settings(session).get("learnt"))
		fit(session)
		return " Expressions fitted." + (" Learn from the photos again." if learnt else "")
	except Exception as e:           # noqa: BLE001 - the fit itself succeeded; say what went wrong and carry on
		E.log("expressions not fitted:", e)
		return " Expressions not fitted: " + str(e)[:120]


# ---------------------------------------------------------------- measurements
def shape_metrics(session, names=None):
	"""Per ARKit shape at value 1 on the fitted head: faces turned inside out and faces bent by more than 60 degrees,
	against the fitted neutral face (metrics.shape_folds)."""
	from . import metrics as M
	head = E.head_object(session)
	names = names or B.present(head)
	base = E.current_coords(session)
	d = _to_world(head, _local_deltas(head, names))
	out = {}
	for i, n in enumerate(names):
		out[n] = M.shape_folds(head.data, base, base + d[i])
	return out


def lid_gaps(session):
	"""With each blink shape at 1 on the fitted head: how far the eyelids' meeting points are apart (mm; mean and
	worst), the same on the average head with its own closed lids, and the worst difference between the two
	("gap_off_fitted_mm": 0 means every pair of meeting points is exactly as far apart as on the average head's closed
	eye; "off_closed_fitted_mm" is the same for the offset between them as a vector). The average head's blink
	is taken at the amount where its lids meet (exprfit.closing_amount), not at 1 where they have crossed."""
	from . import exprfit as X
	head = E.head_object(session)
	names = [n for n in ("eyeBlinkLeft", "eyeBlinkRight") if n in B.present(head)]
	if not names:
		return {}
	orig = originals(session, head, names)
	if orig is None:
		return {}
	N0, N1 = E.rest_coords(head), E.current_coords(session)
	src = _to_world(head, orig)
	now = _to_world(head, _local_deltas(head, names))
	tris = _triangles(head.data)
	keys = X.two_ring_keys(len(N0), tris)
	out = {}
	hidden = hidden_mask(session)
	for i, n in enumerate(names):
		a = X.closing_amount(N0, src[i], hidden=hidden)
		g = X.closing_gap(N0, N1, src[i] * a, now[i], tris, keys, plain=src[i])
		if g:
			g["average_head_closes_at"] = round(a, 3)
			out[n] = g
	return out


# ---------------------------------------------------------------- pictures
SHEET = (("Neutral", {}), ("Blink", {"eyeBlinkLeft": 1, "eyeBlinkRight": 1}), ("Jaw open", {"jawOpen": 1}),
         ("Smile", {"mouthSmileLeft": 1, "mouthSmileRight": 1}), ("Brow up", {"browInnerUp": 1}),
         ("Pucker", {"mouthPucker": 1}))
FRAMES = {"face": (0.27, "nose", (0.0, -0.005)), "eyes": (0.13, "eyes", (0.0, 0.0)), "mouth": (0.12, "mouth", (0.0, 0.0))}


def _anchor(session, what):
	X = E.current_coords(session)
	lm = session["bind"]["lm_vert"]

	def at(ids):
		v = [lm[i] for i in ids if lm[i] >= 0]
		return X[v].mean(0) if v else None
	nose = at([1, 4])
	if nose is None:
		nose = np.array([0.0, X[:, 1].min(), X[:, 2].max() - 0.13])
	if what == "eyes":
		p = at([33, 133, 362, 263, 168])
		return nose + np.array([0, 0, 0.04]) if p is None else np.array([nose[0], p[1], p[2]])
	if what == "mouth":
		p = at([61, 291, 0, 17])
		return nose + np.array([0, 0, -0.04]) if p is None else np.array([nose[0], p[1], p[2]])
	return nose


def set_values(session, values):
	"""Set ARKit shape values on the head and its followers (others to 0). Returns the values that were there."""
	before = {}
	for n in [session["head"]] + list(session.get("followers") or []):
		ob = bpy.data.objects.get(n)
		if ob is None or ob.type != "MESH" or ob.data.shape_keys is None:
			continue
		kb = ob.data.shape_keys.key_blocks
		before[n] = {k: kb[k].value for k in ARKIT_52 if k in kb}
		for k in before[n]:
			kb[k].value = float(values.get(k, 0.0))
	return before


def _put_back(before):
	for n, vals in before.items():
		ob = bpy.data.objects.get(n)
		if ob is not None:
			for k, v in vals.items():
				ob.data.shape_keys.key_blocks[k].value = v


def _hold_animation(session):
	"""Switch off whatever animates the shape values (an action, NLA strips) while pictures are made: a render
	evaluates animation and would put its own values back. Returns what _release_animation needs."""
	held = []
	for n in [session["head"]] + list(session.get("followers") or []):
		ob = bpy.data.objects.get(n)
		k = ob.data.shape_keys if ob is not None and ob.type == "MESH" else None
		ad = k.animation_data if k is not None else None
		if ad is None:
			continue
		held.append((ad, ad.action, getattr(ad, "action_slot", None), ad.use_nla))
		ad.action = None
		ad.use_nla = False
	return held


def _release_animation(held):
	for ad, action, slot, use_nla in held:
		ad.use_nla = use_nla
		if action is not None:
			ad.action = action
			if slot is not None:
				try:
					ad.action_slot = slot
				except (AttributeError, TypeError, RuntimeError):
					pass


def render_shots(session, folder, items, angles=(0, 40), frame="face", size=384, prefix=""):
	"""One picture per (label, values) item and angle (degrees about the up axis; 0 is the front). Returns
	{(label, angle): path}. The head's shape values are put back afterwards."""
	os.makedirs(folder, exist_ok=True)
	head = E.head_object(session)
	parts = [head] + [bpy.data.objects[f] for f in session["followers"] if f in bpy.data.objects]
	scale, what, shift = FRAMES[frame]
	c = _anchor(session, what)
	depth = 0.09 if frame == "face" else 0.0
	centre = np.array([c[0] + shift[0], c[1] + depth, c[2] + shift[1]])
	before = set_values(session, {})
	held = _hold_animation(session)
	done = {}
	tmp = E._TempScene(parts, (size, size))
	try:
		try:
			tmp.scene.eevee.taa_render_samples = 16      # check pictures, not beauty shots: a quarter of the default work
		except AttributeError:
			pass
		tmp.cam.type = "ORTHO"
		tmp.cam.ortho_scale = scale
		tmp.cam.clip_start, tmp.cam.clip_end = 0.1, 10.0
		for label, values in items:
			set_values(session, values)
			for ang in angles:
				a = np.radians(ang)
				pos = centre + 2.0 * np.array([np.sin(a), -np.cos(a), 0.0])
				tmp.cam_ob.location = E.to_world(session, pos).tolist()      # the head where it stands in the scene
				tmp.cam_ob.rotation_euler = (np.radians(90), 0, a)
				safe = "".join(ch if ch.isalnum() else "_" for ch in label)
				path = os.path.join(folder, f"{prefix}{safe}_{frame}_{ang}.png")
				tmp.render(path)
				done[(label, ang)] = path
	finally:
		tmp.close()
		_put_back(before)
		_release_animation(held)
	return done


def _pixels(path):
	img = bpy.data.images.load(path)
	try:
		w, h = img.size
		a = np.empty(w * h * 4, np.float32)
		img.pixels.foreach_get(a)
		return a.reshape(h, w, 4)
	finally:
		bpy.data.images.remove(img)


def tile(paths_grid, out_path):
	"""Put pictures side by side: paths_grid is a list of rows, each a list of picture files of the same size."""
	rows = []
	for row in paths_grid:
		rows.append(np.concatenate([_pixels(p) for p in row], axis=1))
	sheet = np.concatenate(rows[::-1], axis=0)            # Blender's pixel rows run bottom-up
	h, w = sheet.shape[:2]
	img = bpy.data.images.new("FaceOff_tmp_sheet", w, h, alpha=False)
	try:
		img.pixels.foreach_set(sheet.ravel())
		img.filepath_raw = out_path
		img.file_format = "PNG"
		img.save()
	finally:
		bpy.data.images.remove(img)
	return out_path


def front_view(session):
	"""The photo taken most nearly from the front that has a camera (the one whose camera looks most squarely at the face),
	or None."""
	best, score = None, -2.0
	for v in session.get("views") or []:
		if not v.get("cam") or not v.get("enabled", True):
			continue
		forward = np.array(v["cam"]["R"], float)[2]          # the camera's viewing direction in the head's space
		if forward[1] > score:                                # the head faces -Y: a front camera looks along +Y
			best, score = v, float(forward[1])
	return best


def render_through_photo(session, view, out_path, items=SHEET, max_side=256, margin=0.3):
	"""The check picture as the task asks for it: each expression rendered through the camera of `view` (the front photo),
	cut to the square round the face, side by side. Returns out_path."""
	head = E.head_object(session)
	parts = [head] + [bpy.data.objects[f] for f in session["followers"] if f in bpy.data.objects]
	w, h = view["size"]
	uv = np.array([p["uv"] for p in view["pins"]], float)
	if len(uv) < 3:
		raise ShapesError(f"{view['name']} has too few pins to frame the face")
	x, y = (uv[:, 0] + 0.5) * w, uv[:, 1] * w + 0.5 * h
	side = float(min(max(x.max() - x.min(), y.max() - y.min()) * (1.0 + 2 * margin), w, h))
	x0 = float(np.clip(0.5 * (x.min() + x.max()) - 0.5 * side, 0, w - side))
	y0 = float(np.clip(0.5 * (y.min() + y.max()) - 0.54 * side, 0, h - side))
	k = max_side / side
	folder = os.path.join(os.path.dirname(os.path.abspath(out_path)), "_parts")
	os.makedirs(folder, exist_ok=True)
	before = set_values(session, {})
	held = _hold_animation(session)
	shots = []
	tmp = E._TempScene(parts, (max(8, int(round(w * k))), max(8, int(round(h * k)))))
	try:
		try:
			tmp.scene.eevee.taa_render_samples = 16
		except AttributeError:
			pass
		tmp.cam.sensor_fit = "HORIZONTAL"
		tmp.cam.sensor_width = 36.0
		tmp.cam.lens = view["f"] * 36.0
		tmp.cam.clip_start = 0.02
		tmp.cam_ob.matrix_world = E.camera_world(session, view["cam"]["R"], view["cam"]["t"])      # the head where it stands, at its size
		r = tmp.scene.render                                  # only the face square (Blender counts y from the bottom)
		r.use_border, r.use_crop_to_border = True, True
		r.border_min_x, r.border_max_x = x0 / w, (x0 + side) / w
		r.border_min_y, r.border_max_y = 1.0 - (y0 + side) / h, 1.0 - y0 / h
		for label, values in items:
			set_values(session, values)
			safe = "".join(ch if ch.isalnum() else "_" for ch in label)
			shots.append(os.path.join(folder, f"photo_{safe}.png"))
			tmp.render(shots[-1])
	finally:
		tmp.close()
		_put_back(before)
		_release_animation(held)
	tile([shots], out_path)
	for p in shots:
		os.remove(p)
	try:
		os.rmdir(folder)
	except OSError:
		pass
	return out_path


def render_preview(session, out_path, size=256):
	"""The panel's Preview: Blink, Jaw open, Smile, Brow up and Pucker (and the neutral face) through the front photo's
	camera; without a fitted photo, the front and three-quarter sheet. Returns (out_path, the photo's name or "")."""
	view = front_view(session)
	if view is not None and len(view.get("pins") or []) >= 3:
		return render_through_photo(session, view, out_path, SHEET, size), view["name"]
	return render_sheet(session, out_path, size=size), ""


def render_sheet(session, out_path, items=SHEET, angles=(0, 40), frame="face", size=384, keep_parts=False):
	"""The check picture: one column per expression, one row per angle. Returns out_path."""
	folder = os.path.join(os.path.dirname(os.path.abspath(out_path)), "_parts")
	shots = render_shots(session, folder, items, angles, frame, size)
	tile([[shots[(label, ang)] for label, _ in items] for ang in angles], out_path)
	if not keep_parts:
		for p in shots.values():
			os.remove(p)
		try:
			os.rmdir(folder)
		except OSError:
			pass
	return out_path


# ---------------------------------------------------------------- the command line
def run_option(session, option, out_dir):
	"""What `cli.py ... --expressions <option>` does. Returns a report with "lines" to print."""
	rep = {"option": option, "lines": []}
	if option == "fit":
		r = fit(session)
		gaps = lid_gaps(session)
		rep["seconds"] = r["seconds"]
		rep["inside_out"] = settings(session)["report"]["inside_out"]
		rep["lid_gaps"] = gaps
		io = rep["inside_out"]
		rep["lines"].append(f"{len(r['shapes'])} shapes fitted to the head in {r['seconds']} s; triangles turned inside out, "
		                    f"all shapes together: {io['fitted']} (the same shapes unfitted: {io['plain']}; on the average head: {io['average_head']})")
		for k, g in gaps.items():
			rep["lines"].append(f"{k}: eyelid gap within {g['gap_off_fitted_mm']} mm of closed (unfitted: {g['gap_off_plain_mm']} mm)")
	elif option == "restore":
		rep["restored"] = restore(session)
		rep["lines"].append(f"{rep['restored']} original shapes restored")
	elif option in ("learn", "forget"):
		from . import learnt_shapes
		rep.update(learnt_shapes.run_option(session, option, out_dir))
	else:
		raise ShapesError(f"unknown expressions option {option!r}")
	rep["state"] = state(session)
	if session.get("bind"):
		rep["check"] = render_sheet(session, os.path.join(out_dir, "expressions_check.png"), size=256)
		rep["lines"].append("check picture: " + rep["check"])
	return rep
