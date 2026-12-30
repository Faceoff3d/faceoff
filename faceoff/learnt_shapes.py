# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Expressions learnt from photos (P4-02): how this person smiles, folded into the ARKit shapes.

MediaPipe scores every photo for the 52 ARKit shapes. A smiling photo's scores, less what the neutral photos score
on average, say how much of each shape the person is making ("Smile 0.83"). learn() puts the fitted head into that
expression with the head's own shapes and looks at what is still wrong in the photo: it gives the photo a small bend
of its own on top (the solver's control points again, stiff, only where the shapes in use move the face,
mirror-symmetric unless the photo keeps its asymmetry), and then shares that bend out among the shapes in use, in
proportion to their amounts: a smile at 0.8 puts 1/0.8 of it into the two smile shapes, so the shape at the
photographed strength is the photographed face.

Nothing about the neutral fit changes: the head's shape, the other photos and their cameras are not touched. The
solver itself is not changed either: the bend is an ordinary solve of one photo on the fitted head wearing the
expression.

    baseline(session)          the neutral photos' average MediaPipe scores
    detected(session, view)    this photo's scores above that baseline, strongest first
    label(session, view)       "Smile 0.82", for the panel
    learn(session)             learn from every expression photo; returns a report (one call: command line, tests)
    learn_job(session)         the same as a jobs.Job: the panel shows its progress, Blender keeps drawing, Cancel
                               leaves the shapes, the photos and the session as they were
    forget(session)            the shapes as Fit expressions to this head made them, exactly
    render_pair(session, name, path)   photo | shapes before | shapes after, through the photo's camera

Session: session["expressions"]["learnt"][photo] = {"U": the bend, "amounts", "keys", "keep_asymmetry",
"miss_before_px", "miss_after_px", "largest_change_mm", "before": the photo's camera and amounts as they were}.
The learnt offsets themselves are in the shape keys; the shapes without them are kept in the file beside the session
(personal_shapes), which is what forget() writes back.
"""
import json
import os

import bpy
import numpy as np

from . import blendshapes as B
from . import engine as E
from . import jobs as J
from . import personal_shapes as PS
from . import session_format as F
from . import solver as S
from .metrics import ARKIT_52

MIN_AMOUNT = 0.2            # a shape takes part of what was learnt when the photo shows at least this much of it
LABEL_FROM = 0.3            # a photo is called "Smile 0.52" from this score. Below it nothing is said: a neutral photo scored
                            # "Brow up 0.17" (photo 3 of the test set), which is how that face rests, not an expression
WORN_FROM = 0.05            # scores above this (over the neutral baseline) are part of the expression the head wears
STIFF = 1.0                 # the photo's own bend is as stiff as the head's fit. Stiffer learnt too little: at 10 the photo's
                            # miss fell by a tenth, at 3 by 16%, at 1.2 by 20.2% and at 1 by 21% (the plan asks for 20). At 1
                            # the brow shapes reach the 6 mm cap, and a triangle the smile turned over is turned back (untangle)
WEAK = 0.1                  # holds back what a weakly shown shape takes: at amount 0.36 it gets 56% of the bend, at 0.83 87%
SYMMETRY = 10.0             # ... and this symmetric, unless the photo keeps its asymmetry
OWN_MM = 1.5                # a shape "owns" a vertex it moves by this much; less, in proportion
LEARN_PREFIXES = E.EXPRESSION_PREFIXES + ("brow",)
# A real smile is more than the mouth: the cheeks rise and the eyes narrow (a Duchenne smile). MediaPipe hardly ever scores
# cheekSquint, and scores eyeSquint low, so a smiling photo taught the head nothing there. While a smile shape is being learnt,
# (1) how much of each companion the photo shows is measured from the photo's own pins (companion_amounts: the head's own cheek
# and squint shapes, which close the lids properly, in the amount that best puts the pins where the photo has them) and that
# much of the companion goes into the smile shape, together with the little MediaPipe did score for it; (2) what the photo's
# bend then still shows where the companions move the face is learnt into the smile shape too. The person's smile then brings
# their own cheeks and eyes with it: the smile shape alone, at the photo's amount, is the photographed face, so the companions
# are no longer worn beside it (worn_after). The companions' own shapes are not changed.
COMPANIONS = {"mouthSmileLeft": ("cheekSquintLeft", "eyeSquintLeft"), "mouthSmileRight": ("cheekSquintRight", "eyeSquintRight")}
GROUPS = (("Smile", ("mouthSmileLeft", "mouthSmileRight")), ("Jaw open", ("jawOpen",)), ("Brow up", ("browInnerUp",)),
          ("Pucker", ("mouthPucker",)), ("Funnel", ("mouthFunnel",)), ("Blink", ("eyeBlinkLeft", "eyeBlinkRight")),
          ("Frown", ("mouthFrownLeft", "mouthFrownRight")), ("Cheek puff", ("cheekPuff",)))


class LearnError(RuntimeError):
	pass


# ---------------------------------------------------------------- what the photos show
def baseline(session):
	"""Average MediaPipe score per shape over the photos that are not expression photos: what this face scores
	when it is doing nothing (some people score 0.2 for a smile at rest)."""
	rows = [v["blendshapes"] for v in session["views"] if v.get("blendshapes") and not v.get("use_expression")]
	if not rows:
		return {}
	names = set().union(*rows)
	return {n: float(np.mean([r.get(n, 0.0) for r in rows])) for n in names}


def detected(session, view):
	"""{shape: score above the neutral baseline}, strongest first, scores above 0.05 only."""
	base = baseline(session)
	d = {n: float(sc) - base.get(n, 0.0) for n, sc in (view.get("blendshapes") or {}).items() if n in ARKIT_52}
	return dict(sorted(((n, round(x, 3)) for n, x in d.items() if x > 0.05), key=lambda kv: -kv[1]))


def label(session, view):
	"""The strongest named expression of a photo, as "Smile 0.82"; "" when nothing stands out."""
	d = detected(session, view)
	best = ("", 0.0)
	for name, keys in GROUPS:
		score = float(np.mean([d.get(k, 0.0) for k in keys]))
		if score > best[1]:
			best = (name, score)
	return f"{best[0]} {best[1]:.2f}" if best[1] >= LABEL_FROM else ""


def expression_views(session):
	return [v for v in session["views"] if v.get("use_expression") and v.get("enabled") and v.get("cam") and len(v["pins"]) >= 4]


# ---------------------------------------------------------------- helpers
def _mirror_map(X0, tol=0.002):
	"""For each vertex the index of its mirror image across x = 0 on the rest head, or -1."""
	Xm = X0 * np.array([-1.0, 1.0, 1.0])
	out = np.full(len(X0), -1)
	for s0 in range(0, len(X0), 1024):
		d2 = ((Xm[s0:s0 + 1024, None, :] - X0[None, :, :]) ** 2).sum(-1)
		j = d2.argmin(1)
		ok = d2[np.arange(len(j)), j] < tol * tol
		out[s0:s0 + 1024] = np.where(ok, j, -1)
	return out


def _pair_of(name):
	if name.endswith("Left"):
		return name[:-4] + "Right"
	if name.endswith("Right"):
		return name[:-5] + "Left"
	return None


def _personal_world(session, head, names):
	"""The head's shapes as Fit expressions to this head made them (before anything was learnt), world offsets."""
	store = PS._load_store(session)
	key = "p:" + head.name
	if store is None or key not in store:
		return None
	have = json.loads(str(store["names:" + head.name]))
	if not all(n in have for n in names) or store[key].shape[1] != len(head.data.vertices):
		return None
	return PS._to_world(head, np.stack([store[key][have.index(n)] for n in names]).astype(np.float64))


class _WornBasis(S.PackedBasis):
	"""A PackedBasis whose vertices wear an expression: the weights come from the neutral fitted positions (so they
	do not change with the expression), the solve starts from the worn positions."""

	def __init__(self, neutral, worn, C, sigma, L, mirror, fade):
		super().__init__(neutral + worn, C, sigma, L, mirror, fade)
		self.neutral = neutral

	def weights(self, idx):
		idx = np.asarray(idx)
		return S.interpolation_weights(self.neutral[idx], self.C, self.sigma) * self.fade[idx][:, None]


def _fitted_basis(session, mask, worn):
	"""The solver's bendable head again, standing on the fitted face and wearing an expression (`worn`, offsets per
	vertex): same control points (moved with the fit), same smoothness and mirror pairs; `mask` (per vertex, 0 to 1)
	limits the bend to where the shapes in use move the face."""
	b = E.basis(session)
	U = np.array(session["U"])
	Xn = E.current_coords(session)
	C = b.C + b.weights_for_points(b.C, E._fade_for(b.C)) @ U
	return _WornBasis(Xn, worn, C, b.sigma, b.L, b.mirror, b.fade * mask)


def _solve(basis, sv, U, *stages):
	"""One photo on the fitted head, solved in stages (each a dictionary of solver.solve options; a stage starts from
	the camera the one before it found). The pins' positions and weights are worked out here and sent as a small head
	of their own (only the pinned vertices), so the solver process needs nothing but solver.py: a one-off process in
	the system Python (the kept one holds the head's own basis). Returns one {"U", "rep", "R", "t", "f"} per stage;
	sv ends with the last stage's camera.
	A generator: it yields the solver's work as (small head, view, U, stages) and is sent the answer, so the same
	code runs in one go (_drive) or as the steps of a job (learn_job) without waiting on the main thread."""
	W = basis.weights(sv.vert)                                    # (pins, controls), from the neutral positions
	small = _PinBasis(basis.verts[sv.vert], W, basis)
	job = S.View(sv.name, np.arange(len(sv.vert)), sv.uv, sv.weight, f=sv.f, R=sv.R, t=sv.t, lock_focal=sv.lock_focal)
	job.f0 = sv.f0
	out = yield (small, job, U, stages)
	sv.R, sv.t, sv.f = out[-1]["R"], out[-1]["t"], out[-1]["f"]
	return out


def _answer(request):
	"""The solver's answer to one request of _solve, here and now."""
	small, job, U, stages = request
	if E.env_setting("INPROCESS"):
		out = []
		for kw in stages:
			Uo, rep = S.solve(small, [job], U=U, **kw)
			out.append({"U": Uo, "rep": rep, "R": np.array(job.R), "t": np.array(job.t), "f": job.f})
		return out
	return _run_small(small, job, U, stages)


def _drive(gen):
	"""Run a generator of solver requests to its end; returns what it returns."""
	try:
		request = next(gen)
		while True:
			request = gen.send(_answer(request))
	except StopIteration as e:
		return e.value


class _PinBasis:
	"""Just the pinned vertices of a _WornBasis, with their weights given (what solver.solve needs and no more)."""

	def __init__(self, verts, W, full):
		self.verts, self.W = verts, W
		self.C, self.sigma, self.L, self.mirror, self.m = full.C, full.sigma, full.L, full.mirror, full.m
		self.fade = np.ones(len(verts))

	def weights(self, idx):
		return self.W[np.asarray(idx)]


def _small_paths():
	import tempfile
	base = os.path.join(tempfile.gettempdir(), f"faceoff_learn_{os.getpid()}")
	return base + "_in.npz", base + "_out.npz"


def _small_write(request):
	small, job, U, stages = request
	np.savez(_small_paths()[0], verts=small.verts, W=small.W, C=small.C, sigma=np.array(small.sigma), L=small.L,
	         mirror=small.mirror, U=U, vert=job.vert, uv=job.uv, weight=job.weight, R=job.R, t=job.t,
	         meta=np.array(json.dumps({"f": job.f, "f0": job.f0, "lock_focal": bool(job.lock_focal), "name": job.name,
	                                   "stages": list(stages)})))


def _small_command():
	return [E.env_setting("PYTHON", "python"), "-I", os.path.join(E.HERE, "learn_solve.py"), *_small_paths()]


def _small_env():
	return dict(os.environ, OPENBLAS_NUM_THREADS=E.prefs.solver_threads())


def _small_read(stages):
	out = []
	with np.load(_small_paths()[1]) as d:
		for i in range(len(stages)):
			out.append({"U": d[f"U{i}"], "rep": json.loads(str(d[f"report{i}"])), "R": d[f"R{i}"], "t": d[f"t{i}"], "f": float(d[f"f{i}"])})
	return out


def _small_tidy():
	for q in _small_paths():
		if os.path.exists(q):
			try:
				os.remove(q)
			except OSError:
				pass


def _run_small(small, job, U, stages):
	"""solver.solve in the system Python (Blender's numpy is far slower): learn_solve.py rebuilds the pin basis from
	a file and calls the unchanged solver once per stage."""
	import subprocess
	try:
		_small_write((small, job, U, stages))
		r = subprocess.run(_small_command(), capture_output=True, text=True, env=_small_env(),
		                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
		if r.returncode != 0:
			raise LearnError("learning failed in the solver (needs the system Python with numpy): " + r.stderr[-600:])
		return _small_read(stages)
	finally:
		_small_tidy()


def _view_job(session, view):
	"""The solver's View for this photo: its usable pins and its camera, no expression shapes (the head it is
	solved on already wears the expression)."""
	head = E.head_object(session)
	pairs, _ = E._build_views(session, E.rest_coords(head), E.rest_normals(head), cull=True)
	sv = next((sv for v, sv in pairs if v is view), None)
	if sv is None:
		raise LearnError(f"{view['name']} has too few usable pins")
	out = S.View(sv.name, sv.vert, sv.uv, sv.weight, f=sv.f, R=sv.R, t=sv.t, lock_focal=True)
	out.f0 = sv.f0
	return out


def companion_amounts(X, P, sv, friends, weights, keep_asymmetry=False, ridge=1e-3):
	"""How much of each companion shape the photo shows, beyond what the head wears: the amounts (0 to 1) that bring the
	pins nearest to their places in the photo through the camera already found. X: (n, 3) the head wearing the
	expression; P: {shape: (n, 3) offsets}; sv: the solver's view (pins, camera); friends: shape names; weights: per pin
	(0 outside the region where these shapes move the face). Left and right are made equal unless asymmetry is kept."""
	friends = [f for f in friends if f in P]
	if not friends:
		return {}
	R, t = np.asarray(sv.R), np.asarray(sv.t)
	Xp = X[sv.vert]
	uv0, _ = S.project(Xp, R, t, sv.f)
	w = np.sqrt(np.asarray(weights, float) * np.asarray(sv.weight, float))[:, None]
	r = ((sv.uv - uv0) * w).ravel()
	J = np.stack([((S.project(Xp + P[f][sv.vert], R, t, sv.f)[0] - uv0) * w).ravel() for f in friends], 1)
	if not keep_asymmetry:                     # one amount for a left and right pair
		groups = {}
		for i, f in enumerate(friends):
			groups.setdefault(f[:-4] if f.endswith("Left") else f[:-5] if f.endswith("Right") else f, []).append(i)
		J = np.stack([J[:, idx].sum(1) for idx in groups.values()], 1)
		members = list(groups.values())
	else:
		members = [[i] for i in range(len(friends))]
	H = J.T @ J
	H += ridge * np.trace(H) / max(len(H), 1) * np.eye(len(H))
	g = J.T @ r
	c = np.clip(np.linalg.solve(H, g), 0, 1)
	for _ in range(3):                         # box limits: hold what hit 0 or 1, solve the rest again
		free = (c > 1e-9) & (c < 1 - 1e-9)
		if not free.any() or free.all():
			break
		fixed = ~free
		c2 = np.linalg.solve(H[np.ix_(free, free)], g[free] - H[np.ix_(free, fixed)] @ c[fixed])
		c = c.copy()
		c[free] = np.clip(c2, 0, 1)
	out = {}
	for amount, idx in zip(c, members):
		for i in idx:
			out[friends[i]] = float(amount)
	return out


def worn_after(amounts, keys):
	"""The amounts the head wears to show the photo once the shapes in `keys` have been learnt: the photo's amounts
	without the companions that went into a learnt shape (the smile now carries its own cheeks and squint)."""
	folded = {f for main, fr in COMPANIONS.items() if main in keys for f in fr if f not in keys}
	return {n: x for n, x in amounts.items() if n not in folded}


def amounts_for(session, view, names):
	"""How much of each shape the photo shows: MediaPipe's scores above the neutral baseline, left and right made
	equal unless the photo keeps its asymmetry."""
	d = detected(session, view)
	a = {n: float(min(max(d.get(n, 0.0), 0.0), 1.0)) for n in names}
	if not view.get("keep_asymmetry"):
		for n in names:
			other = _pair_of(n)
			if n.endswith("Left") and other in a:
				a[n] = a[other] = 0.5 * (a[n] + a[other])
	return {n: x for n, x in a.items() if x >= WORN_FROM}


# ---------------------------------------------------------------- learn
def can_learn(session):
	"""(ok, why not)."""
	head = bpy.data.objects.get(session.get("head", ""))
	if head is None or not B.present(head):
		return False, "The head has no ARKit shapes."
	if session.get("U") is None:
		return False, "Fit the head to the photos first."
	if not expression_views(session):
		return False, "No fitted photo is marked as an expression (the monkey switch)."
	return True, ""


def learn(session, cap_mm=None, stiff=None):
	"""Learn from every fitted expression photo. Returns {"photos": {name: {...}}, "keys": {shape: largest change mm},
	"lines": [what to tell the user]}. With no expression photo nothing is changed."""
	return _drive(_learn(session, cap_mm, stiff))


class _SolveStep(J.Step):
	"""One piece of the solver's work for learn_job: start() runs the learning on to its next request (short, on the
	main thread) and starts learn_solve.py; finish() keeps the answer for the next step. When the learning needs no
	more solving (fewer photos were usable than expected) the step is done at once."""

	def __init__(self, label, weight=1.0):
		self.label, self.weight = label, weight
		self.inner = None

	def start(self, job):
		d = job.data
		if d.get("report") is not None:
			return
		try:
			request = d["gen"].send(d.pop("answer")) if "answer" in d else next(d["gen"])
		except StopIteration as e:
			d["report"] = e.value
			return
		d["stages"] = request[3]
		self.label = f"Learning from {request[1].name}"
		_small_write(request)
		self.inner = J.ProcessStep(self.label, _small_command(), env=_small_env(),
		                           what="learning (needs the system Python with numpy)")
		self.inner.start(job)

	def poll(self, job):
		if self.inner is None:
			return True, 1.0, self.label
		done, frac, _ = self.inner.poll(job)
		return done, frac, self.label

	def finish(self, job):
		if self.inner is not None:
			job.data["answer"] = _small_read(job.data["stages"])

	def cancel(self, job):
		if self.inner is not None:
			self.inner.cancel(job)


def learn_job(session, cap_mm=None, stiff=None):
	"""learn() as a job. job.data["report"] holds the report when it is done. Nothing in the scene changes before the
	last, short step, so Cancel (or a failure) leaves the shapes, the photos' cameras and the session as they were."""
	backup = F.dumps(session)
	n = max(1, len(expression_views(session) if session.get("U") is not None else []))
	job = J.Job("learn expressions", [], data={"gen": _learn(session, cap_mm, stiff)})

	def write(j):
		d = j.data
		if d.get("report") is None:
			try:
				d["gen"].send(d.pop("answer")) if "answer" in d else next(d["gen"])
			except StopIteration as e:
				d["report"] = e.value
			else:
				raise LearnError("learning asked for more solving than was planned")
		_small_tidy()

	def put_back():
		job.data["gen"].close()
		_small_tidy()
		E.restore_session(session, backup)
	job.restore = put_back
	job.steps = [_SolveStep("Learning from the photos") for _ in range(3 * n)] + \
		[J.Immediate("Writing the shapes", write, weight=0.3, cancellable=False)]
	return job


def _learn(session, cap_mm=None, stiff=None):
	"""The learning itself, as a generator of solver requests (see _solve). The shape keys, the followers and the
	photos' cameras are written only after the last request has been answered."""
	stiff = STIFF if stiff is None else stiff
	rep = {"photos": {}, "keys": {}, "lines": []}
	ex = PS.settings(session)
	views = expression_views(session) if session.get("U") is not None else []
	if not views:
		rep["lines"].append("No expression photos: nothing learnt, nothing changed.")
		return rep
	ok, why = can_learn(session)
	if not ok:
		raise LearnError(why)
	head = E.head_object(session)
	if B.non_neutral(head):
		raise LearnError("The head shows an expression. Press Reset values first.")
	if PS.state(session) != "personal":
		PS.fit(session)                                  # learning is added to the shapes fitted to this head
	# Learning again starts from the shapes as Fit expressions to this head made them (kept in the file beside the
	# session) and from the cameras the photos had before the last learning. The keys themselves are left alone until
	# the end, so that a cancelled job has changed nothing.
	for name, old in (ex.get("learnt") or {}).items():
		b = old.get("before") or {}
		try:
			v = E.get_view(session, name)
		except KeyError:
			continue
		if b.get("cam"):
			v["cam"], v["expr"], v["rms_px"], v["max_px"] = b["cam"], b.get("expr") or {}, b.get("rms_px"), b.get("max_px")
	cap = float(cap_mm if cap_mm is not None else ex.get("learn_cap_mm", 6.0)) / 1000.0
	names = [n for n in B.present(head) if n.startswith(LEARN_PREFIXES)]
	P = _personal_world(session, head, names)
	if P is None:
		raise LearnError("The fitted shapes were not found beside the session. Press Fit expressions to this head again.")
	X0 = E.rest_coords(head)
	Xn = E.current_coords(session)
	size = np.linalg.norm(P, axis=2)                      # (k, n): how far each shape moves each vertex
	mirror = _mirror_map(X0)
	flip = np.array([-1.0, 1.0, 1.0])
	st = session["settings"]
	total = np.zeros_like(P)
	weight = np.zeros(len(names))
	done = {}
	zero = None
	for view in views:
		keep_asym = bool(view.get("keep_asymmetry"))
		amounts = amounts_for(session, view, names)
		a = np.array([amounts.get(n, 0.0) for n in names])
		active = a >= MIN_AMOUNT
		if not active.any():
			rep["lines"].append(f"{view['name']}: no expression strong enough to learn from"
			                    + (f" (largest: {max(amounts, key=amounts.get)} {max(amounts.values()):.2f})." if amounts else "."))
			continue
		before = {"cam": view["cam"], "expr": dict(view.get("expr") or {}), "rms_px": view.get("rms_px"),
		          "max_px": view.get("max_px"), "f": view["f"]}
		w_px = view["size"][0]
		own = np.clip(size / (OWN_MM / 1000.0), 0, 1) * active[:, None]            # (k, n)
		for main, friends in COMPANIONS.items():
			if main in names and active[names.index(main)]:
				k = names.index(main)
				for f in friends:
					if f in names and not active[names.index(f)]:
						own[k] = np.maximum(own[k], np.clip(size[names.index(f)] / (OWN_MM / 1000.0), 0, 1))
		mask = own.max(0)                                                           # the bend lives where the shapes in use move the face
		worn = np.tensordot(a, P, axes=1)                                           # the expression, with the shapes as they are
		basis = _fitted_basis(session, mask, worn)
		zero = np.zeros((basis.m, 3))
		# first what the shapes as they are leave wrong in the photo (camera free, no bend)
		sv = _view_job(session, view)
		first = (yield from _solve(basis, sv, zero, {"shape": False, "iters": 20}))[0]
		# then the companions (cheeks, squint) in the amounts the photo's own pins ask for, on top of what the head wears
		friends = [f for main, fr in COMPANIONS.items() if main in names and active[names.index(main)]
		           for f in fr if f in names and not active[names.index(f)]]
		extra = {}
		if friends:
			reach = np.clip(sum(size[names.index(f)] for f in friends)[sv.vert] / (OWN_MM / 1000.0), 0, 1)
			extra = companion_amounts(Xn + worn, {f: P[names.index(f)] for f in friends}, sv, friends, reach, keep_asym)
		with_friends = worn + sum(c * P[names.index(f)] for f, c in extra.items()) if extra else worn
		basis = _fitted_basis(session, mask, with_friends)
		# and the photo's own bend for what is still wrong
		bend = (yield from _solve(basis, sv, zero, {"shape": False, "iters": 10},
		                          {"shape": True, "iters": 30, "rigidity": st["rigidity"] * stiff,
		                           "symmetry": st["symmetry"] if keep_asym else SYMMETRY}))[1]
		r0, r1, Ue = first["rep"], bend["rep"], bend["U"]
		if not (r0.get("ok") and r1.get("ok")):
			raise LearnError(f"{view['name']}: {(r1 if r0.get('ok') else r0).get('why', 'the solve failed')}")
		miss0 = r0["views"][view["name"]]["rms"] * w_px
		near = mask[sv.vert] > 0.5                                                  # the pins where something can be learnt
		sv0 = _view_job(session, view)
		sv0.R, sv0.t, sv0.f = first["R"], first["t"], first["f"]
		region0 = _pin_miss(_fitted_basis(session, mask, worn), sv0, near) * w_px
		D = basis.weights(np.arange(len(Xn))) @ Ue
		if not keep_asym:
			has = mirror >= 0
			Dm = D.copy()
			Dm[has] = 0.5 * (D[has] + D[mirror[has]] * flip)
			D = Dm
		share = own * a[:, None] / ((own * (a ** 2)[:, None]).sum(0) + WEAK)[None, :]
		delta = share[:, :, None] * D[None, :, :]
		for main, fr in COMPANIONS.items():                                         # the companions' part goes into the smile shape
			if main in names and active[names.index(main)]:
				k = names.index(main)
				for f in fr:
					if f in names and not active[names.index(f)]:
						# what MediaPipe scored for the companion, and what the pins added, at the smile's own amount
						part = P[names.index(f)]
						other = _pair_of(f)
						if not keep_asym and other in names:        # the same on both sides: this side and the other's mirror image
							has = mirror >= 0
							even = part.copy()
							even[has] = 0.5 * (part[has] + P[names.index(other)][mirror[has]] * flip)
							part = even
						delta[k] += (a[names.index(f)] + extra.get(f, 0.0)) * part / max(a[k], MIN_AMOUNT)
		length = np.linalg.norm(delta, axis=2)
		delta *= np.minimum(1.0, cap / np.maximum(length, 1e-12))[:, :, None]
		total += delta * a[:, None, None]
		weight += np.where(active, a, 0.0)
		done[view["name"]] = {"view": view, "U": Ue, "amounts": amounts, "a": a, "active": active, "sv": sv, "miss0": miss0,
		                      "companions": {f: round(c, 3) for f, c in extra.items()},
		                      "region0": region0, "near": near,
		                      "miss_bend": r1["views"][view["name"]]["rms"] * w_px, "mask": mask,
		                      "before": before, "keep_asymmetry": keep_asym}
	if not done:
		if ex.get("learnt"):
			forget(session)                                # nothing could be learnt this time: what was learnt before goes too
		return rep
	learnt = total / np.maximum(weight, 1e-12)[:, None, None]
	learnt[weight <= 0] = 0.0
	# left and right alike: what a left shape learnt is the mirror image of what its right partner learnt (the shares
	# above follow each side's own fitted shape, which differ a little, and so did what they learnt: 1.4 mm at worst)
	if not any(d["keep_asymmetry"] for d in done.values()):
		has = mirror >= 0
		for k, n in enumerate(names):
			other = _pair_of(n)
			if n.endswith("Left") and other in names and weight[k] > 0:
				j = names.index(other)
				even = learnt[k].copy()
				even[has] = 0.5 * (learnt[k][has] + learnt[j][mirror[has]] * flip)
				back = learnt[j].copy()
				back[mirror[has]] = even[has] * flip
				learnt[k], learnt[j] = even, back
	new = P + learnt
	# no learnt shape may turn a triangle inside out (the same rule, and the same code, as for the fitted shapes)
	from . import exprfit as X
	tris = PS._triangles(head.data)
	for k in np.nonzero(weight > 0)[0]:
		fixed, was, _ = X.untangle(Xn, new[k], tris)
		if was:
			new[k] = fixed
			learnt[k] = fixed - P[k]
	# how well the photo is met now: the head wearing the same amounts of the learnt shapes (camera free, no bend)
	results = {}
	for name, d in done.items():
		view = d["view"]
		w_px = view["size"][0]
		keys = [n for n, on in zip(names, d["active"]) if on]
		after = worn_after(d["amounts"], keys)
		a2 = np.array([after.get(n, 0.0) for n in names])
		basis2 = _fitted_basis(session, d["mask"], np.tensordot(a2, new, axes=1))
		sv2 = _view_job(session, view)
		sv2.R, sv2.t = d["sv"].R, d["sv"].t
		r2 = (yield from _solve(basis2, sv2, zero, {"shape": False, "iters": 20}))[0]["rep"]
		miss2 = r2["views"][name]["rms"] * w_px
		region2 = _pin_miss(basis2, sv2, d["near"]) * w_px
		results[name] = (sv2, r2, miss2, region2, keys, after, a2)
	# everything is solved: only now is anything written
	# the shapes: the head, then the followers that ride on its skin
	PS._write_local(head, names, PS._to_local(head, new))
	store = PS._load_store(session) or {}
	for ob, kind in PS._objects(session)[1:]:
		key = "p:" + ob.name
		if key not in store:
			continue
		have = json.loads(str(store["names:" + ob.name]))
		own_names = [n for n in have if n in names]
		if not own_names:
			continue
		idx = [names.index(n) for n in own_names]
		own_w = PS._to_world(ob, np.stack([store[key][have.index(n)] for n in own_names]).astype(np.float64))
		fw = PS.follower_shapes(session, ob, kind, own_names, P[idx], new[idx], own_w)
		PS._write_local(ob, own_names, PS._to_local(ob, fw))
	E.HM.sync_low(session)                 # the low head carries the same shapes
	ex["learnt"] = {}
	for name, d in done.items():
		view = d["view"]
		w_px = view["size"][0]
		sv2, r2, miss2, region2, keys, after, a2 = results[name]
		view["cam"] = {"R": np.asarray(sv2.R).tolist(), "t": np.asarray(sv2.t).tolist()}
		view["expr"] = {n: round(float(x), 4) for n, x in after.items()}
		view["rms_px"] = round(float(miss2), 2)
		view["max_px"] = round(float(r2["views"][name]["max"] * w_px), 2)
		change = {n: round(float(np.linalg.norm(learnt[names.index(n)], axis=1).max() * 1000), 2) for n in keys}
		ex.setdefault("learnt", {})[name] = {
			"U": np.round(d["U"], 6).tolist(), "amounts": {n: round(x, 4) for n, x in d["amounts"].items()},
			"keys": keys, "keep_asymmetry": d["keep_asymmetry"], "miss_before_px": round(float(d["miss0"]), 2),
			"miss_after_px": round(float(miss2), 2), "region_before_px": round(float(d["region0"]), 2),
			"region_after_px": round(float(region2), 2), "region_pins": int(d["near"].sum()),
			"largest_change_mm": change, "before": d["before"]}
		rep["photos"][name] = {"miss_before_px": round(float(d["miss0"]), 2), "miss_after_px": round(float(miss2), 2),
		                       "miss_with_bend_px": round(float(d["miss_bend"]), 2),
		                       "region_before_px": round(float(d["region0"]), 2), "region_after_px": round(float(region2), 2),
		                       "miss_fitted_px": d["before"]["rms_px"], "keys": keys, "label": label(session, view),
		                       "amounts": ex["learnt"][name]["amounts"], "companions": d["companions"],
		                       "corners": _corner_miss(session, view, names, P, new, d["a"], sv2, a2)}
		for n, mm in change.items():
			rep["keys"][n] = max(rep["keys"].get(n, 0.0), mm)
		fall = 100.0 * (1 - miss2 / max(d["miss0"], 1e-9))
		rep["lines"].append(f"{label(session, view) or 'Expression'} learnt from {name}: miss {d['miss0']:.1f} px, now {miss2:.1f} px "
		                    f"({fall:.0f}% lower; where the shapes move the face {d['region0']:.1f} px, now {region2:.1f} px); "
		                    f"shapes changed: {', '.join(keys)}.")
	from . import model_settings as MS          # P1-11: the setting lives in session["settings"]
	if not MS.setting(session, "use_expressions"):
		rep["lines"].append("Allow expressions (Model) is off, so the fit took the expression photo for a neutral face: "
		                    "turn it on, fit again and learn again for a better result.")
	have_groups = {g for g, keys in GROUPS if any(k in rep["keys"] for k in keys)}
	missing = [g for g, _ in GROUPS[:4] if g not in have_groups]
	if missing:
		rep["lines"].append("No photo for: " + ", ".join(m.lower() for m in missing) + ".")
	ex["check"] = PS._check(head)
	return rep


def _pin_miss(basis, sv, which):
	"""Root-mean-square miss (in units of the picture width) of the chosen pins of a solved photo, with no bend."""
	uv, _ = S.project(basis.verts[sv.vert], np.asarray(sv.R), np.asarray(sv.t), sv.f)
	e = np.linalg.norm(uv - sv.uv, axis=1)[which]
	return float(np.sqrt((e ** 2).mean())) if len(e) else 0.0


def _corner_miss(session, view, names, P, new, amounts, sv, amounts_after=None):
	"""How far the mouth corners (MediaPipe points 61 and 291) are from their place in the photo, in pixels, with
	the shapes before and after learning at the photo's amounts, through the photo's camera. None when unbound."""
	lm = session["bind"]["lm_vert"]
	pins = {p.get("lm"): p for p in view["pins"] if p.get("lm") in (61, 291)}
	if len(pins) < 2 or lm[61] < 0 or lm[291] < 0:
		return None
	Xn = E.current_coords(session)
	a = np.asarray(amounts, float)
	R, t = np.asarray(sv.R), np.asarray(sv.t)
	out = {}
	a_after = a if amounts_after is None else np.asarray(amounts_after, float)
	for tag, shapes, worn in (("before", P, a), ("after", new, a_after)):
		X = Xn + np.tensordot(worn, shapes, axes=1)
		err = []
		for i in (61, 291):
			uv, _ = S.project(X[[lm[i]]], R, t, sv.f)
			err.append(float(np.linalg.norm(uv[0] - np.array(pins[i]["uv"])) * view["size"][0]))
		out[tag + "_px"] = round(float(np.mean(err)), 2)
	return out


def forget(session):
	"""Remove what was learnt: the shapes are again exactly what Fit expressions to this head made, and the
	expression photos get their camera and amounts back. Returns how many photos' learning was removed."""
	ex = PS.settings(session)
	learnt = ex.get("learnt") or {}
	if not learnt:
		return 0
	store = PS._load_store(session)
	head = E.head_object(session)
	if store is None or "p:" + head.name not in store:
		raise LearnError("The fitted shapes were not found beside the session. Press Fit expressions to this head again.")
	for ob, kind in PS._objects(session):
		key = "p:" + ob.name
		if key in store and store[key].shape[1] == len(ob.data.vertices):
			PS._write_local(ob, json.loads(str(store["names:" + ob.name])), store[key].astype(np.float64))
	E.HM.sync_low(session)                 # the low head carries the same shapes
	for name, rec in learnt.items():
		try:
			view = E.get_view(session, name)
		except KeyError:
			continue
		b = rec.get("before") or {}
		if b.get("cam"):
			view["cam"], view["expr"], view["rms_px"], view["max_px"] = b["cam"], b.get("expr") or {}, b.get("rms_px"), b.get("max_px")
	ex["learnt"] = {}
	ex["check"] = PS._check(head)
	return len(learnt)


# ---------------------------------------------------------------- measurements and pictures
def corner_heights(session, values):
	"""Height (z) of the left mouth corner minus the right one, in mm, on the neutral fitted face and with the given
	shape values: {"neutral_mm", "expression_mm", "moved_mm"} (moved = how much the expression itself tilts the mouth)."""
	head = E.head_object(session)
	lm = session["bind"]["lm_vert"]
	if lm[61] < 0 or lm[291] < 0:
		return None
	Xn = E.current_coords(session)
	names = [n for n in values if n in B.present(head)]
	d = PS._to_world(head, PS._local_deltas(head, names))
	X = Xn + sum(d[i] * float(values[n]) for i, n in enumerate(names))
	neutral = float(Xn[lm[291], 2] - Xn[lm[61], 2]) * 1000
	expr = float(X[lm[291], 2] - X[lm[61], 2]) * 1000
	return {"neutral_mm": round(neutral, 3), "expression_mm": round(expr, 3), "moved_mm": round(expr - neutral, 3)}


def face_box(view, margin=0.3):
	"""The square round the face in a photo, from its pins: (x0, y0, side) in pixels from the top-left corner, kept inside
	the picture (so the side may shrink)."""
	w, h = view["size"]
	uv = np.array([p["uv"] for p in view["pins"]], float)          # from the centre, in picture widths, v down
	x, y = (uv[:, 0] + 0.5) * w, uv[:, 1] * w + 0.5 * h
	side = max(x.max() - x.min(), y.max() - y.min()) * (1.0 + 2 * margin)
	side = float(min(side, w, h))
	x0 = float(np.clip(0.5 * (x.min() + x.max()) - 0.5 * side, 0, w - side))
	y0 = float(np.clip(0.5 * (y.min() + y.max()) - 0.5 * side - 0.04 * side, 0, h - side))
	return x0, y0, side


def render_pair(session, name, out_path, max_side=512):
	"""One picture for a learnt photo: the photo, the head with the shapes before learning and with them after, both at
	the photo's amounts through the photo's camera. All three show the same square round the face (face_box), so the
	faces are the same size and stand the same way: what differs is what was learnt."""
	ex = PS.settings(session)
	rec = (ex.get("learnt") or {}).get(name)
	if rec is None:
		raise LearnError(f"nothing was learnt from {name}")
	view = E.get_view(session, name)
	head = E.head_object(session)
	names = B.present(head)
	now = PS._local_deltas(head, names)
	store = PS._load_store(session)
	have = json.loads(str(store["names:" + head.name]))
	before = np.stack([store["p:" + head.name][have.index(n)] for n in names]).astype(np.float64)
	folder = os.path.join(os.path.dirname(os.path.abspath(out_path)), "_parts")
	os.makedirs(folder, exist_ok=True)
	w, h = view["size"]
	x0, y0, side = face_box(view)
	k = max_side / side                                    # the face square becomes max_side pixels
	res = (max(8, int(round(w * k))), max(8, int(round(h * k))))
	parts = [head] + [bpy.data.objects[f] for f in session["followers"] if f in bpy.data.objects]
	amounts = rec["amounts"]
	shots = []
	held = PS._hold_animation(session)
	values_before = PS.set_values(session, amounts)
	try:
		for tag, shapes, worn in (("before", before, amounts), ("after", now, worn_after(amounts, rec["keys"]))):
			PS._write_local(head, names, shapes)
			PS.set_values(session, worn)
			tmp = E._TempScene(parts, res)
			try:
				tmp.cam.sensor_fit = "HORIZONTAL"
				tmp.cam.sensor_width = 36.0
				tmp.cam.lens = view["f"] * 36.0
				tmp.cam.clip_start = 0.02
				tmp.cam_ob.matrix_world = E.camera_world(session, view["cam"]["R"], view["cam"]["t"])
				r = tmp.scene.render                      # only the face square is rendered (Blender counts y from the bottom)
				r.use_border, r.use_crop_to_border = True, True
				r.border_min_x, r.border_max_x = x0 / w, (x0 + side) / w
				r.border_min_y, r.border_max_y = 1.0 - (y0 + side) / h, 1.0 - y0 / h
				p = os.path.join(folder, f"{tag}.png")
				tmp.render(p)
				shots.append(p)
			finally:
				tmp.close()
	finally:
		PS._write_local(head, names, now)
		PS._put_back(values_before)
		PS._release_animation(held)
	size = PS._pixels(shots[0]).shape[:2]                 # (rows, columns) the renders came out at
	photo = bpy.data.images.load(view["path"])
	try:
		pw, ph = photo.size
		px = np.empty(pw * ph * 4, np.float32)
		photo.pixels.foreach_get(px)
		px = px.reshape(ph, pw, 4)[::-1]                   # top row first
		sx, sy = pw / w, ph / h                            # the file may be larger or smaller than the size the session holds
		crop = px[int(round(y0 * sy)):int(round((y0 + side) * sy)), int(round(x0 * sx)):int(round((x0 + side) * sx))]
		crop = crop.copy()
		crop[..., :3] = crop[..., :3] * crop[..., 3:4] + 0.5 * (1.0 - crop[..., 3:4])      # a cut-out photo on the renders' grey
		crop[..., 3] = 1.0
		img = bpy.data.images.new("FaceOff_tmp_photo", crop.shape[1], crop.shape[0], alpha=False)
		try:
			img.pixels.foreach_set(crop[::-1].ravel())
			img.scale(size[1], size[0])
			p = os.path.join(folder, "photo.png")
			img.filepath_raw = p
			img.file_format = "PNG"
			img.save()
		finally:
			bpy.data.images.remove(img)
	finally:
		bpy.data.images.remove(photo)
	PS.tile([[p] + shots], out_path)
	for q in [p] + shots:
		os.remove(q)
	try:
		os.rmdir(folder)
	except OSError:
		pass
	return out_path


def run_option(session, option, out_dir):
	"""`cli.py ... --expressions learn|forget`."""
	if option == "forget":
		n = forget(session)
		return {"forgotten": n, "lines": [f"what was learnt from {n} photo(s) was removed"]}
	rep = learn(session)
	out = {"learnt": {k: {x: y for x, y in v.items()} for k, v in rep["photos"].items()}, "lines": list(rep["lines"])}
	for name in rep["photos"]:
		p = render_pair(session, name, os.path.join(out_dir, f"learnt_{name}.png"))
		out["lines"].append("before and after: " + p)
	return out
