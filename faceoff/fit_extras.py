# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off better fit (Phase 2): the one place where the fit, the check pictures and the panel ask the phase's
features for what they add. No feature is in this file. Each feature is a module of its own, named in FEATURES,
and may offer any of the functions below; this file calls the ones that are there, in the order of FEATURES.

A feature builder adds a file. Nobody edits this one, engine.py or the solver for a feature: the contract is
plan/phase_02_better_fit/RESEARCH.md, section 2.4.

What a feature module may define (every one optional; `pairs` is engine._build_views' list of
(the session's photo, its solver.View), `basis` the head's control layout, X0 and normals the head at rest):

    before(session, pairs, basis, X0, normals, quick, pose_only, stage) -> dictionary or None
        Called before every solver run. It may set the Phase 2 attributes of the solver views (proj, n_real,
        pin_cam, base, outline, depth, cam_prior; see solver.View) and returns extra options for solver.solve
        (stiff, axis_stiff, anchor, outline_rounds, want_confidence, want_pairs, head_stiffness). stage says which
        run this is:
            "cameras"   the first pass of a full fit: cameras only, the shape as it is (the untouched head)
            "shape"     the fit itself (a full fit, a quick re-fit after a pin edit, or pose_only)
            "hand"      a camera pinned by hand only is being placed (several starts are tried, shape held)
            "drag"      a pin is being dragged: one linear answer, no outline pairing (drag.py)
    after(session, report, pairs, quick, pose_only)
        After a fit that succeeded and after the photos have their cameras and misses: write results into the
        photos, the session and the report. A feature that asked for want_pairs or want_confidence takes
        report["pairs"] or report["control_conf"] and its two companions out of the report here.
    overlay(session, view, drawing) -> drawing
        Add to a check picture's data. Keys the command line already draws: "outline" [[x, y, kind], ...],
        "outline_pull" [[x1, y1, x2, y2], ...], "hints" [{"at": [x, y], "to": [x, y], "label": text}, ...],
        all in the photo's own pixels.
    rest(session, X0, ob) -> positions
        The rest shape the fitted offsets are added to (the starting shape, P2-05). ob is None for the head
        (X0: every vertex of the head mesh) or a follower object (X0: that object's own rest positions).
        Must return X0 itself, not a copy, when it changes nothing.
    row_note(view, text) -> text          the few words beside a photo in the list ("6 px" -> "6 px, outline 4 px")
    panel(layout, context, session)       draw into the Better fit sub-panel, below the boxes of the ui_* modules
    draw(context, session, view, rect)    draw over the photo in the 3D view (the pin tool's draw handler)
    hint(session, view, yaw) -> True      a direction hint for a photo (0 front, 90 the head's right side, 180 the
                                          back, 270 its left side); True when the feature has placed the camera
    reset(session)                        Start over: forget what the feature keeps in memory for this session

A feature that raises is left out of that one call with a line in the log (once per feature and function); the
plain fit still works. With no feature module present every function here returns what it was given, and the
fit is exactly the fit from before the phase.

A stiffness multiplier is the one option two features may both give (regions and the outline's own hold on
the ears): the two are multiplied. For every other option the later feature in FEATURES wins.
"""
import importlib

FEATURES = ("fit_start", "fit_bind", "fit_regions", "fit_outline", "fit_noface", "fit_single", "fit_confidence")
STAGES = ("cameras", "shape", "hand", "drag")
# the solver.View attributes a feature may set (solver.HOOK_ARRAYS, HOOK_DICTS and n_real)
VIEW_HOOKS = ("proj", "n_real", "pin_cam", "base", "outline", "depth", "cam_prior")
# the options of solver.solve a feature may return
SOLVE_OPTIONS = ("stiff", "axis_stiff", "anchor", "outline_rounds", "want_confidence", "want_pairs", "head_stiffness")
# direction hints of the command line and the panel, as degrees round the head (engine.start_camera's yaw)
DIRECTIONS = {"front": 0.0, "right": 90.0, "back": 180.0, "left": 270.0}

_state = {"modules": None, "said": set()}


def _log(*a):
	try:
		from . import engine as E
		E.log(*a)
	except Exception:                    # noqa: BLE001 - used outside Blender (the tests): say it anyway
		print("[faceoff]", *a)


def _load(name):
	"""The feature module of this name, or None when it is not part of this Face-Off (not built yet)."""
	try:
		return importlib.import_module("." + name, __package__)
	except ModuleNotFoundError as e:
		if e.name and e.name.split(".")[-1] == name:
			return None
		raise


def modules():
	"""[(name, module)] of the features that are there, in the order of FEATURES. Found once."""
	if _state["modules"] is None:
		found = []
		for name in FEATURES:
			try:
				mod = _load(name)
			except Exception as e:       # noqa: BLE001 - a feature that cannot even be loaded must not stop the fit
				_log(f"better fit: {name} could not be loaded and is left out ({type(e).__name__}: {e})")
				mod = None
			if mod is not None:
				found.append((name, mod))
		_state["modules"] = found
	return _state["modules"]


def forget():
	"""Look for the feature modules again (the add-on was registered again; the tests)."""
	_state["modules"] = None
	_state["said"].clear()


def available(name=None):
	"""The names of the features that are there; with a name, whether that one is."""
	names = [n for n, _ in modules()]
	return names if name is None else name in names


def _each(function):
	for name, mod in modules():
		fn = getattr(mod, function, None)
		if fn is not None:
			yield name, fn


def _failed(name, function, e):
	key = (name, function)
	if key not in _state["said"]:
		_state["said"].add(key)
		_log(f"better fit: {name}.{function} failed and is left out ({type(e).__name__}: {e})")


def merge(options, more):
	"""Add one feature's solver options to those gathered so far."""
	for k, x in (more or {}).items():
		if k not in SOLVE_OPTIONS:
			raise ValueError(f"{k!r} is not an option a feature may give the solver (known: {', '.join(SOLVE_OPTIONS)})")
		if x is None:
			continue
		if k == "stiff" and options.get("stiff") is not None:
			a, b = list(options["stiff"]), list(x)
			if len(a) != len(b):
				raise ValueError("two stiffness lists of different lengths")
			options[k] = [float(p) * float(q) for p, q in zip(a, b)]
		elif k in ("want_confidence", "want_pairs"):
			options[k] = bool(options.get(k)) or bool(x)
		else:
			options[k] = x
	return options


def before(session, pairs, basis, X0, normals, quick=False, pose_only=False, stage="shape"):
	"""-> the extra options for solver.solve ({} with no feature: the call is then exactly the old one). The
	solver views in `pairs` may come back with Phase 2 attributes set."""
	options = {}
	for name, fn in _each("before"):
		kept = [{k: getattr(sv, k, None) for k in VIEW_HOOKS} for _, sv in pairs]
		try:
			merge(options, fn(session, pairs, basis, X0, normals, quick=quick, pose_only=pose_only, stage=stage))
		except Exception as e:           # noqa: BLE001 - the plain fit still works
			for (_, sv), was in zip(pairs, kept):
				for k, x in was.items():
					setattr(sv, k, x)
			_failed(name, "before", e)
	return options


LATER = ("fit_noface",)      # the features whose "after" a job may run in a step of its own (about 1.5 s of work)


def after(session, report, pairs, quick=False, pose_only=False, only=None, skip=()):
	"""Results into the photos, the session and the report. The pairs of the outline never stay in the report
	(they would be saved with the session): a feature that wants them keeps them itself. only / skip: features by
	name (engine.solve's `later`)."""
	for name, fn in _each("after"):
		if name in skip or (only is not None and name not in only):
			continue
		try:
			fn(session, report, pairs, quick=quick, pose_only=pose_only)
		except Exception as e:           # noqa: BLE001
			_failed(name, "after", e)
	if isinstance(report, dict):
		report.pop("pairs", None)
	return report


def overlay(session, view, drawing):
	for name, fn in _each("overlay"):
		try:
			drawing = fn(session, view, drawing) or drawing
		except Exception as e:           # noqa: BLE001
			_failed(name, "overlay", e)
	return drawing


def rest(session, X0, ob=None):
	"""The rest shape under the fitted offsets: X0 itself when no feature changes it."""
	for name, fn in _each("rest"):
		try:
			out = fn(session, X0, ob)
			if out is not None:
				X0 = out
		except Exception as e:           # noqa: BLE001
			_failed(name, "rest", e)
	return X0


def row_note(view, text):
	for name, fn in _each("row_note"):
		try:
			text = fn(view, text) or text
		except Exception as e:           # noqa: BLE001
			_failed(name, "row_note", e)
	return text


def panel(layout, context, session):
	for name, fn in _each("panel"):
		try:
			fn(layout, context, session)
		except Exception as e:           # noqa: BLE001
			_failed(name, "panel", e)


def draw(context, session, view, rect):
	for name, fn in _each("draw"):
		try:
			fn(context, session, view, rect)
		except Exception as e:           # noqa: BLE001 - said once, not on every redraw
			_failed(name, "draw", e)


def hint(session, view, yaw):
	"""A direction hint for a photo: stored in the photo ("yaw_hint", degrees), then offered to the features.
	-> True when one of them has placed the photo's camera from it."""
	view["yaw_hint"] = None if yaw is None else float(yaw) % 360.0
	done = False
	for name, fn in _each("hint"):
		try:
			done = bool(fn(session, view, view["yaw_hint"])) or done
		except Exception as e:           # noqa: BLE001
			_failed(name, "hint", e)
	return done


def reset(session):
	for name, fn in _each("reset"):
		try:
			fn(session)
		except Exception as e:           # noqa: BLE001
			_failed(name, "reset", e)
