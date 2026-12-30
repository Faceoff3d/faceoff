# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off single-photo mode (P2-06): one of the Better fit features (fit_extras.FEATURES).

With exactly one photo in the fit (a face found, automatic pins) and the setting "single_photo" on, the fit asks
for more than the photo can give by itself, because one photo says nothing about depth:

    focal length held     one camera cannot tell a long lens far away from a short one near: the photo's own
                          focal length (EXIF, or the 35 mm default) is kept, not estimated
    starting shape        NOT for exactly one photo since 21 December 2026 (OPTIONS["guess_one"], off): on 20 made-up
                          heads and on real photo 6 it did not help (research/exp_a/exp_c.py). Several near-frontal
                          photos still get "Guess from photos" (fit_start.guess) first, when the sliders are not
                          the user's own
    depth rows            MediaPipe's depth of each automatic pin against the nose tip (View.depth): the pins'
                          depths in the camera are held to the face finder's depth differences, scaled by GAMMA
    stiffer along the view  offsets along the camera's view axis cost AXIS_K times as much (solve(axis_stiff=)):
                          what the photo cannot see is the last thing to move

Depth from the face finder is a learnt average: it makes a profile plausible, not a likeness. The panel says so
(ui_single.py). "depth_strength" (0 to 2, 1 as it comes; 0 switches the depth rows off) is the one setting.

Near-frontal photos: several photos that are all turned no more than NEAR_TURN from straight ahead (casual pictures)
say little more about depth than one does. The finder's points never agree exactly between two photos, and over so
narrow an angle that disagreement becomes depth. Such a set gets the starting shape, the depth rows (of every photo),
the stiffer view axis (the mean of the cameras') and the binding's closer turns (fit_bind.CLOSE_TURNS). Its focal
lengths are fitted as usual. Only on a built-in head: the starting shape is what makes the mode work and any other head
has none, so such a head is fitted as a multi-photo fit (21 December 2026).

With two or more photos of which any is turned further nothing here does anything: the views, the options and so the
fit are exactly those of the multi-photo fit. A photo placed from its outline with no pin on it counts as one of
the photos only while its outline shapes the head (Outline strength above 0).
"""
import numpy as np

# MediaPipe's depth per image unit, measured on the seven-photo fit of the test photos (Desktop\assets 2..7,
# male head): regress the fitted depth differences against the nose tip, in image units, on MediaPipe's depth
# differences. 1.04 1.05 1.01 1.05 1.03 1.01 for photos 2..7 (largest spread 4 %).
GAMMA = 1.03
NOSE_TIP = 4                  # MediaPipe face point 4
ROW_WEIGHT = 0.2              # the weight of a depth row at depth_strength 1 (RESEARCH.md started from 0.3; 0.1 to 0.3
                              # all give the same result within 0.1 mm on photos 6 and 4, 0.6 and up is worse)
AXIS_K = 3.0                  # offsets along the view axis cost this much more
# parts of the single-photo mode, each of which can be left out (the tests measure what each one adds)
# "guess": the guessed starting shape. For several near-front photos it is what makes them beat the untouched head
# (tests/test_near_front.py: without it 2 faces turn inside out). For one photo it does not: on 20 made-up heads
# (research/exp_a/exp_c.py, 20 December 2026) the head was 1.954 mm from the truth with the mode off, 2.027 with the
# whole mode and 1.980 without the guess (closer for 14 of 20: small against the spread, not significant), and on real
# photo 6 against the seven-photo head 2.19 mm with it and 1.71 mm without (test_single_photo), so "guess_one" is off.
OPTIONS = {"lock_focal": True, "guess": True, "guess_one": False, "depth": True, "axis": True}
DEFAULT_OPTIONS = dict(OPTIONS)         # what the mode does unless a test or an experiment switches a part
NOTE = "Single photo: depth is estimated"
NEAR_NOTE = "Near-frontal photos: depth is estimated"
# A photo whose face the finder reads as turned no further than this counts as near the front. On made-up heads
# (14 December 2026) it read photos 22 degrees either way of front as 27 at most, three-quarter views as 28.5 at least.
NEAR_TURN = 28.0
_state = {"busy": False}


def _engine():
	from . import engine as E
	return E


def _photos(session):
	"""The photos of the fit that say something about the shape, when the setting "single_photo" is on and every one
	of them has a face found and automatic pins; else none."""
	if not session or not (session.get("settings") or {}).get("single_photo", False):
		return []
	E = _engine()
	fit = [v for v in session.get("views") or [] if E.in_fit(v) and _shapes(session, v)]
	if not all(v.get("found") and any(p.get("kind") == "auto" for p in v.get("pins") or []) for v in fit):
		return []
	return fit


def photo(session):
	"""The one photo of single-photo mode, or None when the mode is not on: the setting is on, exactly one photo is
	in the fit and a face was found on it."""
	fit = _photos(session)
	return fit[0] if len(fit) == 1 else None


def near_front(session):
	"""The two or more photos of a fit that are all near the front, or an empty list. The turn is the face finder's
	reading of each photo, so the answer does not move with the fit."""
	fit = _photos(session)
	if len(fit) < 2 or any(v.get("yaw") is None or abs(float(v["yaw"])) > NEAR_TURN for v in fit):
		return []
	# The mode rests on the guessed starting shape (OPTIONS["guess"]), which only the built-in heads have. On any other
	# head (an MPFB character, say) it would give the depth rows and the stiff view axis without it: one MPFB character, three photos
	# turned 2.6, 8.5 and 21.5 degrees, 21 December 2026: 10 faces turned inside out and the face pushed back 8 mm
	# (tests/test_near_front.py notes the same without the guess). Those heads are fitted as a multi-photo fit.
	from . import fit_start as FS
	if FS.kind_of(session) is None:
		return []
	return fit


def _shapes(session, view):
	"""Whether a photo of the fit says anything about the shape. A photo placed from its outline and holding no pin
	does only with the outline on: counted without that, it switched the mode off from the second fit on (the first
	had not placed it yet), and Fit again gave another head."""
	if view.get("pins"):
		return True
	from . import fit_noface as FN
	from . import fit_outline as FO
	return FO.strength(session) > 0 and FN._joins(view)


def active(session):
	"""Whether depth is estimated in this fit: one photo, or several that are all near the front."""
	return photo(session) is not None or bool(near_front(session))


def note(session):
	return NOTE if photo(session) is not None else NEAR_NOTE


def strength(session):
	try:
		return max(0.0, float(session["settings"].get("depth_strength", 1.0)))
	except (KeyError, TypeError, ValueError):
		return 1.0


def depth_rows(view, sv, gamma=GAMMA, fix=None):
	"""The solver's View.depth for this photo, or None: the automatic pins that carry MediaPipe's depth ("z") and are
	among the solver's pins, against the nose tip: {"row", "ref", "dz"} (the weight "w" is added by before).
	fix: (468,) from fit_bind.depth_fix, the finder's own error on this head, added to the differences."""
	key = {}
	for i, (vert, uv) in enumerate(zip(sv.vert, sv.uv)):
		key[(int(vert), float(uv[0]), float(uv[1]))] = i
	rows, zs, lms = [], [], []
	for p in view.get("pins") or []:
		if p.get("kind") != "auto" or "z" not in p or p.get("lm") is None:
			continue
		i = key.get((int(p["v"]), float(p["uv"][0]), float(p["uv"][1])))
		if i is not None:
			rows.append(i)
			zs.append(float(p["z"]))
			lms.append(int(p["lm"]))
	if NOSE_TIP not in lms:
		return None
	k = lms.index(NOSE_TIP)
	rows, zs = np.array(rows, int), np.array(zs)
	keep = np.arange(len(rows)) != k
	if keep.sum() < 8:
		return None
	dz = gamma * (zs[keep] - zs[k])
	if fix is not None:
		at = np.array(lms)
		dz = dz + fix[at[keep]] - fix[at[k]]
	return {"row": rows[keep], "ref": int(rows[k]), "dz": dz}


def _add_depth(session, view, sv):
	"""The depth rows of one photo onto its solver view, when the depth strength asks for them."""
	k = strength(session)
	if not OPTIONS["depth"] or k <= 0:
		return
	from . import fit_bind as FB
	d = depth_rows(view, sv, fix=FB.depth_fix(session, view))
	if d is not None:
		d["w"] = np.full(len(d["row"]), ROW_WEIGHT * k)
		sv.depth = d


def before(session, pairs, basis, X0, normals, quick=False, pose_only=False, stage="shape"):
	if _state["busy"]:
		return None
	one = photo(session)
	near = [one] if one is not None else near_front(session)
	mine = [(v, sv) for v, sv in pairs if any(v is x for x in near)]
	if not mine:
		return None
	if one is not None and OPTIONS["lock_focal"]:
		sv = mine[0][1]
		sv.lock_focal = True
		sv.f = sv.f0
	guess = OPTIONS["guess"] and (one is None or OPTIONS["guess_one"])
	if stage == "cameras" and guess and _will_guess(session):
		# the first fit places its cameras on the plain head (nothing is guessed yet): every later one does the same, or
		# the pins it leaves out as turned away differ and Fit again gives another head (1.4 mm on photo 6)
		for view, sv in mine:
			sv.base = _without_start(session, view, sv)
	if stage not in ("shape", "drag"):
		return None
	if stage == "shape" and not quick and not pose_only and guess:
		_guess_first(session, mine, basis, X0, normals, lock=one is not None and OPTIONS["lock_focal"])
	for view, sv in mine:
		_add_depth(session, view, sv)
	axes =[np.asarray(sv.R, float)[2].copy() for _, sv in mine if sv.R is not None]
	if not OPTIONS["axis"] or not axes:
		return None
	d = axes[0] if len(axes) == 1 else np.sum(axes, axis=0) / np.linalg.norm(np.sum(axes, axis=0))
	return {"axis_stiff": {"d": d, "k": AXIS_K}}


def _without_start(session, view, sv):
	"""sv.base without the starting shape: what the binding by turn (fit_bind) puts there stays. Dropped with it, the
	one-photo fit asked the face points' own vertices to meet the photo again and left the mouth and nose further off
	than with the mode off."""
	from . import fit_bind as FB
	return FB.pin_offsets(session, view, sv)


def _will_guess(session):
	"""Whether a full fit sets the sliders itself: a built-in head whose starting shape the user has not chosen."""
	from . import fit_start as FS
	start = session.get("start") or {}
	if start.get("own") or (FS.values(session) and not start.get("guessed")):
		return False
	return FS.kind_of(session) is not None


def _guess_first(session, mine, basis, X0, normals, lock):
	"""Guess from photos before a full fit, unless the sliders hold the user's own values (a guess made earlier is
	made again: the same photos and pins give the same guess). Built-in heads only. mine: the (photo, solver view)
	pairs the guess is for; lock: their focal length is held."""
	from . import fit_start as FS
	if not _will_guess(session):
		return
	_state["busy"] = True
	try:
		FS.guess(session)
	except RuntimeError:
		return                           # not enough to guess from: the plain head is the start
	finally:
		_state["busy"] = False
	# the guess placed the cameras again and moved the starting shape: these views take both
	for view, sv in mine:
		cam = view.get("cam")
		if cam:
			sv.R, sv.t = np.asarray(cam["R"], float), np.asarray(cam["t"], float)
			sv.f = sv.f0 if lock else float(view["f"])
		sv.base = _without_start(session, view, sv)
	FS.before(session, mine, basis, X0, normals, stage="shape")


def row_note(view, text):
	"""The words beside the photo: "6 px, single photo: depth is estimated"."""
	try:
		from . import ui
		s = ui.session()
	except Exception:                    # noqa: BLE001 - no panel (the command line)
		return text
	one = photo(s) if s else None
	if one is not None and one.get("name") == view.get("name"):
		return f"{text}, {NOTE[0].lower() + NOTE[1:]}"
	return text
