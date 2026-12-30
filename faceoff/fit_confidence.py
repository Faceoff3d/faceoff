# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Better fit, confidence (P2-03a): the fit asks the solver how firmly the photos hold each control point and keeps
the answer in the session ("confidence"), where the coloured net, the photo bars and (P2-03b) the hints read it.

It reads and never steers: asking for the numbers adds three inverses at the end of a full fit and changes no
offset, camera or miss (tests/test_fit_hooks.py holds the solver to that, tests/test_confidence.py this module).
The contract is plan/phase_02_better_fit/RESEARCH.md section 2.4 (I-1, I-2); the maths is section 7.2 and sits
in solver._confidence.

session["confidence"] = {"control": [...], "sd_mm": [...], "free": [...]}, one number per control point:
    control   0 held only by stiffness .. 1 pinned down by the photos (the symmetry rows count)
    sd_mm     a rough spread in millimetres (ranks; not a measurement)
    free      "control" again with the symmetry rows left out; where "control" is well above it, the point is held
              by symmetry (confidence.SYMMETRY_GAP)
A quick re-fit or a drag keeps what the last full fit stored: the shape moves a little, the holds stay.

P2-03b (hints) rides on this module, because fit_extras.FEATURES names no module of its own for it: after, overlay,
row_note, draw and reset pass on to fit_hints.py, which names the next pins (session["hints"]) and gives each photo
its bar. The panel part is ui_confidence.py.
"""


def _hints():
	from . import fit_hints
	return fit_hints


def before(session, pairs, basis, X0, normals, quick=False, pose_only=False, stage="shape"):
	"""Ask the solver for the confidence on a full fit's shape pass only (not the cameras pass, a quick re-fit,
	a camera-only fit, a hand-camera placement or a drag)."""
	if stage != "shape" or quick or pose_only:
		return None
	head = float((session.get("settings") or {}).get("head_stiffness", 1.0))
	# a head held stiffer is measured without that: it is not a head the photos show less of (solver._confidence)
	return {"want_confidence": True} if head == 1.0 else {"want_confidence": True, "head_stiffness": head}


def after(session, report, pairs, quick=False, pose_only=False):
	"""Take the three lists out of the report (they must not be saved twice) and keep them in the session."""
	control = report.pop("control_conf", None)
	free = report.pop("control_conf_free", None)
	sd = report.pop("control_sd_mm", None)
	if not (quick or pose_only or control is None or sd is None):
		session["confidence"] = {"control": list(control), "sd_mm": list(sd),
		                         "free": list(control if free is None else free)}
	_hints().after(session, report, pairs, quick=quick, pose_only=pose_only)       # P2-03b: hints and photo bars


def overlay(session, view, drawing):
	"""P2-03b: the hints of this photo on the check picture."""
	return _hints().overlay(session, view, drawing)


def row_note(view, text):
	"""P2-03b: '6 px' -> '6 px, held well'."""
	return _hints().row_note(view, text)


def draw(context, session, view, rect):
	"""P2-03b: the dashed hint circles over the photo in the 3D view."""
	_hints().draw(context, session, view, rect)


def reset(session):
	"""P2-03b: Start over forgets the hints and the bars."""
	_hints().reset(session)
