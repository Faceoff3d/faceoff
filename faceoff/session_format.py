# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off session format: its version number, the steps that bring an older session forward, and a check
that a session is well formed. Plain Python (no Blender, no numpy), so the engine, the command line and the
tests all use the same code.

    CURRENT                 the format this Face-Off writes
    migrate(session)        -> (session, notes): the session brought up to CURRENT, and what to tell the user
    validate(session)       -> list of problems, in plain words (empty when the session is sound)
    check(session)          raises SessionError when validate finds anything
    load_file(path)         read a session.json, migrate it and check it
    dumps(session)          the session as JSON text over many short lines (what is saved)

Versions:
    1   the first format (FaceFit, and Face-Off 0.3.0). Nothing read the number.
    2   Face-Off names; every settings key present (turned_from and turned_auto_weight were optional);
        "needs_refit" added; the MediaPipe model is stored as "" when it is Face-Off's own.
    3   the setting "controls_visible_only" (true or false). True: control points sit only on vertices that
        can be seen from outside the head. A session that already has a fitted shape gets false, because
        its saved offsets "U" belong to the older layout; "Start over" turns it on.
    4   the head model and several heads per file (P1-01 to P1-04): "id" and "name" (which head this
        session belongs to), "model" (expressions on or off, eyelid and neck locks; gone again in 5),
        "head_resolution", "parts" (which model parts are switched off) and "scale" (the head's absolute size);
        each photo has "rotation", "exposure" and "gamma" (P1-05). An older session gets the values that keep
        it behaving as before: its own head's name as id, expressions as the photo flags decide, mid
        resolution, every part on, scale 1.
    5   model settings (P1-11) and hand edits (P1-09), in one place. Settings: "use_expressions" (true or
        false), "expression_rigidity", "lock_eyelids", "eyelid_rigidity", "lock_neck", "neck_rigidity",
        "hand_edit_weight". "hand_edits": {control point number: [x, y, z] offset} set with the Grab tool.
        "expression_view": whose expression the head shows ("" nothing chosen, NEUTRAL, or a photo's name).
        A photo may carry "neck": its fitted neck turn, three small angles. Version 4's "model" is moved
        into these settings and removed. An older session allows expressions when it did before and one of
        its photos used one, so its fit means the same.
    6   personal expressions (P4-01, P4-02): "expressions" holds whether the head's ARKit shapes have been rebuilt
        for the fitted face ("personal", with "fitted_for" and "check" to notice when the fit or the keys changed
        since), "keep_fitted" (rebuild them after every Fit), the last "report", "learnt" (what was learnt from
        expression photos, per photo) and "learn_cap_mm". Each photo gains "keep_asymmetry" (false; a photo without it counts as false). An older
        session gets: shapes as they are (not personal), keep_fitted on, nothing learnt, cap 6 mm.
    7   one home for the texture options (phase 3 joined with P1-12): "texture_settings" gains "quality" (the
        clean-up: "raw", "clean" or a dictionary of texture_quality.py's settings) and its "uv_layout" may be
        own, spherical, butterfly or maxface. "texture_settings" may still be missing: the session is then baked
        the classic way, as before. Each photo gains "mask_override" ("" or the path of a painted skin mask; a photo without it has none).
        The settings "texture_quality" and "texture_uv_layout", which the texture branch kept among the fit
        settings, move into "texture_settings". An older session's texture comes out as it did: texture
        settings without "quality" get "raw".
    8   eyes (Phase 9): "eyes", one block for the whole phase: "model" ("legacy": the head still has its older
        eye mesh, or none; "ball": Face-Off eyeballs), "level" (game or high), "radius_mm", "depth_mm", "seat"
        (where the eyeballs were seated; written by every fit), "colour", "look" and "details". A photo may
        carry "iris": MediaPipe's ten iris points, which the eye colour is read from. An older session gets
        the block with "legacy" and the defaults; nothing about the fit changes.
    9   what the judges of phase 1 and phase 4 found (2 December 2026). "texture_settings" is in every session,
        so the panel and the bake can no longer disagree: a new one starts with texture_settings.NEW, and an
        older one that had none gets the classic values it was baked with all along ("quality" raw; no size,
        so it is still baked at the size of the head's own texture until the size is set). A photo is a source
        for the texture unless "use_in_texture" is false: a photo marked as an expression used to be left out
        by default and now is not. A photo may carry "cam_start" (a camera to look and pin through while it has
        no fitted one: the back of the head, a photo after Reset view; never used as a fitted camera) and
        "faces" (how many faces it holds when more than one). "expression_marked" lists the photos that Allow
        expressions marked, so that switching it off unmarks exactly those. "expressions"."fitted_for" may be
        "original:<fit>": the user put the original shapes back for that fit. Nothing about a fitted shape
        changes.
    10  Better fit (Phase 2), one step for the whole phase (P2-00; plan/phase_02_better_fit/RESEARCH.md section 3).
        Settings: "outline_strength" (0 to 3; 0 = the photos' outlines do not pull) and "hair_mm" (P2-01), nine
        region multipliers "region_jaw" ... "region_neck" (0.25 to 10, 1 = as everywhere) and "region_paint"
        (true or false: a painted vertex group also counts) (P2-04), "depth_strength" (0 to 2) and "single_photo"
        (true or false: one-photo mode allowed) (P2-06). The session gains "start" (the starting shape:
        {"values": {target: number}, "guessed": false}, P2-05), "confidence" (None, or {"control": [...],
        "sd_mm": [...]} from the last full fit, P2-03) and "hints" (a list, P2-03). A photo gains "outline" (None
        or what segment.py found for it), "outline_px", "skull_out_px" (P2-01), "cam_source" ("pins", "outline"
        or "hint"), "cam_score", "needs_hint" and "yaw_hint" (P2-02); these seven may be missing and then count
        as None, None, None, "pins", None, false, None. An automatic pin may carry "z": MediaPipe's depth of
        that point in image units (P2-06; pins made before have none until the photo is aligned again). An older
        session gets every value that keeps its fit exactly as it was: outline strength 0, every region 1, no
        painted group, an empty start, one-photo mode off. The control layout and the stored shape are unchanged.
    11  Point binding by turn (fit_bind.py). "bind" may carry "turns": for a few head
        turns, {"yaw": degrees, "lm": [face point numbers], "off": [[x, y, z]]} - where each face point was seen
        on the surface from that turn, from the point's own vertex, metres ("turn": the camera's own turn, when kept). A binding without it (every older
        session) is used exactly as before. A turn may also hold "xy" (where the point fell in that render, in picture
        widths) and "db" (what the finder's depth says beyond the truth there), both as long as "lm"; one-photo mode
        reads them. A photo placed from its outline may carry "cam_checked": true when the skin's markings, from
        two starts, agreed on its camera; it then shapes the head whatever its "cam_score". Setting "head_stiffness": what the
        Stiffness is multiplied by for this head (4 for a new session on a built-in head, else 1). An older session
        gets 1: its fit stays as it was.

RULE: every change to what a session holds or means adds one step here (MIGRATIONS[n] takes version n to
n + 1), raises CURRENT, and adds a saved example tests/sessions/v<n>_*.json that tests/test_session_format.py
loads. A step that changes the control layout must set session["needs_refit"] = True and say so in its note.
"""
import copy
import json
import os

try:
	from . import texture_settings as TS
except ImportError:        # used as a plain module beside it (the command line, the tests)
	import texture_settings as TS

CURRENT = 11

EXPRESSION_DEFAULTS = {"keep_fitted": True, "personal": False, "fitted_for": "", "check": 0.0, "report": None,
                       "learnt": {}, "learn_cap_mm": 6.0}

RESOLUTIONS = ("low", "mid", "high")
# Version 4 only: its "model" dictionary. Version 5 keeps these values in the settings (and "expression_view"
# beside them), so nothing but the two steps below reads these names.
MODEL_KEYS = ("use_expressions", "expression_rigidity", "lock_eyelids", "eyelid_rigidity", "lock_neck",
              "neck_rigidity", "expression_view")
# what a session made before version 4 did: the photos' own flags decide whether a photo has an expression
LEGACY_MODEL = {"use_expressions": True, "expression_rigidity": 2.0, "lock_eyelids": False, "eyelid_rigidity": 2.0,
                "lock_neck": False, "neck_rigidity": 2.0, "expression_view": ""}

DEFAULT_SETTINGS = {"rigidity": 1.0, "symmetry": 1.0, "auto_weight": 1.0, "manual_weight": 25.0, "n_controls": 260,
                    "expression_penalty": 1.0, "default_focal_35mm": 35.0, "turned_from": 30.0,
                    "turned_auto_weight": 1.0, "controls_visible_only": True,
                    "use_expressions": False, "expression_rigidity": 2.0, "lock_eyelids": False,
                    "eyelid_rigidity": 2.0, "lock_neck": False, "neck_rigidity": 2.0, "hand_edit_weight": 20.0,
                    "head_stiffness": 1.0}
# A new session on one of the built-in heads is held stiffer: "head_stiffness" multiplies the panel's Stiffness in the
# fit, so Stiffness 1 stays what a user calls normal. Measured 14 December 2026 on five made-up people of known shape
# (tools/universal_faces.py): at 1 the fit followed the noise of the face points (one face ended further from the truth
# than the untouched head, another folded); at 4 all five ended closer, with nothing folded. A head of the user's own
# has no such measurement and keeps 1. A hand pin counts four times as much with it, so that it is still reached as
# before: what the user marks by hand is not noise.
DEFAULT_HEAD_SETTINGS = {"head_stiffness": 4.0, "manual_weight": 100.0}
# ---- format 10, Better fit (Phase 2). The head's regions, in the order regions.py and the panel use.
REGIONS = ("jaw", "cheeks", "mouth", "nose", "eyes", "forehead", "ears", "skull", "neck")
# a new session's values. "outline_strength" stays 0 until P2-01 has tuned the pull (then 1 for a new session)
P2_SETTINGS = {"outline_strength": 0.0, "hair_mm": 8.0, **{"region_" + r: 1.0 for r in REGIONS}, "region_paint": False,
               "depth_strength": 1.0, "single_photo": True}
# what an older session gets where that differs from a new one: its fit stays exactly as it was
P2_MIGRATED = {"outline_strength": 0.0, "single_photo": False}
# (least, most) of each Phase 2 number; validate and the command line's --set hold a value to them
P2_RANGES = {"outline_strength": (0.0, 3.0), "hair_mm": (0.0, 60.0), **{"region_" + r: (0.25, 10.0) for r in REGIONS},
             "depth_strength": (0.0, 2.0)}
DEFAULT_SETTINGS.update(P2_SETTINGS)
BOOL_SETTINGS = ("controls_visible_only", "use_expressions", "lock_eyelids", "lock_neck",
                 "region_paint", "single_photo")                                         # the others are numbers
NEUTRAL = "<neutral>"                             # "expression_view": show no expression (no photo can have this name)
# what a new session holds besides engine.new_session's own ("start", "confidence", "hints": format 10)
NEW_FIELDS = {"hand_edits": {}, "expression_view": "", "start": {"values": {}, "guessed": False}, "confidence": None,
              "hints": []}
# format 10: what a photo holds for Phase 2 (new_view_fields() gives a fresh copy). A photo without one of
# them counts as having this value.
VIEW_FIELDS = {"outline": None, "outline_px": None, "skull_out_px": None, "cam_source": "pins", "cam_score": None,
               "needs_hint": False, "yaw_hint": None}
CAM_SOURCES = ("pins", "outline", "hint")
HINT_KEYS = ("region", "photo", "v", "at", "to", "miss_px", "score")
REFIT_NOTE = "This session was made with an older version; press Fit again to update it"
LAYOUT_NOTE = ("This session keeps the older control points, some of which may sit on hidden parts of the mesh "
               "(inside the mouth) and fold the face. Press Start over to move them to the visible surface; "
               "pins are kept")
EXPRESSIONS_NOTE = ("Expressions are allowed in this session, because one of its photos uses one "
                    "(Model settings, Allow expressions)")
PIN_KINDS = ("auto", "manual")
# Phase 9: the eyes of a head. eyes.py reads and writes it; "legacy" means no Face-Off eyeballs yet.
EYES_DEFAULT = {"model": "legacy", "level": "game", "radius_mm": 12.0, "depth_mm": 0.0, "seat": None,
                "colour": {"preset": "brown", "same_both": True, "source": "preset", "photo": "", "L": {}, "R": {}},
                "look": {"mode": "arkit", "yaw": 0.0, "pitch": 0.0, "lids_follow": True},
                "details": {"lashes": True, "lash_style": "eyelashes01", "lash_length": 1.0, "lash_density": 1.0,
                            "tear_line": False, "caruncle": True, "shadow": 0.6, "lining": True}}
EYE_MODELS = ("legacy", "ball")
EYE_LEVELS = ("game", "high")
LOOK_MODES = ("straight", "camera", "target", "arkit")


class SessionError(ValueError):
	"""A session that cannot be used, with the reason in plain words."""


# ---------------------------------------------------------------- migration steps
def _v1_to_v2(s, notes):
	"""FaceFit / Face-Off 0.3.0 -> 2. The control layout is unchanged, so no re-fit is needed."""
	settings = dict(DEFAULT_SETTINGS)
	settings.update(s.get("settings") or {})
	s["settings"] = settings
	s.setdefault("followers", [])
	s.setdefault("out_dir", "")
	s.setdefault("bind", None)
	s.setdefault("views", [])
	s.setdefault("U", None)
	s.setdefault("report", None)
	s["needs_refit"] = False
	# Old sessions name whichever copy of MediaPipe's model was used; "" now means the one inside Face-Off.
	model = s.get("mediapipe_model") or ""
	if os.path.basename(model.replace("\\", "/")) == "face_landmarker.task":
		model = ""
	s["mediapipe_model"] = model
	old_name = any("facefit" in os.path.basename(str(s.get(k) or "").replace("\\", "/")).lower()
	               for k in ("blend", "texture"))
	if old_name:
		notes.append("Made under the old name FaceFit: the shape key, the cameras' collection and the session "
		             "text now carry their Face-Off names")


def _v2_to_v3(s, notes):
	"""2 -> 3: control points only on the visible surface (P0-08). The new layout is a different set of control
	points, so offsets saved under the old one would mean another shape. A session with a fitted shape
	therefore keeps the old layout (and its shape, exactly) until the user presses Start over; a session
	with no shape yet takes the new layout at once. Nothing is re-fitted behind the user's back."""
	settings = dict(s.get("settings") or {})
	fitted = s.get("U") is not None
	settings["controls_visible_only"] = not fitted
	s["settings"] = settings
	if fitted:
		notes.append(LAYOUT_NOTE)


def _v3_to_v4(s, notes):
	"""3 -> 4: the head model and several heads per file (P1-01 to P1-04, P1-11). Nothing about the fit changes:
	the head keeps its name as id, expressions work as the photo flags say, mid resolution, every part on."""
	head = s.get("head") if isinstance(s.get("head"), str) and s.get("head") else "Head"
	s.setdefault("id", head)
	s.setdefault("name", head)
	model = dict(LEGACY_MODEL)
	model.update(s.get("model") or {})
	s["model"] = model
	s.setdefault("head_resolution", "mid")
	s.setdefault("parts", {})
	s.setdefault("scale", 1.0)
	for v in s.get("views") or []:          # P1-05: per-photo turn and display tone (display only)
		if isinstance(v, dict):
			v.setdefault("rotation", 0)
			v.setdefault("exposure", 0.0)
			v.setdefault("gamma", 1.0)


def _v4_to_v5(s, notes):
	"""4 -> 5: model settings (P1-11) and hand edits (P1-09). The expression and lock values that version 4 kept
	in "model" move into the settings, which is where the fit reads them, and "model" goes. Nothing about the
	fitted shape changes: the stiffnesses keep their values, and expressions are allowed exactly when they
	were (the session said so, or it is older than that switch) and a photo of the session used one.
	Version 4's "Lock neck" did nothing; from here it does what it says.
	(A version 4 session written by the pin branch before the two lines of work were joined has no "model"
	and these settings already: it keeps them.)"""
	settings = dict(s.get("settings") or {})
	model = s.pop("model", None)
	if isinstance(model, dict):
		m = dict(LEGACY_MODEL)
		m.update(model)
		used = any(isinstance(v, dict) and v.get("use_expression") for v in s.get("views") or [])
		settings["use_expressions"] = bool(m["use_expressions"]) and used
		for k in ("expression_rigidity", "lock_eyelids", "eyelid_rigidity", "lock_neck", "neck_rigidity"):
			settings[k] = m[k]
		if isinstance(m.get("expression_view"), str) and m["expression_view"]:
			s["expression_view"] = m["expression_view"]
	for k, v in DEFAULT_SETTINGS.items():
		settings.setdefault(k, v)
	if settings["use_expressions"]:
		notes.append(EXPRESSIONS_NOTE)
	s["settings"] = settings
	s.setdefault("hand_edits", {})
	s.setdefault("expression_view", "")
	head = s.get("head") if isinstance(s.get("head"), str) and s.get("head") else "Head"
	for k, v in (("id", head), ("name", head), ("head_resolution", "mid"), ("parts", {}), ("scale", 1.0)):
		s.setdefault(k, v)
	for v in s.get("views") or []:
		if isinstance(v, dict):
			v.setdefault("rotation", 0)
			v.setdefault("exposure", 0.0)
			v.setdefault("gamma", 1.0)


def new_expressions():
	"""session["expressions"] for a new session."""
	return copy.deepcopy(EXPRESSION_DEFAULTS)


def _v5_to_v6(s, notes):
	"""5 -> 6: personal expressions (P4-01, P4-02). Nothing about the fit or the shape keys changes: the shapes
	count as the originals until "Fit expressions to this head" is pressed."""
	ex = new_expressions()
	if isinstance(s.get("expressions"), dict):
		ex.update(s["expressions"])
	s["expressions"] = ex
	for v in s.get("views") or []:
		if isinstance(v, dict):
			v.setdefault("keep_asymmetry", False)


def _v6_to_v7(s, notes):
	"""6 -> 7: one home for the texture options. Nothing about the fit changes, and the texture a session makes
	stays the same: texture settings that say nothing about the clean-up get "raw" (the plain projection, which is
	all version 6 had), and a session with no texture settings keeps none (the classic bake). Only a session
	written by the texture branch before it was joined carries "texture_quality" and "texture_uv_layout" among
	its fit settings; they move into "texture_settings", on top of the classic values."""
	settings = dict(s.get("settings") or {})
	quality = settings.pop("texture_quality", None)
	layout = settings.pop("texture_uv_layout", None)
	s["settings"] = settings
	ts = s.get("texture_settings")
	if isinstance(ts, dict) and ts:
		ts = dict(ts)
		ts.setdefault("quality", "raw")
	elif quality is not None or layout not in (None, "", "own"):
		# the texture branch made the clean texture unless told otherwise
		try:
			q = TS.TQ.resolve(quality)
		except (ValueError, TypeError, AttributeError, KeyError):
			quality, q = None, TS.TQ.resolve(None)
		ts = dict(TS.CLASSIC if TS.TQ.is_raw(q) else TS.CLEAN)
		if q["fill_mode"] not in ("nearby", "mirror"):
			ts["autofill"] = False
		quality = quality if quality is not None else "clean"
	else:
		ts = None
	if ts is not None:
		if quality is not None:
			ts["quality"] = quality
		if layout:
			ts["uv_layout"] = layout
		s["texture_settings"] = ts
	else:
		s.pop("texture_settings", None)
	for v in s.get("views") or []:
		if isinstance(v, dict):
			v.setdefault("mask_override", "")


def _v7_to_v8(s, notes):
	"""7 -> 8: the eyes block (Phase 9). An older session's head still has its older eyes (or none), so the block
	says "legacy" and holds the defaults; the fit, the control layout and the stored shape are untouched. The
	eyes themselves are replaced inside Blender (eyes.convert_old_eyes): by the next fit on a default head, by
	the Convert eyes button on any other."""
	if not isinstance(s.get("eyes"), dict):
		s["eyes"] = copy.deepcopy(EYES_DEFAULT)


def _v8_to_v9(s, notes):
	"""8 -> 9: the texture settings are always in the session. One that has none was always baked the classic way
	(and its panel showed the classic values after a reopen): it is given exactly those, without a size, so it
	shows and bakes what it did (texture_settings.get fills the size for the panel; the bake keeps the size of
	the head's own texture until one is set). The fit, the pins and the cameras are untouched. From 9 a photo
	marked as an expression is used for the texture unless it is switched out; a session that relied on the old
	default says so in a note."""
	if not isinstance(s.get("texture_settings"), dict) or not s.get("texture_settings"):
		s["texture_settings"] = TS.for_older_session()
	left_out = [v.get("name") for v in s.get("views") or []
	            if isinstance(v, dict) and v.get("use_expression") and "use_in_texture" not in v and v.get("cam")]
	if left_out:
		notes.append("Photos marked as expressions are now used for the texture as well (" + ", ".join(map(str, left_out))
		             + "). Switch one out with its texture button if it should stay out")


def new_view_fields():
	"""A photo's Phase 2 fields at their starting values (format 10)."""
	return copy.deepcopy(VIEW_FIELDS)


def _v9_to_v10(s, notes):
	"""9 -> 10: Better fit (Phase 2), every field of the phase in one step. Each value is the one that keeps the
	session's fit exactly as it was: the outlines do not pull, every region is as stiff as the rest, nothing is
	painted, the starting shape is the plain head, and one photo alone is fitted as before. The control layout and
	the stored shape are untouched, so no re-fit is asked for."""
	settings = dict(s.get("settings") or {})
	for k, v in P2_SETTINGS.items():
		settings.setdefault(k, v)
	settings.update(P2_MIGRATED)          # also where the first step filled in a new session's values
	s["settings"] = settings
	for k in ("start", "confidence", "hints"):
		if k not in s:
			s[k] = copy.deepcopy(NEW_FIELDS[k])
	for v in s.get("views") or []:
		if isinstance(v, dict):
			for k, x in VIEW_FIELDS.items():
				v.setdefault(k, copy.deepcopy(x))


def _v10_to_v11(s, notes):
	"""10 -> 11: a binding may now carry "turns". An older session has none, and
	a binding without turns is used as it always was. It gets "head_stiffness" 1, so no re-fit is asked for."""
	settings = dict(s.get("settings") or {})
	settings["head_stiffness"] = 1.0         # not setdefault: the first step's new-session values must not change a fit
	s["settings"] = settings


MIGRATIONS = {1: _v1_to_v2, 2: _v2_to_v3, 3: _v3_to_v4, 4: _v4_to_v5, 5: _v5_to_v6, 6: _v6_to_v7, 7: _v7_to_v8,
              8: _v8_to_v9, 9: _v9_to_v10, 10: _v10_to_v11}


def migrate(session):
	"""Bring a session up to CURRENT. Returns (session, notes); the session passed in is not changed.
	A session already at CURRENT comes back equal, with no notes."""
	if not isinstance(session, dict):
		raise SessionError("the session is not a dictionary")
	s = copy.deepcopy(session)
	version = s.get("version", 1)
	if not isinstance(version, int) or isinstance(version, bool) or version < 1:
		raise SessionError(f"the session has a format version that makes no sense: {version!r}")
	if version > CURRENT:
		raise SessionError(f"the session was made by a newer Face-Off (format {version}; this one reads up to "
		                   f"{CURRENT}). Update Face-Off to open it")
	notes = []
	while version < CURRENT:
		try:
			MIGRATIONS[version](s, notes)
		except SessionError:
			raise
		except (TypeError, ValueError, AttributeError, KeyError, IndexError) as e:
			# a damaged older session (settings that are a list, a model path that is a number): say so in words. The
			# command line and the panel catch SessionError; anything else reached the user as a Python error.
			raise SessionError(f"the session is damaged and cannot be brought from format {version} to {version + 1} "
			                   f"({type(e).__name__}: {e})") from None
		version += 1
		s["version"] = version
	if s.get("needs_refit") and REFIT_NOTE not in notes and version != session.get("version", 1):
		notes.append(REFIT_NOTE)
	return s, notes


# ---------------------------------------------------------------- validation
def _number(x):
	return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float("inf")


def _vector(x, n):
	return isinstance(x, list) and len(x) == n and all(_number(c) for c in x)


def _view_problems(i, v, n_verts):
	if not isinstance(v, dict):
		return [f"photo {i + 1} is not a dictionary"]
	name = v.get("name")
	who = f"photo {i + 1} ({name!r})" if isinstance(name, str) and name else f"photo {i + 1}"
	out = []
	if not (isinstance(name, str) and name):
		out.append(f"{who} has no name")
	if not isinstance(v.get("path"), str) or not v.get("path"):
		out.append(f"{who} has no picture path")
	size = v.get("size")
	if not (_vector(size, 2) and size[0] > 0 and size[1] > 0):
		out.append(f"{who} has no picture size (\"size\" must be [width, height])")
	if not (_number(v.get("f")) and v["f"] > 0):
		out.append(f"{who} has no focal length (\"f\")")
	if not isinstance(v.get("enabled"), bool):
		out.append(f"{who} does not say whether it is switched on (\"enabled\")")
	if v.get("kind") not in (None, "photo", "generated"):
		out.append(f"{who} has an unknown kind {v.get('kind')!r} (known: photo, generated)")
	for k in ("weight", "outline_weight", "weight_base"):
		if k in v and not (_number(v[k]) and 0 <= v[k] <= 1):
			out.append(f"{who}: {k!r} must be a number from 0 to 1")
	cam = v.get("cam")
	if cam is not None:
		ok = isinstance(cam, dict) and isinstance(cam.get("R"), list) and len(cam["R"]) == 3 \
			and all(_vector(r, 3) for r in cam["R"]) and _vector(cam.get("t"), 3)
		if not ok:
			out.append(f"{who} has a broken camera (\"cam\" needs R, 3 by 3, and t, 3 numbers)")
	start = v.get("cam_start")
	if start is not None:
		ok = isinstance(start, dict) and isinstance(start.get("R"), list) and len(start["R"]) == 3 \
			and all(_vector(r, 3) for r in start["R"]) and _vector(start.get("t"), 3)
		if not ok:
			out.append(f"{who} has a broken starting camera (\"cam_start\" needs R, 3 by 3, and t, 3 numbers)")
	if "faces" in v and not (isinstance(v["faces"], int) and not isinstance(v["faces"], bool) and v["faces"] >= 1):
		out.append(f"{who}: \"faces\" must be a whole number of faces")
	if "use_in_texture" in v and not isinstance(v["use_in_texture"], bool):
		out.append(f"{who}: \"use_in_texture\" must be true or false")
	if not isinstance(v.get("mask_override", ""), str):
		out.append(f"{who}: \"mask_override\" must be the path of a painted skin mask, or \"\"")
	if v.get("neck") is not None and not _vector(v["neck"], 3):
		out.append(f"{who} has a broken neck turn (\"neck\" must be 3 numbers)")
	iris = v.get("iris")
	if iris is not None and not (isinstance(iris, list) and len(iris) == 10 and all(_vector(p, 2) for p in iris)):
		out.append(f"{who} has broken iris points (\"iris\" must be 10 picture positions)")
	# format 10 (Phase 2); each may be missing
	if v.get("outline") is not None and not isinstance(v["outline"], dict):
		out.append(f"{who}: \"outline\" must be a dictionary, or null")
	for k in ("outline_px", "skull_out_px", "yaw_hint"):
		if v.get(k) is not None and not _number(v[k]):
			out.append(f"{who}: {k!r} must be a number, or null")
	if v.get("cam_source", "pins") not in CAM_SOURCES:
		out.append(f"{who}: \"cam_source\" must be one of {', '.join(CAM_SOURCES)}")
	if v.get("cam_score") is not None and not (_number(v["cam_score"]) and 0 <= v["cam_score"] <= 1):
		out.append(f"{who}: \"cam_score\" must be a number from 0 to 1, or null")
	if not isinstance(v.get("needs_hint", False), bool):
		out.append(f"{who}: \"needs_hint\" must be true or false")
	pins = v.get("pins")
	if not isinstance(pins, list):
		out.append(f"{who} has no pin list")
		return out
	for j, p in enumerate(pins):
		why = None
		if not isinstance(p, dict):
			why = "is not a dictionary"
		elif not (isinstance(p.get("v"), int) and not isinstance(p.get("v"), bool) and p["v"] >= 0):
			why = "has no mesh vertex (\"v\")"
		elif n_verts and p["v"] >= n_verts:
			why = f"points at vertex {p['v']}, but the head has {n_verts}"
		elif not _vector(p.get("uv"), 2):
			why = "has no picture position (\"uv\")"
		elif p.get("kind") not in PIN_KINDS:
			why = f"has an unknown kind {p.get('kind')!r} (known: {', '.join(PIN_KINDS)})"
		elif "z" in p and not _number(p["z"]):
			why = "has a depth (\"z\") that is not a number"
		if why:
			out.append(f"{who}: pin {j + 1} {why}")
			break                                   # one message per photo is enough to find the trouble
	return out


def _eyes_problems(e):
	"""Problems with session["eyes"], each a plain sentence."""
	if not isinstance(e, dict):
		return ["the session has no eyes block (\"eyes\")"]
	out = []
	if e.get("model") not in EYE_MODELS:
		out.append("eyes: \"model\" must be legacy or ball")
	if e.get("level") not in EYE_LEVELS:
		out.append("eyes: \"level\" must be game or high")
	if not (_number(e.get("radius_mm")) and 11.0 <= e["radius_mm"] <= 13.0):
		out.append("eyes: \"radius_mm\" must be a number from 11 to 13")
	if not (_number(e.get("depth_mm")) and -3.0 <= e["depth_mm"] <= 3.0):
		out.append("eyes: \"depth_mm\" must be a number from -3 to 3")
	seat = e.get("seat")
	if seat is not None and not (isinstance(seat, dict) and all(
			isinstance(seat.get(k), dict) and _vector(seat[k].get("centre"), 3) for k in ("L", "R"))):
		out.append("eyes: the seat is broken (\"seat\" needs a centre for L and for R, or null)")
	c = e.get("colour")
	if not (isinstance(c, dict) and isinstance(c.get("preset"), str) and isinstance(c.get("same_both"), bool)
	        and isinstance(c.get("source"), str) and isinstance(c.get("photo"), str)
	        and isinstance(c.get("L"), dict) and isinstance(c.get("R"), dict)):
		out.append("eyes: the colour is broken (\"colour\" needs preset, same_both, source, photo, L and R)")
	look = e.get("look")
	if not (isinstance(look, dict) and look.get("mode") in LOOK_MODES and _number(look.get("yaw"))
	        and _number(look.get("pitch")) and isinstance(look.get("lids_follow"), bool)):
		out.append("eyes: the look is broken (\"look\" needs mode, yaw, pitch and lids_follow)")
	d = e.get("details")
	ok = isinstance(d, dict) and isinstance(d.get("lash_style"), str) 		and all(isinstance(d.get(k), bool) for k in ("lashes", "tear_line", "caruncle", "lining")) 		and all(_number(d.get(k)) and 0 <= d[k] <= 4 for k in ("lash_length", "lash_density", "shadow"))
	if not ok:
		out.append("eyes: the details are broken (\"details\" needs lashes, lash_style, lash_length, lash_density, "
		           "tear_line, caruncle, shadow and lining)")
	return out


# P7 hair: session["hair"] is optional (absent = no hair); no format version bump
HAIR_SLOTS = ("scalp", "beard", "moustache", "brows")


def hair_problems(block):
	"""Problems with session["hair"] (a plain dictionary, slot -> record), each a plain sentence."""
	if not isinstance(block, dict):
		return ["hair: must be a dictionary of slots"]
	out = []
	for slot, r in block.items():
		if slot not in HAIR_SLOTS:
			out.append(f"hair: there is no slot called {slot!r} (use {', '.join(HAIR_SLOTS)})")
			continue
		if not isinstance(r, dict):
			out.append(f"hair: the {slot} slot must be a dictionary")
			continue
		if not (isinstance(r.get("id"), str) and r["id"] and isinstance(r.get("object"), str)):
			out.append(f"hair: the {slot} slot needs the style's \"id\" and its \"object\" name (text)")
		if not (_number(r.get("lift_mm")) and -5.0 <= r["lift_mm"] <= 10.0):
			out.append(f"hair: the {slot} \"lift_mm\" must be a number from -5 to 10")
		if not (_number(r.get("volume")) and 0.8 <= r["volume"] <= 1.3):
			out.append(f"hair: the {slot} \"volume\" must be a number from 0.8 to 1.3")
		if r.get("quality", "high") not in ("ps2", "game", "high"):
			out.append(f"hair: the {slot} \"quality\" must be ps2, game or high")
		if r.get("lod", 0) not in (0, 1, 2) or isinstance(r.get("lod", 0), bool):
			out.append(f"hair: the {slot} \"lod\" must be 0, 1 or 2")
		if not (r.get("lods") is None or (isinstance(r["lods"], list) and all(isinstance(x, str) for x in r["lods"]))):
			out.append(f"hair: the {slot} \"lods\" must be a list of object names")
		c = r.get("colour")
		if not (isinstance(c, dict) and isinstance(c.get("preset"), str) and isinstance(c.get("match_hair"), bool)
		        and _number(c.get("root_shade")) and 0 <= c["root_shade"] <= 1
		        and _number(c.get("shine")) and 0 <= c["shine"] <= 1
		        and (c.get("rgb") is None or (_vector(c["rgb"], 3) and all(0 <= v <= 1 for v in c["rgb"])))):
			out.append(f"hair: the {slot} colour is broken (\"colour\" needs preset, rgb, root_shade 0 to 1, shine 0 to 1 and match_hair)")
	return out


def _better_fit_problems(s):
	"""Problems with the session's own Phase 2 fields (format 10): "start", "confidence", "hints"."""
	out = []
	start = s.get("start")
	if not (isinstance(start, dict) and isinstance(start.get("values"), dict) and isinstance(start.get("guessed"), bool)
	        and all(isinstance(k, str) and _number(x) for k, x in start["values"].items())):
		out.append("the starting shape is broken (\"start\" needs \"values\", {target: number}, and \"guessed\", true or false)")
	conf = s.get("confidence", None)
	if "confidence" not in s:
		out.append("the session does not say how sure the fit is (\"confidence\" must be there; null before a fit)")
	elif conf is not None and not (isinstance(conf, dict) and all(
			isinstance(conf.get(k), list) and all(_number(x) for x in conf[k]) for k in ("control", "sd_mm"))):
		out.append("the confidence is broken (\"confidence\" needs \"control\" and \"sd_mm\", a list of numbers each, or null)")
	hints = s.get("hints")
	if not isinstance(hints, list):
		out.append("\"hints\" must be a list")
	else:
		for i, h in enumerate(hints):
			ok = isinstance(h, dict) and isinstance(h.get("region"), str) and isinstance(h.get("photo"), str) \
				and isinstance(h.get("v"), int) and not isinstance(h.get("v"), bool) and _vector(h.get("at"), 2) \
				and _vector(h.get("to"), 2) and _number(h.get("miss_px")) and _number(h.get("score"))
			if not ok:
				out.append(f"hint {i + 1} is broken (a hint needs {', '.join(HINT_KEYS)})")
				break
	return out


# numbers below these make no sense: a stiffness below nothing, a fit with no control points
MINIMUM = {"rigidity": 0.0, "symmetry": 0.0, "auto_weight": 0.0, "manual_weight": 0.0, "n_controls": 8,
           "head_stiffness": 0.0}


def validate(session):
	"""Problems with a session in the CURRENT format, each a plain sentence. Empty when it is sound."""
	if not isinstance(session, dict):
		return ["the session is not a dictionary"]
	s = session
	out = []
	if s.get("version") != CURRENT:
		out.append(f"the session's format version is {s.get('version')!r}, not {CURRENT} (migrate it first)")
	if not (isinstance(s.get("head"), str) and s["head"]):
		out.append("the session does not name its head mesh (\"head\" is missing or empty)")
	fo = s.get("followers")
	if not (isinstance(fo, list) and all(isinstance(f, str) and f for f in fo)):
		out.append("\"followers\" must be a list of object names")
	st = s.get("settings")
	if not isinstance(st, dict):
		out.append("the session has no settings")
	else:
		for k in DEFAULT_SETTINGS:
			if k in BOOL_SETTINGS:
				if not isinstance(st.get(k), bool):
					out.append(f"the setting {k!r} is missing or not true or false")
			elif not _number(st.get(k)):
				out.append(f"the setting {k!r} is missing or not a number")
			elif k in MINIMUM and st[k] < MINIMUM[k]:
				out.append(f"the setting {k!r} must be at least {MINIMUM[k]:g}")
			elif k in P2_RANGES and not P2_RANGES[k][0] <= st[k] <= P2_RANGES[k][1]:
				out.append(f"the setting {k!r} must be a number from {P2_RANGES[k][0]:g} to {P2_RANGES[k][1]:g}")
	for k in ("id", "name"):
		if not (isinstance(s.get(k), str) and s[k]):
			out.append(f"the session has no head {k} (\"{k}\" must be text)")
	if s.get("head_resolution") not in RESOLUTIONS:
		out.append("\"head_resolution\" must be low, mid or high")
	parts = s.get("parts")
	if not (isinstance(parts, dict) and all(isinstance(v, bool) for v in parts.values())):
		out.append("\"parts\" must say true or false for each part")
	if not (_number(s.get("scale")) and 0.01 <= s["scale"] <= 100):
		out.append("\"scale\" must be a number from 0.01 to 100")
	ex = s.get("expressions")
	if not (isinstance(ex, dict) and all(k in ex for k in EXPRESSION_DEFAULTS)):
		out.append("\"expressions\" must hold " + ", ".join(EXPRESSION_DEFAULTS))
	else:
		if not (isinstance(ex["keep_fitted"], bool) and isinstance(ex["personal"], bool)):
			out.append("the expression settings \"keep_fitted\" and \"personal\" must be true or false")
		if not (isinstance(ex["fitted_for"], str) and _number(ex["check"])):
			out.append("the expression settings \"fitted_for\" (text) or \"check\" (a number) have the wrong kind of value")
		if not (ex["report"] is None or isinstance(ex["report"], dict)) or not isinstance(ex["learnt"], dict):
			out.append("the expression \"report\" and \"learnt\" must be dictionaries")
		if not (_number(ex["learn_cap_mm"]) and ex["learn_cap_mm"] > 0):
			out.append("\"learn_cap_mm\" must be a number above 0")
	if s.get("texture_settings") is None:      # in every session since format 9 (the migration gives an older one the classic values)
		out.append("the session has no texture settings (\"texture_settings\")")
	else:
		out += TS.problems(s["texture_settings"])
	for k in ("texture_quality", "texture_uv_layout"):
		if isinstance(st, dict) and k in st:
			out.append(f"the setting {k!r} belongs in \"texture_settings\" (as \"quality\" and \"uv_layout\")")
	marked = s.get("expression_marked")
	if marked is not None and not (isinstance(marked, list) and all(isinstance(n, str) for n in marked)):
		out.append("\"expression_marked\" must be a list of photo names")
	if not isinstance(s.get("mediapipe_model"), str):
		out.append("\"mediapipe_model\" must be a file path, or \"\" for Face-Off's own model")
	if not isinstance(s.get("needs_refit"), bool):
		out.append("\"needs_refit\" must be true or false")
	bind = s.get("bind")
	n_verts = 0
	if bind is not None:
		lm = bind.get("lm_vert") if isinstance(bind, dict) else None
		if not (isinstance(lm, list) and len(lm) >= 468 and _number(bind.get("chin_z"))
		        and isinstance(bind.get("verts"), int) and bind["verts"] > 0):
			out.append("the binding of face points to the mesh is broken (\"bind\" needs lm_vert, chin_z and verts)")
		else:
			n_verts = bind["verts"]
			turns = bind.get("turns")
			if turns is not None and not (isinstance(turns, list) and all(
					isinstance(t, dict) and _number(t.get("yaw")) and isinstance(t.get("lm"), list)
					and isinstance(t.get("off"), list) and len(t["lm"]) == len(t["off"])
					and all(isinstance(i, int) and 0 <= i < 468 for i in t["lm"]) and all(_vector(o, 3) for o in t["off"])
					for t in turns)):
				out.append("the binding's turns are broken (\"bind\" turns need yaw, lm and off of the same length)")
	views = s.get("views")
	if not isinstance(views, list):
		out.append("the session has no photo list (\"views\")")
	else:
		seen = set()
		for i, v in enumerate(views):
			out += _view_problems(i, v, n_verts)
			name = v.get("name") if isinstance(v, dict) else None
			if isinstance(name, str) and name:
				if name in seen:
					out.append(f"two photos are both named {name!r}")
				seen.add(name)
	edits = s.get("hand_edits")
	if not (isinstance(edits, dict) and all(isinstance(k, str) and k.isdigit() and _vector(e, 3) for k, e in edits.items())):
		out.append("the hand edits are broken (\"hand_edits\" must be {control point number: [x, y, z]})")
	if not isinstance(s.get("expression_view"), str):
		out.append("\"expression_view\" must be a photo's name, or \"\"")
	out += _better_fit_problems(s)
	out += _eyes_problems(s.get("eyes"))
	if "hair" in s:                                  # P7 hair
		out += hair_problems(s["hair"])
	U = s.get("U")
	if U is not None and not (isinstance(U, list) and U and all(_vector(u, 3) for u in U)):
		out.append("the fitted shape is broken (\"U\" must be a list of [x, y, z] offsets, or null)")
	return out


def dumps(session):
	"""The session as JSON text with one pin, one row of the shape and one other value per line.
	Not for looks: Blender takes seconds to put one very long line into a text block (6.7 s for a 215 kB
	session on one line against a few thousandths of a second over short lines, measured 1 December 2026), and
	that was most of the wait after every pin edit. json.dumps(indent=...) would do, but its pure-Python
	encoder takes a tenth of a second on a session; this breaks lines only down to the pins and lets the fast
	encoder write each piece. json.loads reads it like any JSON."""
	return _lines(session, 4)


def _lines(x, depth):
	if depth and isinstance(x, dict) and x:
		return "{\n" + ",\n".join(json.dumps(str(k)) + ": " + _lines(v, depth - 1) for k, v in x.items()) + "\n}"
	if depth and isinstance(x, list) and x:
		return "[\n" + ",\n".join(_lines(v, depth - 1) for v in x) + "\n]"
	return json.dumps(x)


def check(session, where="the session"):
	problems = validate(session)
	if problems:
		raise SessionError(f"{where} cannot be used: " + "; ".join(problems))
	return session


def load_text(text, where="the session"):
	"""Parse, migrate and check a session. Returns (session, notes)."""
	try:
		raw = json.loads(text)
	except ValueError as e:
		raise SessionError(f"{where} is not readable JSON: {e}") from None
	try:
		s, notes = migrate(raw)
	except SessionError as e:
		raise SessionError(f"{where}: {e}") from None
	check(s, where)
	return s, notes


def load_file(path):
	"""Read a session.json. Returns (session, notes). The file is not rewritten; that happens on the next save."""
	with open(path, encoding="utf-8") as f:
		return load_text(f.read(), where=path)
