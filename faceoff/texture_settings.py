# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Texture settings (P1-12 and phase 3): the one place a session keeps how its texture is made.

session["texture_settings"] holds the texture panel's values: the size, the UV layout, the parity options of
P1-12 (angle strictness, expand edges, back-face culling, equalise brightness and colour, autofill, blend into
the existing texture, apply automatically) and "quality", the clean-up of phase 3 (a preset name or a dictionary
of texture_quality.py's settings). A session without "texture_settings" bakes exactly as Face-Off always did (the
classic preset). New heads start with NEW. Plain Python: no Blender needed.

    FACEBUILDER   the other program's defaults (P1-12 parity)
    CLASSIC       what Face-Off did before P1-12: the plain projection, evened and blended into the old texture
    CLEAN         the clean texture of phase 3
    NEW           what a new head starts with
    get(session)            the session's settings filled up, or None for the classic bake
    apply(ts, meta)         put the parity options into bake.py's job
    quality(ts)             the texture_quality settings a bake with these settings uses
    problems(ts)            what is wrong with a session's texture settings, in plain words
    clamp_size(n)           a width or height brought into MIN_SIZE..MAX_SIZE
    texture_file(...)       the file a made texture is written to: one per UV layout, and never over an older one
"""
import os

try:
	from . import texture_quality as TQ
except ImportError:        # run as a plain script beside it (the tests, the system Python)
	import texture_quality as TQ

# FaceBuilder 2025.3 defaults
FACEBUILDER = {"width": 2048, "height": 2048, "uv_layout": "own", "angle_strictness": 10.0, "expand_pct": 0.1,
               "backface_culling": True, "equalize_brightness": False, "equalize_colour": False, "autofill": False,
               "blend_existing": False, "auto_apply": True, "quality": "raw"}

# what Face-Off did before P1-12: angle power 3, brightness and colour evened, blended into the old texture
CLASSIC = {"width": 2048, "height": 2048, "uv_layout": "own", "angle_strictness": 5.0, "expand_pct": 0.0,
           "backface_culling": True, "equalize_brightness": True, "equalize_colour": True, "autofill": False,
           "blend_existing": True, "auto_apply": True, "quality": "raw"}

# phase 3: skin masks, lighting removed, colours matched, gaps filled, islands padded by 0.8 % (16 pixels at 2048)
CLEAN = {"width": 2048, "height": 2048, "uv_layout": "own", "angle_strictness": 5.0, "expand_pct": 0.8,
         "backface_culling": True, "equalize_brightness": True, "equalize_colour": True, "autofill": True,
         "blend_existing": True, "auto_apply": True, "quality": "clean"}
NEW = CLEAN

# Face-Off's own layouts (uvlayouts.py makes them); the mesh's own UV map stays the default
UV_LAYOUTS = (("own", "Mesh's own UVs", "Keep the head's UV map (rigs, materials and other textures keep working)"),
              ("spherical", "Spherical", "Face-Off's own layout: round the head across the picture, from the crown down it, cut down the back"),
              ("butterfly", "Butterfly", "Face-Off's own layout: one cut down the back, the face in the middle, least seams"),
              ("maxface", "Max face", "Face-Off's own layout: the face fills about two thirds of the picture"))
UV_UNAVAILABLE = (("legacy", "Legacy", "Not available: it belongs to another program's own head model"),
                  ("metahuman", "MetaHuman", "Not available: the MetaHuman licence does not allow it here"))
POWER_PER_STRICTNESS = 0.6       # angle_power = 0.6 x strictness: 5 gives Face-Off's old power 3, 100 is winner-takes-all
# The texture's width and height, each: 256 to 8192 (P3-06; the command line's --texture-size has the same range).
# Smaller than 256 is no use as a head texture; 8192 is worked out at 4096 and enlarged, and larger than that would
# need more memory than the bake is allowed. The panel's fields and the preferences hold to this range, and a bake
# brings any other number into it. A session written before the range was set may hold a size from STORED_MIN to
# STORED_MAX: it still opens (it is not broken), and is baked at the nearest size in the range.
MIN_SIZE, MAX_SIZE = 256, 8192
STORED_MIN, STORED_MAX = 16, 16384
BOOLS = ("backface_culling", "equalize_brightness", "equalize_colour", "autofill", "blend_existing", "auto_apply")


# One source of truth (judge of phase 1, item 4). A new session is given a copy of NEW (engine.new_session), the
# panel shows the session's values and nothing else (ui_texture.py), and both texture buttons and the command line
# bake with them. A session from before format 9 that had no settings baked the classic way: for_older_session()
# gives it exactly that, so it shows and bakes what it always did.
DEFAULT = NEW
KEYS = tuple(FACEBUILDER)


def new():
	"""The texture settings a new head starts with (a copy)."""
	return dict(NEW)


def clamp_size(n):
	"""A texture width or height brought into the range that can be baked (MIN_SIZE to MAX_SIZE)."""
	return int(min(max(int(n), MIN_SIZE), MAX_SIZE))


def fresh(size=None):
	"""new(), at the texture size from the preferences when one is given."""
	out = dict(NEW)
	if size:
		out["width"] = out["height"] = clamp_size(size)
	return out


def texture_file(folder, head, layout=None, keep_older=False):
	"""The path a made texture is written to when the caller names none: <head>_faceoff_texture.png in the mesh's
	own UV layout, <head>_faceoff_texture_<layout>.png in one of Face-Off's (so a bake into another layout never
	writes over the first one, and switching the layout back can show it again).
	keep_older: never write over an earlier bake. The first free name is taken: ..._texture.png, ..._texture_2.png,
	..._texture_3.png and so on; each bake's other files (its lit copy, sources, map data, report) carry the same
	number, since they are named after the picture."""
	stem = f"{head}_faceoff_texture" + ("" if layout in (None, "", "own") else f"_{layout}")
	path = os.path.join(folder, stem + ".png")
	n = 1
	while keep_older and os.path.exists(path):
		n += 1
		path = os.path.join(folder, f"{stem}_{n}.png")
	return path


def for_older_session():
	"""The settings of a session that never had any: the classic bake. No size is written: such a session was
	baked at the size of the head's own texture, and still is until the user sets one (has_size)."""
	return {k: v for k, v in CLASSIC.items() if k not in ("width", "height")}


def has_size(session):
	"""Whether the session's own settings say how large the texture is (else: as large as the head's own)."""
	ts = session.get("texture_settings") or {}
	return "width" in ts and "height" in ts


def shown(session):
	"""What the panel shows: the session's settings filled up, the classic ones for a session that (still) has
	none, what a new head starts with when there is no session."""
	if not session:
		return dict(NEW)
	return get(session) or dict(CLASSIC)


def get(session):
	"""The session's texture settings filled up with the FaceBuilder defaults, or None for the classic bake."""
	ts = session.get("texture_settings")
	if not ts:
		return None
	out = dict(FACEBUILDER)
	out.update(ts)
	for k in ("width", "height"):       # a size from before the range was set, or typed into the file by hand
		if isinstance(out.get(k), (int, float)) and not isinstance(out[k], bool):
			out[k] = clamp_size(out[k])
	return out


def is_clean(ts):
	"""Whether these settings ask for any clean-up step (False: the plain projection)."""
	return bool(ts) and not TQ.is_raw(TQ.resolve(ts.get("quality", "raw")))


def quality(ts):
	"""The texture_quality settings for a bake with these settings. The parity options that mean the same thing
	as a clean-up setting decide it, so there is one control for each: Expand edges is the padding of the islands,
	Autofill off keeps the old texture where no photo sees the skin, and without Equalise colour the photos'
	colours are not pulled together."""
	q = TQ.resolve(ts.get("quality", "raw"))
	if TQ.is_raw(q):
		return q
	q["pad"] = int(round(float(ts["expand_pct"]) / 100.0 * 2048))
	if not ts["autofill"]:
		q["fill_mode"] = "base"
	elif q["fill_mode"] not in ("nearby", "mirror"):
		q["fill_mode"] = "mirror"
	if not ts["equalize_colour"]:
		q["colour_match"] = 0.0
	return q


def apply(ts, meta):
	"""Put the settings into bake.py's job description `meta` (a dict, changed in place)."""
	strict = float(min(max(ts["angle_strictness"], 0.0), 100.0))
	meta["angle_power"] = round(POWER_PER_STRICTNESS * strict, 4)
	meta["winner_only"] = strict >= 100.0
	meta["backface"] = bool(ts["backface_culling"])
	meta["eq_brightness"] = bool(ts["equalize_brightness"])
	meta["eq_colour"] = bool(ts["equalize_colour"])
	meta["equalise"] = bool(ts["equalize_brightness"] or ts["equalize_colour"])
	meta["expand_px"] = int(round(ts["expand_pct"] / 100.0 * max(meta["size"])))
	meta["autofill"] = bool(ts["autofill"])
	meta["blend_existing"] = bool(ts["blend_existing"])
	return meta


def problems(ts):
	"""What is wrong with a session's "texture_settings" (a list of plain sentences; empty when sound).
	Keys may be missing: get() fills them."""
	if not isinstance(ts, dict):
		return ["\"texture_settings\" must be a dictionary"]
	out = []
	for k in ("width", "height"):
		if k in ts and not (isinstance(ts[k], int) and not isinstance(ts[k], bool) and STORED_MIN <= ts[k] <= STORED_MAX):
			out.append(f"the texture {k} must be a whole number from {MIN_SIZE} to {MAX_SIZE}")
	if "uv_layout" in ts and ts["uv_layout"] not in [k for k, _, _ in UV_LAYOUTS]:
		out.append(f"the UV layout {ts['uv_layout']!r} is not known (known: {', '.join(k for k, _, _ in UV_LAYOUTS)})")
	for k, lo, hi in (("angle_strictness", 0, 100), ("expand_pct", 0, 10)):
		if k in ts and not (isinstance(ts[k], (int, float)) and not isinstance(ts[k], bool) and lo <= ts[k] <= hi):
			out.append(f"the texture setting {k!r} must be a number from {lo} to {hi}")
	for k in BOOLS:
		if k in ts and not isinstance(ts[k], bool):
			out.append(f"the texture setting {k!r} must be true or false")
	if "quality" in ts:
		try:
			TQ.resolve(ts["quality"])
		except (ValueError, TypeError, AttributeError, KeyError) as e:
			out.append(f"the texture quality is broken: {e}")
	for k in ts:
		if k not in FACEBUILDER:
			out.append(f"the texture setting {k!r} is not known")
	return out
