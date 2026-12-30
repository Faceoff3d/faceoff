# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off settings store (P11-02): one typed table of every default the user can change, and the file that keeps them.

No Blender at import: the Preferences page, the panels and the tests all read this module. `prefs.py` keeps working as
it is; once the wiring listed in docs/manual/preferences.md is done it becomes a thin layer over this module.

    SPEC                  {key: {default, type, min, max, group, label, description, kind, scene_key}}
    GROUPS                the groups in the order the Preferences page shows them
    load() / save()       read and write settings.json (atomic: a temporary file, then os.replace)
    get(key) / set_values(**kw)
    reset(group="all")    back to the defaults of one group, or of everything (settings.json is rewritten)
    migrate(raw)          turn an older file into the current schema (schema 0 is today's flat defaults.json)
    config_dir()          Blender's config folder for Face-Off (env FACEOFF_CONFIG_DIR overrides, for the tests)

The file: {"schema": 1, "values": {...}, "extra": {...}}. A key this version does not know is kept under "extra" and
written back, so a newer Face-Off's file is not damaged by an older one. A file with a newer schema is read, never
rewritten in a lower schema by mistake: the store refuses to save over it unless the schema was understood.
"""
import json
import os
import tempfile

SCHEMA = 1
FILE_NAME = "settings.json"
OLD_FILE_NAME = "defaults.json"        # schema 0: a flat {key: value} (P1-14)

GROUPS = ("heads", "behaviour", "performance", "files", "manual")
GROUP_LABELS = {"heads": "Defaults for new heads", "behaviour": "Behaviour", "performance": "Performance",
                "files": "Files", "manual": "Manual and credits"}


def _s(default, kind="pref", group="heads", label="", description="", lo=None, hi=None, choices=None, scene_key=None):
	typ = ("bool" if isinstance(default, bool) else "int" if isinstance(default, int) else "float" if isinstance(default, float)
	       else "colour" if isinstance(default, list) else "enum" if choices else "str")
	return {"default": default, "type": typ, "min": lo, "max": hi, "group": group, "label": label, "description": description,
	        "kind": kind, "choices": choices, "scene_key": scene_key}


# FaceBuilder's numbers where it has them: pin size 7, click distance 16, opacity 0.5, texture 2048, expression rigidity 2.
SPEC = {
	# ---- defaults for new heads
	"start_head": _s("ask", group="heads", label="Start with", choices=("ask", "male", "male_broad", "female"),
	                 description="Which head a new project starts from. Ask shows the choice every time."),
	"resolution": _s("mid", group="heads", label="Head resolution", choices=("low", "mid", "high"),
	                 description="How many polygons a new head shows. Your pins and the fit stay when you change it later."),
	"head_scale": _s(1.0, group="heads", label="Head scale", lo=0.01, hi=100.0, description="The size a new head starts at."),
	"pin_size": _s(7, group="heads", label="Pin size", lo=1, hi=100, scene_key="pin_size",
	               description="How big a pin is drawn, in pixels."),
	"pin_sensitivity": _s(16, group="heads", label="Active area", lo=1, hi=100, scene_key="pin_sensitivity",
	                      description="How close the mouse must be to take hold of a pin, in pixels."),
	"scheme": _s("K", group="heads", label="Colour scheme", choices=("K", "R", "G", "B", "C", "M", "Y", "W"), scene_key="scheme",
	             description="The ready-made colour pair of the net: Black, Red, Green, Blue, Cyan, Magenta, Yellow or White."),
	"base_color": _s([0.03, 0.03, 0.03], group="heads", label="Net colour", scene_key="base_color",
	                 description="The colour of the head's mesh drawn over the photo."),
	"feature_color": _s([0.0, 0.0, 0.85], group="heads", label="Features colour", scene_key="feature_color",
	                    description="The colour of the eyes, brows, nose and lips lines."),
	"midline_color": _s([0.96, 0.008, 0.616], group="heads", label="Midline colour", scene_key="midline_color",
	                    description="The colour of the lines across the face."),
	"outline_color": _s([0.3, 0.95, 1.0], group="heads", label="Outline colour", scene_key="outline_color",
	                    description="The colour of the head's outline."),
	"pin_color": _s([1.0, 0.15, 0.15], group="heads", label="Pin colour", description="The colour of a pin."),
	"pin_selected_color": _s([0.0, 1.0, 1.0], group="heads", label="Selected pin colour",
	                         description="The colour of a pin that is selected."),
	"opacity": _s(0.5, group="heads", label="Opacity", lo=0.0, hi=1.0, scene_key="opacity",
	              description="How strong the net is drawn over the photo."),
	"adaptive_opacity": _s(True, group="heads", label="Adaptive opacity", scene_key="adaptive_opacity",
	                       description="Fade the net where the head turns away from the camera."),
	"backface_culling": _s(True, group="heads", label="Backface culling", scene_key="backface_culling",
	                       description="Hide the net on the far side of the head."),
	"texture_size": _s(2048, group="heads", kind="texture", label="Texture size", lo=256, hi=8192,       # texture_settings.MIN_SIZE, MAX_SIZE (P3-06)
	                   description="The width and height, in pixels, a new texture starts at (256 to 8192)."),
	"expressions_rigidity": _s(2.0, group="heads", kind="fit", label="Expressions stiffness", lo=0.0, hi=10.0,
	                           description="How hard the expression amounts are held near zero in a new fit."),
	"default_focal": _s(35.0, group="heads", kind="fit", label="Default focal length", lo=5.0, hi=1000.0,
	                    description="The 35 mm equivalent focal length for a photo that has no camera data."),
	"estimate_focal": _s(True, group="heads", kind="fit", label="Estimate focal length",
	                     description="Let the fit work out the focal length of photos that have none."),
	# ---- behaviour
	"prevent_exit": _s(True, group="behaviour", label="Prevent accidental exit from pin mode",
	                   description="Ask before leaving pin mode by a click outside the photo."),
	"use_hotkeys": _s(True, group="behaviour", label="Use hotkeys", description="Turn on the Shift Q, then A shortcut and the pin-mode keys."),
	"confirm_start_over": _s(True, group="behaviour", label="Confirm Start over",
	                         description="Ask before Start over removes the fit."),
	"live_drag": _s(True, group="behaviour", label="Live drag", scene_key="live_drag",
	                description="Let the head follow a pin while you drag it."),
	"lock_view": _s(True, group="behaviour", label="Lock view", scene_key="lock_view",
	                description="Keep the view on the photo in pin mode."),
	"grab_size": _s(0.04, group="behaviour", label="Grab size", lo=0.005, hi=0.5, scene_key="grab_size",
	                description="How wide the Grab tool's pull reaches, as a share of the head."),
	# ---- performance
	"threads": _s(4, group="performance", label="Maths threads", lo=1, hi=64,
	              description="How many processor threads the solver may use. More is not always faster."),
	"keep_solver": _s(True, group="performance", label="Keep the solver running",
	                  description="Keep the helper program running between fits, so a new fit starts at once."),
	"python_exe": _s("", group="performance", label="System Python",
	                 description="The Python that runs the heavy sums. Empty means the one found as python."),
	# ---- files
	"output_dir": _s("", group="files", label="Output folder",
	                 description="Where check pictures and exports go when no other place is named. Empty means beside the photos."),
	# ---- manual
	"manual_url": _s("", group="manual", label="Manual address",
	                 description="A web address for the Manual button. Empty opens the manual folder on this computer."),
}
# renamed since schema 0: old key -> new key
RENAMED = {"wire_color": "base_color"}

_cache = {"state": None}


# ---------------------------------------------------------------- location
def config_dir():
	d = os.environ.get("FACEOFF_CONFIG_DIR")
	if d:
		return d
	try:
		import bpy
		return bpy.utils.user_resource("CONFIG", path="faceoff", create=True)
	except Exception:
		return os.path.join(os.path.expanduser("~"), ".faceoff")


def path():
	return os.path.join(config_dir(), FILE_NAME)


def defaults():
	return {k: (list(v["default"]) if isinstance(v["default"], list) else v["default"]) for k, v in SPEC.items()}


# ---------------------------------------------------------------- cleaning and migration
def _finite(x):
	return x == x and abs(x) != float("inf")


def _clean_value(key, value):
	"""The value in the type and range of SPEC[key], or None when it cannot be used. A number that is not one (NaN) or
	has no end (a hand-edited 1e999 reads as infinity) cannot be used: it used to pass every range check, or raise
	OverflowError out of load() so that Face-Off would not start."""
	spec = SPEC[key]
	base = spec["default"]
	try:
		if isinstance(base, bool):
			v = bool(value)
		elif isinstance(base, int):
			if isinstance(value, float) and not _finite(value):
				return None
			v = int(value)
		elif isinstance(base, float):
			v = float(value)
			if not _finite(v):
				return None
			v = round(v, 6)                          # a page value is single precision: 0.8 arrives as 0.800000011920929
		elif isinstance(base, list):
			v = [float(x) for x in value][:len(base)]
			if len(v) != len(base) or not all(_finite(x) for x in v):
				return None
			return [min(max(x, 0.0), 1.0) for x in v]
		else:
			v = str(value)
			if spec["choices"] and v not in spec["choices"]:
				return None
	except (TypeError, ValueError, OverflowError):
		return None
	if spec["min"] is not None and not isinstance(v, (str, bool)):
		v = min(max(v, spec["min"]), spec["max"])
	return v


def migrate(raw):
	"""A raw loaded file (any schema) as {"schema": SCHEMA, "values": {...}, "extra": {...}}. Never raises.
	Schema 0 is the flat dictionary of P1-14 (wire_color, pin_color, ...). Unknown keys go to extra; a newer schema is
	read as far as its keys are understood and marked "newer" so save() does not write it back as an older one."""
	state = {"schema": SCHEMA, "values": defaults(), "extra": {}, "newer": False}
	if not isinstance(raw, dict):
		return state
	if "schema" in raw and isinstance(raw["schema"], int) and isinstance(raw.get("values"), dict):
		values = raw["values"]
		state["extra"] = dict(raw["extra"]) if isinstance(raw.get("extra"), dict) else {}
		state["newer"] = raw["schema"] > SCHEMA
	else:                                      # schema 0
		values = raw
	for k, v in values.items():
		k = RENAMED.get(k, k)
		if k in SPEC:
			c = _clean_value(k, v)
			if c is not None:
				state["values"][k] = c
		else:
			state["extra"][k] = v
	return state


# ---------------------------------------------------------------- load, save, get, set, reset
def load(force=False):
	if _cache["state"] is not None and not force:
		return _cache["state"]
	raw = None
	for name in (FILE_NAME, OLD_FILE_NAME):
		try:
			# utf-8-sig: a file edited by hand may start with a byte-order mark; it was then ignored and written over
			with open(os.path.join(config_dir(), name), encoding="utf-8-sig") as f:
				raw = json.load(f)
			break
		except (OSError, ValueError):
			continue
	_cache["state"] = migrate(raw)
	return _cache["state"]


def save():
	"""Write settings.json atomically. Returns False (and writes nothing) when the file on disk is from a newer Face-Off."""
	state = load()
	if state.get("newer"):
		return False
	folder = config_dir()
	os.makedirs(folder, exist_ok=True)
	data = {"schema": SCHEMA, "values": state["values"], "extra": state["extra"]}
	fd, tmp = tempfile.mkstemp(prefix=FILE_NAME + ".", suffix=".tmp", dir=folder)
	try:
		with os.fdopen(fd, "w", encoding="utf-8") as f:
			json.dump(data, f, indent=1)
			f.flush()
			os.fsync(f.fileno())
		os.replace(tmp, os.path.join(folder, FILE_NAME))
	except BaseException:
		try:
			os.remove(tmp)
		except OSError:
			pass
		raise
	return True


def get(key):
	return load()["values"][key]


def set_values(**kw):
	state = load()
	for k, v in kw.items():
		k = RENAMED.get(k, k)
		if k not in SPEC:
			raise KeyError(f"unknown setting {k!r}")
		c = _clean_value(k, v)
		if c is None:
			raise ValueError(f"{v!r} is not a valid value for {k}")
		state["values"][k] = c
	save()
	return state["values"]


def reset(group="all"):
	"""Put one group (a name in GROUPS) or everything back to the defaults, and save. Returns the keys that changed."""
	if group != "all" and group not in GROUPS:
		raise KeyError(f"unknown group {group!r}")
	state = load()
	changed = []
	for k, spec in SPEC.items():
		if group == "all" or spec["group"] == group:
			d = defaults()[k]
			if state["values"][k] != d:
				changed.append(k)
			state["values"][k] = d
	save()
	return changed


def forget_cache():
	_cache["state"] = None
