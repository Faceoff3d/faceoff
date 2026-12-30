# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off presets (P11-02): one service for the saved looks and settings of four kinds, and a bundle for moving
them between computers. No Blender at import.

    KINDS = ("appearance", "fit", "texture", "export")
    names(kind)                       built-in names first, then the user's, each once
    save(kind, name, values)          write presets/<kind>/<name>.json (never over a built-in name)
    load(kind, name)                  the values of a preset (a copy)
    remove(kind, name)                delete a user preset; a built-in cannot be removed
    from_blender_preset(text)         turn an appearance preset in Blender's own .py form into values, safely
    export_bundle(path) / import_bundle(path)    one .faceoff-settings.zip holding settings.json, every preset, a manifest

A preset file is {"schema": 1, "kind": ..., "name": ..., "values": {...}}. Appearance keeps Blender's own preset menu
(parity with FaceBuilder, `ui_appearance.py`): its .py files are read here only to convert them, and a line that is
anything but `<name>.<attr>... = <number, text, True, False or a short list of numbers>` is refused, never run.

Where the files live: <extension user folder>/presets/<kind>/ inside Blender (bpy.utils.extension_path_user); env
FACEOFF_PRESETS_DIR overrides it (the tests set it); outside Blender the folder `presets` beside the settings file.
"""
import ast
import json
import os
import re
import tempfile
import time
import zipfile

try:
	from . import settings_store
except ImportError:                      # imported as a plain module by the tests
	import settings_store

SCHEMA = 1
KINDS = ("appearance", "fit", "texture", "export")
BUNDLE_SCHEMA = 1
MAX_BUNDLE_BYTES = 20 * 1024 * 1024
MAX_PRESET_BYTES = 256 * 1024
MACHINE_KEYS = ("python_exe", "output_dir")      # paths of one computer: Import settings never takes them from a bundle

# Read-only presets that come with Face-Off. Appearance presets are the eight colour pairs of the net.
BUILTIN = {
	"appearance": {f"{name} net": {"scheme": key} for key, name in
	               (("K", "Black"), ("R", "Red"), ("G", "Green"), ("B", "Blue"), ("C", "Cyan"), ("M", "Magenta"),
	                ("Y", "Yellow"), ("W", "White"))},
	"fit": {"Standard": {"expressions_rigidity": 2.0, "default_focal": 35.0, "estimate_focal": True}},
	"texture": {"Standard 2048": {"texture_size": 2048}, "Quick 1024": {"texture_size": 1024},
	            "Large 4096": {"texture_size": 4096}},
	"export": {},
}
_NAME_OK = re.compile(r"^[^\\/:*?\"<>|\x00-\x1f]{1,60}$")


def presets_dir():
	d = os.environ.get("FACEOFF_PRESETS_DIR")
	if d:
		return d
	try:
		import bpy
		return bpy.utils.extension_path_user(__package__, path="presets", create=True)
	except Exception:
		return os.path.join(settings_store.config_dir(), "presets")


def _check_kind(kind):
	if kind not in KINDS:
		raise KeyError(f"unknown preset kind {kind!r}")


def _check_name(name):
	if not isinstance(name, str) or not _NAME_OK.match(name.strip()) or name.strip() in (".", ".."):
		raise ValueError(f"{name!r} cannot be used as a preset name")
	return name.strip()


def _file(kind, name):
	return os.path.join(presets_dir(), kind, name + ".json")


def user_names(kind):
	_check_kind(kind)
	folder = os.path.join(presets_dir(), kind)
	try:
		return sorted(os.path.splitext(f)[0] for f in os.listdir(folder) if f.endswith(".json"))
	except OSError:
		return []


def names(kind):
	_check_kind(kind)
	out = list(BUILTIN[kind])
	out += [n for n in user_names(kind) if n not in BUILTIN[kind]]
	return out


def is_builtin(kind, name):
	_check_kind(kind)
	return name in BUILTIN[kind]


def _clean_values(kind, values):
	"""Only keys of the settings table are kept (and only the right type); an export preset is free-form."""
	if not isinstance(values, dict):
		raise ValueError("a preset holds a dictionary of values")
	if kind == "export":
		json.dumps(values)
		return dict(values)
	out = {}
	for k, v in values.items():
		k = settings_store.RENAMED.get(k, k)
		if k in settings_store.SPEC:
			c = settings_store._clean_value(k, v)
			if c is not None:
				out[k] = c
	return out


def save(kind, name, values):
	_check_kind(kind)
	name = _check_name(name)
	if is_builtin(kind, name):
		raise ValueError(f"'{name}' comes with Face-Off and cannot be changed: use another name")
	data = {"schema": SCHEMA, "kind": kind, "name": name, "values": _clean_values(kind, values)}
	folder = os.path.join(presets_dir(), kind)
	os.makedirs(folder, exist_ok=True)
	fd, tmp = tempfile.mkstemp(prefix=name + ".", suffix=".tmp", dir=folder)
	try:
		with os.fdopen(fd, "w", encoding="utf-8") as f:
			json.dump(data, f, indent=1)
		os.replace(tmp, _file(kind, name))
	except BaseException:
		try:
			os.remove(tmp)
		except OSError:
			pass
		raise
	return _file(kind, name)


def load(kind, name):
	_check_kind(kind)
	if is_builtin(kind, name):
		return dict(BUILTIN[kind][name])
	path = _file(kind, _check_name(name))
	if os.path.getsize(path) > MAX_PRESET_BYTES:
		raise ValueError("preset file is too large")
	with open(path, encoding="utf-8-sig") as f:      # a preset edited by hand may start with a byte-order mark
		data = json.load(f)
	if not isinstance(data, dict) or data.get("kind") != kind:
		raise ValueError(f"{name} is not a {kind} preset")
	if isinstance(data.get("schema"), int) and data["schema"] > SCHEMA:
		raise ValueError(f"{name} was made by a newer Face-Off")
	return _clean_values(kind, data.get("values"))


def remove(kind, name):
	_check_kind(kind)
	if is_builtin(kind, name):
		raise ValueError(f"'{name}' comes with Face-Off and cannot be removed")
	os.remove(_file(kind, _check_name(name)))


# ---------------------------------------------------------------- Blender's own appearance preset files
def from_blender_preset(text):
	"""Values from the text of an appearance preset written by Blender (`.py`). Nothing is executed: the text is parsed, and
	every line must be `import bpy`, a plain name assignment, or `a.b.key = literal`. Raises ValueError on anything else."""
	values = {}
	try:
		tree = ast.parse(text)
	except SyntaxError as e:
		raise ValueError(f"not a preset: {e.msg}")
	for node in tree.body:
		if isinstance(node, ast.Import) and [a.name for a in node.names] == ["bpy"]:
			continue
		if isinstance(node, ast.Assign) and len(node.targets) == 1:
			target = node.targets[0]
			if isinstance(target, ast.Name):
				if isinstance(node.value, (ast.Attribute, ast.Name)) and ast.unparse(node.value) in ("bpy.context.scene", "bpy.context"):
					continue                                  # scene = bpy.context.scene
				raise ValueError(f"line {node.lineno}: only 'scene = bpy.context.scene' may be assigned to a plain name")
			if isinstance(target, ast.Attribute):
				try:
					value = ast.literal_eval(node.value)
				except (ValueError, SyntaxError):
					raise ValueError(f"line {node.lineno}: the value is not a plain number, text, True/False or list")
				if isinstance(value, tuple):
					value = list(value)
				if isinstance(value, list) and (len(value) > 4 or not all(isinstance(x, (int, float)) for x in value)):
					raise ValueError(f"line {node.lineno}: a list must hold at most four numbers")
				values[target.attr] = value
				continue
		raise ValueError(f"line {node.lineno}: not a plain preset line")
	return _clean_values("appearance", values)


def to_blender_preset(values):
	"""The values as the text of a Blender appearance preset (the form ui_appearance.py's menu runs)."""
	lines = ["import bpy", "scene = bpy.context.scene"]
	for k, v in values.items():
		lines.append(f"scene.faceoff_look.{k} = {v!r}")
	return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- bundle
def export_bundle(path):
	"""One zip with settings.json, every user preset and a manifest. Returns the number of files written."""
	state = settings_store.load()
	manifest = {"schema": BUNDLE_SCHEMA, "settings_schema": settings_store.SCHEMA, "created": time.strftime("%Y-%m-%d"),
	            "kinds": list(KINDS)}
	count = 0
	with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
		z.writestr("manifest.json", json.dumps(manifest, indent=1))
		z.writestr(settings_store.FILE_NAME, json.dumps({"schema": settings_store.SCHEMA, "values": state["values"],
		                                                  "extra": state["extra"]}, indent=1))
		for kind in KINDS:
			for name in user_names(kind):
				z.write(_file(kind, name), f"presets/{kind}/{name}.json")
				count += 1
	return count + 2


def _bundle_settings(raw):
	"""The settings a bundle carries, as {"values", "extra"}: only the values it really holds, cleaned. A bundle made
	by hand or by an older Face-Off may hold a few settings only; the ones it does not name (or names with a value
	that cannot be used) keep what this computer has. They used to be put back to Face-Off's first values."""
	if not isinstance(raw, dict):
		raise ValueError(f"{settings_store.FILE_NAME} in the bundle does not hold settings")
	state = settings_store.migrate(raw)
	given = raw["values"] if "schema" in raw and isinstance(raw.get("values"), dict) else raw
	named = {settings_store.RENAMED.get(k, k) for k, v in given.items()
	         if settings_store.RENAMED.get(k, k) in settings_store.SPEC
	         and settings_store._clean_value(settings_store.RENAMED.get(k, k), v) is not None}
	# what belongs to one computer stays behind: the bundle's System Python and Output folder are paths on the
	# computer it was made on, and taking them over left the fit starting a Python that is not there
	skipped = sorted(k for k in MACHINE_KEYS if k in named and state["values"][k] not in ("", None))
	return {"values": {k: v for k, v in state["values"].items() if k in named and k not in MACHINE_KEYS},
	        "extra": state["extra"], "skipped": skipped}


def import_bundle(path):
	"""Read a bundle made by export_bundle. Everything is checked first; nothing is written when any part is refused.
	Returns {"settings": bool, "presets": n, "skipped": [names]}: `skipped` are the settings the bundle held that
	belong to the computer it came from (MACHINE_KEYS) and were therefore left as they are here. A bundle from a
	newer Face-Off is refused with a message."""
	with zipfile.ZipFile(path) as z:
		infos = z.infolist()
		if sum(i.file_size for i in infos) > MAX_BUNDLE_BYTES:
			raise ValueError("the bundle is too large to be one of Face-Off's")
		names_ = [i.filename for i in infos]
		for n in names_:
			parts = n.replace("\\", "/").split("/")
			if n.startswith(("/", "\\")) or ".." in parts or ":" in n:
				raise ValueError(f"the bundle holds an unsafe path: {n}")
		if "manifest.json" not in names_:
			raise ValueError("this is not a Face-Off settings bundle (no manifest.json)")
		manifest = json.loads(z.read("manifest.json"))
		if not isinstance(manifest, dict):
			raise ValueError("this is not a Face-Off settings bundle (its manifest is not a dictionary)")
		for key, newest in (("schema", BUNDLE_SCHEMA), ("settings_schema", settings_store.SCHEMA)):
			number = manifest.get(key, 0)
			if not isinstance(number, int) or isinstance(number, bool):
				raise ValueError(f"this is not a Face-Off settings bundle (its manifest's \"{key}\" is not a number)")
			if number > newest:
				raise ValueError("this bundle was made by a newer Face-Off: update Face-Off first")
		settings = None
		if settings_store.FILE_NAME in names_:
			settings = _bundle_settings(json.loads(z.read(settings_store.FILE_NAME)))
		found = []
		for n in names_:
			m = re.fullmatch(r"presets/(appearance|fit|texture|export)/([^/]+)\.json", n)
			if m:
				data = json.loads(z.read(n))
				if not isinstance(data, dict) or data.get("kind") != m.group(1):
					raise ValueError(f"{n} is not a {m.group(1)} preset")
				found.append((m.group(1), _check_name(m.group(2)), _clean_values(m.group(1), data.get("values"))))
	if settings is not None:                     # all checks passed: now write
		state = settings_store.load()
		state["values"].update(settings["values"])
		state["extra"].update(settings["extra"])
		settings_store.save()
	written = 0
	for kind, name, values in found:
		if not is_builtin(kind, name):
			save(kind, name, values)
			written += 1
	return {"settings": settings is not None, "presets": written, "skipped": list(settings["skipped"]) if settings else []}
