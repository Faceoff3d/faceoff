# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off preferences and defaults (P1-14, P11-02).

Since P11-02 this module is a thin layer over settings_store.py: the typed table of every default (SPEC), the file
(settings.json in Blender's config folder, so it survives reinstalling Face-Off) and the reset live there. This
module keeps the names the rest of Face-Off uses, adds what needs Blender (the Preferences page, "Get from scene",
the System Python pushed into FACEOFF_PYTHON) and the Python check. The Preferences page of the add-on
(Edit > Preferences > Add-ons > Face-Off) is drawn from settings_store.SPEC, group by group.

Who reads what: engine.new_session the default focal length, expression stiffness and focal estimate (apply_defaults);
ui_appearance.apply_prefs the look (pin size, active area, colours, opacity, ...) for a scene whose Appearance
settings were never touched and for the Appearance section's Reset buttons; appearance.py the two pin colours, every
time it draws; ui_texture the texture size; pin_tool and ui the behaviour switches.

    DEFAULTS              Face-Off's own first values (a copy of the table's defaults; wire_color reads as base_color)
    LIMITS                {key: (min, max)} of the numbers, from the table (change a range in settings_store.SPEC)
    get(name)             the value now in force
    set_values(**kw)      change and save (an unknown name or an unusable value is ignored)
    reset_all()           back to DEFAULTS (and saved)
    reset_group(group)    back to the defaults of one group of the page
    apply_defaults(s)     put the defaults into a new session
    check_requirements()  runs the system Python and says whether numpy, Pillow, mediapipe and scipy import
    config_path()         where the settings file lives (env FACEOFF_CONFIG_DIR overrides, for tests)

Everything above works without Blender; the Preferences page (FACEOFF_AddonPreferences) needs it.
"""
import json
import os
import subprocess

try:
	from . import settings_store as S
except ImportError:                      # imported as a plain module by the tests
	import settings_store as S

DEFAULTS = dict(S.defaults())
DEFAULTS["wire_color"] = DEFAULTS["base_color"]          # the old name of the net colour still reads
LIMITS = {k: (v["min"], v["max"]) for k, v in S.SPEC.items() if v["min"] is not None}


def config_path():
	return S.path()


def _key(name):
	return S.RENAMED.get(name, name)


def load(force=False):
	"""The values now in force, {key: value}."""
	if force:
		S.forget_cache()
	return dict(S.load()["values"])


def save():
	return S.save()


def get(name):
	return S.get(_key(name))


def set_values(**kw):
	good = {}
	for k, v in kw.items():
		k = _key(k)
		if k in S.SPEC and S._clean_value(k, v) is not None:
			good[k] = v
	S.set_values(**good)
	if "python_exe" in good:
		apply_python()
	return load()


def reset_all():
	S.reset("all")
	apply_python()
	return load()


def reset_group(group):
	"""One group of the Preferences page (settings_store.GROUPS) back to its first values. Returns the keys that changed."""
	changed = S.reset(group)
	if "python_exe" in changed:
		apply_python()
	return changed


def apply_defaults(session):
	"""A new session starts with the defaults of the preferences: the default focal length (and whether it is estimated),
	the expression stiffness and the texture size."""
	st = session.setdefault("settings", {})
	st["default_focal_35mm"] = float(get("default_focal"))
	st["expression_rigidity"] = float(get("expressions_rigidity"))
	ts = session.get("texture_settings")
	if isinstance(ts, dict):                     # and the texture size from the preferences
		ts["width"] = ts["height"] = int(get("texture_size"))
	return session


def apply_head_defaults(session):
	"""A new head starts at the preferences' resolution and scale (P1 gaps, item 7). Only when they differ from the
	built-in ones (mid, 1.0), so a default install does exactly what it did. A head that is not there, or that
	cannot take it, is left as it is: the defaults are a convenience, never a reason for a new head to fail."""
	level, scale = get("resolution"), float(get("head_scale"))
	if level == "mid" and abs(scale - 1.0) < 1e-9:
		return session
	try:
		from . import head_model as HM
		if abs(scale - 1.0) >= 1e-9:
			HM.set_scale(session, scale)
		if level != "mid":
			HM.set_resolution(session, level)
	except Exception as e:                   # noqa: BLE001
		print(f"[faceoff] head defaults not applied: {e}")
	return session


def solver_threads():
	"""Maths threads for the solver: FACEOFF_THREADS (or the old FACEFIT_THREADS) from outside wins, else the preference."""
	return os.environ.get("FACEOFF_THREADS") or os.environ.get("FACEFIT_THREADS") or str(int(get("threads")))


def keeps_solver():
	"""Whether the solver stays running between fits (the preference 'Keep the solver running')."""
	return bool(get("keep_solver"))


def estimates_focal():
	"""Whether a photo with no focal length in its file gets one worked out by the fit (else the default is used as it is)."""
	return bool(get("estimate_focal"))


def confirms_start_over():
	return bool(get("confirm_start_over"))


def output_dir():
	"""The Output folder preference, or "" when none is set."""
	d = str(get("output_dir") or "").strip()
	return os.path.expanduser(d) if d else ""


_env = {"ours": None}        # the FACEOFF_PYTHON this module itself put into the environment (apply_python)


def python_exe():
	"""The system Python to run the heavy parts: the environment (when it was set from outside), then the
	preference, then `python`."""
	cur = os.environ.get("FACEOFF_PYTHON")
	if cur and cur != _env["ours"]:
		return cur
	return os.environ.get("FACEFIT_PYTHON") or get("python_exe") or find_python() or "python"


_found = {"done": False, "python": None}   # find_python()'s answer, worked out once per Blender run

_PROBE = ("import importlib.util as u, sys; "
          "sys.exit(0 if all(u.find_spec(m) for m in ('numpy', 'PIL', 'mediapipe')) else 1)")


def _candidates():
	"""Pythons worth trying, most likely first: plain `python`, the Windows launcher's 3.12 and newer, and the
	usual install folders. Nothing here is run except the short import check in find_python()."""
	import glob
	import shutil
	out = []
	p = shutil.which("python")         # the full path: a bare "python" is looked for next to the running program first
	if p:
		out.append(p)
	if os.name == "nt":
		for ver in ("3.12", "3.11", "3.13", "3.10"):
			try:
				# utf8 both ways: a user name with letters the console's code page lacks (Arabic) made this print fail,
				# and the Python was then not found at all
				r = subprocess.run(["py", f"-{ver}", "-X", "utf8", "-c", "import sys; print(sys.executable)"], capture_output=True,
				                   stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace", timeout=10,
				                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
				if r.returncode == 0 and r.stdout.strip():
					out.append(r.stdout.strip())
			except (OSError, subprocess.SubprocessError):
				break
		roots = [os.path.expandvars(r"%LOCALAPPDATA%\Programs\Python"), os.path.expandvars(r"%ProgramFiles%")]
		for root in roots:
			out += sorted(glob.glob(os.path.join(root, "Python3*", "python.exe")), reverse=True)
	else:
		for name in ("python3.12", "python3.11", "python3"):
			p = shutil.which(name)
			if p:
				out.append(p)
	seen, uniq = set(), []
	for p in out:
		k = os.path.normcase(p)
		if k not in seen:
			seen.add(k)
			uniq.append(p)
	return uniq


def find_python(force=False):
	"""The first Python on this computer that has numpy, Pillow and mediapipe, or None. Used only when no System
	Python is set (preference or FACEOFF_PYTHON): a fresh install then works where plain `python` is a different
	Python without the packages (the Windows Store one, for example). The answer is kept for the Blender run."""
	if _found["done"] and not force:
		return _found["python"]
	_found["done"], _found["python"] = True, None
	for py in _candidates():
		try:
			r = subprocess.run([py, "-I", "-c", _PROBE], capture_output=True, stdin=subprocess.DEVNULL, timeout=20,
			                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
		except (OSError, subprocess.SubprocessError):
			continue
		if r.returncode == 0:
			_found["python"] = py
			break
	return _found["python"]


def apply_python():
	"""Hand the preference's System Python to everything that starts it. The solver, the face finder, the bake,
	the webcam helper and the rest read FACEOFF_PYTHON from the environment (engine.env_setting), so the
	preference is put there, and put there again whenever it changes. It used to be copied only when the add-on
	was switched on: a path typed into the preferences passed Check requirements and then every fit still ran
	plain `python`, until Blender was started again. A FACEOFF_PYTHON or FACEFIT_PYTHON that came from outside is
	left alone: the environment wins, as it always did. Returns the Python now in force."""
	cur = os.environ.get("FACEOFF_PYTHON")
	outside = bool(cur and cur != _env["ours"]) or bool(not cur and os.environ.get("FACEFIT_PYTHON"))
	if not outside:
		want = get("python_exe")       # nothing chosen: engine.env_setting asks find_python() on the first job
		if want:
			os.environ["FACEOFF_PYTHON"] = _env["ours"] = want
		else:
			if cur:
				del os.environ["FACEOFF_PYTHON"]
			_env["ours"] = None
	return python_exe()


def release_python():
	"""Take back the FACEOFF_PYTHON that apply_python() put into the environment (Face-Off is being switched off).
	Blender forgets this module when the add-on is disabled, and with it which value was ours: left behind, the
	value looked like one set from outside when Face-Off was enabled again (or updated), and from then on a System
	Python chosen in the preferences was ignored until Blender was restarted. A value that did come from outside
	is left alone."""
	if _env["ours"] is not None and os.environ.get("FACEOFF_PYTHON") == _env["ours"]:
		del os.environ["FACEOFF_PYTHON"]
	_env["ours"] = None


def check_requirements(python=None):
	"""Ask the system Python for the versions of numpy, Pillow, mediapipe and scipy. Returns {"ok", "python",
	"versions", "missing", "message"}; the message says in plain words what is wrong. All four are needed: without
	scipy the fit still works, but the clean texture, the game texture's shading and the extra maps do not (the
	texture is then the plain projection of the photos)."""
	if not python and not get("python_exe") and not os.environ.get("FACEOFF_PYTHON") and not os.environ.get("FACEFIT_PYTHON"):
		find_python(force=True)        # packages installed since the last search are found without a restart
	py = python or python_exe()
	code = ("import sys, json\nout={'python': sys.version.split()[0]}\nmissing=[]\n"
	        "for n, m in (('numpy','numpy'),('Pillow','PIL'),('mediapipe','mediapipe'),('scipy','scipy')):\n"
	        "    try:\n        mod = __import__(m); out[n] = getattr(mod, '__version__', 'unknown')\n"
	        "    except Exception as e:\n        missing.append(n)\n"
	        "out['missing'] = missing\nprint(json.dumps(out))")
	try:
		r = subprocess.run([py, "-I", "-c", code], capture_output=True, text=True, timeout=120,
		                   stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
	except FileNotFoundError:
		return {"ok": False, "python": py, "versions": {}, "message": f"No Python was found at '{py}'. Set the path in the preferences."}
	except subprocess.TimeoutExpired:
		return {"ok": False, "python": py, "versions": {}, "message": f"'{py}' did not answer in two minutes."}
	except OSError as e:
		return {"ok": False, "python": py, "versions": {}, "message": f"'{py}' cannot be run: {e}"}
	if r.returncode != 0 or not r.stdout.strip():
		return {"ok": False, "python": py, "versions": {},
		        "message": f"'{py}' is not a working Python: " + (r.stderr.strip().splitlines() or ["no answer"])[-1]}
	try:
		info = json.loads(r.stdout.strip().splitlines()[-1])
	except ValueError:
		return {"ok": False, "python": py, "versions": {}, "message": f"'{py}' gave an answer that cannot be read."}
	missing = info.pop("missing", [])
	version = info.pop("python", "?")
	if missing:
		msg = "Missing in this Python: " + ", ".join(missing) + ". Install them with pip in that Python."
		if missing == ["scipy"]:
			msg = ("Missing in this Python: scipy. Fitting works, but the clean texture cannot be made (the plain "
			       "projection is made instead). Install scipy with pip in that Python.")
	else:
		msg = f"Python {version}: " + ", ".join(f"{k} {v}" for k, v in info.items())
	return {"ok": not missing, "python": py, "python_version": version, "versions": info, "missing": missing, "message": msg}


# ---------------------------------------------------------------- Blender's preferences page
try:
	import bpy
except ImportError:
	bpy = None

_ADDON_ID = __package__ or "faceoff"
CLASSES = ()
_check = {"text": "", "ok": None}
_note = {"text": "", "ok": True}     # the last answer of Export / Import settings, shown on the page
_sync = {"on": False}                # True while the saved values are copied into the page: no update writes back
_FILE_PATHS = {"python_exe": "FILE_PATH", "output_dir": "DIR_PATH"}
_GROUP_ICONS = {"heads": "USER", "behaviour": "RESTRICT_SELECT_OFF", "performance": "SCRIPT", "files": "FILE_FOLDER",
                "manual": "HELP"}
_WORDS = {"ask": "Ask", "male": "Male", "male_broad": "Male, broad face", "female": "Female", "low": "Low", "mid": "Mid", "high": "High",
          "K": "Black", "R": "Red", "G": "Green", "B": "Blue", "C": "Cyan", "M": "Magenta", "Y": "Yellow", "W": "White"}


def _apply(name):
	"""A changed default takes effect at once where it can: the shortcut, the texture size shown, the Python."""
	try:
		if name == "use_hotkeys":
			from . import ui
			ui.sync_hotkeys()
		elif name == "texture_size":
			from . import ui_texture
			ui_texture.sync_from_session()
		elif name == "python_exe":
			apply_python()             # the next fit, face search or bake starts the Python now chosen
		elif name == "scheme":         # a colour scheme brings its two colours, as in the Appearance section
			from . import appearance as AP
			base, feature = AP.SCHEMES[get("scheme")]
			set_values(base_color=list(base), feature_color=list(feature))
			sync_to_preferences()
	except Exception:                      # a preference edit must never raise
		pass


def _prop_changed(name):
	def update(self, context):
		if _sync["on"]:
			return
		value = getattr(self, name)
		if S.SPEC[name]["type"] == "colour":
			value = list(value)
		set_values(**{name: value})
		_apply(name)
	return update


def _make_prop(name, spec):
	"""The Blender property for one row of settings_store.SPEC."""
	kw = {"name": spec["label"], "description": spec["description"], "update": _prop_changed(name)}
	d, t = spec["default"], spec["type"]
	if t == "bool":
		return bpy.props.BoolProperty(default=d, **kw)
	if t == "int":
		return bpy.props.IntProperty(default=d, min=int(spec["min"]), max=int(spec["max"]), **kw)
	if t == "float":
		return bpy.props.FloatProperty(default=d, min=float(spec["min"]), max=float(spec["max"]), **kw)
	if t == "colour":
		return bpy.props.FloatVectorProperty(default=d, subtype="COLOR", size=len(d), min=0.0, max=1.0, **kw)
	if t == "enum":
		return bpy.props.EnumProperty(default=d, items=[(c, _WORDS.get(c, c), "") for c in spec["choices"]], **kw)
	return bpy.props.StringProperty(default=d, subtype=_FILE_PATHS.get(name, "NONE"), **kw)


def _draw_page(self, context):
	lay = self.layout
	for group in S.GROUPS:
		box = lay.box()
		row = box.row()
		row.label(text=S.GROUP_LABELS[group], icon=_GROUP_ICONS.get(group, "PREFERENCES"))
		row.operator("faceoff.pref_reset", text="Reset", icon="LOOP_BACK").group = group
		keys = [k for k, v in S.SPEC.items() if v["group"] == group]
		col = box.column()
		for k in keys:
			if S.SPEC[k]["type"] != "colour":
				col.prop(self, k)
		colours = [k for k in keys if S.SPEC[k]["type"] == "colour"]
		if colours:
			grid = col.grid_flow(columns=2, even_columns=True, align=True)
			for k in colours:
				grid.prop(self, k)
		if group == "heads":
			box.operator("faceoff.prefs_from_scene", icon="IMPORT")
		elif group == "behaviour":
			if not get("use_hotkeys"):
				box.label(text="Hotkeys are off: the shortcut is not set.")
			else:
				box.label(text="Shift Q, then A turns the panel on.")
			try:
				import rna_keymap_ui
				from . import ui
				for km, kmi in ui._keymaps:
					rna_keymap_ui.draw_kmi([], context.window_manager.keyconfigs.addon, km, kmi, box, 0)
			except Exception:
				pass
		elif group == "performance":
			box.operator("faceoff.check_requirements", icon="CHECKMARK")
			if _check["text"]:
				box.label(text=_check["text"], icon="CHECKMARK" if _check["ok"] else "ERROR")
		elif group == "files":
			row = box.row(align=True)
			row.operator("faceoff.settings_export", icon="EXPORT")
			row.operator("faceoff.settings_import", icon="IMPORT")
			box.operator("faceoff.open_settings_folder", icon="FILE_FOLDER")
			if _note["text"]:
				box.label(text=_note["text"], icon="CHECKMARK" if _note["ok"] else "ERROR")
		elif group == "manual":
			box.operator("faceoff.open_manual", icon="HELP")
	box = lay.box()
	box.label(text="Presets", icon="PRESET")
	row = box.row(align=True)
	from . import ui_presets
	for kind in ui_presets.PREFS_KINDS:
		ui_presets.draw_menu(row, kind)
	lay.operator("faceoff.reset_defaults", icon="LOOP_BACK")


if bpy is not None:
	# one property for each row of the table, made in a loop (the class is built with type() so the loop can fill its annotations)
	FACEOFF_AddonPreferences = type(
		"FACEOFF_AddonPreferences", (bpy.types.AddonPreferences,),
		{"__module__": __name__, "bl_idname": _ADDON_ID, "draw": _draw_page,
		 "__annotations__": {name: _make_prop(name, spec) for name, spec in S.SPEC.items()}})

	class FACEOFF_OT_pref_reset(bpy.types.Operator):
		"""Put this group of defaults back to its first values"""
		bl_idname = "faceoff.pref_reset"
		bl_label = "Reset"
		bl_options = {"REGISTER"}
		group: bpy.props.StringProperty()

		def execute(self, context):
			try:
				changed = reset_group(self.group)
			except KeyError:
				return {"CANCELLED"}
			sync_to_preferences(context)
			for k in changed:
				_apply(k)
			return {"FINISHED"}

	class FACEOFF_OT_reset_defaults(bpy.types.Operator):
		"""Bring every default back to its first value"""
		bl_idname = "faceoff.reset_defaults"
		bl_label = "Reset all to default values"
		bl_options = {"REGISTER"}

		def invoke(self, context, event):
			return context.window_manager.invoke_confirm(self, event, title="Reset all defaults?",
			                                             message="Yes, I really want to reset all settings", confirm_text="Reset")

		def execute(self, context):
			reset_all()
			sync_to_preferences(context)
			for k in ("use_hotkeys", "texture_size"):
				_apply(k)
			return {"FINISHED"}

	class FACEOFF_OT_prefs_from_scene(bpy.types.Operator):
		"""Copy this scene's appearance settings (pin size, active area, colours, opacity, pin mode switches), texture size and default focal length into the defaults"""
		bl_idname = "faceoff.prefs_from_scene"
		bl_label = "Get from scene"
		bl_options = {"REGISTER"}

		def execute(self, context):
			values = from_scene(context.scene)
			set_values(**values)
			sync_to_preferences(context)
			_apply("texture_size")
			self.report({"INFO"}, "Defaults taken from this scene: " + ", ".join(sorted(values)))
			return {"FINISHED"}

	class FACEOFF_OT_check_requirements(bpy.types.Operator):
		"""Run the system Python and report whether numpy, Pillow, mediapipe and scipy are there"""
		bl_idname = "faceoff.check_requirements"
		bl_label = "Check requirements"

		def execute(self, context):
			r = check_requirements()
			_check["text"], _check["ok"] = r["message"], r["ok"]
			self.report({"INFO"} if r["ok"] else {"ERROR"}, r["message"])
			return {"FINISHED"}

	class FACEOFF_OT_open_defaults(bpy.types.Operator):
		"""Open the Face-Off defaults in Preferences"""
		bl_idname = "faceoff.open_defaults"
		bl_label = "Set up defaults"

		def execute(self, context):
			try:
				bpy.ops.preferences.addon_show(module=_ADDON_ID)
			except Exception as e:
				self.report({"WARNING"}, f"Open Edit > Preferences > Add-ons > Face-Off ({e})")
			return {"FINISHED"}

	class FACEOFF_OT_open_settings_folder(bpy.types.Operator):
		"""Show the folder that holds your settings"""
		bl_idname = "faceoff.open_settings_folder"
		bl_label = "Open"

		def execute(self, context):
			folder = S.config_dir()
			os.makedirs(folder, exist_ok=True)
			try:
				bpy.ops.wm.path_open(filepath=folder)
			except Exception as e:
				self.report({"WARNING"}, f"The settings are in {folder} ({e})")
			return {"FINISHED"}

	class FACEOFF_OT_settings_export(bpy.types.Operator):
		"""Write your settings and presets into one file you can move to another computer"""
		bl_idname = "faceoff.settings_export"
		bl_label = "Export settings and presets"
		filepath: bpy.props.StringProperty(subtype="FILE_PATH")
		filter_glob: bpy.props.StringProperty(default="*.zip", options={"HIDDEN"})

		def invoke(self, context, event):
			self.filepath = "face-off.faceoff-settings.zip"
			context.window_manager.fileselect_add(self)
			return {"RUNNING_MODAL"}

		def execute(self, context):
			from . import presets, ui_presets
			try:
				ui_presets.sync_blender_appearance()      # the looks saved with Blender's own menu travel too
			except Exception:
				pass
			path = self.filepath if self.filepath.endswith(".zip") else self.filepath + ".faceoff-settings.zip"
			try:
				n = presets.export_bundle(path)
			except (OSError, ValueError) as e:
				_note.update(text=f"Not exported: {e}", ok=False)
				self.report({"ERROR"}, _note["text"])
				return {"CANCELLED"}
			_note.update(text=f"Exported {n} files.", ok=True)
			return {"FINISHED"}

	class FACEOFF_OT_settings_import(bpy.types.Operator):
		"""Read settings and presets from a file made by Export settings and presets"""
		bl_idname = "faceoff.settings_import"
		bl_label = "Import"
		filepath: bpy.props.StringProperty(subtype="FILE_PATH")
		filter_glob: bpy.props.StringProperty(default="*.zip", options={"HIDDEN"})

		def invoke(self, context, event):
			context.window_manager.fileselect_add(self)
			return {"RUNNING_MODAL"}

		def execute(self, context):
			import zipfile
			from . import presets
			try:
				r = presets.import_bundle(self.filepath)
			except (OSError, ValueError, KeyError, zipfile.BadZipFile) as e:
				_note.update(text=f"Not imported: {e}", ok=False)       # the refusal is shown on the page
				self.report({"ERROR"}, _note["text"])
				return {"CANCELLED"}
			sync_to_preferences(context)
			for k in ("use_hotkeys", "texture_size", "python_exe"):
				_apply(k)
			labels = [S.SPEC[k]["label"] for k in r.get("skipped", []) if k in S.SPEC]
			_note.update(text=f"Imported {r['presets']} presets" + (" and the settings." if r["settings"] else ".")
			             + (f" Left as they are here, because they belong to the other computer: {', '.join(labels)}." if labels else ""),
			             ok=True)
			return {"FINISHED"}

	class FACEOFF_OT_open_manual(bpy.types.Operator):
		"""Open the Face-Off manual in the web browser"""
		bl_idname = "faceoff.open_manual"
		bl_label = "Manual"
		section: bpy.props.StringProperty(default="", options={"SKIP_SAVE"})

		def execute(self, context):
			url = manual_url(self.section)
			if not url:
				self.report({"WARNING"}, "The manual was not found. Look in the docs/manual folder of Face-Off, or set a Manual address in the preferences.")
				return {"CANCELLED"}
			bpy.ops.wm.url_open(url=url)
			return {"FINISHED"}

	CLASSES = (FACEOFF_AddonPreferences, FACEOFF_OT_pref_reset, FACEOFF_OT_reset_defaults, FACEOFF_OT_prefs_from_scene,
	           FACEOFF_OT_check_requirements, FACEOFF_OT_open_defaults, FACEOFF_OT_open_settings_folder,
	           FACEOFF_OT_settings_export, FACEOFF_OT_settings_import, FACEOFF_OT_open_manual)


def manual_url(section=""):
	"""The address the Manual button opens. The Manual address of the preferences when one is set; otherwise the local
	docs/manual index as a file address (pathlib's as_uri), at the page of a help section when `section` names one
	(docs/manual/_sections.json). "" when no manual is found. The local copy is looked for beside the add-on's code and
	one folder above it (a source checkout). A local page is a .md file, which the browser shows as text, so the
	address ends in the page and its heading."""
	import pathlib
	web = (get("manual_url") or "").strip()
	here = pathlib.Path(__file__).resolve().parent
	page = ""
	if section:
		for root in (here, here.parent):
			try:
				with open(root / "docs" / "manual" / "_sections.json", encoding="utf-8") as f:
					page = json.load(f).get(section, "")
				break
			except (OSError, ValueError):
				continue
	if web:
		return web.rstrip("/") + ("/" + page.split("#")[0].replace(".md", "") if page else "")
	for root in (here / "docs" / "manual", here.parent / "docs" / "manual"):
		index = root / "index.md"
		if index.is_file():
			target = root / page.split("#")[0] if page else index
			if not target.is_file():
				target = index
			return target.as_uri() + ("#" + page.split("#")[1] if "#" in page else "")
	return ""


def preferences(context=None):
	"""The add-on's Preferences object, or None."""
	if bpy is None:
		return None
	try:
		return (context or bpy.context).preferences.addons[_ADDON_ID].preferences
	except (KeyError, AttributeError):
		return None


def from_scene(scene):
	"""The defaults this scene's own settings give: every row of the table that names a property of scene.faceoff_look
	(`scene_key`), the texture size, and the head's default focal length and expression stiffness. {name: value}, for
	set_values()."""
	out = {}
	look = getattr(scene, "faceoff_look", None)
	if look is not None:
		for k, spec in S.SPEC.items():
			key = spec.get("scene_key")
			if not key or not hasattr(look, key):
				continue
			v, t = getattr(look, key), spec["type"]
			out[k] = (list(v)[:3] if t == "colour" else int(round(v)) if t == "int" else float(v) if t == "float"
			          else bool(v) if t == "bool" else str(v))
	tex = getattr(scene, "faceoff_tex", None)
	if tex is not None:
		out["texture_size"] = int(tex.width)
	try:
		from . import ui
		s = ui._state["session"]
		if s:
			out["default_focal"] = float(s["settings"].get("default_focal_35mm", DEFAULTS["default_focal"]))
			out["expressions_rigidity"] = float(s["settings"].get("expression_rigidity", DEFAULTS["expressions_rigidity"]))
	except (ImportError, AttributeError, KeyError):
		pass
	return out


def sync_to_preferences(context=None):
	"""Copy the saved defaults into the Preferences page's fields (without writing the file again)."""
	p = preferences(context)
	if p is None:
		return
	_sync["on"] = True
	try:
		for k, v in load().items():
			try:
				setattr(p, k, v)
			except Exception:
				pass
	finally:
		_sync["on"] = False


def register():
	if bpy is None:
		return
	from . import ui_presets
	ui_presets.register()
	for c in CLASSES:
		bpy.utils.register_class(c)
	load(force=True)
	apply_python()
	sync_to_preferences()


def unregister():
	release_python()
	if bpy is None:
		return
	for c in reversed(CLASSES):
		try:
			bpy.utils.unregister_class(c)
		except RuntimeError:
			pass
	from . import ui_presets
	ui_presets.unregister()
