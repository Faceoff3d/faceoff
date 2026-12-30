# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off preset menus (P11-02): the menu, "Save as preset" and "Remove" for fit, texture, appearance and export,
on the service in presets.py.

	draw_menu(layout, kind)       a preset menu button (the "preset" icon) for kind in presets.KINDS
	faceoff.preset_load           put a preset's values into the defaults, and into the open scene where that is possible
	faceoff.preset_save           keep the current values as a preset (asks for a name)
	faceoff.preset_remove         delete one of your presets (a ready-made one cannot be removed)

What "current values" and "load" mean for each kind:
	appearance  the look of the net and pins (scene.faceoff_look); loading sets them in the scene and in the defaults
	fit         expression stiffness, default focal length, focal estimate; loading sets the open head's settings and the defaults
	texture     the texture size; loading sets the open texture's size and the defaults
	export      the Export panel's choices (target, what goes in, textures, eyes, hair) and the output folder; loading
	            puts them into the panel. `cli.py export --preset <name>` uses one too
Appearance keeps Blender's own preset menu in the Appearance header; `sync_blender_appearance`
copies the files of that menu into this service, so they travel in the settings zip.
"""
import os

import bpy

from . import presets
from . import prefs
from . import settings_store as S

PREFS_KINDS = presets.KINDS
LABELS = {"appearance": "Appearance", "fit": "Fit", "texture": "Texture", "export": "Export"}


def _keys(kind):
	"""The settings-table keys a preset of this kind holds."""
	if kind == "appearance":
		return [k for k, v in S.SPEC.items() if v.get("scene_key") and k in S.SPEC and v["group"] == "heads"]
	if kind == "fit":
		return [k for k, v in S.SPEC.items() if v["kind"] == "fit"]
	if kind == "texture":
		return [k for k, v in S.SPEC.items() if v["kind"] == "texture"]
	return []


def current_values(kind, context):
	"""The values to keep as a preset of this kind, from the open scene (or from the defaults when nothing is open)."""
	if kind == "export":
		scene = context.scene
		if hasattr(scene, "faceoff_export_preset"):          # the Export panel's choices and folder
			from . import ui_export
			return {**ui_export.panel_values(scene), "output_dir": scene.faceoff_export_dir}
		return {"output_dir": prefs.get("output_dir")}
	scene_values = prefs.from_scene(context.scene)
	out = {}
	for k in _keys(kind):
		out[k] = scene_values.get(k, prefs.get(k))
	return out


def apply_values(kind, values, context):
	"""Load a preset: the defaults take the values, and so does the open scene. Returns the names that were set."""
	if kind == "export" and hasattr(context.scene, "faceoff_export_preset"):
		from . import ui_export
		ui_export.set_panel_values(context.scene, values)
		# the preset's folder is the Export panel's. The Output folder preference is left alone: it says where the files of
		# every new session go, and loading an export preset sent them all to that preset's folder from then on
		return sorted(values)
	good = {k: v for k, v in values.items() if k in S.SPEC}
	if "scheme" in good:
		# a colour scheme brings its two colours, in the defaults as well as in the scene: a ready-made "Red net"
		# holds only the scheme, and the defaults were left saying Red with the colours of the scheme before (a new
		# head then started with a net in the old colours)
		try:
			from . import appearance as AP
			base, feature = AP.SCHEMES[good["scheme"]]
			good.setdefault("base_color", list(base))
			good.setdefault("feature_color", list(feature))
		except (ImportError, KeyError, TypeError, ValueError):
			pass
	prefs.set_values(**good)
	prefs.sync_to_preferences(context)
	scene = context.scene
	if kind == "appearance":
		look = getattr(scene, "faceoff_look", None)
		if look is not None:
			order = sorted(good, key=lambda k: k != "scheme")          # the scheme first: it sets the two colours
			for k in order:
				key = S.SPEC[k].get("scene_key")
				if key and hasattr(look, key):
					v = good[k]
					setattr(look, key, tuple(v) if isinstance(v, list) else v)
	elif kind == "fit":
		try:
			from . import engine as E
			from . import ui
			s = ui.session()
			if s:
				if "expressions_rigidity" in good:
					s["settings"]["expression_rigidity"] = float(good["expressions_rigidity"])
				if "default_focal" in good:
					s["settings"]["default_focal_35mm"] = float(good["default_focal"])
				E.save(s)
		except Exception:
			pass
	elif kind == "texture" and "texture_size" in good:
		tex = getattr(scene, "faceoff_tex", None)
		if tex is not None:
			try:
				tex.width = tex.height = int(good["texture_size"])
			except Exception:
				pass
	return sorted(good)


def sync_blender_appearance():
	"""Copy the appearance presets made with Blender's own menu (small .py files in the user's presets folder) into the
	service, for those that are not there yet. Nothing in those files is run (presets.from_blender_preset only reads
	them). Returns how many were copied."""
	from . import ui_appearance
	folder = bpy.utils.user_resource("SCRIPTS", path=os.path.join("presets", *ui_appearance.PRESET_FOLDER.split("/")))
	count = 0
	try:
		files = sorted(f for f in os.listdir(folder) if f.endswith(".py"))
	except OSError:
		return 0
	for f in files:
		name = os.path.splitext(f)[0]
		if name in presets.names("appearance"):
			continue
		try:
			with open(os.path.join(folder, f), encoding="utf-8") as fh:
				values = presets.from_blender_preset(fh.read())
			look_keys = {S.SPEC[k]["scene_key"]: k for k in _keys("appearance")}
			mapped = {look_keys[k]: v for k, v in values.items() if k in look_keys}
			presets.save("appearance", name, mapped)
			count += 1
		except (OSError, ValueError):
			continue
	return count


class FACEOFF_OT_preset_load(bpy.types.Operator):
	"""Use this preset"""
	bl_idname = "faceoff.preset_load"
	bl_label = "Use preset"
	bl_options = {"REGISTER", "UNDO"}
	kind: bpy.props.StringProperty()
	name: bpy.props.StringProperty()

	def execute(self, context):
		try:
			values = presets.load(self.kind, self.name)
		except (OSError, ValueError, KeyError) as e:
			self.report({"ERROR"}, f"The preset cannot be used: {e}")
			return {"CANCELLED"}
		done = apply_values(self.kind, values, context)
		self.report({"INFO"}, f"Preset {self.name}: " + (", ".join(done) if done else "stored values only"))
		return {"FINISHED"}


class FACEOFF_OT_preset_save(bpy.types.Operator):
	"""Keep the current values as a preset"""
	bl_idname = "faceoff.preset_save"
	bl_label = "Save as preset"
	bl_options = {"REGISTER"}
	kind: bpy.props.StringProperty()
	name: bpy.props.StringProperty(name="Name", default="My preset")

	def invoke(self, context, event):
		return context.window_manager.invoke_props_dialog(self, confirm_text="Save")

	def execute(self, context):
		try:
			presets.save(self.kind, self.name, current_values(self.kind, context))
		except (OSError, ValueError, KeyError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		self.report({"INFO"}, f"Preset {self.name.strip()} saved.")
		return {"FINISHED"}


class FACEOFF_OT_preset_remove(bpy.types.Operator):
	"""Delete this preset of yours"""
	bl_idname = "faceoff.preset_remove"
	bl_label = "Remove preset"
	bl_options = {"REGISTER"}
	kind: bpy.props.StringProperty()
	name: bpy.props.StringProperty()

	def execute(self, context):
		try:
			presets.remove(self.kind, self.name)
		except (OSError, ValueError, KeyError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return {"FINISHED"}


def _menu_class(kind):
	def draw(self, context):
		lay = self.layout
		for name in presets.names(kind):
			op = lay.operator("faceoff.preset_load", text=name)
			op.kind, op.name = kind, name
		lay.separator()
		lay.operator("faceoff.preset_save", text="Save as preset...", icon="ADD").kind = kind
		mine = presets.user_names(kind)
		if mine:
			lay.separator()
			lay.label(text="Remove")
			for name in mine:
				op = lay.operator("faceoff.preset_remove", text=name, icon="REMOVE")
				op.kind, op.name = kind, name
	return type(f"FACEOFF_MT_preset_{kind}", (bpy.types.Menu,),
	            {"__module__": __name__, "bl_idname": f"FACEOFF_MT_preset_{kind}", "bl_label": f"{LABELS[kind]} presets", "draw": draw})


MENUS = {kind: _menu_class(kind) for kind in PREFS_KINDS}


def draw_menu(layout, kind, text=""):
	"""The preset button of a kind: a menu with the presets, Save as preset and Remove."""
	layout.menu(MENUS[kind].__name__, text=text or LABELS[kind], icon="PRESET")


CLASSES = (FACEOFF_OT_preset_load, FACEOFF_OT_preset_save, FACEOFF_OT_preset_remove) + tuple(MENUS.values())


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)


def unregister():
	for c in reversed(CLASSES):
		try:
			bpy.utils.unregister_class(c)
		except RuntimeError:
			pass
