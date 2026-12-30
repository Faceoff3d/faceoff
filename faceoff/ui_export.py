# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Panel section 7, Export (P5): pick a target, name the character, press Export. Also "FBX for games" with its own
file dialog (the options Blender's FBX exporter has, set the way the usual "FBX for games" sets them) and File >
Export > Face-Off character. All of them run faceoff/export_core.py on temporary copies; the scene is not changed.

register() / unregister() are called from ui.py (one line each).
"""
import os

import bpy
from bpy_extras.io_utils import ExportHelper

from . import export_core as X
from . import export_presets as P
from . import ui_text as T


def _session():
	from . import ui
	return ui.session()


def _default_dir(s):
	base = (s or {}).get("out_dir") or (os.path.dirname(bpy.data.filepath) if bpy.data.filepath else bpy.app.tempdir)
	return os.path.join(base, "export")


def _name_default(s):
	# as it is: the export itself makes it safe for files and says so when letters had to go
	return os.path.basename(os.path.dirname((s or {}).get("file") or "")) or (s or {}).get("head") or "Character"


def panel_values(sc):
	"""The panel's choices, as an export preset holds them (export_presets.PRESET_KEYS)."""
	lods = sc.faceoff_export_hair_lods
	return {"preset": sc.faceoff_export_preset, "expressions": sc.faceoff_export_expressions,
	        "clips": sc.faceoff_export_clips, "textures": sc.faceoff_export_textures, "verify": sc.faceoff_export_verify,
	        "texture_size": int(sc.faceoff_export_size), "jpeg": sc.faceoff_export_jpeg,
	        "eye_movement": "" if sc.faceoff_export_eyes == "auto" else sc.faceoff_export_eyes,
	        "hair_lods": None if lods == "auto" else lods == "on", "godot_check": sc.faceoff_export_godot_check,
	        "per_expression": sc.faceoff_export_per_expression, "eye_details": sc.faceoff_export_eye_details,
	        "eye_texture_size": int(sc.faceoff_export_eye_size), "scripts": sc.faceoff_export_scripts}


def set_panel_values(sc, values):
	"""Put a preset's values into the panel; what it does not hold stays."""
	for key, prop in (("preset", "preset"), ("expressions", "expressions"), ("clips", "clips"), ("textures", "textures"),
	                  ("verify", "verify"), ("jpeg", "jpeg"), ("godot_check", "godot_check"),
	                  ("per_expression", "per_expression"), ("eye_details", "eye_details"), ("scripts", "scripts")):
		if key in values and (key != "preset" or values[key] in P.PRESETS):
			setattr(sc, "faceoff_export_" + prop, values[key])
	if values.get("texture_size") in (0, 512, 1024, 2048, 4096):
		sc.faceoff_export_size = str(values["texture_size"])
	if values.get("eye_texture_size") in (256, 512, 1024, 2048):
		sc.faceoff_export_eye_size = str(values["eye_texture_size"])
	if values.get("eye_movement") in ("", "bones", "shapes"):
		sc.faceoff_export_eyes = values["eye_movement"] or "auto"
	if "hair_lods" in values:
		sc.faceoff_export_hair_lods = "auto" if values["hair_lods"] is None else "on" if values["hair_lods"] else "off"
	if values.get("output_dir"):
		sc.faceoff_export_dir = values["output_dir"]


def _run(operator, context, out_dir, name, values, options=None):
	s = _session()
	if not s:
		operator.report({"ERROR"}, "There is no Face-Off session yet. Add a head and photos first.")
		return {"CANCELLED"}
	job = P.job_from_values(values, name=name or _name_default(s), out_dir=bpy.path.abspath(out_dir) or _default_dir(s))
	job.options.update(options or {})
	context.scene.faceoff_export_warnings = ""
	try:
		res = X.run(s, job)
	except Exception as e:                     # clean-up already happened in the core
		# the line under the buttons must not keep saying that the export before this one went well; Blender's own
		# writers fail with a whole traceback, of which the last line that is not a "Location:" says why
		why = [t for t in str(e).splitlines() if t.strip() and not t.startswith("Location:")]
		context.scene.faceoff_export_status = f"Export failed: {why[-1].strip() if why else type(e).__name__}"
		operator.report({"ERROR"}, f"Export failed: {e}")
		return {"CANCELLED"}
	context.scene.faceoff_export_status = res.message
	# the result box: what failed the check first, then the warnings
	context.scene.faceoff_export_warnings = "\n".join(((res.checks or {}).get("problems", []) + res.warnings)[:6])
	if not res.ok:
		operator.report({"ERROR"}, res.message)
		return {"CANCELLED"}
	operator.report({"WARNING"} if res.warnings or (res.checks and res.checks.get("ok") is False) else {"INFO"}, res.message)
	return {"FINISHED"}


class FACEOFF_OT_export(bpy.types.Operator):
	"""Export the fitted character for a game engine or another program; nothing in this file changes"""
	bl_idname = "faceoff.export"
	bl_label = "Export"
	bl_options = {"REGISTER"}

	preset: bpy.props.StringProperty(options={"SKIP_SAVE"})

	def execute(self, context):
		sc = context.scene
		values = panel_values(sc)
		values["preset"] = self.preset or values["preset"]
		return _run(self, context, sc.faceoff_export_dir, sc.faceoff_export_name, values,
		            {"engine": bpy.path.abspath(sc.faceoff_export_engine)} if values["preset"] == "metahuman" else None)


class FACEOFF_OT_export_fbx_games(bpy.types.Operator, ExportHelper):
	"""Export the fitted head with all expressions as an FBX file for games"""
	bl_idname = "faceoff.export_fbx_games"
	bl_label = "FBX for games"
	filename_ext = ".fbx"
	filter_glob: bpy.props.StringProperty(default="*.fbx", options={"HIDDEN"})
	smoothing: bpy.props.EnumProperty(name="Smoothing", items=[("FACE", "Face", ""), ("EDGE", "Edge", ""), ("OFF", "Normals only", "")],
	                                  default="FACE")
	leaf_bones: bpy.props.BoolProperty(name="Add leaf bones", default=False)
	apply_transform: bpy.props.BoolProperty(name="Apply transform", default=True,
	                                        description="Bake the axis change into the mesh. Off automatically when the file has bones")
	forward: bpy.props.EnumProperty(name="Forward", items=[(a, a, "") for a in ("X", "Y", "Z", "-X", "-Y", "-Z")], default="-Z")
	up: bpy.props.EnumProperty(name="Up", items=[(a, a, "") for a in ("X", "Y", "Z", "-X", "-Y", "-Z")], default="Y")
	clips: bpy.props.BoolProperty(name="Face clips", default=False)
	textures: bpy.props.BoolProperty(name="Textures", default=True)

	def invoke(self, context, event):
		self.filepath = os.path.join(bpy.path.abspath(context.scene.faceoff_export_dir) or _default_dir(_session()),
		                             (context.scene.faceoff_export_name or _name_default(_session())) + ".fbx")
		return ExportHelper.invoke(self, context, event)

	def execute(self, context):
		path = bpy.path.abspath(self.filepath)
		opts = {"fbx": {"mesh_smooth_type": self.smoothing, "add_leaf_bones": self.leaf_bones, "axis_forward": self.forward,
		                "axis_up": self.up, "bake_space_transform": self.apply_transform}}
		values = {"preset": "fbx_games", "clips": self.clips, "textures": self.textures, "verify": False}
		return _run(self, context, os.path.dirname(path), os.path.splitext(os.path.basename(path))[0], values, opts)


def _menu(self, context):
	self.layout.operator("faceoff.export_fbx_games", text="Face-Off character (.fbx)")


class FACEOFF_PT_export(T.HelpHeader, bpy.types.Panel):
	help_section = "export"
	bl_label = "7  Export"
	bl_idname = "FACEOFF_PT_export"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	bl_options = {"DEFAULT_CLOSED"}

	def draw(self, context):
		sc = context.scene
		lay = self.layout
		lay.prop(sc, "faceoff_export_preset", text="")
		note = P.PRESETS.get(sc.faceoff_export_preset, {}).get("note")
		if note:
			T.note(lay, note, context=context)          # wrapped: a label alone is cut off at the sidebar's width
		lay.prop(sc, "faceoff_export_name", text="Name")
		lay.prop(sc, "faceoff_export_dir", text="Folder")
		if sc.faceoff_export_preset == "metahuman":
			lay.prop(sc, "faceoff_export_engine", text="Engine")
			col = lay.column(align=True)
			col.prop(sc, "faceoff_export_textures")
		else:
			col = lay.column(align=True)
			col.prop(sc, "faceoff_export_expressions")
			col.prop(sc, "faceoff_export_clips")
			col.prop(sc, "faceoff_export_textures")
			col.prop(sc, "faceoff_export_verify")
			target = P.PRESETS.get(sc.faceoff_export_preset, {}).get("target")
			if target == "obj":
				col.prop(sc, "faceoff_export_per_expression")
			if target in ("godot", "glb", "fbx", "unreal_fbx") and sc.faceoff_export_verify:
				col.prop(sc, "faceoff_export_godot_check")
			if sc.faceoff_export_textures:
				row = lay.row(align=True)
				row.prop(sc, "faceoff_export_size", text="")
				row.prop(sc, "faceoff_export_jpeg", toggle=True)
			if target != "obj":
				lay.prop(sc, "faceoff_export_eyes", text="Eyes")
				row = lay.row(align=True)
				row.prop(sc, "faceoff_export_eye_details", toggle=True)
				row.prop(sc, "faceoff_export_eye_size", text="")
				lay.prop(sc, "faceoff_export_hair_lods", text="Hair levels")
			if target == "godot":
				lay.prop(sc, "faceoff_export_scripts")
			from . import ui_presets
			ui_presets.draw_menu(lay, "export", "Your settings")
		row = lay.row(align=True)
		row.scale_y = 1.4
		row.operator("faceoff.export", text="Export", icon="EXPORT")
		lay.operator("faceoff.export_fbx_games", text="FBX for games...", icon="FILE_3D")
		if sc.faceoff_export_status:
			T.note(lay, sc.faceoff_export_status, context=context)
			for line in sc.faceoff_export_warnings.splitlines():
				T.note(lay, line, context=context)


CLASSES = (FACEOFF_OT_export, FACEOFF_OT_export_fbx_games, FACEOFF_PT_export)


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	S = bpy.types.Scene
	items = [(k, v["label"], v["note"]) for k, v in P.PRESETS.items()]
	S.faceoff_export_preset = bpy.props.EnumProperty(name="Target", items=items, default="godot4")
	S.faceoff_export_name = bpy.props.StringProperty(name="Name", description="Character name: the file and part names start with it")
	S.faceoff_export_dir = bpy.props.StringProperty(name="Folder", subtype="DIR_PATH", description="Where the files go (empty: an export folder beside the session)")
	S.faceoff_export_expressions = bpy.props.BoolProperty(name="52 expressions", default=True)
	S.faceoff_export_clips = bpy.props.BoolProperty(name="Face clips", default=False, description="Add three short face clips (blink, smile, talk)")
	S.faceoff_export_textures = bpy.props.BoolProperty(name="Textures", default=True)
	S.faceoff_export_verify = bpy.props.BoolProperty(name="Check the files after", default=True,
	                                                 description="Open the files again in a separate Blender and compare the shape (a few seconds)")
	S.faceoff_export_status = bpy.props.StringProperty()
	S.faceoff_export_warnings = bpy.props.StringProperty()
	S.faceoff_export_size = bpy.props.EnumProperty(name="Texture size", default="0", items=[
		("0", "Keep the size", "Textures as they are"), ("4096", "4096", ""), ("2048", "2048", ""), ("1024", "1024", ""),
		("512", "512", "")])
	S.faceoff_export_jpeg = bpy.props.BoolProperty(name="JPEG", description="Colour textures as JPEG (those with transparency stay PNG)")
	S.faceoff_export_eyes = bpy.props.EnumProperty(name="Eyes", default="auto", items=[
		("auto", "The target's way", "Bones for Godot and Unreal, eyeLook shapes elsewhere"), ("bones", "Bones", ""),
		("shapes", "eyeLook shapes", "")])
	S.faceoff_export_hair_lods = bpy.props.EnumProperty(name="Hair levels", default="auto", items=[
		("auto", "The target's way", "Three levels of detail for Godot and Unreal FBX"), ("on", "Three levels", ""),
		("off", "As shown", "")])
	S.faceoff_export_eye_details = bpy.props.BoolProperty(name="Eye details", default=True,
	                                                      description="Lashes, lid edges and linings; for Godot the eye shadow and tear line too")
	S.faceoff_export_eye_size = bpy.props.EnumProperty(name="Iris picture", default="512", description="Width of the picture both irises share", items=[
		(str(n), f"Iris {n}", "") for n in (256, 512, 1024, 2048)])
	S.faceoff_export_scripts = bpy.props.BoolProperty(name="Godot eye and import scripts", default=True,
	                                                  description="Also write the scripts and shaders that move the eyes and set up the materials in Godot")
	S.faceoff_export_godot_check = bpy.props.BoolProperty(name="Check in Godot too", description="Also import the GLB or FBX in Godot 4 and compare (needs Godot; about 10 seconds)")
	S.faceoff_export_per_expression = bpy.props.BoolProperty(name="One OBJ per expression")
	S.faceoff_export_engine = bpy.props.StringProperty(name="Engine", subtype="DIR_PATH", description="The Unreal Engine 5.8 folder, UE_5.8 inside Epic Games (empty: found by itself)")
	bpy.types.TOPBAR_MT_file_export.append(_menu)


def unregister():
	bpy.types.TOPBAR_MT_file_export.remove(_menu)
	for p in ("preset", "name", "dir", "expressions", "clips", "textures", "verify", "status", "engine", "warnings",
	          "size", "jpeg", "eyes", "hair_lods", "godot_check", "per_expression", "eye_details", "eye_size", "scripts"):
		delattr(bpy.types.Scene, "faceoff_export_" + p)
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
