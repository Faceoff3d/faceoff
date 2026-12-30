# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Masks, game texture and extra maps (phase 3): what goes with the clean texture and what is made from it.

A sub-panel of the Texture settings panel. The clean-up settings themselves (Clean texture, Skin only, Remove
lighting, Fill from, the UV layout) are in that panel, with every other texture option (ui_texture.py); they
live in the session's "texture_settings". This panel's own values are kept on the scene, not in the session.

  Photo masks     Show mask, Edit mask (paint a copy: white keeps, black removes), Use automatic mask
  Game texture    Size, Painted shading, Sharpen, Colours; Make game texture; Prepare for repaint;
                  Use repainted texture
  Extra maps      Normal map strength, Roughness map; Make extra maps; show with or without
"""
import os
import shutil

import bpy

from .ui_text import HelpHeader
from bpy_extras.io_utils import ImportHelper

from . import engine as E
from . import texture_out as TO


def _ui():
	from . import ui
	return ui


class FaceOffCleanProps(bpy.types.PropertyGroup):
	game_size: bpy.props.EnumProperty(name="Size", items=[(str(n), str(n), f"{n} pixels wide") for n in TO.GAME_SIZES], default="1024")
	game_shading: bpy.props.FloatProperty(name="Painted shading", default=0.3, min=0.0, max=1.0,
	                                      description="Soft shade painted into the game texture (eye sockets, beside the nose, under the lip, along the jaw). Keep it low if the game lights the head too")
	game_sharpen: bpy.props.FloatProperty(name="Sharpen", default=0.3, min=0.0, max=1.0,
	                                      description="Keeps lash lines and brows readable at small sizes")
	game_colours: bpy.props.EnumProperty(name="Colours", items=[("0", "Full", "Full colour"), ("256", "256", "A 256-colour palette look")], default="0")
	normal_strength: bpy.props.FloatProperty(name="Normal map", default=0.4, min=0.0, max=1.0,
	                                         description="Strength of the fine relief. It is read from the skin's light and dark, not measured, so keep it low")
	roughness: bpy.props.BoolProperty(name="Roughness map", default=True, description="Lips and nose smoother, cheeks rougher, brows roughest")


# ---------------------------------------------------------------- photo masks
def cut_out_mask(view):
	"""The automatic mask of a photo without a face: fit_noface.skin_mask made it beside the photo's cut-out, and
	the bake reads it as the photo's "mask_override" (such a photo is not baked without one). None for other photos."""
	info = view.get("outline")
	if view.get("cam_source") not in ("outline", "hint") or not isinstance(info, dict) or not info.get("mask"):
		return None
	path = os.path.join(os.path.dirname(info["mask"]), f"skin_{view['name']}.png")
	return path if os.path.exists(path) else None


def painted(view):
	"""Whether the photo is baked through a mask the user painted (not the automatic one of a photo without a face)."""
	return bool(view.get("mask_override")) and not view.get("mask_auto")


def mask_paths(s, view):
	"""(automatic mask, painted copy) for a photo: both in <session folder>/masks, but for the automatic mask of a
	photo without a face (cut_out_mask)."""
	folder = os.path.join(s.get("out_dir") or os.path.dirname(view["path"]), "masks")
	return cut_out_mask(view) or os.path.join(folder, f"{view['name']}_skin.png"), os.path.join(folder, f"{view['name']}_skin_edit.png")


def edit_mask(s, view):
	"""Make (or find) the painted copy of a photo's skin mask and name it in the session. Returns its path."""
	auto, edit = mask_paths(s, view)
	if not os.path.exists(edit):
		if not os.path.exists(auto):
			raise RuntimeError("Make the texture once first: the automatic mask is saved then.")
		os.makedirs(os.path.dirname(edit), exist_ok=True)
		shutil.copyfile(auto, edit)
	view["mask_override"] = edit
	view.pop("mask_auto", None)       # the user's own now: the next fit must not put the automatic one back over it
	return edit


def automatic_mask(view):
	"""Go back to the automatic mask."""
	auto = cut_out_mask(view)
	view["mask_override"] = auto or ""
	if auto:
		view["mask_auto"] = True
	else:
		view.pop("mask_auto", None)


def _show_image(context, path, paint=False):
	img = bpy.data.images.load(path, check_existing=True)
	img.reload()
	for area in (context.screen.areas if context.screen else ()):
		if area.type == "IMAGE_EDITOR":
			area.spaces.active.image = img
			if paint:
				area.spaces.active.ui_mode = "PAINT"
			return True
	return False


class _Op:
	@classmethod
	def poll(cls, context):
		return not _ui().busy() and _ui().session() is not None


class _TextureOp(_Op):
	@classmethod
	def poll(cls, context):
		s = _ui().session()
		return not _ui().busy() and bool(s and s.get("texture") and os.path.exists(s["texture"]))


class FACEOFF_OT_mask_edit(_Op, bpy.types.Operator):
	"""Paint this photo's skin mask: a copy opens in an Image Editor (white keeps, black removes). Save the picture, then make the texture again"""
	bl_idname = "faceoff.mask_edit"
	bl_label = "Face-Off: edit mask"
	bl_options = {"REGISTER", "UNDO"}
	automatic: bpy.props.BoolProperty(default=False)

	def execute(self, context):
		ui = _ui()
		s = ui.session()
		v = ui.active_view(context)
		if v is None:
			self.report({"ERROR"}, "Choose a photo first.")
			return {"CANCELLED"}
		if self.automatic:
			automatic_mask(v)
			ui.refresh(context, f"Photo {v['name']}: the automatic mask is used again.")
			return {"FINISHED"}
		try:
			path = edit_mask(s, v)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		shown = _show_image(context, path, paint=True)
		ui.refresh(context, f"Mask of photo {v['name']}: paint it" + (" in the Image Editor" if shown else " (open an Image Editor to see it)")
		           + ", save the picture, then make the texture again.")
		return {"FINISHED"}


class FACEOFF_OT_mask_show(_Op, bpy.types.Operator):
	"""Show this photo's skin mask, or where each part of the texture came from, in an Image Editor"""
	bl_idname = "faceoff.mask_show"
	bl_label = "Face-Off: show mask"
	what: bpy.props.EnumProperty(items=[("mask", "Mask", ""), ("sources", "Sources", "")], default="mask")

	def execute(self, context):
		ui = _ui()
		s = ui.session()
		if self.what == "sources":
			path = (s.get("texture") or "")[:-4] + "_sources.png"
		else:
			v = ui.active_view(context)
			if v is None:
				self.report({"ERROR"}, "Choose a photo first.")
				return {"CANCELLED"}
			auto, edit = mask_paths(s, v)
			path = edit if painted(v) and os.path.exists(edit) else auto
		if not os.path.exists(path):
			self.report({"ERROR"}, "Make the texture first.")
			return {"CANCELLED"}
		if not _show_image(context, path):
			self.report({"INFO"}, "Open an Image Editor to see it: " + path)
		context.scene.faceoff_status = ("Sources: green photo, blue mirror, orange filled, grey old texture." if self.what == "sources"
		                                else "Mask: white is used for the skin, black is left out.")
		return {"FINISHED"}


# ---------------------------------------------------------------- game texture, repaint, extra maps
def _run(op, context, job, message, undo):
	ui = _ui()

	def done(ctx, job):
		ui.refresh(ctx, message(job.data["report"]))
		ui.undo_step(undo)
	state = ui.run_job(context, job, done)
	if state is not None and state != "done":
		op.report({"ERROR"} if state == "failed" else {"INFO"}, context.scene.faceoff_status)
		return {"CANCELLED"}
	return {"FINISHED"}


class FACEOFF_OT_game_texture(_TextureOp, bpy.types.Operator):
	"""Make a game texture from the made texture (a new picture file) and show it on the head"""
	bl_idname = "faceoff.game_texture"
	bl_label = "Face-Off: make game texture"
	bl_options = {"REGISTER"}       # its undo step is made when the job ends

	def execute(self, context):
		p = context.scene.faceoff_clean
		try:
			job = TO.game_texture_job(_ui().session(), int(p.game_size), p.game_shading, p.game_sharpen, int(p.game_colours))
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return _run(self, context, job, lambda r: f"Game texture made: {r['size'][0]} x {r['size'][1]}, {os.path.basename(r['out'])}", "make game texture")


class FACEOFF_OT_extra_maps(_TextureOp, bpy.types.Operator):
	"""Make a normal map and a roughness map for the made texture (new picture files) and connect them to the head's material copy"""
	bl_idname = "faceoff.extra_maps"
	bl_label = "Face-Off: make extra maps"
	bl_options = {"REGISTER"}

	def execute(self, context):
		p = context.scene.faceoff_clean
		try:
			job = TO.extra_maps_job(_ui().session(), p.normal_strength, normal=p.normal_strength > 0, roughness=p.roughness)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return _run(self, context, job, lambda r: "Extra maps made: " + os.path.basename(r["normal"]) + ", " + os.path.basename(r["roughness"]), "make extra maps")


class FACEOFF_OT_extra_maps_show(_TextureOp, bpy.types.Operator):
	"""Show the head with or without its normal and roughness maps"""
	bl_idname = "faceoff.extra_maps_show"
	bl_label = "Face-Off: show extra maps"
	bl_options = {"REGISTER", "UNDO"}
	on: bpy.props.BoolProperty(default=True)

	def execute(self, context):
		if not TO.show_extra_maps(_ui().session(), self.on):
			self.report({"ERROR"}, "Make the extra maps first.")
			return {"CANCELLED"}
		context.scene.faceoff_status = "Extra maps shown." if self.on else "Extra maps hidden."
		return {"FINISHED"}


class FACEOFF_OT_prepare_repaint(_TextureOp, bpy.types.Operator):
	"""Write a hand-off folder (texture, UV outline, seam guide, the commands to run) for a repaint of the face outside Face-Off"""
	bl_idname = "faceoff.prepare_repaint"
	bl_label = "Face-Off: prepare for repaint"

	def execute(self, context):
		s = _ui().session()
		try:
			rep = TO.prepare_repaint(s, os.path.join(os.path.dirname(s["texture"]), "repaint"))
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		context.scene.faceoff_status = "Repaint folder written. Read README.txt in " + rep["folder"]
		return {"FINISHED"}


class FACEOFF_OT_use_repainted(_Op, bpy.types.Operator, ImportHelper):
	"""Choose a picture (a repainted texture) and show it on a copy of the head's material"""
	bl_idname = "faceoff.use_repainted"
	bl_label = "Use repainted texture"
	bl_options = {"REGISTER", "UNDO"}
	filter_glob: bpy.props.StringProperty(default="*.png;*.jpg;*.jpeg", options={"HIDDEN"})

	def execute(self, context):
		try:
			mat = TO.use_texture(_ui().session(), self.filepath)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		_ui().refresh(context, f"{os.path.basename(self.filepath)} is shown on {mat}. The original material is kept.")
		return {"FINISHED"}


# ---------------------------------------------------------------- the panel
class FACEOFF_PT_texture_clean(HelpHeader, bpy.types.Panel):
	bl_label = "Masks, game texture and maps"
	bl_idname = "FACEOFF_PT_texture_clean"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_texture"
	bl_options = {"DEFAULT_CLOSED"}
	help_section = "texture_clean"

	@classmethod
	def poll(cls, context):
		return context.window_manager.faceoff_on

	def draw(self, context):
		lay = self.layout
		p = context.scene.faceoff_clean
		ui = _ui()
		s = ui.session()
		v = ui.active_view(context) if s else None
		box = lay.box()
		box.label(text="Photo mask" + (f": {v['name']}" + (" (painted)" if painted(v) else "") if v else ""), icon="MOD_MASK")
		row = box.row(align=True)
		row.operator("faceoff.mask_show", text="Show").what = "mask"
		row.operator("faceoff.mask_edit", text="Edit").automatic = False
		row.operator("faceoff.mask_edit", text="Automatic").automatic = True
		box.operator("faceoff.mask_show", text="Show where the texture came from").what = "sources"
		box = lay.box()
		box.label(text="Game texture", icon="IMAGE_DATA")
		row = box.row(align=True)
		row.prop(p, "game_size", text="")
		row.prop(p, "game_colours", text="")
		box.prop(p, "game_shading", slider=True)
		box.prop(p, "game_sharpen", slider=True)
		box.operator("faceoff.game_texture", text="Make game texture", icon="RENDER_STILL")
		col = box.column(align=True)                # one per row: side by side they are cut off at the usual width
		col.operator("faceoff.prepare_repaint", text="Prepare for repaint")
		col.operator("faceoff.use_repainted", text="Use repainted texture")
		box = lay.box()
		box.label(text="Extra maps", icon="NORMALS_FACE")
		box.prop(p, "normal_strength", slider=True)
		box.prop(p, "roughness")
		box.operator("faceoff.extra_maps", text="Make extra maps")
		row = box.row(align=True)
		row.operator("faceoff.extra_maps_show", text="With maps").on = True
		row.operator("faceoff.extra_maps_show", text="Without").on = False


CLASSES = (FaceOffCleanProps, FACEOFF_OT_mask_edit, FACEOFF_OT_mask_show, FACEOFF_OT_game_texture, FACEOFF_OT_extra_maps,
           FACEOFF_OT_extra_maps_show, FACEOFF_OT_prepare_repaint, FACEOFF_OT_use_repainted, FACEOFF_PT_texture_clean)


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.Scene.faceoff_clean = bpy.props.PointerProperty(type=FaceOffCleanProps)


def unregister():
	del bpy.types.Scene.faceoff_clean
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
