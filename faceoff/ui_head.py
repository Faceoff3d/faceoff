# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Head panels (P1-01, P1-02, P1-03, P1-13): a "Head" section (resolution, scale, parts), an "Expressions (ARKit)"
section (create, update, delete, reset, CSV, example, clear) and the Add menu entry Add > Face-Off Head. Everything
stored goes into the session through head_model.py and blendshapes.py.

The fit's own settings (stiffness, expressions, eyelid and neck locks, Show expression from, Start over) are the
"Model" section, ui_model.py: each control is in the panel once.
"""
import bpy
from bpy_extras.io_utils import ImportHelper

from . import blendshapes as B
from . import engine as E
from . import guards as G
from . import head_model as HM
from . import ui_text as T

def _ui():
	from . import ui
	return ui


def _after(context, status=None):
	"""Save the session, redraw, and take a step in Blender's undo."""
	ui = _ui()
	ui.refresh(context, status)


# ---------------------------------------------------------------- properties that show the session's own values
# Read from the session and written to it: a copy kept in the scene went out of step (the head swapped for the other
# one went on showing the old head's size).
_LEVELS = [r[0] for r in HM.RESOLUTIONS]


def _scale_get(self):
	s = _ui().session()
	return float(s.get("scale", 1.0)) if s else 1.0


def _scale_set(self, value):
	s = _ui().session()
	if s and E.find_head(s) is not None and abs(value - float(s.get("scale", 1.0))) > 1e-6:
		HM.set_scale(s, value)
		E.save(s)


def _resolution_get(self):
	s = _ui().session()
	level = s.get("head_resolution", "mid") if s else "mid"
	return _LEVELS.index(level) if level in _LEVELS else _LEVELS.index("mid")


def _resolution_set(self, value):
	s = _ui().session()
	if s and E.find_head(s) is not None and _LEVELS[value] != s.get("head_resolution", "mid"):
		HM.set_resolution(s, _LEVELS[value])
		E.save(s)


class FaceOffHeadProps(bpy.types.PropertyGroup):
	"""The head as it is shown: how many polygons, how large (the session's "head_resolution" and "scale")"""
	resolution: bpy.props.EnumProperty(name="Resolution", items=HM.RESOLUTIONS, get=_resolution_get, set=_resolution_set,
	                                   description="How many polygons the head shows. The fit always uses the mid head, so pins and the fit stay")
	scale: bpy.props.FloatProperty(name="Scale", default=1.0, min=HM.SCALE_LIMITS[0], max=HM.SCALE_LIMITS[1],
	                               soft_min=0.1, soft_max=10.0, precision=3, get=_scale_get, set=_scale_set,
	                               description="Absolute size of the 3D head. The photos still line up")


# ---------------------------------------------------------------- operators
class _Op:
	@classmethod
	def poll(cls, context):
		ui = _ui()
		return not ui.busy() and ui.session() is not None and G.poll_object_mode(cls, context)


class FACEOFF_OT_part(_Op, bpy.types.Operator):
	"""Turn a part of the head on or off (it is hidden, not deleted)"""
	bl_idname = "faceoff.part"
	bl_label = "Face-Off: head part"
	bl_options = {"REGISTER", "UNDO"}
	part: bpy.props.StringProperty()
	preset: bpy.props.StringProperty()

	def execute(self, context):
		s = _ui().session()
		if not G.refuse_wrong_topology(self, bpy.data.objects.get(s["head"]), "switch head parts"):       # U6
			return {"CANCELLED"}
		if self.preset:
			HM.apply_preset(s, self.preset)
		elif self.part in HM.unavailable(s):
			self.report({"ERROR"}, HM.unavailable_note(s))
			return {"CANCELLED"}
		else:
			HM.set_part(s, self.part, not (s.get("parts") or {}).get(self.part, True))
		_after(context)
		return {"FINISHED"}


class FACEOFF_OT_resolution(_Op, bpy.types.Operator):
	"""Show the head with fewer or more polygons. The fit and the pins are kept"""
	bl_idname = "faceoff.resolution"
	bl_label = "Face-Off: head resolution"
	bl_options = {"REGISTER", "UNDO"}
	level: bpy.props.EnumProperty(items=HM.RESOLUTIONS, options={"HIDDEN"})

	@classmethod
	def poll(cls, context):
		ui = _ui()
		return not ui.busy() and ui.session() is not None and context.scene.faceoff_head is not None 			and G.poll_object_mode(cls, context)

	def invoke(self, context, event):
		s = _ui().session()
		if s.get("head_resolution", "mid") != self.level and any(v["pins"] for v in s["views"]):
			return context.window_manager.invoke_confirm(
				self, event, title="Change the resolution?",
				message="Your pins and the fit are kept; the head shown has a different number of polygons.",
				confirm_text="Change")
		return self.execute(context)

	def execute(self, context):
		s = _ui().session()
		if not G.refuse_wrong_topology(self, bpy.data.objects.get(s["head"]), "change the head resolution"):       # U6
			return {"CANCELLED"}
		HM.set_resolution(s, self.level)
		_after(context, f"Resolution: {self.level}.")
		return {"FINISHED"}


class FACEOFF_OT_scale_height(_Op, bpy.types.Operator):
	"""Set the head's size from a real chin-to-crown height"""
	bl_idname = "faceoff.scale_height"
	bl_label = "Face-Off: set scale by head height"
	bl_options = {"REGISTER", "UNDO"}
	height_cm: bpy.props.FloatProperty(name="Chin to crown (cm)", default=23.0, min=1.0, max=1000.0)

	def invoke(self, context, event):
		return context.window_manager.invoke_props_dialog(self)

	def execute(self, context):
		s = _ui().session()
		try:
			k = HM.set_by_head_height(s, self.height_cm)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		_after(context, f"Head scale {k:.3f}")
		return {"FINISHED"}


ST_CANT = "Expression shapes can't be created for this mesh:"       # shape_transfer.CANT, said by the label already


class _BsOp(_Op):
	@classmethod
	def poll(cls, context):
		ui = _ui()
		s = ui.session()
		return not ui.busy() and s is not None and bpy.data.objects.get(s["head"]) is not None and G.poll_object_mode(cls, context)

	def head(self):
		return E.head_object(_ui().session())

	def run(self, context, fn, done):
		try:
			n = fn(self.head())
		except B.BlendshapeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		s = _ui().session()
		if getattr(self, "clears_flag", False):
			s.pop("blendshapes_outdated", None)
		HM.sync_low(s)                     # the low head carries the same shapes
		_after(context, done.format(n=n))
		return {"FINISHED"}


class FACEOFF_OT_bs_create(_BsOp, bpy.types.Operator):
	"""Add the 52 ARKit expression shapes to the head"""
	bl_idname = "faceoff.bs_create"
	bl_label = "Face-Off: create ARKit shapes"
	bl_options = {"REGISTER", "UNDO"}
	clears_flag = True

	def execute(self, context):
		win = context.window                       # a mesh that is not a default head takes some seconds (shape_transfer.py)
		if win is not None:
			win.cursor_set("WAIT")
		try:
			return self.run(context, lambda head: B.create(head, session=_ui().session()), "{n} ARKit shapes created.")
		finally:
			if win is not None:
				win.cursor_set("DEFAULT")


class FACEOFF_OT_bs_update(_BsOp, bpy.types.Operator):
	"""Bring the ARKit shapes up to date with the head: a fitted head gets them fitted to its face (as Fit expressions to this head does), a head with no fit gets the original shapes written again"""
	bl_idname = "faceoff.bs_update"
	bl_label = "Face-Off: update ARKit shapes"
	bl_options = {"REGISTER", "UNDO"}
	clears_flag = True

	def execute(self, context):
		from . import personal_shapes as PS
		s = _ui().session()
		if not PS.can_fit(s)[0]:               # no fit yet (or no shapes): the original shapes, written again
			return self.run(context, lambda head: B.update(head, session=s), "{n} ARKit shapes updated.")
		if B.non_neutral(self.head()):
			self.report({"ERROR"}, "The head shows an expression. Press Reset values first.")
			return {"CANCELLED"}
		try:
			PS.update(s)
		except (PS.ShapesError, B.BlendshapeError, RuntimeError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		rep = PS.settings(s).get("report") or {}
		_after(context, f"{rep.get('shapes', 52)} ARKit shapes fitted to this head.")
		return {"FINISHED"}


class FACEOFF_OT_bs_delete(_BsOp, bpy.types.Operator):
	"""Delete all ARKit shapes and unlink the animation"""
	bl_idname = "faceoff.bs_delete"
	bl_label = "Face-Off: delete ARKit shapes"
	bl_options = {"REGISTER", "UNDO"}

	def invoke(self, context, event):
		return context.window_manager.invoke_confirm(self, event, title="Delete the ARKit shapes?",
		                                             message="All 52 shapes and their animation are removed.", confirm_text="Delete")

	def execute(self, context):
		return self.run(context, B.delete, "{n} ARKit shapes deleted.")


class FACEOFF_OT_bs_neutral(_BsOp, bpy.types.Operator):
	"""Set every ARKit shape to 0 (the neutral face)"""
	bl_idname = "faceoff.bs_neutral"
	bl_label = "Face-Off: reset ARKit values"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		return self.run(context, B.reset_values, "{n} shapes set to 0.")


class FACEOFF_OT_bs_example(_BsOp, bpy.types.Operator):
	"""Animate every shape once (0 to 1 to 0 over 8 frames) as an example"""
	bl_idname = "faceoff.bs_example"
	bl_label = "Face-Off: example keyframes"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		return self.run(context, B.example_keyframes, "Example animation on {n} shapes.")


class FACEOFF_OT_bs_clear(_BsOp, bpy.types.Operator):
	"""Unlink the animation from the shapes"""
	bl_idname = "faceoff.bs_clear"
	bl_label = "Face-Off: clear animation"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		return self.run(context, lambda h: int(B.clear_animation(h)), "Animation cleared.")


class FACEOFF_OT_bs_csv(_BsOp, bpy.types.Operator, ImportHelper):
	"""Load animation from a Live Link Face CSV file, one row per frame from the current frame"""
	bl_idname = "faceoff.bs_csv"
	bl_label = "Load CSV"
	bl_options = {"REGISTER", "UNDO"}       # it writes animation onto the head: one undo step (U8)
	filename_ext = ".csv"
	filter_glob: bpy.props.StringProperty(default="*.csv", options={"HIDDEN"})

	def execute(self, context):
		try:
			rep = B.load_csv(self.head(), self.filepath)
		except (B.BlendshapeError, OSError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		_after(context, f"{rep['frames']} frames loaded: {len(rep['recognised'])} shapes, {len(rep['ignored'])} columns ignored.")
		return {"FINISHED"}


# ---------------------------------------------------------------- panels
class FACEOFF_PT_head(T.HelpHeader, bpy.types.Panel):
	help_section = "head_shape"
	bl_label = "Head"
	bl_idname = "FACEOFF_PT_head"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	bl_options = {"DEFAULT_CLOSED"}

	@classmethod
	def poll(cls, context):
		return context.window_manager.faceoff_on

	def draw(self, context):
		lay = self.layout
		s = _ui().session()
		p = context.scene.faceoff_head_model
		if not s:
			lay.label(text="Add the head and photos first.")
			return
		lay.label(text="Resolution")
		row = lay.row(align=True)
		for k, label, tip in HM.RESOLUTIONS:
			row.operator("faceoff.resolution", text=label, depress=(s.get("head_resolution", "mid") == k)).level = k
		lay.prop(p, "scale")
		lay.operator("faceoff.scale_height", text="Set by head height")
		box = lay.box()
		box.label(text="Parts")
		parts = s.get("parts") or {}
		gone = set(HM.unavailable(s))
		grid = box.grid_flow(row_major=True, columns=2, even_columns=True, even_rows=True, align=True)
		for k, label, tip in HM.PARTS:               # twelve switches, two to a row
			cell = grid.row(align=True)
			cell.enabled = k not in gone
			cell.operator("faceoff.part", text=label, depress=bool(parts.get(k, True)) and k not in gone).part = k
		_ui()._draw_text(box, [t for t in (HM.unavailable_note(s), HM.PARTS_NOTE) if t])
		row = box.row(align=True)
		for k, label in (("head_and_neck", "All"), ("head_only", "Head only"), ("face_only", "Face only")):
			row.operator("faceoff.part", text=label).preset = k


class FACEOFF_PT_arkit(T.HelpHeader, bpy.types.Panel):
	help_section = "blendshapes"
	bl_label = "Expressions (ARKit)"
	bl_idname = "FACEOFF_PT_arkit"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	bl_options = {"DEFAULT_CLOSED"}

	@classmethod
	def poll(cls, context):
		return context.window_manager.faceoff_on

	def draw(self, context):
		lay = self.layout
		s = _ui().session()
		head = bpy.data.objects.get(s["head"]) if s else None
		if head is None:
			lay.label(text="Add the head first.")
			return
		have = B.present(head)
		ok, why = B.can_create(head)
		if not have and not ok:
			lay.label(text="Blendshapes can't be created for this mesh.", icon="ERROR")
			_ui()._draw_text(lay, [(lambda t: t[:1].upper() + t[1:])(why.replace(ST_CANT, "").strip())], width=40)
		if have:
			from . import personal_shapes as PS
			note = PS.notice(s) or ("The shapes are out of date. Press Update." if s.get("blendshapes_outdated") else "")
			if note:
				_ui()._draw_text(lay, [note], width=40, icon="ERROR")
		lay.label(text=f"{len(have)} of 52 shapes")
		row = lay.row(align=True)
		row.operator("faceoff.bs_create", text="Create")
		row.operator("faceoff.bs_update", text="Update")
		row.operator("faceoff.bs_delete", text="Delete")
		lay.operator("faceoff.bs_neutral", text="Reset values")
		if have and B.non_neutral(head):
			lay.label(text="The head shows an expression.", icon="INFO")
		row = lay.row(align=True)
		row.operator("faceoff.bs_csv", text="Load CSV")
		row.operator("faceoff.bs_example", text="Example")
		lay.operator("faceoff.bs_clear", text="Clear animation")


class FACEOFF_PT_sliders(T.HelpHeader, bpy.types.Panel):
	help_section = "sliders"
	bl_label = "Expression sliders"
	bl_idname = "FACEOFF_PT_sliders"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_arkit"
	bl_options = {"DEFAULT_CLOSED"}

	def draw(self, context):
		s = _ui().session()
		head = bpy.data.objects.get(s["head"]) if s else None
		if head is None or head.data.shape_keys is None:
			return
		col = self.layout.column(align=True)
		for n in B.present(head):
			col.prop(head.data.shape_keys.key_blocks[n], "value", text=n, slider=True)


class FACEOFF_MT_add_head(bpy.types.Menu):
	bl_label = "Face-Off Head"
	bl_idname = "FACEOFF_MT_add_head"

	def draw(self, context):
		self.layout.operator("faceoff.head_add", text="Male").kind = "male"
		self.layout.operator("faceoff.head_add", text="Female").kind = "female"


def _add_menu(self, context):
	self.layout.menu("FACEOFF_MT_add_head", icon="USER")


CLASSES = (FaceOffHeadProps, FACEOFF_OT_resolution, FACEOFF_OT_part, FACEOFF_OT_scale_height,
           FACEOFF_OT_bs_create, FACEOFF_OT_bs_update, FACEOFF_OT_bs_delete, FACEOFF_OT_bs_neutral, FACEOFF_OT_bs_example,
           FACEOFF_OT_bs_clear, FACEOFF_OT_bs_csv, FACEOFF_PT_head, FACEOFF_PT_arkit, FACEOFF_PT_sliders, FACEOFF_MT_add_head)


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.Scene.faceoff_head_model = bpy.props.PointerProperty(type=FaceOffHeadProps)
	bpy.types.VIEW3D_MT_add.append(_add_menu)


def unregister():
	bpy.types.VIEW3D_MT_add.remove(_add_menu)
	del bpy.types.Scene.faceoff_head_model
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
