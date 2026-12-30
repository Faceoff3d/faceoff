# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off model settings in the panel (P1-11): the "Model" sub-panel.

	Allow expressions, its stiffness     off: every photo is fitted as a neutral face
	Lock eyelids, Eyelids stiffness      the eyelid keys are left out, or have their own stiffness
	Lock neck, Neck stiffness            the neck keeps its modelled angle, or each photo has its own neck turn
	Show expression from                 Neutral or a photo: puts that photo's fitted expression on the head
	Reset expression                     forget the shown photo's fitted expression (and neck turn)
	Start over without pins              the shape from the untouched head, and the hand pins removed (Stiffness, Symmetry,
	                                     Fit again and Start over are step 5's: each control is in the panel once)

The settings are the session's own (session["settings"], see model_settings.py): the properties here read and
write the session directly, so there is nothing to keep in step, and a change is stored at once, which is what
lets Blender's undo bring it back (P0-06). A changed setting is used by the next fit ("Fit again", a pin edit).
"""
import bpy

from . import engine as E
from . import model_settings as M
from . import session_format as F
from . import ui_text as T

_items = []          # the enum's strings must outlive the call that made them (a Blender rule)


def _ui():
	from . import ui
	return ui


def _session():
	return _ui().session()


def _get(name):
	def get(self):
		s = _session()
		return F.DEFAULT_SETTINGS[name] if not s else M.setting(s, name)
	return get


def _set(name, kind):
	def set_(self, value):
		s = _session()
		if not s:
			return
		s["settings"][name] = kind(value)
		if name == "use_expressions":       # marks every photo when none is marked; switching off unmarks those again
			M.allow_expressions(s, value)
		E.save(s)                           # stored at once, so the undo step of this change holds it
		bpy.context.scene.faceoff_status = "Model settings changed. Press Fit again."
	return set_


def _bool(name, label, description):
	return bpy.props.BoolProperty(name=label, description=description, get=_get(name), set=_set(name, bool))


def _stiffness(name, label, description):
	return bpy.props.FloatProperty(name=label, description=description, min=0.001, max=1000.0, soft_min=0.1, soft_max=10.0,
	                               get=_get(name), set=_set(name, float))


def _view_items(self, context):
	s = _session()
	_items.clear()
	_items.append((F.NEUTRAL, "Neutral", "No expression"))
	for v in (s["views"] if s else ()):
		if v.get("cam"):
			n = len(v.get("expr") or {})
			_items.append((v["name"], v["name"], f"The expression fitted on {v['name']}" if n else f"{v['name']} has no fitted expression"))
	return _items


def _view_get(self):
	s = _session()
	names = [i[0] for i in _view_items(self, bpy.context)]
	shown = (s or {}).get("expression_view") or F.NEUTRAL
	return names.index(shown) if shown in names else 0


def _view_set(self, value):
	s = _session()
	names = [i[0] for i in _view_items(self, bpy.context)]
	if not s or not 0 <= value < len(names):
		return
	M.show_expression(s, names[value])
	E.save(s)


class FaceOffModel(bpy.types.PropertyGroup):
	"""What the fit may move besides the head's shape (the session's model settings)"""
	use_expressions: _bool("use_expressions", "Allow expressions",
	                       "Let a photo's smile or open mouth be fitted as an expression, so it is not built into the "
	                       "head's shape. The monkey beside each photo says which photos have one")
	expression_rigidity: _stiffness("expression_rigidity", "Expressions", "How hard expressions are held back; low lets them go further")
	lock_eyelids: _bool("lock_eyelids", "Lock eyelids", "Keep the eyelids as modelled: no blink or squint is fitted")
	eyelid_rigidity: _stiffness("eyelid_rigidity", "Eyelids", "How hard blinks and squints are held back")
	lock_neck: _bool("lock_neck", "Lock neck", "Keep the neck at its modelled angle in every photo")
	neck_rigidity: _stiffness("neck_rigidity", "Neck", "How hard each photo's neck turn is held back (it is fitted from pins on the neck)")
	expression_view: bpy.props.EnumProperty(name="Show expression from", items=_view_items, get=_view_get, set=_view_set,
	                                        description="Put one photo's fitted expression on the head, or none")


class FACEOFF_OT_reset_expression(bpy.types.Operator):
	"""Forget the expression (and the neck turn) fitted on the photo that is shown; the next fit works it out again"""
	bl_idname = "faceoff.reset_expression"
	bl_label = "Face-Off: reset expression"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		UI = _ui()
		return not UI.busy() and UI.active_view(context) is not None

	def execute(self, context):
		UI = _ui()
		s = UI.session()
		v = UI.active_view(context)
		v["expr"] = {}
		v.pop("neck", None)
		E.apply(s)
		UI.refresh(context, f"Expression of {v['name']} reset")
		return {"FINISHED"}


class FACEOFF_OT_reset_all(bpy.types.Operator):
	"""Remove every pin placed by hand, forget the fitted shape and fit from the untouched head again"""
	bl_idname = "faceoff.reset_all"
	bl_label = "Face-Off: start over without pins"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		return _ui().needs_fitted_photo(cls)

	def invoke(self, context, event):
		return context.window_manager.invoke_confirm(self, event, title="Start over without pins?",
		                                             message="The fitted shape and every hand pin are removed.",
		                                             confirm_text="Start over")

	def execute(self, context):
		UI = _ui()
		s = UI.session()
		E.remove_manual_pins(s)
		E.reset_shape(s)
		try:
			UI.fit(context)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_PT_model(T.HelpHeader, bpy.types.Panel):
	help_section = "model"
	bl_label = "Model"
	bl_idname = "FACEOFF_PT_model"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	bl_options = {"DEFAULT_CLOSED"}

	def draw_header_preset(self, context):
		from . import ui_presets          # P11-02: fit presets (expression stiffness, focal length)
		ui_presets.draw_menu(self.layout, "fit", text="")

	def draw(self, context):
		UI = _ui()
		sc = context.scene
		m = sc.faceoff_model
		s = _session()
		lay = self.layout
		lay.enabled = bool(s) and not UI.busy()
		box = lay.box()                     # the shape's Stiffness and Symmetry, Fit again and Start over are in step 5
		box.prop(m, "use_expressions")
		sub = box.column(align=True)
		sub.enabled = m.use_expressions
		sub.prop(m, "expression_rigidity")
		row = sub.row(align=True)
		row.prop(m, "lock_eyelids")
		lids = row.row(align=True)
		lids.enabled = not m.lock_eyelids
		lids.prop(m, "eyelid_rigidity")
		waiting = M.unfitted_expressions(s)
		if waiting:
			UI._draw_text(box, [f"An expression was found on {', '.join(waiting)}. Allow expressions to fit it."], icon="INFO")
		row = box.row(align=True)
		row.prop(m, "lock_neck")
		neck = row.row(align=True)
		neck.enabled = not m.lock_neck
		neck.prop(m, "neck_rigidity")
		box = lay.box()
		box.label(text="Show expression from:")
		box.prop(m, "expression_view", text="")
		box.operator("faceoff.reset_expression", text="Reset expression")
		lay.operator("faceoff.reset_all", text="Start over without pins")


CLASSES = (FaceOffModel, FACEOFF_OT_reset_expression, FACEOFF_OT_reset_all, FACEOFF_PT_model)


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.Scene.faceoff_model = bpy.props.PointerProperty(type=FaceOffModel)


def unregister():
	del bpy.types.Scene.faceoff_model
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
