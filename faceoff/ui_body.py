# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The Body section: choose a default body, shape it, export head and body as one character (Phase 10)."""
import bpy
from bpy_extras.io_utils import ExportHelper

from . import body as B
from . import ui_text as T


def _head(context):
	return getattr(context.scene, "faceoff_head", None)


def _run(op, fn):
	try:
		fn()
	except (RuntimeError, OSError) as e:             # OSError: a folder that cannot be written to
		op.report({"ERROR"}, str(e))
		return {"CANCELLED"}
	return {"FINISHED"}


def _values(context):
	s = context.scene.faceoff_body
	out = {name: getattr(s, name) for name in B.SLIDERS}
	out["height"] = s.height if s.use_height else 0.0
	return out


class FACEOFF_OT_body(bpy.types.Operator):
	"""Put Face-Off's male or female body, with a skeleton, under the head"""
	bl_idname = "faceoff.body"
	bl_label = "Face-Off: body"
	bl_options = {"REGISTER", "UNDO"}
	kind: bpy.props.EnumProperty(items=[("male", "Male body", ""), ("female", "Female body", ""),
	                                    ("none", "No body", "")])

	@classmethod
	def poll(cls, context):
		return context.mode == "OBJECT" and _head(context) is not None

	def execute(self, context):
		if self.kind == "none":
			B.remove_own()
			B.remove_body()
			return {"FINISHED"}
		return _run(self, lambda: B.add_body(context, self.kind, _head(context)))


class FACEOFF_OT_body_shape(bpy.types.Operator):
	"""Shape the body with the settings below and join its neck to the head as it is now"""
	bl_idname = "faceoff.body_shape"
	bl_label = "Face-Off: update body"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		return context.mode == "OBJECT" and _head(context) is not None and B.body_of() is not None

	def execute(self, context):
		return _run(self, lambda: B.shape(context, _head(context), _values(context)))


class FACEOFF_OT_body_export(bpy.types.Operator, ExportHelper):
	"""Save head and body as one rigged character (.glb or .fbx)"""
	bl_idname = "faceoff.body_export"
	bl_label = "Face-Off: export character"
	filename_ext = ".glb"
	check_extension = False
	filter_glob: bpy.props.StringProperty(default="*.glb;*.fbx", options={"HIDDEN"})

	@classmethod
	def poll(cls, context):
		return context.mode == "OBJECT" and _head(context) is not None and (B.body_of() is not None or bool(B.own_parts()))

	def execute(self, context):
		return _run(self, lambda: B.export_body(context, _head(context), bpy.path.abspath(self.filepath)))


class FACEOFF_OT_own_body(bpy.types.Operator):
	"""Put the head on your own rigged body: click the body mesh so it is the active object, then press this"""
	bl_idname = "faceoff.own_body"
	bl_label = "Face-Off: use my body"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		ob = context.active_object
		return (context.mode == "OBJECT" and _head(context) is not None and ob is not None and ob.type == "MESH"
		        and ob != _head(context) and not ob.get("faceoff_default_body") and not ob.get(B.OWN)
		        and not ob.get("faceoff_default_head"))

	def execute(self, context):
		def put_on():
			B.attach_own(context, _head(context), context.active_object)
			B.remove_body()                    # one body at a time
		return _run(self, put_on)


class FaceOffBody(bpy.types.PropertyGroup):
	use_height: bpy.props.BoolProperty(name="Set height", default=False)
	height: bpy.props.FloatProperty(name="Height", default=1.75, min=B.HEIGHT_RANGE[0], max=B.HEIGHT_RANGE[1],
	                                unit="LENGTH", description="Feet to the top of the head")
	weight: bpy.props.FloatProperty(name="Weight", min=-1, max=1, default=0)
	muscle: bpy.props.FloatProperty(name="Muscle", min=-1, max=1, default=0)
	shoulders: bpy.props.FloatProperty(name="Shoulders", min=-1, max=1, default=0)
	waist: bpy.props.FloatProperty(name="Waist", min=-1, max=1, default=0)
	hips: bpy.props.FloatProperty(name="Hips", min=-1, max=1, default=0)
	age: bpy.props.FloatProperty(name="Age", min=-1, max=1, default=0, description="The body's age: teens to about 90. The head keeps its own")
	masculine: bpy.props.FloatProperty(name="Feminine / masculine", min=-1, max=1, default=0,
	                                   description="Left: towards a woman's build; right: towards a man's. The Male body is at the right end already, the Female body at the left")


class FACEOFF_PT_body(T.HelpHeader, bpy.types.Panel):
	help_section = "body"
	bl_idname = "FACEOFF_PT_body"
	bl_label = "Body"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	bl_options = {"DEFAULT_CLOSED"}
	bl_order = 40

	@classmethod
	def poll(cls, context):
		return _head(context) is not None

	def draw(self, context):
		lay = self.layout
		row = lay.row(align=True)
		row.operator("faceoff.body", text="Male body").kind = "male"
		row.operator("faceoff.body", text="Female body").kind = "female"
		lay.operator("faceoff.own_body", text="Use my selected body")
		own = bool(B.own_parts())
		if B.body_of() is None and not own:
			return
		lay.operator("faceoff.body", text="No body").kind = "none"
		if own:
			lay.operator("faceoff.body_export", text="Export character", icon="EXPORT")
			return
		s = context.scene.faceoff_body
		col = lay.column(align=True)
		col.prop(s, "use_height")
		if s.use_height:
			col.prop(s, "height")
		for name in B.SLIDERS:
			col.prop(s, name, slider=True)
		lay.operator("faceoff.body_shape", text="Update body", icon="FILE_REFRESH")
		lay.operator("faceoff.body_export", text="Export character", icon="EXPORT")


CLASSES = (FaceOffBody, FACEOFF_OT_body, FACEOFF_OT_body_shape, FACEOFF_OT_body_export, FACEOFF_OT_own_body,
           FACEOFF_PT_body)


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.Scene.faceoff_body = bpy.props.PointerProperty(type=FaceOffBody)


def unregister():
	del bpy.types.Scene.faceoff_body
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
