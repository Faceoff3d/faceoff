# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The Face bones panel (Phase 8) and its Weights sub-panel. Everything the rig knows is on the armature object, so
Blender's undo holds it. Operators that change the scene carry UNDO and a "Face-Off: " label and save the session
first (HANDOFF, Undo); Show weights only changes what the 3D view shows; the export and the engine check write
files and leave the scene as it was."""
import os
import tempfile

import bpy

from . import engine as E
from . import face_drive as FD
from . import rig as R
from . import ui_text as T
from . import weights as W

TIERS = (("basic", "Basic", "Head, neck, jaw and two eyes (5 bones)"),
         ("basic_eyelids", "Basic with eyelids", "Also four eyelid bones (9 bones)"))
MODES = (("shapes", "Shapes own the skin", "The ARKit shapes move the face; bones carry the eyeballs (default)"),
         ("bones", "Jaw and lids by bone", "The jaw and lid bones bend the skin; the shapes only correct it"))
_last = {}            # head name -> {"weights": report line, "godot": verdict}: what the panel shows (not saved)


def _ui():
	from . import ui
	return ui


def _session():
	s = _ui().session()
	return s if s is not None and bpy.data.objects.get(s["head"]) is not None else None


def _rigged():
	s = _session()
	return s is not None and R.find(s) is not None


class _Op:
	@classmethod
	def poll(cls, context):
		return not _ui().busy() and _session() is not None

	def execute(self, context):
		s = _session()
		try:
			text = self.run(context, s)
		except (RuntimeError, ValueError, OSError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		E.save(s)
		self.report({"INFO"}, text)
		return {"FINISHED"}


class _RigOp(_Op):
	@classmethod
	def poll(cls, context):
		return not _ui().busy() and _rigged()


class FACEOFF_OT_rig_add(_Op, bpy.types.Operator):
	bl_options = {"REGISTER", "UNDO"}
	bl_idname = "faceoff.rig_add"
	bl_label = "Face-Off: Add face bones"
	bl_description = "Add the face skeleton to this head and bind the head to it"

	def run(self, context, s):
		_leave_weight_view(context, s)
		rep = R.build_rig(s, context.scene.faceoff_rig_tier)
		_last.setdefault(s["head"], {})["weights"] = W.report_line(rep)
		return f"{len(rep['bones'])} face bones. " + W.report_line(rep)


class FACEOFF_OT_rig_update(_RigOp, bpy.types.Operator):
	bl_options = {"REGISTER", "UNDO"}
	bl_idname = "faceoff.rig_update"
	bl_label = "Face-Off: Update face bones"
	bl_description = "Place the bones and weights again (they also follow every fit by themselves)"

	def run(self, context, s):
		_leave_weight_view(context, s)
		R.after_apply(s)
		return "Face bones updated"


class FACEOFF_OT_rig_remove(_RigOp, bpy.types.Operator):
	bl_options = {"REGISTER", "UNDO"}
	bl_idname = "faceoff.rig_remove"
	bl_label = "Face-Off: Remove face bones"
	bl_description = "Take the face skeleton and its weights off again"

	def run(self, context, s):
		_leave_weight_view(context, s)
		R.remove_rig(s)
		_last.pop(s["head"], None)
		return "Face bones removed"


class FACEOFF_OT_rig_mode(_RigOp, bpy.types.Operator):
	bl_options = {"REGISTER", "UNDO"}
	bl_idname = "faceoff.rig_mode"
	bl_label = "Face-Off: Change face drive"
	bl_description = "Choose whether the shapes or the bones move the jaw and lids"
	mode: bpy.props.EnumProperty(name="Face drive", items=MODES)

	def run(self, context, s):
		_leave_weight_view(context, s)
		FD.set_mode(s, self.mode)
		return "Face drive: " + dict((m[0], m[1]) for m in MODES)[self.mode]


class FACEOFF_OT_rig_weights(_RigOp, bpy.types.Operator):
	bl_options = {"REGISTER", "UNDO"}
	bl_idname = "faceoff.rig_weights"
	bl_label = "Face-Off: Rebuild weights"
	bl_description = "Bind the head and its parts to the face bones again, from the template weights"

	def run(self, context, s):
		_leave_weight_view(context, s)
		rep = W.bind_all(s, R.find(s)[R.MODE])
		line = W.report_line(rep)
		_last.setdefault(s["head"], {})["weights"] = line
		return line


def _weight_bones(self, context):
	s = _session()
	arm = R.find(s) if s is not None else None
	if arm is None:
		return [("head", "head", "")]
	return [(b.name, b.name, f"Colour the head by its weights on {b.name}") for b in arm.data.bones if b.use_deform]


def _leave_weight_view(context, s):
	head = bpy.data.objects.get(s["head"]) if s else None
	if head is not None and head.mode == "WEIGHT_PAINT":
		bpy.ops.object.mode_set(mode="OBJECT")


class FACEOFF_OT_rig_show_weights(bpy.types.Operator):
	bl_idname = "faceoff.rig_show_weights"
	bl_label = "Face-Off: Show weights"
	bl_description = ("Colour the head by its weights on the chosen bone (Blender's weight display); press again to "
	                  "go back. Nothing is painted")
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		return not _ui().busy() and _rigged() and context.mode in ("OBJECT", "PAINT_WEIGHT")

	def execute(self, context):
		s = _session()
		head = E.head_object(s)
		if head.mode == "WEIGHT_PAINT":
			bpy.ops.object.mode_set(mode="OBJECT")
			return {"FINISHED"}
		bone = context.scene.faceoff_rig_weight_bone
		g = head.vertex_groups.get(bone)
		if g is None:
			self.report({"WARNING"}, f"The skin has no weights on {bone} in this face drive: the shapes move it.")
			return {"CANCELLED"}
		vl = context.view_layer
		if vl.objects.active is not None and vl.objects.active.mode != "OBJECT":
			bpy.ops.object.mode_set(mode="OBJECT")
		head.hide_set(False)
		vl.objects.active = head
		head.vertex_groups.active_index = g.index
		bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
		return {"FINISHED"}


class FACEOFF_OT_rig_test_clips(_RigOp, bpy.types.Operator):
	bl_options = {"REGISTER", "UNDO"}
	bl_idname = "faceoff.rig_test_clips"
	bl_label = "Face-Off: Add test animations"
	bl_description = ("Put the six test clips (test_rom, test_eyes, test_jaw, face_idle, face_talk, face_smile) on "
	                  "the head as NLA tracks; test_rom plays, solo another track to see it")

	def run(self, context, s):
		from . import test_clips
		return f"{len(test_clips.add_test_clips(s))} test animations added"


class FACEOFF_OT_rig_test_clips_remove(_RigOp, bpy.types.Operator):
	bl_options = {"REGISTER", "UNDO"}
	bl_idname = "faceoff.rig_test_clips_remove"
	bl_label = "Face-Off: Remove test animations"
	bl_description = "Take the six test clips off the head again"

	def run(self, context, s):
		from . import test_clips
		return f"{test_clips.remove_test_clips(s)} test tracks removed"


class FACEOFF_OT_rig_clips(bpy.types.Operator):
	"""Write the head with its bones, 52 shapes, the six test clips and its own animations as GLB or FBX"""
	bl_idname = "faceoff.rig_export_test"
	bl_label = "Export test clips"
	bl_description = ("Write the head with bones, 52 shapes, the six test clips and its own animations as GLB or "
	                  "FBX, for an engine")
	filepath: bpy.props.StringProperty(subtype="FILE_PATH", default="faceoff_head.glb")

	@classmethod
	def poll(cls, context):
		return not _ui().busy() and _rigged()

	def invoke(self, context, event):
		context.window_manager.fileselect_add(self)
		return {"RUNNING_MODAL"}

	def execute(self, context):
		from . import test_clips
		path = bpy.path.abspath(self.filepath)
		if not path.lower().endswith((".glb", ".fbx")):
			path += ".glb"
		try:
			rep = test_clips.export(_session(), path)
		except (RuntimeError, OSError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		self.report({"INFO"}, f"{rep['bones']} bones, {rep['shapes']} shapes, {len(rep['clips'])} clips: {path}")
		return {"FINISHED"}


class FACEOFF_OT_rig_check_godot(bpy.types.Operator):
	bl_options = {"REGISTER", "UNDO"}
	bl_idname = "faceoff.rig_check_godot"
	bl_label = "Face-Off: Check in Godot"
	bl_description = ("Export the head (GLB, test clips) to a folder beside the session and load it in Godot 4 "
	                  "without a window: bones, 52 shapes, clips, weights, eye turning and the face driver script. "
	                  "Shows PASS or the problems. The scene is left as it was")

	@classmethod
	def poll(cls, context):
		from . import engine_check
		if _ui().busy() or not _rigged():
			return False
		ok, why = engine_check.available()
		if not ok:
			cls.poll_message_set(why)
		return ok

	def execute(self, context):
		from . import engine_check, test_clips
		s = _session()
		folder = os.path.join(s.get("out_dir") or tempfile.gettempdir(), "engine_check")
		glb = os.path.join(folder, "faceoff_head.glb")
		if context.window is not None:
			context.window.cursor_set("WAIT")
		try:
			test_clips.export(s, glb)
			ok, rep, verdict = engine_check.check_godot(glb)
		except (RuntimeError, OSError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		finally:
			if context.window is not None:
				context.window.cursor_set("DEFAULT")
		_last.setdefault(s["head"], {})["godot"] = verdict
		E.log("Godot check of", glb + ":", verdict)
		self.report({"INFO"} if ok else {"WARNING"}, verdict)
		return {"FINISHED"}


class FACEOFF_PT_rig(T.HelpHeader, bpy.types.Panel):
	help_section = "rig"
	bl_idname = "FACEOFF_PT_rig"
	bl_label = "Face bones"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	bl_options = {"DEFAULT_CLOSED"}

	def draw(self, context):
		lay = self.layout
		s = _session()
		if s is None:
			lay.label(text="Add a head first.")
			return
		arm = R.find(s)
		lay.prop(context.scene, "faceoff_rig_tier", text="Bones")
		if arm is None:
			lay.operator("faceoff.rig_add", text="Add face bones")
			return
		own = arm.get("faceoff_rig_own", True)
		T.note(lay, f"{len(arm.data.bones)} bones" + ("" if own else f" (face bones added to {arm.name})"),
		       context=context)
		row = lay.row(align=True)
		row.operator("faceoff.rig_add", text="Rebuild")
		row.operator("faceoff.rig_update", text="Update")
		row.operator("faceoff.rig_remove", text="Remove")
		col = lay.column(align=True)
		col.label(text="Face drive")
		for key, label, _ in MODES:
			op = col.operator("faceoff.rig_mode", text=label, depress=arm.get(R.MODE) == key)
			op.mode = key
		col = lay.column(align=True)
		col.label(text="Engines")
		row = col.row(align=True)
		row.operator("faceoff.rig_test_clips", text="Add test animations")
		row.operator("faceoff.rig_test_clips_remove", text="", icon="X")
		col.operator("faceoff.rig_export_test", text="Export test clips...")
		col.operator("faceoff.rig_check_godot", text="Check in Godot")
		verdict = _last.get(s["head"], {}).get("godot")
		if verdict:
			T.note(col.box(), verdict[:400], icon="CHECKMARK" if verdict == "CHECK PASS" else "ERROR", context=context,
			       depth=2)


class FACEOFF_PT_rig_weights(T.HelpHeader, bpy.types.Panel):
	help_section = "rig"
	bl_idname = "FACEOFF_PT_rig_weights"
	bl_label = "Weights"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_rig"
	bl_options = {"DEFAULT_CLOSED"}

	@classmethod
	def poll(cls, context):
		return _rigged()

	def draw(self, context):
		lay = self.layout
		s = _session()
		arm = R.find(s)
		line = _last.get(s["head"], {}).get("weights")
		if line:
			T.note(lay, line, context=context)
		if arm.get(R.MODE) == "shapes":
			T.note(lay, "The skin hangs on head and neck; the shapes move jaw and lids.", context=context)
		lay.operator("faceoff.rig_weights", text="Rebuild weights")
		head = E.head_object(s)
		on = head.mode == "WEIGHT_PAINT"
		row = lay.row(align=True)
		row.prop(context.scene, "faceoff_rig_weight_bone", text="")
		row.operator("faceoff.rig_show_weights", text="Show weights", depress=on)


CLASSES = (FACEOFF_OT_rig_add, FACEOFF_OT_rig_update, FACEOFF_OT_rig_remove, FACEOFF_OT_rig_mode,
           FACEOFF_OT_rig_weights, FACEOFF_OT_rig_show_weights, FACEOFF_OT_rig_test_clips,
           FACEOFF_OT_rig_test_clips_remove, FACEOFF_OT_rig_clips, FACEOFF_OT_rig_check_godot, FACEOFF_PT_rig,
           FACEOFF_PT_rig_weights)


def register():
	bpy.types.Scene.faceoff_rig_tier = bpy.props.EnumProperty(name="Bones", items=TIERS, default="basic")
	bpy.types.Scene.faceoff_rig_weight_bone = bpy.props.EnumProperty(
		name="Bone", description="The bone whose weights Show weights colours the head by", items=_weight_bones)
	for c in CLASSES:
		bpy.utils.register_class(c)


def unregister():
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
	del bpy.types.Scene.faceoff_rig_weight_bone
	del bpy.types.Scene.faceoff_rig_tier
