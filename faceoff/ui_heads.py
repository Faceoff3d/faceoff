# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The head list at the top of the panel (P1-04): select, rename and delete heads, add another, Show Head when the
head is hidden, repair of a damaged scene. Add > Face-Off Head adds a new head through `faceoff.head_add`.

Registered from ui.register() before the main panel, so the list comes first. The logic is in heads.py.
"""
import bpy
from bpy.app.handlers import persistent

from . import engine as E
from . import guards as G
from . import heads as H
from . import ui_text as T


def _ui():
	from . import ui
	return ui


def _hand_over(context, s, status=None):
	"""Give the panel this session and everything that mirrors it, then save."""
	ui = _ui()
	ui.set_session(s)
	if s:
		from . import views as V        # a photo of the other head with the same name may have replaced its toned copy
		V.reapply_all(s)
	ui.refresh(context, status)


def _step(name):
	"""One step of Blender's undo, made here and not left to the UNDO flag. Adding, deleting and selecting a head
	create, remove and rename datablocks; a script that calls such an operator plainly (bpy.ops.faceoff.head_add())
	gets no undo step from Blender, and undoing from a state Blender never stored crashed it (it kept the scene
	in memory, still pointing at the head that was gone). With the step made here there always is one, exactly
	one, however the operator was called."""
	_ui().undo_step(name)


def _current(context):
	"""The current session; a head with no session yet gets one (so it can be listed and switched away from)."""
	ui = _ui()
	return ui.session(create_for=context.scene.faceoff_head) if context.scene.faceoff_head is not None else ui.session()


class _Op:
	@classmethod
	def poll(cls, context):
		ui = _ui()
		return not ui.busy() and not ui._state["pin_mode"] and G.poll_object_mode(cls, context)


class FACEOFF_OT_head_select(_Op, bpy.types.Operator):
	"""Work on this head: its photos, pins and fit come back (an appended head is rebuilt from its saved session)"""
	bl_idname = "faceoff.head_select"
	bl_label = "Face-Off: select head"
	bl_options = {"REGISTER"}       # makes its own undo step (_step): see _step
	own_undo_step = True
	head_id: bpy.props.StringProperty()

	def execute(self, context):
		try:
			s = H.switch(context, self.head_id, _current(context))
		except (RuntimeError, E.SessionError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		_hand_over(context, s, f"{s['name']} is the head you are working on.")
		_step("select head")
		return {"FINISHED"}


class FACEOFF_OT_head_add(_Op, bpy.types.Operator):
	"""Add another head beside the others"""
	bl_idname = "faceoff.head_add"
	bl_label = "Face-Off: add head"
	bl_options = {"REGISTER"}       # makes its own undo step (_step): see _step
	own_undo_step = True
	kind: bpy.props.EnumProperty(items=[("male", "Male", "A male head"), ("female", "Female", "A female head")])

	@classmethod
	def poll(cls, context):                  # like Blender's Add menu, it works from Edit mode (it leaves it first)
		ui = _ui()
		return not ui.busy() and not ui._state["pin_mode"]

	def execute(self, context):
		msg = G.creation_message(context)
		if msg:
			self.report({"ERROR"}, msg)
			return {"CANCELLED"}
		msg = G.leave_mode_message(context)
		if msg:
			self.report({"ERROR"}, msg)
			return {"CANCELLED"}
		cur = _current(context)
		try:
			s = H.add_head(context, self.kind, cur)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		except (OSError, KeyError, StopIteration, ReferenceError, ValueError) as e:      # U6: the object could not be made
			self.report({"ERROR"}, G.cannot_create("the head", e))
			return {"CANCELLED"}
		ui = _ui()
		s["out_dir"] = ui.default_out_dir()
		_hand_over(context, s, f"{s['name']} added. Now add photos (step 2).")
		if not context.window_manager.faceoff_on:       # added from Add > Face-Off Head with the panel off: show it
			ui.show(True)
		ui.frame_head(context, bpy.data.objects[s["head"]])     # and show the new head
		_step("add head")
		return {"FINISHED"}


class FACEOFF_OT_head_delete(_Op, bpy.types.Operator):
	"""Delete this head with its cameras, photos and texture"""
	bl_idname = "faceoff.head_delete"
	bl_label = "Face-Off: delete head"
	bl_options = {"REGISTER"}       # makes its own undo step (_step): see _step
	own_undo_step = True
	head_id: bpy.props.StringProperty()

	def invoke(self, context, event):
		name = next((h["name"] for h in H.list_heads(_current(context)) if h["id"] == self.head_id), "this head")
		return context.window_manager.invoke_confirm(self, event, title=f"Delete {name}?",
		                                             message="The head, its cameras, photos and texture are removed. This can be undone.",
		                                             confirm_text="Delete")

	def execute(self, context):
		s = H.delete_head(context, self.head_id, _current(context))
		_hand_over(context, s, "Head deleted.")
		_step("delete head")
		return {"FINISHED"}


class FACEOFF_OT_head_rename(_Op, bpy.types.Operator):
	"""Give this head a name"""
	bl_idname = "faceoff.head_rename"
	bl_label = "Face-Off: rename head"
	bl_options = {"REGISTER", "UNDO"}
	head_id: bpy.props.StringProperty()
	name: bpy.props.StringProperty(name="Name")

	def invoke(self, context, event):
		self.name = next((h["name"] for h in H.list_heads(_current(context)) if h["id"] == self.head_id), "")
		return context.window_manager.invoke_props_dialog(self)

	def execute(self, context):
		cur = _current(context)
		try:
			name = H.rename_head(self.head_id, self.name)
		except ValueError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		if cur and cur["id"] == self.head_id:
			cur["name"] = name
		_hand_over(context, cur)
		return {"FINISHED"}


class FACEOFF_OT_head_show(_Op, bpy.types.Operator):
	"""Show the head again (it was hidden, for example by an undo)"""
	bl_idname = "faceoff.head_show"
	bl_label = "Face-Off: show head"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		s = _ui().session()
		if s:
			H.show_head(s)
		return {"FINISHED"}


class FACEOFF_OT_head_repair(_Op, bpy.types.Operator):
	"""Remove what belongs to heads that are no longer in the file"""
	bl_idname = "faceoff.head_repair"
	bl_label = "Face-Off: repair scene"
	bl_options = {"REGISTER"}       # makes its own undo step (_step): see _step
	own_undo_step = True

	def execute(self, context):
		msg, s = H.repair(_ui().session())
		_hand_over(context, s, msg or "Nothing was wrong.")
		_step("repair scene")
		return {"FINISHED"}


def damaged(s):
	"""Whether a head's pieces are left without the head (shown as a warning with a Repair button)."""
	alive = {o[H.ID] for o in H._heads_objects()}
	if s and E.find_head(s) is None:      # (a renamed head is not damage: Repair then threw the photos and pins away)
		return True
	for kind in (bpy.data.objects, bpy.data.images, bpy.data.collections):
		for d in kind:
			hid = d.get(H.ID)
			if hid and hid not in alive and not (s and s.get("id") == hid and bpy.data.objects.get(s["head"])):
				return True
	return False


def replace_if_several(context, kind):
	"""Hook for ui.add_default_head: with several heads, the Switch to male/female button replaces only the
	current head (in its place). Returns the new head object, or None when this is not the case."""
	ui = _ui()
	s = ui._state["session"]
	if not s or H.count(s) < 2:
		return None
	old = E.find_head(s)                # (renamed or deleted by hand: no Python error)
	at_x = old.location.x if old is not None else 0.0
	H.delete_head(context, s["id"], s, activate_next=False)
	new = H.add_head(context, kind, None, at_x=at_x)
	ui.set_session(new)
	return bpy.data.objects[new["head"]]


class FACEOFF_PT_heads(T.HelpHeader, bpy.types.Panel):
	help_section = "heads"
	bl_label = "Heads"
	bl_idname = "FACEOFF_PT_heads"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"

	@classmethod
	def poll(cls, context):
		# with no head yet, step 1 of the main panel is where one is added; this list appears once there is one
		if not context.window_manager.faceoff_on:
			return False
		s = _ui().session()
		return bool(s) or damaged(s)

	def draw(self, context):
		lay = self.layout
		ui = _ui()
		s = ui._state["session"]
		heads = H.list_heads(s, do_tag=False) if s else []
		if not heads:
			lay.label(text="No head yet. Add one in step 1 or here:")
		in_pin = ui._state["pin_mode"]
		for h in heads:
			row = lay.row(align=True)
			op = row.operator("faceoff.head_select", text=h["name"], depress=h["current"])
			op.head_id = h["id"]
			op = row.operator("faceoff.head_rename", text="", icon="GREASEPENCIL")
			op.head_id = h["id"]
			if not in_pin:                       # FaceBuilder hides Delete while pins are edited
				op = row.operator("faceoff.head_delete", text="", icon="X")
				op.head_id = h["id"]
		row = lay.row(align=True)
		row.operator("faceoff.head_add", text="Add male", icon="ADD").kind = "male"
		row.operator("faceoff.head_add", text="Add female", icon="ADD").kind = "female"
		if s and H.is_hidden(s):
			row = lay.row()
			row.alert = True
			row.operator("faceoff.head_show", text="Show head", icon="HIDE_OFF")
		if damaged(s):
			lay.label(text="Scene was damaged.", icon="ERROR")
			lay.operator("faceoff.head_repair", text="Repair")


@persistent
def _before_save(*_):
	"""So that the session text travels with the head when it is appended into another file."""
	try:
		s = _ui()._state["session"]
		if s:
			H.tag(s)
	except Exception as e:
		E.log("heads not tagged before saving:", e)


CLASSES = (FACEOFF_OT_head_select, FACEOFF_OT_head_add, FACEOFF_OT_head_delete, FACEOFF_OT_head_rename,
           FACEOFF_OT_head_show, FACEOFF_OT_head_repair, FACEOFF_PT_heads)


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	if _before_save not in bpy.app.handlers.save_pre:
		bpy.app.handlers.save_pre.append(_before_save)


def unregister():
	if _before_save in bpy.app.handlers.save_pre:
		bpy.app.handlers.save_pre.remove(_before_save)
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
