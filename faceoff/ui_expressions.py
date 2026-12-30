# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Personal expressions in the panel (P4-01, P4-02): a section "Fit to this head" under Expressions (ARKit) with
Fit expressions to this head, Restore original expressions, Keep expressions fitted and a preview picture, and a
section "From photos" with Learn expressions from photos and Remove what was learnt.
Everything stored goes into the session through personal_shapes.py and learnt_shapes.py.
"""
import os

import bpy

from . import blendshapes as B
from . import engine as E
from . import guards as G
from . import learnt_shapes as LS
from . import personal_shapes as PS
from . import ui_text as T

PREVIEW_IMAGE = "FF_expressions_preview"
STATE_TEXT = {"none": "The head has no ARKit shapes.", "original": "Original shapes (made for the average head).",
              "personal": "Fitted to this head.", "stale": "The fit has changed since the shapes were fitted."}
_syncing = [False]


def _ui():
	from . import ui
	return ui


def _keep_changed(self, context):
	if _syncing[0]:
		return
	s = _ui().session()
	if s:
		PS.settings(s)["keep_fitted"] = bool(context.scene.faceoff_keep_expressions)
		E.save(s)


@bpy.app.handlers.persistent          # without this Blender drops the handler at the first File > Open
def sync_from_session(*_):
	try:
		s = _ui().session()
		_syncing[0] = True
		try:
			bpy.context.scene.faceoff_keep_expressions = bool(PS.settings(s)["keep_fitted"]) if s else True
		finally:
			_syncing[0] = False
	except (AttributeError, RuntimeError, TypeError, KeyError):
		pass


class _Op:
	@classmethod
	def poll(cls, context):
		ui = _ui()
		s = ui.session()
		return not ui.busy() and s is not None and bpy.data.objects.get(s["head"]) is not None and G.poll_object_mode(cls, context)


def report_line(rep):
	"""One line about the last fit of the shapes, for the panel and the status."""
	if not rep:
		return ""
	worst = max([c["gap_off_fitted_mm"] for c in (rep.get("closing") or {}).values()], default=None)
	lids = "" if worst is None else f"; eyelids meet within {worst:.1f} mm"
	return f"{rep['shapes']} shapes in {rep['seconds']:.1f} s{lids}"


class FACEOFF_OT_expr_fit(_Op, bpy.types.Operator):
	"""Rebuild the 52 ARKit shapes for the fitted face: the eyelids and lips of this head meet, the jaw swings as this jaw does. The original shapes are kept and can be restored"""
	bl_idname = "faceoff.expr_fit"
	bl_label = "Face-Off: fit expressions to this head"
	bl_options = {"REGISTER"}

	def execute(self, context):
		ui = _ui()
		s = ui.session()
		ok, why = PS.can_fit(s)
		if not ok:
			self.report({"ERROR"}, why)
			return {"CANCELLED"}
		if B.non_neutral(E.head_object(s)):
			self.report({"ERROR"}, "The head shows an expression. Press Reset values first.")
			return {"CANCELLED"}

		def done(ctx, job):
			ui.refresh(ctx, "Expressions fitted to this head: " + report_line(PS.settings(ui.session())["report"]) + ".")
			ui.undo_step("fit expressions")
		try:
			state = ui.run_job(context, PS.fit_job(s), done)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return {"CANCELLED"} if state in ("failed", "cancelled") else {"FINISHED"}


class FACEOFF_OT_expr_restore(_Op, bpy.types.Operator):
	"""Put the original ARKit shapes back (as they were before Fit expressions to this head)"""
	bl_idname = "faceoff.expr_restore"
	bl_label = "Face-Off: restore original expressions"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		s = _ui().session()
		try:
			n = PS.restore(s)
		except PS.ShapesError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		_ui().refresh(context, f"{n} original shapes restored.")
		return {"FINISHED"}


class FACEOFF_OT_expr_preview(_Op, bpy.types.Operator):
	"""Render the head with Blink, Jaw open, Smile, Brow up and Pucker through the front photo's camera, into one picture"""
	bl_idname = "faceoff.expr_preview"
	bl_label = "Face-Off: preview expressions"
	bl_options = {"REGISTER"}

	def execute(self, context):
		s = _ui().session()
		if not s.get("bind"):
			self.report({"ERROR"}, "Fit the head to the photos first.")
			return {"CANCELLED"}
		folder = s.get("out_dir") or bpy.app.tempdir
		path = os.path.join(folder, "expressions_preview.png")
		try:
			_, through = PS.render_preview(s, path, size=256)
		except PS.ShapesError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		img = bpy.data.images.get(PREVIEW_IMAGE)
		if img is None:
			img = bpy.data.images.load(path)
			img.name = PREVIEW_IMAGE
		else:
			img.filepath = path
			img.reload()
		shown = False
		for area in (context.screen.areas if context.screen else ()):
			if area.type == "IMAGE_EDITOR":
				area.spaces.active.image = img
				shown = True
				break
		how = f" (through the camera of photo {through})" if through else ""
		context.scene.faceoff_status = (f"Preview shown in the Image Editor{how}." if shown
		                                else f"Preview saved{how}: {path} (open an Image Editor to see {PREVIEW_IMAGE}).")
		return {"FINISHED"}


class FACEOFF_PT_personal(T.HelpHeader, bpy.types.Panel):
	help_section = "personal"
	bl_label = "Fit to this head"
	bl_idname = "FACEOFF_PT_personal"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_arkit"

	def draw(self, context):
		lay = self.layout
		s = _ui().session()
		if not s or bpy.data.objects.get(s["head"]) is None:
			lay.label(text="Add the head first.")
			return
		state = PS.state(s)
		T.note(lay, STATE_TEXT[state], icon="ERROR" if state == "stale" else "NONE")
		col = lay.column(align=True)
		col.operator("faceoff.expr_fit", text="Fit expressions to this head")
		row = col.row(align=True)
		row.enabled = state in ("personal", "stale")
		row.operator("faceoff.expr_restore", text="Restore original expressions")
		lay.prop(context.scene, "faceoff_keep_expressions")
		rep = PS.settings(s).get("report")
		if rep and state != "original":
			_ui()._draw_text(lay, [report_line(rep)])
		lay.operator("faceoff.expr_preview", text="Preview", icon="RENDER_STILL")


# ---------------------------------------------------------------- learnt from photos (P4-02)
def _show_image(context, path, name):
	img = bpy.data.images.get(name)
	if img is None:
		img = bpy.data.images.load(path)
		img.name = name
	else:
		img.filepath = path
		img.reload()
	for area in (context.screen.areas if context.screen else ()):
		if area.type == "IMAGE_EDITOR":
			area.spaces.active.image = img
			return True
	return False


class FACEOFF_OT_expr_learn(_Op, bpy.types.Operator):
	"""Learn how this person makes the expressions in the photos marked as expressions, and put it into the matching ARKit shapes. The neutral face and the other photos are not changed"""
	bl_idname = "faceoff.expr_learn"
	bl_label = "Face-Off: learn expressions from photos"
	bl_options = {"REGISTER"}

	def execute(self, context):
		ui = _ui()
		s = ui.session()
		ok, why = LS.can_learn(s)
		if not ok and LS.expression_views(s):
			self.report({"ERROR"}, why)
			return {"CANCELLED"}
		if LS.expression_views(s) and B.non_neutral(E.head_object(s)):
			self.report({"ERROR"}, "The head shows an expression. Press Reset values first.")
			return {"CANCELLED"}
		job = LS.learn_job(s)                    # a job: the panel shows the progress and Cancel, Blender keeps drawing

		def done(ctx, job):
			ui.refresh(ctx, " ".join(job.data["report"]["lines"]))
			ui.undo_step("learn expressions")
		try:
			state = ui.run_job(context, job, done)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		if state == "failed":
			self.report({"ERROR"}, job.error)
		return {"CANCELLED"} if state in ("failed", "cancelled") else {"FINISHED"}


class FACEOFF_OT_expr_forget(_Op, bpy.types.Operator):
	"""Remove what was learnt from the photos: the shapes are again as Fit expressions to this head made them"""
	bl_idname = "faceoff.expr_forget"
	bl_label = "Face-Off: remove learnt expressions"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		s = _ui().session()
		try:
			n = LS.forget(s)
		except LS.LearnError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		_ui().refresh(context, f"What was learnt from {n} photo(s) was removed.")
		return {"FINISHED"}


class FACEOFF_OT_expr_asym(_Op, bpy.types.Operator):
	"""Keep this photo's left-right difference when learning from it (a lopsided smile). Off: what is learnt is made the same on both sides"""
	bl_idname = "faceoff.expr_asym"
	bl_label = "Face-Off: keep asymmetry"
	bl_options = {"REGISTER", "UNDO"}
	name: bpy.props.StringProperty()

	def execute(self, context):
		s = _ui().session()
		v = E.get_view(s, self.name)
		v["keep_asymmetry"] = not v.get("keep_asymmetry", False)
		_ui().refresh(context, f"{self.name}: asymmetry {'kept' if v['keep_asymmetry'] else 'removed'} when learning. Learn again to use it.")
		return {"FINISHED"}


class FACEOFF_OT_expr_pair(_Op, bpy.types.Operator):
	"""Make a picture of the photo beside the head with the shapes before and after learning"""
	bl_idname = "faceoff.expr_pair"
	bl_label = "Face-Off: before and after"
	bl_options = {"REGISTER"}
	name: bpy.props.StringProperty()

	def execute(self, context):
		s = _ui().session()
		folder = s.get("out_dir") or bpy.app.tempdir
		try:
			path = LS.render_pair(s, self.name, os.path.join(folder, f"learnt_{self.name}.png"))
		except LS.LearnError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		shown = _show_image(context, path, "FF_learnt_preview")
		context.scene.faceoff_status = "Before and after shown in the Image Editor." if shown else f"Before and after saved: {path}"
		return {"FINISHED"}


class FACEOFF_PT_learnt(T.HelpHeader, bpy.types.Panel):
	help_section = "learnt"
	bl_label = "From photos"
	bl_idname = "FACEOFF_PT_learnt"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_arkit"
	bl_options = {"DEFAULT_CLOSED"}

	def draw(self, context):
		lay = self.layout
		s = _ui().session()
		if not s or bpy.data.objects.get(s["head"]) is None:
			lay.label(text="Add the head first.")
			return
		marked = [v for v in s["views"] if v.get("use_expression") and v.get("found")]
		if not marked:
			_ui()._draw_text(lay, ["No photo is marked as an expression. Use the monkey switch on a photo of a smile or an open mouth."])
		for v in marked:
			row = lay.row(align=True)
			row.label(text=f"{v['name']}: {LS.label(s, v) or 'no clear expression'}")
			row.operator("faceoff.expr_asym", text="Keep asymmetry", depress=bool(v.get("keep_asymmetry"))).name = v["name"]
		learnt = PS.settings(s).get("learnt") or {}
		col = lay.column(align=True)
		col.operator("faceoff.expr_learn", text="Learn expressions from photos")
		row = col.row(align=True)
		row.enabled = bool(learnt)
		row.operator("faceoff.expr_forget", text="Remove what was learnt")
		for name, rec in learnt.items():
			box = lay.box()
			_ui()._draw_text(box, [f"{name}: miss {rec['miss_before_px']:.1f} px, now {rec['miss_after_px']:.1f} px"
			                       + (f" (where the shapes move the face: {rec['region_before_px']:.1f}, now {rec['region_after_px']:.1f})"
			                          if "region_before_px" in rec else ""),
			                       "Changed: " + ", ".join(rec["keys"])])
			box.operator("faceoff.expr_pair", text="Before and after", icon="RENDER_STILL").name = name


CLASSES = [FACEOFF_OT_expr_fit, FACEOFF_OT_expr_restore, FACEOFF_OT_expr_preview, FACEOFF_PT_personal,
           FACEOFF_OT_expr_learn, FACEOFF_OT_expr_forget, FACEOFF_OT_expr_asym, FACEOFF_OT_expr_pair, FACEOFF_PT_learnt]
_HANDLERS = ("load_post", "undo_post", "redo_post")


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.Scene.faceoff_keep_expressions = bpy.props.BoolProperty(
		name="Keep expressions fitted", default=True, update=_keep_changed,
		description="After every Fit, rebuild the shapes for the new face (about two seconds). Only once Fit expressions to this head has been used")
	for h in _HANDLERS:
		if sync_from_session not in getattr(bpy.app.handlers, h):
			getattr(bpy.app.handlers, h).append(sync_from_session)


def unregister():
	for h in _HANDLERS:
		if sync_from_session in getattr(bpy.app.handlers, h):
			getattr(bpy.app.handlers, h).remove(sync_from_session)
	del bpy.types.Scene.faceoff_keep_expressions
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
