# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off panels and operators for the photo checker and snapshots (P6-01, P6-03).

Two sub-panels under the main Face-Off panel: "Photo check" (a tick, warning or cross and the reason for each photo,
the photo set line) and "Snapshots" (save, restore, rename, delete, compare). The work is in checker.py and
snapshots.py; this file only asks, shows and refreshes. ui.py calls register() and unregister() here.
"""
import json
import os
import tempfile

import bpy

from . import engine as E
from . import jobs as J
from . import missing_views as MV
from . import snapshots as SN
from . import ui
from . import ui_text as T

ICONS = {"ok": "CHECKMARK", "note": "INFO", "warn": "ERROR", "fail": "CANCEL"}
_check = {"result": None, "file": None}      # the last check, and the photo_check.json it belongs to


# ---------------------------------------------------------------- photo check
def _norm(p):
	return os.path.normcase(os.path.abspath(p))


def short_of(p):
	"""The one line that stands for a photo in the list (checker.py is not imported here: it needs Pillow, which
	Blender's Python does not have)."""
	if p["level"] == "ok":
		return "Good"
	return "; ".join(i["short"] for i in p["issues"] if i["level"] == p["level"])


def check_file(s):
	"""Where the last check of this session's photos is kept."""
	return os.path.join(s.get("out_dir") or tempfile.gettempdir(), check_name(s))


def check_name(s):
	"""photo_check_head_<head id>.json: each head keeps its own check. Two heads of one file share its folder, and
	with one photo_check.json between them the check of one replaced the other's (its photos then said "not
	checked"). The id is written with letters, digits, - and _ only, so it is always a file name."""
	hid = "".join(c if c.isascii() and (c.isalnum() or c in "-_") else "_" for c in str(s.get("id") or s.get("head") or "head"))
	return f"photo_check_head_{hid}.json"


def _older_check_file(s):
	"""photo_check.json: what the command line and the batch write into a session's folder, and what the panel wrote
	before each head had its own. Read when the head has no check of its own yet; never written by the panel."""
	return os.path.join(s.get("out_dir") or tempfile.gettempdir(), "photo_check.json")


def check_result(s):
	"""The last check, from memory or from photo_check.json beside the session; None if the photos were not checked.
	What is in memory belongs to one photo_check.json: a session whose file is another one (another .blend was opened,
	or a head that keeps its work in another folder was chosen) does not get the answer for someone else's photos; it
	used to, and Missing views then counted the angles of the wrong person."""
	if not s:
		return None
	path = _norm(check_file(s))
	if _check["file"] != path:
		_check["result"], _check["file"] = None, path
	for source in (check_file(s), _older_check_file(s)):
		if _check["result"] is not None:
			break
		try:
			with open(source, encoding="utf-8") as f:
				res = json.load(f)
			if isinstance(res, dict) and isinstance(res.get("photos"), list):
				_check["result"] = res
		except (OSError, ValueError):
			pass
	return _check["result"]


def check_for(s, view):
	"""The checker's answer for one photo of the session, or None."""
	res = check_result(s)
	if not res:
		return None
	want = {_norm(view["path"]), _norm(MV.source_of(view))}      # a view need not carry "source"
	return next((p for p in res["photos"] if _norm(p["path"]) in want or _norm(p["source"]) in want), None)


def check_job(s):
	"""A job that checks every photo of the session (faces found by detect.py, then the checks), shown as progress."""
	paths = [v["path"] for v in s["views"]]
	out = check_file(s)
	work = os.path.join(tempfile.gettempdir(), f"faceoff_check_{os.getpid()}")
	os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
	py = E.env_setting("PYTHON", "python")
	cmd = [py, "-I", os.path.join(E.HERE, "checker.py"), "run", out, E.mediapipe_model(s), work, *paths]

	def done(job, step):
		with open(out, encoding="utf-8") as f:
			_check["result"], _check["file"] = json.load(f), _norm(out)
	return J.Job("check photos", [J.ProcessStep("Checking the photos", cmd, weight=1.0, on_done=done,
	                                            what="the photo check (needs the system Python with mediapipe)")])


class FACEOFF_OT_check_photos(bpy.types.Operator):
	"""Look at every photo before fitting: blur, size, light, hood, expression, two faces, copies, and which head angles are missing. Nothing is switched off for you"""
	bl_idname = "faceoff.check_photos"
	bl_label = "Face-Off: check photos"
	bl_options = {"REGISTER"}

	@classmethod
	def poll(cls, context):
		s = ui.session()
		return not ui.busy() and bool(s and s["views"])

	def execute(self, context):
		s = ui.session()
		_check["result"] = _check["file"] = None

		def done(ctx, job):
			photos = _check["result"]["photos"]
			bad = sum(1 for p in photos if p["level"] in ("warn", "fail"))
			ctx.scene.faceoff_status = (f"Photos checked: {len(photos) - bad} fine, {bad} to look at. "
			                            + _check["result"]["set"]["line"])
		state = ui.run_job(context, check_job(s), done)
		if state is not None and state != "done":
			self.report({"ERROR"} if state == "failed" else {"INFO"}, context.scene.faceoff_status)
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_OT_check_info(bpy.types.Operator):
	"""Say in full what the checker found on this photo"""
	bl_idname = "faceoff.check_info"
	bl_label = "What the checker found"
	bl_options = {"REGISTER", "INTERNAL"}
	name: bpy.props.StringProperty()

	@classmethod
	def description(cls, context, properties):
		s = ui.session()
		view = next((v for v in (s["views"] if s else []) if v["name"] == properties.name), None)
		p = check_for(s, view) if view else None
		if not p:
			return "This photo has not been checked yet"
		said = [i["text"] for i in p["issues"] if i["level"] != "ok"]
		return " ".join(said) if said else "Good photo: nothing found"

	def execute(self, context):
		s = ui.session()
		view = next((v for v in s["views"] if v["name"] == self.name), None)
		p = check_for(s, view) if view else None
		said = [i["text"] for i in p["issues"] if i["level"] != "ok"] if p else []
		context.scene.faceoff_status = f"{self.name}: " + (" ".join(said) if said else "good photo.")
		return {"FINISHED"}


class FACEOFF_PT_photo_check(T.HelpHeader, bpy.types.Panel):
	help_section = "photo_check"
	bl_idname = "FACEOFF_PT_photo_check"
	bl_label = "Photo check"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	bl_options = {"DEFAULT_CLOSED"}

	@classmethod
	def poll(cls, context):
		return bool(ui.session() and ui.session()["views"])

	def draw(self, context):
		lay = self.layout
		s = ui.session()
		lay.operator("faceoff.check_photos", text="Check photos", icon="VIEWZOOM")
		res = check_result(s)
		if not res:
			lay.label(text="Not checked yet.")
			return
		for v in s["views"]:
			p = check_for(s, v)
			if p is None:
				T.note(lay, f"{v['name']}: not checked", context=context)
				continue
			row = lay.row(align=True)
			row.label(text="", icon=ICONS[p["level"]])
			op = row.operator("faceoff.check_info", text=ui._short(v["name"], 22), emboss=False)
			op.name = v["name"]
			T.note(lay, short_of(p), context=context)            # what the checker found, wrapped to the sidebar
		ui._draw_text(lay, MV.coverage_lines(s, res))      # the photos the command line counts: switched on, not generated
		lay.label(text="Missing angles: see Missing views below.")


# ---------------------------------------------------------------- snapshots
def _fresh(context, status):
	SN.refresh_cache()
	ui.refresh(context, status)


class FACEOFF_OT_snapshot_save(bpy.types.Operator):
	"""Keep the fit as it is now under a name. Every snapshot is new; nothing is replaced"""
	bl_idname = "faceoff.snapshot_save"
	bl_label = "Face-Off: save snapshot"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		return not ui.busy() and bool(ui.session() and ui.session()["views"])

	def execute(self, context):
		s = ui.session()
		meta = SN.save(s, context.scene.faceoff_snap_name.strip() or None)
		context.scene.faceoff_snap_name = ""
		n = len(SN.snapshots(s))
		extra = f" That is {n} snapshots; consider deleting old ones." if n > SN.S.WARN_ABOVE else ""
		_fresh(context, f"Snapshot saved: {meta['name']}.{extra}")
		return {"FINISHED"}


class FACEOFF_OT_snapshot_restore(bpy.types.Operator):
	"""Put the pins, cameras, shape, settings and texture back as they were in this snapshot. What you have now is kept as an automatic snapshot first"""
	bl_idname = "faceoff.snapshot_restore"
	bl_label = "Face-Off: restore snapshot"
	bl_options = {"REGISTER", "UNDO"}
	id: bpy.props.StringProperty()

	@classmethod
	def poll(cls, context):
		return not ui.busy()

	def execute(self, context):
		s = ui.session()
		SN.compare_close()
		try:
			notes = SN.restore(s, self.id)
		except SN.SnapshotError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		ui.set_session(s)
		name = next((m["name"] for m in SN.snapshots(s) if m["id"] == self.id), self.id)
		_fresh(context, f"Restored: {name}." + ("".join(" " + n for n in notes) if notes else ""))
		return {"FINISHED"}


class FACEOFF_OT_snapshot_rename(bpy.types.Operator):
	"""Give this snapshot another name"""
	bl_idname = "faceoff.snapshot_rename"
	bl_label = "Face-Off: rename snapshot"
	bl_options = {"REGISTER", "UNDO"}
	id: bpy.props.StringProperty()
	name: bpy.props.StringProperty(name="Name")

	def invoke(self, context, event):
		m = next((m for m in SN.snapshots(ui.session()) if m["id"] == self.id), None)
		self.name = m["name"] if m else ""
		return context.window_manager.invoke_props_dialog(self)

	def execute(self, context):
		try:
			SN.rename(ui.session(), self.id, self.name)
		except SN.SnapshotError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		_fresh(context, f"Renamed to {self.name.strip()}.")
		return {"FINISHED"}


class FACEOFF_OT_snapshot_delete(bpy.types.Operator):
	"""Delete this snapshot (its file and its copy in the .blend). The fit you have now is not changed"""
	bl_idname = "faceoff.snapshot_delete"
	bl_label = "Face-Off: delete snapshot"
	bl_options = {"REGISTER", "UNDO"}
	id: bpy.props.StringProperty()

	def invoke(self, context, event):
		m = next((m for m in SN.snapshots(ui.session()) if m["id"] == self.id), None)
		return context.window_manager.invoke_confirm(self, event, title="Delete this snapshot?",
		                                             message=f"Delete {m['name'] if m else self.id}? This cannot be undone.",
		                                             confirm_text="Delete")

	def execute(self, context):
		try:
			SN.delete(ui.session(), self.id)
		except (OSError, SN.SnapshotError) as e:      # the file is open elsewhere, read-only, or its folder is gone
			why = getattr(e, "strerror", None) or str(e)
			SN.refresh_cache()
			self.report({"ERROR"}, f"The snapshot could not be deleted ({why}). Close any program that has its file open, then try again.")
			return {"CANCELLED"}
		_fresh(context, "Snapshot deleted.")
		return {"FINISHED"}


class FACEOFF_OT_snapshot_compare(bpy.types.Operator):
	"""Compare this snapshot with the fit you have now: a table of numbers, a switch between the two heads and a map of the difference"""
	bl_idname = "faceoff.snapshot_compare"
	bl_label = "Face-Off: compare snapshot"
	bl_options = {"REGISTER"}
	id: bpy.props.StringProperty()

	@classmethod
	def poll(cls, context):
		return not ui.busy()

	def execute(self, context):
		s = ui.session()
		try:
			res = SN.compare(s, self.id, "current")
			SN.compare_open(s, res)
		except SN.SnapshotError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		context.scene.faceoff_status = (f"Comparing {res['labels'][0]} (A) with the fit now (B). Largest difference "
		                                f"{res['max_mm']:.2f} mm.")
		ui._redraw_everywhere()
		return {"FINISHED"}


_items_kept = []


def _other_items(self, context):
	"""The fit now and every snapshot except the one being compared (A), for choosing B."""
	res = SN._cmp.get("result")
	a = res["ids"][0] if res else ""
	items = [("current", "The fit now", "Compare with what you have now")]
	items += [(m["id"], m["name"], m.get("created", "")) for m in reversed(SN.snapshots(ui.session())) if m["id"] != a]
	_items_kept[:] = items                  # Blender keeps pointers into these strings: they must outlive this call
	return _items_kept


class FACEOFF_OT_snapshot_compare_b(bpy.types.Operator):
	"""Choose what A is compared with: the fit now, or any other snapshot"""
	bl_idname = "faceoff.snapshot_compare_b"
	bl_label = "Face-Off: compare with"
	bl_options = {"REGISTER", "INTERNAL"}
	other: bpy.props.EnumProperty(name="B", items=_other_items)

	@classmethod
	def poll(cls, context):
		return not ui.busy() and SN.compare_active() and bool(SN._cmp.get("result"))

	def execute(self, context):
		s = ui.session()
		a = SN._cmp["result"]["ids"][0]
		try:
			res = SN.compare(s, a, self.other)
			SN.compare_open(s, res)
		except SN.SnapshotError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		context.scene.faceoff_status = (f"Comparing {res['labels'][0]} (A) with {res['labels'][1]} (B). Largest difference "
		                                f"{res['max_mm']:.2f} mm.")
		ui._redraw_everywhere()
		return {"FINISHED"}


class FACEOFF_OT_compare_show(bpy.types.Operator):
	"""Show version A, version B or the map of the difference on the head"""
	bl_idname = "faceoff.compare_show"
	bl_label = "Face-Off: compare view"
	bl_options = {"REGISTER", "INTERNAL"}
	which: bpy.props.EnumProperty(items=[("A", "A", ""), ("B", "B", ""), ("map", "Difference", "")])

	@classmethod
	def poll(cls, context):
		return SN.compare_active()

	def execute(self, context):
		SN.show(E.head_object(ui.session()), self.which)
		ui._redraw_everywhere()
		return {"FINISHED"}


class FACEOFF_OT_compare_close(bpy.types.Operator):
	"""Close the compare view and put the head as it was"""
	bl_idname = "faceoff.compare_close"
	bl_label = "Face-Off: close compare"
	bl_options = {"REGISTER", "INTERNAL"}

	def execute(self, context):
		SN.compare_close()
		ui._redraw_everywhere()
		return {"FINISHED"}


class FACEOFF_PT_snapshots(T.HelpHeader, bpy.types.Panel):
	help_section = "snapshots"
	bl_idname = "FACEOFF_PT_snapshots"
	bl_label = "Snapshots"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	bl_options = {"DEFAULT_CLOSED"}

	@classmethod
	def poll(cls, context):
		return bool(ui.session() and ui.session()["views"])

	def draw(self, context):
		lay = self.layout
		s = ui.session()
		row = lay.row(align=True)
		row.prop(context.scene, "faceoff_snap_name", text="")
		row.operator("faceoff.snapshot_save", text="Save snapshot", icon="FILE_TICK")
		metas = SN.snapshots(s)
		if not metas:
			ui._draw_text(lay, ["Save a snapshot before you try something else. You can come back to it exactly."])
		for m in reversed(metas):
			box = lay.box()
			sm = m.get("summary") or {}
			T.note(box, m["name"], icon="TIME" if m.get("auto") else "BOOKMARKS", context=context, depth=2)
			T.note(box, f"{m['created']}", context=context, depth=2)
			T.note(box, f"{sm.get('pins', '?')} pins, {sm.get('photos_fitted', '?')} photos fitted", context=context, depth=2)
			row = box.row(align=True)
			row.operator("faceoff.snapshot_restore", text="Restore").id = m["id"]
			row.operator("faceoff.snapshot_compare", text="Compare", icon="ARROW_LEFTRIGHT").id = m["id"]
			row.operator("faceoff.snapshot_rename", text="", icon="GREASEPENCIL").id = m["id"]
			row.operator("faceoff.snapshot_delete", text="", icon="TRASH").id = m["id"]
		if len(metas) > SN.S.WARN_ABOVE:
			ui._draw_text(lay, [f"{len(metas)} snapshots. Delete the ones you do not need."], icon="ERROR")
		if SN.compare_active() and SN._cmp["result"]:
			self.draw_compare(lay, SN._cmp["result"], context)

	def draw_compare(self, lay, res, context=None):
		box = lay.box()
		box.label(text="Compare", icon="ARROW_LEFTRIGHT")
		row = box.row(align=True)
		now = res["ids"][1] == "current"
		for which, text in (("A", "A"), ("B", "B (now)" if now else "B"), ("map", "Difference")):
			row.operator("faceoff.compare_show", text=text, depress=(SN._cmp["shown"] == which)).which = which
		T.note(box, f"A: {res['labels'][0]}", context=context, depth=2)
		T.note(box, f"B: {'the fit now' if now else res['labels'][1]}", context=context, depth=2)
		box.operator_menu_enum("faceoff.snapshot_compare_b", "other", text="Compare A with another...", icon="ARROW_LEFTRIGHT")
		T.note(box, f"Largest difference {res['max_mm']:.2f} mm, average {res['mean_mm']:.2f} mm", context=context, depth=2)
		T.note(box, "Map: blue is the same, red is 5 mm or more", context=context, depth=2)
		for label, a, b in res["rows"]:
			room = T.available(context, depth=2) * 0.5
			if T.text_px(label, context) <= room and max(len(str(a)), len(str(b))) <= 9:     # label and both values on one line
				split = box.split(factor=0.5, align=True)
				split.label(text=label)
				sub = split.row(align=True)
				sub.label(text=str(a))
				sub.label(text=str(b))
			else:                                                                              # a long label: its own line, wrapped
				T.note(box, label, context=context, depth=2)
				row = box.row(align=True)
				row.label(text="A: " + str(a))
				row.label(text="B: " + str(b))
		box.operator("faceoff.compare_close", text="Close compare", icon="X")


# ---------------------------------------------------------------- register
CLASSES = (FACEOFF_OT_check_photos, FACEOFF_OT_check_info, FACEOFF_PT_photo_check,
           FACEOFF_OT_snapshot_save, FACEOFF_OT_snapshot_restore, FACEOFF_OT_snapshot_rename, FACEOFF_OT_snapshot_delete,
           FACEOFF_OT_snapshot_compare, FACEOFF_OT_snapshot_compare_b, FACEOFF_OT_compare_show, FACEOFF_OT_compare_close, FACEOFF_PT_snapshots)


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.Scene.faceoff_snap_name = bpy.props.StringProperty(
		name="Snapshot name", description="Name for the next snapshot. Leave empty for the time and a short summary")
	SN.register()
	from . import ui_pipeline       # P6-02 missing views, P6-04 batch menu
	ui_pipeline.register()


def unregister():
	from . import ui_pipeline
	ui_pipeline.unregister()
	SN.unregister()
	if hasattr(bpy.types.Scene, "faceoff_snap_name"):
		del bpy.types.Scene.faceoff_snap_name
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
	_check["result"] = _check["file"] = None
