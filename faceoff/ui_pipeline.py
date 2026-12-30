# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off panel and menu entry for missing views and batch fitting (P6-02, P6-04). ui_workflow.py registers this.

  - "Missing views" sub-panel: Make missing views (writes a request folder; Face-Off never contacts Gemini), Add generated
    views (pictures put back into the session as low-weight, tagged views), and for each generated view its weight and what
    the consistency check said.
  - Edit menu > "Face-Off batch...": runs `cli.py batch` in the background and opens the HTML report when it ends.
"""
import json
import os
import subprocess
import tempfile
import webbrowser

import bpy
from bpy_extras.io_utils import ImportHelper

from . import engine as E
from . import export_presets as XP
from . import generated as GEN
from . import missing_views as MV
from . import ui
from . import ui_workflow as W
from . import views_generated as VG
from . import ui_text as T

_batch = {"proc": None, "in": "", "out": "", "total": 0, "log": ""}


# ---------------------------------------------------------------- missing views
class FACEOFF_OT_request_views(bpy.types.Operator):
	"""Write a folder asking for the views the photos lack (a profile, a three-quarter). Face-Off does not contact any image service: someone makes the pictures with the owner's own Gemini app, then you add them"""
	bl_idname = "faceoff.request_views"
	bl_label = "Face-Off: make missing views"
	bl_options = {"REGISTER"}
	include_back: bpy.props.BoolProperty(name="Also ask for a back view", default=False)
	person: bpy.props.StringProperty(name="Name", description="The person's name for the prompts. Leave empty to write \"the person\"")
	anchors: bpy.props.StringProperty(name="One line about them", description="Age, skin, hair, brows, eyes, nose, lips. Leave empty to leave it out of the prompts")

	@classmethod
	def poll(cls, context):
		s = ui.session()
		return not ui.busy() and bool(s and s["views"])

	def invoke(self, context, event):
		return context.window_manager.invoke_props_dialog(self, width=420)

	def execute(self, context):
		s = ui.session()
		res = W.check_result(s)
		if not res:
			self.report({"ERROR"}, "Check the photos first (Photo check, Check photos)")
			return {"CANCELLED"}
		try:
			made = MV.write_request(s, res, anchors=self.anchors, include_back=self.include_back, name=self.person)
		except ValueError as e:
			self.report({"INFO"}, str(e))
			return {"CANCELLED"}
		context.window_manager.clipboard = made["folder"]
		context.scene.faceoff_status = (f"Request written: {made['folder']} (copied). Make the pictures in your Gemini app "
		                                f"(see README.txt there), then add them. Wanted: {', '.join(v['label'] for v in made['views'])}.")
		return {"FINISHED"}


class FACEOFF_OT_add_generated(bpy.types.Operator, ImportHelper):
	"""Add pictures made from the request. They are marked generated: they count for much less than photos, stay out of the texture, and are checked against your photos"""
	bl_idname = "faceoff.add_generated"
	bl_label = "Face-Off: add generated views"
	bl_options = {"REGISTER"}
	filter_glob: bpy.props.StringProperty(default="*.png;*.jpg;*.jpeg;*.webp", options={"HIDDEN"})
	files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement)
	directory: bpy.props.StringProperty(subtype="DIR_PATH")

	@classmethod
	def poll(cls, context):
		s = ui.session()
		return not ui.busy() and bool(s and s["views"])

	def execute(self, context):
		s = ui.session()
		paths = [os.path.join(self.directory, f.name) for f in self.files if f.name]
		job = VG.add_generated_job(s, paths)
		if job is None:
			self.report({"WARNING"}, "No new picture added")
			return {"CANCELLED"}
		ui.add_fit_steps(job)

		def done(ctx, job):
			bad = [n for n, w, m, c in VG.summary(s) if n in job.data["names"] and not c]
			ctx.scene.faceoff_status += " | Generated views added." + (f" No face found on: {', '.join(bad)} (not used)" if bad else "")
			ui.undo_step("add generated views")
		state = ui.run_job(context, job, done)
		if state is not None and state != "done":
			self.report({"ERROR"} if state == "failed" else {"INFO"}, context.scene.faceoff_status)
			return {"CANCELLED"}
		return {"FINISHED"}


def _gen_get(self):
	v = ui.active_view(bpy.context)
	return round(float(v.get("weight", GEN.WEIGHT)), 4) if v and GEN.is_generated(v) else 1.0


def _gen_set(self, value):
	v = ui.active_view(bpy.context)
	if v and GEN.is_generated(v):
		v["weight"] = v["weight_base"] = round(float(value), 4)      # the slider is a float32
		v.pop("consistency", None)
		E.save(ui.session())


class FACEOFF_PT_missing_views(T.HelpHeader, bpy.types.Panel):
	help_section = "missing_views"
	bl_idname = "FACEOFF_PT_missing_views"
	bl_label = "Missing views"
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
		res = W.check_result(s)
		if res:
			ui._draw_text(lay, MV.coverage_lines(s, res, advice=False))
		else:
			lay.label(text="Check the photos first.")
		lay.operator("faceoff.request_views", text="Make missing views", icon="IMAGE_PLANE")
		ui._draw_text(lay, ["Writes a request folder. Face-Off does not contact any image service."])
		lay.operator("faceoff.add_generated", text="Add generated views", icon="ADD")
		for name, weight, message, has_cam in VG.summary(s):
			box = lay.box()
			T.note(box, f"{name}  (generated, weight {weight:g})", icon="IMAGE_DATA", depth=2)
			T.note(box, message if has_cam else "No face found: not used.", depth=2)
		v = ui.active_view(context)
		if v and GEN.is_generated(v):
			lay.prop(context.scene, "faceoff_gen_weight", slider=True)


# ---------------------------------------------------------------- batch from the Edit menu
def _status_counts(out, total):
	"""(done, failed) so far, from each character's status.json. A file that cannot be read this moment (the batch
	is writing it: half a file, or Windows refusing to share it) is left for the next look."""
	done = failed = 0
	try:
		folders = os.listdir(out)
	except OSError:
		return done, failed
	for d in folders:
		try:
			with open(os.path.join(out, d, "status.json"), encoding="utf-8") as f:
				st = json.load(f).get("state")
		except (OSError, ValueError, AttributeError):
			continue
		done += st == "done"
		failed += st == "failed"
	return done, failed


def _say(text):
	"""The batch's line in the panel. There may be no scene to write to for a moment (a file is being opened)."""
	try:
		bpy.context.scene.faceoff_status = text
	except (AttributeError, RuntimeError, ReferenceError):
		pass


def batch_running():
	"""Whether a batch started from here is still at work (not merely remembered)."""
	p = _batch["proc"]
	return p is not None and p.poll() is None


def _poll():
	"""The timer: every two seconds while the batch runs. It must never raise, because Blender drops a timer that
	does, and the batch would then count as running until Blender was closed (the menu entry stayed grey)."""
	p = _batch["proc"]
	if p is None:
		return None
	try:
		return _look()
	except Exception as e:                  # noqa: BLE001
		E.log("batch progress not shown:", e)
		if p.poll() is None:
			return 2.0
		_batch["proc"] = None
		return None


def _look():
	p = _batch["proc"]
	done, failed = _status_counts(_batch["out"], _batch["total"])
	_say(f"Batch: {done + failed} of {_batch['total']} characters finished ({failed} failed)")
	if p.poll() is None:
		return 2.0
	_batch["proc"] = None
	report = os.path.join(_batch["out"], "batch_report.html")
	if os.path.exists(report):
		_say(f"Batch finished: {done} done, {failed} failed. Report opened.")
		import pathlib
		webbrowser.open(pathlib.Path(os.path.abspath(report)).as_uri())      # a space, # or % in the folder's name is escaped
	else:        # the command's own refusal or error, in its words (it was written to a log file)
		why = ""
		try:
			with open(_batch["log"], encoding="utf-8", errors="replace") as f:
				lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
			why = lines[-1] if lines else ""
		except OSError:
			pass
		_say("Batch stopped without a report" + (f": {why}" if why else "; run it from the command line to see why."))
	return None


class FACEOFF_OT_batch_run(bpy.types.Operator):
	"""Fit many characters from folders in the background (each sub-folder of the input folder is one character with its photos) and open the report when it ends"""
	bl_idname = "faceoff.batch_run"
	bl_label = "Face-Off batch"
	bl_options = {"REGISTER"}
	in_dir: bpy.props.StringProperty(name="Characters folder", subtype="DIR_PATH")
	out_dir: bpy.props.StringProperty(name="Results folder (new or empty)", subtype="DIR_PATH")
	texture: bpy.props.BoolProperty(name="Make textures", default=False)
	export: bpy.props.EnumProperty(
		name="Export for", default="none", description="Also write each head for a game engine, into its export folder",
		items=[("none", "No export", "Fit only")] + [(k, v["label"], v["note"]) for k, v in XP.PRESETS.items()])

	@classmethod
	def poll(cls, context):
		return not batch_running()

	def invoke(self, context, event):
		return context.window_manager.invoke_props_dialog(self, width=520)

	def execute(self, context):
		inp, out = bpy.path.abspath(self.in_dir), bpy.path.abspath(self.out_dir)
		if not os.path.isdir(inp) or not out:
			self.report({"ERROR"}, "Choose a folder of characters and a results folder")
			return {"CANCELLED"}
		from . import batch as B
		characters = B.discover(inp)            # the folders the batch will run (not those starting with . or _)
		if not characters:
			self.report({"ERROR"}, f"No character folders in {inp} (each character is a sub-folder with its photos)")
			return {"CANCELLED"}
		if os.path.isdir(out) and os.listdir(out):
			self.report({"ERROR"}, f"{out} is not empty. Nothing is overwritten: choose a new folder")
			return {"CANCELLED"}
		py = E.env_setting("PYTHON", "python")
		cmd = [py, "-I", os.path.join(E.HERE, "cli.py"), "batch", "--in", inp, "--out", out, "--light"]
		if self.texture:
			cmd.append("--texture")
		if self.export != "none":
			cmd += ["--export", self.export]
		log = os.path.join(tempfile.gettempdir(), f"faceoff_batch_{os.getpid()}.log")
		with open(log, "w", encoding="utf-8") as lf:
			proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
			                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
		_batch.update(proc=proc, out=out, total=len(characters), log=log)
		# persistent: Blender removes every other timer when a file is opened, and the batch goes on in the background
		if not bpy.app.timers.is_registered(_poll):
			bpy.app.timers.register(_poll, first_interval=2.0, persistent=True)
		context.scene.faceoff_status = "Batch started. Blender stays usable."
		return {"FINISHED"}


def _menu(self, context):
	self.layout.operator("faceoff.batch_run", text="Face-Off batch...", icon="FILE_FOLDER")


CLASSES = (FACEOFF_OT_request_views, FACEOFF_OT_add_generated, FACEOFF_PT_missing_views, FACEOFF_OT_batch_run)


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.Scene.faceoff_gen_weight = bpy.props.FloatProperty(
		name="Generated view weight", min=0.0, max=1.0, default=GEN.WEIGHT, get=_gen_get, set=_gen_set,
		description="How much this generated view's face points count, as a share of a photo's. The check can lower it further")
	bpy.types.TOPBAR_MT_edit.append(_menu)


def unregister():
	bpy.types.TOPBAR_MT_edit.remove(_menu)
	if hasattr(bpy.types.Scene, "faceoff_gen_weight"):
		del bpy.types.Scene.faceoff_gen_weight
	p = _batch["proc"]
	if p is not None and p.poll() is None:
		from . import batch as B       # the batch is stopped with everything it started
		B.kill_tree(p)
	_batch["proc"] = None
	if bpy.app.timers.is_registered(_poll):
		bpy.app.timers.unregister(_poll)
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
