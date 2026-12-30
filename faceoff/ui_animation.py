# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Animation panels (P4-05, P4-03, P4-04): under Expressions (ARKit), "Load and save animation", "Live" and
"Animation from video". Own register/unregister, called from ui.register/unregister.
"""
import bpy
from bpy_extras.io_utils import ExportHelper, ImportHelper

from . import anim_apply as A
from . import blendshapes as B
from . import guards as G
from . import live as LV
from . import video_job as V
from . import ui_text as T


def _ui():
	from . import ui
	return ui


def _after(context, status):
	_ui().refresh(context, status)
	context.scene.faceoff_anim_report = status


def head_of(context):
	"""The head the panel works on: the session's, else the one chosen in the scene (a default head with no photos yet)."""
	s = _ui().session()
	ob = bpy.data.objects.get(s["head"]) if s else None
	return ob or getattr(context.scene, "faceoff_head", None)


class _Op:
	@classmethod
	def poll(cls, context):
		ob = head_of(context)
		return not _ui().busy() and ob is not None and ob.type == "MESH" and G.poll_object_mode(cls, context)

	def head(self):
		return head_of(bpy.context)


class FACEOFF_OT_anim_load(_Op, bpy.types.Operator, ImportHelper):
	"""Load recorded face animation (.csv Live Link Face, .txt Face Cap, .json Audio2Face, .npz Face-Off) onto the head"""
	bl_idname = "faceoff.anim_load"
	bl_label = "Load animation"
	bl_options = {"REGISTER", "UNDO"}
	filter_glob: bpy.props.StringProperty(default="*.csv;*.txt;*.json;*.npz", options={"HIDDEN"})
	head_rotation: bpy.props.BoolProperty(name="Head rotation", default=False,
	                                      description="Also turn the head object as the file says")
	eye_rotation: bpy.props.BoolProperty(name="Eye rotation", default=False,
	                                     description="Not used yet: the eye-look shapes carry the eye movement")
	start_at_current: bpy.props.BoolProperty(name="Start at current frame", default=True,
	                                         description="Off starts at the scene's first frame")

	def execute(self, context):
		try:
			rep = A.load_file(self.head(), self.filepath, head_rotation=self.head_rotation, eye_rotation=self.eye_rotation,
			                  start_at_current=self.start_at_current)
		except B.BlendshapeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		_after(context, A.describe(rep))
		return {"FINISHED"}


class FACEOFF_OT_anim_save(_Op, bpy.types.Operator, ExportHelper):
	"""Save the head's animation as a Live Link Face CSV (60 rows a second), for other tools"""
	bl_idname = "faceoff.anim_save"
	bl_label = "Save animation as CSV"
	filename_ext = ".csv"
	filter_glob: bpy.props.StringProperty(default="*.csv", options={"HIDDEN"})

	def execute(self, context):
		try:
			n = A.save_csv(self.head(), self.filepath)
		except (B.BlendshapeError, OSError) as e:       # OSError: the file is open in a spreadsheet, or the folder is read-only
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		context.scene.faceoff_anim_report = f"Saved {n:,} rows to {self.filepath}."
		return {"FINISHED"}


def wrapped(layout, text, width=38):
	"""A long note over several lines, measured against the sidebar (width is no longer used)."""
	T.note(layout.column(align=True), text)


class FACEOFF_PT_animation(T.HelpHeader, bpy.types.Panel):
	help_section = "animation"
	bl_label = "Load and save animation"
	bl_idname = "FACEOFF_PT_animation"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_arkit"
	bl_options = {"DEFAULT_CLOSED"}

	def draw(self, context):
		lay = self.layout
		row = lay.row(align=True)
		row.operator("faceoff.anim_load", text="Load animation")
		row.operator("faceoff.anim_save", text="Save as CSV")
		if context.scene.faceoff_anim_report:
			wrapped(lay, context.scene.faceoff_anim_report)



# ---------------------------------------------------------------- Live (P4-03)
def _source_items(self, context):
	return [("0", "Camera 1", "The first camera"), ("1", "Camera 2", "The second camera"), ("2", "Camera 3", ""),
	        ("3", "Camera 4", ""), ("FILE", "Video file", "Play a video file as if it were the camera")]


def _smoothing_update(self, context):
	live = LV.current()
	if live is not None:
		live.set_smoothing(self.smoothing)


def _live_option_update(self, context):
	live = LV.current()
	if live is not None:
		live.mirror, live.head_turn = self.mirror, self.head_turn


class FaceOffLiveProps(bpy.types.PropertyGroup):
	source: bpy.props.EnumProperty(name="Camera", items=_source_items, description="Which camera to use, or a video file")
	filepath: bpy.props.StringProperty(name="Video", subtype="FILE_PATH", description="The video file to play as the camera")
	mirror: bpy.props.BoolProperty(name="Mirror", default=True, update=_live_option_update,
	                               description="Like a mirror: the side of the screen you move is the side the head moves")
	smoothing: bpy.props.FloatProperty(name="Smoothing", min=0.0, max=1.0, default=0.5, update=_smoothing_update,
	                                   description="0 is the raw tracking, 1 is very smooth but slower to follow")
	head_turn: bpy.props.BoolProperty(name="Head turn", default=True, update=_live_option_update,
	                                  description="Turn the head object as you turn yours")
	preview: bpy.props.BoolProperty(name="Show camera window", default=False,
	                                description="Open a small window with the camera picture (mirrored) beside Blender")


class FACEOFF_OT_live_start(_Op, bpy.types.Operator):
	"""Start copying the camera's face onto the head"""
	bl_idname = "faceoff.live_start"
	bl_label = "Start webcam"

	@classmethod
	def poll(cls, context):
		live = LV.current()
		return super().poll(context) and (live is None or live.state not in ("starting", "running"))

	def execute(self, context):
		p = context.scene.faceoff_live
		source = p.filepath if p.source == "FILE" else p.source
		if p.source == "FILE" and not source:
			self.report({"ERROR"}, "Choose a video file first.")
			return {"CANCELLED"}
		try:
			LV.start(self.head(), bpy.path.abspath(source) if p.source == "FILE" else source, mirror=p.mirror,
			         smoothing=p.smoothing, head_turn=p.head_turn, preview=p.preview, loop=p.source == "FILE")
		except LV.LiveError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_OT_live_stop(bpy.types.Operator):
	"""Stop copying the camera"""
	bl_idname = "faceoff.live_stop"
	bl_label = "Stop"
	bl_options = {"REGISTER", "UNDO"}       # Stop keeps a recording as an action: one undo step (U8)

	@classmethod
	def poll(cls, context):
		return LV.current() is not None

	def execute(self, context):
		live = LV.current()
		if live is not None and live.rec is not None:        # Stop while recording: the recording is kept, and said so
			rep = live.record_stop(start=context.scene.frame_current)
			context.scene.faceoff_anim_report = (f"Recorded {rep['frames']} frames to {rep['action']}." if rep
			                                     else "Nothing was recorded.")
		elif context.scene.faceoff_anim_report == "Recording...":
			context.scene.faceoff_anim_report = ""
		LV.stop()                                            # the line about a recording made earlier stays
		return {"FINISHED"}


class FACEOFF_OT_live_calibrate(bpy.types.Operator):
	"""Hold a neutral face for a second: what the camera sees now becomes the head's neutral"""
	bl_idname = "faceoff.live_calibrate"
	bl_label = "Calibrate neutral"

	@classmethod
	def poll(cls, context):
		live = LV.current()
		return live is not None and live.state == "running"

	def execute(self, context):
		LV.current().calibrate(1.0)
		return {"FINISHED"}


class FACEOFF_OT_live_record(bpy.types.Operator):
	"""Record what the head does as keyframes (an action named Live and the date), from the current frame"""
	bl_idname = "faceoff.live_record"
	bl_label = "Record"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		live = LV.current()
		return live is not None and live.state == "running"

	def execute(self, context):
		live = LV.current()
		if live.rec is None:
			live.record_start()
			context.scene.faceoff_anim_report = "Recording..."
			return {"FINISHED"}
		rep = live.record_stop(start=context.scene.frame_current)
		context.scene.faceoff_anim_report = (f"Recorded {rep['frames']} frames to {rep['action']}." if rep
		                                     else "Nothing was recorded.")
		return {"FINISHED"}


class FACEOFF_PT_live(T.HelpHeader, bpy.types.Panel):
	help_section = "live"
	bl_label = "Live"
	bl_idname = "FACEOFF_PT_live"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_arkit"
	bl_options = {"DEFAULT_CLOSED"}

	def draw(self, context):
		lay = self.layout
		p = context.scene.faceoff_live
		live = LV.current()
		running = live is not None and live.state in ("starting", "running")
		col = lay.column()
		col.enabled = not running
		col.prop(p, "source", text="")
		if p.source == "FILE":
			col.prop(p, "filepath", text="")
		row = lay.row(align=True)
		row.operator("faceoff.live_start", text="Start webcam")
		row.operator("faceoff.live_stop", text="Stop")
		if live is not None:
			lay.label(text=live.status_line(), icon="ERROR" if live.state == "error" else "NONE")
		row = lay.row(align=True)
		row.operator("faceoff.live_calibrate", text="Calibrate neutral")
		row.operator("faceoff.live_record", text="Stop recording" if live is not None and live.rec is not None else "Record")
		lay.prop(p, "smoothing", slider=True)
		row = lay.row(align=True)
		row.prop(p, "head_turn", toggle=True)
		row.prop(p, "mirror", toggle=True)
		c2 = lay.column()
		c2.enabled = not running
		c2.prop(p, "preview")



# ---------------------------------------------------------------- Animation from video (P4-04)
_MODES = ("FAST", "PRECISE")


def default_video_mode():
	"""Precise once the head has its own expression shapes (it fits those very shapes to the video), Fast before."""
	try:
		from . import personal_shapes as PS
		s = _ui().session()
		return "PRECISE" if s and PS.state(s) in ("personal", "stale") else "FAST"
	except Exception:           # noqa: BLE001 - drawing must never fail over a default
		return "FAST"


def _mode_get(self):
	chosen = self.get("mode_chosen")
	return chosen if chosen in (0, 1) else _MODES.index(default_video_mode())


def _mode_set(self, value):
	self["mode_chosen"] = int(value)             # once chosen by hand it stays


class FaceOffVideoProps(bpy.types.PropertyGroup):
	filepath: bpy.props.StringProperty(name="Video", subtype="FILE_PATH", description="A video of a face (a phone clip, a webcam recording)")
	start_frame: bpy.props.IntProperty(name="Start frame", default=1, description="The scene frame the first video frame goes on")
	mode: bpy.props.EnumProperty(name="Mode", items=[
		("FAST", "Fast", "MediaPipe's own expression scores: quick, the same on any face"),
		("PRECISE", "Precise", "Fits the head's own shapes to the face points in every frame: slower, follows this head")],
		get=_mode_get, set=_mode_set,
		description="Precise is chosen for you once the expressions have been fitted to this head; pick either to keep it")
	smoothing: bpy.props.FloatProperty(name="Smoothing", min=0.0, max=1.0, default=0.5,
	                                   description="0 keeps every wobble, 1 is very smooth; blinks are smoothed less so none is lost")
	head_motion: bpy.props.EnumProperty(name="Head motion", items=[
		("ROTATION", "Rotation", "Turn the head as the face turns"), ("NONE", "None", "Leave the head still")], default="ROTATION")
	add_audio: bpy.props.BoolProperty(name="Add audio", default=True, description="Put the video's sound on the timeline")


class FACEOFF_OT_video_make(_Op, bpy.types.Operator):
	"""Track the face in the video and make an animation of the head from it"""
	bl_idname = "faceoff.video_make"
	bl_label = "Make animation"
	bl_options = {"REGISTER"}       # its undo step is made when the job ends: in a window this button returns at once,
	                                # and a step taken then held the head before the animation, with none after it

	def execute(self, context):
		p = context.scene.faceoff_video
		ui = _ui()
		if not p.filepath:
			self.report({"ERROR"}, "Choose a video file first.")
			return {"CANCELLED"}
		try:
			job = V.make_job(self.head(), bpy.path.abspath(p.filepath), session=ui.session(), mode=p.mode.lower(),
			                 smoothing=p.smoothing, head_motion=p.head_motion.lower(), add_audio=p.add_audio, start=p.start_frame)
		except (V.VideoError, B.BlendshapeError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}

		def done(ctx, job):
			ctx.scene.faceoff_anim_report = V.describe(job.data["report"])
			ui.refresh(ctx, "Animation made from the video.")
			ui.undo_step("animation from video")
		try:
			ui.run_job(context, job, done)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		if job.state == "failed":
			self.report({"ERROR"}, job.error)
		return {"FINISHED"}


class FACEOFF_PT_video(T.HelpHeader, bpy.types.Panel):
	help_section = "video"
	bl_label = "Animation from video"
	bl_idname = "FACEOFF_PT_video"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_arkit"
	bl_options = {"DEFAULT_CLOSED"}

	def draw(self, context):
		lay = self.layout
		p = context.scene.faceoff_video
		lay.prop(p, "filepath", text="")
		lay.prop(p, "start_frame")
		lay.prop(p, "mode", expand=True)
		lay.prop(p, "smoothing", slider=True)
		lay.prop(p, "head_motion", expand=True)
		lay.prop(p, "add_audio")
		lay.operator("faceoff.video_make", text="Make animation")
		if _ui().busy():
			lay.label(text="Working: press Cancel in the Face-Off panel to keep what is done.")


CLASSES = (FACEOFF_OT_anim_load, FACEOFF_OT_anim_save, FACEOFF_PT_animation,
           FaceOffLiveProps, FACEOFF_OT_live_start, FACEOFF_OT_live_stop, FACEOFF_OT_live_calibrate, FACEOFF_OT_live_record, FACEOFF_PT_live,
           FaceOffVideoProps, FACEOFF_OT_video_make, FACEOFF_PT_video)


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.Scene.faceoff_anim_report = bpy.props.StringProperty()
	bpy.types.Scene.faceoff_live = bpy.props.PointerProperty(type=FaceOffLiveProps)
	bpy.types.Scene.faceoff_video = bpy.props.PointerProperty(type=FaceOffVideoProps)
	LV.register()


def unregister():
	LV.unregister()
	del bpy.types.Scene.faceoff_video
	del bpy.types.Scene.faceoff_live
	del bpy.types.Scene.faceoff_anim_report
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
