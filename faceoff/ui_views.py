# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off panels and operators for photos, the camera, aligning one photo, help and defaults (P1-05, 06, 07, 14).

Four sub-panels under the main Face-Off panel: Photo (back to 3D, the photo menu, exposure and gamma), Camera,
Align and Help. They all act on the photo chosen in step 2 (scene.faceoff_active). The logic is in views.py; this file
only asks, shows and refreshes. ui.py calls register() and unregister() here.
"""
import os

import bpy
from bpy.app.handlers import persistent
from bpy_extras.io_utils import ImportHelper

from . import engine as E
from . import guards as G
from . import help_texts as H
from . import prefs
from . import ui
from . import ui_text as T
from . import views as V

_pick = {"faces": None, "name": None, "handler": None, "hover": None, "turn": 0.0}


# ---------------------------------------------------------------- helpers
def _active(context):
	return ui.active_view(context)


def _done(context, status):
	ui.refresh(context, status)


def _quick_refit(context):
	"""After the camera changed: place the cameras again from the pins, then a quick shape fit."""
	ok = ui.fit(context, pose_only=True)
	if ok:
		ui.fit(context, quick=True)
	return ok


def _show(context, name):
	"""Make the camera and the picture of this photo current again (after the file or the turn changed)."""
	s = ui.session()
	V.reload_pictures(s, name, context.scene)


def help_lines(section):
	h = H.HELP[section]
	lines = []
	for p in h["lines"]:
		lines += H.wrap(p)
	lines.append("")
	lines += H.wrap("Tip: " + h["tip"])
	return h["title"], lines


# ---------------------------------------------------------------- per-photo values as scene properties
def _get_view_value(key, default):
	def getter(self):
		v = _active(bpy.context)
		return float(v.get(key, default)) if v else float(default)
	return getter


def _exposure_set(self, value):
	v = _active(bpy.context)
	if v:
		V.set_tone(ui.session(), v["name"], exposure=value)
		E.save(ui.session())


def _gamma_set(self, value):
	v = _active(bpy.context)
	if v:
		V.set_tone(ui.session(), v["name"], gamma=value)
		E.save(ui.session())


def _focal_get(self):
	v = _active(bpy.context)
	return V.focal35_of(v) if v and v.get("auto_focal") and v.get("focal_35mm_fitted") is None else \
		(float(v.get("focal_35mm_fitted") or v["focal_35mm"]) if v and v.get("auto_focal") else (float(v["focal_35mm"]) if v else 35.0))


def _focal_set(self, value):
	ctx = bpy.context
	v = _active(ctx)
	if v:
		V.set_focal(ui.session(), v["name"], value)
		_quick_refit(ctx)


def _estimate_get(self):
	v = _active(bpy.context)
	return bool(v.get("auto_focal")) if v else False


def _estimate_set(self, value):
	ctx = bpy.context
	v = _active(ctx)
	if v:
		V.set_estimate(ui.session(), v["name"], value)
		_quick_refit(ctx)


def _sensor_get(key):
	def getter(self):
		v = _active(bpy.context)
		return float(v.get(key, -1.0)) if v else -1.0
	return getter


def _sensor_set(key):
	def setter(self, value):
		v = _active(bpy.context)
		if v:
			V.set_sensor(ui.session(), v["name"], **{("width" if key == "sensor_w" else "height"): value})
			E.save(ui.session())
	return setter


# ---------------------------------------------------------------- operators: photo
class FACEOFF_OT_view_delete(bpy.types.Operator):
	"""Delete this photo and its camera from the scene (the picture file is not touched)"""
	bl_idname = "faceoff.view_delete"
	bl_label = "Delete photo"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		return not ui.busy() and _active(context) is not None and G.poll_object_mode(cls, context)

	def invoke(self, context, event):
		return context.window_manager.invoke_confirm(self, event, title="Delete this photo?",
		                                             message=f"Delete {_active(context)['name']} and its camera?", confirm_text="Delete")

	def execute(self, context):
		s = ui.session()
		name = _active(context)["name"]
		left = V.delete_view(s, name)
		context.scene.faceoff_active = ""
		if left and any(len(v["pins"]) >= 4 for v in s["views"]):
			ui.fit(context)
		_done(context, f"Deleted {name}. {left} photo{'s' if left != 1 else ''} left.")
		return {"FINISHED"}


class FACEOFF_OT_view_change_file(bpy.types.Operator, ImportHelper):
	"""Use another picture for this photo. The face is found again; pins you placed stay when the size is the same"""
	bl_idname = "faceoff.view_change_file"
	bl_label = "Change file"
	bl_options = {"REGISTER"}
	filter_glob: bpy.props.StringProperty(default="*.png;*.jpg;*.jpeg;*.webp;*.tif;*.tiff;*.bmp", options={"HIDDEN"})

	@classmethod
	def poll(cls, context):
		return not ui.busy() and _active(context) is not None and G.poll_object_mode(cls, context)

	def execute(self, context):
		s = ui.session()
		name = _active(context)["name"]
		job = V.replace_job(s, name, self.filepath)
		ui.add_fit_steps(job)

		def done(ctx, j):
			v = E.get_view(s, name)
			if v.get("cam"):
				ui.look_through(ctx, name)
				V.apply_tone(s, name)
				ctx.scene.faceoff_status += E.faces_note(s, [name])
			else:
				# the new picture has no face that could be found: no camera, no miss, and say so
				E.start_camera(s, v)
				E.place_cameras(s, ctx.scene)
				ui.look_through(ctx, name)
				V.apply_tone(s, name)
				ui.refresh(ctx, f"No face found in the new picture of {name}. It has no camera now and is left out of "
				                f"the fit: place at least {E.HAND_MIN_PINS} pins by hand (Edit pins on this photo), or choose "
				                "another file.")
				self.report({"WARNING"}, f"No face found in the new picture of {name}")
			ui.undo_step("change file")
		state = ui.run_job(context, job, done)
		if state is not None and state != "done":
			self.report({"ERROR"} if state == "failed" else {"INFO"}, context.scene.faceoff_status)
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_OT_view_rotate(bpy.types.Operator):
	"""Turn this photo by quarter turns; its pins and camera turn with it"""
	bl_idname = "faceoff.view_rotate"
	bl_label = "Rotate photo"
	bl_options = {"REGISTER", "UNDO"}
	turns: bpy.props.IntProperty(default=1)
	reset: bpy.props.BoolProperty(default=False)

	@classmethod
	def poll(cls, context):
		return not ui.busy() and _active(context) is not None and G.poll_object_mode(cls, context)

	def execute(self, context):
		s = ui.session()
		name = _active(context)["name"]
		try:
			if self.reset:
				V.reset_rotation(s, name)
			else:
				V.rotate_view(s, name, self.turns)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		_show(context, name)
		_done(context, f"{name} is turned {E.get_view(s, name).get('rotation', 0) * 90} degrees")
		return {"FINISHED"}


class FACEOFF_OT_view_hint(bpy.types.Operator):
	"""Say from where this photo was taken (it shows no face): the camera is placed again from the head's outline near that side"""
	bl_idname = "faceoff.view_hint"
	bl_label = "Which way does the head face?"
	bl_options = {"REGISTER", "UNDO"}
	way: bpy.props.EnumProperty(items=[("front", "Front", "The photo shows the face"), ("left", "Left", "The photo shows the head's left side"),
	                                   ("back", "Back", "The photo shows the back of the head"),
	                                   ("right", "Right", "The photo shows the head's right side")], default="back")

	@classmethod
	def poll(cls, context):
		return not ui.busy() and _active(context) is not None and G.poll_object_mode(cls, context)

	def execute(self, context):
		s = ui.session()
		name = _active(context)["name"]
		placed = E.direction_hint(s, name, self.way)
		E.place_cameras(s, context.scene)
		_show(context, name)
		if placed:
			_done(context, f"{name}: the camera was placed again, looking at the {self.way} of the head")
		else:
			_done(context, f"{name}: no camera could be found from the outline; it is shown from the {self.way}, ready for pins")
		return {"FINISHED"}


class FACEOFF_OT_view_info(bpy.types.Operator):
	"""Show what the picture file says about itself: size, camera, lens, date"""
	bl_idname = "faceoff.view_info"
	bl_label = "Image info"
	lines = []

	@classmethod
	def poll(cls, context):
		return _active(context) is not None

	def invoke(self, context, event):
		FACEOFF_OT_view_info.lines = V.image_info(ui.session(), _active(context)["name"])["lines"]
		return context.window_manager.invoke_popup(self, width=340)

	def draw(self, context):
		for line in FACEOFF_OT_view_info.lines:
			self.layout.label(text=line)

	def execute(self, context):
		return {"FINISHED"}


# "Back to 3D" (faceoff.back_to_3d) is the pin tool's operator (pin_tool.py): it also leaves pin mode properly.


class FACEOFF_OT_tone_reset(bpy.types.Operator):
	"""Put exposure or gamma of this photo back to normal"""
	bl_idname = "faceoff.tone_reset"
	bl_label = "Reset"
	bl_options = {"REGISTER", "UNDO"}
	which: bpy.props.StringProperty(default="both")

	@classmethod
	def poll(cls, context):
		return _active(context) is not None

	def execute(self, context):
		V.reset_tone(ui.session(), _active(context)["name"], self.which)
		_done(context, "")
		return {"FINISHED"}


class FACEOFF_MT_view_menu(bpy.types.Menu):
	bl_idname = "FACEOFF_MT_view_menu"
	bl_label = "Photo"

	def draw(self, context):
		lay = self.layout
		lay.operator("faceoff.view_change_file", icon="FILE_FOLDER")
		op = lay.operator("faceoff.view_rotate", text="Rotate right", icon="LOOP_FORWARDS")
		op.turns, op.reset = 1, False
		op = lay.operator("faceoff.view_rotate", text="Rotate left", icon="LOOP_BACK")
		op.turns, op.reset = -1, False
		op = lay.operator("faceoff.view_rotate", text="Reset rotation")
		op.reset = True
		lay.operator("faceoff.view_info", icon="INFO")
		lay.separator()
		lay.operator("faceoff.view_delete", icon="TRASH")


# ---------------------------------------------------------------- operators: camera
class FACEOFF_OT_camera_op(bpy.types.Operator):
	"""Camera actions for this photo"""
	bl_idname = "faceoff.camera_op"
	bl_label = "Camera"
	bl_options = {"REGISTER", "UNDO"}
	action: bpy.props.EnumProperty(items=[("reset_camera", "Reset camera", "Place the camera again so the model is centred in the view"),
	                                      ("reset_view", "Reset view", "Remove every pin and the camera of this photo"),
	                                      ("exif_one", "Read EXIF", "Take the lens and sensor from this photo's file again"),
	                                      ("exif_all", "Read EXIF for all", "Take the lens and sensor from every photo's file again")])

	@classmethod
	def description(cls, context, props):
		return {"reset_camera": "Place the camera again from the pins (the shape stays)",
		        "reset_view": "Remove every pin and the camera of this photo",
		        "exif_one": "Take the lens and sensor from this photo's file again",
		        "exif_all": "Take the lens and sensor from every photo's file again"}[props.action]

	@classmethod
	def poll(cls, context):
		return not ui.busy() and _active(context) is not None and G.poll_object_mode(cls, context)

	def execute(self, context):
		s = ui.session()
		name = _active(context)["name"]
		if self.action == "reset_camera":
			rep = V.reset_camera(s, name)
			_done(context, "Camera placed again" if rep.get("ok") else "Not placed: " + rep.get("why", "unknown"))
			if rep.get("ok"):
				ui.fit(context, quick=True)
		elif self.action == "reset_view":
			V.reset_view(s, name)
			E.place_cameras(s, context.scene)
			_done(context, f"All pins and the camera of {name} removed. Press Align this photo to place them again, "
			               "or place pins by hand (Edit pins on this photo).")
		else:
			names = V.read_exif(s, name if self.action == "exif_one" else None)
			if names:
				_quick_refit(context)
				_done(context, "Lens read from the file of: " + ", ".join(names))
			else:
				_done(context, "The file has no lens information. The focal length is unchanged.")
		return {"FINISHED"}


# ---------------------------------------------------------------- operators: align
def _after_align(context, name, rep):
	s = ui.session()
	if rep.get("ok") and E.get_view(s, name).get("cam"):
		ui.look_through(context, name)
		V.apply_tone(s, name)
		worst = E.get_view(s, name).get("rms_px")
		_done(context, f"{name} aligned. Average miss {worst:.1f} px")
	else:
		_done(context, "Not aligned: " + rep.get("why", "the fit did not work") + ". Place pins by hand.")
	ui.undo_step("align photo")


class FACEOFF_OT_align_view(bpy.types.Operator):
	"""Find the face in this photo again and place the head on it (pins you placed by hand stay)"""
	bl_idname = "faceoff.align_view"
	bl_label = "Align this photo"
	bl_options = {"REGISTER"}
	turn: bpy.props.FloatProperty(default=0.0)

	@classmethod
	def poll(cls, context):
		return not ui.busy() and _active(context) is not None and G.poll_object_mode(cls, context)

	def execute(self, context):
		s = ui.session()
		name = _active(context)["name"]
		job = V.detect_faces_job(s, name)
		turn = self.turn

		def done(ctx, j):
			faces = j.data.get("faces") or []
			if not faces:
				v = E.get_view(s, name)
				if not v.get("cam"):                  # show it through a starting camera (turned, if asked), ready for pins
					if turn:
						V.turn_head(s, name, turn)
					else:
						E.start_camera(s, v)
					E.place_cameras(s, ctx.scene)
					ui.look_through(ctx, name)
				ui.refresh(ctx, f"No face found in this photo. Place at least {E.HAND_MIN_PINS} pins by hand "
				                "(Edit pins on this photo); the Turn buttons bring the head round first.")
				return
			if len(faces) > 1 and not bpy.app.background and ctx.window is not None:
				start_pick(ctx, name, faces, turn)
				return
			_after_align(ctx, name, V.realign_apply(s, name, faces, 0, turn))
		state = ui.run_job(context, job, done)
		if state is not None and state != "done":
			self.report({"ERROR"} if state == "failed" else {"INFO"}, context.scene.faceoff_status)
			return {"CANCELLED"}
		return {"FINISHED"}


def _pick_draw():
	import gpu
	from gpu_extras.batch import batch_for_shader
	ctx = bpy.context
	s = ui.session()
	if not _pick["faces"] or not s:
		return
	rect = ui.frame_rect(ctx)
	if rect is None:
		return
	view = E.get_view(s, _pick["name"])
	shader = gpu.shader.from_builtin("UNIFORM_COLOR")
	gpu.state.blend_set("ALPHA")
	gpu.state.line_width_set(3.0)
	for i, f in enumerate(_pick["faces"]):
		x0, y0, x1, y1 = f["box"]
		a = ui.photo_to_screen(view, rect, x0, y0)
		b = ui.photo_to_screen(view, rect, x1, y1)
		pts = [(a[0], a[1]), (b[0], a[1]), (b[0], b[1]), (a[0], b[1])]
		batch = batch_for_shader(shader, "LINE_LOOP", {"pos": pts})
		shader.bind()
		shader.uniform_float("color", (1.0, 0.35, 0.1, 1.0) if i == _pick["hover"] else (0.2, 0.45, 1.0, 1.0))
		batch.draw(shader)
	gpu.state.line_width_set(1.0)
	gpu.state.blend_set("NONE")


def start_pick(context, name, faces, turn=0.0):
	"""Show a box round each face; the next click on a box chooses it."""
	_pick.update({"faces": faces, "name": name, "hover": None, "turn": turn})
	ui.look_through(context, name)
	if _pick["handler"] is None:
		_pick["handler"] = bpy.types.SpaceView3D.draw_handler_add(_pick_draw, (), "WINDOW", "POST_PIXEL")
	context.scene.faceoff_status = "Several faces: click the one to use. Esc cancels."
	bpy.ops.faceoff.pick_face("INVOKE_DEFAULT")


def _end_pick(context):
	if _pick["handler"] is not None:
		bpy.types.SpaceView3D.draw_handler_remove(_pick["handler"], "WINDOW")
		_pick["handler"] = None
	_pick.update({"faces": None, "hover": None})
	for area in context.screen.areas:
		area.tag_redraw()


def face_at(faces, view, rect, mx, my):
	"""Index of the face box under a screen point, or None."""
	px, py = ui.screen_to_photo(view, rect, mx, my)
	for i, f in enumerate(faces):
		x0, y0, x1, y1 = f["box"]
		if x0 <= px <= x1 and y0 <= py <= y1:
			return i
	return None


class FACEOFF_OT_pick_face(bpy.types.Operator):
	"""Click the face to use. Esc cancels"""
	bl_idname = "faceoff.pick_face"
	bl_label = "Pick face"

	def _where(self, context, event):
		for area in context.screen.areas:
			if area.type != "VIEW_3D":
				continue
			for r in area.regions:
				if r.type == "WINDOW" and r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height:
					return r, area.spaces.active.region_3d, event.mouse_x - r.x, event.mouse_y - r.y
		return None

	def invoke(self, context, event):
		context.window_manager.modal_handler_add(self)
		return {"RUNNING_MODAL"}

	def modal(self, context, event):
		if _pick["faces"] is None:
			return {"CANCELLED"}
		if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
			_end_pick(context)
			context.scene.faceoff_status = "Cancelled. Nothing was changed."
			return {"CANCELLED"}
		w = self._where(context, event)
		if w is None:
			return {"PASS_THROUGH"}
		region, rv3d, mx, my = w
		s = ui.session()
		view = E.get_view(s, _pick["name"])
		rect = ui.frame_rect(context, region, rv3d)
		if rect is None:
			return {"PASS_THROUGH"}
		hit = face_at(_pick["faces"], view, rect, mx, my)
		if hit != _pick["hover"]:
			_pick["hover"] = hit
			region.tag_redraw()
		if event.type == "LEFTMOUSE" and event.value == "PRESS":
			faces, name, turn = _pick["faces"], _pick["name"], _pick["turn"]
			_end_pick(context)
			if hit is None:
				context.scene.faceoff_status = "No face chosen. Nothing was changed."
				return {"CANCELLED"}
			_after_align(context, name, V.realign_apply(s, name, faces, hit, turn))
			return {"FINISHED"}
		return {"RUNNING_MODAL"} if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"} else {"PASS_THROUGH"}


# ---------------------------------------------------------------- operators: help
class FACEOFF_OT_help(bpy.types.Operator):
	"""Show help for this part of the panel"""
	bl_idname = "faceoff.help"
	bl_label = "Help"
	section: bpy.props.StringProperty(default="photos")
	shown = ("", [])

	def invoke(self, context, event):
		FACEOFF_OT_help.shown = help_lines(self.section)
		return context.window_manager.invoke_popup(self, width=380)

	def draw(self, context):
		title, lines = FACEOFF_OT_help.shown
		self.layout.label(text=title, icon="QUESTION")
		for line in lines:
			self.layout.label(text=line)
		self.layout.operator("faceoff.open_manual", text=H.MORE, icon="HELP").section = self.section      # P11-01

	def execute(self, context):
		return {"FINISHED"}


# ---------------------------------------------------------------- panels
class _SubPanel(T.HelpHeader):
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	help_section = "photos"


class FACEOFF_PT_views(_SubPanel, bpy.types.Panel):
	bl_idname = "FACEOFF_PT_views"
	bl_label = "Photo"
	help_section = "views"
	bl_options = {"DEFAULT_CLOSED"}

	@classmethod
	def poll(cls, context):
		return bool(ui.session() and ui.session()["views"])

	def draw(self, context):
		sc = context.scene
		lay = self.layout
		v = _active(context)
		if v is None:
			lay.label(text="Click a photo in step 2 first.", icon="INFO")
			return
		row = lay.row(align=True)
		row.label(text=v["name"], icon="IMAGE_DATA")
		row.menu("FACEOFF_MT_view_menu", text="", icon="DOWNARROW_HLT")
		# Back to 3D is in step 3; Exposure and Gamma are the Background group of Appearance
		if v.get("rotation"):
			lay.label(text=f"Turned {v['rotation'] * 90} degrees")


class FACEOFF_PT_camera(_SubPanel, bpy.types.Panel):
	bl_idname = "FACEOFF_PT_camera"
	bl_label = "Camera"
	help_section = "camera"
	bl_options = {"DEFAULT_CLOSED"}

	@classmethod
	def poll(cls, context):
		return bool(ui.session() and ui.session()["views"])

	def draw(self, context):
		sc = context.scene
		lay = self.layout
		v = _active(context)
		if v is None:
			lay.label(text="Click a photo in step 2 first.", icon="INFO")
			return
		lay.prop(sc, "faceoff_estimate")
		row = lay.row()
		row.enabled = not v.get("auto_focal")
		row.prop(sc, "faceoff_focal")
		src = {"exif": "from the photo file (EXIF)", "default": "the default", "user": "typed by you",
		       "fitted": "worked out by the fit"}[V.focal_source(v)]
		lay.label(text=f"Focal length is {src}")
		if v.get("auto_focal") and v.get("focal_35mm_fitted"):
			lay.label(text=f"Fitted: {v['focal_35mm_fitted']:.0f} mm")
		box = lay.box()
		box.label(text="Sensor (mm, -1 = not known)")
		row = box.row(align=True)
		row.prop(sc, "faceoff_sensor_w", text="Width")
		row.prop(sc, "faceoff_sensor_h", text="Height")
		warn = V.sensor_warning(v)
		if warn:
			ui._draw_text(box, [warn], icon="ERROR")
		row = lay.row(align=True)
		row.operator("faceoff.camera_op", text="Reset camera").action = "reset_camera"
		row.operator("faceoff.camera_op", text="Reset view").action = "reset_view"
		row = lay.row(align=True)
		row.operator("faceoff.camera_op", text="Read EXIF").action = "exif_one"
		row.operator("faceoff.camera_op", text="All photos").action = "exif_all"


class FACEOFF_PT_align(_SubPanel, bpy.types.Panel):
	bl_idname = "FACEOFF_PT_align"
	bl_label = "Align"
	help_section = "align"
	bl_options = {"DEFAULT_CLOSED"}

	@classmethod
	def poll(cls, context):
		return bool(ui.session() and ui.session()["views"])

	def draw(self, context):
		lay = self.layout
		if _active(context) is None:
			lay.label(text="Click a photo in step 2 first.", icon="INFO")
			return
		lay.operator("faceoff.align_view", icon="USER").turn = 0.0
		row = lay.row(align=True)
		row.operator("faceoff.align_view", text="Turn left 45", icon="TRIA_LEFT").turn = 45.0
		row.operator("faceoff.align_view", text="Turn right 45", icon="TRIA_RIGHT").turn = -45.0
		lay.label(text="Turning helps photos from the side.")
		v = _active(context)
		if v.get("cam_source") in ("outline", "hint") or (not v.get("found") and not v.get("cam")):
			lay.separator()
			lay.label(text="Which way does the head face?")
			row = lay.row(align=True)
			for way, text in (("front", "Front"), ("left", "Left"), ("back", "Back"), ("right", "Right")):
				row.operator("faceoff.view_hint", text=text).way = way


class FACEOFF_PT_help(_SubPanel, bpy.types.Panel):
	bl_idname = "FACEOFF_PT_help"
	bl_label = "Help and defaults"
	help_section = "preferences"
	bl_options = {"DEFAULT_CLOSED"}
	bl_order = 100                       # after every other section, whichever module registered it

	def draw(self, context):
		lay = self.layout
		col = lay.column(align=True)
		for key in H.MENU:
			col.operator("faceoff.help", text=H.HELP[key]["title"], icon="QUESTION").section = key
		lay.operator("faceoff.open_defaults", icon="PREFERENCES")


# ---------------------------------------------------------------- handlers, register
@persistent
def _after_file_or_undo(*_):
	"""The photos' own exposure and gamma are shown again after a file is opened or an undo."""
	try:
		V.reapply_all(ui.session())
	except Exception as e:
		E.log("tone not reapplied:", e)


CLASSES = (FACEOFF_OT_view_delete, FACEOFF_OT_view_change_file, FACEOFF_OT_view_rotate, FACEOFF_OT_view_info,
           FACEOFF_OT_tone_reset, FACEOFF_MT_view_menu, FACEOFF_OT_camera_op,
           FACEOFF_OT_align_view, FACEOFF_OT_view_hint, FACEOFF_OT_pick_face, FACEOFF_OT_help,
           FACEOFF_PT_views, FACEOFF_PT_camera, FACEOFF_PT_align, FACEOFF_PT_help)
_HANDLERS = ("load_post", "undo_post", "redo_post")
_PROPS = ("faceoff_exposure", "faceoff_gamma", "faceoff_focal", "faceoff_estimate", "faceoff_sensor_w", "faceoff_sensor_h")


def register():
	prefs.register()
	for c in CLASSES:
		bpy.utils.register_class(c)
	S = bpy.types.Scene
	S.faceoff_exposure = bpy.props.FloatProperty(
		name="Exposure", min=-10.0, max=10.0, soft_min=-4.0, soft_max=4.0, default=0.0,
		get=_get_view_value("exposure", 0.0), set=_exposure_set,
		description="Make this photo lighter or darker while you work. Only the display changes, never the texture")
	S.faceoff_gamma = bpy.props.FloatProperty(
		name="Gamma", min=0.01, max=10.0, soft_min=0.1, soft_max=4.0, default=1.0,
		get=_get_view_value("gamma", 1.0), set=_gamma_set,
		description="Change the mid-tones of this photo while you work. Only the display changes, never the texture")
	S.faceoff_focal = bpy.props.FloatProperty(
		name="Focal length", min=5.0, max=1000.0, soft_max=300.0, default=35.0, precision=1, get=_focal_get, set=_focal_set,
		description="Lens of this photo in 35 mm terms. Greyed while the focal length is estimated")
	S.faceoff_estimate = bpy.props.BoolProperty(
		name="Estimate focal length", default=True, get=_estimate_get, set=_estimate_set,
		description="Let the fit work out the lens from the pins. Switch off to keep the focal length as it is")
	S.faceoff_sensor_w = bpy.props.FloatProperty(name="Sensor width", min=-1.0, max=100.0, default=-1.0,
	                                             get=_sensor_get("sensor_w"), set=_sensor_set("sensor_w"))
	S.faceoff_sensor_h = bpy.props.FloatProperty(name="Sensor height", min=-1.0, max=100.0, default=-1.0,
	                                             get=_sensor_get("sensor_h"), set=_sensor_set("sensor_h"))
	for name in _HANDLERS:
		if _after_file_or_undo not in getattr(bpy.app.handlers, name):
			getattr(bpy.app.handlers, name).append(_after_file_or_undo)


def unregister():
	for name in _HANDLERS:
		if _after_file_or_undo in getattr(bpy.app.handlers, name):
			getattr(bpy.app.handlers, name).remove(_after_file_or_undo)
	if _pick["handler"] is not None:
		bpy.types.SpaceView3D.draw_handler_remove(_pick["handler"], "WINDOW")
		_pick["handler"] = None
	for p in _PROPS:
		if hasattr(bpy.types.Scene, p):
			delattr(bpy.types.Scene, p)
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
	prefs.unregister()
