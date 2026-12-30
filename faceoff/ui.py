# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off panel for Blender (3D view, press N, tab "Face-Off").

Everything here calls engine.py, the same code the command line uses, on the same session, so the owner
can open a session made on the command line and carry on, and the other way round.

The whole tool is one panel, top to bottom:
	1 Head      pick the head mesh
	2 Photos    add photos (they are fitted at once); click a photo to look through its camera
	3 Fix       "Edit pins": click the model to drop a pin, drag it to where that spot is in the photo
	4 Look      fade between photo and model, wireframe, show the automatic points
	5 Fit       stiffness and symmetry, fit again, start over
	6 Texture   make the head's texture from the photos

Installed as a Blender extension (see __init__.py), the panel stays hidden until it is turned on with the
shortcut Shift Q, then A (or Edit > Turn Face-Off on). The same keys turn it off. open_ui.py still works on
its own for one Blender run when the extension is not installed.
"""
import os
import time

import bpy
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy_extras.io_utils import ImportHelper
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader

from . import engine as E
from . import guards as G
from . import jobs as J
from . import ui_text as T

PICK_PX = 12
CAMERA_SPECK = 0.001         # a photo camera's outline size outside pin mode (metres)
_state = {"session": None, "proj": {}, "net": {}, "topo": None, "pin_mode": False, "drag": None,
          "handler": None, "bvh_dirty": True, "notes": [], "broken": None, "job": None, "job_done": None}


# the net, the pins' drawing and the pin tool live in their own modules (P1-08 to P1-10); the names stay here
from .appearance import _net_for, _topology, draw_pins  # noqa: E402,F401
from .pin_tool import FACEOFF_OT_pins  # noqa: E402,F401
from . import pin_tool, ui_appearance, ui_model  # noqa: E402


# ---------------------------------------------------------------- session helpers
def session(create_for=None):
	s = _state["session"]
	if s is None:
		if _state["broken"] is None:
			try:
				s = E.load(rehome=True)                   # (a copied .blend must not write into its old folder)
				_state["notes"] = list(E.load_notes)      # shown by the panel until the next change
			except E.SessionError as e:
				# say why once, and do not try again on every redraw
				_state["broken"] = str(e)
				_state["notes"] = [str(e)]
				E.log(str(e))
		if s is None and create_for is not None:
			if _state["broken"]:
				_keep_broken_session()
			s = E.new_session(create_for, out_dir=default_out_dir())
			name_default_head(s, create_for)
			for key in ("rigidity", "symmetry"):      # a slider moved before there was a session counts for it
				waiting = bpy.context.scene.get(WAITING + key) if bpy.context.scene else None
				if waiting is not None:
					s["settings"][key] = float(waiting)
			try:                                  # P1-14: a new head starts with the pin size, click distance and
				ui_appearance.apply_prefs(bpy.context.scene)      # net look from the preferences
			except (AttributeError, RuntimeError, OSError) as e:     # no scene to write to (drawing)
				E.log(f"appearance defaults not applied: {e}")
		_state["session"] = s
		if create_for is not None and s is not None:
			from . import ui_texture            # a new head shows the texture size from the preferences
			ui_texture.sync_from_session()
	return s


def name_default_head(s, head):
	"""A default head is named Male or Female in the head list, like a second head is (not FaceOff_Head)."""
	kind = default_head_kind(head)
	if kind:
		s["name"] = kind.title()


def _keep_broken_session():
	"""A stored session that could not be read is about to be replaced: keep its text under another name."""
	for name in (E.TEXT, E.OLD_TEXT):
		t = bpy.data.texts.get(name)
		if t is not None:
			t.name = "faceoff_session_unreadable.json"
	_state["broken"] = None


def panel_notes(s):
	"""What the panel says under its steps: what loading an older session did (until the next change), and
	for as long as it is true, that the shape must be fitted again or that the session keeps the older control
	layout."""
	notes = list(_state["notes"])
	if s and s.get("needs_refit") and E.F.REFIT_NOTE not in notes:
		notes.append(E.F.REFIT_NOTE)
	if s and not s["settings"].get("controls_visible_only") and E.F.LAYOUT_NOTE not in notes:
		notes.append(E.F.LAYOUT_NOTE)       # an older session keeps its control layout until Start over
	return notes


def default_out_dir():
	"""Where a session's files go: beside the .blend, or for an unsaved file FACEOFF_OUT_DIR, or a folder
	in the user's home. The Output folder of the preferences, when one is set, comes first."""
	chosen = E.prefs.output_dir()
	if chosen:
		return chosen
	if bpy.data.filepath:
		return os.path.dirname(bpy.data.filepath)
	return E.env_setting("OUT_DIR") or os.path.join(os.path.expanduser("~"), "faceoff_session")


def set_session(s):
	_state["session"] = s
	_state["notes"] = list(E.load_notes) if s is not None else []
	_state["broken"] = None
	_forget_drawing()
	from . import ui_texture            # the texture size shown follows the head (and the preferences)
	ui_texture.sync_from_session()


def _forget_drawing():
	_state["proj"].clear()
	_state["net"].clear()
	_state["topo"] = None


def _rebuild_drawing(s):
	"""Where each pin's mesh point is now, and the net, for every photo with a camera."""
	_state["proj"].clear()
	_state["net"].clear()
	if not s:
		return
	for v in s["views"]:
		if E.view_cam(v):                 # fitted, or a starting camera on a photo that is pinned by hand
			px, facing = E.projected(s, v)
			_state["proj"][v["name"]] = px
			try:
				_state["net"][v["name"]] = _net_for(s, px, facing)
			except Exception as e:      # the net is only a drawing aid; never let it stop a fit
				E.log("net not drawn:", e)


def undo_step(message):
	"""Make this the newest step of Blender's own undo (Edit > Undo History). The session is already in the
	.blend's text block by now (refresh saved it), so Ctrl+Z and Ctrl+Shift+Z bring the session back with the
	shape keys and cameras (P0-06). Operators flagged UNDO get a step by themselves; this is for pin edits inside
	pin mode and for jobs that end later."""
	try:
		bpy.ops.ed.undo_push(message="Face-Off: " + message)
	except RuntimeError as e:
		E.log("undo step not stored:", e)


def sync_cameras(context=None):
	"""Face-Off's cameras show their outline in the 3D view only in pin mode, and then only the current photo's:
	otherwise the outlines cross the head from every side."""
	ctx = context or bpy.context
	s = _state["session"]
	if not s:
		return
	for v in s["views"]:
		cam = bpy.data.objects.get("FF_" + v["name"])
		if cam is None:
			continue
		data = cam.data
		if "faceoff_display_size" not in data:
			data["faceoff_display_size"] = data.display_size
		hidden = not (_state["pin_mode"] and ctx.scene.faceoff_active == v["name"])
		# the outline is made a speck, not hidden: a hidden camera loses its photo behind the head in camera view
		size = CAMERA_SPECK if hidden else data["faceoff_display_size"]
		if data.display_size != size:
			data.display_size = size


def refresh(context, status=None):
	"""After any change: remember where each pin's mesh point is now, save, redraw."""
	s = session()
	_rebuild_drawing(s)
	sync_cameras(context)
	if s:
		E.save(s)
	if status is not None:
		context.scene.faceoff_status = status
		_state["notes"] = []
	for area in (context.screen.areas if context.screen else ()):
		area.tag_redraw()


# ---------------------------------------------------------------- long jobs (P0-05)
def busy():
	"""Whether a long job (adding photos, the texture) is running."""
	return _state["job"] is not None


def needs_fitted_photo(cls):
	"""poll() for what cannot work before a photo has a camera: Fit again, Start over, Make texture. When it says no,
	the button is grey and its tooltip gives the reason."""
	if busy():
		cls.poll_message_set("Face-Off is still working. Wait for it to finish, or press Cancel.")
		return False
	if not G.poll_object_mode(cls, bpy.context):        # U5: not in Edit, Sculpt or another mode
		return False
	s = session()
	if s is None or not s.get("views"):
		cls.poll_message_set("Choose a head (step 1) and add photos (step 2) first.")
		return False
	if E.find_head(s) is None:
		cls.poll_message_set(E.HEAD_GONE.format(name=s["head"]))
		return False
	if not any(v.get("cam") for v in s["views"]):
		cls.poll_message_set("No photo has a face on it yet. Add a photo that shows the face.")
		return False
	return True


def add_fit_steps(job):
	"""The last steps of a job that ends in a fit (adding photos, Align this photo): the fit, then the cameras of the
	photos without a face (P2-02). Both run on the main thread: held in one go they stopped Blender for 4 to 6 s, past
	what Windows allows before it says "Not responding", so the fit is a step of its own and the placing is done a
	piece at a time."""
	later = []

	def place(j):
		if later and E.FX.available("fit_noface"):
			from . import fit_noface
			yield from fit_noface.place_all_steps(session())
		for rest_of_fit in later:
			rest_of_fit()
		refresh(bpy.context)
	job.steps.append(J.Immediate("Fitting the head", lambda j: fit(bpy.context, later=later), weight=0.6, cancellable=False))
	job.steps.append(J.InPieces("Placing the photos without a face", place, weight=0.2, cancellable=False))


def run_job(context, job, done):
	"""Run a jobs.Job. In a window it runs from a timer (the modal operator faceoff.job): Blender keeps drawing, the
	viewport can be turned, the panel shows the progress and Cancel works. Without a window (the command line,
	the tests) it runs to the end here. done(context, job) is called on the main thread when the job succeeded.
	Returns the job's state when it ran to the end here, else None."""
	if busy():
		raise RuntimeError("another Face-Off job is still running")
	_state["job"], _state["job_done"] = job, done
	if bpy.app.background or context.window is None:
		job.run_blocking()
		return job_ended(context)
	bpy.ops.faceoff.job("INVOKE_DEFAULT")
	return None


def job_ended(context):
	"""The job has stopped (done, cancelled or failed): say how it went, then run its follow-up if it succeeded."""
	job, done = _state["job"], _state["job_done"]
	_state["job"] = _state["job_done"] = None
	if job is None:
		return None
	wm = context.window_manager
	wm.progress_end()
	if context.workspace:
		context.workspace.status_text_set(None)
	sc = context.scene
	if job.state == "done":
		try:
			done(context, job)
			pin_tool.after_job(context, job)       # parity T9: a texture applied to the head ends pin mode
		except RuntimeError as e:
			job.state, job.error = "failed", str(e)
	if job.state == "cancelled":
		kept = getattr(job, "cancel_text", None)
		sc.faceoff_status = kept or "Cancelled. Nothing was changed."     # a job that keeps its part says so
		if kept:
			undo_step(job.name)        # what it kept (the first seconds of a video as animation) is a change: one step
	elif job.state == "failed":
		sc.faceoff_status = "Problem: " + job.error
		E.log("job failed:", job.error)
	for area in (context.screen.areas if context.screen else ()):
		area.tag_redraw()
	return job.state


def cancel_job():
	"""Stop the running job at once, if any, and put the session back as it was (a file is being opened, or the
	user undid something while it ran). Its processes are ended."""
	job = _state["job"]
	if job is None:
		return
	_state["job"] = _state["job_done"] = None
	job.cancel()
	wm = bpy.context.window_manager
	if wm:
		wm.progress_end()
	if bpy.context.workspace:
		bpy.context.workspace.status_text_set(None)


def job_line(job):
	"""What the panel and the status bar say: the step, and how long the job has been going."""
	return f"{job.text} ({int(time.time() - (job.started or time.time()))} s)"


def _redraw_everywhere():
	wm = bpy.context.window_manager
	for win in (wm.windows if wm else ()):
		for area in win.screen.areas:
			if area.type == "VIEW_3D":
				area.tag_redraw()


def adopt_head(context):
	"""Point the panel's head mesh at the session's head when it points at nothing. A .blend made by the command line
	holds a session but no such choice: the panel asked "male or female?" over it, and answering threw the session
	away without asking."""
	sc = getattr(context, "scene", None)
	if sc is None or not hasattr(sc, "faceoff_head") or sc.faceoff_head is not None:
		return
	s = session()
	if s:
		head = bpy.data.objects.get(s["head"])
		if head is not None and head.type == "MESH" and head.name in sc.objects:
			sc.faceoff_head = head


@persistent
def _before_load(*_):
	cancel_job()


@persistent
def _after_history(*_):
	"""Blender has just undone or redone something: the session is whatever the .blend's text block now holds.
	Blender's undo brings back the data (shape keys, cameras, text blocks) but not this module's memory, so
	read the session again and forget the drawing."""
	cancel_job()						# an undo while a job runs: the job's work is dropped with the rest
	_state["drag"] = None
	_state["session"] = None
	_state["broken"] = None
	_forget_drawing()
	try:
		s = session()
		_state["notes"] = []
		wm = bpy.context.window_manager
		if wm is None or getattr(wm, "faceoff_on", True) or bpy.app.background:
			_rebuild_drawing(s)         # nothing is drawn while Face-Off is off: not paid on every undo then
		if s and s.get("file"):
			E.save(s, text=False)       # session.json beside the work follows the .blend
	except Exception as e:              # a handler must never raise: Blender would print it on every undo
		E.log("session not read after undo:", e)
	wm = bpy.context.window_manager
	for win in (wm.windows if wm else ()):
		for area in win.screen.areas:
			area.tag_redraw()


@persistent
def _after_load(*_):
	"""A file was opened: the session is the one stored in it, and nothing cached belongs to it."""
	E.forget_caches()
	_after_history()
	try:
		# what loading the file changed (a copied .blend, an older format) is said in the panel
		_state["notes"] = list(E.load_notes) if session() else _state["notes"]
		adopt_head(bpy.context)
	except Exception as e:              # a handler must never raise
		E.log("head not chosen after opening:", e)


def fit(context, quick=False, pose_only=False, later=None):
	s = session()
	rep = E.solve(s, quick=quick, pose_only=pose_only, later=later)
	if not rep.get("ok"):
		refresh(context, "Not fitted: " + rep.get("why", "unknown"))
		return False
	from . import personal_shapes          # P4-01: shapes that were fitted to this head follow the new fit
	note = personal_shapes.after_fit(s, quick=quick, pose_only=pose_only)
	refresh(context, fitted_line(rep) + note)
	return True


def fitted_line(rep):
	"""What the panel says after a fit: the photo that misses most. A report with no photo in it (none gave a miss)
	says only that the head was fitted; max() over nothing used to raise there."""
	misses = {n: v["rms_px"] for n, v in (rep.get("views_px") or {}).items()
	          if isinstance(v, dict) and v.get("rms_px") is not None}
	if not misses:
		return "Fitted."
	worst = max(misses, key=misses.get)
	return f"Fitted. Worst photo: {worst}, {misses[worst]:.1f} px off"


def active_view(context):
	s = session()
	if not s:
		return None
	name = context.scene.faceoff_active
	for v in s["views"]:
		if v["name"] == name:
			return v
	return None


def look_through(context, name):
	s = session()
	E.activate_view(s, name, context.scene)
	context.scene.faceoff_active = name
	for area in context.screen.areas:
		if area.type == "VIEW_3D":
			area.spaces.active.region_3d.view_perspective = "CAMERA"
			area.tag_redraw()
	apply_look(context)
	sync_cameras(context)


def apply_look(context):
	sc = context.scene
	s = session()
	if not s:
		return
	for v in s["views"]:
		cam = bpy.data.objects.get("FF_" + v["name"])
		if cam and cam.data.background_images:
			cam.data.background_images[0].alpha = sc.faceoff_photo_mix
	head = bpy.data.objects.get(s["head"])
	if head:
		head.show_wire = sc.faceoff_wire
		head.show_all_edges = sc.faceoff_wire


def _look_update(self, context):
	apply_look(context)


WAITING = "faceoff_waiting_"      # a slider value set before there is a session, on the scene


def _slider_value(key):
	"""Stiffness and Symmetry show the session's own values: kept beside it in the scene they went out of step (a
	session made by the command line, another head, a restored snapshot), and Fit again then wrote the slider's value
	over the session's."""
	def get(sc):
		s = session()
		if s:
			return float(s["settings"][key])
		return float(sc.get(WAITING + key, E.DEFAULT_SETTINGS[key]))
	return get


SLIDER_RANGE = {"rigidity": (0.001, 1000.0), "symmetry": (0.0, 10.0)}


def _slider_store(key):
	def set_(sc, value):
		lo, hi = SLIDER_RANGE[key]           # Blender hands a property with its own set the value unclamped
		value = min(max(float(value), lo), hi)
		s = session()
		if not s:
			sc[WAITING + key] = value
			return
		sc.pop(WAITING + key, None)
		s["settings"][key] = value
		# stored at once, so the undo step Blender takes when the slider is let go holds the session with the new
		# value, and Ctrl+Z gives back slider and session together (it used to restore only the shape)
		E.save(s)
	return set_


# ---------------------------------------------------------------- photo <-> screen
def frame_rect(context, region=None, rv3d=None):
	"""The photo's rectangle on screen (x0, y0, x1, y1) in region pixels, or None when not in camera view."""
	region = region or context.region
	rv3d = rv3d or context.region_data
	cam = context.scene.camera
	if cam is None or rv3d is None or rv3d.view_perspective != "CAMERA":
		return None
	pts = [location_3d_to_region_2d(region, rv3d, cam.matrix_world @ v) for v in cam.data.view_frame(scene=context.scene)]
	if any(p is None for p in pts):
		return None
	xs, ys = [p.x for p in pts], [p.y for p in pts]
	return min(xs), min(ys), max(xs), max(ys)


def screen_to_photo(view, rect, mx, my):
	x0, y0, x1, y1 = rect
	w, h = view["size"]
	return (mx - x0) / (x1 - x0) * w, (y1 - my) / (y1 - y0) * h


def photo_to_screen(view, rect, px, py):
	x0, y0, x1, y1 = rect
	w, h = view["size"]
	return x0 + px / w * (x1 - x0), y1 - py / h * (y1 - y0)


# ---------------------------------------------------------------- default heads
MODELS = os.path.join(os.path.dirname(os.path.abspath(E.__file__)), "models")
HEAD_COLLECTION = "Face-Off Head"
OLD_HEAD_COLLECTION = "FaceFit Head"      # the name before the rename from FaceFit; still found in old files


def default_head_kind(ob):
	"""'male' or 'female' for a default head (also one made under the old name FaceFit), else None."""
	if ob is None:
		return None
	return ob.get("faceoff_default_head") or ob.get("facefit_default_head")


def remove_default_head():
	"""Take the default head (and its eyes and brows) out of the file, if one is there."""
	for ob in list(bpy.data.objects):
		if default_head_kind(ob):
			bpy.data.objects.remove(ob, do_unlink=True)
	for name in (HEAD_COLLECTION, OLD_HEAD_COLLECTION):
		coll = bpy.data.collections.get(name)
		if coll is not None and not coll.all_objects:
			bpy.data.collections.remove(coll)
	for cam in [o for o in bpy.data.objects if o.name.startswith("FF_") and o.type == "CAMERA"]:
		bpy.data.objects.remove(cam, do_unlink=True)


def frame_head(context, head):
	"""Point every 3D view at the head's face, from the front."""
	from mathutils import Euler, Vector
	context.view_layer.update()               # a head just added has no world matrix yet
	zs = [(head.matrix_world @ Vector(c)).z for c in head.bound_box]
	top = max(zs)
	at = head.matrix_world.translation        # a head added beside the others is at its own place along x
	for win in context.window_manager.windows:
		for area in win.screen.areas:
			if area.type != "VIEW_3D":
				continue
			r3 = area.spaces.active.region_3d
			r3.view_perspective = "PERSP"
			r3.view_rotation = Euler((1.45, 0, 0.3)).to_quaternion()
			r3.view_location = (at.x, at.y, top - 0.14)
			r3.view_distance = 0.75
			area.tag_redraw()


def add_default_head(context, kind):
	"""Bring in a default head (MakeHuman base mesh, CC0) and make it the head to fit. kind: "male" or "female", or
	with a starting face, "male_broad" (start_shape.FACES)."""
	from . import start_shape as SS
	kind, face = SS.split_head(kind)
	head = _add_default_head(context, kind)
	if face:
		from . import fit_start as FS
		s = session(create_for=head)              # the face lives in the session: made now, before the first photo
		FS.set_face(s, face)
		E.apply(s)
		E.save(s)
	return head


def _add_default_head(context, kind):
	path = os.path.join(MODELS, f"default_head_{kind}.blend")
	if not os.path.exists(path):
		raise RuntimeError(f"default head missing: {path}")
	from . import ui_heads
	replaced = ui_heads.replace_if_several(context, kind)      # P1-04: with several heads only this one is swapped
	if replaced is not None:
		return replaced
	remove_default_head()
	for name in (E.TEXT, E.OLD_TEXT):         # a saved session belongs to the head that is going away
		old = bpy.data.texts.get(name)
		if old is not None:
			bpy.data.texts.remove(old)
	with bpy.data.libraries.load(path, link=False) as (src, dst):
		dst.collections = [HEAD_COLLECTION]
	coll = dst.collections[0]
	coll.name = HEAD_COLLECTION
	context.scene.collection.children.link(coll)
	head = next(o for o in coll.all_objects if o.name.startswith("FaceOff_Head") and not o.name.startswith(("FaceOff_Head_Eyes", "FaceOff_Head_Brows")))
	context.scene.faceoff_head = head
	set_session(None)
	frame_head(context, head)
	return head


class FACEOFF_OT_default_head(bpy.types.Operator):
	"""Start from Face-Off's default head (made from MakeHuman's base mesh); the photos then reshape it"""
	bl_idname = "faceoff.default_head"
	bl_label = "Face-Off: default head"      # the name in Edit > Undo History; the panel's buttons say "Male" and "Female"
	bl_options = {"REGISTER"}       # it makes its own undo step (below): a head is added and removed here, and a
	own_undo_step = True            # script that calls it plainly must still leave a step (see ui_heads._step)
	kind: bpy.props.EnumProperty(items=[("male", "Male", "Start from the male head"),
	                                    ("male_broad", "Male, broad face", "Start from the male head with a big, broad face: "
	                                     "wider skull, cheekbones and jaw. For a man whose face is large around his features"),
	                                    ("female", "Female", "Start from the female head")])

	@classmethod
	def poll(cls, context):
		return not busy()

	def invoke(self, context, event):
		s = session()            # also a session no button has touched yet: its photos are what would be lost
		if s and s.get("views"):
			return context.window_manager.invoke_confirm(self, event, title="Swap the head?",
			                                             message="The photos, pins and fit on this head are cleared.",
			                                             confirm_text="Swap")
		return self.execute(context)

	def execute(self, context):
		msg = G.creation_message(context)                 # U6: a scene that cannot take a new object
		if msg:
			self.report({"ERROR"}, msg)
			return {"CANCELLED"}
		msg = G.leave_mode_message(context)               # U5: like Blender's Add menu, leave Edit mode first
		if msg:                                           # ... and say so when that cannot be done
			self.report({"ERROR"}, msg)
			return {"CANCELLED"}
		try:
			add_default_head(context, self.kind)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		except (OSError, KeyError, StopIteration, ReferenceError, ValueError) as e:      # U6: the object could not be made
			self.report({"ERROR"}, G.cannot_create("the head", e))
			return {"CANCELLED"}
		name = {"male": "Male", "female": "Female", "male_broad": "Male head with the broad face"}[self.kind]
		context.scene.faceoff_status = f"{name}{'' if 'head' in name else ' head'} ready. Now add photos (step 2)."
		undo_step("default head")
		return {"FINISHED"}


# ---------------------------------------------------------------- operators
class FACEOFF_OT_add_photos(bpy.types.Operator, ImportHelper):
	"""Choose photos of the person. They are fitted straight away"""
	bl_idname = "faceoff.add_photos"
	bl_label = "Face-Off: add photos"
	bl_options = {"REGISTER"}       # its undo step is made when the job ends, not when this button returns
	filter_glob: bpy.props.StringProperty(default="*.png;*.jpg;*.jpeg;*.webp;*.tif;*.tiff;*.bmp", options={"HIDDEN"})
	files: bpy.props.CollectionProperty(type=bpy.types.OperatorFileListElement)
	directory: bpy.props.StringProperty(subtype="DIR_PATH")

	@classmethod
	def poll(cls, context):
		return not busy() and G.poll_object_mode(cls, context)

	def execute(self, context):
		if not G.refuse_unless_object_mode(self, context):
			return {"CANCELLED"}
		adopt_head(context)          # a file from the command line: its session names the head
		head = context.scene.faceoff_head
		if head is None and E.prefs.get("start_head") in ("male", "male_broad", "female"):      # Preferences: Start with
			try:
				head = add_default_head(context, E.prefs.get("start_head"))
			except (RuntimeError, OSError, KeyError, StopIteration, ReferenceError, ValueError) as e:
				self.report({"ERROR"}, G.cannot_create("the head", e))
				return {"CANCELLED"}
		if head is None:
			self.report({"ERROR"}, "Choose Male or Female first (step 1)")
			return {"CANCELLED"}
		s = session(create_for=head)
		if s["head"] != head.name and E.find_head(s) != head:       # (find_head: the head was only renamed)
			s = E.new_session(head, out_dir=default_out_dir())
			name_default_head(s, head)
			set_session(s)
		paths = [os.path.join(self.directory, f.name) for f in self.files if f.name]
		try:
			job = E.add_photos_job(s, paths)
		except RuntimeError as e:           # the head's mesh was changed since the photos were added
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		if job is None:
			self.report({"WARNING"}, "No new photo added")
			return {"CANCELLED"}
		add_fit_steps(job)          # they fit the head to the pins and store the session; they cannot be cancelled

		def done(ctx, job):
			names = job.data["names"]
			fitted = [n for n in names if E.get_view(s, n).get("cam")]
			placed = [n for n in fitted if E.get_view(s, n).get("cam_source") in ("outline", "hint")]      # P2-02
			faces = [n for n in fitted if n not in placed] or fitted
			if faces:
				look_through(ctx, faces[0])
			missed = [n for n in names if n not in fitted]
			if missed:
				ctx.scene.faceoff_status += f" | No face found on: {', '.join(missed)} (left out)"
			if placed:
				ctx.scene.faceoff_status += (f" | No face found on: {', '.join(placed)} (camera placed from the head's outline; "
				                             "Align, Which way does the head face? if it is wrong)")
			ctx.scene.faceoff_status += E.faces_note(s, names)      # a photo with two faces: one was taken
			broken = [os.path.basename(d["source"]) for d in job.data.get("detections") or [] if "size" not in d]
			if broken:                  # said here: the log was the only place that did
				ctx.scene.faceoff_status += f" | Could not open: {', '.join(broken)} (left out)"
			undo_step("add photos")
		state = run_job(context, job, done)
		if state is not None and state != "done":
			self.report({"ERROR"} if state == "failed" else {"INFO"}, context.scene.faceoff_status)
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_OT_view(bpy.types.Operator):
	"""Look through this photo's camera"""
	bl_idname = "faceoff.view"
	bl_label = "Face-Off: show photo"
	bl_options = {"REGISTER", "UNDO"}
	name: bpy.props.StringProperty()

	@classmethod
	def poll(cls, context):
		return not busy() and G.poll_object_mode(cls, context)

	def execute(self, context):
		v = E.get_view(E.need(session()), self.name)
		if not v.get("cam"):
			# no fitted camera (no face found, or after Reset view): show it through a starting camera, so it can
			# be pinned by hand, and say truly why it is not in the fit
			E.start_camera(session(), v)
			E.place_cameras(session(), context.scene)
			look_through(context, self.name)
			refresh(context, E.no_camera_note(v))
			return {"FINISHED"}
		look_through(context, self.name)
		return {"FINISHED"}


class FACEOFF_OT_flag(bpy.types.Operator):
	"""Switch this setting for the photo, then fit again"""
	bl_idname = "faceoff.flag"
	bl_label = "Face-Off: photo switch"
	bl_options = {"REGISTER", "UNDO"}
	name: bpy.props.StringProperty()
	flag: bpy.props.StringProperty()

	TIPS = {"enabled": "Use this photo for the head's shape (closed eye: the fit leaves it out)",
	        "use_expression": "This photo has an expression (a smile, an open mouth): the fit explains it with the "
	                          "face shapes instead of bending the neutral head",
	        "use_in_texture": "Use this photo when making the texture"}

	@classmethod
	def description(cls, context, props):
		return cls.TIPS.get(props.flag, cls.__doc__)

	@classmethod
	def poll(cls, context):
		return not busy() and G.poll_object_mode(cls, context)

	def execute(self, context):
		v = E.get_view(session(), self.name)
		if self.flag == "use_in_texture":
			v[self.flag] = not E.in_texture(v)
			refresh(context, "Texture photos changed. Press Make texture from photos.")
			return {"FINISHED"}
		v[self.flag] = not v.get(self.flag, False)
		E.M.photo_marked(session(), v, self.flag)      # marking a photo's expression by hand allows expressions (P1-11)
		try:
			fit(context)
		except RuntimeError as e:           # the head was deleted or its mesh changed
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_OT_fit(bpy.types.Operator):
	"""Fit the head to every photo's pins again, with the stiffness and symmetry above"""
	bl_idname = "faceoff.fit"
	bl_label = "Face-Off: fit again"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		return needs_fitted_photo(cls)

	def execute(self, context):
		if not G.refuse_unless_object_mode(self, context):
			return {"CANCELLED"}
		from . import snapshots; snapshots.auto(session(), "before fit again")        # P6-03: keep what is there
		try:
			fit(context)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_OT_reset(bpy.types.Operator):
	"""Forget the fitted shape and fit from the untouched head again, with the control points on the visible surface (pins are kept)"""
	bl_idname = "faceoff.reset"
	bl_label = "Face-Off: start the shape over"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		return needs_fitted_photo(cls)

	def invoke(self, context, event):
		if E.prefs.confirms_start_over():          # Preferences: Confirm Start over
			return context.window_manager.invoke_confirm(self, event, title="Start over?",
			                                             message="The fitted shape is forgotten and fitted again from the untouched head. Your pins are kept.",
			                                             confirm_text="Start over")
		return self.execute(context)

	def execute(self, context):
		if not G.refuse_unless_object_mode(self, context):
			return {"CANCELLED"}
		from . import snapshots; snapshots.auto(session(), "before start over")       # P6-03: keep what is there
		try:
			E.reset_shape(session())
			fit(context)
		except RuntimeError as e:           # no head with photos yet: say so, do not raise
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_OT_clear_pins(bpy.types.Operator):
	"""Remove the pins you placed by hand on this photo and fit again"""
	bl_idname = "faceoff.clear_pins"
	bl_label = "Face-Off: remove my pins"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		return not busy() and G.poll_object_mode(cls, context)

	def execute(self, context):
		v = active_view(context)
		if v is None:
			return {"CANCELLED"}
		E.remove_manual_pins(session(), v["name"])
		try:
			fit(context)
		except RuntimeError as e:           # the head was deleted or its mesh changed
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_OT_texture(bpy.types.Operator):
	"""Make the head's texture from the photos (a new picture file; the old texture is kept)"""
	bl_idname = "faceoff.texture"
	bl_label = "Face-Off: make texture"
	bl_options = {"REGISTER"}       # its undo step is made when the job ends

	@classmethod
	def poll(cls, context):
		return needs_fitted_photo(cls)

	def execute(self, context):
		s = session()
		try:
			job = E.texture_job(s, keep_older=True)        # a new file each time: no earlier texture is written over
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}

		def done(ctx, job):
			rep = job.data["report"]
			from . import ui_texture
			ui_texture.show_texture(ctx, True)         # show the result: the 3D view switches to Material Preview
			refresh(ctx, f"Texture made: {rep['covered_pct']}% of the head skin from photos"
			        + (f" ({rep['covered_by_photos_pct']}% seen directly, the rest filled in)" if "covered_by_photos_pct" in rep else "")
			        + (". " + rep["note"] if rep.get("note") else ""))
			undo_step("make texture")
		state = run_job(context, job, done)
		if state is not None and state != "done":
			self.report({"ERROR"} if state == "failed" else {"INFO"}, context.scene.faceoff_status)
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_OT_job(bpy.types.Operator):
	"""Runs the long job (photos, texture) from a timer, so Blender keeps drawing; Esc cancels it"""
	bl_idname = "faceoff.job"
	bl_label = "Face-Off: working"

	def invoke(self, context, event):
		wm = context.window_manager
		wm.progress_begin(0, 1000)
		self._timer = wm.event_timer_add(J.TICK_SECONDS, window=context.window)
		wm.modal_handler_add(self)
		return {"RUNNING_MODAL"}

	def _end(self, context):
		context.window_manager.event_timer_remove(self._timer)
		job_ended(context)
		return {"FINISHED"}

	def modal(self, context, event):
		job = _state["job"]
		if job is None:                 # cancelled from outside (undo, a file opened): already tidied up
			context.window_manager.event_timer_remove(self._timer)
			return {"CANCELLED"}
		if event.type == "ESC" and event.value == "PRESS":
			if job.cancel():
				return self._end(context)
			return {"RUNNING_MODAL"}
		if event.type == "TIMER":
			running = job.tick()
			if not running:
				return self._end(context)
			context.window_manager.progress_update(int(job.fraction * 1000))
			if context.workspace:
				context.workspace.status_text_set("Face-Off: " + job_line(job) + "   (Esc to cancel)")
			_redraw_everywhere()
		return {"PASS_THROUGH"}         # every other event goes on: the viewport can still be turned


class FACEOFF_OT_job_cancel(bpy.types.Operator):
	"""Stop the job that is running and leave everything as it was"""
	bl_idname = "faceoff.job_cancel"
	bl_label = "Cancel"

	@classmethod
	def poll(cls, context):
		return busy()

	def execute(self, context):
		job = _state["job"]
		if not job.cancel():
			self.report({"INFO"}, "Nearly done: this last moment cannot be cancelled")
			return {"CANCELLED"}
		job_ended(context)             # the timer that runs the job then finds it gone and stops
		return {"FINISHED"}


# ---------------------------------------------------------------- turning Face-Off on and off
def _focus_tab():
	"""Open the sidebar of every 3D view on the Face-Off tab. Run from a timer, after the panel has been drawn
	once, because Blender only accepts a tab name it has already drawn."""
	wm = bpy.context.window_manager
	if not wm.faceoff_on:
		return None
	for win in wm.windows:
		for area in win.screen.areas:
			if area.type != "VIEW_3D":
				continue
			for region in area.regions:
				if region.type == "UI":
					try:
						region.active_panel_category = "Face-Off"
					except Exception:
						pass
			area.tag_redraw()
	return None


def show(on=True):
	"""Turn the Face-Off panel on (open the sidebar on its tab) or off."""
	wm = bpy.context.window_manager
	wm.faceoff_on = on
	if not on:
		_state["pin_mode"] = False
		_state["drag"] = None
		E.stop_solver()                 # no solver process is kept while Face-Off is off; the next fit starts one
	for win in wm.windows:
		for area in win.screen.areas:
			if area.type == "VIEW_3D":
				if on:
					area.spaces.active.show_region_ui = True
				area.tag_redraw()
	if on:
		try:
			adopt_head(bpy.context)
			_rebuild_drawing(session())       # not kept up to date by undo while Face-Off was off
		except Exception as e:          # turning the panel on must work whatever the file holds
			E.log("session not read when Face-Off was turned on:", e)
		bpy.app.timers.register(_focus_tab, first_interval=0.15)


class FACEOFF_OT_toggle(bpy.types.Operator):
	"""Show or hide the Face-Off panel in the 3D view's sidebar"""
	bl_idname = "faceoff.toggle"
	bl_label = "Turn Face-Off on or off"

	def execute(self, context):
		on = not context.window_manager.faceoff_on
		show(on)
		self.report({"INFO"}, "Face-Off on (sidebar, Face-Off tab)" if on else "Face-Off off")
		return {"FINISHED"}


class FACEOFF_OT_chord(bpy.types.Operator):
	"""First half of the Face-Off shortcut: after Shift Q, press A to turn Face-Off on or off"""
	bl_idname = "faceoff.chord"
	bl_label = "Face-Off shortcut (Shift Q, then A)"

	IGNORE = {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "TIMER", "TIMER_REPORT", "WINDOW_DEACTIVATE", "NONE",
	          "LEFT_SHIFT", "RIGHT_SHIFT", "LEFT_CTRL", "RIGHT_CTRL", "LEFT_ALT", "RIGHT_ALT", "OSKEY", "Q"}

	def invoke(self, context, event):
		context.window_manager.modal_handler_add(self)
		context.workspace.status_text_set("Face-Off: press A to turn it on or off (any other key cancels)")
		return {"RUNNING_MODAL"}

	def _end(self, context):
		context.workspace.status_text_set(None)

	def modal(self, context, event):
		if event.type in self.IGNORE or event.value != "PRESS":
			return {"RUNNING_MODAL"}
		self._end(context)
		if event.type == "A":
			bpy.ops.faceoff.toggle()
			return {"FINISHED"}
		return {"CANCELLED"}


def _edit_menu(self, context):
	self.layout.separator()
	on = context.window_manager.faceoff_on
	self.layout.operator("faceoff.toggle", text="Turn Face-Off off" if on else "Turn Face-Off on", icon="USER")


# ---------------------------------------------------------------- panel
def _draw_text(layout, lines, width=44, icon="NONE"):
	"""Long messages, wrapped by measuring the text against the sidebar (panel labels do not wrap). `width` is kept
	for the callers that still pass it; the sidebar's real width decides now."""
	T.notes(layout, lines, icon)


def _short(name, room=14):
	"""A photo's file name cut to `room` characters with ... when longer (the button would cut it its own way)."""
	return name if len(name) <= room else name[:room - 3] + "..."


class FACEOFF_PT_start(bpy.types.Panel):
	"""What the Face-Off tab shows while Face-Off is off: one button to start, so the tool can be found in the
	sidebar without knowing the Shift Q, A shortcut."""
	bl_label = "Face-Off"
	bl_idname = "FACEOFF_PT_start"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"

	@classmethod
	def poll(cls, context):
		return not context.window_manager.faceoff_on

	def draw(self, context):
		lay = self.layout
		lay.label(text="Make a head from photos.")
		row = lay.row()
		row.scale_y = 1.8
		row.operator("faceoff.toggle", text="Start Face-Off", icon="USER")
		lay.label(text="Shortcut: Shift Q, then A")


class FACEOFF_PT_panel(bpy.types.Panel):
	bl_label = "Face-Off"
	bl_idname = "FACEOFF_PT_panel"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"

	@classmethod
	def poll(cls, context):
		return context.window_manager.faceoff_on

	def draw_header_preset(self, context):
		self.layout.operator("faceoff.open_manual", text="Manual", icon="HELP", emboss=False)      # P11-01

	def draw(self, context):
		sc = context.scene
		lay = self.layout
		s = session()
		job = _state["job"]
		if job is not None:
			box = lay.box()
			box.label(text="Working. Blender stays usable.", icon="TIME")
			try:
				box.progress(factor=job.fraction, type="BAR", text=job_line(job))
			except (AttributeError, TypeError):
				box.label(text=job_line(job))
			box.operator("faceoff.job_cancel", icon="CANCEL")
			lay = lay.column()
			lay.enabled = False		   # nothing else can be changed while it works
		if not _state["pin_mode"] and pin_tool.in_local_view(context):
			row = lay.row()
			row.alert = True
			row.operator("faceoff.exit_local_view", icon="FULLSCREEN_EXIT")      # parity H11
		box = lay.box()
		T.head_row(box, "1  Head", "USER", "head")
		kind = default_head_kind(sc.faceoff_head)
		if sc.faceoff_head is None:
			box.label(text="Is the person male or female?")
			row = box.row(align=True)
			row.scale_y = 1.6
			row.operator("faceoff.default_head", text="Male").kind = "male"
			row.operator("faceoff.default_head", text="Female").kind = "female"
			box.operator("faceoff.default_head", text="Male, broad face").kind = "male_broad"
			box.label(text="Or use your own head mesh:")
			box.prop(sc, "faceoff_head", text="")
			if not s:
				_draw_text(lay, _state["notes"])
				return
		else:
			if kind:
				box.label(text=f"Default {kind} head")
				row = box.row(align=True)
				other = "female" if kind == "male" else "male"
				row.operator("faceoff.default_head", text=f"Switch to {other}").kind = other
				from . import ui_start
				ui_start.draw_faces(box, s, sc.faceoff_head)
			box.prop(sc, "faceoff_head", text="")
		box = lay.box()
		T.head_row(box, "2  Photos", "IMAGE_DATA", "photos")
		box.operator("faceoff.add_photos", text="Add photos and fit", icon="ADD")
		if s:
			for v in s["views"]:
				split = box.split(factor=0.33, align=True)      # "11 px, held weakly" must fit beside the icons
				op = split.operator("faceoff.view", text=_short(v["name"], 10), depress=(sc.faceoff_active == v["name"]))
				op.name = v["name"]
				row = split.row(align=True)
				note = E.row_note(v)
				if not sc.faceoff_all_tools:           # the basic view keeps the miss only ("6 px"); the rest is in Show all tools
					parts = note.split(", ")
					note = ", ".join([parts[0]] + [p for p in parts[1:] if p.endswith("faces")])
				row.label(text=note)
				op = row.operator("faceoff.flag", text="", icon="HIDE_OFF" if v["enabled"] else "HIDE_ON")
				op.name, op.flag = v["name"], "enabled"
				op = row.operator("faceoff.flag", text="", icon="MONKEY", depress=bool(v.get("use_expression")))
				op.name, op.flag = v["name"], "use_expression"
				in_tex = E.in_texture(v)
				op = row.operator("faceoff.flag", text="", icon="TEXTURE", depress=bool(in_tex))
				op.name, op.flag = v["name"], "use_in_texture"
				if v.get("kind") == "generated":              # P6-02: a painted view, not a photo (weights in Missing views)
					box.label(text=f"generated view, weight {v.get('weight', 0.2):g}", icon="IMAGE_DATA")
			if s["views"]:
				box.label(text="Click a photo to look through it.", icon="INFO")
		box = lay.box()
		T.head_row(box, "3  Fix by hand", "PINNED", "pins")
		pin_tool.draw_step(box, context)
		box = lay.box()
		T.head_row(box, "4  Look", "HIDE_OFF", "look")
		box.prop(sc, "faceoff_photo_mix", slider=True)
		row = box.row()
		row.prop(sc, "faceoff_net")
		row.prop(sc, "faceoff_show_auto")
		box = lay.box()
		T.head_row(box, "5  Fit", "MOD_LATTICE", "fit")
		box.prop(sc, "faceoff_rigidity", slider=True)
		box.prop(sc, "faceoff_symmetry", slider=True)
		row = box.row(align=True)
		row.operator("faceoff.fit", text="Fit again", icon="FILE_REFRESH")
		row.operator("faceoff.reset", text="Start over")
		box = lay.box()
		T.head_row(box, "6  Texture", "TEXTURE", "texture")
		box.operator("faceoff.texture_create", text="Make texture from photos", icon="RENDER_STILL")
		from . import ui_texture
		ui_texture.draw_presets(box, s)        # Clean and Classic, where they are seen without opening Texture settings
		if s and s.get("texture"):
			box.label(text=_short(os.path.basename(s["texture"]), 30))
		_draw_text(lay, panel_notes(s), icon="INFO")
		_draw_text(lay, sc.faceoff_status.split(" | ") if sc.faceoff_status else [])
		lay.prop(sc, "faceoff_all_tools", icon="PREFERENCES")


CLASSES = (FACEOFF_OT_add_photos, FACEOFF_OT_job, FACEOFF_OT_job_cancel, FACEOFF_OT_view, FACEOFF_OT_flag, FACEOFF_OT_fit, FACEOFF_OT_reset,
           FACEOFF_OT_clear_pins, FACEOFF_OT_texture, FACEOFF_OT_pins, FACEOFF_OT_toggle, FACEOFF_OT_chord,
           FACEOFF_OT_default_head,
           FACEOFF_PT_start, FACEOFF_PT_panel)
_keymaps = []
# after Blender's own undo, redo or opening a file the session is read again from the .blend's text block
_HANDLERS = (("undo_post", _after_history), ("redo_post", _after_history), ("load_pre", _before_load),
			 ("load_post", _after_load))


def sync_hotkeys():
	"""The Shift Q, A shortcut exists only while "Use hotkeys" is on in the preferences (call again when it changes)."""
	from . import prefs
	want = bool(prefs.get("use_hotkeys"))
	if want and not _keymaps:
		kc = bpy.context.window_manager.keyconfigs.addon
		if kc is not None:                                  # None when Blender runs without a window
			km = kc.keymaps.new(name="Window", space_type="EMPTY")
			_keymaps.append((km, km.keymap_items.new("faceoff.chord", "Q", "PRESS", shift=True)))
	elif not want:
		for km, kmi in _keymaps:
			km.keymap_items.remove(kmi)
		_keymaps.clear()


# ---------------------------------------------------------------- simple and all tools
# The panel shows the basic steps and a few settings sections; the rest (better fit, head parts,
# expressions, eyes, hair, face bones, photo check, snapshots, missing views, align) appears with "Show all tools".
BASIC_SECTIONS = {"FACEOFF_PT_views", "FACEOFF_PT_camera", "FACEOFF_PT_appearance", "FACEOFF_PT_model",
                  "FACEOFF_PT_texture", "FACEOFF_PT_export", "FACEOFF_PT_help"}
SECTION_ORDER = {"FACEOFF_PT_export": 50}       # registered first, but belongs after the settings sections


def all_tools(context):
	sc = getattr(context, "scene", None)
	return bool(getattr(sc, "faceoff_all_tools", True))


def _gate(cls):
	"""Wrap the poll of a section under the main panel: none shows before there is a head (step 1 is the only
	thing to do then, except Help), and the advanced ones only with Show all tools."""
	if getattr(cls, "bl_parent_id", "") != "FACEOFF_PT_panel" or getattr(cls, "_faceoff_gated", False):
		return
	idname = cls.bl_idname
	if idname in SECTION_ORDER:
		cls.bl_order = SECTION_ORDER[idname]
	own = cls.__dict__.get("poll")
	own = own.__func__ if isinstance(own, classmethod) else None
	if own is None:
		for base in cls.__mro__[1:]:
			p = base.__dict__.get("poll")
			if isinstance(p, classmethod):
				own = p.__func__
				break
	basic = idname in BASIC_SECTIONS

	def poll(c, context):
		if idname != "FACEOFF_PT_help" and not session():
			# P2-05b: Better fit also works on a head with no photo yet (the starting shape; ui_fit)
			if idname != "FACEOFF_PT_better_fit" or getattr(context.scene, "faceoff_head", None) is None:
				return False
		if not basic and not all_tools(context) and not (idname == "FACEOFF_PT_align" and _needs_align(context)):
			return False
		return own(c, context) if own is not None else True

	cls.poll = classmethod(poll)
	cls._faceoff_gated = True


def _needs_align(context):
	"""The active photo had no face found (its camera came from the outline or a hint, or it has none): then Align
	is part of the basic flow, and the status message points to it."""
	try:
		v = E.get_view(session(), context.scene.faceoff_active)
	except Exception:
		return False
	return bool(v) and (v.get("cam_source") in ("outline", "hint") or not v.get("cam") or bool(E.several_faces(v)))


def _gate_module(mod):
	for c in getattr(mod, "CLASSES", ()):
		if isinstance(c, type) and issubclass(c, bpy.types.Panel):
			_gate(c)


def register():
	from . import ui_heads                      # the head list comes first in the panel (P1-04)
	ui_heads.register()
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.WindowManager.faceoff_on = bpy.props.BoolProperty(name="Face-Off on", default=False)
	bpy.types.TOPBAR_MT_edit.append(_edit_menu)
	sync_hotkeys()
	from . import (ui_export, ui_views, ui_appearance as _ua, ui_model as _um, ui_fit as _uf, ui_head as _uh,
	               ui_texture as _ut, ui_eyes as _ue, ui_hair as _uhair, ui_rig as _ur, ui_workflow as _uw,
	               ui_pipeline as _up)
	for _m in (ui_export, ui_views, _ua, _um, _uf, _uh, _ut, _ue, _uhair, _ur, _uw, _up):
		_gate_module(_m)
	ui_export.register()
	S = bpy.types.Scene
	S.faceoff_all_tools = bpy.props.BoolProperty(name="Show all tools", default=False,
	                                             description="Also show the advanced sections: better fit, head parts, "
	                                                         "expressions, eyes, hair, face bones, photo check, "
	                                                         "snapshots, missing views and align")
	S.faceoff_head = bpy.props.PointerProperty(name="Head mesh", type=bpy.types.Object, poll=lambda self, o: o.type == "MESH")
	S.faceoff_active = bpy.props.StringProperty()
	S.faceoff_status = bpy.props.StringProperty()
	S.faceoff_photo_mix = bpy.props.FloatProperty(name="Model <-> Photo", min=0, max=1, default=0.5, update=_look_update,
	                                              description="0 shows only the model, 1 only the photo")
	S.faceoff_wire = bpy.props.BoolProperty(name="Wireframe", default=False, update=_look_update)
	S.faceoff_show_auto = bpy.props.BoolProperty(name="Auto points", default=False, description="Show the automatic face points (green) and let you drag them")
	S.faceoff_net = bpy.props.BoolProperty(name="Net", default=True, description="Draw the head's mesh over the photo: thin lines for the surface, a bright line for its outline")
	lo, hi = SLIDER_RANGE["rigidity"]
	S.faceoff_rigidity = bpy.props.FloatProperty(name="Stiffness", min=lo, max=hi, default=1.0, soft_min=0.05, soft_max=5,
	                                             get=_slider_value("rigidity"), set=_slider_store("rigidity"),
	                                             description="Low lets the head bend more to reach the pins; high keeps it near the starting head")
	lo, hi = SLIDER_RANGE["symmetry"]
	S.faceoff_symmetry = bpy.props.FloatProperty(name="Symmetry", min=lo, max=hi, default=1.0, soft_max=5,
	                                             get=_slider_value("symmetry"), set=_slider_store("symmetry"),
	                                             description="How strongly left and right are kept alike")
	if _state["handler"] is None:
		_state["handler"] = bpy.types.SpaceView3D.draw_handler_add(draw_pins, (), "WINDOW", "POST_PIXEL")
	for name, fn in _HANDLERS:
		if fn not in getattr(bpy.app.handlers, name):
			getattr(bpy.app.handlers, name).append(fn)
	# The sections under the six steps, in the order they are registered: Photo, Camera, Align (and Help and
	# defaults, which its bl_order puts last); Appearance (with the pin tool's and Grab's operators); Model (what
	# the fit may move); Head (resolution, scale, parts) and Expressions (ARKit); Texture settings; Photo check
	# and Snapshots; Animation (import, live, video). unregister() goes through them backwards.
	from . import ui_head, ui_views, ui_texture, ui_workflow, ui_animation, ui_eyes
	ui_views.register()
	ui_appearance.register()
	ui_model.register()
	from . import ui_fit                    # phase 2: the one "Better fit" sub-panel (its parts register through it)
	ui_fit.register()
	ui_head.register()
	ui_texture.register()
	from . import ui_texture_clean          # phase 3: masks, game texture and extra maps, under Texture settings
	ui_texture_clean.register()
	ui_eyes.register()                      # phase 9: eyes
	from . import ui_hair as _ui_hair; _ui_hair.register()      # P7 hair: the Hair panel (after Eyes)
	from . import ui_rig; ui_rig.register()      # P8: Face bones
	from . import ui_body; ui_body.register()    # P10: Body
	ui_workflow.register()
	from . import ui_expressions                  # personal expressions (P4-01, P4-02), under Expressions (ARKit)
	ui_expressions.register()
	ui_animation.register()                       # animation import, live drive, video (P4-03 to P4-05)


def unregister():
	cancel_job()
	from . import ui_export
	ui_export.unregister()
	from . import ui_expressions, ui_head, ui_heads, ui_texture, ui_views, ui_workflow, ui_animation, ui_eyes
	from . import ui_hair as _ui_hair; _ui_hair.unregister()      # P7 hair
	from . import ui_body; ui_body.unregister()    # P10
	from . import ui_rig; ui_rig.unregister()      # P8
	ui_eyes.unregister()
	ui_animation.unregister()
	ui_expressions.unregister()
	ui_workflow.unregister()
	from . import ui_texture_clean
	ui_texture_clean.unregister()
	ui_texture.unregister()
	ui_head.unregister()
	from . import ui_fit
	ui_fit.unregister()
	ui_model.unregister()
	ui_appearance.unregister()
	ui_views.unregister()
	for name, fn in _HANDLERS:
		if fn in getattr(bpy.app.handlers, name):
			getattr(bpy.app.handlers, name).remove(fn)
	for km, kmi in _keymaps:
		km.keymap_items.remove(kmi)
	_keymaps.clear()
	bpy.types.TOPBAR_MT_edit.remove(_edit_menu)
	_state["pin_mode"] = False
	E.stop_solver()
	if _state["handler"] is not None:
		bpy.types.SpaceView3D.draw_handler_remove(_state["handler"], "WINDOW")
		_state["handler"] = None
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
	ui_heads.unregister()
	for p in ("faceoff_head", "faceoff_active", "faceoff_status", "faceoff_photo_mix", "faceoff_wire", "faceoff_show_auto", "faceoff_net",
	          "faceoff_rigidity", "faceoff_symmetry", "faceoff_all_tools"):
		delattr(bpy.types.Scene, p)
	del bpy.types.WindowManager.faceoff_on
