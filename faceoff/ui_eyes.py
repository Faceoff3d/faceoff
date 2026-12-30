# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The Eyes panel (Phase 9): seat and size (P9-01), quality (P9-02), colour (P9-03), look (P9-04), details (P9-05).

Everything stored goes into session["eyes"] through eyes.py, eye_materials.py, eye_look.py and eye_details.py.
The controls are properties mirrored from the session (as in ui_head.py): an update writes the session, applies
it and saves it, so Blender's own undo brings the session and the scene back together.
"""
import json
import os

import bpy
import bpy.utils.previews

from . import engine as E
from . import guards as G
from . import eyes as EY
from . import ui_text as T

try:
	from . import eye_materials as EM
except ImportError:                      # the phase is built task by task; a part that is not there is not shown
	EM = None
try:
	from . import eye_look as EL
except ImportError:
	EL = None
try:
	from . import eye_details as ED
except ImportError:
	ED = None

_syncing = [False]
_shown = [""]
_previews = {"coll": None}
_problem = {"points": [], "handler": None}      # where Test turn found a lid in an eye: drawn red in the 3D view
THUMBS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "eyes", "thumbs")


def _ui():
	from . import ui
	return ui


def _session():
	s = _ui().session()
	if s is None or bpy.data.objects.get(s["head"]) is None:
		return None
	return s


def _to_srgb255(c):
	return [round(255 * (12.92 * v if v <= 0.0031308 else 1.055 * max(v, 0.0) ** (1 / 2.4) - 0.055), 1) for v in c[:3]]


# ---------------------------------------------------------------- updates
def _apply(what):
	"""A property update that writes one thing to the session and applies it."""
	def update(self, context):
		if _syncing[0]:
			return
		s = _session()
		if s is None:
			return
		p = context.scene.faceoff_eyes
		blk = EY.block(s)
		try:
			if what == "size":
				EY.set_radius(s, p.size_mm / 2.0)
			elif what == "depth":
				EY.set_depth(s, p.depth_mm)
			elif what == "level":
				(ED.set_detail_level if ED else EY.set_level)(s, p.level)
			elif what == "preset" and EM:
				if p.preset != "custom":
					EM.apply_colour(s, p.preset)
			elif what == "colour" and EM:
				side = "both" if p.same_both else p.side
				EM.apply_colour(s, {"inner": _to_srgb255(p.inner), "outer": _to_srgb255(p.outer), "ring": p.ring,
				                    "pupil_mm": p.pupil_mm, "sclera": p.sclera}, side)
			elif what == "same" and EM:
				c = blk["colour"]
				c["same_both"] = bool(p.same_both)
				if p.same_both:
					c["R"] = dict(c.get("L") or {})
				EM.apply_colour(s)
			elif what == "look" and EL:
				blk["look"]["lids_follow"] = bool(p.lids_follow)
				blk["look"]["mode"] = p.look_mode
				blk["look"]["yaw"], blk["look"]["pitch"] = EL.clamp(p.yaw, p.pitch)
				EL.apply(s)
			elif what == "aim" and EL:
				EL.set_straight(s, p.yaw, p.pitch)
			elif what == "details":
				d = blk["details"]
				d.update(lashes=bool(p.lashes), lash_style=p.lash_style, lash_length=p.lash_length,
				         lash_density=p.lash_density, tear_line=bool(p.tear_line), caruncle=bool(p.caruncle),
				         shadow=p.shadow)
				EY.after_apply(s)
		except RuntimeError as e:
			context.scene.faceoff_status = str(e)
		E.save(s)
		sync_from_session()
	return update


def _preset_items(self, context):
	items = []
	if EM is None:
		return [("brown", "Brown", "")]
	pc = _previews["coll"]
	for i, k in enumerate(list(EM.ORDER) + list(EM.EFFECTS)):
		icon = pc[k].icon_id if pc is not None and k in pc else 0
		items.append((k, EM.PRESETS[k].get("label", k), "Eye colour: " + EM.PRESETS[k].get("label", k), icon, i))
	items.append(("custom", "Custom", "Your own numbers (More)", pc["custom"].icon_id if pc is not None and "custom" in pc else 0, len(items)))
	_preset_items.keep = items            # Blender needs the strings of a dynamic list kept alive
	return items


def _lash_items(self, context):
	s = _session()
	styles = ED.lash_styles(bpy.data.objects[s["head"]]) if s and ED else []
	items = [(k, ED.LASH_LABELS.get(k, k), "Lash style") for k in styles] or [("eyelashes01", "Natural", "Lash style")]
	_lash_items.keep = items
	return items


class FaceOffEyeProps(bpy.types.PropertyGroup):
	"""The eyes of the current head, as the Eyes panel shows them"""
	size_mm: bpy.props.FloatProperty(name="Eyeball size", default=24.0, min=22.0, max=26.0, step=10, precision=1, update=_apply("size"),
	                                 description="How wide each eyeball is, in millimetres. A real adult eye is about 24")
	depth_mm: bpy.props.FloatProperty(name="Depth", default=0.0, min=-3.0, max=3.0, step=10, precision=1, update=_apply("depth"),
	                                  description="Move both eyes forwards (plus) or back (minus), in millimetres")
	level: bpy.props.EnumProperty(name="Eye quality", items=EY.LEVELS, update=_apply("level"),
	                              description="Game: light eyes for games. High: more polygons and a cornea bulge, for close-ups")
	preset: bpy.props.EnumProperty(name="Colour", items=_preset_items, update=_apply("preset"), description="Eye colour")
	inner: bpy.props.FloatVectorProperty(name="Inner colour", subtype="COLOR", size=3, min=0.0, max=1.0, default=(0.16, 0.06, 0.02),
	                                     update=_apply("colour"), description="The iris round the pupil")
	outer: bpy.props.FloatVectorProperty(name="Outer colour", subtype="COLOR", size=3, min=0.0, max=1.0, default=(0.06, 0.02, 0.01),
	                                     update=_apply("colour"), description="The iris towards its edge")
	ring: bpy.props.FloatProperty(name="Ring darkness", default=0.5, min=0.0, max=1.0, update=_apply("colour"),
	                              description="How dark the ring round the iris is. Light eyes need a darker ring")
	pupil_mm: bpy.props.FloatProperty(name="Pupil size", default=4.0, min=2.0, max=8.0, step=10, precision=1, update=_apply("colour"),
	                                  description="How wide the pupil is, in millimetres (2 in bright light, 8 in the dark)")
	sclera: bpy.props.EnumProperty(name="Sclera", update=_apply("colour"), description="The white of the eye",
	                               items=[("clear", "Clear", "A clear white with faint veins"), ("warm", "Warm", "A warmer white, more veins"),
	                                      ("tired", "Tired", "A pinker white with strong veins")])
	same_both: bpy.props.BoolProperty(name="Same for both eyes", default=True, update=_apply("same"),
	                                  description="Off: each eye has its own colour")
	side: bpy.props.EnumProperty(name="Eye", items=[("L", "Left eye", "The character's left eye"), ("R", "Right eye", "The character's right eye")],
	                             update=lambda self, context: sync_from_session(), description="Which eye the colour controls change")
	more: bpy.props.BoolProperty(name="More", default=False, description="Show the colour's own numbers")
	look_mode: bpy.props.EnumProperty(name="Look at", items=EL.MODES if EL else [("straight", "Straight ahead", "")],
	                                  update=_apply("look"), description="What the eyes look at")
	yaw: bpy.props.FloatProperty(name="Left-right", default=0.0, min=-30.0, max=30.0, step=100, precision=1, update=_apply("aim"),
	                             description="Turn both eyes to the character's left (plus) or right (minus), in degrees")
	pitch: bpy.props.FloatProperty(name="Up-down", default=0.0, min=-25.0, max=20.0, step=100, precision=1, update=_apply("aim"),
	                               description="Turn both eyes up (plus) or down (minus), in degrees")
	lids_follow: bpy.props.BoolProperty(name="Lids follow eyes", default=True, update=_apply("look"),
	                                    description="The eyelids move with the eyes, as real lids do")
	lashes: bpy.props.BoolProperty(name="Lashes", default=True, update=_apply("details"), description="Eyelashes")
	lash_style: bpy.props.EnumProperty(name="Style", items=_lash_items, update=_apply("details"), description="Lash style")
	lash_length: bpy.props.FloatProperty(name="Length", default=1.0, min=0.3, max=2.0, update=_apply("details"), description="How long the lashes are")
	lash_density: bpy.props.FloatProperty(name="Density", default=1.0, min=0.0, max=1.0, update=_apply("details"), description="How many lashes there are")
	tear_line: bpy.props.BoolProperty(name="Tear line", default=False, update=_apply("details"), description="A thin wet line along the lower lid")
	caruncle: bpy.props.BoolProperty(name="Inner corner", default=True, update=_apply("details"),
	                                 description="The small pink mound in the inner corner (a colour only at Game quality)")
	shadow: bpy.props.FloatProperty(name="Eye shadow", default=0.6, min=0.0, max=1.0, update=_apply("details"),
	                                description="How dark the soft shadow under the lids is. 0 removes it")


@bpy.app.handlers.persistent            # or Blender drops the handler at the first File > Open
def sync_from_session(*_):
	"""Bring the panel's values in line with the session (after a load, an undo, or any change made elsewhere)."""
	try:
		s = _session()
		p = bpy.context.scene.faceoff_eyes
	except (AttributeError, RuntimeError, TypeError, KeyError):
		return
	if s is None:
		return
	_syncing[0] = True
	try:
		blk = EY.block(s)
		p.size_mm, p.depth_mm = 2.0 * blk["radius_mm"], blk["depth_mm"]
		p.level = blk["level"]
		if EM:
			c = blk["colour"]
			p.same_both = bool(c.get("same_both", True))
			side = "L" if p.same_both else p.side
			own = bool(c.get(side))
			try:
				p.preset = "custom" if own or c.get("preset") not in EM.PRESETS else c["preset"]
			except TypeError:
				pass
			q = EM.params(s, side)
			p.inner, p.outer = EM.linear(q["inner"]), EM.linear(q["outer"])
			p.ring, p.pupil_mm = float(q["ring"]), float(q["pupil_mm"])
			p.sclera = q.get("sclera", "clear") if q.get("sclera") in EM.SCLERAS else "clear"
		if EL:
			lk = blk["look"]
			p.look_mode, p.yaw, p.pitch, p.lids_follow = lk["mode"], lk["yaw"], lk["pitch"], bool(lk["lids_follow"])
		d = blk["details"]
		p.lashes, p.lash_length, p.lash_density = bool(d["lashes"]), d["lash_length"], d["lash_density"]
		p.tear_line, p.caruncle, p.shadow = bool(d["tear_line"]), bool(d["caruncle"]), d["shadow"]
		try:
			p.lash_style = d["lash_style"]
		except TypeError:
			pass
	except (KeyError, TypeError, ValueError) as e:
		E.log("eyes panel not in step:", e)
	finally:
		_syncing[0] = False


def _draw_problem():
	"""Red dots in the 3D view on the lid points that Test turn found inside an eye."""
	if not _problem["points"]:
		return
	import gpu
	from gpu_extras.batch import batch_for_shader
	try:
		sh = gpu.shader.from_builtin("UNIFORM_COLOR")
		batch = batch_for_shader(sh, "POINTS", {"pos": _problem["points"]})
		gpu.state.point_size_set(9.0)
		gpu.state.depth_test_set("NONE")
		sh.bind()
		sh.uniform_float("color", (1.0, 0.08, 0.08, 1.0))
		batch.draw(sh)
		gpu.state.point_size_set(1.0)
	except (RuntimeError, ValueError, TypeError) as e:      # drawing must never stop the 3D view
		E.log("eye problem points not drawn:", e)
		_problem["points"] = []


@bpy.app.handlers.persistent
def _forget_problem(*_):
	_problem["points"] = []


def _sync_soon():
	sync_from_session()
	return None


# ---------------------------------------------------------------- operators
class _Op:
	@classmethod
	def poll(cls, context):
		ui = _ui()
		return not ui.busy() and _session() is not None and G.poll_object_mode(cls, context)

	def done(self, context, status):
		sync_from_session()
		_ui().refresh(context, status)
		return {"FINISHED"}


class FACEOFF_OT_eyes_reseat(_Op, bpy.types.Operator):
	"""Seat both eyeballs under the lids again"""
	bl_idname = "faceoff.eyes_reseat"
	bl_label = "Face-Off: re-seat eyes"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		s = _session()
		if EY.block(s)["model"] != "ball":
			self.report({"ERROR"}, "This head has no separate eyeballs yet. Press Convert eyes first.")
			return {"CANCELLED"}
		_forget_problem()
		if EY.reseat(s) is None:
			self.report({"ERROR"}, "No lid openings were found on this head.")
			return {"CANCELLED"}
		return self.done(context, EY.status_line(s))


class FACEOFF_OT_eyes_convert(_Op, bpy.types.Operator):
	"""Replace this head's older eyes with two separate eyeballs, seated under the lids"""
	bl_idname = "faceoff.eyes_convert"
	bl_label = "Face-Off: convert eyes"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		s = _session()
		try:
			EY.convert_old_eyes(s)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return self.done(context, EY.status_line(s))


class FACEOFF_OT_eyes_test_turn(_Op, bpy.types.Operator):
	"""Turn both eyes left, right, up and down with the lids following and report anywhere a lid touches an eye. The points that touch are shown in red and selected on the head"""
	bl_idname = "faceoff.eyes_test_turn"
	bl_label = "Face-Off: test turn"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		s = _session()
		if not EY.block(s).get("seat"):
			EY.after_apply(s)
		rep = EY.clearance_report(s)
		if rep is None:
			self.report({"ERROR"}, "The eyes are not seated yet.")
			return {"CANCELLED"}
		t = EY.turn_summary(rep)
		head = E.head_object(s)
		sel = set(t["verts"])
		for v in head.data.vertices:
			v.select = v.index in sel
		_problem["points"] = EY.problem_points(s, sorted(sel))
		half = "" if t["half_blink_mm"] is None or t["half_blink_mm"] > -0.1 else f" Half blink: {-t['half_blink_mm']:.1f} mm inside."
		if t["inside"]:
			msg = f"Problem: {len(sel)} points of the lids go {-t['deepest_mm']:.1f} mm into an eye when it turns (shown in red)." + half
		else:
			msg = f"Turn test passed: no contact at 30 degrees left, right and down and 20 up; widest gap {t['central_gap_max_mm']:.1f} mm." + half
		return self.done(context, msg)


class FACEOFF_OT_eyes_from_photos(_Op, bpy.types.Operator):
	"""Read the eye colour from the photos and pick the nearest colour. Needs a photo from the front"""
	bl_idname = "faceoff.eyes_from_photos"
	bl_label = "Face-Off: eye colour from photos"
	bl_options = {"REGISTER"}       # its undo step is made when the job ends (done, below); UNDO as well made two

	def execute(self, context):
		s = _session()
		ui = _ui()
		if not any(v.get("found") for v in s["views"]):
			self.report({"ERROR"}, "Add photos first.")
			return {"CANCELLED"}
		job = EM.photo_colour_job(s)

		def done(ctx, job):
			sync_from_session()
			ui.refresh(ctx, job.data.get("message") or "")
			ui.undo_step("eye colour from photos")
		ui.run_job(context, job, done)
		return {"FINISHED"}


class FACEOFF_OT_eyes_test_look(_Op, bpy.types.Operator):
	"""Check the lids against the eyes at every look limit, with the lids following, and report any problem"""
	bl_idname = "faceoff.eyes_test_look"
	bl_label = "Face-Off: test look"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		s = _session()
		if not EY.block(s).get("seat"):
			EY.after_apply(s)
		t, rep = EL.test_look(s)
		if t is None:
			self.report({"ERROR"}, "The eyes are not seated yet.")
			return {"CANCELLED"}
		if t["inside"]:
			msg = f"Problem: looking {t['worst']}, a lid goes {-t['deepest_mm']:.1f} mm into an eye."
		else:
			msg = f"Look test passed: {t['poses']} poses, no contact; widest gap {t['central_gap_max_mm']:.1f} mm."
		return self.done(context, msg)


class FACEOFF_OT_eyes_look_reset(_Op, bpy.types.Operator):
	"""Look straight ahead again"""
	bl_idname = "faceoff.eyes_look_reset"
	bl_label = "Face-Off: look straight ahead"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		s = _session()
		EL.set_straight(s, 0.0, 0.0)
		return self.done(context, "Eyes look straight ahead.")


# ---------------------------------------------------------------- panel
class FACEOFF_PT_eyes(T.HelpHeader, bpy.types.Panel):
	help_section = "eyes"
	bl_label = "Eyes"
	bl_idname = "FACEOFF_PT_eyes"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	bl_options = {"DEFAULT_CLOSED"}

	@classmethod
	def poll(cls, context):
		return context.window_manager.faceoff_on

	def draw(self, context):
		lay = self.layout
		s = _session()
		if s is None:
			lay.label(text="Add the head first.")
			return
		p = context.scene.faceoff_eyes
		blk = EY.block(s)
		sig = json.dumps([s.get("id"), blk["radius_mm"], blk["depth_mm"], blk["level"], blk["colour"], blk["look"], blk["details"]])
		if sig != _shown[0] and not _syncing[0]:        # the session changed elsewhere (another head, a load): catch up
			_shown[0] = sig                             # (a draw may not write properties; a timer may)
			bpy.app.timers.register(_sync_soon, first_interval=0.0)
		_ui()._draw_text(lay, [EY.status_line(s)])
		if blk["model"] != "ball":
			ok, why = EY.can_convert(s)
			if ok:
				lay.operator("faceoff.eyes_convert", text="Convert eyes" if EY.old_eye_mesh(s) else "Add eyeballs")
			else:
				_ui()._draw_text(lay, [why])
			return
		col = lay.column(align=True)
		col.prop(p, "size_mm")
		col.prop(p, "depth_mm")
		row = lay.row(align=True)
		row.operator("faceoff.eyes_reseat", text="Re-seat eyes")
		row.operator("faceoff.eyes_test_turn", text="Test turn")
		lay.prop(p, "level", expand=True)
		if EM:
			box = lay.box()
			box.label(text="Colour")
			if _previews["coll"] is not None and len(_previews["coll"]):
				box.template_icon_view(p, "preset", show_labels=True, scale=4.0, scale_popup=3.5)
			box.prop(p, "preset", text="")
			c = blk["colour"]
			if c.get("source") == "photo" and c.get("photo"):
				box.label(text=f"From photo {c['photo']}")
			box.operator("faceoff.eyes_from_photos", text="From photos")
			box.prop(p, "more", icon="TRIA_DOWN" if p.more else "TRIA_RIGHT", emboss=False)
			if p.more:
				sub = box.column(align=True)
				sub.prop(p, "same_both")
				if not p.same_both:
					sub.prop(p, "side", expand=True)
				sub.prop(p, "inner")
				sub.prop(p, "outer")
				sub.prop(p, "ring", slider=True)
				sub.prop(p, "pupil_mm")
				sub.prop(p, "sclera")
		if EL:
			box = lay.box()
			box.label(text="Look")
			box.prop(p, "look_mode", text="Look at")
			if p.look_mode == "straight":
				sub = box.column(align=True)
				sub.prop(p, "yaw", slider=True)
				sub.prop(p, "pitch", slider=True)
				box.operator("faceoff.eyes_look_reset", text="Straight ahead")
			elif p.look_mode == "target":
				box.label(text="Move FaceOff_LookTarget.")
			sub = box.row()
			sub.enabled = p.look_mode != "arkit"
			sub.prop(p, "lids_follow")
			box.operator("faceoff.eyes_test_look", text="Test look")
		if ED:
			box = lay.box()
			box.label(text="Details")
			head = bpy.data.objects[s["head"]]
			if ED.lash_styles(head):
				box.prop(p, "lashes")
				sub = box.column(align=True)
				sub.enabled = p.lashes
				sub.prop(p, "lash_style")
				sub.prop(p, "lash_length", slider=True)
				sub.prop(p, "lash_density", slider=True)
			else:
				_ui()._draw_text(box, ["Lashes need a head with two lid openings."])
			box.prop(p, "tear_line")
			box.prop(p, "caruncle")
			box.prop(p, "shadow", slider=True)


CLASSES = (FaceOffEyeProps, FACEOFF_OT_eyes_reseat, FACEOFF_OT_eyes_convert, FACEOFF_OT_eyes_test_turn,
           FACEOFF_OT_eyes_from_photos, FACEOFF_OT_eyes_test_look, FACEOFF_OT_eyes_look_reset, FACEOFF_PT_eyes)
_HANDLERS = ("load_post", "undo_post", "redo_post")


def _load_previews():
	pc = bpy.utils.previews.new()
	if os.path.isdir(THUMBS):
		for fn in sorted(os.listdir(THUMBS)):
			if fn.lower().endswith(".png"):
				pc.load(os.path.splitext(fn)[0], os.path.join(THUMBS, fn), "IMAGE")
	_previews["coll"] = pc


def register():
	try:
		_load_previews()
	except (RuntimeError, OSError, ImportError) as e:
		E.log("eye colour thumbnails not loaded:", e)
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.Scene.faceoff_eyes = bpy.props.PointerProperty(type=FaceOffEyeProps)
	for h in _HANDLERS:
		if sync_from_session not in getattr(bpy.app.handlers, h):
			getattr(bpy.app.handlers, h).append(sync_from_session)
		if _forget_problem not in getattr(bpy.app.handlers, h):
			getattr(bpy.app.handlers, h).append(_forget_problem)
	if _problem["handler"] is None and not bpy.app.background:
		_problem["handler"] = bpy.types.SpaceView3D.draw_handler_add(_draw_problem, (), "WINDOW", "POST_VIEW")


def unregister():
	if _problem["handler"] is not None:
		bpy.types.SpaceView3D.draw_handler_remove(_problem["handler"], "WINDOW")
		_problem["handler"] = None
	_forget_problem()
	for h in _HANDLERS:
		if sync_from_session in getattr(bpy.app.handlers, h):
			getattr(bpy.app.handlers, h).remove(sync_from_session)
		if _forget_problem in getattr(bpy.app.handlers, h):
			getattr(bpy.app.handlers, h).remove(_forget_problem)
	del bpy.types.Scene.faceoff_eyes
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
	if _previews["coll"] is not None:
		bpy.utils.previews.remove(_previews["coll"])
		_previews["coll"] = None
