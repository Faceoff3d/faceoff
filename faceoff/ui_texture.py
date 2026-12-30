# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Texture panel (P1-12 and phase 3): every texture option in one place, on top of Face-Off's bake.

Settings live in the session ("texture_settings", see texture_settings.py); the property group on the scene has
no values of its own, it reads and writes the session, so the panel can draw them: the size, the UV layout (the mesh's own or one of Face-Off's), the clean-up
of phase 3 (Clean texture, Skin only, Remove lighting, Fill from) and FaceBuilder's options of P1-12. A session
without settings bakes the classic way, and the panel then shows the classic values. Buttons: Create texture, Show
texture, Show solid, Export, Clear, Reset (size), Reset (advanced), the clean and classic presets.
Masks, the game texture and the extra maps are in the sub-panel below it (ui_texture_clean.py).
"""
import os
import tempfile

import bpy
from bpy_extras.io_utils import ExportHelper

from . import engine as E
from . import texture_files as TF
from . import texture_quality as TQ
from . import texture_settings as TS
from . import ui_text as T

FILL_ITEMS = [m for m in TQ.FILL_MODES if m[0] in ("nearby", "mirror")]


def _ui():
	from . import ui
	return ui


def default_size():
	"""The texture size a head with no texture settings of its own starts with: the preferences' (P1-14)."""
	from . import prefs
	return int(prefs.get("texture_size"))


def _shown():
	"""The values the panel shows: the session's own (texture_settings.shown); with no session yet, what a new
	head will start with, at the size from the preferences. There is no second copy in the scene, so a new head,
	an undo and a reopened file cannot show anything but what the bake will use."""
	s = _ui().session()
	ts = TS.shown(s)
	if not s:
		ts["width"] = ts["height"] = TS.clamp_size(default_size())
	return ts


def _from_props(sc=None, old=None):
	"""The settings as the panel shows them (kept under its old name: operators and tests read it)."""
	return _shown()


def _store(values):
	"""Write settings into the session at once, so the undo step of the change holds them. Without a session
	(no head with photos yet) there is nowhere to keep them: the panel goes on showing what a new head gets."""
	s = _ui().session()
	if not s:
		return False
	ts = TS.shown(s)
	ts.update(values)
	s["texture_settings"] = ts
	E.save(s)
	return True


def set_props(sc, ts):
	"""Take over several settings at once (the Reset buttons, the presets, the tests)."""
	return _store({k: v for k, v in ts.items() if k in TS.KEYS})


@bpy.app.handlers.persistent
def sync_from_session(*_):
	"""Kept for its callers (the handlers, a new session, the preferences): the panel reads the session itself,
	so there is nothing to bring in step."""
	return None


def _get(name):
	def get(self):
		return _shown()[name]
	return get


def _set(name, kind):
	def set_(self, value):
		_store({name: kind(value)})
	return set_


def _set_size(name):
	def set_(self, value):
		_store({name: TS.clamp_size(value)})       # 256 to 8192, whatever is typed or set by a script
	return set_


def _layout_get(self):
	ids = [i[0] for i in TS.UV_LAYOUTS]
	v = _shown()["uv_layout"]
	return ids.index(v) if v in ids else 0


LAYOUT_NOTES = {"shown": "UV layout: {name}. The texture made for it is shown.",
                "missing": "UV layout: {name}. No texture has been made for it yet: the head shows the one made before until you make the texture again."}


def _layout_set(self, value):
	"""The UV layout setting. Switching it also switches what the head shows, when a texture was already made for
	that layout: so switching the layout and back gives back exactly what was there (judge of phase 3)."""
	key, label = TS.UV_LAYOUTS[value][0], TS.UV_LAYOUTS[value][1]
	if not _store({"uv_layout": key}):
		return
	s = _ui().session()
	try:
		from . import texture_out
		state = texture_out.show_for_layout(s, key)
	except Exception as e:       # a setting must never fail to be set
		E.log(f"the texture for the {key} layout could not be shown: {e}")
		return
	if state == "shown":
		E.save(s)
	if state in LAYOUT_NOTES and hasattr(self.id_data, "faceoff_status"):
		self.id_data.faceoff_status = LAYOUT_NOTES[state].format(name=label)


# ---- the clean-up of phase 3 lives in "quality": "raw", "clean" or a dictionary of texture_quality's settings
def _quality():
	try:
		return TQ.resolve(_shown().get("quality", "raw"))
	except (ValueError, TypeError, AttributeError, KeyError):
		return TQ.resolve("raw")


def _clean_get(self):
	return not TQ.is_raw(_quality())


def _clean_values(**change):
	"""The session's quality as a clean dictionary with these values changed. Clean-up settings the panel does not
	show (set from the command line) are kept."""
	before = _shown().get("quality")
	q = dict(before) if isinstance(before, dict) and before.get("preset", "clean") == "clean" else {}
	now = _quality()
	base = now if not TQ.is_raw(now) else TQ.resolve("clean")
	fill = base["fill_mode"] if base["fill_mode"] in ("nearby", "mirror") else "mirror"
	q.update(preset="clean", skin_only=bool(base["skin_only"]), delight=round(float(base["delight"]), 3), fill_mode=fill)
	q.update(change)
	return q


def _clean_set(self, value):
	_store({"quality": _clean_values() if value else "raw"})


def _skin_get(self):
	q = _quality()
	return bool((q if not TQ.is_raw(q) else TQ.resolve("clean"))["skin_only"])


def _skin_set(self, value):
	if _clean_get(self):
		_store({"quality": _clean_values(skin_only=bool(value))})


def _delight_get(self):
	q = _quality()
	return float((q if not TQ.is_raw(q) else TQ.resolve("clean"))["delight"])


def _delight_set(self, value):
	if _clean_get(self):
		_store({"quality": _clean_values(delight=round(float(value), 3))})


def _fill_get(self):
	q = _quality()
	mode = (q if not TQ.is_raw(q) else TQ.resolve("clean"))["fill_mode"]
	ids = [m[0] for m in FILL_ITEMS]
	return ids.index(mode) if mode in ids else ids.index("mirror")


def _fill_set(self, value):
	if _clean_get(self):
		_store({"quality": _clean_values(fill_mode=FILL_ITEMS[value][0])})


class FaceOffTextureProps(bpy.types.PropertyGroup):
	"""The texture settings of the head being worked on. Every value is read from and written to the session
	("texture_settings"; what a new head starts with is texture_settings.NEW), so the panel, undo, a reopened file
	and the bake can never disagree."""
	width: bpy.props.IntProperty(name="Width", min=TS.MIN_SIZE, max=TS.MAX_SIZE, get=_get("width"), set=_set_size("width"),
	                             description=f"Texture width in pixels, {TS.MIN_SIZE} to {TS.MAX_SIZE}. 4096 or larger takes noticeably longer to make")
	height: bpy.props.IntProperty(name="Height", min=TS.MIN_SIZE, max=TS.MAX_SIZE, get=_get("height"), set=_set_size("height"),
	                              description=f"Texture height in pixels, {TS.MIN_SIZE} to {TS.MAX_SIZE}. 4096 or larger takes noticeably longer to make")
	uv_layout: bpy.props.EnumProperty(name="UV layout", items=TS.UV_LAYOUTS, get=_layout_get, set=_layout_set,
	                                  description="Which UV map the texture is made for. The layouts other than the mesh's own are Face-Off's own; a new UV map is added to the head and its own map is kept")
	clean: bpy.props.BoolProperty(name="Clean texture", get=_clean_get, set=_clean_set,
	                              description="Clean the texture up: skin masks, lighting removed, colours matched, gaps filled. Off gives the plain projection of the photos")
	skin_only: bpy.props.BoolProperty(name=TQ.LABELS["skin_only"][0], get=_skin_get, set=_skin_set, description=TQ.LABELS["skin_only"][1])
	delight: bpy.props.FloatProperty(name=TQ.LABELS["delight"][0], min=0.0, max=1.0, get=_delight_get, set=_delight_set,
	                                 description=TQ.LABELS["delight"][1])
	fill_mode: bpy.props.EnumProperty(name="Fill from", items=FILL_ITEMS, get=_fill_get, set=_fill_set,
	                                  description="With Autofill on: what is put where no photo sees the skin")
	angle_strictness: bpy.props.FloatProperty(name="Angle strictness", min=0.0, max=100.0,
	                                          get=_get("angle_strictness"), set=_set("angle_strictness", float),
	                                          description="0 averages all photos; 100 uses only the photo that sees each spot most squarely")
	expand_pct: bpy.props.FloatProperty(name="Expand edges (%)", min=0.0, max=10.0,
	                                    get=_get("expand_pct"), set=_set("expand_pct", float),
	                                    description="Grow the coloured area past the edge of the photos, in percent of the texture size. With Clean texture: grow the islands into unused texture, against seams")
	backface_culling: bpy.props.BoolProperty(name="Back face culling", get=_get("backface_culling"), set=_set("backface_culling", bool),
	                                         description="Ignore skin that faces away from a photo")
	equalize_brightness: bpy.props.BoolProperty(name="Equalise brightness", get=_get("equalize_brightness"), set=_set("equalize_brightness", bool),
	                                            description="Even out the brightness of the photos against the best one")
	equalize_colour: bpy.props.BoolProperty(name="Equalise colour", get=_get("equalize_colour"), set=_set("equalize_colour", bool),
	                                        description="Even out the colour of the photos against the best one. With Clean texture: also pull the photos to one colour where they meet")
	autofill: bpy.props.BoolProperty(name="Autofill", get=_get("autofill"), set=_set("autofill", bool),
	                                 description="Fill spots no photo sees from the colours around them. With Clean texture: from the other side of the face or the skin tone around, as Fill from says")
	blend_existing: bpy.props.BoolProperty(name="Blend into existing texture", get=_get("blend_existing"), set=_set("blend_existing", bool),
	                                       description="Keep the head's old texture wherever no photo sees the skin. With Clean texture and Autofill: keep its fine detail in the filled skin")
	auto_apply: bpy.props.BoolProperty(name="Apply to head automatically", get=_get("auto_apply"), set=_set("auto_apply", bool),
	                                   description="Show the new texture on the head as soon as it is made")


# ---------------------------------------------------------------- actions (also used by the tests)
def texture_image(s):
	path = (s or {}).get("texture")
	return path if path and os.path.exists(path) else None


def show_texture(context, on=True):
	for win in context.window_manager.windows:
		for area in win.screen.areas:
			if area.type == "VIEW_3D":
				area.spaces.active.shading.type = "MATERIAL" if on else "SOLID"
	return True


def export_texture(s, path, fmt="PNG"):
	"""Save the baked texture as PNG or JPEG. Returns the path written."""
	src = texture_image(s)
	if src is None:
		raise RuntimeError("There is no texture to export. Create it first.")
	img = bpy.data.images.load(src, check_existing=False)
	try:
		root, ext = os.path.splitext(path)
		if ext.lower() not in ((".png",) if fmt == "PNG" else (".jpg", ".jpeg")):
			path = root + (".png" if fmt == "PNG" else ".jpg")
		os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
		st = bpy.context.scene.render.image_settings
		old = (st.file_format, st.color_mode, st.quality)
		try:
			st.file_format = fmt
			st.color_mode = "RGB"
			st.quality = 95
			img.save_render(filepath=path, scene=bpy.context.scene)
		finally:
			st.file_format, st.color_mode, st.quality = old
	finally:
		bpy.data.images.remove(img)
	return path


def clear_texture(s):
	"""Remove the baked picture from the file and put the head's original material back."""
	ob = E.head_object(s)
	restored, copies = 0, []
	for slot in ob.material_slots:
		m = slot.material
		if E.is_material_copy(m):
			orig = E.copied_from(m)
			if orig is not None:
				slot.material = orig
				copies.append(m)
				restored += 1
	from . import texture_nape
	texture_nape.restore(ob)               # faces the bake gave the skin's material go back to theirs
	from . import eye_details
	eye_details.sync_skin(s)               # the lid margins too, before the copies are counted as unused
	for m in set(copies):
		if m.users == 0:
			bpy.data.materials.remove(m)
	img = bpy.data.images.get("FF_texture")
	if img is not None:
		bpy.data.images.remove(img)
	s["texture"] = None
	from . import uvlayouts
	uvlayouts.forget_textures(ob)          # the files stay on disk; the head no longer names them
	from . import head_model
	head_model.sync_low(s)                 # the low head shows the same material
	return restored


# ---------------------------------------------------------------- operators
class _Op:
	@classmethod
	def poll(cls, context):
		return not _ui().busy() and _ui().session() is not None


class FACEOFF_OT_texture_create(_Op, bpy.types.Operator):
	"""Make the head's texture from the photos with the texture settings, and show it on the head"""
	bl_idname = "faceoff.texture_create"
	bl_label = "Face-Off: create texture"
	bl_options = {"REGISTER"}

	@classmethod
	def poll(cls, context):
		return _ui().needs_fitted_photo(cls)

	def execute(self, context):
		ui = _ui()
		s = ui.session()
		if not s.get("texture_settings"):
			s["texture_settings"] = _from_props(context.scene)
		ts = TS.get(s)
		try:
			job = E.texture_job(s, assign=bool(ts["auto_apply"]), keep_older=True)       # a new file each time: no texture is written over
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}

		def done(ctx, job):
			rep = job.data["report"]
			if ts["auto_apply"]:
				show_texture(ctx, True)
			ui.refresh(ctx, f"Texture made: {rep['covered_pct']}% of the head skin" + (". " + rep["note"] if rep.get("note") else ""))
			ui.undo_step("create texture")
		state = ui.run_job(context, job, done)
		if state is not None and state != "done":
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_OT_texture_photos(_Op, bpy.types.Operator):
	"""Use every photo that has a face for the texture, or none of them"""
	bl_idname = "faceoff.texture_photos"
	bl_label = "Face-Off: texture photos"
	bl_options = {"REGISTER", "UNDO"}
	use: bpy.props.BoolProperty(default=True)

	@classmethod
	def description(cls, context, props):
		return "Use every photo with a face for the texture" if props.use else "Use no photo for the texture"

	def execute(self, context):
		ui = _ui()
		for v in ui.session()["views"]:
			if v.get("cam"):
				v["use_in_texture"] = bool(self.use)
		ui.refresh(context, "Every photo is used for the texture." if self.use else "No photo is used for the texture. Switch some on.")
		return {"FINISHED"}


class FACEOFF_OT_texture_show(_Op, bpy.types.Operator):
	"""Show the head with its texture (Material Preview), or plain (Solid)"""
	bl_idname = "faceoff.texture_show"
	bl_label = "Face-Off: show texture"
	on: bpy.props.BoolProperty(default=True)

	def execute(self, context):
		show_texture(context, self.on)
		return {"FINISHED"}


class FACEOFF_OT_texture_export(_Op, bpy.types.Operator, ExportHelper):
	"""Save the texture as a PNG or JPEG file"""
	bl_idname = "faceoff.texture_export"
	bl_label = "Export texture"
	filename_ext = ".png"
	filter_glob: bpy.props.StringProperty(default="*.png;*.jpg;*.jpeg", options={"HIDDEN"})
	fmt: bpy.props.EnumProperty(name="Format", items=[("PNG", "PNG", ""), ("JPEG", "JPEG", "")], default="PNG")

	@classmethod
	def poll(cls, context):
		return not _ui().busy() and texture_image(_ui().session()) is not None

	def invoke(self, context, event):
		s = _ui().session()
		self.filepath = os.path.join(os.path.dirname(s["texture"]), f"{s['head']}_baked_tex.png")
		context.window_manager.fileselect_add(self)
		return {"RUNNING_MODAL"}

	def execute(self, context):
		try:
			out = export_texture(_ui().session(), self.filepath, self.fmt)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		context.scene.faceoff_status = "Texture saved to " + out
		return {"FINISHED"}


class FACEOFF_OT_texture_clear(_Op, bpy.types.Operator):
	"""Remove the made texture and put the head's original material back"""
	bl_idname = "faceoff.texture_clear"
	bl_label = "Face-Off: clear texture"
	bl_options = {"REGISTER", "UNDO"}

	def invoke(self, context, event):
		return context.window_manager.invoke_confirm(self, event, title="Clear the texture?",
		                                             message="The made texture is removed; the head's original material comes back.",
		                                             confirm_text="Clear")

	def execute(self, context):
		ui = _ui()
		clear_texture(ui.session())
		ui.refresh(context, "Texture cleared.")
		return {"FINISHED"}


class FACEOFF_OT_texture_remove_older(_Op, bpy.types.Operator):
	"""Send the texture files Face-Off made earlier for this head to the recycle bin. The one on the head stays"""
	bl_idname = "faceoff.texture_remove_older"
	bl_label = "Face-Off: remove older textures"
	bl_options = {"REGISTER"}

	@staticmethod
	def found(session):
		ob = E.head_object(session)
		folder = session.get("out_dir") or tempfile.gettempdir()
		return folder, ob.name, TF.older_files(folder, ob.name, TF.wanted(session, ob.name, ob))

	def invoke(self, context, event):
		files = self.found(_ui().session())[2]
		if not files:
			self.report({"INFO"}, "There are no older Face-Off texture files for this head.")
			return {"CANCELLED"}
		return context.window_manager.invoke_confirm(
			self, event, title="Remove older textures?",
			message=f"{len(files)} files ({TF.size_text(files)}) from earlier textures of this head go to the recycle bin. The texture on the head stays.",
			confirm_text="Remove")

	def execute(self, context):
		ui = _ui()
		s = ui.session()
		folder, head, files = self.found(s)
		if not files:
			ui.refresh(context, "There are no older Face-Off texture files for this head.")
			return {"FINISHED"}
		r = TF.remove_older(folder, head, TF.wanted(s, head, E.head_object(s)))
		if r["left"]:
			print("Face-Off: could not send these to the recycle bin; remove them by hand:\n  " + "\n  ".join(r["left"]))
			ui.refresh(context, f"{len(r['moved'])} files went to the recycle bin. {len(r['left'])} could not be moved; "
			                    f"they are in {folder} (the list is in Blender's system console).")
		else:
			ui.refresh(context, f"{len(r['moved'])} older texture files went to the recycle bin.")
		return {"FINISHED"}


class FACEOFF_OT_texture_reset(_Op, bpy.types.Operator):
	"""Put back the default size, the default advanced settings or a preset"""
	bl_idname = "faceoff.texture_reset"
	bl_label = "Face-Off: texture settings"
	bl_options = {"REGISTER", "UNDO"}
	what: bpy.props.EnumProperty(items=[("size", "Size", ""), ("advanced", "Advanced", ""), ("classic", "Classic", ""),
	                                    ("clean", "Clean", "")])
	WHAT = {"size": "Put the texture size from the preferences back",
	        "advanced": "Put the options of the lower half back to their defaults; the size, the UV layout and the clean-up stay",
	        "clean": "The clean texture: hair and background left out, the photos' lighting removed, colours matched, gaps filled. The next texture is made this way",
	        "classic": "The plain projection of the photos, evened and blended into the old texture, as before the clean texture. The next texture is made this way"}

	@classmethod
	def description(cls, context, props):
		return cls.WHAT.get(props.what, cls.__doc__)

	def execute(self, context):
		sc = context.scene
		cur = _from_props(sc, _ui().session().get("texture_settings"))
		if self.what == "size":
			cur.update(width=TS.clamp_size(default_size()), height=TS.clamp_size(default_size()))
		elif self.what == "advanced":       # the options of the lower half; the size, the layout and the clean-up stay
			cur.update({k: v for k, v in TS.FACEBUILDER.items() if k not in ("width", "height", "uv_layout", "quality")})
		elif self.what == "clean":
			cur.update({k: v for k, v in TS.CLEAN.items() if k not in ("width", "height", "uv_layout")})
		else:
			cur.update(TS.CLASSIC)
		_ui().session()["texture_settings"] = cur
		_ui().refresh(context)
		return {"FINISHED"}


def active_preset(s):
	"""Which preset the head's texture settings are now: "clean", "classic" or "" (something of the user's own).
	The size and the UV layout are not part of a preset's look."""
	if not s:
		return "clean"
	ts = TS.shown(s)
	for name, ref in (("clean", TS.CLEAN), ("classic", TS.CLASSIC)):
		if all(ts.get(k) == v for k, v in ref.items() if k not in ("width", "height", "uv_layout")):
			return name
	return ""


def draw_presets(layout, s):
	"""The two texture presets as a row of buttons, the one in use pressed in. Drawn in the main panel's Texture
	step (ui.py), where they are seen without opening anything; the settings themselves are in Texture settings."""
	now = active_preset(s)
	row = layout.row(align=True)
	row.operator("faceoff.texture_reset", text="Clean preset", depress=now == "clean").what = "clean"
	row.operator("faceoff.texture_reset", text="Classic preset", depress=now == "classic").what = "classic"


class FACEOFF_PT_texture(T.HelpHeader, bpy.types.Panel):
	help_section = "texture_settings"
	bl_label = "Texture settings"
	bl_idname = "FACEOFF_PT_texture"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	bl_options = {"DEFAULT_CLOSED"}

	@classmethod
	def poll(cls, context):
		return context.window_manager.faceoff_on

	def draw_header_preset(self, context):
		from . import ui_presets          # P11-02: the user's own texture presets (the texture size), as in the Model header
		ui_presets.draw_menu(self.layout, "texture", text="")

	def draw(self, context):
		lay = self.layout
		p = context.scene.faceoff_tex
		s = _ui().session()
		views = [v for v in (s["views"] if s else ()) if v.get("cam")]
		if views:
			used = sum(1 for v in views if E.in_texture(v))
			lay.label(text=f"Source photos: {used} of {len(views)}")
			row = lay.row(align=True)
			row.operator("faceoff.texture_photos", text="Select all").use = True
			row.operator("faceoff.texture_photos", text="Clear all").use = False
			if not used:
				T.note(lay, "Select at least one photo to make a texture.", icon="ERROR")
		row = lay.row(align=True)
		row.prop(p, "width")
		row.prop(p, "height")
		lay.prop(p, "uv_layout", text="UV layout")
		row = lay.row(align=True)
		for key, label, _ in TS.UV_UNAVAILABLE:
			row.operator("faceoff.layout_unavailable", text=label).which = key
		box = lay.box()
		box.prop(p, "clean")
		col = box.column(align=True)
		col.enabled = p.clean
		col.prop(p, "skin_only")
		col.prop(p, "delight", slider=True)
		sub = col.row()
		sub.enabled = p.clean and p.autofill
		sub.prop(p, "fill_mode")
		lay.prop(p, "angle_strictness", slider=True)
		lay.prop(p, "expand_pct")
		col = lay.column(align=True)
		for k in ("backface_culling", "equalize_brightness", "equalize_colour", "autofill", "blend_existing", "auto_apply"):
			col.prop(p, k)
		row = lay.row(align=True)
		row.operator("faceoff.texture_reset", text="Reset size").what = "size"
		row.operator("faceoff.texture_reset", text="Reset advanced").what = "advanced"
		# the Clean and Classic presets are in the main panel, under Make texture from photos (draw_presets): this
		# panel starts closed, and a preset nobody finds is no use
		row = lay.row(align=True)
		row.operator("faceoff.texture_show", text="Show texture").on = True
		row.operator("faceoff.texture_show", text="Show solid").on = False
		row = lay.row(align=True)
		row.operator("faceoff.texture_export", text="Export", icon="EXPORT")
		row.operator("faceoff.texture_clear", text="Clear", icon="X")
		lay.operator("faceoff.texture_remove_older", text="Remove older textures", icon="TRASH")
		if s and s.get("texture"):
			lay.label(text=os.path.basename(s["texture"]))


class FACEOFF_OT_layout_unavailable(bpy.types.Operator):
	"""Not available"""
	bl_idname = "faceoff.layout_unavailable"
	bl_label = "Not available"
	which: bpy.props.StringProperty()

	@classmethod
	def poll(cls, context):
		return False        # always greyed: it only carries the reason as its tooltip

	@classmethod
	def description(cls, context, properties):
		return next((why for key, _, why in TS.UV_UNAVAILABLE if key == properties.which), "Not available")

	def execute(self, context):
		return {"CANCELLED"}


CLASSES = (FaceOffTextureProps, FACEOFF_OT_texture_create, FACEOFF_OT_texture_photos, FACEOFF_OT_texture_show, FACEOFF_OT_texture_export,
           FACEOFF_OT_texture_clear, FACEOFF_OT_texture_remove_older, FACEOFF_OT_texture_reset, FACEOFF_OT_layout_unavailable, FACEOFF_PT_texture)
_HANDLERS = ("load_post", "undo_post", "redo_post")


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.Scene.faceoff_tex = bpy.props.PointerProperty(type=FaceOffTextureProps)
	for h in _HANDLERS:
		if sync_from_session not in getattr(bpy.app.handlers, h):
			getattr(bpy.app.handlers, h).append(sync_from_session)


def unregister():
	for h in _HANDLERS:
		if sync_from_session in getattr(bpy.app.handlers, h):
			getattr(bpy.app.handlers, h).remove(sync_from_session)
	del bpy.types.Scene.faceoff_tex
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
