# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The Hair panel (Phase 7, P7-04 and P7-05): pick, swap and remove scalp hair, beard, moustache and stubble, and
eyebrows by picture; Lift, Volume, colour.

Everything stored goes into session["hair"] through hair.py (the command line uses the same functions). What the
panel shows of the current style (Lift, Volume, colour, Root shade, Shine, Match hair) is a property mirrored from
the session on the scene, as in ui_eyes.py: an update writes the session and applies it, and Blender's own undo
brings the session and the scene back together. What only steers the list (category, who, search, filters) lives on
the window manager: it is not part of an undo step.
"""
import json
import os

import bpy
import bpy.utils.previews
import numpy as np

from . import engine as E
from . import guards as G
from . import hair as H
from . import hair_fit as HF
from . import hair_guides as HG
from . import hair_library as HL
from . import hair_lod as HLOD
from . import hair_make as HMK
from . import hair_material as HM
from . import ui_text as T

_syncing = [False]
_shown = [""]
_previews = {"coll": None}
_cache = {"sig": None, "list": []}
_gen = [0]                      # counts library refreshes: a new count forgets the cached list
_orig = [None]                  # which style the "Original" swatch picture was made for
NAME_ROOM = 24                  # a style's name is cut to this many characters (the side panel is narrow)
LENGTHS = (("any", "Any length", "Any length"), ("buzz", "Buzz", "Buzz cut and stubble"), ("short", "Short", "Short"),
           ("medium", "Medium", "Medium length"), ("long", "Long", "Long"))
TEXTURES = (("any", "Any texture", "Any texture"), ("straight", "Straight", "Straight hair"), ("wavy", "Wavy", "Wavy hair"),
            ("curly", "Curly", "Curly hair"), ("coily", "Coily", "Coily hair"))
FORMS = (("any", "Any form", "Any form"), ("bob", "Bob", "A bob"), ("braids", "Braids", "Braids"),
         ("cornrows", "Cornrows", "Cornrows"), ("dreads", "Dreads", "Dreadlocks"), ("bun", "Bun", "A bun"),
         ("ponytail", "Ponytail", "A ponytail"), ("afro", "Afro", "An afro"), ("fade", "Fade", "A fade"),
         ("updo", "Updo", "An updo"))


def _ui():
	from . import ui
	return ui


def _session():
	s = _ui().session()
	if s is None or bpy.data.objects.get(s["head"]) is None:
		return None
	return s


def _cut(text, room=NAME_ROOM):
	return text if len(text) <= room else text[:room - 3] + "..."


# ---------------------------------------------------------------- pictures
def _coll():
	if _previews["coll"] is None:
		_previews["coll"] = bpy.utils.previews.new()
	return _previews["coll"]


def _forget_pictures():
	if _previews["coll"] is not None:
		bpy.utils.previews.remove(_previews["coll"])
		_previews["coll"] = None
	_orig[0] = None


def thumb_icon(entry):
	"""The icon of a style's picture, loaded the first time it is wanted (never all of the library at once)."""
	pc = _coll()
	key = entry["id"]
	if key in pc:
		return pc[key].icon_id
	path = os.path.join(entry.get("_dir", ""), "thumb.png")
	if os.path.exists(path):
		try:
			return pc.load(key, path, "IMAGE").icon_id
		except (RuntimeError, OSError, KeyError) as e:
			E.log("hair picture not loaded:", e)
	return 0


def _flat_icon(key, pixels, size=32):
	pc = _coll()
	p = pc[key] if key in pc else pc.new(key)
	p.icon_size = (size, size)
	p.icon_pixels_float = pixels
	return p.icon_id


def swatch_icon(preset, entry=None):
	"""A small flat picture of a colour: one of the twelve, the style's own, or the custom colour."""
	if preset == HM.ORIGINAL:
		rgb = HM.entry_default(entry)
		key = "sw_original"
	elif preset == HM.CUSTOM:
		rgb = tuple(bpy.context.scene.faceoff_hair.custom)
		key = "sw_custom"
	else:
		rgb = HM.HAIR_COLOURS[preset][1]
		key = "sw_" + preset
	pc = _coll()
	if key in pc and key not in ("sw_original", "sw_custom"):
		return pc[key].icon_id
	if key == "sw_original":
		tag = entry["id"] if entry else ""
		if key in pc and _orig[0] == tag:
			return pc[key].icon_id
		_orig[0] = tag
	try:
		return _flat_icon(key, HM.swatch_pixels(rgb))
	except (RuntimeError, ValueError, TypeError) as e:       # no icon is not worth a broken panel
		E.log("swatch picture not made:", e)
		return 0


def none_icon():
	pc = _coll()
	if "none" in pc:
		return pc["none"].icon_id
	size = 32
	px = HM.swatch_pixels((0.30, 0.30, 0.30), size).reshape(size, size, 4)
	i = np.arange(size)
	line = np.abs(i[:, None] - i[None, :]) <= 1                 # a diagonal bar across the tile: nothing here
	px[line & (px[..., 3] > 0), :3] = (0.75, 0.2, 0.2)
	try:
		return _flat_icon("none", px.ravel(), size)
	except (RuntimeError, ValueError, TypeError):
		return 0


# ---------------------------------------------------------------- the list the panel shows
def filters(u):
	return {"gender": u.who, "length": u.length, "texture": u.texture, "form": u.form, "search": u.search.strip()}


def listing():
	"""The library entries for the chosen category under the chosen filters (cached until a filter changes)."""
	u = bpy.context.window_manager.faceoff_hair_ui
	sig = (u.category, u.who, u.search.strip().lower(), u.length, u.texture, u.form, _gen[0])
	if sig != _cache["sig"]:
		try:
			found = H.styles_for(u.category, filters(u))
		except (OSError, ValueError, KeyError) as e:
			E.log("hair library not read:", e)
			found = []
		_cache.update(sig=sig, list=found)
	return _cache["list"]


def _style_items(self, context):
	items = [("none", "None", "No style in this slot", none_icon(), 0)]
	for i, e in enumerate(listing()):
		tags = e.get("tags") or {}
		tip = ", ".join(x for x in (tags.get("length"), tags.get("texture"), tags.get("form") if tags.get("form") != "none" else "") if x)
		items.append((e["id"], _cut(e.get("name", e["id"])), (tip or "Style") + ". " + HL.licence_line(e), thumb_icon(e), i + 1))
	_style_items.keep = items            # Blender needs the strings of a dynamic list kept alive
	return items


# ---------------------------------------------------------------- updates
def _slot():
	return bpy.context.window_manager.faceoff_hair_ui.category


def _guard(context):
	"""Whether a property update may change the scene now (it may not in Edit mode, or while a job runs)."""
	if _ui().busy():
		return False
	msg = G.object_mode_message(context)
	if msg:
		context.scene.faceoff_status = msg
		return False
	return True


def _apply(what):
	"""A property update that writes one thing to the session and applies it."""
	def update(self, context):
		if _syncing[0]:
			return
		s = _session()
		if s is None or not _guard(context):
			return
		slot = _slot()
		p = context.scene.faceoff_hair
		rec = H.block(s).get(slot)
		try:
			if what == "style":
				if p.style == "none":
					H.remove_style(s, slot)
				elif not rec or rec["id"] != p.style:
					H.add_style(s, slot, p.style)
			elif not rec:
				return
			elif what == "adjust":
				H.adjust(s, slot, lift_mm=p.lift_mm, volume=p.volume)
			elif what == "custom":
				H.set_colour(s, slot, preset=HM.CUSTOM, rgb=list(p.custom))
			elif what == "root":
				H.set_colour(s, slot, root_shade=p.root_shade)
			elif what == "shine":
				H.set_colour(s, slot, shine=p.shine)
			elif what == "match":
				H.set_colour(s, slot, match_hair=bool(p.match_hair))
		except (H.HairError, RuntimeError, OSError, KeyError, ValueError) as e:
			context.scene.faceoff_status = str(e)
		E.save(s)
		sync_from_session()
		_ui().refresh(context, None)
	return update


class FaceOffHairProps(bpy.types.PropertyGroup):
	"""The hair style of the chosen category, as the Hair panel shows it"""
	style: bpy.props.EnumProperty(name="Style", items=_style_items, update=_apply("style"),
	                              description="Pick a style: it goes on the head at once. None takes the style off")
	lift_mm: bpy.props.FloatProperty(name="Lift", default=0.0, min=H.LIFT_RANGE[0], max=H.LIFT_RANGE[1], step=10, precision=1,
	                                 update=_apply("adjust"), description="Move the style away from the head (plus) or into it (minus), in millimetres")
	volume: bpy.props.FloatProperty(name="Volume", default=1.0, min=H.VOLUME_RANGE[0], max=H.VOLUME_RANGE[1], step=1, precision=2,
	                                update=_apply("adjust"), description="How full the style is: 1 as made, less lies flatter, more stands further off the head")
	custom: bpy.props.FloatVectorProperty(name="Custom", subtype="COLOR_GAMMA", size=3, min=0.0, max=1.0, default=(0.35, 0.2, 0.1),
	                                      update=_apply("custom"), description="Pick any hair colour")
	root_shade: bpy.props.FloatProperty(name="Root shade", default=HM.DEFAULT_ROOT, min=0.0, max=1.0, update=_apply("root"),
	                                    description="How much darker the hair is at the roots. 0 is no darker")
	shine: bpy.props.FloatProperty(name="Shine", default=HM.DEFAULT_SHINE, min=0.0, max=1.0, update=_apply("shine"),
	                               description="How glossy the hair is. 0 is matt")
	match_hair: bpy.props.BoolProperty(name="Match hair", default=True, update=_apply("match"),
	                                   description="Use the colour of the hair on the head. Off: this one has its own colour")


def _ui_changed(self, context):
	sync_from_session()


class FaceOffHairUI(bpy.types.PropertyGroup):
	"""What steers the list of styles (not part of the scene's undo steps)"""
	category: bpy.props.EnumProperty(
		name="Category", update=_ui_changed, description="Which kind of hair to look at",
		items=(("scalp", "Hair", "Hair on the head"), ("beard", "Beard", "Beards"),
		       ("moustache", "Moustache", "Moustaches and stubble"), ("brows", "Eyebrows", "Eyebrows")))
	who: bpy.props.EnumProperty(
		name="Who", update=_ui_changed, description="Show styles made for men, for women, or all",
		items=(("all", "All", "All styles"), ("men", "Men", "Styles for men"), ("women", "Women", "Styles for women")))
	search: bpy.props.StringProperty(name="Search", update=_ui_changed, description="Part of a style's name or a word that describes it")
	more: bpy.props.BoolProperty(name="More filters", default=False, description="Filter by length, texture and form")
	length: bpy.props.EnumProperty(name="Length", items=LENGTHS, update=_ui_changed, description="Only styles of this length")
	texture: bpy.props.EnumProperty(name="Texture", items=TEXTURES, update=_ui_changed, description="Only hair with this texture")
	form: bpy.props.EnumProperty(name="Form", items=FORMS, update=_ui_changed, description="Only this kind of style")


@bpy.app.handlers.persistent
def sync_from_session(*_):
	"""Bring the panel's values in line with the session (after a load, an undo, a change of category, or a change
	made elsewhere, such as the command line)."""
	try:
		s = _session()
		p = bpy.context.scene.faceoff_hair
		u = bpy.context.window_manager.faceoff_hair_ui
	except (AttributeError, RuntimeError, TypeError, KeyError):
		return
	if s is None:
		return
	_syncing[0] = True
	try:
		rec = H.block(s).get(u.category)
		if rec:
			c = rec["colour"]
			p.lift_mm, p.volume = rec["lift_mm"], rec["volume"]
			p.root_shade, p.shine, p.match_hair = c["root_shade"], c["shine"], bool(c["match_hair"])
			if c.get("rgb"):
				p.custom = c["rgb"][:3]
		else:
			p.lift_mm, p.volume = 0.0, 1.0
			p.match_hair = u.category != "scalp"
		try:
			p.style = rec["id"] if rec else "none"
		except TypeError:           # the style is filtered out of the list: the grid shows no tile for it
			p.style = "none" if not rec else p.style
	except (KeyError, TypeError, ValueError) as e:
		E.log("hair panel not in step:", e)
	finally:
		_syncing[0] = False


def _sync_soon():
	sync_from_session()
	return None


@bpy.app.handlers.persistent
def _forget_fit(*_):
	"""Blender replaced its meshes (a file was opened, or an undo or redo ran): what hair_fit remembers of the old head
	(its surface and bindings) belongs to meshes that are gone."""
	try:
		HF.forget()
	except Exception as e:      # a handler must never raise
		E.log("hair fit memory not cleared:", e)


@bpy.app.handlers.persistent
def _after_load(*_):
	"""A file was opened: bring back any hair the file lost (a session handed to a bare head), then catch up."""
	_forget_fit()
	try:
		s = _session()
		if s is not None and H.block(s):
			H.restore(s)
	except Exception as e:      # a handler must never raise: Blender would print it on every load
		E.log("hair not restored:", e)
	sync_from_session()


# ---------------------------------------------------------------- operators
class _Op:
	@classmethod
	def poll(cls, context):
		return not _ui().busy() and _session() is not None and G.poll_object_mode(cls, context)

	def done(self, context, status):
		sync_from_session()
		_ui().refresh(context, status)
		return {"FINISHED"}


class FACEOFF_OT_hair_step(_Op, bpy.types.Operator):
	"""Put the next or the previous style of the list on the head"""
	bl_idname = "faceoff.hair_step"
	bl_label = "Face-Off: step hair"
	bl_options = {"REGISTER", "UNDO"}
	delta: bpy.props.IntProperty(default=1, options={"HIDDEN"})

	@classmethod
	def description(cls, context, properties):
		return "Put the previous style of the list on the head" if properties.delta < 0 else "Put the next style of the list on the head"

	def execute(self, context):
		s = _session()
		u = context.window_manager.faceoff_hair_ui
		try:
			sid = H.step(s, u.category, self.delta, filters(u))
		except (H.HairError, RuntimeError, OSError, KeyError, ValueError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		if sid is None:
			self.report({"ERROR"}, "No styles match these filters.")
			return {"CANCELLED"}
		return self.done(context, H.status_line(s))


class FACEOFF_OT_hair_remove(_Op, bpy.types.Operator):
	"""Take the style off the head. Taking off eyebrow hair shows the head's own eyebrows again"""
	bl_idname = "faceoff.hair_remove"
	bl_label = "Face-Off: remove hair"
	bl_options = {"REGISTER", "UNDO"}

	def execute(self, context):
		s = _session()
		slot = context.window_manager.faceoff_hair_ui.category
		if not H.remove_style(s, slot):
			self.report({"ERROR"}, "There is no style in this slot.")
			return {"CANCELLED"}
		return self.done(context, H.status_line(s))


class FACEOFF_OT_hair_quality(_Op, bpy.types.Operator):
	"""Show this style at a game quality (PS2, Game or High) and level of detail, or make the three levels as export copies"""
	bl_idname = "faceoff.hair_quality"
	bl_label = "Face-Off: hair quality"
	bl_options = {"REGISTER", "UNDO"}
	quality: bpy.props.StringProperty(default="", options={"HIDDEN"})
	lod: bpy.props.IntProperty(default=-1, options={"HIDDEN"})
	copies: bpy.props.BoolProperty(default=False, options={"HIDDEN"})

	@classmethod
	def description(cls, context, properties):
		if properties.copies:
			return "Make the three levels of detail of this style as hidden copies for the game export (LOD0, LOD1, LOD2)"
		if properties.lod >= 0:
			return f"Show level of detail {properties.lod}: 0 is closest, 2 is a plain shell for far away"
		return {"ps2": "PS2 quality: about 800 triangles and a 512 px picture for the front level",
		        "game": "Game quality: about 3,000 triangles and a 1024 px picture for the front level",
		        "high": "High quality: the style as it is in the library"}.get(properties.quality, "Hair quality")

	def execute(self, context):
		s = _session()
		slot = context.window_manager.faceoff_hair_ui.category
		try:
			if self.copies:
				n = H.make_lods(s, slot)
				return self.done(context, f"Made {len(n)} level copies of the {H.LABELS[slot].lower()}: " + ", ".join(n))
			H.set_quality(s, slot, quality=self.quality or None, lod=None if self.lod < 0 else self.lod)
		except (H.HairError, RuntimeError, OSError, KeyError, ValueError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return self.done(context, H.quality_line(s, slot))


class FACEOFF_OT_hair_colour(_Op, bpy.types.Operator):
	"""Give the style this hair colour"""
	bl_idname = "faceoff.hair_colour"
	bl_label = "Face-Off: hair colour"
	bl_options = {"REGISTER", "UNDO"}
	preset: bpy.props.StringProperty(default="brown", options={"HIDDEN"})

	@classmethod
	def description(cls, context, properties):
		if properties.preset == HM.CUSTOM:
			return "Use the custom colour picked beside this button"
		if properties.preset == HM.ORIGINAL:
			return "Hair colour: the style's own colour, as in its picture"
		return "Hair colour: " + HM.HAIR_COLOURS.get(properties.preset, (properties.preset,))[0]

	def execute(self, context):
		s = _session()
		slot = context.window_manager.faceoff_hair_ui.category
		try:
			if self.preset == HM.CUSTOM:
				H.set_colour(s, slot, preset=HM.CUSTOM, rgb=list(context.scene.faceoff_hair.custom))
			else:
				H.set_colour(s, slot, preset=self.preset)
		except (H.HairError, RuntimeError, KeyError, ValueError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return self.done(context, H.status_line(s))


class FACEOFF_OT_hair_filters_clear(bpy.types.Operator):
	"""Show every style of this category again"""
	bl_idname = "faceoff.hair_filters_clear"
	bl_label = "Face-Off: clear hair filters"
	bl_options = {"INTERNAL"}

	def execute(self, context):
		u = context.window_manager.faceoff_hair_ui
		u.who, u.search, u.length, u.texture, u.form = "all", "", "any", "any", "any"
		return {"FINISHED"}


class FACEOFF_OT_hair_refresh(bpy.types.Operator):
	"""Read the hair library again: the styles that come with Face-Off and any in your own folder"""
	bl_idname = "faceoff.hair_refresh"
	bl_label = "Face-Off: refresh hair library"
	bl_options = {"REGISTER"}

	def execute(self, context):
		try:
			n = len(HL.entries(refresh=True))
		except (OSError, ValueError) as e:
			self.report({"ERROR"}, f"The library could not be read: {e}")
			return {"CANCELLED"}
		_gen[0] += 1
		_forget_pictures()
		context.scene.faceoff_status = f"The hair library has {n} styles."
		for area in (context.screen.areas if context.screen else ()):
			area.tag_redraw()
		return {"FINISHED"}


def _made_before(made_id):
	"""The id to write over, when this run is the redo panel running "Make a style" or "Use my guides" again with a
	changed value (Blender undoes the step and runs the operator with the same properties, but the style's files stay,
	so a new id each time would leave a copy per change). None for a new click. What is remembered of the old files is
	forgotten."""
	if not (made_id.startswith("user_") and os.path.isfile(os.path.join(HL.user_dir(), made_id, "hair.json"))):
		return None
	HF.forget()
	HLOD.forget()
	return made_id


class FACEOFF_OT_hair_make(_Op, bpy.types.Operator):
	"""Make a hair style of your own by rule (buzz cut, fade, or grown hair: cards combed by a rule), keep it in your hair folder and put it on the head"""
	bl_idname = "faceoff.hair_make"
	bl_label = "Face-Off: make hair style"
	bl_options = {"REGISTER", "UNDO"}
	kind: bpy.props.EnumProperty(name="Kind", items=[(k, v[0], "") for k, v in HMK.KINDS.items()], default="buzz")
	name: bpy.props.StringProperty(name="Name", default="My style")
	length_mm: bpy.props.FloatProperty(name="Length (mm)", description="Hair length on top, or the beard's length", default=3.0, min=0.3, max=12.0)
	side_mm: bpy.props.FloatProperty(name="Sides (mm)", description="Fade: the length at the sides and back", default=1.5, min=0.0, max=8.0)
	fade: bpy.props.FloatProperty(name="Fade", description="Fade: low (0) to high (1). Beard: how far the beard reaches up the cheek and down the neck", default=0.6, min=0.0, max=1.0)
	hairline_raise: bpy.props.FloatProperty(name="Hairline up", description="Raise the hairline, as a share of the face height", default=0.0, min=0.0, max=0.12)
	recession: bpy.props.FloatProperty(name="Receding temples", default=0.0, min=0.0, max=1.0)
	density: bpy.props.FloatProperty(name="Density", default=1.0, min=0.1, max=1.0)
	shape: bpy.props.EnumProperty(name="Shape", items=[("chevron", "Chevron", ""), ("horseshoe", "Horseshoe", ""), ("pencil", "Pencil", "")], default="chevron")
	colour: bpy.props.FloatVectorProperty(name="Colour", subtype="COLOR", size=3, min=0.0, max=1.0, default=(0.075, 0.062, 0.058))
	seed: bpy.props.IntProperty(name="Seed", description="Another number gives another speckle", default=1, min=0, max=99999)
	grow_mm: bpy.props.FloatProperty(name="Length (mm)", description="Grown hair: length on top", default=40.0, min=8.0, max=80.0)
	grow_side_mm: bpy.props.FloatProperty(name="Sides (mm)", description="Grown hair: length at the sides and back", default=10.0, min=0.0, max=30.0)
	grow_fade: bpy.props.FloatProperty(name="Fade", description="Grown hair: 0 no fade, up to 1 a high fade under the cards", default=0.0, min=0.0, max=1.0)
	direction: bpy.props.EnumProperty(name="Direction", items=[(k, v, "") for k, v in HMK.DIRECTIONS.items()], default="side")
	part: bpy.props.FloatProperty(name="Part", description="Side part: where the part is, from the right (-1) to the left (1)", default=0.5, min=-1.0, max=1.0)
	curl: bpy.props.FloatProperty(name="Curl", description="0 straight, up to 1 tight coils", default=0.0, min=0.0, max=1.0)
	clump: bpy.props.FloatProperty(name="Clump", description="How wide each card (lock) is", default=0.5, min=0.0, max=1.0)
	volume: bpy.props.FloatProperty(name="Volume", description="How far the hair stands off the head", default=0.4, min=0.0, max=1.0)
	made_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})      # the style this run made (see _made_before)

	def invoke(self, context, event):
		return context.window_manager.invoke_props_dialog(self, width=320)

	def draw(self, context):
		c = self.layout.column(align=True)
		c.prop(self, "kind")
		c.prop(self, "name")
		k = self.kind
		if k == "grow":
			for name in ("grow_mm", "grow_side_mm"):
				c.prop(self, name)
			c.prop(self, "grow_fade", slider=True)
			c.prop(self, "direction")
			if self.direction == "side":
				c.prop(self, "part", slider=True)
			for name in ("curl", "clump", "volume", "hairline_raise", "recession", "density"):
				c.prop(self, name, slider=True)
			c.prop(self, "colour")
			c.prop(self, "seed")
			return
		c.prop(self, "length_mm")
		if k == "fade":
			c.prop(self, "side_mm")
		if k in ("fade", "beard"):
			c.prop(self, "fade", slider=True)
		if k in ("buzz", "fade"):
			c.prop(self, "hairline_raise", slider=True)
			c.prop(self, "recession", slider=True)
		if k == "moustache":
			c.prop(self, "shape")
		c.prop(self, "density", slider=True)
		c.prop(self, "colour")
		c.prop(self, "seed")

	def execute(self, context):
		s = _session()
		spec = {"kind": self.kind, "length_mm": self.length_mm, "side_mm": self.side_mm, "fade": self.fade,
		        "hairline_raise": self.hairline_raise, "recession": self.recession, "density": self.density,
		        "shape": self.shape, "colour": list(self.colour), "seed": self.seed}
		if self.kind == "grow":
			spec.update(length_mm=self.grow_mm, side_mm=self.grow_side_mm, fade=self.grow_fade, direction=self.direction,
			            part=self.part, curl=self.curl, clump=self.clump, volume=self.volume)
		try:
			sid = HMK.make(spec, self.name.strip() or HMK.KINDS[self.kind][0], style_id=_made_before(self.made_id))
			self.made_id = sid
			slot = HMK.KINDS[self.kind][1]
			context.window_manager.faceoff_hair_ui.category = slot
			H.add_style(s, slot, sid)
		except (H.HairError, RuntimeError, OSError, KeyError, ValueError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		_gen[0] += 1
		_forget_pictures()
		return self.done(context, H.status_line(s))


class FACEOFF_OT_hair_guides(_Op, bpy.types.Operator):
	"""Make a hair style along the curves you sculpted on the head, keep it in your hair folder and put it on the head"""
	bl_idname = "faceoff.hair_guides"
	bl_label = "Face-Off: hair from my guides"
	bl_options = {"REGISTER", "UNDO"}
	guides: bpy.props.StringProperty(name="Guides", description="The curve object with your guides (empty: the active or only one)", options={"SKIP_SAVE"})
	name: bpy.props.StringProperty(name="Name", default="My guides")
	clump: bpy.props.FloatProperty(name="Clump", description="How wide each card (lock) is", default=0.5, min=0.0, max=1.0)
	density: bpy.props.FloatProperty(name="Density", description="How thick the layer under the cards is", default=1.0, min=0.1, max=1.0)
	fill: bpy.props.BoolProperty(name="Fill between the guides", default=True,
	                             description="Add locks between your guides, shaped like the ones beside them. Off: only your own strands")
	spread_mm: bpy.props.FloatProperty(name="Reach (mm)", description="How far from a guide the scalp is filled (0: from how far apart your guides are)",
	                                   default=0.0, min=0.0, max=60.0)
	colour: bpy.props.FloatVectorProperty(name="Colour", subtype="COLOR", size=3, min=0.0, max=1.0, default=(0.075, 0.062, 0.058))
	seed: bpy.props.IntProperty(name="Seed", description="Another number gives another speckle", default=1, min=0, max=99999)
	made_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})      # the style this run made (see _made_before)

	def invoke(self, context, event):
		try:
			self.guides = HG.find(_session(), self.guides or None).name
		except H.HairError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return context.window_manager.invoke_props_dialog(self, width=320)

	def draw(self, context):
		c = self.layout.column(align=True)
		c.prop_search(self, "guides", context.scene, "objects")
		c.prop(self, "name")
		c.prop(self, "fill")
		if self.fill:
			c.prop(self, "spread_mm")
		c.prop(self, "clump", slider=True)
		c.prop(self, "density", slider=True)
		c.prop(self, "colour")
		c.prop(self, "seed")

	def execute(self, context):
		s = _session()
		spec = {"clump": self.clump, "density": self.density, "fill": self.fill, "spread_mm": self.spread_mm or None,
		        "colour": list(self.colour), "seed": self.seed}
		try:
			ob = HG.find(s, self.guides or None)
			sid, read = HG.make_from_object(s, ob, self.name.strip() or "My guides", spec,
			                                style_id=_made_before(self.made_id))
			self.made_id = sid
			context.window_manager.faceoff_hair_ui.category = "scalp"
			H.add_style(s, "scalp", sid)
			HG.hide(ob)
		except (H.HairError, RuntimeError, OSError, KeyError, ValueError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		_gen[0] += 1
		_forget_pictures()
		left = f", {read['left_out']} left out (not on the head, or too short)" if read["left_out"] else ""
		return self.done(context, f"Made hair from {read['guides']} guides of {read['object']}{left}. The guides are hidden.")


# ---------------------------------------------------------------- panel
SWATCH_COLUMNS = 6


class FACEOFF_PT_hair(T.HelpHeader, bpy.types.Panel):
	help_section = "hair"
	bl_label = "Hair"
	bl_idname = "FACEOFF_PT_hair"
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
		p = context.scene.faceoff_hair
		u = context.window_manager.faceoff_hair_ui
		sig = json.dumps([s.get("id"), s.get("hair"), u.category])
		if sig != _shown[0] and not _syncing[0]:        # the session changed elsewhere (a load, the command line): catch up
			_shown[0] = sig                             # (a draw may not write properties; a timer may)
			bpy.app.timers.register(_sync_soon, first_interval=0.0)
		# what to look at
		grid = lay.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
		for key, label in (("scalp", "Hair"), ("beard", "Beard"), ("moustache", "Moustache"), ("brows", "Eyebrows")):
			grid.prop_enum(u, "category", key, text=label)
		lay.prop(u, "who", expand=True)
		lay.prop(u, "search", text="", icon="VIEWZOOM")
		lay.prop(u, "more", icon="TRIA_DOWN" if u.more else "TRIA_RIGHT", emboss=False)
		if u.more:
			col = lay.column(align=True)
			col.prop(u, "length", text="")
			col.prop(u, "texture", text="")
			col.prop(u, "form", text="")
		entries = listing()
		slot = u.category
		if not entries:
			lay.label(text="No styles match these filters.")
			lay.operator("faceoff.hair_filters_clear", text="Clear filters")
		else:
			row = lay.row(align=True)
			row.label(text=f"{len(entries)} style" + ("" if len(entries) == 1 else "s"))
			lay.template_icon_view(p, "style", show_labels=True, scale=6.0, scale_popup=5.5)
			row = lay.row(align=True)
			row.operator("faceoff.hair_step", text="<").delta = -1
			row.operator("faceoff.hair_step", text=">").delta = 1
		# the style on the head
		rec = H.block(s).get(slot)
		box = lay.box()
		box.label(text="Current: " + H.LABELS[slot])
		if not rec:
			box.label(text="None")
			_draw_tools(lay)
			return
		entry = HL.get(rec["id"])
		row = box.row(align=True)
		if entry is not None:
			row.template_icon(icon_value=thumb_icon(entry), scale=5.0)
		col = row.column(align=True)
		col.label(text=_cut(entry.get("name", rec["id"]) if entry else rec["id"]))
		col.operator("faceoff.hair_remove", text="Remove", icon="X")
		if entry is not None:
			T.note(box, HL.licence_line(entry), context=context)
		else:
			T.note(box, "This style is not in the library any more.", icon="ERROR", context=context)
		if entry is not None:
			q = rec.get("quality", "high")
			row = box.row(align=True)
			row.label(text="Quality")
			for key in HLOD.PRESETS:
				row.operator("faceoff.hair_quality", text=HLOD.LABELS[key], depress=(q == key)).quality = key
			row = box.row(align=True)
			row.label(text="Level")
			for lv in range(3):
				r2 = row.operator("faceoff.hair_quality", text=str(lv), depress=(rec.get("lod", 0) == lv))
				r2.lod = lv
			T.note(box, H.quality_line(s, slot), context=context)
			box.operator("faceoff.hair_quality", text="Make level copies for export", icon="DUPLICATE").copies = True
		col = box.column(align=True)
		col.prop(p, "lift_mm", slider=True)
		col.prop(p, "volume", slider=True)
		# colour
		c = rec["colour"]
		box.label(text="Colour")
		matching = slot != "scalp" and bool(c.get("match_hair"))
		if slot != "scalp":
			box.prop(p, "match_hair")
		cols = box.column()
		cols.enabled = not matching
		g = cols.grid_flow(row_major=True, columns=SWATCH_COLUMNS, even_columns=True, align=True)
		g.scale_y = 1.5
		for key in HM.HAIR_COLOURS:
			g.operator("faceoff.hair_colour", text="", icon_value=swatch_icon(key, entry), depress=(c["preset"] == key and not matching)).preset = key
		row = cols.row(align=True)
		row.operator("faceoff.hair_colour", text="Custom", icon_value=swatch_icon(HM.CUSTOM), depress=(c["preset"] == HM.CUSTOM and not matching)).preset = HM.CUSTOM
		row.prop(p, "custom", text="")
		col = box.column(align=True)
		col.prop(p, "root_shade", slider=True)
		col.prop(p, "shine", slider=True)
		_draw_tools(lay)


def _draw_tools(lay):
	lay.operator("faceoff.hair_make", text="Make a style...", icon="ADD")
	lay.operator("faceoff.hair_guides", text="Use my guides", icon="OUTLINER_OB_CURVES")
	lay.operator("faceoff.hair_refresh", text="Refresh library", icon="FILE_REFRESH")


CLASSES = (FaceOffHairProps, FaceOffHairUI, FACEOFF_OT_hair_step, FACEOFF_OT_hair_remove, FACEOFF_OT_hair_quality, FACEOFF_OT_hair_colour,
           FACEOFF_OT_hair_filters_clear, FACEOFF_OT_hair_refresh, FACEOFF_OT_hair_make, FACEOFF_OT_hair_guides, FACEOFF_PT_hair)
_HANDLERS = ("undo_post", "redo_post")


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.Scene.faceoff_hair = bpy.props.PointerProperty(type=FaceOffHairProps)
	bpy.types.WindowManager.faceoff_hair_ui = bpy.props.PointerProperty(type=FaceOffHairUI)
	for h in _HANDLERS:
		if _forget_fit not in getattr(bpy.app.handlers, h):
			getattr(bpy.app.handlers, h).append(_forget_fit)        # before the sync: the hair is refitted from fresh data
		if sync_from_session not in getattr(bpy.app.handlers, h):
			getattr(bpy.app.handlers, h).append(sync_from_session)
	if _after_load not in bpy.app.handlers.load_post:
		bpy.app.handlers.load_post.append(_after_load)


def unregister():
	for h in _HANDLERS:
		if sync_from_session in getattr(bpy.app.handlers, h):
			getattr(bpy.app.handlers, h).remove(sync_from_session)
		if _forget_fit in getattr(bpy.app.handlers, h):
			getattr(bpy.app.handlers, h).remove(_forget_fit)
	if _after_load in bpy.app.handlers.load_post:
		bpy.app.handlers.load_post.remove(_after_load)
	del bpy.types.WindowManager.faceoff_hair_ui
	del bpy.types.Scene.faceoff_hair
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
	_forget_pictures()
	_cache["sig"] = None
