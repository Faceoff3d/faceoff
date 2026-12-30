# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Better fit, confidence (P2-03a) and hints (P2-03b): the box in the Better fit sub-panel. One switch, Confidence, colours the net by
how firmly the photos hold each part of the head (green held, amber held weakly, red held only by stiffness), and a
legend says what the colours mean. The numbers come from fit_confidence.py (a full fit stores them in the session);
appearance.py asks net_colours() for the colour of each vertex when it draws the net.

Below it, "Pin here next" (P2-03b): up to three hints, each a button that opens its photo in pin mode (the same hints are
drawn as dashed circles over the photo, see fit_hints.draw), and a confidence bar for each photo. ui_fit.py finds this module by its name and calls draw(), register() and unregister(). The help "?" is the one of
the Better fit sub-panel (help section "better_fit").
"""
import bpy
import numpy as np

from . import confidence as CF
from . import engine as E
from . import hints as HI
from . import ui_text as T

_state = {"key": None, "colours": None}


SCHEME_ITEMS = [(k, label, "") for k, (label, _) in CF.SCHEMES.items()]
# the legend: the word and Blender's colour icon for each level (red, amber, green), per scheme
LEGEND = {"traffic": (("Red", "SEQUENCE_COLOR_01"), ("Amber", "SEQUENCE_COLOR_03"), ("Green", "SEQUENCE_COLOR_04")),
          "blue_orange": (("Orange", "SEQUENCE_COLOR_02"), ("Grey", "SEQUENCE_COLOR_09"), ("Blue", "SEQUENCE_COLOR_05"))}


def on(context=None):
	"""Whether the net is coloured by confidence (the switch is on the scene)."""
	try:
		return bool((context or bpy.context).scene.faceoff_confidence)
	except AttributeError:
		return False


def scheme(context=None):
	try:
		return (context or bpy.context).scene.faceoff_confidence_scheme
	except AttributeError:
		return CF.DEFAULT_SCHEME


def net_colours(context, session):
	"""(number of mesh vertices, 4) colours for the net, or None when the switch is off or the fit has not been
	measured (or was made with another control layout). Alpha 0 on what is not the head (the body). The same array
	comes back until the confidence, the head or the colour scheme changes, so the drawing is built once."""
	if not on(context) or not session or not session.get("bind"):
		return None
	b = E.basis(session)
	conf = CF.usable(session, b)
	if b is None or conf is None:
		return None
	sch = scheme(context)
	key = (conf["control"], id(b), sch)
	kept = _state["key"]
	if kept is not None and kept[0] is key[0] and kept[1:] == key[1:]:
		return _state["colours"]
	out = np.zeros((len(b.verts), 4), np.float32)
	out[b.region] = CF.colours(CF.vertex_confidence(b, conf["control"]), sch)
	_state["key"], _state["colours"] = key, out
	return out


def forget():
	_state["key"] = _state["colours"] = None


def _swatch(layout, icon, text):
	row = layout.row()
	row.label(text=text, icon=icon)


def draw(layout, context, session):
	"""The box: the switch, what it needs, and the legend."""
	T.head_row(layout, "Confidence", "SEQUENCE_COLOR_04", "better_fit")
	layout.prop(context.scene, "faceoff_confidence", text="Colour the net by confidence")
	conf = CF.usable(session, E.basis(session) if session.get("bind") else None)
	if conf is None:
		T.note(layout, "Not measured yet. Fit the photos (Fit again) and it is.", "INFO", context)
	elif not on(context):
		T.note(layout, "Shows where the photos hold the head firmly and where they do not.", "NONE", context)
	if on(context):
		layout.prop(context.scene, "faceoff_confidence_scheme", text="")
		words = LEGEND.get(scheme(context), LEGEND[CF.DEFAULT_SCHEME])
		col = layout.column(align=True)
		for lvl in (CF.GREEN, CF.AMBER, CF.RED):
			word, icon = words[lvl]
			T.note(col, f"{word}: {CF.EXPLAIN[lvl]}", icon, context, depth=2)
		T.note(layout, "A part held by symmetry shows as held: pinning one side raises the other.", "NONE", context, depth=2)
	_hint_rows(layout.box(), context, session)


def _ui():
	from . import ui
	return ui


def open_hint(context, index):
	"""Show the photo of hint `index` (0 based) and switch pin mode on there. Returns the hint, or None when there is
	no such hint or its photo is gone."""
	from . import pin_tool
	UI = _ui()
	s = UI.session()
	hints = (s or {}).get("hints") or []
	if not 0 <= index < len(hints):
		return None
	h = hints[index]
	view = next((v for v in s["views"] if v["name"] == h["photo"]), None)
	if view is None or not view.get("cam"):
		return None
	UI.look_through(context, view["name"])
	if pin_tool.state()["pin_mode"]:
		pin_tool.enter(context, view)                 # pin mode is running: carry it over to this photo
	else:
		bpy.ops.faceoff.pins("INVOKE_DEFAULT")
	context.scene.faceoff_status = f"{HI.miss_label(h)}. Click the head at the ring, drag to the photo."
	return h


class FACEOFF_OT_open_hint(bpy.types.Operator):
	"""Open the photo where this pin would help most, in pin mode. The circle shows where to drag the pin to"""
	bl_idname = "faceoff.open_hint"
	bl_label = "Face-Off: open hint"
	index: bpy.props.IntProperty(default=0)

	@classmethod
	def poll(cls, context):
		return not _ui().busy()

	def execute(self, context):
		if open_hint(context, self.index) is None:
			self.report({"INFO"}, "That hint is out of date. Fit again for new ones.")
			return {"CANCELLED"}
		return {"FINISHED"}


CLASSES = (FACEOFF_OT_open_hint,)


def _hint_rows(layout, context, session):
	"""The hints of the last fit and each photo's bar."""
	layout.label(text="Pin here next", icon="PINNED")
	layout.prop(context.scene, "faceoff_hints", text="Show hints on the photo")
	hints = session.get("hints") or []
	if not CF.usable(session, E.basis(session) if session.get("bind") else None):
		T.note(layout, "Not worked out yet. Fit the photos (Fit again) and it is.", "INFO", context)
		return
	if not hints:
		T.note(layout, "Nothing to add: every part is held, or misses little.", "CHECKMARK", context)
	col = layout.column(align=True)
	for i, h in enumerate(hints):
		col.operator("faceoff.open_hint", text=f"{i + 1}  {HI.miss_label(h)}  ({h['photo']})", icon="PINNED").index = i
	bars = [(v["name"], v["conf_bar"]) for v in session["views"] if v.get("conf_bar") is not None and v.get("cam")]
	if bars:
		T.note(layout, "How firmly the photos hold what each photo shows:", "NONE", context)
		col = layout.column(align=True)
		for name, c in bars:
			if hasattr(col, "progress"):
				col.progress(factor=HI.bar_fraction(c), type="BAR", text=f"{name}: held {HI.level_word(c)}")
			else:
				col.label(text=f"{name}: held {HI.level_word(c)}")


def _redraw(self, context):
	forget()
	for win in context.window_manager.windows:
		for area in win.screen.areas:
			area.tag_redraw()


def register():
	bpy.types.Scene.faceoff_confidence = bpy.props.BoolProperty(
		name="Confidence", default=False, update=_redraw,
		description="Colour the net by how firmly the photos hold each part: green held, amber held weakly, red held "
		            "only by stiffness. It follows the last full fit")
	bpy.types.Scene.faceoff_confidence_scheme = bpy.props.EnumProperty(
		name="Colours", items=SCHEME_ITEMS, default=CF.DEFAULT_SCHEME, update=_redraw,
		description="Green, amber and red, or blue to orange when green and red are hard to tell apart")
	bpy.types.Scene.faceoff_hints = bpy.props.BoolProperty(
		name="Show hints", default=True, update=_redraw,
		description="Draw a dashed circle on the photo where the next pin would help most (the list stays below)")


def unregister():
	forget()
	for name in ("faceoff_confidence", "faceoff_confidence_scheme", "faceoff_hints"):
		if hasattr(bpy.types.Scene, name):
			delattr(bpy.types.Scene, name)
