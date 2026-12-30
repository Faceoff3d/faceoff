# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off automatic outline fitting in the panel (P2-01): the "Outline" box of the Better fit sub-panel.

	Outline strength     0 (off) to 3: how hard the head's outline in each photo pulls the head's own outline
	                     onto it. At 1 a photo's whole outline weighs a quarter of its face points
	Hair thickness       millimetres: the skull stays at least this far inside a hair outline
	Show outline         draws the photo's outline over the camera view: orange where it is skin, yellow where
	                     it is hair, and a short tick wherever an outline pin pulls

The two numbers are the session's own settings (outline_strength, hair_mm; session_format.py): the properties
read and write the session directly and store it at once, so Blender's undo brings a change back. A change is
used by the next full fit (the outline is paired afresh only then): the box says "Press Fit again".
"""
import bpy

from . import engine as E
from . import fit_outline as FO
from . import help_texts as H

AGAIN = "Outline changed. Press Fit again."


def _ui():
	from . import ui
	return ui


def _session():
	return _ui().session()


def _get(name, default):
	def get(self):
		s = _session()
		try:
			return float(((s or {}).get("settings") or {}).get(name, default))
		except (TypeError, ValueError):
			return default
	return get


def _set(name):
	def set_(self, value):
		s = _session()
		if not s:
			return
		if abs(float(s["settings"].get(name, 0.0) or 0.0) - float(value)) < 1e-9:
			return
		s["settings"][name] = float(value)
		if any(v.get("cam") for v in s.get("views", ())):
			s["needs_refit"] = True         # the head on screen was not fitted with this value
		E.save(s)                           # stored at once, so the undo step of this change holds it
	return set_


def _changed(self, context):
	s = _session()
	if s and any(v.get("cam") for v in s.get("views", ())):
		context.scene.faceoff_status = AGAIN


def _redraw(self, context):
	for area in (context.screen.areas if context.screen else ()):
		if area.type == "VIEW_3D":
			area.tag_redraw()


def draw(layout, context, session):
	"""The Outline box (ui_fit.py gives it a box of its own; the session is never None here)."""
	sc = context.scene
	layout.label(text="Outline", icon="MOD_OUTLINE")
	col = layout.column(align=True)
	col.prop(sc, "faceoff_outline_strength", slider=True)
	sub = col.column(align=True)
	sub.enabled = FO.strength(session) > 0
	sub.prop(sc, "faceoff_hair_mm")
	layout.prop(sc, "faceoff_show_outline")
	views = [v for v in session.get("views", ()) if isinstance(v.get("outline"), dict)]
	if FO.strength(session) <= 0:
		for line in H.wrap("Off: the fit uses the face points and your pins only.", 40):
			layout.label(text=line)
		return
	if session.get("needs_refit"):
		layout.label(text="Press Fit again to use it.", icon="INFO")
	missed = [v for v in views if v.get("cam") and v.get("outline_px") is not None]
	if missed:
		worst = max(missed, key=lambda v: v["outline_px"])
		layout.label(text=f"Outline miss: at most {worst['outline_px']:.0f} px ({worst['name']})")
	for v in views:
		note = v["outline"].get("note")
		if note:
			for i, line in enumerate(H.wrap(f"{v['name']}: {note}", 40)):
				layout.label(text=line, icon="ERROR" if i == 0 else "BLANK1")


def register():
	S = bpy.types.Scene
	S.faceoff_outline_strength = bpy.props.FloatProperty(
		name="Outline strength", min=0.0, max=3.0, default=0.0, precision=2, step=10,
		description="How hard the head's outline found in each photo (ears, cheeks, jaw, the profile of a turned head) pulls "
		            "the head's own outline onto it. 0 is off. Hand pins still win near them. Used by the next Fit again",
		get=_get("outline_strength", 0.0), set=_set("outline_strength"), update=_changed)
	S.faceoff_hair_mm = bpy.props.FloatProperty(
		name="Hair thickness (mm)", min=0.0, max=60.0, default=8.0, precision=0, step=100,
		description="The skull is kept at least this far inside the hair's outline and is never pulled out to it. "
		            "A hood or a hat switches this off for that photo by itself",
		get=_get("hair_mm", 8.0), set=_set("hair_mm"), update=_changed)
	S.faceoff_show_outline = bpy.props.BoolProperty(
		name="Show outline", default=False, update=_redraw,
		description="Draw the outline found in the photo over the camera view: orange on skin, yellow on hair, "
		            "with a short tick wherever the outline pulls the head")


def unregister():
	S = bpy.types.Scene
	for name in ("faceoff_outline_strength", "faceoff_hair_mm", "faceoff_show_outline"):
		if hasattr(S, name):
			delattr(S, name)
