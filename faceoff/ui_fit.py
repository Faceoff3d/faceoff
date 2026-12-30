# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off better fit in the panel (Phase 2): the one sub-panel "Better fit".

The six numbered steps stay as they are. Everything the phase adds to the panel goes into this sub-panel, one
box per part, in this order:

    ui_outline       Outline strength, Hair thickness, Show outline            (P2-01)
    ui_regions       the nine region sliders, Paint stiffness, Show stiffness  (P2-04)
    ui_start         the starting-shape sliders, Guess from photos             (P2-05)
    ui_confidence    Show confidence, the hints                                (P2-03)
    ui_single        the note and Depth from photo, only with one photo or near-frontal ones (P2-06; its
                     shown() says when)

and, below the boxes, whatever a feature module draws itself (fit_extras.panel: the one-photo note and its
Depth from photo slider, P2-06).

A part is a module of that name in this package. It is found when it is there; nobody edits this file to add
one. What a part offers (plan/phase_02_better_fit/RESEARCH.md, section 2.4, I-4):

    draw(layout, context, session)    required: draw the part's controls into `layout` (a box of its own). The
                                      session is never None here.
    draw_before_session(layout, context, head)
                                      optional (P2-05b): draw for a head that has no session yet (no photo added);
                                      the part makes the session itself when the user changes something
    CLASSES                           optional: its operators and property groups, registered here before
                                      register() and unregistered after unregister()
    register(), unregister()          optional: its scene properties

A part that raises while it draws shows one line in its box and a line in the log, and the rest of the panel is
drawn as usual.
"""
import bpy

from . import fit_extras as FX
from . import ui_text as T

PARTS = ("ui_outline", "ui_regions", "ui_start", "ui_confidence", "ui_single")      # P2-06: ui_single last
EMPTY = "No better-fit options yet."
_state = {"parts": None, "said": set()}


def _ui():
	from . import ui
	return ui


def parts():
	"""[(name, module)] of the parts that are there, in panel order. Found once per registration."""
	if _state["parts"] is None:
		found = []
		for name in PARTS:
			try:
				mod = FX._load(name)
			except Exception as e:           # noqa: BLE001 - a part that cannot be loaded must not take the panel with it
				FX._log(f"better fit: {name} could not be loaded and is left out ({type(e).__name__}: {e})")
				mod = None
			if mod is not None:
				found.append((name, mod))
		_state["parts"] = found
	return _state["parts"]


class FACEOFF_PT_better_fit(T.HelpHeader, bpy.types.Panel):
	help_section = "better_fit"
	bl_label = "Better fit"
	bl_idname = "FACEOFF_PT_better_fit"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	bl_options = {"DEFAULT_CLOSED"}

	def draw(self, context):
		UI = _ui()
		s = UI.session()
		lay = self.layout
		head = getattr(context.scene, "faceoff_head", None)
		lay.enabled = (bool(s) or head is not None) and not UI.busy()
		if not s:
			# P2-05b: a head with no photo yet has no session. A part that can already work on the head itself
			# offers draw_before_session(layout, context, head); it makes the session when the user changes something
			# (never while drawing), the way the head list does (ui_heads._current).
			early = [(name, mod) for name, mod in parts() if hasattr(mod, "draw_before_session")] if head is not None else []
			for name, mod in early:
				box = lay.box()
				try:
					mod.draw_before_session(box, context, head)
				except Exception as e:       # noqa: BLE001 - said once in the log, not on every redraw
					box.label(text="This part could not be drawn. See the log.", icon="ERROR")
					if name not in _state["said"]:
						_state["said"].add(name)
						FX._log(f"better fit: {name}.draw_before_session failed ({type(e).__name__}: {e})")
			if not early:
				lay.label(text="Choose a head first (step 1).")
			else:
				T.note(lay, "The other options come with the first photo (step 2).", context=context)
			return
		drawn = False
		for name, mod in parts():
			try:                                                  # P2-06: a part that is not in use draws no box
				if hasattr(mod, "shown") and not mod.shown(s):
					continue
			except Exception:                                     # noqa: BLE001 - then it is drawn, and says why
				pass
			box = lay.box()
			try:
				mod.draw(box, context, s)
			except Exception as e:           # noqa: BLE001 - said once in the log, not on every redraw
				box.label(text="This part could not be drawn. See the log.", icon="ERROR")
				if name not in _state["said"]:
					_state["said"].add(name)
					FX._log(f"better fit: {name}.draw failed ({type(e).__name__}: {e})")
			drawn = True
		FX.panel(lay, context, s)
		if not drawn and not FX.available():
			lay.label(text=EMPTY)


CLASSES = (FACEOFF_PT_better_fit,)


def register():
	_state["parts"] = None
	_state["said"].clear()
	FX.forget()
	for name, mod in parts():
		for c in getattr(mod, "CLASSES", ()):
			bpy.utils.register_class(c)
		if hasattr(mod, "register"):
			mod.register()
	for c in CLASSES:
		bpy.utils.register_class(c)


def unregister():
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
	for name, mod in reversed(parts()):
		if hasattr(mod, "unregister"):
			mod.unregister()
		for c in reversed(getattr(mod, "CLASSES", ())):
			bpy.utils.unregister_class(c)
