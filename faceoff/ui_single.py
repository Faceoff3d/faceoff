# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off single-photo mode in the panel (P2-06): one box of the Better fit sub-panel (ui_fit.PARTS).

The box is there only while depth is estimated (the setting "single_photo" on, and one photo in the fit with a
face found, or several that are all near the front; see fit_single.py). It shows the note, the Depth from
photo slider (0 off to 2), what such photos cannot tell, and a tip about side views. Otherwise nothing is drawn
and ui_fit leaves the box out.

The slider is the session's own setting (depth_strength): the property reads and writes the session directly and
stores it at once, so Blender's undo brings a change back. A change is followed by a quick re-fit when the photo
has a camera; Fit again gives the full result.
"""
import bpy

from . import engine as E
from . import fit_single as FSG
from . import ui_text as T

TELLS_NOT = ("One photo cannot tell how far the nose, brow and chin stand out, or how deep the head is: the depth "
             "comes from a face finder's average, so the side view is plausible, not a likeness.")
TIP = "For a closer likeness, make side views in Missing views."
NEAR_TELLS_NOT = ("Photos taken from near the front cannot tell how far the nose, brow and chin stand out, so that comes "
                  "partly from a face finder's average.")
NEAR_TIP = "For a closer likeness, add photos from further round: about three-quarters on each side."
_state = {"busy": False}


def _ui():
	from . import ui
	return ui


def _session():
	return _ui().session()


def shown(session):
	"""ui_fit draws this box only when this says so."""
	return FSG.active(session)


def _refit(self, context):
	UI = _ui()
	s = UI.session()
	if _state["busy"] or UI.busy() or not s or not any(v.get("cam") for v in s.get("views", ())):
		context.scene.faceoff_status = "Depth from photo changed. Press Fit again."
		return
	_state["busy"] = True
	try:
		UI.fit(context, quick=True)
	except RuntimeError as e:
		context.scene.faceoff_status = str(e)
	finally:
		_state["busy"] = False


def _get(self):
	s = _session()
	try:
		return float(((s or {}).get("settings") or {}).get("depth_strength", 1.0))
	except (TypeError, ValueError):
		return 1.0


def _set(self, value):
	s = _session()
	if not s:
		return
	s["settings"]["depth_strength"] = float(value)
	E.save(s)                       # stored at once, so the undo step of this change holds it


class FaceOffSingle(bpy.types.PropertyGroup):
	"""The single-photo setting (the session's depth_strength)"""
	depth: bpy.props.FloatProperty(
		name="Depth from photo", min=0.0, max=2.0, default=1.0, precision=2, step=5, subtype="FACTOR",
		description="How much the face finder's depth estimate is trusted with one photo or near-frontal ones: 0 leaves the "
		            "profile to the starting head and the stiffness, 1 is the usual, 2 follows the estimate closely",
		get=_get, set=_set, update=_refit)


def draw(layout, context, session):
	"""The box (ui_fit calls this with it): one photo, or photos that are all near the front."""
	T.note(layout, FSG.note(session), icon="INFO")
	layout.prop(context.scene.faceoff_single, "depth", slider=True)
	one = FSG.photo(session) is not None
	_ui()._draw_text(layout, [TELLS_NOT, TIP] if one else [NEAR_TELLS_NOT, NEAR_TIP])


CLASSES = (FaceOffSingle,)


def register():
	bpy.types.Scene.faceoff_single = bpy.props.PointerProperty(type=FaceOffSingle)


def unregister():
	del bpy.types.Scene.faceoff_single
