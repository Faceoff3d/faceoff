# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off regional stiffness in the panel (P2-04): the "Regions" box of the Better fit sub-panel.

	one slider per region        a multiplier on Stiffness, 0.25 (soft) to 10 (nearly locked), 1 = as everywhere
	Use painted stiffness        also use the vertex group FaceOff_Stiffness (0 soft, 0.5 normal, 1 locked)
	Paint stiffness              makes the group (at 0.5 everywhere) and switches to Weight Paint
	Show stiffness               colours the net: blue soft, grey as everywhere, red stiff (appearance.py asks net_colours())
	Reset regions                every slider back to 1; the painted group stays but is not used

The values are the session's own settings (region_<name>, region_paint; see session_format.py and fit_regions.py):
the properties read and write the session directly and store it at once, so Blender's undo brings a change back.
A slider change is followed by a quick re-fit, when the photos have cameras; Fit again then gives the full result.
"""
import time

import bpy
import numpy as np

from . import engine as E
from . import fit_regions as FR
from . import guards as G
from . import regions as R

_state = {"busy": False, "key": None, "colours": None, "at": 0.0}


def _ui():
	from . import ui
	return ui


def _session():
	return _ui().session()


def _fitted(s):
	return bool(s) and any(v.get("cam") for v in s.get("views", ()))


def _refit(context):
	"""A quick re-fit after a change; never raises (a slider must not break the panel)."""
	UI = _ui()
	s = UI.session()
	if _state["busy"] or UI.busy() or not _fitted(s):
		context.scene.faceoff_status = "Regions changed. Press Fit again."
		return
	_state["busy"] = True
	try:
		UI.fit(context, quick=True)
	except RuntimeError as e:
		context.scene.faceoff_status = str(e)
	finally:
		_state["busy"] = False


def _get(name, default):
	def get(self):
		s = _session()
		try:
			return float(((s or {}).get("settings") or {}).get(name, default))
		except (TypeError, ValueError):
			return default
	return get


def _set(name, kind):
	def set_(self, value):
		s = _session()
		if not s:
			return
		s["settings"][name] = kind(value)
		E.save(s)                       # stored at once, so the undo step of this change holds it
	return set_


def _changed(self, context):
	_refit(context)


def _region_prop(name):
	return bpy.props.FloatProperty(
		name=R.LABELS[name], min=0.25, max=10.0, default=1.0, precision=2,
		description=f"How stiff the {R.LABELS[name].lower()} is, as a multiple of Stiffness: below 1 it moves more to reach "
		            "the pins, above 1 it stays nearer the starting head",
		get=_get("region_" + name, 1.0), set=_set("region_" + name, float), update=_changed)


class FaceOffRegions(bpy.types.PropertyGroup):
	"""How stiff each part of the head is (the session's region settings)"""
	show: bpy.props.BoolProperty(
		name="Show stiffness", default=False, update=lambda self, context: _redraw(context),
		description="Colour the net by how stiff each part is: blue soft, grey as everywhere, red stiff. It shows the "
		            "sliders and the painted group together")
	use_paint: bpy.props.BoolProperty(
		name="Use painted stiffness",
		description="Also use the vertex group FaceOff_Stiffness: 0 is soft (0.25x), 0.5 as everywhere, 1 locked (10x). "
		            "It multiplies the sliders",
		get=lambda self: bool(((_session() or {}).get("settings") or {}).get("region_paint", False)),
		set=_set("region_paint", bool), update=_changed)


FaceOffRegions.__annotations__.update({"r_" + k: _region_prop(k) for k in R.REGIONS})


SOFT, PLAIN, STIFF = (0.25, 0.45, 1.0, 1.0), (0.7, 0.7, 0.7, 1.0), (1.0, 0.2, 0.15, 1.0)


def _redraw(context):
	_state["key"] = _state["colours"] = None
	try:
		for win in context.window_manager.windows:
			for area in win.screen.areas:
				area.tag_redraw()
	except AttributeError:
		pass


def vertex_colours(session, basis):
	"""(vertices, 4) colours of the whole mesh from the stiffness the solver would use (blue 0.25x, grey 1x, red 10x),
	spread over the vertices through the control points' weights; alpha 0 off the head."""
	from . import fit_regions as FR
	s = FR.stiffness(session, basis)
	ls = np.zeros(basis.m) if s is None else np.log(s)
	lv = FR._weights(basis) @ ls
	t = np.where(lv < 0, lv / np.log(0.25), lv / np.log(10.0))        # 0 at 1x, 1 at either end
	soft, plain, stiff = (np.array(c) for c in (SOFT, PLAIN, STIFF))
	end = np.where((lv < 0)[:, None], soft, stiff)
	out = np.zeros((len(basis.verts), 4), np.float32)
	out[basis.region] = plain + (end - plain) * np.clip(t, 0, 1)[:, None]
	return out


def net_colours(context, session):
	"""Colours for the net when Show stiffness is on, else None. The same array comes back until the settings, the head
	or (about twice a second while painting is on) the painted group change, so the drawing is built once."""
	try:
		if not context.scene.faceoff_regions.show or not session or not session.get("bind"):
			return None
	except AttributeError:
		return None
	b = E.basis(session)
	if b is None:
		return None
	st = session.get("settings") or {}
	key = (id(b), tuple(float(st.get("region_" + k, 1.0)) for k in R.REGIONS), bool(st.get("region_paint")),
	       float(st.get("rigidity", 1.0)))
	now = time.monotonic()
	if _state["key"] == key and (not key[2] or now - _state["at"] < 0.5):
		return _state["colours"]
	_state.update(key=key, colours=vertex_colours(session, b), at=now)
	return _state["colours"]


def _head(context):
	s = _session()
	return bpy.data.objects.get(s["head"]) if s else None


class FACEOFF_OT_regions_paint(bpy.types.Operator):
	"""Paint how stiff each spot of the head is: makes the vertex group FaceOff_Stiffness (0.5 everywhere, so nothing
	changes yet) and switches to Weight Paint. Paint towards 1 to hold a spot still, towards 0 to let it move"""
	bl_idname = "faceoff.regions_paint"
	bl_label = "Face-Off: paint stiffness"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		UI = _ui()
		if UI.busy():
			cls.poll_message_set("Face-Off is still working. Wait for it to finish, or press Cancel.")
			return False
		if _session() is None:
			cls.poll_message_set("Choose a head first (step 1).")
			return False
		return G.poll_object_mode(cls, context)

	def execute(self, context):
		if not G.refuse_unless_object_mode(self, context):
			return {"CANCELLED"}
		s = _session()
		ob = _head(context)
		if ob is None or ob.type != "MESH":
			self.report({"ERROR"}, "The head is not in this scene.")
			return {"CANCELLED"}
		vg = ob.vertex_groups.get(FR.GROUP)
		if vg is None:
			vg = ob.vertex_groups.new(name=FR.GROUP)
			vg.add(list(range(len(ob.data.vertices))), 0.5, "REPLACE")
		ob.vertex_groups.active_index = vg.index
		s["settings"]["region_paint"] = True
		E.save(s)                           # before the undo step is taken, so Ctrl+Z gives back session and group together
		try:
			for o in context.view_layer.objects:
				o.select_set(o == ob)
			context.view_layer.objects.active = ob
			bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
		except RuntimeError as e:
			self.report({"WARNING"}, f"The group is made. Switch to Weight Paint yourself ({e}).")
			return {"FINISHED"}
		context.scene.faceoff_status = "Painting stiffness. Tab leaves Weight Paint; then press Fit again."
		return {"FINISHED"}


class FACEOFF_OT_regions_reset(bpy.types.Operator):
	"""Put every region back to 1x and stop using the painted stiffness (the group is kept until you delete it)"""
	bl_idname = "faceoff.regions_reset"
	bl_label = "Face-Off: reset regions"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		return _session() is not None and not _ui().busy()

	def execute(self, context):
		s = _session()
		for k in R.REGIONS:
			s["settings"]["region_" + k] = 1.0
		s["settings"]["region_paint"] = False
		E.save(s)
		_refit(context)
		return {"FINISHED"}


def draw(layout, context, session):
	"""The Regions box (ui_fit calls this with the box)."""
	r = context.scene.faceoff_regions
	layout.label(text="Regions: how stiff each part is")
	col = layout.column(align=True)
	for k in R.REGIONS:
		col.prop(r, "r_" + k, slider=True)
	layout.prop(r, "use_paint")
	layout.prop(r, "show")
	row = layout.row(align=True)
	row.operator("faceoff.regions_paint", text="Paint stiffness")
	row.operator("faceoff.regions_reset", text="Reset regions")


CLASSES = (FaceOffRegions, FACEOFF_OT_regions_paint, FACEOFF_OT_regions_reset)


def register():
	bpy.types.Scene.faceoff_regions = bpy.props.PointerProperty(type=FaceOffRegions)


def unregister():
	del bpy.types.Scene.faceoff_regions
