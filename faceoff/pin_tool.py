# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off pin tool: pin mode on a photo (the modal operator faceoff.pins) and what it does.

In pin mode, looking through a photo's camera:
	click the head                 drop a pin there and drag it to the same spot in the photo
	drag a pin                     move it; the head follows live (drag.py) and is re-fitted once on release
	click beside the head, drag    a box: the pins inside are selected (Shift adds to the selection)
	Shift-click a pin              add it to the selection or take it out
	drag a selected pin            all selected pins move together
	right-click a pin              remove it (the whole selection if it is part of it)
	Delete, Backspace, X           remove the selected pins, or the pin under the mouse
	Tab                            hide the net and the pins, and show them again
	middle mouse                   slide the view instead of turning it away from the photo
	Esc                            first drops a box, then the selection, then leaves; Enter leaves
Taking hold of an automatic point makes it a hand pin. Every change is one step of Blender's own undo.

The work is in plain functions (press, motion, release, remove, ...) that take the photo's rectangle on screen,
so the tests drive them without a mouse; the operator only turns events into those calls. The shared state is
ui._state: "pin_mode", "drag", "selected" (pin indices of the photo shown), "box", "hidden".
"""
import time

import bpy
import numpy as np

from . import appearance as AP
from . import drag as DR
from . import engine as E
from . import grab as GR
from . import guards as G
from . import prefs

STATUS = "Face-Off pins:  click the head = new pin  |  drag = move  |  drag beside the head = select  |  " \
         "Shift = add  |  right-click, Delete, X = remove  |  Tab = hide  |  Enter, Esc = leave"
OVERLAYS = ("show_floor", "show_axis_x", "show_axis_y", "show_axis_z", "show_cursor")
SLOW_UPDATE = 0.030         # a live update slower than this: every second mouse move is left out


def _ui():
	from . import ui
	return ui


def state():
	st = _ui()._state
	st.setdefault("selected", set())
	st.setdefault("box", None)
	st.setdefault("hidden", False)
	return st


def _redraw(context):
	for area in (context.screen.areas if context.screen else ()):
		if area.type == "VIEW_3D":
			area.tag_redraw()


def _visible(context, pin):
	return pin["kind"] == "manual" or context.scene.faceoff_show_auto


# ---------------------------------------------------------------- finding pins
def pick(context, view, rect, mx, my):
	"""The pin under the mouse (index into view["pins"]) or None. The reach is the Sensitivity setting; a hand
	pin wins over an automatic point."""
	UI = _ui()
	reach = (AP.setting(AP.look_of(context), "pin_sensitivity") * AP.screen_scale(context)) ** 2
	best, best_d = None, reach
	for i, p in enumerate(view["pins"]):
		if not _visible(context, p):
			continue
		sx, sy = UI.photo_to_screen(view, rect, *E.px_from_uv(view, p["uv"]))
		d = (sx - mx) ** 2 + (sy - my) ** 2
		if d < best_d or (d < reach and p["kind"] == "manual" and best is not None and view["pins"][best]["kind"] != "manual"):
			best, best_d = i, d
	return best


def pins_in_box(context, view, rect, a, b):
	"""The pins drawn inside the screen rectangle with corners a and b."""
	UI = _ui()
	x0, x1 = sorted((a[0], b[0]))
	y0, y1 = sorted((a[1], b[1]))
	out = set()
	for i, p in enumerate(view["pins"]):
		if _visible(context, p):
			sx, sy = UI.photo_to_screen(view, rect, *E.px_from_uv(view, p["uv"]))
			if x0 <= sx <= x1 and y0 <= sy <= y1:
				out.add(i)
	return out


# ---------------------------------------------------------------- the mouse
def press(context, view, rect, mx, my, shift=False, where=None):
	"""The left button went down at (mx, my) in the 3D view. Returns what began: "toggle" (a pin in or out of the
	selection), "drag" (a pin, new or old, or the selection) or "box"."""
	UI = _ui()
	st = state()
	sel = st["selected"]
	hit = pick(context, view, rect, mx, my)
	changed = False
	if hit is not None and shift:
		sel.symmetric_difference_update({hit})
		_redraw(context)
		return "toggle"
	if hit is None:
		pin = None
		if not shift:
			pin = E.add_pin(UI.session(), view["name"], UI.screen_to_photo(view, rect, mx, my))
		if pin is None:                         # beside the head (or Shift held): a selection box
			st["box"] = {"start": (mx, my), "end": (mx, my), "add": bool(shift), "where": where}
			_redraw(context)
			return "box"
		sel.clear()
		hit, group, existing, changed = len(view["pins"]) - 1, [len(view["pins"]) - 1], False, True
	else:
		if hit not in sel:
			sel.clear()
		group, existing = (sorted(sel) if hit in sel else [hit]), True
		for i in group:
			p = view["pins"][i]
			if p["kind"] != "manual":            # taking hold of an automatic point makes it yours
				p["kind"], p["lm"], changed = "manual", None, True
	st["drag"] = {"index": hit, "group": group, "where": where, "existing": existing, "changed": changed,
	              "start_px": UI.screen_to_photo(view, rect, mx, my),
	              "start_uv": {i: list(view["pins"][i]["uv"]) for i in group},
	              "live": None, "live_tried": False, "ref": (0.0, 0.0), "began": 0.0, "times": [], "slow": False,
	              "left_out": False, "fresh_starts": 0, "live_error": None}
	_redraw(context)
	return "drag"


def motion(context, view, rect, mx, my):
	"""The mouse moved with the button down."""
	UI = _ui()
	st = state()
	if st["box"]:
		st["box"]["end"] = (mx, my)
		_redraw(context)
		return
	drag = st["drag"]
	if drag is None:
		return
	px, py = UI.screen_to_photo(view, rect, mx, my)
	off = (px - drag["start_px"][0], py - drag["start_px"][1])
	w = view["size"][0]
	for i in drag["group"]:
		u, v = drag["start_uv"][i]
		view["pins"][i]["uv"] = [u + off[0] / w, v + off[1] / w]
	if off != (0.0, 0.0):
		drag["changed"] = True
	if AP.setting(AP.look_of(context), "live_drag"):
		_follow(UI, st, view, drag, off)
	_redraw(context)


def _follow(UI, st, view, drag, off):
	"""Live drag: the head follows the pins (drag.py)."""
	t0 = time.perf_counter()
	s = UI.session()
	live = drag["live"]
	try:
		if live is None:
			if drag["live_tried"]:
				return
			drag["live_tried"] = True
			live = drag["live"] = DR.begin(s, view, drag["group"])
			drag["ref"], drag["began"] = off, t0
		else:
			if drag["slow"] and not drag["left_out"]:
				drag["left_out"] = True          # the last update took long: leave this move out
				return
			drag["left_out"] = False
			far = np.hypot(off[0] - drag["ref"][0], off[1] - drag["ref"][1]) > DR.REFRESH_PX
			if far and t0 - drag["began"] > DR.REFRESH_SECONDS:
				live = drag["live"] = DR.begin(s, view, drag["group"], start=live)
				drag["ref"], drag["began"] = off, t0
				drag["fresh_starts"] += 1
		px, depth = DR.update(live, (off[0] - drag["ref"][0], off[1] - drag["ref"][1]))
	except Exception as e:                       # the pin is then dragged alone, as before; the release still fits
		if drag["live"] is not None:
			DR.cancel(s)
		drag["live"], drag["live_error"] = None, str(e)
		E.log("the head does not follow this drag:", e)
		return
	name = view["name"]
	st["proj"][name] = px
	st.setdefault("depth", {})[name] = (px, depth)
	try:
		st["net"][name] = AP._net_for(s, px, live.facing)
	except Exception as e:
		E.log("net not drawn:", e)
	cost = time.perf_counter() - t0
	drag["times"].append(cost)
	drag["slow"] = cost > SLOW_UPDATE


def release(context, view, rect, mx, my, op=None):
	"""The left button came up: a box selects, a drag is fitted (one quick re-fit, one undo step). Returns "box",
	"nothing" (a pin was clicked and not moved) or the name of the undo step."""
	UI = _ui()
	st = state()
	box, st["box"] = st["box"], None
	if box:
		hits = pins_in_box(context, view, rect, box["start"], (mx, my))
		tiny = abs(mx - box["start"][0]) < 3 and abs(my - box["start"][1]) < 3
		if box["add"]:
			st["selected"] |= hits
		else:
			st["selected"] = set() if tiny else hits
		_redraw(context)
		return "box"
	drag, st["drag"] = st["drag"], None
	if drag is None:
		return "nothing"
	if not drag["changed"]:
		_redraw(context)
		return "nothing"
	name = ("move pins" if len(drag["group"]) > 1 else "move pin") if drag["existing"] else "add pin"
	live = drag["live"]
	s = UI.session()
	context.scene.faceoff_status = "Fitting..."
	try:
		ok = UI.fit(context, quick=True)
	except RuntimeError as e:
		ok = False
		if op is not None:
			op.report({"ERROR"}, str(e))
		UI.refresh(context, "Not fitted: " + str(e))
	if live is not None:
		if ok:
			now = E.current_coords(s)[live.region]
			gap = np.linalg.norm(now - live.world[live.region], axis=1) * 1000
			times = sorted(drag["times"]) or [0.0]
			st["drag_stats"] = {"live_vs_refit_median_mm": float(np.median(gap)), "live_vs_refit_max_mm": float(gap.max()),
			                    "updates": len(drag["times"]), "update_median_ms": times[len(times) // 2] * 1000,
			                    "update_worst_ms": times[-1] * 1000, "fresh_starts": drag["fresh_starts"],
			                    "server_seconds": live.server_seconds}
		else:
			DR.cancel(s)                         # no fit: the head goes back to the shape the session holds
	else:
		st["drag_stats"] = {"live": False, "why": drag["live_error"]}
	UI.undo_step(name)
	return name


def remove(context, view, indices, op=None):
	"""Remove these pins of the photo, fit again, one undo step."""
	UI = _ui()
	st = state()
	indices = sorted(set(indices), reverse=True)
	if not indices:
		return False
	for i in indices:
		view["pins"].pop(i)
	st["selected"] = set()
	try:
		UI.fit(context, quick=True)
	except RuntimeError as e:
		if op is not None:
			op.report({"ERROR"}, str(e))
		UI.refresh(context, "Not fitted: " + str(e))
	UI.undo_step("delete pins" if len(indices) > 1 else "delete pin")
	return True


def remove_at(context, view, rect, mx, my, op=None, selection_first=False):
	"""Right-click: the pin under the mouse (the whole selection if it belongs to it). Delete, Backspace and X
	(selection_first): the selection, or without one the pin under the mouse. Returns whether anything went."""
	st = state()
	hit = pick(context, view, rect, mx, my) if rect else None
	if selection_first and st["selected"]:
		return remove(context, view, st["selected"], op)
	if hit is None:
		return False
	return remove(context, view, st["selected"] if hit in st["selected"] else [hit], op)


def escape(context):
	"""Esc: drop the box, else the selection; True when there was neither, which leaves pin mode."""
	st = state()
	if st["box"]:
		st["box"] = None
	elif st["selected"]:
		st["selected"] = set()
	else:
		return True
	_redraw(context)
	return False


# ---------------------------------------------------------------- entering and leaving
def _spaces(context):
	for area in (context.screen.areas if context.screen else ()):
		if area.type == "VIEW_3D":
			yield area.spaces.active


def _view3d_windows(context):
	"""(area, window region) of every 3D view on screen."""
	out = []
	for area in (context.screen.areas if context.screen else ()):
		if area.type == "VIEW_3D":
			region = next((r for r in area.regions if r.type == "WINDOW"), None)
			if region is not None:
				out.append((area, region))
	return out


def in_local_view(context):
	"""Whether a 3D view on screen is in local view."""
	return any(a.spaces.active.local_view is not None for a, _ in _view3d_windows(context))


def enter_local_view(context, view):
	"""Local view on the head, its parts and this photo's camera: the other objects in the file (the factory Cube,
	other heads) no longer show through the photo's camera (parity P11). Returns the areas it was switched on in."""
	UI = _ui()
	s = UI.session()
	head = bpy.data.objects.get(s["head"]) if s else None
	if head is None:
		return []
	objs = [head] + [bpy.data.objects.get(n) for n in s.get("followers") or []] + [bpy.data.objects.get("FF_" + view["name"])]
	objs = [o for o in objs if o is not None]
	vl = context.view_layer
	for o in list(vl.objects):
		try:
			o.select_set(False)
		except RuntimeError:
			pass
	chosen = 0
	for o in objs:
		try:
			o.select_set(True)
			chosen += 1
		except RuntimeError:                     # hidden (a head part switched off) or not in this view layer
			pass
	if not head.select_get():
		return []
	vl.objects.active = head
	done = []
	for area, region in _view3d_windows(context):
		if area.spaces.active.local_view is not None:
			continue
		try:
			with context.temp_override(area=area, region=region):
				bpy.ops.view3d.localview(frame_selected=False)
		except RuntimeError as e:
			E.log("local view not entered:", e)
			continue
		if area.spaces.active.local_view is not None:
			done.append(area)
			r3 = area.spaces.active.region_3d
			if r3 is not None and r3.view_perspective != "CAMERA":
				r3.view_perspective = "CAMERA"              # entering local view must not leave the photo's camera
	return done


def exit_local_view(context):
	"""Leave local view in every 3D view that is in it."""
	for area, region in _view3d_windows(context):
		if area.spaces.active.local_view is not None:
			try:
				with context.temp_override(area=area, region=region):
					bpy.ops.view3d.localview()
			except RuntimeError as e:
				E.log("local view not left:", e)


def enter(context, view):
	"""Pin mode on: through the photo's camera, with the floor, the axes and the 3D cursor out of the way."""
	UI = _ui()
	st = state()
	GR.leave(context)                            # one hand tool at a time
	UI.look_through(context, view["name"])
	st.update(pin_mode=True, drag=None, box=None, selected=set(), hidden=False)
	UI.sync_cameras(context)                     # this photo's camera shows its outline, the others stay hidden
	st["local_view"] = bool(enter_local_view(context, view))
	kept = st["overlays"] = []
	for space in _spaces(context):
		kept.append((space, {k: getattr(space.overlay, k) for k in OVERLAYS}))
		for k in OVERLAYS:
			setattr(space.overlay, k, False)
	if context.workspace:
		context.workspace.status_text_set(STATUS)
	context.scene.faceoff_status = "Pin mode: click the head, drag to the photo. Right-click deletes. Enter when done."
	_redraw(context)


def leave(context, status="Pins done"):
	"""Pin mode off (safe to call twice): what entering hid is shown again."""
	UI = _ui()
	st = state()
	drag = st.get("drag")
	if drag and drag.get("live") is not None and UI.session():
		DR.cancel(UI.session())                  # left in the middle of a drag
	was_on = st["pin_mode"] or st.get("overlays") is not None
	st.update(pin_mode=False, drag=None, box=None, selected=set(), hidden=False)
	if st.pop("local_view", False):
		exit_local_view(context)
	for space, values in st.pop("overlays", None) or ():
		try:
			for k, v in values.items():
				setattr(space.overlay, k, v)
		except ReferenceError:                   # that 3D view has been closed
			pass
	if was_on:
		if context.workspace:
			context.workspace.status_text_set(None)
		UI.refresh(context, status)


TEXTURE_JOB = "make texture"             # engine.texture_job's name


def after_job(context, job):
	"""Called by ui.job_ended when a job has succeeded. A texture that was applied to the head automatically (the
	texture setting "Apply to head automatically") ends pin mode, so the head is seen with it in Material Preview
	and not through a photo (parity T9). The status line the job wrote is kept."""
	if job.name != TEXTURE_JOB or not state()["pin_mode"]:
		return False
	from . import texture_settings as TS
	s = _ui().session()
	ts = TS.get(s) if s else None
	if ts is not None and not ts.get("auto_apply", True):
		return False
	leave(context, context.scene.faceoff_status)
	return True


def keep_camera(context):
	"""Keep the 3D views on the photo while pinning: a turn of the view snaps back."""
	for space in _spaces(context):
		r3 = space.region_3d
		if r3 is not None and r3.view_perspective != "CAMERA":
			r3.view_perspective = "CAMERA"


def begin(context):
	"""What the button "Edit pins on this photo" does before the mouse takes over: pin mode on the photo chosen in
	step 2. A photo with no fitted camera (no face was found on it, or its view was reset) is given a camera to
	start from, so the head can be seen over it and pinned by hand; from four pins it joins the fit. Raises
	ValueError with what to tell the user when there is no photo to pin. Returns the photo."""
	UI = _ui()
	v = UI.active_view(context)
	if v is None:
		raise ValueError("Click a photo in step 2 first")
	fitted = bool(v.get("cam"))
	if not fitted:
		s = UI.session()
		E.start_camera(s, v)
		E.place_cameras(s, context.scene)
		UI.refresh(context)
	enter(context, v)
	if not fitted:
		context.scene.faceoff_status = (f"Pin mode on {v['name']}, which is not fitted yet: click the head, drag to "
		                                f"the same spot in the photo. From {E.HAND_MIN_PINS} pins it joins the fit.")
	return v


class FACEOFF_OT_pins(bpy.types.Operator):
	"""Click the head to drop a pin and drag it to the same spot in the photo. Drag beside the head to select pins. Right-click or Delete removes. Enter or Esc when done"""
	bl_idname = "faceoff.pins"
	bl_label = "Edit pins on this photo"

	@classmethod
	def poll(cls, context):
		UI = _ui()
		if UI._state["pin_mode"]:               # the button doubles as "Done": always allowed
			return not UI.busy()
		return not UI.busy() and G.poll_object_mode(cls, context)

	def invoke(self, context, event):
		UI = _ui()
		if UI._state["pin_mode"]:
			leave(context)                       # the button doubles as "Done"
			return {"FINISHED"}
		try:
			begin(context)
		except ValueError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		context.window_manager.modal_handler_add(self)
		return {"RUNNING_MODAL"}

	def _where(self, context, event):
		"""The 3D view under the mouse: (area, region, rv3d, mx, my), or None when over a panel or elsewhere."""
		for area in context.screen.areas:
			if area.type != "VIEW_3D":
				continue
			if not (area.x <= event.mouse_x < area.x + area.width and area.y <= event.mouse_y < area.y + area.height):
				continue
			for r in area.regions:
				if r.type != "WINDOW" and r.width > 1 and r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height:
					return None
			for r in area.regions:
				if r.type == "WINDOW":
					return area, r, area.spaces.active.region_3d, event.mouse_x - r.x, event.mouse_y - r.y
		return None

	def _slide(self, context, event):
		"""Plain middle mouse, or two fingers on a trackpad, slides the photo's view (it would turn the view away
		from the photo)."""
		middle = event.type == "MIDDLEMOUSE" and event.value == "PRESS"
		if not (middle or event.type == "TRACKPADPAN") or event.shift or event.alt or event.ctrl:
			return False
		w = self._where(context, event)
		if w is None:
			return False
		try:
			with context.temp_override(area=w[0], region=w[1]):
				bpy.ops.view3d.move("INVOKE_DEFAULT")
		except RuntimeError:
			return False
		return True

	def modal(self, context, event):
		UI = _ui()
		st = state()
		if not st["pin_mode"]:
			leave(context)                       # switched off from outside (the Done button, Back to 3D, Face-Off off)
			return {"FINISHED"}
		if event.type in {"RET", "NUMPAD_ENTER"} and event.value == "PRESS":
			leave(context)
			return {"FINISHED"}
		if event.type == "ESC" and event.value == "PRESS":
			if st["drag"] is None and escape(context):
				leave(context)
				return {"FINISHED"}
			return {"RUNNING_MODAL"}
		# Blender's own undo and redo keys are not caught here: they go on to Blender, which brings back the session
		# (see ui._after_history)
		view = UI.active_view(context)
		if view is None:
			return {"PASS_THROUGH"}
		if st["drag"] is not None or st["box"]:
			area, region, rv3d = (st["drag"] or st["box"])["where"]
			rect = UI.frame_rect(context, region, rv3d)
			if rect is None:
				return {"RUNNING_MODAL"}
			mx, my = event.mouse_x - region.x, event.mouse_y - region.y
			if event.type == "MOUSEMOVE":
				motion(context, view, rect, mx, my)
			elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
				release(context, view, rect, mx, my, op=self)
			return {"RUNNING_MODAL"}
		if event.type == "TAB" and event.value == "PRESS":
			st["hidden"] = not st["hidden"]
			_redraw(context)
			return {"RUNNING_MODAL"}
		if st["hidden"]:
			return {"PASS_THROUGH"}              # nothing to take hold of while the net and the pins are hidden
		keep = AP.setting(AP.look_of(context), "lock_view")
		if keep and prefs.get("prevent_exit"):      # Preferences: Prevent accidental exit from pin mode
			keep_camera(context)
		if keep and prefs.get("use_hotkeys") and self._slide(context, event):      # Preferences: Use hotkeys
			return {"RUNNING_MODAL"}
		keys = event.type in {"DEL", "BACK_SPACE", "X"} and event.value == "PRESS"
		clicks = event.type in {"LEFTMOUSE", "RIGHTMOUSE"} and event.value == "PRESS"
		if not (keys or clicks):
			return {"PASS_THROUGH"}
		w = self._where(context, event)
		if w is None:
			return {"PASS_THROUGH"}
		area, region, rv3d, mx, my = w
		rect = UI.frame_rect(context, region, rv3d)
		if rect is None:
			self.report({"INFO"}, "Click the photo's name in the panel to return to its camera")
			return {"PASS_THROUGH"}
		if keys:
			remove_at(context, view, rect, mx, my, op=self, selection_first=True)
			return {"RUNNING_MODAL"}
		if event.type == "RIGHTMOUSE":
			return {"RUNNING_MODAL"} if remove_at(context, view, rect, mx, my, op=self) else {"PASS_THROUGH"}
		if press(context, view, rect, mx, my, shift=event.shift, where=(area, region, rv3d)) is None:
			self.report({"INFO"}, "Click on the head itself to drop a pin")
		return {"RUNNING_MODAL"}


class FACEOFF_OT_pins_remove_all(bpy.types.Operator):
	"""Remove every pin placed by hand on this photo (also automatic points you took hold of) and fit again"""
	bl_idname = "faceoff.pins_remove_all"
	bl_label = "Face-Off: remove all pins"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		UI = _ui()
		return not UI.busy() and UI.active_view(context) is not None and G.poll_object_mode(cls, context)

	def invoke(self, context, event):
		return context.window_manager.invoke_confirm(self, event, title="Remove all pins?",
		                                             message="Every hand pin on this photo is removed.",
		                                             confirm_text="Remove")

	def execute(self, context):
		UI = _ui()
		v = UI.active_view(context)
		if v is None:
			return {"CANCELLED"}
		state()["selected"] = set()
		E.remove_manual_pins(UI.session(), v["name"])
		try:
			UI.fit(context)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_OT_exit_local_view(bpy.types.Operator):
	"""Leave local view: every object in the file shows in the 3D view again"""
	bl_idname = "faceoff.exit_local_view"
	bl_label = "Exit local view"

	@classmethod
	def poll(cls, context):
		return in_local_view(context)

	def execute(self, context):
		exit_local_view(context)
		_redraw(context)
		return {"FINISHED"}


class FACEOFF_OT_back_to_3d(bpy.types.Operator):
	"""Leave pin mode and the photo's camera, back to the free 3D view"""
	bl_idname = "faceoff.back_to_3d"
	bl_label = "Back to 3D"

	def execute(self, context):
		leave(context)
		for space in _spaces(context):
			if space.region_3d is not None and space.region_3d.view_perspective == "CAMERA":
				space.region_3d.view_perspective = "PERSP"
		_redraw(context)
		return {"FINISHED"}


def draw_step(box, context):
	"""The buttons of the panel's step 3, "Fix by hand" (called by ui.py)."""
	on = _ui()._state["pin_mode"]
	box.operator("faceoff.pins", text="Done (Enter)" if on else "Edit pins on this photo", depress=on,
	             icon="CHECKMARK" if on else "PINNED")
	col = box.column(align=True)
	if on:
		col.label(text="Click the head, drag to the photo.")
		col.label(text="Drag beside the head to select pins.")
		col.label(text="Right-click or Delete removes.")
	else:
		col.label(text="Pick a photo in step 2, then edit its pins.")
	box.operator("faceoff.pins_remove_all", text="Remove all pins", icon="TRASH")
	row = box.row(align=True)
	row.operator("ed.undo", text="Undo", icon="LOOP_BACK")
	row.operator("ed.redo", text="Redo", icon="LOOP_FORWARDS")
	box.operator("faceoff.back_to_3d", icon="VIEW3D")
	grabbing = GR._state["on"]
	s = _ui()._state["session"]
	held = len((s or {}).get("hand_edits") or {})
	if grabbing or held or getattr(context.scene, "faceoff_all_tools", True):     # advanced: in Show all tools, or
		row = box.row(align=True)
		row.operator("faceoff.grab", text="Done (Enter)" if grabbing else "Move the surface by hand", depress=grabbing,
		             icon="CHECKMARK" if grabbing else "VIEW_PAN")
		row.operator("faceoff.grab_forget", text="", icon="X")
	if held:
		box.label(text=f"Hand edits kept: {held} control points")


CLASSES = (FACEOFF_OT_pins_remove_all, FACEOFF_OT_back_to_3d, FACEOFF_OT_exit_local_view)
