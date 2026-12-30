# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off Grab: move a part of the head's surface by hand, in any 3D view (P1-09).

	press on the head and drag     the surface under the mouse goes with it, fading out over the grab size
	mouse wheel, [ and ]           the grab size (Ctrl + wheel still zooms)
	release                        the edit is kept as a hand edit and the head is fitted again round it
	Enter, Esc                     leave

What a grab changes is the control offsets U, like a fit: every control point within the grab size of the
point taken hold of moves with the mouse, less the farther away it is ((1 - (d / size)^2)^2), and the surface
follows its control points as always. So the result is a shape the solver understands.

Hand edits. The control points a grab moved, with the offsets it gave them, are stored in the session as
"hand_edits" ({control point number: [x, y, z]}). Every later fit keeps those control points at those offsets
(a strong pull, setting hand_edit_weight; solver.solve's `hand`), so "Fit again" and pin edits do not undo what
was done by hand. "Start over" clears them (engine.reset_shape), and so does "Forget hand edits".

	live = begin(session, point, size)        the surface point taken hold of, in world coordinates
	update(live, offset)                      how far the mouse has taken it (world, 3 numbers): writes the shape keys
	finish(session, live)                     the session takes the new shape and the hand edits
	cancel(session)                           back to what the session holds

The operator faceoff.grab turns mouse events into those calls; tests call them directly.
"""
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import drag as DR
from . import engine as E
from . import guards as G

MIN_SIZE, MAX_SIZE, DEFAULT_SIZE = 0.01, 0.15, 0.04
KEPT_FROM = 0.05            # control points that took at least this share of the move become hand edits
STATUS = "Face-Off grab:  drag the head = move the surface  |  wheel, [ ] = size  |  Ctrl + wheel = zoom  |  Enter, Esc = leave"
_state = {"on": False, "live": None, "bvh": None, "handler": None, "mouse": None, "ring": None}


class Live:
	"""One grab in progress (made by begin)."""


def falloff(d, size):
	t = np.clip(np.asarray(d, float) / size, 0.0, 1.0)
	return (1.0 - t * t) ** 2


def begin(session, point, size=DEFAULT_SIZE):
	"""Take hold of the head's surface at `point` (world). Raises when the head is not ready (no photos yet)."""
	ob = E.head_object(session)
	b = E.basis(session)
	if b is None:
		raise ValueError("add photos first: the head has no control points yet")
	point = np.asarray(point, float)
	size = float(np.clip(size, MIN_SIZE, MAX_SIZE))
	U0 = np.zeros((b.m, 3)) if session.get("U") is None or len(session["U"]) != b.m else np.array(session["U"], float)
	b.displace(U0, b.region)                           # makes sure the head's weights are kept
	Wr = b._wcache["region"]
	X0 = E.rest_coords(ob)
	world0 = X0.copy()
	world0[b.region] += Wr @ U0
	share = falloff(np.linalg.norm(b.C + U0 - point, axis=1), size)     # each control point's share of the move
	if share.max() <= 0.0:                             # a small grab between control points: take the nearest ones
		share = falloff(np.linalg.norm(b.C + U0 - point, axis=1), 1.5 * b.spacing)
	gain = Wr @ share                                  # each head vertex's share
	nearest = int(np.argmin(np.linalg.norm(world0[b.region] - point, axis=1)))
	live = Live()
	live.held = float(gain[nearest])
	if live.held > 0.2:                                # the point under the mouse goes exactly where the mouse goes
		share, gain = share / live.held, gain / live.held
	live.kept = np.where(share >= KEPT_FROM * max(1.0, share.max()))[0]
	live.share, live.U0, live.U, live.size, live.point = share, U0, U0, size, point
	live.region, live.world0, live.world, live.gain = b.region, world0, world0, gain
	live.offset = np.zeros(3)
	live.parts = [_part(ob, world0, b.region, gain)]
	for name in session["followers"]:
		fo = bpy.data.objects.get(name)
		if fo is None or fo.type != "MESH" or E.EY.owns(fo):
			continue
		P, W = DR._follower_weights(b, name, fo)
		live.parts.append(_part(fo, P + W @ U0, slice(None), W @ share))
	return live


def _part(ob, world0, idx, gain):
	if not ob.data.shape_keys or ob.data.shape_keys.key_blocks.get(E.KEY) is None:
		E.write_key(ob, world0)
	Mi = np.linalg.inv(E.canon_world(ob))       # the solver's frame: the head at scale 1 (P1-03)
	p = Live()
	p.ob, p.key, p.idx, p.gain, p.turn = ob, ob.data.shape_keys.key_blocks[E.KEY], idx, gain, Mi[:3, :3]
	p.local0 = world0 @ Mi[:3, :3].T + Mi[:3, 3]
	return p


def update(live, offset):
	"""The mouse has taken the held point `offset` (world, 3 numbers) from where it was: move the head."""
	offset = np.asarray(offset, float)
	for p in live.parts:
		co = p.local0.copy()
		co[p.idx] += np.outer(p.gain, p.turn @ offset)
		p.key.data.foreach_set("co", co.ravel())
		p.ob.data.update()
	live.offset = offset
	live.U = live.U0 + np.outer(live.share, offset)
	world = live.world0.copy()
	world[live.region] += np.outer(live.gain, offset)
	live.world = world


def finish(session, live):
	"""The grab is let go: the session takes the shape, and the control points that moved become hand edits.
	Returns how many control points this grab holds."""
	session["U"] = live.U.tolist()
	edits = session.setdefault("hand_edits", {})
	for c in live.kept:
		edits[str(int(c))] = [round(float(x), 6) for x in live.U[c]]
	return len(live.kept)


def cancel(session):
	E.apply(session)


def forget(session):
	"""Drop every hand edit (the shape stays until the next fit moves it)."""
	n = len(session.get("hand_edits") or {})
	session["hand_edits"] = {}
	return n


def held_offsets_mm(session):
	"""How far each hand-edited control point is now from where the hand put it (millimetres); empty with none."""
	edits = session.get("hand_edits") or {}
	if not edits or session.get("U") is None:
		return np.zeros(0)
	U = np.array(session["U"], float)
	return np.array([np.linalg.norm(U[int(k)] - np.array(v, float)) for k, v in edits.items() if int(k) < len(U)]) * 1000.0


# ---------------------------------------------------------------- the surface under the mouse
def surface(session):
	"""A ray-cast tree of the head as it is now (kept until the shape changes)."""
	key = (session["head"], id(session.get("U")))      # every fit and every grab stores a new list
	if _state["bvh"] is None or _state["bvh"][0] != key:
		ob = E.head_object(session)
		X = E.current_coords(session)
		_state["bvh"] = (key, BVHTree.FromPolygons([Vector(c) for c in X], [p.vertices[:] for p in ob.data.polygons]))
	return _state["bvh"][1]


def hit(session, origin, direction):
	"""Where the ray from origin along direction (both as they are in the scene) meets the head: a point in the
	solver's frame (3,), which is the scene's unless the head was scaled or stands beside another, or None."""
	d = Vector(direction).normalized()
	loc = surface(session).ray_cast(Vector(E.to_canon(session, origin)), d)[0]
	return None if loc is None else np.array(loc)


def _ui():
	from . import ui
	return ui


def _redraw(context):
	for area in (context.screen.areas if context.screen else ()):
		if area.type == "VIEW_3D":
			area.tag_redraw()


def size_of(context):
	look = getattr(context.scene, "faceoff_look", None)
	return float(getattr(look, "grab_size", DEFAULT_SIZE))


def resize(context, factor):
	look = getattr(context.scene, "faceoff_look", None)
	if look is not None:
		look.grab_size = float(np.clip(look.grab_size * factor, MIN_SIZE, MAX_SIZE))
	_redraw(context)


def press(context, origin, direction):
	"""The left button went down on this view ray. Returns True when the head was taken hold of."""
	s = _ui().session()
	if not s:
		return False
	at = hit(s, origin, direction)
	if at is None:
		return False
	_state["live"] = begin(s, at, size_of(context))
	return True


def move(context, offset):
	if _state["live"] is not None:
		update(_state["live"], offset)
		_redraw(context)


def release(context, op=None):
	"""The button came up: keep the edit, fit round it, one undo step. Returns the number of control points held
	by this grab (0 when nothing was held or nothing moved)."""
	UI = _ui()
	live, _state["live"] = _state["live"], None
	s = UI.session()
	if live is None or not s:
		return 0
	_state["bvh"] = None
	if float(np.abs(live.offset).max()) == 0.0:
		cancel(s)
		return 0
	n = finish(s, live)
	try:
		if s["views"] and any(v.get("cam") for v in s["views"]):
			UI.fit(context, quick=True)
		else:
			E.apply(s)
			UI.refresh(context, "Moved by hand")
	except RuntimeError as e:
		if op is not None:
			op.report({"ERROR"}, str(e))
		E.apply(s)
		UI.refresh(context, "Moved by hand; not fitted: " + str(e))
	UI.undo_step("move the surface")
	return n


def enter(context):
	_state.update(on=True, live=None, bvh=None, mouse=None, ring=None)
	if context.workspace:
		context.workspace.status_text_set(STATUS)
	_redraw(context)


def leave(context):
	UI = _ui()
	if _state["live"] is not None and UI.session():
		cancel(UI.session())
	was_on = _state["on"]
	_state.update(on=False, live=None, bvh=None, mouse=None, ring=None)
	if was_on and context.workspace:
		context.workspace.status_text_set(None)
	_redraw(context)


# ---------------------------------------------------------------- the operator
def _view_under(context, event):
	"""The 3D view under the mouse: (area, region, rv3d, mx, my), or None over a panel or elsewhere."""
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


class FACEOFF_OT_grab(bpy.types.Operator):
	"""Move part of the head by hand in the 3D view: press on the head and drag. The mouse wheel sets the size. The edit is kept by every later fit until Start over. Enter or Esc when done"""
	bl_idname = "faceoff.grab"
	bl_label = "Move the surface by hand"

	@classmethod
	def poll(cls, context):
		UI = _ui()
		if _state["on"]:                         # the button doubles as "Done": always allowed
			return True
		return not UI.busy() and not UI._state["pin_mode"] and G.poll_object_mode(cls, context)

	def invoke(self, context, event):
		UI = _ui()
		if _state["on"]:
			leave(context)                       # the button doubles as "Done"
			return {"FINISHED"}
		s = UI.session()
		if not s or not s.get("bind"):
			self.report({"ERROR"}, "Add photos first (step 2)")
			return {"CANCELLED"}
		enter(context)
		context.window_manager.modal_handler_add(self)
		return {"RUNNING_MODAL"}

	def modal(self, context, event):
		from bpy_extras import view3d_utils as V
		UI = _ui()
		if not _state["on"] or UI.busy() or not UI.session():
			leave(context)
			return {"FINISHED"}
		if event.type in {"RET", "NUMPAD_ENTER", "ESC"} and event.value == "PRESS":
			leave(context)
			return {"FINISHED"}
		live = _state["live"]
		if live is not None:
			area, region, rv3d = _state["where"]
			mouse = (event.mouse_x - region.x, event.mouse_y - region.y)
			if event.type == "MOUSEMOVE":
				s = UI.session()
				to = V.region_2d_to_location_3d(region, rv3d, mouse, Vector(E.to_world(s, live.point)))
				move(context, E.to_canon(s, np.array(to)) - live.point)
				_state["mouse"] = (area, mouse)
			elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
				release(context, op=self)
			return {"RUNNING_MODAL"}
		w = _view_under(context, event)
		if w is None:
			if _state["mouse"] is not None:
				_state["mouse"] = None
				_redraw(context)
			return {"PASS_THROUGH"}
		area, region, rv3d, mx, my = w
		if event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE", "LEFT_BRACKET", "RIGHT_BRACKET"} and not event.ctrl \
				and event.value in {"PRESS", "NOTHING"}:
			resize(context, 1.15 if event.type in {"WHEELUPMOUSE", "RIGHT_BRACKET"} else 1 / 1.15)
			return {"RUNNING_MODAL"}
		if event.type == "MOUSEMOVE":
			_state["mouse"] = (area, (mx, my))
			_redraw(context)
			return {"PASS_THROUGH"}
		if event.type == "LEFTMOUSE" and event.value == "PRESS":
			origin = V.region_2d_to_origin_3d(region, rv3d, (mx, my))
			direction = V.region_2d_to_vector_3d(region, rv3d, (mx, my))
			try:
				took = press(context, origin, direction)
			except ValueError as e:
				self.report({"ERROR"}, str(e))
				took = False
			if took:
				_state["where"] = (area, region, rv3d)
				return {"RUNNING_MODAL"}
			self.report({"INFO"}, "Press on the head itself to move it")
		return {"PASS_THROUGH"}


class FACEOFF_OT_grab_forget(bpy.types.Operator):
	"""Forget what was moved by hand with Grab, and fit the head again without it"""
	bl_idname = "faceoff.grab_forget"
	bl_label = "Face-Off: forget hand edits"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		UI = _ui()
		s = UI._state["session"]
		return not UI.busy() and bool(s and s.get("hand_edits"))

	def execute(self, context):
		UI = _ui()
		forget(UI.session())
		_state["bvh"] = None
		try:
			UI.fit(context)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return {"FINISHED"}


def ring_points(centre, radius, n=48):
	a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
	return [(centre[0] + radius * np.cos(t), centre[1] + radius * np.sin(t)) for t in a]


def draw():
	"""The grab's ring under the mouse (a draw handler of every 3D view)."""
	if not _state["on"] or _state["mouse"] is None:
		return
	context = bpy.context
	area, mouse = _state["mouse"]
	if context.area != area:
		return
	import gpu
	from bpy_extras import view3d_utils as V
	from gpu_extras.batch import batch_for_shader
	region, rv3d = context.region, context.region_data
	UI = _ui()
	s = UI.session()
	size = size_of(context)
	radius = None
	try:
		live = _state["live"]
		at = (live.point + live.offset) if live is not None else None
		if at is None and s:
			at = hit(s, V.region_2d_to_origin_3d(region, rv3d, mouse), V.region_2d_to_vector_3d(region, rv3d, mouse))
		if at is not None:
			side = rv3d.view_rotation @ Vector((1.0, 0.0, 0.0))
			at_w = Vector(E.to_world(s, at))      # the head may be scaled or stand beside another
			a = V.location_3d_to_region_2d(region, rv3d, at_w)
			b = V.location_3d_to_region_2d(region, rv3d, at_w + side * size * E.placement(s)[0])
			if a is not None and b is not None:
				radius = (b - a).length
	except Exception:
		radius = None
	on_head = radius is not None
	radius = radius if on_head else (_state["ring"] or 40.0)
	_state["ring"] = radius
	shader = gpu.shader.from_builtin("UNIFORM_COLOR")
	gpu.state.blend_set("ALPHA")
	gpu.state.line_width_set(2.0 if on_head else 1.0)
	shader.bind()
	shader.uniform_float("color", (1.0, 0.85, 0.1, 0.95) if on_head else (1.0, 1.0, 1.0, 0.4))
	batch_for_shader(shader, "LINE_LOOP", {"pos": ring_points(mouse, radius)}).draw(shader)
	gpu.state.line_width_set(1.0)
	gpu.state.blend_set("NONE")


@bpy.app.handlers.persistent
def _after_history(*_):
	_state.update(live=None, bvh=None)


CLASSES = (FACEOFF_OT_grab, FACEOFF_OT_grab_forget)
_HANDLERS = ("undo_post", "redo_post", "load_post")


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	if _state["handler"] is None:
		_state["handler"] = bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")
	for name in _HANDLERS:
		if _after_history not in getattr(bpy.app.handlers, name):
			getattr(bpy.app.handlers, name).append(_after_history)


def unregister():
	_state["on"] = False
	for name in _HANDLERS:
		if _after_history in getattr(bpy.app.handlers, name):
			getattr(bpy.app.handlers, name).remove(_after_history)
	if _state["handler"] is not None:
		bpy.types.SpaceView3D.draw_handler_remove(_state["handler"], "WINDOW")
		_state["handler"] = None
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
