# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off starting shape in the panel (P2-05): one box of the Better fit sub-panel (ui_fit.PARTS).

	Age, Weight, Muscle, Proportions     MakeHuman's own body controls, as far as they shape the head
	Guess from photos                    sets every slider from the photos' pins, then fits again
	Face (folded)                        twenty sliders: head, jaw, nose, mouth, eyes, brows, cheeks, ears
	Re-fit from the new starting shape   shown once a slider was moved after a fit; asks first, keeps the pins
	Plain head                           every slider back to 0

The sliders are the session's own (session["start"]["values"], see fit_start.py): the properties here read and
write the session directly and store it at once, which is what lets Blender's undo bring a slider back with the
head (P0-06). A moved slider shows on the head straight away, under the fitted shape; the fit itself is only
made again when the user says so. On a mesh that is not a built-in head the box says so and offers nothing.
"""
import bpy

from . import engine as E
from . import fit_start as FS
from . import guards as G
from . import start_shape as SS
from . import ui_text as T

GROUP_LABELS = {"head": "Head", "jaw": "Jaw and chin", "nose": "Nose", "mouth": "Mouth", "eyes": "Eyes", "brows": "Brows",
                "cheeks": "Cheeks", "forehead": "Forehead", "ears": "Ears"}
ASK = "Re-fit from the new starting shape? Pins are kept."


def _ui():
	from . import ui
	return ui


def _head(context=None):
	return getattr((context or bpy.context).scene, "faceoff_head", None)


def _get(name):
	def get(self):
		s = _ui().session()
		return float(FS.values(s).get(name, 0.0)) if s else 0.0
	return get


def _set(name):
	def set_(self, value):
		UI = _ui()
		if UI.busy():
			return
		s = UI.session()
		if not s:
			# a built-in head with no photo yet: the first slider moved makes its session (as the head list does,
			# ui_heads._current), so the head can be shaped before step 2. Never done while drawing.
			head = _head()
			if head is None or FS.kind_of(None, head) is None or abs(float(value)) < 1e-9:
				return
			s = UI.session(create_for=head)
		if not s or FS.kind_of(s) is None:
			return
		vals = FS.values(s)
		vals[name] = float(value)
		if not FS.set_values(s, vals, guessed=False):
			return
		E.apply(s)                          # the head shows it at once, under the fitted shape
		E.save(s)                           # stored at once, so the undo step of this change holds it
		bpy.context.scene.faceoff_status = "Starting shape changed." + (" Re-fit to use it." if FS.stale(s) else "")
	return set_


def _tip(sl):
	if sl.get("tip"):
		return sl["tip"]
	if sl["least"] < 0:
		return f"{sl['label']}: right of the middle for more, left for the opposite. 0 is the head as it comes"
	return f"{sl['label']}: 0 is the head as it comes"


def _properties():
	out = {}
	if not SS.available():
		return out
	for sl in SS.sliders(shown=True):
		out[sl["name"]] = bpy.props.FloatProperty(name=sl["label"], description=_tip(sl), min=sl["least"], max=sl["most"],
		                                          step=5, precision=2, subtype="FACTOR", get=_get(sl["name"]),
		                                          set=_set(sl["name"]))
	return out


FaceOffStart = type("FaceOffStart", (bpy.types.PropertyGroup,), {
	"__doc__": "The shape the fit starts from (the session's starting-shape sliders)",
	"__annotations__": _properties()})


def _poll(cls, context):
	UI = _ui()
	if UI.busy():
		cls.poll_message_set("Face-Off is still working. Wait for it to finish, or press Cancel.")
		return False
	if not G.poll_object_mode(cls, context):
		return False
	s = UI.session()
	if not s:
		head = _head(context)
		built_in = head is not None and FS.kind_of(None, head) is not None
		cls.poll_message_set("Add photos with a face first (step 2)." if built_in else FS.ONLY_BUILT_IN + ".")
		return False
	if FS.kind_of(s) is None:
		cls.poll_message_set(FS.ONLY_BUILT_IN + ".")
		return False
	return True


def _has_pins(s):
	return any(E.in_fit(v) for v in s.get("views") or [])


class FACEOFF_OT_start_guess(bpy.types.Operator):
	"""Set the starting-shape sliders from the photos already added, then fit again. The sliders move and can be adjusted afterwards"""
	bl_idname = "faceoff.start_guess"
	bl_label = "Face-Off: guess the starting shape"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		if not _poll(cls, context):
			return False
		if not _has_pins(_ui().session()):
			cls.poll_message_set("Add photos with a face first (step 2).")
			return False
		return True

	def execute(self, context):
		UI = _ui()
		if not G.refuse_unless_object_mode(self, context):
			return {"CANCELLED"}
		s = UI.session()
		from . import snapshots
		snapshots.auto(s, "before guess from photos")
		try:
			rep = FS.guess(s, log=E.log)
			E.reset_shape(s)                # the fit starts over from the guessed head; the pins are kept
			UI.fit(context)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		n = len(rep["values"])
		context.scene.faceoff_status = (f"Starting shape guessed from {len(rep['photos'])} photos ({n} sliders set). "
		                                + context.scene.faceoff_status)
		return {"FINISHED"}


class FACEOFF_OT_start_refit(bpy.types.Operator):
	"""Forget the fitted shape and fit again from the starting shape the sliders show (pins are kept)"""
	bl_idname = "faceoff.start_refit"
	bl_label = "Face-Off: re-fit from the new starting shape"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		return _poll(cls, context) and _ui().needs_fitted_photo(cls)

	def invoke(self, context, event):
		return context.window_manager.invoke_confirm(self, event, title="Re-fit?", message=ASK, confirm_text="Re-fit")

	def execute(self, context):
		UI = _ui()
		if not G.refuse_unless_object_mode(self, context):
			return {"CANCELLED"}
		s = UI.session()
		from . import head_model as HM
		from . import snapshots
		snapshots.auto(s, "before re-fit from the starting shape")
		try:
			HM.start_over(s)                # Start over, pins kept
			UI.fit(context)
		except RuntimeError as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		return {"FINISHED"}


class FACEOFF_OT_start_plain(bpy.types.Operator):
	"""Put every starting-shape slider back to 0: the head as it comes"""
	bl_idname = "faceoff.start_plain"
	bl_label = "Face-Off: plain starting shape"
	bl_options = {"REGISTER", "UNDO"}

	@classmethod
	def poll(cls, context):
		return _poll(cls, context)

	def execute(self, context):
		UI = _ui()
		s = UI.session()
		if FS.set_values(s, {}, guessed=False):
			E.apply(s)
		UI.refresh(context, "Starting shape: the plain head." + (" Re-fit to use it." if FS.stale(s) else ""))
		return {"FINISHED"}


class FACEOFF_OT_start_face(bpy.types.Operator):
	"""Begin from this face. Photos and pins are kept; a head that was fitted is fitted again from the new face"""
	bl_idname = "faceoff.start_face"
	bl_label = "Face-Off: starting face"
	bl_options = {"REGISTER", "UNDO"}
	face: bpy.props.StringProperty(options={"HIDDEN"})

	@classmethod
	def poll(cls, context):
		if _ui().busy():
			cls.poll_message_set("Face-Off is still working. Wait for it to finish, or press Cancel.")
			return False
		return G.poll_object_mode(cls, context) and FS.kind_of(None, _head(context)) is not None

	def execute(self, context):
		UI = _ui()
		if not G.refuse_unless_object_mode(self, context):
			return {"CANCELLED"}
		head = _head(context)
		s = UI.session(create_for=head)
		if not s or FS.kind_of(s) is None:
			self.report({"ERROR"}, FS.ONLY_BUILT_IN + ".")
			return {"CANCELLED"}
		label = SS.faces(FS.kind_of(s)).get(self.face)
		if label is None:
			self.report({"ERROR"}, "This head has no such starting face.")
			return {"CANCELLED"}
		if FS.face(s) == self.face and FS.values(s) == SS.face_values(FS.kind_of(s), self.face):
			return {"CANCELLED"}
		fitted = s.get("U") is not None
		if fitted:
			from . import snapshots
			snapshots.auto(s, "before another starting face")
		try:
			FS.set_face(s, self.face)
			if fitted:
				E.reset_shape(s)                # the fit starts over from the new face; the pins are kept
				UI.fit(context)
			else:
				E.apply(s)
		except (RuntimeError, ValueError) as e:
			self.report({"ERROR"}, str(e))
			return {"CANCELLED"}
		if fitted:
			context.scene.faceoff_status = f"{label}: fitted again. " + context.scene.faceoff_status
		else:
			UI.refresh(context, f"{label} chosen.")
		return {"FINISHED"}


def draw_faces(layout, session, head):
	"""Step 1: the starting faces of the head, the chosen one pressed. Nothing for a head that has only one."""
	kind = FS.kind_of(None, head)
	names = SS.faces(kind) if kind else {}
	if len(names) < 2:
		return
	layout.label(text="Start from the face nearer the person:")
	row = layout.row(align=True)
	for name, label in names.items():
		row.operator("faceoff.start_face", text=label, depress=FS.face(session) == name).face = name


def draw_before_session(layout, context, head):
	"""The box for a head that has no session yet (no photo added): the sliders already work, Guess waits for photos."""
	draw(layout, context, None, head)


def draw(layout, context, session, head=None):
	T.head_row(layout, "Starting shape", "USER", "start_shape")
	if not SS.available() or FS.kind_of(session, head if session is None else None) is None:
		layout.label(text=FS.ONLY_BUILT_IN, icon="INFO")
		return
	props = context.scene.faceoff_start
	vals = FS.values(session)
	col = layout.column(align=True)
	for sl in SS.sliders(shown=True):
		if sl["macro"]:
			col.prop(props, sl["name"], slider=True)
	layout.operator("faceoff.start_guess", text="Guess from photos", icon="OUTLINER_OB_CAMERA")
	if FS.stale(session):
		T.note(layout, "The fitted shape was made from another starting shape.", icon="ERROR", context=context, depth=2)
		layout.operator("faceoff.start_refit", text="Re-fit from the new starting shape", icon="FILE_REFRESH")
	box = layout.box()
	sc = context.scene
	row = box.row()
	row.prop(sc, "faceoff_start_face", text="Face", icon="TRIA_DOWN" if sc.faceoff_start_face else "TRIA_RIGHT", emboss=False)
	if sc.faceoff_start_face:
		for group in SS.groups():
			here = [sl for sl in SS.sliders(shown=True) if sl["group"] == group and not sl["macro"]]
			if not here:
				continue
			box.label(text=GROUP_LABELS.get(group, group.title()))
			col = box.column(align=True)
			for sl in here:
				col.prop(props, sl["name"], slider=True)
	hidden = [n for n in vals if SS.slider(n) and not SS.slider(n)["shown"]]
	if hidden:
		T.note(layout, f"The guess also set {len(hidden)} finer shapes that have no slider.", icon="INFO", context=context, depth=2)
	layout.operator("faceoff.start_plain", text="Plain head", icon="LOOP_BACK")


CLASSES = (FaceOffStart, FACEOFF_OT_start_guess, FACEOFF_OT_start_refit, FACEOFF_OT_start_plain, FACEOFF_OT_start_face)


def register():
	S = bpy.types.Scene
	S.faceoff_start = bpy.props.PointerProperty(type=FaceOffStart)
	S.faceoff_start_face = bpy.props.BoolProperty(name="Face", default=False,
	                                               description="Show the face sliders: head, jaw, nose, mouth, eyes, brows, cheeks and ears")


def unregister():
	S = bpy.types.Scene
	for name in ("faceoff_start", "faceoff_start_face"):
		if hasattr(S, name):
			delattr(S, name)
