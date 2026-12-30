# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Shared refusals in plain words (P1 gaps U5 and U6).

    object_mode_message(context)       None, or why the operator cannot run in Blender's current mode
    poll_object_mode(cls, context)     for an operator's poll(): False with the reason as the tooltip
    refuse_unless_object_mode(op, ctx) for execute(): reports the reason and returns False
    to_object_mode(context)            for operators Blender's own Add menu would also let work from Edit mode: switch
    topology_message(obj, what)        None, or why this mesh cannot take the operation (it is not a default head layout)
    creation_message(context)          None, or why Face-Off cannot add an object to this scene
    cannot_create(what, error)         the message for an object that could not be made after all

No Blender at import (bpy is imported inside the functions that need it), so the tests can run it with stand-in objects.
"""

MODE_NAMES = {
	"EDIT_MESH": "Edit", "EDIT_CURVE": "Edit", "EDIT_SURFACE": "Edit", "EDIT_TEXT": "Edit", "EDIT_ARMATURE": "Edit",
	"EDIT_METABALL": "Edit", "EDIT_LATTICE": "Edit", "EDIT_GREASE_PENCIL": "Edit", "EDIT_POINT_CLOUD": "Edit",
	"EDIT_CURVES": "Edit", "POSE": "Pose", "SCULPT": "Sculpt", "PAINT_WEIGHT": "Weight Paint",
	"PAINT_VERTEX": "Vertex Paint", "PAINT_TEXTURE": "Texture Paint", "PARTICLE": "Particle Edit",
	"SCULPT_CURVES": "Sculpt", "PAINT_GREASE_PENCIL": "Draw", "SCULPT_GREASE_PENCIL": "Sculpt",
	"WEIGHT_GREASE_PENCIL": "Weight Paint", "VERTEX_GREASE_PENCIL": "Vertex Paint",
}


def mode_name(mode):
	"""'Edit', 'Sculpt' and so on, for Blender's mode code (an unknown code is shown tidied up)."""
	return MODE_NAMES.get(mode) or str(mode).replace("_", " ").title()


def _mode_of(context):
	mode = getattr(context, "mode", None)
	return mode if isinstance(mode, str) and mode else "OBJECT"


def object_mode_message(context):
	"""None when Blender is in Object mode, else a sentence that says what is wrong and what to do."""
	mode = _mode_of(context)
	if mode == "OBJECT":
		return None
	return f"Blender is in {mode_name(mode)} mode. Switch to Object mode first (Tab, or the mode menu in the 3D view)."


def poll_object_mode(cls, context):
	"""True in Object mode; else False, with the reason as the button's tooltip."""
	msg = object_mode_message(context)
	if msg is None:
		return True
	try:
		cls.poll_message_set(msg)
	except (AttributeError, RuntimeError):
		pass
	return False


def refuse_unless_object_mode(op, context):
	"""For execute(): True in Object mode; else the reason is reported as an error and False returned (the caller
	then returns {"CANCELLED"}). A script that skips poll() gets the same message."""
	msg = object_mode_message(context)
	if msg is None:
		return True
	op.report({"ERROR"}, msg)
	return False


def to_object_mode(context):
	"""Go to Object mode the way Blender's own Add menu does when it is used from Edit mode. Returns True when
	Blender is in Object mode afterwards."""
	if object_mode_message(context) is None:
		return True
	try:
		import bpy
		if context.view_layer.objects.active is None:
			return False
		bpy.ops.object.mode_set(mode="OBJECT")
	except (ImportError, RuntimeError, AttributeError):
		return False
	return object_mode_message(context) is None or _mode_of(context) == "OBJECT"


def leave_mode_message(context):
	"""None when Blender is in Object mode, or could be put there (to_object_mode); else a sentence for the operator
	to report. Adding a head went ahead in Edit or Sculpt mode when the switch had failed (nothing active to switch
	with), and the new head then arrived in a scene that was still in that mode."""
	if to_object_mode(context):
		return None
	return (f"Blender is in {mode_name(_mode_of(context))} mode and could not be switched to Object mode. "
	        "Switch to Object mode yourself (Tab, or the mode menu in the 3D view), then try again.")


# ---------------------------------------------------------------- topology (U6)
def default_topologies():
	"""{kind: (vertices, edges, polygons, corners)} of the default heads."""
	from . import blendshapes
	return dict(blendshapes.DEFAULT_TOPOLOGY)


def topology_message(obj, what, allowed=None):
	"""None when `obj` is a mesh with the layout of one of Face-Off's default heads (marked as one, or with exactly
	the numbers of vertices, edges, faces and corners of one); else a sentence saying why `what` cannot be done to
	it. `allowed` replaces the default heads' numbers (for the tests)."""
	if obj is None or getattr(obj, "type", None) != "MESH":
		return f"Cannot {what}: there is no head mesh. Choose one in step 1."
	try:
		if obj.get("faceoff_default_head") or obj.get("facefit_default_head"):
			return None
		me = obj.data
		counts = (len(me.vertices), len(me.edges), len(me.polygons), len(me.loops))
	except (AttributeError, TypeError, ReferenceError):
		return f"Cannot {what}: this mesh cannot be read."
	table = allowed if allowed is not None else default_topologies()
	if counts in set(table.values()):
		return None
	return (f"Cannot {what}: this mesh ({counts[0]} vertices, {counts[2]} faces) is not joined up like one of "
	        "Face-Off's default heads. Use Male or Female (step 1), or a copy of one of them.")


def refuse_wrong_topology(op, obj, what):
	"""For execute(): True for a head of a default layout; else report why not and return False."""
	msg = topology_message(obj, what)
	if msg is None:
		return True
	op.report({"ERROR"}, msg)
	return False


# ---------------------------------------------------------------- cannot create an object (U6)
def creation_message(context):
	"""None when an object can be added to this scene, else why not (a scene or a collection linked from another
	file cannot be changed)."""
	scene = getattr(context, "scene", None)
	if scene is None:
		return "There is no scene to add the head to."
	if getattr(scene, "library", None) is not None:
		return "Cannot add objects: this scene is linked from another file and cannot be changed. Make it local first (Object > Relations > Make Local), or use a scene of this file."
	root = getattr(scene, "collection", None)
	if root is not None and getattr(root, "library", None) is not None:
		return "Cannot add objects: the scene's collection is linked from another file and cannot be changed."
	return None


def cannot_create(what, error):
	"""The message for an object that could not be made after all. `error` is the exception Blender raised; its
	text is kept short and never shown as a Python error."""
	text = str(error).strip().splitlines()[0] if str(error).strip() else ""
	text = text.replace("Error: ", "")[:120]
	why = f" ({text})" if text and not any(w in text for w in ("Traceback", "Error", "line ")) else ""
	return f"Cannot create {what}{why}. Nothing was changed; check that the scene can be edited and that there is disk space, then try again."
