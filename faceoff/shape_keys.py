# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Removing shape keys and their drivers without leaving Blender's dependency graph behind.

Blender 5.0's Object.shape_key_remove() frees the drivers of the key it removes (BKE_object_shapekey_remove calls
BKE_animdata_drivers_remove_for_rna_struct) but does not tell the dependency graph that its relations changed
(rna_Object_shape_key_remove tags the object's geometry only; shape_key_add, driver_add, driver_remove and
drivers.remove all do tag the relations). The graph then still holds a node for every driver the key block had,
each with the driver's number in the list and a pointer to the driver that has just been freed. The next time the
scene is evaluated (a redraw, view_layer.update(), which every bpy.ops call starts with) those nodes run:
BKE_animsys_eval_driver reads past the shorter list or through the freed pointer. Blender then prints "Code
marked as unreachable has been executed" (anim_sys.cc:4244) or ends with EXCEPTION_ACCESS_VIOLATION in
BKE_animsys_eval_driver, depending on what the freed memory holds by then: seen after a fit (the eye parts drop
the shape keys that no longer move the lid rim, each of which copies the head's key through a driver), in about
one run in four of the model settings test and three in four of the windowed pin test.

So every shape key of Face-Off's goes through remove_key(), and every wholesale removal through clear_keys():
the drivers are taken off first, through calls that do tell the graph, and only then the key.

    remove_key(ob, kb)          one shape key, its drivers first
    clear_keys(ob)              every shape key of the object, the drivers of the key datablock first
    remove_drivers(owner, ...)  drivers of a datablock by path; the datablock is tagged so its evaluated copy follows
"""
import bpy


def _escaped(name):
	try:
		return bpy.utils.escape_identifier(name)
	except (AttributeError, TypeError):
		return name.replace("\\", "\\\\").replace('"', '\\"')


def key_prefixes(name):
	"""The starts of the data paths that belong to the shape key of this name (its value, its slider ends, ...)."""
	return tuple({f'key_blocks["{name}"]', f'key_blocks["{_escaped(name)}"]'})


def _tag(owner):
	try:
		owner.update_tag()
	except (AttributeError, ReferenceError, RuntimeError, TypeError):
		pass


def remove_drivers(owner, wanted=None):
	"""Remove the drivers of this datablock (an object, a shape key datablock) whose F-curve `wanted` accepts (all
	of them with None). Each is removed through ID.driver_remove, which tells the dependency graph both that its
	relations changed and that the datablock's animation did; one that cannot be removed that way goes through
	drivers.remove, and the datablock is tagged by hand. Returns how many were removed."""
	ad = getattr(owner, "animation_data", None)
	if ad is None:
		return 0
	gone = [(fc.data_path, fc.array_index) for fc in ad.drivers if wanted is None or wanted(fc)]
	n = 0
	for path, index in gone:
		done = False
		try:
			done = bool(owner.driver_remove(path, index))
		except (TypeError, RuntimeError, ValueError):
			done = False
		if not done:
			try:
				done = bool(owner.driver_remove(path))
			except (TypeError, RuntimeError, ValueError):
				done = False
		if not done:
			ad = owner.animation_data
			for fc in ([fc for fc in ad.drivers if fc.data_path == path and fc.array_index == index] if ad else ()):
				ad.drivers.remove(fc)
				done = True
		n += int(done)
	if n:
		_tag(owner)
	return n


def remove_key(ob, kb):
	"""Remove one shape key of a mesh object. Its drivers are removed first (remove_drivers), so Blender's own
	removal finds none to free behind the dependency graph's back. Returns False when the object has no keys."""
	keys = ob.data.shape_keys if ob is not None and ob.data is not None else None
	if keys is None or kb is None:
		return False
	prefixes = key_prefixes(kb.name)
	remove_drivers(keys, lambda fc: fc.data_path.startswith(prefixes))
	ob.shape_key_remove(kb)
	keys = ob.data.shape_keys             # the datablock itself goes with its last key
	if keys is not None:
		_tag(keys)
	return True


def clear_keys(ob):
	"""Remove every shape key of a mesh object (Object.shape_key_clear), the key datablock's drivers first."""
	keys = ob.data.shape_keys if ob is not None and ob.data is not None else None
	if keys is None:
		return False
	remove_drivers(keys)
	ob.shape_key_clear()
	return True
