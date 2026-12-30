# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Putting animation on the head and taking it off again (P4-05), inside Blender.

    apply_track(head, track, ...)   a Track (anim_io.py) becomes keys on the head's ARKit shapes, with the rules
                                    the Load CSV button always had: the action is named after the file, keys start at
                                    the current frame, a file with timecodes keys at seconds x the scene's rate and one
                                    without keys one row per frame, keys inside the loaded span are cleared first,
                                    shapes the file lacks get a zero key at each end, the timeline is extended and the
                                    columns that were not read are reported. Head rotation (when asked) keys the
                                    head's turn pivot (below).
    load_file(head, path, ...)      read_any + apply_track, with the errors as blendshapes.BlendshapeError
    track_from_head(head, fps)      the head's current action as a Track at a steady rate
    save_csv(head, path, fps)       that Track in Live Link Face's layout
    describe(report)                the sentence the panel shows after a load (every ignored column is named)

    ensure_turn(head)               the head's turn pivot: an empty at the top of the neck that the head and everything
                                    on it (eyes, lashes, brows, hair) turn about. Head rotation is keyed on the pivot,
                                    never on the head itself, whose origin is on the floor.
    turn_object(head)               that empty, or None when the head has never been turned
    clear_turn(head)                the head upright again, the pivot's animation unlinked
    turn_paused(head)               `with` block: the head stands at rest inside it, whatever the animation says

Keys are written in bulk with linear interpolation (the file's numbers are the curve; Blender's default Bezier would
overshoot between dense keys).

The turn pivot. A head turns about the top of the neck, not about the floor between its feet. The head object's origin
is on the floor, so its own rotation swung the face by 13 to 20 cm for a nod of a few degrees. The pivot is an empty
placed between the ears and 25 mm below them (about where the skull sits on the spine); the head and its followers each
get a Child Of constraint ("FaceOff Head Turn") to it, set so that nothing moves while the pivot is not turned. Yaw is
the pivot's Z rotation, pitch its X, roll its Y. The objects' own places, parents and rotations are not touched, so the
eyes' look constraints and drivers go on working and turn with the head.
"""
import contextlib
import os

import bpy
import numpy as np

from . import anim_io as IO
from . import blendshapes as B

REST_KEY = "faceoff_rest_rot"           # files made before the turn pivot: the head's own rotation was keyed, on top of this
TURN = "FaceOff Head Turn"              # the Child Of constraint on the head and on each follower
PIVOT_KEY = "faceoff_turn_pivot"        # on the head: the name of its pivot empty
PIVOT_BELOW_EARS = 0.025                # metres: the top of the neck sits about this far under the ear holes


def scene_fps(scene):
	return scene.render.fps / (scene.render.fps_base or 1.0)


def _rest_rotation(head):
	"""Only for animation made before the turn pivot (the head's own rotation keyed on top of its rest rotation)."""
	if REST_KEY not in head:
		return np.array(head.rotation_euler, float)
	return np.array(head[REST_KEY], float)


def rotation_to_euler(rest, head_rot):
	"""Yaw, pitch, roll (radians, (rows, 3)) to Euler X, Y, Z: pitch about X, roll about Y, yaw about Z, added to `rest`
	(zeros for the turn pivot)."""
	h = np.asarray(head_rot, float)
	return np.stack([rest[0] + h[:, 1], rest[1] + h[:, 2], rest[2] + h[:, 0]], 1)


def euler_to_rotation(rest, euler):
	e = np.asarray(euler, float) - np.asarray(rest)[None, :]
	return np.stack([e[:, 2], e[:, 0], e[:, 1]], 1)


# ---------------------------------------------------------------- the turn pivot
def _rest_points(head):
	"""The head's vertices where they stand with no turn (the fitted shape when there is one), world coordinates."""
	from . import engine as E
	me = head.data
	co = np.empty(len(me.vertices) * 3)
	k = me.shape_keys
	src = (k.key_blocks.get(E.KEY) or k.reference_key) if k is not None else None
	(src.data if src is not None else me.vertices).foreach_get("co", co)
	M = np.array(head.matrix_basis)
	return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def pivot_point(head):
	"""Where the head turns: midway between the ears and PIVOT_BELOW_EARS under them (world, metres). The ears are the
	widest part of the head in the band from 6 to 20 cm under its top (above the neck and shoulders of a bust or body)."""
	X = _rest_points(head)
	k = float(head.get("faceoff_scale") or 1.0)
	top = X[:, 2].max()
	band = X[(X[:, 2] < top - 0.06 * k) & (X[:, 2] > top - 0.20 * k)]
	if len(band) < 8:
		return np.array([X[:, 0].mean(), X[:, 1].mean(), top - 0.15 * k])
	mid = 0.5 * (band[:, 0].min() + band[:, 0].max())
	half = 0.5 * (band[:, 0].max() - band[:, 0].min())
	sides = [band[(band[:, 0] - mid) * sg > 0.93 * half] for sg in (1.0, -1.0)]
	if any(len(e) == 0 for e in sides):
		return np.array([mid, band[:, 1].mean(), top - 0.15 * k])
	ears = np.array([e.mean(0) for e in sides])
	return np.array([ears[:, 0].mean(), ears[:, 1].mean(), ears[:, 2].mean() - PIVOT_BELOW_EARS * k])


def turn_object(head):
	"""The head's turn pivot (an empty), or None."""
	ob = bpy.data.objects.get(head.get(PIVOT_KEY) or "")
	return ob if ob is not None and ob.type == "EMPTY" else None


def turning(head):
	"""The objects that turn with the head: the head and everything on it (eyes, lashes, brows, hair)."""
	from . import engine as E
	return [head] + [bpy.data.objects[n] for n in E.guess_followers(head) if n in bpy.data.objects]


def ensure_turn(head):
	"""Make (or bring up to date) the head's turn pivot and the constraints that hang the head and its followers on it.
	Nothing moves: a pivot that is not turned leaves every object exactly where it was. Returns the pivot."""
	from mathutils import Matrix
	with turn_paused(head):                           # guess_followers measures the objects where they stand: at rest
		objs = turning(head)
	piv = turn_object(head)
	p = pivot_point(head)
	if piv is None:
		piv = bpy.data.objects.new(f"{head.name}_TurnPivot", None)
		piv.empty_display_type, piv.empty_display_size = "PLAIN_AXES", 0.03
		for c in (head.users_collection or [bpy.context.scene.collection]):
			c.objects.link(piv)
		head[PIVOT_KEY] = piv.name
		if head.get("faceoff_head_id") is not None:
			piv["faceoff_head_id"] = head["faceoff_head_id"]
	piv.rotation_mode = "XYZ"
	piv.location = p.tolist()
	inv = Matrix.Translation((-p).tolist())           # the pivot's own place taken off again: no turn, no change
	for ob in objs:
		c = ob.constraints.get(TURN)
		if c is None:
			c = ob.constraints.new("CHILD_OF")
			c.name = TURN
			ob.constraints.move(len(ob.constraints) - 1, 0)      # before a look constraint: the eye aims from where the head put it
		c.target = piv
		c.inverse_matrix = inv
	return piv


def clear_turn(head, remove=False):
	"""Stand the head upright: the pivot loses its animation and its turn. remove=True also takes the pivot and the
	constraints away. Returns True when there was a pivot."""
	piv = turn_object(head)
	if piv is None:
		return False
	if piv.animation_data is not None:
		piv.animation_data.action = None
	piv.rotation_euler = (0.0, 0.0, 0.0)
	if remove:
		for ob in bpy.data.objects:
			c = ob.constraints.get(TURN)
			if c is not None and c.target == piv:
				ob.constraints.remove(c)
		bpy.data.objects.remove(piv, do_unlink=True)
		if PIVOT_KEY in head:
			del head[PIVOT_KEY]
	return True


def is_turned(head):
	"""Whether the head stands turned right now (an animation or live drive poses it)."""
	piv = turn_object(head)
	return piv is not None and max(abs(a) for a in piv.rotation_euler) > 1e-7


@contextlib.contextmanager
def turn_paused(head):
	"""Inside the block the head and its followers stand at rest (the turn constraints are muted), whatever the
	animation says: for code that measures, fits or bakes the head where it stands."""
	piv = turn_object(head)
	held = []
	if piv is not None:
		for ob in bpy.data.objects:
			c = ob.constraints.get(TURN)
			if c is not None and c.target == piv and not c.mute:
				c.mute = True
				held.append(c)
		if held:
			bpy.context.view_layer.update()
	try:
		yield
	finally:
		for c in held:
			c.mute = False
		if held:
			bpy.context.view_layer.update()


def parts(head):
	"""The objects that move with the head: eyes, eyebrows and the like (small objects beside the head), not hair."""
	from . import engine as E
	return [bpy.data.objects[n] for n in E.guess_followers(head) if "hair" not in n.lower()]


def part_names(ob):
	"""The ARKit shapes this part carries (the eyes carry eyeLook*, the brows brow*)."""
	k = ob.data.shape_keys if ob.type == "MESH" else None
	return [n for n in IO.ARKIT_52 if k is not None and n in k.key_blocks]


def _fcurve(act, owner, path, index=0):
	return act.fcurve_ensure_for_datablock(owner, path, index=index)


def _set_keys(fc, frames, values, lo, hi):
	"""Remove the keys of `fc` between frames lo and hi, then add (frame, value) keys, linear."""
	kp = fc.keyframe_points
	for i in range(len(kp) - 1, -1, -1):
		if lo - 1e-6 <= kp[i].co[0] <= hi + 1e-6:
			kp.remove(kp[i], fast=True)
	n0, m = len(kp), len(frames)
	kp.add(m)
	co = np.empty((n0 + m) * 2)
	kp.foreach_get("co", co)
	co = co.reshape(-1, 2)
	co[n0:, 0] = frames
	co[n0:, 1] = values
	kp.foreach_set("co", co.ravel())
	for i in range(n0, n0 + m):
		kp[i].interpolation = "LINEAR"
	fc.update()


def _action_for(owner, name, replace_example=True):
	ad = owner.animation_data or owner.animation_data_create()
	if ad.action is None or (replace_example and ad.action.name == B.EXAMPLE_ACTION):
		old = bpy.data.actions.get(name)
		if old is not None and old.users == 0:       # an earlier action of this name nobody uses: take its name back
			bpy.data.actions.remove(old)
		ad.action = bpy.data.actions.new(name)
	return ad.action


def apply_track(head, track, head_rotation=False, eye_rotation=False, start=None, scene=None, action_name=None,
                simplify=0.0, new_action=False):
	"""Key the track on the head. Returns a report dictionary (see describe)."""
	scene = scene or bpy.context.scene
	names = B.present(head)
	if not names:
		raise B.BlendshapeError("The head has no ARKit shapes. Create them first.")
	if track.rows == 0:
		raise B.BlendshapeError("The file has no frames.")
	from . import personal_shapes as PS
	PS._dark_mouth(head)                 # an animated jaw opens: the inside of the mouth is dark, not the lit back of the head
	sfps = scene_fps(scene)
	start = scene.frame_current if start is None else start
	frames = start + (track.times * sfps if track.times is not None else np.arange(track.rows, dtype=float))
	first, last = float(frames[0]), float(frames[-1])
	k = head.data.shape_keys
	label = action_name or os.path.splitext(os.path.basename(track.source or "animation"))[0] or "animation"
	if new_action and k.animation_data is not None:
		k.animation_data.action = None
	act = _action_for(k, label)
	have = {n: j for j, n in enumerate(track.names)}
	recognised = [n for n in names if n in have]
	not_on_head = [n for n in track.names if n not in names]
	zero_keyed = [n for n in names if n not in have]
	def key_shapes(act, key, names_here):
		for n in names_here:
			fc = _fcurve(act, key, f'key_blocks["{n}"].value')
			if n in have:
				y = np.clip(track.values[:, have[n]], 0.0, 1.0)
				idx = IO.simplify_indices(frames, y, simplify) if simplify else np.arange(len(frames))
				_set_keys(fc, frames[idx], y[idx], first, last)
			else:
				ends = [first] if last == first else [first, last]
				_set_keys(fc, ends, [0.0] * len(ends), first, last)

	key_shapes(act, k, names)
	for ob in parts(head):          # eyes and eyebrows have their own shapes under the same names
		own = [n for n in part_names(ob) if n not in names or ob.data.shape_keys is not k]
		if own:
			if new_action and ob.data.shape_keys.animation_data is not None:
				ob.data.shape_keys.animation_data.action = None
			key_shapes(_action_for(ob.data.shape_keys, f"{label} {ob.name}"), ob.data.shape_keys, own)
	ignored = list(track.ignored)
	used_rot = False
	if head_rotation and track.head_rot is not None:
		piv = ensure_turn(head)                       # the head turns about the top of its neck, not about its origin
		eul = rotation_to_euler(np.zeros(3), track.head_rot)
		if new_action and piv.animation_data is not None:
			piv.animation_data.action = None
		oact = _action_for(piv, f"{label} {piv.name}", replace_example=False)
		for axis in range(3):
			y = eul[:, axis]
			idx = IO.simplify_indices(frames, y, simplify * 0.1) if simplify else np.arange(len(frames))
			_set_keys(_fcurve(oact, piv, "rotation_euler", axis), frames[idx], y[idx], first, last)
		used_rot = True
	elif head_rotation:
		ignored.append("(this file has no head rotation)")
	for c in track.rot_columns:
		if used_rot and c in IO.HEAD_COLUMNS:
			continue
		ignored.append(c)
	if eye_rotation and track.eye_rot is not None:
		ignored.append("(eye rotation needs movable eyes; the eyeLook shapes carry the eye movement)")
	scene.frame_end = max(scene.frame_end, int(np.ceil(last)))
	scene.frame_set(int(np.floor(start)))
	return {"frames": track.rows, "first": first, "last": last, "fps": sfps, "source_fps": track.fps or sfps,
	        "recognised": sorted(recognised), "ignored": ignored, "zero_keyed": zero_keyed, "not_on_head": not_on_head,
	        "action": act.name, "head_rotation": used_rot, "notes": list(track.notes),
	        "keys": int(sum(len(fc.keyframe_points) for fc in B._fcurves(act)))}


def load_file(head, path, start=None, scene=None, head_rotation=False, eye_rotation=False, start_at_current=True):
	"""Read an animation file and key it on the head."""
	scene = scene or bpy.context.scene
	try:
		track = IO.read_any(path)
	except IO.AnimError as e:
		raise B.BlendshapeError(str(e)) from None
	except OSError as e:
		raise B.BlendshapeError(f"Cannot open the file: {e}") from None
	if start is None:
		start = scene.frame_current if start_at_current else scene.frame_start
	return apply_track(head, track, head_rotation, eye_rotation, start, scene)


def describe(rep):
	"""'Loaded 52 shapes, 1,812 frames at 60 fps; ignored: HeadYaw, ...'"""
	fps = rep.get("source_fps") or rep.get("fps")
	fps = f"{fps:g}"
	text = f"Loaded {len(rep['recognised']) + len(rep['zero_keyed'])} shapes, {rep['frames']:,} frames at {fps} fps"
	if rep["zero_keyed"]:
		text += f" ({len(rep['zero_keyed'])} not in the file, set to 0)"
	if rep["ignored"]:
		text += "; ignored: " + ", ".join(rep["ignored"])        # the whole list: the panel wraps it over several lines
	return text + "."


# ---------------------------------------------------------------- reading the head's action back
def _action_curves(owner):
	ad = getattr(owner, "animation_data", None)
	if ad is None or ad.action is None:
		return {}
	return {(fc.data_path, fc.array_index): fc for fc in B._fcurves(ad.action)}


def key_range(head):
	"""(first frame, last frame) of the head's ARKit and rotation keys, or None."""
	lo, hi = [], []
	for owner in (head.data.shape_keys, turn_object(head), head):
		for (path, _), fc in _action_curves(owner).items():
			if (path.startswith('key_blocks["') and path.endswith('"].value')) or path == "rotation_euler":
				pts = [p.co[0] for p in fc.keyframe_points]
				if pts:
					lo.append(min(pts))
					hi.append(max(pts))
	return (min(lo), max(hi)) if lo else None


def track_from_head(head, fps=IO.LIVELINK_FPS, scene=None):
	"""The head's animation as a Track at a steady `fps`: every ARKit shape (animated or at its current value) and,
	when the head has rotation keys, its rotation. Raises BlendshapeError when there is nothing animated."""
	scene = scene or bpy.context.scene
	rng = key_range(head)
	if rng is None:
		raise B.BlendshapeError("There is no animation on the head to save.")
	sfps = scene_fps(scene)
	n = int(np.floor((rng[1] - rng[0]) / sfps * fps + 1e-6)) + 1
	t = np.arange(n) / float(fps)
	frames = rng[0] + t * sfps
	k = head.data.shape_keys
	names = B.present(head)
	curves = _action_curves(k)
	vals = np.zeros((n, len(names)))
	for j, nm in enumerate(names):
		fc = curves.get((f'key_blocks["{nm}"].value', 0))
		vals[:, j] = [fc.evaluate(f) for f in frames] if fc is not None else k.key_blocks[nm].value
	rot = None
	oc = _action_curves(turn_object(head))
	rest = np.zeros(3)
	if not any(("rotation_euler", a) in oc for a in range(3)):      # a file from before the turn pivot: the head's own rotation
		oc = _action_curves(head)
		rest = _rest_rotation(head)
	if any(("rotation_euler", a) in oc for a in range(3)):
		eul = np.zeros((n, 3))
		for a in range(3):
			fc = oc.get(("rotation_euler", a))
			eul[:, a] = [fc.evaluate(f) for f in frames] if fc is not None else rest[a]
		rot = euler_to_rotation(rest, eul)
	return IO.Track(names, np.clip(vals, 0, 1), t, rot, None, float(fps), [], [], [], "")


def save_csv(head, path, fps=IO.LIVELINK_FPS, scene=None):
	"""Write the head's animation as a Live Link Face CSV. Returns the number of rows."""
	tr = track_from_head(head, fps, scene)
	return IO.write_livelink_csv(tr, path, fps)
