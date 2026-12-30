# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Where the eyes look (P9-04), inside Blender.

The eyeballs are separate objects with their origin at the rotation centre, so everything here works on the
objects themselves; when a face rig exists (Phase 8) the same constraints and drivers move to its eye bones.

    MODES                          straight (two sliders), target (an empty), camera, arkit (the head's eyeLook values)
    set_look_mode(session, mode)   exactly one mode is active; the others' constraints and drivers are removed
    set_straight(session, yaw, pitch)   degrees; yaw is positive to the character's left, pitch upwards
    set_lids_follow(session, on)   the lid part of the eight eyeLook shapes follows the eyeballs
    ensure_target(session)         the empty FaceOff_LookTarget, one metre in front of the eyes when first made
    remove_look(session)           take every constraint and driver of this module off again
    pose_keys(yaw, pitch, side)    the eyeLook values that go with an eyeball turn (what the lid drivers compute)
    aim(session)                   {"L": (yaw, pitch), "R": ...}: where the eyeballs really point, after constraints
    test_look(session)             the clearance of the lids at every limit, lids following

Direction of the drivers: in "arkit" mode the head's eyeLook values turn the eyeballs (what animation import and
value-driven use need: the same behaviour as a head whose eyes are part of the mesh). In every other mode the
eyeballs lead and, with "lids follow", their turn sets the eyeLook values. Never both, so there is no loop.
Drivers use plain expressions only (no Python functions), so they run with "Auto Run Python Scripts" off.
"""
import math

import bpy
import numpy as np

from . import eyes as EY
from . import shape_keys as SK

MODES = (("straight", "Straight ahead", "Both eyes parallel, set by the two sliders"),
         ("camera", "Camera", "Both eyes look at the scene camera"),
         ("target", "Target", "Both eyes look at the empty FaceOff_LookTarget, which you can move"),
         ("arkit", "ARKit values", "The head's eyeLook shape values turn the eyes (for animation and capture)"))
TARGET = "FaceOff_LookTarget"
TRACK, LIMIT = "FaceOff Look", "FaceOff Look Limit"
KAPPA_DEG = 0.0                     # outward turn per eye to add if aimed eyes read as cross-eyed (see RESEARCH.md 6)
DEG = 57.29577951308232


def look(session):
	return EY.block(session)["look"]


def clamp(yaw, pitch):
	L = EY.LIMITS
	return (float(np.clip(yaw, -L["out"], L["out"])), float(np.clip(pitch, -L["down"], L["up"])))


def pose_keys(yaw, pitch, side):
	"""{eyeLook key: value} for an eyeball turned by yaw (to the character's left) and pitch (up), degrees."""
	n, K = EY.SIDE_NAME[side], EY.KEY_ANGLE
	out_deg = EY.SIGN[side] * yaw             # positive: away from the nose
	c = lambda v: float(min(max(v, 0.0), 1.0))      # noqa: E731
	return {"eyeLookOut" + n: c(out_deg / K["Out"]), "eyeLookIn" + n: c(-out_deg / K["In"]),
	        "eyeLookUp" + n: c(pitch / K["Up"]), "eyeLookDown" + n: c(-pitch / K["Down"])}


def _balls(session):
	return {s: EY.find(session, "ball_" + s) for s in EY.SIDES}


def _rig(session):
	"""The face skeleton when it has eye bones (Phase 8), else None."""
	from . import rig
	arm = rig.find(session)
	return arm if arm is not None and "eye_l" in arm.pose.bones and "eye_r" in arm.pose.bones else None


def _bone(arm, side):
	return arm.pose.bones["eye_" + side.lower()]


def _head_keys(session):
	head = bpy.data.objects.get(session["head"])
	return head.data.shape_keys if head is not None and head.data.shape_keys else None


# ---------------------------------------------------------------- taking things off
def _remove_object_look(ob):
	for c in [c for c in ob.constraints if c.name in (TRACK, LIMIT)]:
		ob.constraints.remove(c)
	SK.remove_drivers(ob, lambda fc: fc.data_path == "rotation_euler")


def _remove_lid_drivers(keys):
	if keys is None or keys.animation_data is None:
		return 0
	paths = {f'key_blocks["{k}"].value' for k in EY.LOOK_KEYS}
	return SK.remove_drivers(keys, lambda fc: fc.data_path in paths)


def remove_look(session, reset=True):
	"""Take off every look constraint and driver (eyeballs and lids). With reset, the eyeLook values go to 0."""
	for ob in _balls(session).values():
		if ob is not None:
			_remove_object_look(ob)
	arm = _rig(session)
	if arm is not None:
		for side in EY.SIDES:
			pb = _bone(arm, side)
			for c in [c for c in pb.constraints if c.name in (TRACK, LIMIT)]:
				pb.constraints.remove(c)
			path = f'pose.bones["{pb.name}"].rotation_euler'
			SK.remove_drivers(arm, lambda fc: fc.data_path == path)
			pb.rotation_mode, pb.rotation_euler = "XYZ", (0.0, 0.0, 0.0)
	keys = _head_keys(session)
	if _remove_lid_drivers(keys) and reset:
		for k in EY.LOOK_KEYS:
			if k in keys.key_blocks:
				keys.key_blocks[k].value = 0.0


def leftovers(session):
	"""How many look constraints and drivers exist now: {"constraints", "eye_drivers", "lid_drivers"}."""
	out = {"constraints": 0, "eye_drivers": 0, "lid_drivers": 0}
	for ob in _balls(session).values():
		if ob is None:
			continue
		out["constraints"] += sum(1 for c in ob.constraints if c.name in (TRACK, LIMIT))
		if ob.animation_data:
			out["eye_drivers"] += sum(1 for fc in ob.animation_data.drivers if fc.data_path == "rotation_euler")
	arm = _rig(session)
	if arm is not None:
		for side in EY.SIDES:
			pb = _bone(arm, side)
			out["constraints"] += sum(1 for c in pb.constraints if c.name in (TRACK, LIMIT))
			if arm.animation_data:
				path = f'pose.bones["{pb.name}"].rotation_euler'
				out["eye_drivers"] += sum(1 for fc in arm.animation_data.drivers if fc.data_path == path)
	keys = _head_keys(session)
	if keys is not None and keys.animation_data is not None:
		paths = {f'key_blocks["{k}"].value' for k in EY.LOOK_KEYS}
		out["lid_drivers"] = sum(1 for fc in keys.animation_data.drivers if fc.data_path in paths)
	return out


# ---------------------------------------------------------------- the target
def eyes_middle(session):
	"""The point between the two eye centres, in the scene (with the head's scale), and that scale."""
	head = bpy.data.objects[session["head"]]
	seat = EY.block(session).get("seat")
	if not seat:
		return None, 1.0
	k, pivot = EY._scale_of(head)
	c = 0.5 * (np.array(seat["L"]["centre"]) + np.array(seat["R"]["centre"]))
	return pivot + k * (c - pivot) + EY._E().home_offset(head), k      # a head beside another stands further along


def ensure_target(session, place=False):
	"""The look target: an empty that belongs to the head (a follower). Placed one metre in front of the eyes
	when it is made, or again with place=True."""
	ob = EY.find(session, "look_target")
	new = ob is None
	if new:
		ob = bpy.data.objects.new(TARGET, None)
		ob.empty_display_type = "SPHERE"
		ob.empty_display_size = 0.02
		head = bpy.data.objects[session["head"]]
		EY._adopt(session, ob, "look_target", head)
		ob.hide_viewport = ob.hide_render = False
	if new or place:
		mid, k = eyes_middle(session)
		if mid is not None:
			ob.location = (mid + np.array([0.0, -1.0 * k, 0.0])).tolist()
	return ob


def clamp_target(session):
	"""Move a target that is nearer than the least distance out to it (a nearer one crosses the eyes)."""
	ob = EY.find(session, "look_target")
	mid, k = eyes_middle(session)
	if ob is None or mid is None:
		return False
	d = np.array(ob.location) - mid               # the target has no parent: its location is its place
	least = EY.LIMITS.get("min_target_m", 0.15) * k
	n = float(np.linalg.norm(d))
	if n >= least:
		return False
	d = d / n if n > 1e-9 else np.array([0.0, -1.0, 0.0])
	ob.location = (mid + d * least).tolist()
	return True


# ---------------------------------------------------------------- modes
def _track(ob, target, side=None):
	bone = side is not None              # a pose bone (P8): +Y is forward and local Z points down
	c = ob.constraints.new("DAMPED_TRACK")
	c.name = TRACK
	c.target = target
	c.track_axis = "TRACK_Y" if bone else "TRACK_NEGATIVE_Y"
	L = EY.LIMITS
	lim = ob.constraints.new("LIMIT_ROTATION")
	lim.name = LIMIT
	lim.owner_space = "LOCAL"
	lim.use_limit_x = lim.use_limit_z = True
	lim.min_x, lim.max_x = math.radians(-L["up"]), math.radians(L["down"])      # rotation about X: negative looks up
	side = side or str(ob.get(EY.PROP, "ball_L"))[-1]
	out, inn = math.radians(L["out"]), math.radians(L["in"])
	lo, hi = (-inn, out) if side == "L" else (-out, inn)
	lim.min_z, lim.max_z = (-hi, -lo) if bone else (lo, hi)
	return c


def _arkit_drivers(ob, keys, side, yaw_sign=1.0):
	"""rotation_euler of an eyeball from the head's four eyeLook values of that side."""
	n, K = EY.SIDE_NAME[side], EY.KEY_ANGLE
	spec = {0: ({"u": "eyeLookUp" + n, "d": "eyeLookDown" + n}, f"(d*{K['Down']}-u*{K['Up']})/{DEG}"),
	        2: ({"o": "eyeLookOut" + n, "i": "eyeLookIn" + n}, f"{EY.SIGN[side] * yaw_sign}*(o*{K['Out']}-i*{K['In']})/{DEG}")}
	for index, (variables, expr) in spec.items():
		fc = ob.driver_add("rotation_euler", index)
		drv = fc.driver
		drv.type = "SCRIPTED"
		for name, key in variables.items():
			v = drv.variables.new()
			v.name = name
			v.type = "SINGLE_PROP"
			v.targets[0].id_type = "KEY"
			v.targets[0].id = keys
			v.targets[0].data_path = f'key_blocks["{key}"].value'
		drv.expression = expr


def _lid_drivers(session):
	"""Each eyeLook value from its eyeball's turn after constraints: a Transform Channel variable in world space.
	(Measured in Blender 5.0.1: "Local Space" gives only what the constraints add, so it reads 0 for an eye turned
	by the sliders, and "Transform Space" leaves the constraints out. The head must stand unrotated, as Face-Off
	expects anyway. tests/test_eyes_look.py checks both the slider and the target route.)"""
	keys = _head_keys(session)
	if keys is None:
		return 0
	K = EY.KEY_ANGLE
	made = 0
	arm = _rig(session)
	for side, ob in _balls(session).items():
		if ob is None:
			continue
		n, sg = EY.SIDE_NAME[side], EY.SIGN[side]
		spec = {"eyeLookOut" + n: ("ROT_Z", f"min(max({sg}*r*{DEG}/{K['Out']},0),1)"),
		        "eyeLookIn" + n: ("ROT_Z", f"min(max({-sg}*r*{DEG}/{K['In']},0),1)"),
		        "eyeLookUp" + n: ("ROT_X", f"min(max(-r*{DEG}/{K['Up']},0),1)"),
		        "eyeLookDown" + n: ("ROT_X", f"min(max(r*{DEG}/{K['Down']},0),1)")}
		for key, (channel, expr) in spec.items():
			if key not in keys.key_blocks:
				continue
			fc = keys.driver_add(f'key_blocks["{key}"].value')
			drv = fc.driver
			drv.type = "SCRIPTED"
			v = drv.variables.new()
			v.name = "r"
			v.type = "TRANSFORMS"
			t = v.targets[0]
			t.id = ob if arm is None else arm
			if arm is not None:
				t.bone_target = _bone(arm, side).name
			t.transform_type = channel
			t.rotation_mode = "XYZ"
			t.transform_space = "WORLD_SPACE" if arm is None else "LOCAL_SPACE"
			if arm is not None and channel == "ROT_Z":
				expr = expr.replace("*r*", "*(-r)*").replace("(r*", "((-r)*")
			drv.expression = expr
			made += 1
	return made


def apply(session):
	"""Make the scene match session["eyes"]["look"]: remove what other modes left, add this mode's constraints and
	drivers. Safe to call again and again."""
	lk = look(session)
	mode = lk.get("mode", "straight")
	balls = _balls(session)
	if any(ob is None for ob in balls.values()):
		return None
	remove_look(session, reset=True)
	keys = _head_keys(session)
	yaw, pitch = clamp(lk.get("yaw", 0.0), lk.get("pitch", 0.0))
	arm = _rig(session)
	if mode == "arkit":
		if keys is not None:
			for side, ob in balls.items():
				ob.rotation_euler = (0.0, 0.0, 0.0)
				if arm is None:
					_arkit_drivers(ob, keys, side)
				else:
					_arkit_drivers(_bone(arm, side), keys, side, -1.0)
	else:
		target = None
		if mode == "target":
			target = ensure_target(session)
			clamp_target(session)
		elif mode == "camera":
			target = bpy.context.scene.camera
			if target is None:
				raise RuntimeError("There is no camera in the scene to look at.")
		for side, ob in balls.items():
			if arm is not None:
				ob.rotation_euler = (0.0, 0.0, 0.0)
				pb = _bone(arm, side)
				if target is not None:
					_track(pb, target, side)
				else:
					pb.rotation_euler = (math.radians(-pitch), 0.0, math.radians(-yaw))
			elif target is not None:
				ob.rotation_euler = (0.0, 0.0, math.radians(EY.SIGN[side] * KAPPA_DEG))
				_track(ob, target)
			else:
				ob.rotation_euler = (math.radians(-pitch), 0.0, math.radians(yaw))
		if lk.get("lids_follow", True):
			_lid_drivers(session)
	if mode != "target":
		t = EY.find(session, "look_target")
		if t is not None:
			EY.remove_object(session, t)
	for ob in balls.values():
		ob["faceoff_look"] = f"{mode}:{int(bool(lk.get('lids_follow', True)))}"
	return mode


def set_look_mode(session, mode):
	if mode not in [m[0] for m in MODES]:
		raise ValueError(mode)
	look(session)["mode"] = mode
	return apply(session)


def set_straight(session, yaw=0.0, pitch=0.0):
	"""Look straight ahead turned by yaw and pitch (degrees, clamped to the limits); both eyes parallel."""
	lk = look(session)
	lk["yaw"], lk["pitch"] = clamp(yaw, pitch)
	if lk.get("mode") != "straight" or not _in_step(session):
		lk["mode"] = "straight"
		return apply(session)
	arm = _rig(session)
	for side, ob in _balls(session).items():
		if arm is not None:
			_bone(arm, side).rotation_euler = (math.radians(-lk["pitch"]), 0.0, math.radians(-lk["yaw"]))
		else:
			ob.rotation_euler = (math.radians(-lk["pitch"]), 0.0, math.radians(lk["yaw"]))
	return "straight"


def set_lids_follow(session, on):
	look(session)["lids_follow"] = bool(on)
	return apply(session)


def _in_step(session):
	"""Whether the eyeballs already carry what the session's look says."""
	lk = look(session)
	want = f"{lk.get('mode', 'straight')}:{int(bool(lk.get('lids_follow', True)))}"
	balls = _balls(session)
	if any(ob is None or ob.get("faceoff_look") != want for ob in balls.values()):
		return False
	n = leftovers(session)
	if lk.get("mode") == "arkit":
		return n["eye_drivers"] == 4 and n["lid_drivers"] == 0
	lids = 8 if lk.get("lids_follow", True) and _head_keys(session) is not None else 0
	return n["lid_drivers"] == lids


def after_seat(session, ctx):
	"""Called after every seat (eyes.after_apply): new eyeballs, or a head whose shapes were written again, get the
	look the session asks for."""
	if not _in_step(session):
		try:
			apply(session)
		except RuntimeError as e:        # the camera mode with no camera: fall back to straight ahead
			EY.log(str(e))
			look(session)["mode"] = "straight"
			apply(session)


# ---------------------------------------------------------------- reading back and testing
def aim(session):
	"""{"L": (yaw, pitch), "R": ...} in degrees: where each eyeball's -Y axis points after constraints and drivers,
	against the head's own forward direction."""
	dg = bpy.context.evaluated_depsgraph_get()
	out = {}
	arm = _rig(session)
	for side, ob in _balls(session).items():
		if ob is None:
			continue
		if arm is not None:                 # an eye bone's +Y is where the eye points
			a = arm.evaluated_get(dg)
			f = np.array((a.matrix_world @ a.pose.bones["eye_" + side.lower()].matrix).to_3x3().normalized().col[1])
		else:
			f = -np.array(ob.evaluated_get(dg).matrix_world.to_3x3().normalized().col[1])
		out[side] = (math.degrees(math.atan2(f[0], -f[1])), math.degrees(math.asin(float(np.clip(f[2], -1, 1)))))
	return out


def lid_values(session):
	"""The eight eyeLook values as the drivers leave them (read from the evaluated head)."""
	head = bpy.data.objects[session["head"]]
	dg = bpy.context.evaluated_depsgraph_get()
	keys = head.evaluated_get(dg).data.shape_keys
	return {k: float(keys.key_blocks[k].value) for k in EY.LOOK_KEYS if keys is not None and k in keys.key_blocks}


def test_poses():
	"""The poses Test look goes through: each limit and the four corners, lids following."""
	L = EY.LIMITS
	named = [("left", L["out"], 0), ("right", -L["out"], 0), ("up", 0, L["up"]), ("down", 0, -L["down"]),
	         ("up left", 20, 14), ("up right", -20, 14), ("down left", 20, -17), ("down right", -20, -17),
	         ("near", None, 0)]
	poses = []
	for name, yaw, pitch in named:
		if yaw is None:                  # a target 30 cm away: each eye turns in by about six degrees
			look_at = {"L": (-5.8, 0.0), "R": (5.8, 0.0)}
		else:
			look_at = {"L": (yaw, pitch), "R": (yaw, pitch)}
		keys = {}
		for s in EY.SIDES:
			keys.update(pose_keys(look_at[s][0], look_at[s][1], s))
		poses.append((name, keys, look_at))
	return poses


def test_look(session):
	"""The clearance of the lids with the eyes at every limit and the lids following (nothing in the scene is
	changed). Returns (summary, report)."""
	rep = EY.clearance_report(session, test_poses())
	if rep is None:
		return None, None
	inside = sum(v[s]["inside"] for v in rep.values() for s in EY.SIDES)
	deepest = min(v[s]["deepest_mm"] for v in rep.values() for s in EY.SIDES)
	gap = max(v[s]["central_max_mm"] for v in rep.values() for s in EY.SIDES)
	worst = min(rep, key=lambda k: min(rep[k][s]["deepest_mm"] for s in EY.SIDES))
	return {"inside": inside, "deepest_mm": deepest, "central_gap_max_mm": gap, "worst": worst, "poses": len(rep)}, rep
