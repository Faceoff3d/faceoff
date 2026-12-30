# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
# godot --headless --path tools/godot_check --script check_face.gd -- <file.glb> [<file>.faceoff_check.json]
# Loads a Face-Off export at run time and prints one line "FACE {json}" (bones, shapes, clips, influences, eye
# posing, LookAtModifier3D aim, faceoff_face_driver.gd driving the head) and one verdict line, "CHECK PASS" or
# "CHECK FAIL: <every problem>". What the export should hold is read from <file>.faceoff_check.json, which
# Face-Off writes beside every export (faceoff/test_clips.py); faceoff/engine_check.py runs this.
extends SceneTree

const ARKIT := ["browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff",
	"cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
	"eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
	"eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
	"mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
	"mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker",
	"mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
	"mouthSmileRight", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
	"noseSneerLeft", "noseSneerRight", "tongueOut"]

var _out := {}
var _fails: Array = []
var _expect := {}
var _folder := ""
var _frames := 0
var _scene: Node
var _skeleton: Skeleton3D
var _target: Node3D
var _eye := -1
var _modifier: LookAtModifier3D
var _aimed := Vector3.ZERO


func _fail(text: String) -> void:
	_fails.append(text)


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	var glb: String = args[0]
	_folder = glb.get_base_dir()
	var check_path: String = args[1] if args.size() > 1 else glb.get_basename() + ".faceoff_check.json"
	if FileAccess.file_exists(check_path):
		_expect = JSON.parse_string(FileAccess.get_file_as_string(check_path))
	else:
		_fail("no %s beside the export: only the general checks were made" % check_path.get_file())
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	var err := doc.append_from_file(glb, state)
	if err != OK:
		print("FACE ", JSON.stringify({"error": "cannot load: %d" % err}))
		print("CHECK FAIL: Godot cannot load the file (error %d)" % err)
		quit(1)
		return
	_scene = doc.generate_scene(state, 30.0, false, false)
	root.add_child(_scene)
	var skeletons := _scene.find_children("*", "Skeleton3D", true, false)
	if skeletons.is_empty():
		print("FACE ", JSON.stringify({"error": "no skeleton"}))
		print("CHECK FAIL: the file holds no skeleton")
		quit(1)
		return
	_skeleton = skeletons[0]
	_bones()
	_shapes()
	_animations()
	_look_at_setup()


func _bones() -> void:
	var bones := {}
	for i in _skeleton.get_bone_count():
		var p := _skeleton.get_bone_parent(i)
		bones[_skeleton.get_bone_name(i)] = _skeleton.get_bone_name(p) if p >= 0 else ""
	_out["bones"] = bones
	var want: Dictionary = _expect.get("bones", {"neck_01": "", "head": "neck_01", "jaw": "head", "eye_l": "head",
			"eye_r": "head"})
	for name in want:
		if not bones.has(name):
			_fail("bone %s is missing" % name)
		elif bones[name] != want[name]:
			_fail("bone %s hangs on %s, not %s" % [name, bones[name], want[name]])
	for name in bones:
		if not want.has(name):
			_fail("an extra bone %s" % name)


func _shapes() -> void:
	var shapes := {}
	var influences := 0
	var eye_ok := {}
	var eyes: Dictionary = _expect.get("eyes", {"l": "FaceOff_Eye_L", "r": "FaceOff_Eye_R"})
	for m in _scene.find_children("*", "MeshInstance3D", true, false):
		var names := []
		for i in m.mesh.get_blend_shape_count():
			names.append(str(m.mesh.get_blend_shape_name(i)))
		shapes[str(m.name)] = names
		for s in m.mesh.get_surface_count():
			var a: Array = m.mesh.surface_get_arrays(s)
			if a[Mesh.ARRAY_WEIGHTS] == null:
				continue
			var w: PackedFloat32Array = a[Mesh.ARRAY_WEIGHTS]
			var per: int = w.size() / a[Mesh.ARRAY_VERTEX].size()
			for v in a[Mesh.ARRAY_VERTEX].size():
				var used := 0
				for j in per:
					if w[v * per + j] > 0.0001:
						used += 1
				influences = max(influences, used)
		for side in eyes:
			if str(m.name) == eyes[side]:
				eye_ok[side] = _rigid_on(m, "eye_" + side)
	_out["shapes"] = shapes
	_out["max_influences"] = influences
	_out["eyeballs_on_eye_bones"] = eye_ok
	if influences > 4:
		_fail("%d bone influences on a vertex (at most 4)" % influences)
	for side in eyes:
		if not eye_ok.get(side, false):
			_fail("eyeball %s is not wholly on eye_%s" % [eyes[side], side])
	var head: String = _expect.get("head", "")
	var on_head: Array = shapes.get(head, []) if head != "" else []
	if head == "":
		for n in shapes:
			if shapes[n].size() > on_head.size():
				on_head = shapes[n]
	var want: Array = _expect.get("shapes", ARKIT)
	var missing := []
	for n in want:
		if not on_head.has(n):
			missing.append(n)
	_out["head_shapes"] = on_head.size()
	if not missing.is_empty():
		_fail("the head lacks %d shapes, e.g. %s" % [missing.size(), missing[0]])
	var arkit := 0
	for n in on_head:
		if ARKIT.has(n):
			arkit += 1
	if arkit != 52:
		_fail("the head has %d of the 52 ARKit shapes" % arkit)


func _rigid_on(m: MeshInstance3D, bone: String) -> bool:
	if m.skin == null:
		return false
	for s in m.mesh.get_surface_count():
		var a: Array = m.mesh.surface_get_arrays(s)
		if a[Mesh.ARRAY_WEIGHTS] == null:
			return false
		var w: PackedFloat32Array = a[Mesh.ARRAY_WEIGHTS]
		var b: PackedInt32Array = a[Mesh.ARRAY_BONES]
		for j in w.size():
			if w[j] > 0.001:
				var bind: String = str(m.skin.get_bind_name(b[j]))
				if bind == "":
					bind = _skeleton.get_bone_name(m.skin.get_bind_bone(b[j]))
				if bind != bone:
					return false
	return true


func _animations() -> void:
	var anims := {}
	var face: Array = _expect.get("face_bones", ["neck_01", "head", "jaw", "eye_l", "eye_r", "eyelid_upper_l",
			"eyelid_upper_r", "eyelid_lower_l", "eyelid_lower_r"])
	for player in _scene.find_children("*", "AnimationPlayer", true, false):
		for n in player.get_animation_list():
			var a: Animation = player.get_animation(n)
			var bone_tracks := {}
			var shape_tracks := 0
			var rotation_tracks := 0
			var other := []
			for t in a.get_track_count():
				var kind := a.track_get_type(t)
				if kind == Animation.TYPE_BLEND_SHAPE:
					shape_tracks += 1
					continue
				var bone := str(a.track_get_path(t).get_concatenated_subnames())
				if kind == Animation.TYPE_ROTATION_3D:
					rotation_tracks += 1
				if kind in [Animation.TYPE_ROTATION_3D, Animation.TYPE_POSITION_3D, Animation.TYPE_SCALE_3D] \
						and face.has(bone):
					bone_tracks[bone] = true
				else:
					other.append(str(a.track_get_path(t)))
			anims[str(n)] = {"length": a.length, "shape_tracks": shape_tracks, "rotation_tracks": rotation_tracks,
					"bones": bone_tracks.keys(), "other_tracks": other}
			if shape_tracks == 0 or rotation_tracks == 0:
				_fail("%s: %d shape and %d rotation tracks (needs both)" % [n, shape_tracks, rotation_tracks])
			if not other.is_empty():
				_fail("%s keys more than face bones and shapes: %s" % [n, other[0]])
	_out["animations"] = anims
	var want: Dictionary = _expect.get("clips", {"test_rom": 26.0333, "test_eyes": 6.0333, "test_jaw": 4.0333,
			"face_idle": 3.0333, "face_talk": 1.5333, "face_smile": 2.0333})
	for c in want:
		if not anims.has(c):
			_fail("clip %s is missing" % c)
		elif absf(anims[c]["length"] - want[c]) > 0.05:
			_fail("clip %s lasts %.3f s, not %.3f s" % [c, anims[c]["length"], want[c]])


func _look_at_setup() -> void:
	# LookAtModifier3D on eye_l with forward axis +Y
	_eye = _skeleton.find_bone("eye_l")
	if _eye < 0:
		return
	var rest := _skeleton.get_bone_global_rest(_eye)
	_target = Node3D.new()
	root.add_child(_target)
	_target.global_position = _skeleton.global_transform * (rest.origin + Vector3(0.25, 0.1, 1.0))
	_modifier = LookAtModifier3D.new()
	_skeleton.add_child(_modifier)
	_modifier.bone_name = "eye_l"
	_modifier.forward_axis = SkeletonModifier3D.BONE_AXIS_PLUS_Y
	_modifier.primary_rotation_axis = Vector3.AXIS_Z
	_modifier.target_node = _modifier.get_path_to(_target)
	_modifier.modification_processed.connect(func() -> void: _aimed = _skeleton.get_bone_global_pose(_eye).basis.y)


func _process(_delta: float) -> bool:
	_frames += 1
	if _eye < 0:
		_fail("there is no eye_l bone")
		return _finish()
	if _frames == 2:
		_modifier.active = false
		_pose_eye()
	if _frames == 3:
		_modifier.active = true
	if _frames < 5:
		return false
	var at := _skeleton.global_transform.affine_inverse() * _target.global_position
	var want := (at - _skeleton.get_bone_global_rest(_eye).origin).normalized()
	var miss := rad_to_deg(want.angle_to(_aimed.normalized())) if _aimed != Vector3.ZERO else -1.0
	_out["look_at_miss_deg"] = miss
	if miss < 0.0 or miss >= 1.0:
		_fail("LookAtModifier3D misses the target by %.3f degrees" % miss)
	_modifier.active = false
	_skeleton.reset_bone_poses()
	_drive()
	return _finish()


func _finish() -> bool:
	print("FACE ", JSON.stringify(_out))
	if _fails.is_empty():
		print("CHECK PASS")
	else:
		print("CHECK FAIL: ", "; ".join(PackedStringArray(_fails)))
	quit(0 if _fails.is_empty() else 1)
	return true


func _pose_eye() -> void:
	# a point 12 mm ahead of the left eye's centre, turned 30 degrees about the up axis
	var rest := _skeleton.get_bone_global_rest(_eye)
	var forward := rest.basis.y.normalized()
	_out["eye_forward"] = [forward.x, forward.y, forward.z]
	if forward.z < 0.99:
		_fail("eye_l points along %s, not straight ahead (+Z)" % str(forward))
	var turned := Basis(Vector3.UP, deg_to_rad(30.0)) * rest.basis
	var parent := _skeleton.get_bone_global_rest(_skeleton.get_bone_parent(_eye))
	_skeleton.set_bone_pose_rotation(_eye, (parent.affine_inverse() * Transform3D(turned, rest.origin)).basis.get_rotation_quaternion())
	var now := _skeleton.get_bone_global_pose(_eye)
	var front := (now.basis.y.normalized() * 0.012 - forward * 0.012).length() * 1000.0
	var centre := (now.origin - rest.origin).length() * 1000.0
	_out["eye_front_moved_mm"] = front
	_out["eye_centre_moved_mm"] = centre
	if absf(front - 6.0) > 1.0:
		_fail("turning eye_l 30 degrees moves its front %.2f mm (6 +- 1)" % front)
	if centre >= 0.1:
		_fail("turning eye_l moves its centre %.3f mm" % centre)
	_skeleton.reset_bone_poses()


func _turn_deg(bone: int) -> float:
	var rest := _skeleton.get_bone_rest(bone).basis.get_rotation_quaternion()
	var now := _skeleton.get_bone_pose_rotation(bone)
	return rad_to_deg(rest.angle_to(now))


func _drive() -> void:
	# faceoff_face_driver.gd, as a game would use it, from a hand-made ARKit dictionary
	var path := _folder.path_join(_expect.get("driver", "faceoff_face_driver.gd"))
	if not FileAccess.file_exists(path):
		_fail("no faceoff_face_driver.gd beside the export")
		return
	var script: GDScript = load(path)
	var driver: Node = script.new()
	driver.map_file = _folder.path_join(_expect.get("map", "arkit_bone_map.json"))
	driver.head_kind = _expect.get("head_kind", "male")
	_scene.add_child(driver)
	driver.drive({"jawOpen": 1.0, "eyeLookOutLeft": 1.0})
	var jaw := _skeleton.find_bone("jaw")
	var result := {"jaw_deg": _turn_deg(jaw), "eye_l_deg": _turn_deg(_eye),
			"eye_r_deg": _turn_deg(_skeleton.find_bone("eye_r"))}
	var head: String = _expect.get("head", "")
	for m in _scene.find_children("*", "MeshInstance3D", true, false):
		if str(m.name) == head:
			var i: int = m.find_blend_shape_by_name("jawOpen")
			result["head_jawOpen"] = m.get_blend_shape_value(i) if i >= 0 else -1.0
	_out["driver"] = result
	var jaw_want: float = _expect.get("jaw_open_deg", -1.0)
	var eye_want: float = _expect.get("eye_out_deg", -1.0)
	if jaw_want >= 0.0 and absf(result["jaw_deg"] - jaw_want) > 0.5:
		_fail("the driver opens the jaw %.2f degrees, not %.2f" % [result["jaw_deg"], jaw_want])
	if eye_want >= 0.0 and absf(result["eye_l_deg"] - eye_want) > 0.5:
		_fail("the driver turns eye_l %.2f degrees, not %.2f" % [result["eye_l_deg"], eye_want])
	if result["eye_r_deg"] > 0.01:
		_fail("the driver turned eye_r too")
	if head != "" and absf(result.get("head_jawOpen", -1.0) - 1.0) > 1e-4:
		_fail("the driver did not set the head's jawOpen shape")
	driver.queue_free()
