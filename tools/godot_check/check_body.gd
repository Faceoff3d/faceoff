# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
# godot --headless --path tools/godot_check --script check_body.gd -- <file.glb> '{"bones":53,"shapes":52,"clip":"x","profile":true}'
# Loads a whole character (the Body section's export) at run time and prints "BODY {json}" and one verdict line,
# "CHECK PASS" or "CHECK FAIL: <every problem>": one skeleton with the bones asked for, the skinned mesh and its face
# shapes, every body bone of Godot's SkeletonProfileHumanoid found in it (so animations can be retargeted), nothing
# hanging loose from the skeleton, and the clip moving the hand when it plays. faceoff/engine_check.py runs this.
extends SceneTree

const SIDES := {"Left": "_l", "Right": "_r"}
const BODY := {"Root": "Root", "Hips": "pelvis", "Spine": "spine_01", "Chest": "spine_02", "UpperChest": "spine_03",
	"Neck": "neck_01", "Head": "head"}
const LIMB := {"Shoulder": "clavicle", "UpperArm": "upperarm", "LowerArm": "lowerarm", "Hand": "hand", "UpperLeg": "thigh",
	"LowerLeg": "calf", "Foot": "foot", "Toes": "ball", "ThumbMetacarpal": "thumb_01", "ThumbProximal": "thumb_02",
	"ThumbDistal": "thumb_03", "IndexProximal": "index_01", "IndexIntermediate": "index_02", "IndexDistal": "index_03",
	"MiddleProximal": "middle_01", "MiddleIntermediate": "middle_02", "MiddleDistal": "middle_03",
	"RingProximal": "ring_01", "RingIntermediate": "ring_02", "RingDistal": "ring_03", "LittleProximal": "pinky_01",
	"LittleIntermediate": "pinky_02", "LittleDistal": "pinky_03"}

var _fails: Array = []


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	var want: Dictionary = JSON.parse_string(args[1]) if args.size() > 1 else {}
	var out := {}
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	if doc.append_from_file(args[0], state) != OK:
		print("CHECK FAIL: Godot cannot load the file")
		quit(1)
		return
	var scene := doc.generate_scene(state, 30.0, false, false)
	root.add_child(scene)
	var skeletons := scene.find_children("*", "Skeleton3D", true, false)
	if skeletons.size() != 1:
		print("CHECK FAIL: %d skeletons, not 1" % skeletons.size())
		quit(1)
		return
	var skeleton: Skeleton3D = skeletons[0]
	out["bones"] = skeleton.get_bone_count()
	if int(want.get("bones", 0)) and skeleton.get_bone_count() != int(want["bones"]):
		_fails.append("%d bones, not %d" % [skeleton.get_bone_count(), int(want["bones"])])
	_meshes(scene, want, out)
	if want.get("profile", true):
		_profile(skeleton, out)
	if want.get("clip", "") != "":
		await process_frame              # a player only moves bones once it is running in the tree
		_clip(scene, skeleton, want["clip"], out)
	print("BODY ", JSON.stringify(out))
	print("CHECK PASS" if _fails.is_empty() else "CHECK FAIL: " + "; ".join(_fails))
	quit(0 if _fails.is_empty() else 1)


func _meshes(scene: Node, want: Dictionary, out: Dictionary) -> void:
	var shapes := 0
	var low := INF
	var high := -INF
	var skinned := 0
	var parts := {}
	for m: MeshInstance3D in scene.find_children("*", "MeshInstance3D", true, false):
		var box := m.global_transform * m.get_aabb() if m.is_inside_tree() else m.get_aabb()
		shapes = maxi(shapes, m.mesh.get_blend_shape_count())
		parts[m.name] = m.get_parent().get_class()
		if m.skin != null:
			skinned += 1
			low = minf(low, box.position.y)
			high = maxf(high, box.end.y)
		elif not m.get_parent() is BoneAttachment3D:
			_fails.append("%s hangs on nothing that moves" % m.name)
	out["shapes"] = shapes
	out["skinned"] = skinned
	out["parts"] = parts
	out["height_m"] = snappedf(high - low, 0.001)
	out["lowest_m"] = snappedf(low, 0.001)
	if shapes < int(want.get("shapes", 52)):
		_fails.append("%d face shapes, not %d" % [shapes, int(want.get("shapes", 52))])
	if skinned == 0:
		_fails.append("no skinned mesh")


func _profile(skeleton: Skeleton3D, out: Dictionary) -> void:
	var profile := SkeletonProfileHumanoid.new()
	var missing := []
	for i in profile.bone_size:
		var name := String(profile.get_bone_name(i))
		if name in ["Jaw", "LeftEye", "RightEye"]:
			continue
		var bone: String = BODY.get(name, "")
		for side in SIDES:
			if name.begins_with(side):
				bone = LIMB.get(name.trim_prefix(side), "?") + SIDES[side]
		if skeleton.find_bone(bone) < 0:
			missing.append(name)
	out["profile_missing"] = missing
	if not missing.is_empty():
		_fails.append("no bone for " + ", ".join(missing))


func _clip(scene: Node, skeleton: Skeleton3D, clip: String, out: Dictionary) -> void:
	var players := scene.find_children("*", "AnimationPlayer", true, false)
	if players.is_empty() or not (players[0] as AnimationPlayer).has_animation(clip):
		_fails.append("clip %s is missing" % clip)
		return
	var player: AnimationPlayer = players[0]
	var hand := -1
	for i in skeleton.get_bone_count():
		if skeleton.get_bone_name(i).to_lower() in ["hand_l", "lefthand"]:
			hand = i
	player.play(clip)
	player.seek(0.0, true)
	skeleton.force_update_all_bone_transforms()
	var from := skeleton.get_bone_global_pose(hand).origin
	player.seek(player.get_animation(clip).length, true)
	skeleton.force_update_all_bone_transforms()
	var moved := (skeleton.get_bone_global_pose(hand).origin - from).length()
	out["clip_moves_hand_m"] = snappedf(moved, 0.001)
	if moved < 0.05:
		_fails.append("the clip moves the hand only %.3f m" % moved)
