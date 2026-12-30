# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
# godot --headless --path <project that has imported a Face-Off Godot export> --script <this file> -- res://x/Name.glb
# Loads the GLB as Godot imported it (with faceoff_import.gd) and prints one line "EXPORT {json}": the eyeballs and
# their materials, the details, the hair levels, shapes, clips, and how faceoff_eyes.gd aims the eyes (target far to
# each side, above, below, near) and lives on its own for 15 simulated seconds.
extends SceneTree

var _out := {"errors": []}
var _scene: Node3D
var _skeleton: Skeleton3D
var _eyes: Node
var _target: Node3D
var _aim := {}
var _eye_nodes := {}
var _frame := 0
var _case := -1
var _cases: Array = []
var _between: Vector3


func _initialize() -> void:
	var path: String = OS.get_cmdline_user_args()[0]
	var packed: PackedScene = load(path)
	if packed == null:
		_out["errors"].append("cannot load " + path)
		_finish()
		return
	_scene = packed.instantiate()
	root.add_child(_scene)
	var info: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(path.get_basename() + "_faceoff.json"))
	_skeleton = _scene.find_children("*", "Skeleton3D", true, false)[0]
	_meshes(info)
	_animations()


func _meshes(info: Dictionary) -> void:
	var eyes := {}
	for side in info["eyes"]:
		var m: MeshInstance3D = _scene.find_children(info["eyes"][side]["node"], "MeshInstance3D", true, false)[0]
		var holder := m.get_parent()
		var material := m.get_active_material(0)
		var bone := _skeleton.find_bone(info["eyes"][side]["bone"])
		eyes[side] = {"holder": holder.get_class(), "bone": holder.bone_name if holder is BoneAttachment3D else "",
				"shader": material.shader.resource_path.get_file() if material is ShaderMaterial else "",
				"uv_rect_x": material.get_shader_parameter("uv_rect").x if material is ShaderMaterial else -1.0,
				"maps": material is ShaderMaterial and material.get_shader_parameter("sclera_map") != null \
						and material.get_shader_parameter("iris_detail") != null,
				"radius_mm": m.mesh.get_aabb().size.x * 500.0}
		_eye_nodes[side.to_lower()] = m
	_out["eyes"] = eyes
	var details := {}
	for name in info["details"]:
		var found := _scene.find_children(name, "MeshInstance3D", true, false)
		if found.is_empty():
			_out["errors"].append("no detail " + name)
			continue
		var material: Material = found[0].get_active_material(0)
		details[info["details"][name]] = material.shader.resource_path.get_file() if material is ShaderMaterial \
				else material.get_class()
	_out["details"] = details
	var hair := {}
	for name in info["hair_levels"]:
		var m: MeshInstance3D = _scene.find_children(name, "MeshInstance3D", true, false)[0]
		var mat := m.get_active_material(0) as BaseMaterial3D
		hair[name] = {"visible": m.visible, "from": m.visibility_range_begin, "to": m.visibility_range_end,
				"triangles": m.mesh.surface_get_arrays(0)[Mesh.ARRAY_INDEX].size() / 3,
				"scissor": mat.transparency == BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR,
				"texture": mat.albedo_texture != null}
	_out["hair"] = hair
	var shapes := {}
	for m in _scene.find_children("*", "MeshInstance3D", true, false):
		shapes[str(m.name)] = m.mesh.get_blend_shape_count()
	_out["blend_shapes"] = shapes


func _animations() -> void:
	var anims := {}
	for player in _scene.find_children("*", "AnimationPlayer", true, false):
		for n in player.get_animation_list():
			var a: Animation = player.get_animation(n)
			var eye_tracks := 0
			var shape_tracks := 0
			for t in a.get_track_count():
				if a.track_get_type(t) == Animation.TYPE_BLEND_SHAPE:
					shape_tracks += 1
				elif str(a.track_get_path(t).get_concatenated_subnames()).begins_with("eye_"):
					eye_tracks += 1
			anims[str(n)] = {"length": a.length, "loop": a.loop_mode, "shape_tracks": shape_tracks, "eye_tracks": eye_tracks}
		player.stop()
		player.active = false
	_out["animations"] = anims


func _setup_look() -> void:
	var found := _scene.find_children("FaceOffEyes", "Node", true, false)
	if found.is_empty():
		_out["errors"].append("no FaceOffEyes node")
		_finish()
		return
	_eyes = found[0]
	_eyes.idle_life = false
	_target = Node3D.new()
	root.add_child(_target)
	var l := _skeleton.get_bone_global_rest(_skeleton.find_bone("eye_l")).origin
	var r := _skeleton.get_bone_global_rest(_skeleton.find_bone("eye_r")).origin
	_between = (l + r) * 0.5
	for side in _eyes.modifiers:
		var m: LookAtModifier3D = _eyes.modifiers[side]
		var bone := _skeleton.find_bone("eye_" + side)
		m.modification_processed.connect(func() -> void:
			_aim[side] = _skeleton.get_bone_global_pose(bone).basis.y.normalized())
	# where the target stands, seen from between the eyes: +X the character's left, +Y up, +Z ahead
	_cases = [["ahead", Vector3(0, 0, 1.0)], ["near", Vector3(0, 0, 0.3)], ["left", Vector3(1.6, 0, 1.0)],
			["right", Vector3(-1.6, 0, 1.0)], ["up", Vector3(0, 1.6, 1.0)], ["down", Vector3(0, -1.6, 1.0)]]


func _process(_delta: float) -> bool:
	if _scene == null:
		return true
	_frame += 1
	if _frame == 2:
		_setup_look()
		if _eyes == null:
			return true
		# (a BoneAttachment3D takes its bone's place only once the tree has run)
		for side in _eye_nodes:
			var m: MeshInstance3D = _eye_nodes[side]
			var at := _skeleton.global_transform * _skeleton.get_bone_global_rest(_skeleton.find_bone("eye_" + side)).origin
			var centre: Vector3 = (m.global_transform * m.mesh.get_aabb()).get_center()
			_out["eyes"][side.to_upper()]["off_centre_mm"] = Vector2(centre.x - at.x, centre.y - at.y).length() * 1000.0
	if _frame < 2:
		return false
	if (_frame - 3) % 40 == 0:
		if _case >= 0:
			_record()
		_case += 1
		if _case >= _cases.size():
			_idle()
			_finish()
			return true
		_target.global_position = _skeleton.global_transform * (_between + _cases[_case][1])
		_eyes.look_at_path = _eyes.get_path_to(_target)
	return false


func _record() -> void:
	var look: Dictionary = _out.get("look", {})
	var out := {}
	for side in _aim:
		var f: Vector3 = _aim[side]
		out[side] = {"yaw": rad_to_deg(atan2(f.x, f.z)), "pitch": rad_to_deg(asin(clampf(f.y, -1.0, 1.0)))}
		var origin := _skeleton.get_bone_global_rest(_skeleton.find_bone("eye_" + side)).origin
		var want: Vector3 = (_between + _cases[_case][1] - origin).normalized()
		out[side]["miss"] = rad_to_deg(want.angle_to(f))
		# the eyeball itself has turned with its bone: its own front (+Z) points where the bone does
		out[side]["ball_off"] = rad_to_deg((_eye_nodes[side].global_transform.basis.z.normalized()).angle_to(f))
	look[_cases[_case][0]] = out
	_out["look"] = look


func _idle() -> void:
	_eyes.look_at_path = NodePath()
	_eyes.idle_life = true
	var before: int = _eyes.blinks
	var shut := 0.0
	var head: MeshInstance3D = _scene.find_children("*_Head", "MeshInstance3D", true, false)[0]
	var key := head.find_blend_shape_by_name("eyeBlinkLeft")
	for i in 300:                                       # 15 s in steps of 0.05 s
		_eyes.step(0.05)
		shut = maxf(shut, head.get_blend_shape_value(key))
	_out["idle"] = {"blinks": _eyes.blinks - before, "most_shut": shut}


func _finish() -> void:
	print("EXPORT ", JSON.stringify(_out))
	quit(0 if _out["errors"].is_empty() else 1)
