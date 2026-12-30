# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
# Drives a Face-Off head from ARKit values at run time. Add as a child of the imported scene, then call
# drive({"jawOpen": 0.5, "eyeLookOutLeft": 1.0}). Put arkit_bone_map.json (written next to the export) beside it.
extends Node

@export_file("*.json") var map_file := "res://arkit_bone_map.json"
@export var head_kind := "male"

var _map: Dictionary
var _skeleton: Skeleton3D
var _meshes: Array = []


func _ready() -> void:
	var data: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(map_file))
	_map = data["heads"][data.get("head_kind", head_kind)]
	var root := get_parent()
	_skeleton = root.find_children("*", "Skeleton3D", true, false)[0]
	_meshes = root.find_children("*", "MeshInstance3D", true, false)


func drive(values: Dictionary) -> void:
	for m in _meshes:
		for key in values:
			var i: int = m.find_blend_shape_by_name(key)
			if i >= 0:
				m.set_blend_shape_value(i, values[key])
	var turn := Vector3.ZERO
	var move := Vector3.ZERO
	for key in ["jawOpen", "jawLeft", "jawRight", "jawForward"]:
		var v: float = values.get(key, 0.0)
		turn += _vec(_map["jaw"][key]["turn"]) * v
		move += _vec(_map["jaw"][key]["move"]) * v
	_pose("jaw", turn, move)
	var k: Dictionary = _map["eyes"]
	for side in [["eye_l", "Left", 1.0], ["eye_r", "Right", -1.0]]:
		var yaw: float = side[2] * (values.get("eyeLookOut" + side[1], 0.0) * k["out_deg"]
				- values.get("eyeLookIn" + side[1], 0.0) * k["in_deg"])
		var pitch: float = (values.get("eyeLookUp" + side[1], 0.0) * k["up_deg"]
				- values.get("eyeLookDown" + side[1], 0.0) * k["down_deg"])
		_pose(side[0], Vector3(-deg_to_rad(pitch), 0.0, deg_to_rad(yaw)), Vector3.ZERO)


# The map is in Blender's world axes (Z up, face along -Y); Godot's are Y up, face along +Z.
func _vec(a: Array) -> Vector3:
	return Vector3(a[0], a[1], a[2])


func _pose(bone: String, turn: Vector3, move: Vector3) -> void:
	var i := _skeleton.find_bone(bone)
	if i < 0:
		return
	var t := Vector3(turn.x, turn.z, -turn.y)
	var d := Vector3(move.x, move.z, -move.y)
	var rest := _skeleton.get_bone_global_rest(i)
	var parent := _skeleton.get_bone_global_rest(_skeleton.get_bone_parent(i))
	var basis := rest.basis
	if t.length() > 1e-9:
		basis = Basis(t.normalized(), t.length()) * basis
	var local := parent.affine_inverse() * Transform3D(basis, rest.origin + d)
	_skeleton.set_bone_pose_position(i, local.origin)
	_skeleton.set_bone_pose_rotation(i, local.basis.get_rotation_quaternion())
