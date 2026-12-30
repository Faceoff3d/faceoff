# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
# Eyes that look and live (P9-04, P9-06). A child of the imported character (faceoff_import.gd puts it there): it
# aims the bones eye_l and eye_r with one LookAtModifier3D each, inside the limits a real eye has, and, with
# idle_life on, blinks every few seconds and makes the small jumps a living eye makes. Set look_at_path (or call
# look_at_node()) to have the character watch something.
extends Node

## Something to watch. Empty: straight ahead.
@export var look_at_path: NodePath
## Blinks and small eye moves.
@export var idle_life := true
## How far an eye may turn, in degrees (eye_limits.json; the import script copies the export's own numbers here).
@export var limit_in := 30.0
@export var limit_out := 30.0
@export var limit_up := 20.0
@export var limit_down := 25.0

const BLINK_SECONDS := 0.3

var blinks := 0                       # how many blinks have started, for tests and games
var modifiers := {}                   # "l"/"r" -> LookAtModifier3D

var _skeleton: Skeleton3D
var _target: Node3D
var _meshes: Array = []
var _random := RandomNumberGenerator.new()
var _next_blink := 2.0
var _blink_time := -1.0
var _next_move := 0.5
var _jitter := Vector2.ZERO           # degrees right and up of the point looked at


func _ready() -> void:
	var character := get_parent()
	var skeletons := character.find_children("*", "Skeleton3D", true, false)
	if skeletons.is_empty():
		set_process(false)
		return
	_skeleton = skeletons[0]
	_meshes = character.find_children("*", "MeshInstance3D", true, false)
	_target = Node3D.new()
	_target.name = "FaceOffLookPoint"
	add_child(_target)
	for side in ["l", "r"]:
		if _skeleton.find_bone("eye_" + side) < 0:
			continue
		var m := LookAtModifier3D.new()
		m.name = "FaceOffLook_" + side
		_skeleton.add_child(m)
		m.bone_name = "eye_" + side
		m.forward_axis = SkeletonModifier3D.BONE_AXIS_PLUS_Y
		m.primary_rotation_axis = Vector3.AXIS_Z          # left and right; up and down is the other one
		m.use_secondary_rotation = true
		m.use_angle_limitation = true
		m.symmetry_limitation = false
		# which sign is which was measured in Godot 4.7 (tests/test_export_engine.py): on the bone's Z a positive angle
		# is towards the character's right, on its X a positive angle is down
		var left: bool = side == "l"
		m.primary_positive_limit_angle = deg_to_rad(limit_in if left else limit_out)
		m.primary_negative_limit_angle = deg_to_rad(limit_out if left else limit_in)
		m.primary_damp_threshold = 1.0
		m.secondary_positive_limit_angle = deg_to_rad(limit_down)
		m.secondary_negative_limit_angle = deg_to_rad(limit_up)
		m.secondary_damp_threshold = 1.0
		m.target_node = m.get_path_to(_target)
		modifiers[side] = m
	_random.randomize()


## Watch this node from now on (null: straight ahead again).
func look_at_node(node: Node3D) -> void:
	look_at_path = get_path_to(node) if node != null else NodePath()


func _process(delta: float) -> void:
	step(delta)


## One tick of the eyes; _process calls it, tests may call it with their own time.
func step(delta: float) -> void:
	if _skeleton == null or modifiers.is_empty():
		return
	var watched: Node3D = get_node_or_null(look_at_path) as Node3D if not look_at_path.is_empty() else null
	# with nothing to watch and no idle life, leave the eyes to the animation that is playing
	for m in modifiers.values():
		m.active = watched != null or idle_life
	if idle_life:
		_idle(delta)
	_place(watched)


func _idle(delta: float) -> void:
	_next_move -= delta
	if _next_move <= 0.0:
		var size := _random.randf_range(1.0, 5.0)
		var way := _random.randf_range(0.0, TAU)
		var before := _jitter
		_jitter = Vector2(cos(way), sin(way) * 0.6) * size
		_next_move = _random.randf_range(0.5, 2.0)
		if (_jitter - before).length() > 6.0 and _blink_time < 0.0:       # a large jump often comes with a blink
			_blink_time = 0.0
			blinks += 1
	_next_blink -= delta
	if _next_blink <= 0.0 and _blink_time < 0.0:
		_blink_time = 0.0
		blinks += 1
		_next_blink = _random.randf_range(2.0, 6.0)
	if _blink_time >= 0.0:
		_blink_time += delta
		var t := _blink_time / BLINK_SECONDS
		var shut := 0.0 if t >= 1.0 else sin(PI * t)
		_set_shape("eyeBlinkLeft", shut)
		_set_shape("eyeBlinkRight", shut)
		if t >= 1.0:
			_blink_time = -1.0


func _set_shape(shape: String, value: float) -> void:
	for m in _meshes:
		var i: int = m.find_blend_shape_by_name(shape)
		if i >= 0:
			m.set_blend_shape_value(i, value)


func _place(watched: Node3D) -> void:
	var head := _skeleton.find_bone("head")
	var rest_head := _skeleton.get_bone_global_rest(head)
	var l := _skeleton.get_bone_global_rest(_skeleton.find_bone("eye_l"))
	var r := _skeleton.get_bone_global_rest(_skeleton.find_bone("eye_r"))
	# the head as it is posed now carries the point the eyes rest on
	var moved := _skeleton.get_bone_global_pose(head) * rest_head.affine_inverse()
	var between := moved * ((l.origin + r.origin) * 0.5)
	var forward := (moved.basis * l.basis.y).normalized()
	var point := between + forward * 2.0
	if watched != null:
		point = _skeleton.global_transform.affine_inverse() * watched.global_position
	var ahead := point - between
	var distance := maxf(ahead.length(), 0.15)        # never nearer than 15 cm: nearer makes the eyes cross
	var direction := ahead.normalized()
	var up := Vector3.UP
	var right := direction.cross(up).normalized()
	direction = direction.rotated(up, deg_to_rad(-_jitter.x)).rotated(right, deg_to_rad(_jitter.y))
	_target.global_position = _skeleton.global_transform * (between + direction * distance)
