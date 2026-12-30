# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
# godot --path tools/godot_check --script perf_scene.gd -- <file.glb>   (needs a window)
# 20 heads playing face_talk for 10 s, both eyes on a LookAtModifier3D following a moving target; prints
# "PERF {json}" with mean, 99th percentile and worst frame times (vsync off, Compatibility renderer).
extends SceneTree

var _times: Array = []
var _start := 0
var _last := 0
var _frames := 0
var _target: Node3D


func _initialize() -> void:
	DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
	_target = Node3D.new()
	root.add_child(_target)
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	doc.append_from_file(OS.get_cmdline_user_args()[0], state)
	for i in 20:
		var head := doc.generate_scene(state)
		root.add_child(head)
		head.position = Vector3((i % 5 - 2) * 0.35, (i / 5) * 0.4 - 2.2, 0.0)
		var player: AnimationPlayer = head.find_children("*", "AnimationPlayer", true, false)[0]
		player.get_animation("face_talk").loop_mode = Animation.LOOP_LINEAR
		player.play("face_talk")
		var skeleton: Skeleton3D = head.find_children("*", "Skeleton3D", true, false)[0]
		for bone in ["eye_l", "eye_r"]:
			var look := LookAtModifier3D.new()
			skeleton.add_child(look)
			look.bone_name = bone
			look.forward_axis = SkeletonModifier3D.BONE_AXIS_PLUS_Y
			look.primary_rotation_axis = Vector3.AXIS_Z
			look.use_angle_limitation = true
			look.primary_limit_angle = deg_to_rad(60.0)
			look.secondary_limit_angle = deg_to_rad(40.0)
			look.target_node = look.get_path_to(_target)
	var cam := Camera3D.new()
	root.add_child(cam)
	cam.position = Vector3(0.0, -0.0, 2.6)
	cam.current = true
	var light := DirectionalLight3D.new()
	root.add_child(light)
	_start = Time.get_ticks_usec()


func _process(_delta: float) -> bool:
	var now := Time.get_ticks_usec()
	_frames += 1
	var secs := (now - _start) / 1_000_000.0
	_target.position = Vector3(sin(secs) * 1.5, cos(secs * 0.7) * 0.6, 2.0)
	if now - _start > 2_000_000 and _frames > 60:    # not the loading and shader frames
		_times.append((now - _last) / 1000.0)
	_last = now
	if now - _start < 12_000_000:
		return false
	var sum := 0.0
	var worst := 0.0
	for t in _times:
		sum += t
		worst = max(worst, t)
	var sorted := _times.duplicate()
	sorted.sort()
	print("PERF ", JSON.stringify({"frames": _times.size(), "mean_ms": sum / _times.size(), "worst_ms": worst,
			"p99_ms": sorted[int(sorted.size() * 0.99)],
			"drawn_objects": Performance.get_monitor(Performance.RENDER_TOTAL_OBJECTS_IN_FRAME),
			"heads": 20, "renderer": RenderingServer.get_current_rendering_method(),
			"adapter": RenderingServer.get_video_adapter_name()}))
	quit(0)
	return true
