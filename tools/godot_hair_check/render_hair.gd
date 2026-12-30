# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
# Godot part of the hair z-fighting check (P7-07 test 4). Needs a window (the Compatibility renderer draws nothing with
# --headless):
#   godot --path tools/godot_hair_check --rendering-method gl_compatibility --resolution 512x512 \
#         --script render_hair.gd -- <file.glb> <out folder>
# Loads the GLB at run time and, for each distance (1 m, 10 m) and view (front-top, side), renders with the default
# camera clip range (near 0.05 m, far 4000 m) and with a tight range around the head (near d - 0.4, far d + 0.4: the
# best depth precision there is), for three sub-millimetre camera shifts, with the Hair or the Control layer shown, and
# with neither. tools/godot_hair_check/run_check.py compares the pictures.
extends SceneTree

var _scene: Node3D
var _cam: Camera3D
var _jobs := []
var _job := -1
var _wait := 0
var _out := ""
var _centre := Vector3.ZERO


func _initialize() -> void:
	var args := OS.get_cmdline_user_args()
	_out = args[1]
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	if doc.append_from_file(args[0], state) != OK:
		print("HAIRCHECK ", JSON.stringify({"error": "cannot load " + args[0]}))
		quit(1)
		return
	_scene = doc.generate_scene(state)
	root.add_child(_scene)
	var hair := _node("Hair")
	var aabb: AABB = hair.global_transform * hair.get_aabb()
	_centre = aabb.get_center()
	var env := WorldEnvironment.new()
	env.environment = Environment.new()
	env.environment.background_mode = Environment.BG_COLOR
	env.environment.background_color = Color(0.8, 0.8, 0.82)
	env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.environment.ambient_light_color = Color(0.5, 0.5, 0.5)
	root.add_child(env)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-50, 30, 0)
	root.add_child(sun)
	_cam = Camera3D.new()
	root.add_child(_cam)
	_cam.current = true
	for d in [1.0, 10.0]:
		for view in ["front", "side"]:
			for layer in ["Hair", "Control", "None"]:
				for clip in ["default", "tight"]:
					for j in 3:
						_jobs.append({"d": d, "view": view, "layer": layer, "clip": clip, "j": j})
	for w in 3:                   # the first pictures of a new window come out empty: draw a few that are not kept
		_jobs.push_front({"d": 1.0, "view": "front", "layer": "Hair", "clip": "default", "j": 0, "warm": true})
	print("HAIRCHECK ", JSON.stringify({"jobs": _jobs.size(), "centre": [_centre.x, _centre.y, _centre.z],
		"renderer": RenderingServer.get_current_rendering_method()}))
	_next()


func _node(name: String) -> MeshInstance3D:
	for m in _scene.find_children("*", "MeshInstance3D", true, false):
		if str(m.name) == name or str(m.get_parent().name) == name:
			return m
	return null


func _next() -> void:
	_job += 1
	if _job >= _jobs.size():
		print("HAIRCHECK ", JSON.stringify({"done": _jobs.size()}))
		quit(0)
		return
	var jb: Dictionary = _jobs[_job]
	_node("Hair").visible = jb["layer"] == "Hair"
	_node("Control").visible = jb["layer"] == "Control"
	var d: float = jb["d"]
	# the camera looks at the hair's centre from the front and above (front) or from the character's left (side)
	var dir := Vector3(0.0, 0.55, 1.0).normalized() if jb["view"] == "front" else Vector3(1.0, 0.35, 0.0).normalized()
	var shift := Vector3([0.0, 0.0003, -0.0002][jb["j"]], [0.0, 0.0002, 0.0003][jb["j"]], 0.0)
	_cam.position = _centre + dir * d + shift
	_cam.look_at(_centre + shift, Vector3.UP)
	_cam.fov = rad_to_deg(2.0 * atan(0.16 / d))          # the head fills the picture at both distances
	if jb["clip"] == "default":
		_cam.near = 0.05
		_cam.far = 4000.0
	else:
		_cam.near = d - 0.4
		_cam.far = d + 0.4
	_wait = 10 if _job == 0 else 3


func _process(_delta: float) -> bool:
	if _job < 0 or _job >= _jobs.size():
		return false
	_wait -= 1
	if _wait > 0:
		return false
	var jb: Dictionary = _jobs[_job]
	if jb.get("warm", false):
		_next()
		return false
	var img := root.get_texture().get_image()
	img.save_png(_out.path_join("%s_%dm_%s_%s_%d.png" % [jb["view"], int(jb["d"]), jb["layer"], jb["clip"], jb["j"]]))
	_next()
	return false
