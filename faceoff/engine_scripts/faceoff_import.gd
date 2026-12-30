# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
# Godot 4 import script for a Face-Off GLB: Import dock > Import Script > Path, then Reimport. (The export writes
# the .glb.import entry itself when the folder is inside a Godot project.) It reads <name>_faceoff.json beside the
# GLB and
#   - hangs each eyeball on its eye bone and gives it the eye shader, so the iris sits inside the eye,
#   - gives the lashes, eye shadow and tear line their shaders (the shadow is invisible without one),
#   - sets the distances at which each hair level shows,
#   - adds faceoff_eyes.gd, so the eyes can watch things, blink and live.
# Running it again on the same file gives the same scene.
@tool
extends EditorScenePostImport


func _post_import(scene: Node) -> Object:
	var source := get_source_file()
	var here: String = get_script().resource_path.get_base_dir()
	var path := source.get_basename() + "_faceoff.json"
	if not FileAccess.file_exists(path):
		push_warning("Face-Off: %s is missing; the scene is left as imported." % path)
		return scene
	var info: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(path))
	_eyes(scene, info, here)
	_details(scene, info, here)
	_hair(scene, info)
	return scene


func _mesh(scene: Node, node_name: String) -> MeshInstance3D:
	var found := scene.find_children(node_name, "MeshInstance3D", true, false)
	return found[0] if not found.is_empty() else null


func _eyes(scene: Node, info: Dictionary, here: String) -> void:
	if info.get("eye_movement", "") != "bones":
		return        # eyeLook shapes turn these eyes: the baked iris picture turns with them
	var skeletons := scene.find_children("*", "Skeleton3D", true, false)
	if skeletons.is_empty():
		return
	var skeleton: Skeleton3D = skeletons[0]
	var sclera := _picture(here.path_join("sclera.png"))
	var detail := _picture(here.path_join("iris_detail.png"))
	for side in info.get("eyes", {}):
		var eye: Dictionary = info["eyes"][side]
		var mesh := _mesh(scene, eye["node"])
		var bone := skeleton.find_bone(eye["bone"])
		if mesh == null or bone < 0:
			continue
		var rest := skeleton.get_bone_global_rest(bone)
		# the eyeball's points about its own centre (the bone's place): what the eye shader works in
		var local := ArrayMesh.new()
		for s in mesh.mesh.get_surface_count():
			var arrays: Array = mesh.mesh.surface_get_arrays(s)
			var points: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
			for i in points.size():
				points[i] -= rest.origin
			arrays[Mesh.ARRAY_VERTEX] = points
			arrays[Mesh.ARRAY_BONES] = null
			arrays[Mesh.ARRAY_WEIGHTS] = null
			local.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
			local.surface_set_material(s, mesh.mesh.surface_get_material(s))
		var holder := BoneAttachment3D.new()
		holder.name = "FaceOffEye_" + side
		skeleton.add_child(holder)
		holder.owner = scene
		holder.bone_name = eye["bone"]
		mesh.get_parent().remove_child(mesh)
		mesh.owner = null
		holder.add_child(mesh)
		mesh.owner = scene
		mesh.mesh = local
		mesh.skin = null
		mesh.skeleton = NodePath()
		mesh.transform = rest.affine_inverse() * Transform3D(Basis(), rest.origin)
		var shader: Shader = load(here.path_join("faceoff_eye.gdshader"))
		var material := ShaderMaterial.new()
		material.resource_name = "FaceOff_Eye_" + side
		material.shader = shader
		var look: Dictionary = eye["look"]
		for key in ["ring_darkness", "ring_width", "pupil_mm", "veins", "iris_scale", "eye_radius", "iris_plane"]:
			material.set_shader_parameter(key, look[key])
		for key in ["iris_inner", "iris_outer", "sclera_tint"]:
			var c: Array = look[key]
			material.set_shader_parameter(key, Color(c[0], c[1], c[2]))
		material.set_shader_parameter("sclera_map", sclera)
		material.set_shader_parameter("iris_detail", detail)
		# the two eyes share one picture, left half and right half
		material.set_shader_parameter("uv_rect", Vector4(0.0 if side == "L" else 0.5, 0.0, 0.5, 1.0))
		mesh.set_surface_override_material(0, material)
		for s in range(1, local.get_surface_count()):
			mesh.set_surface_override_material(s, material)
	var limits: Dictionary = info.get("limits", {})
	var eyes_script: Script = load(here.path_join("faceoff_eyes.gd"))
	var node := Node.new()
	node.name = "FaceOffEyes"
	node.set_script(eyes_script)
	for pair in [["limit_in", "in"], ["limit_out", "out"], ["limit_up", "up"], ["limit_down", "down"]]:
		if limits.has(pair[1]):
			node.set(pair[0], limits[pair[1]])
	scene.add_child(node)
	node.owner = scene


# The eye pictures are read from the files themselves and kept in the imported scene: on the first import of a new
# folder Godot runs this script before it has imported them, and load() would give nothing.
func _picture(path: String) -> Texture2D:
	var image := Image.new()
	if image.load_png_from_buffer(FileAccess.get_file_as_bytes(path)) != OK:
		push_warning("Face-Off: %s is missing." % path)
		return null
	image.generate_mipmaps()
	return ImageTexture.create_from_image(image)


func _details(scene: Node, info: Dictionary, here: String) -> void:
	var shaders := {"lashes": "faceoff_eye_lashes.gdshader", "shadow": "faceoff_eye_shadow.gdshader",
			"tear": "faceoff_tear_line.gdshader"}
	for node_name in info.get("details", {}):
		var kind: String = info["details"][node_name].get_slice("_", 0)
		var mesh := _mesh(scene, node_name)
		if mesh == null or not shaders.has(kind):
			continue
		var material := ShaderMaterial.new()
		material.resource_name = "FaceOff_" + kind.capitalize()
		material.shader = load(here.path_join(shaders[kind]))
		if kind == "lashes":
			var was := mesh.mesh.surface_get_material(0) as BaseMaterial3D
			if was == null or was.albedo_texture == null:
				continue
			material.set_shader_parameter("lashes", was.albedo_texture)
			var c: Array = info.get("lash_colour", [0.012, 0.009, 0.008])
			material.set_shader_parameter("colour", Color(c[0], c[1], c[2]))
		for s in mesh.mesh.get_surface_count():
			mesh.set_surface_override_material(s, material)
		mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


func _hair(scene: Node, info: Dictionary) -> void:
	for node_name in info.get("hair_levels", {}):
		var mesh := _mesh(scene, node_name)
		if mesh == null:
			continue
		var span: Array = info["hair_levels"][node_name]["range_m"]
		mesh.visible = true
		mesh.visibility_range_begin = span[0]
		mesh.visibility_range_end = span[1] if span[1] < 1.0e6 else 0.0       # 0 is "no far end"
		mesh.lod_bias = 128.0        # the levels are Face-Off's own; keep Godot's automatic ones from thinning cards
