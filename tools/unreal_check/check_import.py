# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
# Runs inside Unreal Engine's Python (tools/unreal_check/run_check.py starts it in a throwaway project). Imports
# each file named in the job (FACEOFF_UE_JOB, a JSON file) and writes what Unreal made of it: meshes, morph targets,
# size in centimetres, bones with their scale and axes, animations with their lengths, curves and bone tracks, and how
# each eye bone turns in the test_eyes clip.
import json
import os
import runpy
import traceback

import unreal

JOB = json.load(open(os.environ["FACEOFF_UE_JOB"], encoding="utf-8"))


def vec(v):
	return [round(v.x, 5), round(v.y, 5), round(v.z, 5)]


def import_file(path, dest, animations):
	"""The settings of FaceOffFaceDriver.md, step 2."""
	task = unreal.AssetImportTask()
	task.filename = path
	task.destination_path = dest
	task.automated = True
	task.replace_existing = True
	task.save = True
	if path.lower().endswith(".fbx"):
		o = unreal.FbxImportUI()
		o.import_mesh = True
		o.import_as_skeletal = True
		o.mesh_type_to_import = unreal.FBXImportType.FBXIT_SKELETAL_MESH
		o.import_animations = animations
		o.import_materials = False
		o.import_textures = False
		d = o.skeletal_mesh_import_data
		for key, value in (("import_morph_targets", True), ("convert_scene", True), ("force_front_x_axis", False),
		                   ("import_uniform_scale", 1.0), ("use_t0_as_ref_pose", False)):
			d.set_editor_property(key, value)
		task.options = o
	unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])


def assets_under(dest):
	out = {}
	for p in unreal.EditorAssetLibrary.list_assets(dest, recursive=True, include_folder=False):
		a = unreal.EditorAssetLibrary.load_asset(p)
		if a is not None:
			out.setdefault(a.get_class().get_name(), []).append((p, a))
	return out


def bones_of(mesh):
	mod = unreal.SkeletonModifier()
	mod.set_skeletal_mesh(mesh)
	out = {}
	for n in mod.get_all_bone_names():
		parent = str(mod.get_parent_name(n))
		g = mod.get_bone_transform(n, True)
		l = mod.get_bone_transform(n, False)
		q = g.rotation
		out[str(n)] = {"parent": "" if parent == "None" else parent, "at_cm": vec(g.translation),
		               "local_scale": vec(l.scale3d),
		               "x": vec(q.rotate_vector(unreal.Vector(1, 0, 0))), "y": vec(q.rotate_vector(unreal.Vector(0, 1, 0))),
		               "z": vec(q.rotate_vector(unreal.Vector(0, 0, 1)))}
	return out


def eye_turns(seq, bone, times):
	"""How an eye bone is turned at each time against its pose at time 0: the rotation as an axis in the bone's own
	axes and degrees."""
	rest = unreal.AnimationLibrary.get_bone_pose_for_time(seq, bone, 0.0, False).rotation
	inv = rest.inversed()
	out = {}
	for label, t in times.items():
		now = unreal.AnimationLibrary.get_bone_pose_for_time(seq, bone, t, False).rotation
		# the two directions the pose gives, seen from the rest pose's axes: which way did each of the bone's axes go
		moved = {}
		for name, axis in (("x", unreal.Vector(1, 0, 0)), ("y", unreal.Vector(0, 1, 0)), ("z", unreal.Vector(0, 0, 1))):
			moved[name] = vec(inv.rotate_vector(now.rotate_vector(axis)))
		out[label] = moved
	return out


def describe(dest, job):
	found = assets_under(dest)
	res = {"classes": {k: len(v) for k, v in found.items()}, "meshes": [], "animations": {}, "static_meshes": []}
	for path, mesh in found.get("SkeletalMesh", []):
		b = mesh.get_bounds()
		res["meshes"].append({
			"name": mesh.get_name(),
			"morphs": [str(n) for n in mesh.get_all_morph_target_names()],
			"size_cm": vec(b.box_extent * 2.0),
			"centre_cm": vec(b.origin),
			"materials": [str(m.material_slot_name) for m in mesh.materials],
			"assigned": [m.material_interface.get_name() if m.material_interface else "" for m in mesh.materials],
			"lods": unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem).get_lod_count(mesh),
			"skeleton": mesh.skeleton.get_name() if mesh.skeleton else "",
			"bones": bones_of(mesh),
		})
	for path, mesh in found.get("StaticMesh", []):
		res["static_meshes"].append(mesh.get_name())
	for path, seq in found.get("AnimSequence", []):
		a = {"length": round(seq.get_play_length(), 4),
		     "curves": [str(n) for n in unreal.AnimationLibrary.get_animation_curve_names(seq, unreal.RawCurveTrackTypes.RCT_FLOAT)],
		     "bone_tracks": [str(n) for n in unreal.AnimationLibrary.get_animation_track_names(seq)]}
		curves = a["curves"]
		moving = []
		for c in curves:
			_, values = unreal.AnimationLibrary.get_float_keys(seq, c)
			if values and max(values) - min(values) > 0.01:
				moving.append(c)
		a["moving_curves"] = moving
		if "test_eyes" in seq.get_name() and job.get("eye_times"):
			a["eyes"] = {bone: eye_turns(seq, bone, job["eye_times"]) for bone in ("eye_l", "eye_r")}
		if "test_jaw" in seq.get_name():
			a["jaw"] = eye_turns(seq, "jaw", {"open": 0.5})
		res["animations"][seq.get_name()] = a
	return res


def main():
	# which way a Rotator of +10 on one axis turns a vector (for the recipes: Unreal's signs are not the maths ones)
	signs = {}
	for name, rot, probe in (("roll", unreal.Rotator(roll=10), unreal.Vector(0, 1, 0)),
	                         ("yaw", unreal.Rotator(yaw=10), unreal.Vector(1, 0, 0))):
		signs[name] = vec(rot.transform().rotation.rotate_vector(probe))
	out = {"rotator_signs": signs}
	for item in JOB["items"]:
		name = item["name"]
		dest = "/Game/Check/" + name
		try:
			if item.get("setup_script"):
				runpy.run_path(item["setup_script"])            # Face-Off's own <Name>_unreal_setup.py, as written
				dest = item["dest"]
			else:
				import_file(item["file"], dest, item.get("animations", True))
			out[name] = describe(dest, item)
			out[name]["textures"] = {a.get_name(): {"srgb": bool(a.get_editor_property("srgb")),
			                                        "compression": str(a.get_editor_property("compression_settings"))}
			                         for p, a in assets_under(dest).get("Texture2D", [])}
		except Exception:
			out[name] = {"error": traceback.format_exc()}
		with open(JOB["result"], "w", encoding="utf-8") as f:
			json.dump(out, f, indent=1)


main()
