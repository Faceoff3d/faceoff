# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Unreal Engine 5 targets (P5-03): an FBX that imports as a Skeletal Mesh (root > head bones, plus eye_l and eye_r
when the eyes turn on bones) with the 52 ARKit shapes as morph targets, in centimetres with every bone at scale 1,
textures named T_<Name>_<Part>_BC / _N / _ORM with the normal map's green channel flipped for DirectX, hair as one
more FBX per style with a LOD group, a setup script for Unreal's Python console (import, materials, hair) and
IMPORT_IN_UNREAL.txt.

Checked in Unreal Engine 5.8 by tools/unreal_check/run_check.py (docs/export.md says what was seen). The second
target, unreal_gltf, is one binary glTF with everything joined into one mesh: Unreal's glTF importer renames all
morph targets when two meshes in a file have shapes of the same names.
"""
import math
import os
import shutil

import bpy
import numpy as np
from mathutils import Matrix

from . import export_core as X
from . import export_formats as FMT
from . import export_textures as T


def _rig(prep, job):
	if prep.armature is None:
		X.minimal_rig(prep, "root", "head")
	# Unreal's FBX importer drops a root node with exactly this name; an owner's object of that name steps aside
	prep.claim("objects", prep.armature, "Armature")
	X.limit_influences(prep, job.max_influences)


def centimetres(scene, armature, meshes, factor=100.0):
	"""Turn temporary copies in metres into centimetres (data and bone movement keys), and tell the scene that one
	unit is a centimetre. An FBX written from it then has UnitScaleFactor 1 and no scale on any node, which Unreal
	imports with every bone at scale 1. (A file in metres gives Unreal a root bone of scale 100.)"""
	S = Matrix.Scale(factor, 4)
	parents = {ob: (ob.parent, ob.matrix_world.copy()) for ob in meshes}
	for ob, (_, world) in parents.items():
		ob.parent = None
		ob.matrix_world = Matrix.Identity(4)
		ob.data.transform(S @ world, shape_keys=True)
		ob.data.update()
	if armature is not None:
		armature.data.transform(S @ armature.matrix_world)
		armature.matrix_world = Matrix.Identity(4)
		ad = armature.animation_data
		for track in (ad.nla_tracks if ad is not None else ()):
			for strip in track.strips:
				for layer in strip.action.layers:
					for bag in (b for s in layer.strips for b in s.channelbags):
						for fc in bag.fcurves:
							if fc.data_path.endswith(".location"):
								for k in fc.keyframe_points:
									for point in (k.co, k.handle_left, k.handle_right):
										point.y *= factor
	for ob, (parent, _) in parents.items():
		if parent is not None:
			ob.parent = parent
			ob.matrix_parent_inverse = Matrix.Identity(4)
	scene.unit_settings.system = "METRIC"
	scene.unit_settings.scale_length = 1.0 / factor


def _write_one(prep, job, path, objects, lod_group=""):
	"""One FBX holding the rig and only these mesh objects; with lod_group, under an Empty that the FBX writer marks
	as a LOD group (the objects in level order)."""
	scene = prep.scene
	kept = [ob for ob in prep.objects.values()]
	away = [ob for ob in kept if ob not in objects]
	for ob in away:
		scene.collection.objects.unlink(ob)
	group = None
	try:
		if lod_group:
			group = bpy.data.objects.new(lod_group, None)
			prep.claim("objects", group, lod_group)
			group["fbx_type"] = "LodGroup"
			scene.collection.objects.link(group)
			# Unreal reads each level without the group's transform. The writer turns only the top nodes from Z-up to
			# Y-up, so the group is turned against that (its node is written untouched) and each level carries the turn
			# itself, as the head's mesh does; without this the hair lay on its back, over a metre from the head
			group.rotation_euler = (math.radians(90.0), 0.0, 0.0)
			for ob in objects:
				ob.parent = group
				ob.matrix_parent_inverse = Matrix.Identity(4)
				ob.matrix_basis = group.rotation_euler.to_matrix().to_4x4().inverted()
		kw = FMT.fbx_args(prep, job)
		if lod_group:
			kw.update(object_types={"MESH", "ARMATURE", "EMPTY"}, use_custom_props=False)
		FMT.call(bpy.ops.export_scene.fbx, scene, filepath=path, **kw)
	finally:
		if group is not None:
			for ob in objects:
				ob.parent = prep.armature
				ob.matrix_parent_inverse = Matrix.Identity(4)
				ob.matrix_basis = Matrix.Identity(4)
			bpy.data.objects.remove(group)
		for ob in away:
			scene.collection.objects.link(ob)


def write_unreal_fbx(prep, job, res):
	_rig(prep, job)
	# FBX_SCALE_ALL puts the unit factor into the file's unit; after centimetres() that factor is 1
	job.options.setdefault("fbx", {}).setdefault("apply_scale_options", "FBX_SCALE_ALL")
	before = FMT._listing(job.out_dir)
	T.apply(prep, "unreal", job, job.out_dir)
	hair = {}
	for part, info in prep.lods.items():
		hair.setdefault(info["slot"], []).append((info["level"], prep.objects[part]))
	hair_files = []
	try:
		centimetres(prep.scene, prep.armature, list(prep.objects.values()))
		FMT.fbx_timeline(prep)
		main = [ob for part, ob in prep.objects.items() if part not in prep.lods]
		_write_one(prep, job, os.path.join(job.out_dir, prep.name + ".fbx"), main)
		for slot, levels in hair.items():
			name = f"{prep.name}_{X.label('hair_' + slot)}"
			_write_one(prep, job, os.path.join(job.out_dir, name + ".fbx"), [ob for _, ob in sorted(levels, key=lambda x: x[0])],
			           lod_group=name + "_LODGroup")
			hair_files.append(name)
			res.extra_meshes.append(os.path.join(job.out_dir, name + ".fbx"))
	finally:
		T.cleanup(prep)
	files = FMT._new_files(before, job.out_dir)
	files.append(_write_setup_script(prep, job, res, hair_files))
	files.append(_write_guide(prep, job, hair_files))
	files += _eye_recipe(prep, job)
	return files


def _eye_recipe(prep, job):
	if prep.eye_mode != "bones":
		return []
	path = os.path.join(job.out_dir, "FaceOffEyesUnreal.md")
	shutil.copyfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine_scripts", "FaceOffEyesUnreal.md"), path)
	return [path]


def _join(prep):
	"""Everything into the head object: one mesh, so that no two meshes in the file have shapes of the same names
	(Unreal's glTF importer would call them <mesh>_<number>_MorphTarget)."""
	head = prep.objects["head"]
	others = [ob for part, ob in prep.objects.items() if part != "head"]
	if not others:
		return
	for ob in [head] + others:
		if ob.data.uv_layers.active is not None:
			ob.data.uv_layers.active.name = "UVMap"
		if ob.data.shape_keys is None and head.data.shape_keys is not None:
			ob.shape_key_add(name="Basis", from_mix=False)
	vl = prep.scene.view_layers[0]
	vl.objects.active = head
	with bpy.context.temp_override(scene=prep.scene, view_layer=vl, active_object=head, object=head,
	                               selected_objects=[head] + others, selected_editable_objects=[head] + others):
		bpy.ops.object.join()
	for part in [p for p in prep.objects if p != "head"]:
		del prep.objects[part]
		prep.expected.pop(part, None)
	n = len(head.data.vertices)
	sk = head.data.shape_keys
	prep.expected["head"] = {"triangles": X.count_tris(head), "basis": X._co(sk.reference_key, n).reshape(-1, 3) if sk else
	                         np.array([v.co[:] for v in head.data.vertices], np.float32),
	                         "keys": {kb.name: X._co(kb, n).reshape(-1, 3) for kb in sk.key_blocks[1:]} if sk else {},
	                         "matrix": np.array(head.matrix_world)}


def write_unreal_gltf(prep, job, res):
	_rig(prep, job)
	return FMT.write_gltf(prep, job, res, "GLB", "unreal_gltf", after_textures=_join) + _eye_recipe(prep, job)


SETUP = '''# Run in Unreal Engine 5's Python console (Output Log > Python) after enabling the Python Editor Script Plugin, or
# File > Execute Python Script. Face-Off setup for {name}: imports the head (and hair) FBX beside this file, the
# textures, and makes a plain material for every slot. Checked with Unreal Engine 5.8.
import os

import unreal

FOLDER = os.path.dirname(os.path.abspath(__file__)).replace(chr(92), "/") if "__file__" in globals() else r"{folder}"
DEST = "/Game/Characters/{name}"
HAIR = {hair!r}
CLIPS = {clips!r}           # face clips in the head's FBX, imported as animations
MATERIALS = {materials!r}
tools = unreal.AssetToolsHelpers.get_asset_tools()


def run_task(filename, dest, options=None):
    task = unreal.AssetImportTask()
    task.filename = filename
    task.destination_path = dest
    task.automated = True
    task.replace_existing = True
    task.save = True
    if options is not None:
        task.options = options
    tools.import_asset_tasks([task])


def mesh_options(skeleton=None, lods=False, animations=False):
    opts = unreal.FbxImportUI()
    opts.import_mesh = True
    opts.import_as_skeletal = True
    opts.mesh_type_to_import = unreal.FBXImportType.FBXIT_SKELETAL_MESH
    opts.import_animations = animations
    opts.import_materials = False
    opts.import_textures = False
    if skeleton is not None:
        opts.skeleton = skeleton
    # set_editor_property: Unreal does not give these as plain attributes
    data = opts.skeletal_mesh_import_data
    for key, value in (("import_morph_targets", True), ("convert_scene", True), ("convert_scene_unit", False),
                       ("normal_import_method", unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS),
                       ("use_t0_as_ref_pose", False), ("import_mesh_lods", lods),
                       ("vertex_color_import_option", unreal.VertexColorImportOption.REPLACE)):
        data.set_editor_property(key, value)
    return opts


def skeletal_meshes(folder):
    found = []
    for path in unreal.EditorAssetLibrary.list_assets(folder, recursive=True, include_folder=False):
        asset = unreal.EditorAssetLibrary.load_asset(path)
        if isinstance(asset, unreal.SkeletalMesh):
            found.append(asset)
    return found


def texture(filename, kind):
    run_task(FOLDER + "/textures/" + filename, DEST + "/Textures")
    tex = unreal.load_asset(DEST + "/Textures/" + filename.rsplit(".", 1)[0])
    if tex and kind in ("normal", "orm"):
        tex.set_editor_property("srgb", False)
        tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_NORMALMAP
                                if kind == "normal" else unreal.TextureCompressionSettings.TC_MASKS)
        unreal.EditorAssetLibrary.save_loaded_asset(tex)
    return tex


def material(name, spec):
    edit = unreal.MaterialEditingLibrary
    path = DEST + "/Materials/M_" + name
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        unreal.EditorAssetLibrary.delete_asset(path)
    mat = tools.create_asset("M_" + name, DEST + "/Materials", unreal.Material, unreal.MaterialFactoryNew())
    mat.set_editor_property("used_with_skeletal_mesh", True)
    mat.set_editor_property("used_with_morph_targets", True)
    # lashes are blended: a hard cut breaks the fine lower strands into dashes
    soft = "lash_colour" in spec
    if spec["alpha"]:
        mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT if soft else unreal.BlendMode.BLEND_MASKED)
        mat.set_editor_property("two_sided", True)
        if not soft:
            mat.set_editor_property("opacity_mask_clip_value", 0.4)
    colour, output = None, ""
    if spec["albedo"]:
        colour = edit.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -600, 0)
        colour.set_editor_property("texture", texture(spec["albedo"], "albedo"))
        output = "RGB"
        if spec["alpha"]:
            edit.connect_material_property(colour, "A", unreal.MaterialProperty.MP_OPACITY if soft else
                                           unreal.MaterialProperty.MP_OPACITY_MASK)
    if spec["vertex_color"]:
        vertex = edit.create_material_expression(mat, unreal.MaterialExpressionVertexColor, -600, 250)
        if colour is None:
            colour, output = vertex, ""
        else:
            times = edit.create_material_expression(mat, unreal.MaterialExpressionMultiply, -300, 100)
            edit.connect_material_expressions(colour, output, times, "A")
            edit.connect_material_expressions(vertex, "", times, "B")
            colour, output = times, ""
    if colour is None:
        colour = edit.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -400, 0)
        colour.set_editor_property("constant", unreal.LinearColor(*spec["color"], 1.0))
    edit.connect_material_property(colour, output, unreal.MaterialProperty.MP_BASE_COLOR)
    # lid margins and linings, and hair and brow cards, seen edge-on must not shine (hair under a back light turned
    # into a grey cap at Unreal's default of 0.5)
    if spec["vertex_color"] and (not spec["albedo"] or spec["alpha"] and not soft):
        shine = edit.create_material_expression(mat, unreal.MaterialExpressionConstant, -300, 300)
        shine.set_editor_property("r", 0.15)
        edit.connect_material_property(shine, "", unreal.MaterialProperty.MP_SPECULAR)
    if spec["normal"]:
        bump = edit.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -600, 500)
        bump.set_editor_property("texture", texture(spec["normal"], "normal"))
        bump.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
        edit.connect_material_property(bump, "RGB", unreal.MaterialProperty.MP_NORMAL)
    rough = None
    if spec["orm"]:
        rough = edit.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -600, 750)
        rough.set_editor_property("texture", texture(spec["orm"], "orm"))
        rough.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_MASKS)
        edit.connect_material_property(rough, "G", unreal.MaterialProperty.MP_ROUGHNESS)
        edit.connect_material_property(rough, "B", unreal.MaterialProperty.MP_METALLIC)
    else:
        rough = edit.create_material_expression(mat, unreal.MaterialExpressionConstant, -300, 400)
        rough.set_editor_property("r", spec["roughness"])
        edit.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
    edit.recompile_material(mat)
    unreal.EditorAssetLibrary.save_loaded_asset(mat)
    return mat


made = dict((name, material(name, spec)) for name, spec in MATERIALS.items())
run_task(FOLDER + "/{name}.fbx", DEST, mesh_options(animations=bool(CLIPS)))
head = skeletal_meshes(DEST)[0]
for hair in HAIR:
    run_task(FOLDER + "/" + hair + ".fbx", DEST + "/Hair/" + hair, mesh_options(head.skeleton, True))
for mesh in skeletal_meshes(DEST):
    slots = mesh.get_editor_property("materials")
    changed = False
    for i in range(len(slots)):
        slot = slots[i]
        mat = made.get(str(slot.material_slot_name))
        if mat is not None:
            slot.set_editor_property("material_interface", mat)
            slots[i] = slot
            changed = True
    if changed:
        mesh.set_editor_property("materials", slots)
        unreal.EditorAssetLibrary.save_loaded_asset(mesh)
unreal.log("Face-Off: imported {name} into " + DEST)
'''


def _write_setup_script(prep, job, res, hair_files):
	p = os.path.join(job.out_dir, f"{prep.name}_unreal_setup.py")
	with open(p, "w", encoding="utf-8") as f:
		f.write(SETUP.format(name=prep.name, folder=job.out_dir.replace("\\", "/"), hair=hair_files,
		                     materials=prep.materials, clips=sorted(prep.clips)))
	return p


GUIDE = '''{name}: importing into Unreal Engine 5 (checked with 5.8)

The quick way: enable the Python Editor Script Plugin, then Tools > Execute Python Script and pick
{name}_unreal_setup.py. It imports everything into /Game/Characters/{name} and makes the materials.

By hand, import {name}.fbx with: Skeletal Mesh on, Import Morph Targets on, Normal Import Method "Import
Normals", Use T0 As Ref Pose off, Convert Scene on, Convert Scene Unit off, Import Uniform Scale 1.0, and Import
Animations on when you exported face clips. Textures are
in textures/ (T_*_BC base colour, T_*_N normal, T_*_ORM occlusion/roughness/metallic; sRGB off for N and ORM).
{hair}
Morph targets are named exactly as ARKit, so Live Link Face curves drive them with no remapping (Unreal leaves out a
shape that moves nothing, such as tongueOut on a head with no tongue).
{eyes}'''


def _write_guide(prep, job, hair_files):
	hair = eyes = ""
	if hair_files:
		hair = ("\nHair: " + ", ".join(h + ".fbx" for h in hair_files) + " - import each with Skeleton = the head's "
		        "skeleton and Import Mesh LODs on; add it to the character as a Skeletal Mesh Component whose Leader Pose "
		        "Component is the head.\n")
	if prep.eye_mode == "bones":
		eyes = ("\nEyes: the eyeballs turn on the bones eye_l and eye_r. Morph curves do not turn them: see "
		        "FaceOffEyesUnreal.md (beside this file) for the Animation Blueprint nodes. To have the eyeLook curves turn "
		        "them by themselves instead, export with eye movement \"shapes\".\n")
	elif prep.eye_mode == "shapes":
		eyes = "\nEyes: the eyeballs turn with the eyeLook morph targets; nothing to set up.\n"
	p = os.path.join(job.out_dir, "IMPORT_IN_UNREAL.txt")
	with open(p, "w", encoding="utf-8") as f:
		f.write(GUIDE.format(name=prep.name, hair=hair, eyes=eyes))
	return p


def unreal_installed():
	"""Path of an Unreal Engine 5 install if one is found in the usual places, else ''."""
	for root in (r"C:\Program Files\Epic Games", r"D:\Program Files\Epic Games", r"C:\Epic Games"):
		if os.path.isdir(root):
			for d in os.listdir(root):
				if d.startswith("UE_"):
					return os.path.join(root, d)
	return ""


X.WRITERS["unreal_fbx"] = write_unreal_fbx
X.WRITERS["unreal_gltf"] = write_unreal_gltf
