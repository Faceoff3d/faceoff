# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Format writers for the export core (P5-04): FBX for games, GLB and glTF, OBJ, and the test writer "blend".
Each writer is write(prep, job, res) -> list of files, registered in export_core.WRITERS. The engine writers
(export_godot.py, export_unreal.py) build on the helpers here and are imported at the bottom.

Every call into Blender's own exporters runs with the temporary scene as the active scene, never the owner's.
Options Blender's exporters do not know (they change between Blender versions) are dropped, not passed.
"""
import os

import bpy
import numpy as np

from . import export_core as X
from . import shape_keys as SK
from . import export_textures as T


# written by the command line beside the export while it runs: not files of the export
_RUN_FILES = ("export_blender.log", "export_job.json")


def _listing(folder):
	"""{path: what changes when it is written} for every file under folder."""
	out = {}
	for base, dirs, files in os.walk(folder):
		dirs[:] = [d for d in dirs if d != ".godot"]          # an open Godot editor writes its cache there
		for fn in files:
			p = os.path.join(base, fn)
			try:
				st = os.stat(p)
			except OSError:
				continue
			out[p] = (st.st_mtime_ns, st.st_size)
	return out


def accepted(op, **kw):
	"""Keep only the keyword arguments the operator really has."""
	props = set(op.get_rna_type().properties.keys())
	return {k: v for k, v in kw.items() if k in props}


def call(op, scene, **kw):
	"""Run an export operator with `scene` as the active scene."""
	vl = scene.view_layers[0]
	with bpy.context.temp_override(scene=scene, view_layer=vl):
		r = op(**accepted(op, **kw))
	if "FINISHED" not in r:
		raise X.ExportError(f"Blender's exporter did not finish ({r}).")


def _new_files(before, folder):
	"""The files an export wrote: new ones, and those of an earlier export that it wrote over."""
	return sorted(p for p, mark in _listing(folder).items()
	              if before.get(p) != mark and os.path.basename(p) not in _RUN_FILES)


# ---------------------------------------------------------------- test writer
def write_blend(prep, job, res):
	path = os.path.join(job.out_dir, f"{prep.name}.blend")
	bpy.data.libraries.write(path, {prep.scene}, fake_user=True)
	return [path]


# ---------------------------------------------------------------- glTF
def gltf_args(prep, job, fmt):
	return dict(export_format=fmt, use_selection=False, use_active_scene=True, export_apply=False, export_morph=True,
	            export_morph_normal=True, export_animations=bool(prep.clips), export_animation_mode="NLA_TRACKS",
	            export_force_sampling=True, export_skins=prep.armature is not None, export_cameras=False,
	            export_lights=False, export_yup=True, export_image_format="AUTO", export_materials="EXPORT",
	            export_texcoords=True, export_normals=True, export_extras=False, export_optimize_animation_size=False)


def write_gltf(prep, job, res, fmt="GLB", layout="glb", after_textures=None):
	before = _listing(job.out_dir)
	T.apply(prep, layout, job, job.out_dir)
	if after_textures is not None:
		after_textures(prep)
	ext = ".glb" if fmt == "GLB" else ".gltf"
	path = os.path.join(job.out_dir, prep.name + ext)
	kw = gltf_args(prep, job, fmt)
	kw.update(job.options.get("gltf", {}))
	if fmt != "GLB":
		kw["export_texture_dir"] = "textures"
	try:
		call(bpy.ops.export_scene.gltf, prep.scene, filepath=path, **kw)
	finally:
		T.cleanup(prep)
	return _new_files(before, job.out_dir)


def write_glb(prep, job, res):
	return write_gltf(prep, job, res, "GLB", "glb")


def write_gltf_separate(prep, job, res):
	return write_gltf(prep, job, res, "GLTF_SEPARATE", "gltf")


# ---------------------------------------------------------------- FBX
# The values FaceBuilder's "FBX for games" sets: selection only, no all-actions, no NLA strips, no leaf bones,
# smoothing by face, -Z forward, Y up, Apply Transform on. Modifiers are off here: the core applied what it could.
FBX_FOR_GAMES = dict(use_selection=False, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                     add_leaf_bones=False, mesh_smooth_type="FACE", axis_forward="-Z", axis_up="Y",
                     bake_space_transform=True, use_mesh_modifiers=False, use_tspace=True, global_scale=1.0,
                     apply_scale_options="FBX_SCALE_NONE", path_mode="RELATIVE", embed_textures=False,
                     object_types={"MESH", "ARMATURE"}, use_active_collection=False, batch_mode="OFF")


def fbx_args(prep, job):
	kw = dict(FBX_FOR_GAMES)
	if prep.armature is not None:
		kw["bake_space_transform"] = False          # experimental and broken with armatures (Blender's own note)
	if prep.clips:
		kw.update(bake_anim=True, bake_anim_use_nla_strips=True, bake_anim_use_all_actions=False,
		          bake_anim_simplify_factor=0.0, bake_anim_force_startend_keying=True)
	else:
		kw["bake_anim"] = False
	kw.update(job.options.get("fbx", {}))
	return kw


TAKE_GAP = 10       # frames between two clips on the FBX's one timeline


def fbx_timeline(prep):
	"""Blender's FBX writer makes one take for each NLA strip of an *object*. Shape keys' strips are not an object's, so
	without this a clip that moves no bone was left out of the file, and a take held what every clip does at once. The
	clips are laid end to end: each clip's strips (shapes and bones) get a stretch of time of their own, and one object
	(the rig, or the head) carries a strip over that stretch. Call once, on the temporary copies, before writing."""
	if not prep.clips:
		return
	carrier = prep.armature or prep.objects["head"]
	owners = [ob.data.shape_keys for ob in prep.objects.values() if ob.data.shape_keys]
	if prep.armature is not None:
		owners.append(prep.armature)
	start = 0
	for name, info in prep.clips.items():
		span = max(int(info["frames"]), 1)
		carried = False
		for owner in owners:
			ad = owner.animation_data
			for track in (ad.nla_tracks if ad is not None else ()):
				if track.name != name:
					continue
				for strip in track.strips:
					strip.extrapolation = "NOTHING"
					strip.frame_start_ui = start           # moves the strip; its length stays
				carried = carried or owner == carrier
		if not carried:                                    # a clip of shapes only: a still strip on the carrier
			ad = carrier.animation_data_create()
			carrier.keyframe_insert("location", frame=0)
			carrier.keyframe_insert("location", frame=span)
			action, slot = ad.action, ad.action_slot
			action.name = name + "_take"
			ad.action = None
			track = ad.nla_tracks.new()
			track.name = name
			strip = track.strips.new(name, start, action)
			strip.action_slot = slot
			strip.extrapolation = "NOTHING"
		start += span + TAKE_GAP


def write_fbx(prep, job, res, layout="fbx"):
	before = _listing(job.out_dir)
	T.apply(prep, layout, job, job.out_dir)
	path = os.path.join(job.out_dir, prep.name + ".fbx")
	fbx_timeline(prep)
	try:
		call(bpy.ops.export_scene.fbx, prep.scene, filepath=path, **fbx_args(prep, job))
	finally:
		T.cleanup(prep)
	return _new_files(before, job.out_dir)


# ---------------------------------------------------------------- OBJ
def _obj_call(scene, path, **kw):
	base = dict(export_selected_objects=False, apply_modifiers=False, export_uv=True, export_normals=True,
	            export_materials=True, path_mode="RELATIVE", forward_axis="NEGATIVE_Z", up_axis="Y",
	            export_triangulated_mesh=False, export_pbr_extensions=False)
	base.update(kw)
	call(bpy.ops.wm.obj_export, scene, filepath=path, **base)


def write_obj(prep, job, res):
	"""The neutral (fitted) character as one OBJ with its MTL and textures. With options["per_expression"], also one
	OBJ per ARKit shape (the head only, shape at 1, same vertex order) as <Name>_<shape>.obj in a folder."""
	before = _listing(job.out_dir)
	T.apply(prep, "obj", job, job.out_dir)
	path = os.path.join(job.out_dir, prep.name + ".obj")
	try:
		_obj_call(prep.scene, path, export_pbr_extensions=bool(job.options.get("pbr", False)))
		if job.options.get("per_expression"):
			_obj_expressions(prep, job)
	finally:
		T.cleanup(prep)
	return _new_files(before, job.out_dir)


def _obj_expressions(prep, job):
	head = prep.objects["head"]
	folder = os.path.join(job.out_dir, "expressions")
	os.makedirs(folder, exist_ok=True)
	sk = head.data.shape_keys
	if not sk:
		return
	sc = bpy.data.scenes.new("FaceOff_export_expr")
	me = head.data.copy()
	ob = bpy.data.objects.new("expr", me)
	sc.collection.objects.link(ob)
	ob.matrix_world = head.matrix_world.copy()      # the same place as the head in <Name>.obj
	SK.clear_keys(ob)
	me = ob.data
	for name, co in prep.expected["head"]["keys"].items():
		me.vertices.foreach_set("co", np.ascontiguousarray(co, np.float32).ravel())
		me.update()
		ob.name = f"{prep.name}_{name}"
		_obj_call(sc, os.path.join(folder, f"{prep.name}_{name}.obj"), export_materials=False)


X.WRITERS.update({"blend": write_blend, "glb": write_glb, "gltf": write_gltf_separate, "fbx": write_fbx, "obj": write_obj})

from . import export_godot, export_unreal, export_metahuman      # noqa: E402,F401  (they register godot, unreal_fbx, unreal_gltf, metahuman)
