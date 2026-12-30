# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Run inside Unreal Engine 5.8 (Tools > Execute Python Script...). Face-Off copies this file unchanged beside
metahuman.json and the textures; everything about the character is read from there.

It makes (or reuses) the MetaHuman Creator asset /Game/FaceOff/<Name>/MHC_<Name>, fits its face vertex for
vertex, applies the skin textures and saves. It never rigs, downloads or sends anything to Epic. The outcome is
written to make_metahuman_log.json beside this file."""
import json
import os
import traceback

import unreal

COUNTS = {"head": 24049, "left_eye": 770, "right_eye": 770}


class Stop(Exception):
	pass


def load(folder):
	with open(os.path.join(folder, "metahuman.json"), encoding="utf-8") as f:
		data = json.load(f)
	if data.get("format") != "faceoff-metahuman" or data.get("version") != 1:
		raise Stop("metahuman.json is not from this version of Face-Off.")
	for key, count in COUNTS.items():
		if len(data.get(key, ())) != count:
			raise Stop("metahuman.json is damaged: wrong number of points for the " + key)
	return data


def import_texture(path, dest, name):
	task = unreal.AssetImportTask()
	for key, value in (("filename", path), ("destination_path", dest), ("destination_name", name),
	                   ("automated", True), ("replace_existing", True), ("save", True)):
		task.set_editor_property(key, value)
	unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
	asset = unreal.load_asset(dest + "/" + name)
	if asset is None:
		raise Stop("Unreal could not import " + path)
	return asset


def character(dest, name):
	path = dest + "/MHC_" + name
	if unreal.EditorAssetLibrary.does_asset_exist(path):
		asset = unreal.load_asset(path)
		if not isinstance(asset, unreal.MetaHumanCharacter):
			raise Stop(path + " exists and is not a MetaHuman character.")
		return asset
	asset = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
		asset_name="MHC_" + name, package_path=dest, asset_class=unreal.MetaHumanCharacter,
		factory=unreal.new_object(type=unreal.MetaHumanCharacterFactoryNew))
	if asset is None:
		raise Stop("Unreal could not create " + path)
	return asset


def vectors(points):
	return [unreal.Vector(float(x), float(y), float(z)) for x, y, z in points]


def fit(sub, mhc, data):
	options = unreal.FitToTargetOptions()
	# scaling: MetaHuman sizes the head to its body; the shape (proportions) is untouched
	options.set_editor_property("alignment_options", unreal.MetaHumanAlignmentOptions.SCALING_ROTATION_TRANSLATION)
	options.set_editor_property("adapt_neck", True)
	# True is what keeps the shape exact: it turns off MetaHuman's own detail layer ("Texture Position Offset"),
	# which otherwise smooths the fitted face and adds generic detail on top of it
	options.set_editor_property("disable_high_frequency_delta", True)
	params = unreal.MetaHumanCharacterFitToVerticesParams()
	params.set_editor_property("options", options)
	params.set_editor_property("head_vertices", vectors(data["head"]))
	params.set_editor_property("left_eye_vertices", vectors(data["left_eye"]))
	params.set_editor_property("right_eye_vertices", vectors(data["right_eye"]))
	if not sub.fit_state_to_target_vertices(mhc, params):
		raise Stop("MetaHuman refused the face fit (see the Output Log). A rigged character must have its rig "
		           "removed first.")
	sub.commit_face_state(mhc)


def skin(sub, mhc, face, body):
	# twice: the first commit may rebuild MetaHuman's own skin, the second applies the overrides
	for _ in range(2):
		settings = mhc.get_editor_property("skin_settings")
		over = settings.get_editor_property("texture_material_overrides")
		textures = over.get_editor_property("texture_overrides")
		types = unreal.FaceTextureType
		faces = {types.BASECOLOR: face}
		# the colour maps used while the face moves, or the skin changes colour with every expression
		for extra in ("BASECOLOR_ANIMATED_CM1", "BASECOLOR_ANIMATED_CM2", "BASECOLOR_ANIMATED_CM3"):
			if hasattr(types, extra):
				faces[getattr(types, extra)] = face
		textures.set_editor_property("face", faces)
		textures.set_editor_property("body", {unreal.BodyTextureType.BODY_BASECOLOR: body})
		over.set_editor_property("texture_overrides", textures)
		over.set_editor_property("enable_texture_overrides", True)
		settings.set_editor_property("texture_material_overrides", over)
		sub.commit_skin_settings(mhc, settings)


def no_override(sub, mhc):
	"""An export without textures: an override left by an earlier run is switched off."""
	settings = mhc.get_editor_property("skin_settings")
	over = settings.get_editor_property("texture_material_overrides")
	if over.get_editor_property("enable_texture_overrides") is True:
		over.set_editor_property("enable_texture_overrides", False)
		settings.set_editor_property("texture_material_overrides", over)
		sub.commit_skin_settings(mhc, settings)


def main(folder):
	log = {"ok": False, "steps": []}
	try:
		data = load(folder)
		if not hasattr(unreal, "MetaHumanCharacterEditorSubsystem"):
			raise Stop("Enable the 'MetaHuman Creator' plugin (Edit > Plugins), restart, and run this again.")
		sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
		name = data["name"]
		dest = "/Game/FaceOff/" + name
		mhc = character(dest, name)
		log["asset"] = dest + "/MHC_" + name
		added = False
		if not sub.is_object_added_for_editing(mhc):
			if not sub.try_add_object_to_edit(mhc):
				raise Stop("MetaHuman Creator could not open the character. Is 'MetaHuman Creator Core Data' "
				           "installed for this engine?")
			added = True
		try:
			fit(sub, mhc, data)
			log["steps"].append("face fitted")
			if data.get("face_texture") and data.get("body_texture"):
				face = import_texture(os.path.join(folder, data["face_texture"]), dest, "T_" + name + "_Face_BC")
				body = import_texture(os.path.join(folder, data["body_texture"]), dest, "T_" + name + "_Body_BC")
				skin(sub, mhc, face, body)
				log["steps"].append("skin textures applied")
			else:
				no_override(sub, mhc)
			try:
				value = mhc.get_editor_property("face_evaluation_settings").get_editor_property("high_frequency_delta")
				log["texture_position_offset"] = float(value)
			except Exception as e:
				log["texture_position_offset"] = "not read: %s" % e
			if not unreal.EditorAssetLibrary.save_loaded_asset(mhc, False):
				raise Stop("The character could not be saved.")
			log["steps"].append("saved")
			log["ok"] = True
		finally:
			if added:
				sub.remove_object_to_edit(mhc)
	except Stop as e:
		log["error"] = str(e)
	except Exception:
		log["error"] = traceback.format_exc()
	with open(os.path.join(folder, "make_metahuman_log.json"), "w", encoding="utf-8") as f:
		json.dump(log, f, indent=1)
	if log["ok"]:
		unreal.log("Face-Off: made " + log["asset"] + ". Open it in MetaHuman Creator to finish (rig, textures, "
		           "assemble).")
	else:
		unreal.log_error("Face-Off: " + log["error"])
	return log


if __name__ == "__main__":
	main(os.path.dirname(os.path.abspath(__file__)))
