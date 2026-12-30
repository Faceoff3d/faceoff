# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Test animations and a small export of a rigged head (P8-05), inside Blender. The full export (Phase 5) is not
in this branch: this writes only what the engine checks need, from copies, and leaves the scene as it was.

    clips(names)                  {name: [(seconds, {ARKit key: value}), ...]}: the six test clips
    own_clips(head)               the head's own animations (its action and NLA tracks), sampled at every frame
    add_test_clips(session)       the six clips as NLA tracks on the head's shapes, to play in Blender (the bones
                                  follow through their drivers); remove_test_clips takes them off again
    export(session, path)         GLB or FBX (by the file's ending) with the bones, the 52 shapes, the six test
                                  clips and the head's own animations, bones baked by face_drive.bake_clip_bones;
                                  writes <file>.faceoff_check.json, what an engine check should find in it
"""
import json
import math
import os
import shutil

import bpy
import numpy as np
from mathutils import Vector

from . import blendshapes as B
from . import engine as E
from . import eyes as EY
from . import face_drive as FD
from . import face_pose as P
from . import rig as R
from . import rig_standard as RS
from . import weights as W

FPS = 30
CHECK = ".faceoff_check.json"           # beside an export: the bones, shapes and clips it holds (engine_check.py)
TEST_NAMES = ("test_rom", "test_eyes", "test_jaw", "face_idle", "face_talk", "face_smile")
ENGINE_SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine_scripts")


def arkit_names(head):
	known = set(P.JAW_KEYS) | set(EY.LOOK_KEYS)
	prefixes = ("brow", "cheek", "eye", "jaw", "mouth", "nose", "tongue")
	return [k.name for k in head.data.shape_keys.key_blocks[1:] if k.name.startswith(prefixes) or k.name in known]


def _need_shapes(head):
	if head.data.shape_keys is None or not arkit_names(head):
		raise RuntimeError("The head has no expression shapes, which the test animations move. Add the ARKit "
		                   "expressions first (or export with section 7, Export).")


def clips(names):
	def step(*poses, each=0.5):
		out, t = [(0.0, {})], 0.0
		for pose in poses:
			out += [(t + each / 2, pose), (t + each, {})]
			t += each
		return out

	both = lambda k, v: {k + "Left": v, k + "Right": v}     # noqa: E731
	gaze = [{"eyeLookOutLeft": 1, "eyeLookInRight": 1}, {"eyeLookInLeft": 1, "eyeLookOutRight": 1},
	        both("eyeLookUp", 1), both("eyeLookDown", 1), both("eyeLookIn", 0.5), both("eyeBlink", 1)]
	talk = [{"jawOpen": a, "mouthFunnel": f} for a, f in ((0.35, 0), (0.1, 0.6), (0.5, 0), (0.15, 0.3), (0.4, 0))]
	return {"test_rom": step(*[{n: 1.0} for n in names]),
	        "test_eyes": step(*gaze, each=1.0),
	        "test_jaw": step({"jawOpen": 1}, {"jawLeft": 1}, {"jawRight": 1}, {"jawForward": 1}, each=1.0),
	        "face_idle": [(0.0, {}), (1.9, {}), (2.0, both("eyeBlink", 1)), (2.15, {}), (3.0, {})],
	        "face_talk": step(*talk, each=0.3),
	        "face_smile": [(0.0, {}), (0.5, both("mouthSmile", 0.8)), (1.5, both("mouthSmile", 0.8)), (2.0, {})]}


def _coords(block, n):
	co = np.empty(n * 3, np.float32)
	block.data.foreach_get("co", co)
	return co.reshape(n, 3).astype(float)


def _rest_world(ob):
	"""Where a part stands with the face at rest. Its own settings, under those of what it hangs on: hair is
	parented to the head, so its own settings alone leave it behind when the head has been moved."""
	if ob.parent is None:
		return ob.matrix_basis.copy()
	if ob.parent_type == "OBJECT":
		return _rest_world(ob.parent) @ ob.matrix_parent_inverse @ ob.matrix_basis
	return ob.matrix_world.copy()


def _copy_mesh(ob, names, bones):
	"""A new mesh with the fitted shape as its base and only the ARKit shapes (with Phase 9's eyelid
	corrections folded in). Returns the new object."""
	me = ob.data
	if ob.mode == "EDIT":           # in Edit mode the mesh's own arrays are empty: read a copy of what is on screen
		ob.update_from_editmode()
		me = ob.data.copy()         # removed with the export's other temporary data
	n = len(me.vertices)
	keys = me.shape_keys.key_blocks if me.shape_keys else None
	base = _coords(keys[0], n) if keys else np.array([v.co for v in me.vertices])
	shaped, deltas = base.copy(), {}
	if keys:
		for kb in keys[1:]:
			if kb.mute:                                 # a bone does this one's work
				continue
			name = FD.base_key(EY.base_key(kb.name))        # a companion shape goes into its ARKit shape
			if name in names:
				deltas[name] = deltas.get(name, 0) + _coords(kb, n) - base
			elif not kb.name.startswith((EY.BLINK_FIX, FD.BONE_FIX)):     # the fit, the starting shape, the lid snap
				shaped += kb.value * (_coords(kb, n) - base)
	new = bpy.data.meshes.new(ob.name)
	new.from_pydata(shaped.tolist(), [], [tuple(p.vertices) for p in me.polygons])
	for i, p in enumerate(new.polygons):
		p.use_smooth, p.material_index = me.polygons[i].use_smooth, me.polygons[i].material_index
	for m in me.materials:
		new.materials.append(m)
	for uv in me.uv_layers:
		data = np.empty(len(me.loops) * 2, np.float32)
		uv.data.foreach_get("uv", data)
		new.uv_layers.new(name=uv.name).data.foreach_set("uv", data)
	for col in me.color_attributes:                  # hair's darker root, the lid margins and linings
		if col.domain == "POINT":
			data = np.empty(n * 4, np.float32)
			col.data.foreach_get("color", data)
			new.color_attributes.new(col.name, col.data_type, col.domain).data.foreach_set("color", data)
	out = bpy.data.objects.new(ob.name, new)
	for prop in (EY.PROP, "faceoff_hair"):
		if prop in ob:
			out[prop] = ob[prop]
	out.matrix_world = _rest_world(ob)
	for g in ob.vertex_groups:
		out.vertex_groups.new(name=g.name)
	for v in me.vertices:
		for g in v.groups:
			if ob.vertex_groups[g.group].name in bones:
				out.vertex_groups[g.group].add([v.index], g.weight, "REPLACE")
	if deltas:
		out.shape_key_add(name="Basis", from_mix=False)
		for name in names:                       # every mesh with shapes lists them in the head's order
			if name in deltas:
				kb = out.shape_key_add(name=name, from_mix=False)
				kb.data.foreach_set("co", (shaped + deltas[name]).astype(np.float32).ravel())
	return out


def _push(owner, name, frames=None):
	"""The keys just inserted on `owner` become the NLA track `name`."""
	FD.push_track(owner, name)


def _key_shapes(meshes, frames):
	"""Shape keys for a clip on every mesh that has the clip's shapes."""
	used = sorted({k for _, pose in frames for k in pose})
	for seconds, pose in frames:
		f = 1 + round(seconds * FPS)
		for ob in meshes:
			kbs = ob.data.shape_keys.key_blocks
			for k in used:
				if k in kbs:
					kbs[k].value = pose.get(k, 0.0)
					kbs[k].keyframe_insert("value", frame=f)


def _animate(arm, meshes, mapping, own=None):
	names = [k.name for k in meshes[0].data.shape_keys.key_blocks[1:]]
	every = dict(clips(names))
	every.update(own or {})
	for clip, frames in every.items():
		_key_shapes(meshes, frames)
		for ob in meshes:
			_push(ob.data.shape_keys, clip, 0)
			for kb in ob.data.shape_keys.key_blocks[1:]:
				kb.value = 0.0
		FD.bake_clip_bones(arm, frames, mapping, clip, fps=FPS)
	return sorted(every)


def own_clips(head):
	"""{name: [(seconds, {ARKit: value})]} of the head's own shape animation: its action and each NLA strip's
	action, sampled at every frame (the test clips add_test_clips made are left out)."""
	from . import blendshapes as B
	keys = head.data.shape_keys
	ad = keys.animation_data if keys is not None else None
	if ad is None:
		return {}
	actions = []
	if ad.action is not None:
		actions.append((ad.action.name, ad.action))
	for track in ad.nla_tracks:
		if _ours(track):
			continue
		for strip in track.strips:
			if strip.action is not None and all(strip.action != a for _, a in actions):
				actions.append((track.name if len(track.strips) == 1 else strip.name, strip.action))
	known = set(arkit_names(head))
	sc = bpy.context.scene
	fps = sc.render.fps / (sc.render.fps_base or 1.0)
	out = {}
	for name, act in actions:
		curves = {}
		for fc in B._fcurves(act, keys):
			p = fc.data_path
			if p.startswith('key_blocks["') and p.endswith('"].value') and p[12:-8] in known:
				curves[p[12:-8]] = fc
		if not curves or name in TEST_NAMES:
			continue
		first, last = (int(round(v)) for v in act.frame_range)
		out[name] = [((f - first) / fps, {k: float(fc.evaluate(f)) for k, fc in curves.items()})
		             for f in range(first, last + 1)]
	return out


def _ours(track):
	"""An NLA track that add_test_clips made: a test clip's name, its one strip's action named after it."""
	return track.name in TEST_NAMES and len(track.strips) == 1 and track.strips[0].action is not None 		and track.strips[0].action.name.startswith(track.name + "_")


def _driven(keys, name):
	ad = keys.animation_data
	path = f'key_blocks["{name}"].value'
	return ad is not None and any(fc.data_path == path for fc in ad.drivers)


def add_test_clips(session):
	"""The six clips as NLA tracks on the head's shapes (and on each bound mesh's own same-named shapes that no
	driver moves). Only test_rom plays; solo another track to see it. Returns the clip names."""
	head = E.head_object(session)
	_need_shapes(head)
	remove_test_clips(session)
	names = arkit_names(head)
	meshes = [head] + [o for o in W.bound_objects(session) if o is not head and o.data.shape_keys is not None
	                   and any(n in o.data.shape_keys.key_blocks and not _driven(o.data.shape_keys, n) for n in names)]
	keep = {}
	for ob in meshes:
		ad = ob.data.shape_keys.animation_data_create()
		keep[ob] = (ad.action, [kb.value for kb in ob.data.shape_keys.key_blocks])
		ad.action = None
	made = clips(names)
	for clip in reversed(list(made)):
		for ob in meshes:
			keys = ob.data.shape_keys
			sub = [(t, {k: v for k, v in pose.items() if not _driven(keys, k)}) for t, pose in made[clip]]
			_key_shapes([ob], sub)
			_push(keys, clip, 0)
			keys.animation_data.nla_tracks[-1].mute = clip != "test_rom"
	for ob, (action, values) in keep.items():
		ob.data.shape_keys.animation_data.action = action
		for kb, v in zip(ob.data.shape_keys.key_blocks, values):
			kb.value = v
	sc = bpy.context.scene
	sc.frame_end = max(sc.frame_end, 1 + round(max(f[-1][0] for f in made.values()) * sc.render.fps))
	return list(made)


def remove_test_clips(session):
	"""Take the tracks add_test_clips made (and their actions) off again. Returns how many tracks."""
	n = 0
	for ob in [E.head_object(session)] + W.bound_objects(session):
		keys = ob.data.shape_keys if ob.type == "MESH" else None
		ad = keys.animation_data if keys is not None else None
		if ad is None:
			continue
		for track in [t for t in ad.nla_tracks if _ours(t)]:
			actions = [st.action for st in track.strips if st.action is not None]
			ad.nla_tracks.remove(track)
			for a in actions:
				if a.users == 0:
					bpy.data.actions.remove(a)
			n += 1
	return n


def face_only_glb(path, face):
	"""Drop the animation channels of every bone that is not a face bone from a GLB (the exporter samples the whole
	skeleton of a character with a body; a face clip must key only face bones and shapes, so that it can lie over a
	body clip in an engine). Returns how many channels went."""
	import struct
	with open(path, "rb") as f:
		data = f.read()
	length = struct.unpack_from("<I", data, 12)[0]
	doc = json.loads(data[20:20 + length])
	joints = {j for skin in doc.get("skins", []) for j in skin.get("joints", [])}
	gone = 0
	for anim in doc.get("animations", []):
		keep = [c for c in anim["channels"] if c["target"].get("node") not in joints
		        or doc["nodes"][c["target"]["node"]].get("name") in face]
		gone += len(anim["channels"]) - len(keep)
		used = sorted({c["sampler"] for c in keep})
		new = {old: i for i, old in enumerate(used)}
		anim["samplers"] = [anim["samplers"][i] for i in used]
		for c in keep:
			c["sampler"] = new[c["sampler"]]
		anim["channels"] = keep
	if not gone:
		return 0
	text = json.dumps(doc, separators=(",", ":")).encode("utf-8")
	text += b" " * (-len(text) % 4)
	rest = data[20 + length:]
	out = data[:12] + struct.pack("<I", len(text)) + data[16:20] + text + rest
	out = out[:8] + struct.pack("<I", len(out)) + out[12:]
	with open(path, "wb") as f:
		f.write(out)
	return gone


def _plain_materials(session, scene, meshes, path):
	"""Materials that only Blender can draw (the eye shader, the hair colouring, the lids' vertex colours) become
	plain ones with pictures, as in the other exports (export_textures.py). Returns the Prepared to clean up."""
	from . import export_core as X
	from . import export_textures as T
	name = X.safe_name(os.path.splitext(os.path.basename(path))[0])
	prep = X.Prepared(scene=scene, name=name, session=session)
	head = E.head_object(session).name.removesuffix(".source")
	for ob in meshes:
		role = str(ob.get(EY.PROP, ""))
		if role:
			key = "eyes_" + role[-1] if role.startswith("ball_") else role
		elif "faceoff_hair" in ob:
			key = "hair_" + str(ob["faceoff_hair"])
		else:
			key = X.part_of(ob.name, head)
		while key in prep.objects:
			key += "_2"
		prep.objects[key] = ob
	fbx = path.lower().endswith(".fbx")
	T.apply(prep, "fbx" if fbx else "glb", X.ExportJob(), os.path.dirname(os.path.abspath(path)))
	return prep


def export(session, path):
	"""Returns {"path", "bones", "shapes", "clips"}."""
	arm = R.find(session)
	if arm is None:
		raise RuntimeError("Add the face bones first.")
	if arm[R.MODE] != "shapes":
		raise RuntimeError("Export works in the 'Shapes own the skin' mode. Switch the face drive first.")
	head = E.head_object(session)
	_need_shapes(head)
	names = arkit_names(head)
	from . import face_drive
	mapping = face_drive.jaw_map(arm, head)
	from . import export_eyes as EX
	# the eye shadow and tear line need an engine shader of their own: in an FBX they would be solid patches
	# the head always goes (hidden or not); other parts hidden from renders are left out
	originals = [arm] + [o for o in W.bound_objects(session) if (o is head or not o.hide_render)
	                     and not (path.lower().endswith(".fbx") and EX.role_of(o).startswith(EX.SEE_THROUGH))]
	old_names = {o: o.name for o in originals}
	from . import export_core as X
	from . import export_textures as T
	before_data = X.snapshot()
	fbx = path.lower().endswith(".fbx")
	# Unreal drops an armature object called "Armature"; any other name becomes one more bone at the root
	other = bpy.data.objects.get("Armature") if fbx else None
	if other is not None and other not in originals:
		other.name = "Armature.source"
	own = own_clips(head)
	actions_before = set(bpy.data.actions)
	scene, before = bpy.data.scenes.new("FaceOff export"), bpy.context.window.scene
	made = []
	try:
		for o in originals:
			o.name = o.name + ".source"
		scene.render.fps = FPS
		bpy.context.window.scene = scene
		arm2 = bpy.data.objects.new(old_names[arm], arm.data.copy())
		arm2.matrix_world = arm.matrix_basis
		scene.collection.objects.link(arm2)
		made.append(arm2)
		meshes = []
		for ob in originals[1:]:
			new = _copy_mesh(ob, names, set(arm.data.bones.keys()))
			new.name = old_names[ob]
			scene.collection.objects.link(new)
			made.append(new)
			meshes.append(new)
		bpy.context.view_layer.update()
		for new in meshes:
			new.parent = arm2
			new.matrix_parent_inverse = arm2.matrix_world.inverted()
			new.modifiers.new(W.MODIFIER, "ARMATURE").object = arm2
		shaped = [m for m in meshes if m.data.shape_keys]
		head_first = sorted(shaped, key=lambda m: m.name != old_names[head])
		clip_names = _animate(arm2, head_first, mapping, own)
		for o in made:
			o.select_set(True)
		os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
		prepared = _plain_materials(session, scene, meshes, path)
		if fbx:
			from . import export_unreal
			arm2.name = "Armature"
			bpy.context.view_layer.update()
			export_unreal.centimetres(scene, arm2, meshes)     # bones at scale 1 in Unreal
			bpy.ops.export_scene.fbx(filepath=path, use_selection=True, add_leaf_bones=False, bake_anim=True,
			                         bake_anim_use_nla_strips=True, bake_anim_use_all_actions=False,
			                         bake_anim_simplify_factor=0.0, object_types={"ARMATURE", "MESH"},
			                         apply_scale_options="FBX_SCALE_ALL")
		else:
			bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, use_active_scene=True,
			                          export_animation_mode="NLA_TRACKS", export_morph=True, export_skins=True,
			                          export_apply=False, export_optimize_animation_size=True,
			                          export_optimize_animation_keep_anim_armature=True)
			face_only_glb(path, [b["name"] for b in RS.load_standard()["bones"]])
		T.cleanup(prepared)
		folder = os.path.dirname(os.path.abspath(path))
		for f in ("faceoff_face_driver.gd", "FaceOffFaceDriver.md", "faceoff_eyes.gd", "FaceOffEyesUnreal.md"):
			shutil.copyfile(os.path.join(ENGINE_SCRIPTS, f), os.path.join(folder, f))
		with open(P.MAP, encoding="utf-8") as f:
			numbers = json.load(f)
		numbers["head_kind"] = kind = "female" if head.get("faceoff_default_head") == "female" else "male"
		numbers["heads"][kind] = mapping            # a character's own measured travel, when it has one
		with open(os.path.join(folder, "arkit_bone_map.json"), "w", encoding="utf-8") as f:
			json.dump(numbers, f, indent=1)
		every = dict(clips(names))
		every.update(own)
		expect = {"bones": {b.name: b.parent.name if b.parent else "" for b in arm.data.bones},
		          "face_bones": [b["name"] for b in RS.load_standard()["bones"]], "shapes": names,
		          "head": old_names[head], "head_kind": kind,
		          "clips": {c: round(f[-1][0] + 1.0 / FPS, 4) for c, f in every.items()},
		          "eyes": {sd: old_names[o] for o in originals for sd in ("l", "r")
		                   if str(o.get(EY.PROP, "")) == "ball_" + sd.upper()},
		          "jaw_open_deg": round(math.degrees(math.sqrt(sum(v * v for v in mapping["jaw"]["jawOpen"]["turn"]))), 4),
		          "eye_out_deg": mapping["eyes"]["out_deg"], "driver": "faceoff_face_driver.gd",
		          "map": "arkit_bone_map.json"}
		with open(os.path.splitext(os.path.abspath(path))[0] + CHECK, "w", encoding="utf-8") as f:
			json.dump(expect, f, indent=1)
	finally:
		bpy.context.window.scene = before
		for o in made:
			data = o.data
			bpy.data.objects.remove(o, do_unlink=True)
			if data.users == 0:
				(bpy.data.armatures if isinstance(data, bpy.types.Armature) else bpy.data.meshes).remove(data)
		bpy.data.scenes.remove(scene)
		for a in set(bpy.data.actions) - actions_before:        # only what this export made; nothing else is purged
			bpy.data.actions.remove(a)
		X.cleanup_new(before_data)               # the plain materials and pictures made above
		for o, n in old_names.items():
			o.name = n
		if other is not None and other not in originals:
			other.name = "Armature"
	return {"path": path, "bones": len(arm.data.bones), "shapes": len(names), "clips": clip_names}
