# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off export core (P5-01): turns the fitted character into a clean, engine-ready copy and hands it to a
format writer. The owner's objects are never changed: everything happens on temporary copies in a temporary
scene, and every datablock made on the way (also by the exporters) is removed again, also after an error.

    run(session, job)         -> ExportResult   the whole export for one ExportJob
    prepare(session, job)     -> Prepared       the clean copy (used by run, and by tests)
    TempScene                 context manager that removes every datablock created inside it
    bake_fit(ob)              the fitted shape key becomes the base mesh; every other key is re-based
    export_name(text)         the file-safe character name, with a warning when letters had to be left out
    clean_shapes(ob, job)     keeps the 52 ARKit keys in Apple's order, drops Face-Off's own keys
    apply_safe_modifiers(ob)  applies non-armature modifiers to the base and to every key, or refuses
    minimal_rig(prep)         a two-bone rig (root, head) for engines that need a skeleton for morph targets
    build_clips(prep, job)    one NLA track per clip, the same name on every shape key block
    write_sidecars(res)       export_report.json and CREDITS.txt beside the files
    WRITERS                   {target: function(prep, job, res)} filled in by export_formats.py

Needs Blender (bpy, numpy). The engine's names for the fit key are used (engine.KEY, and the old FaceFit).
"""
import copy
import dataclasses
import hashlib
import json
import os
import re
import time
import unicodedata

import bpy
import numpy as np

from . import engine as E
from . import export_eyes as EX
from . import export_hair as XH
from . import shape_keys as SK
from .metrics import ARKIT_52 as ARKIT

WRITERS = {}            # target name -> write(prep, job, res) -> list of file paths
PARTS = {}              # part name -> function(session) -> list of object names (later phases add parts here)
PART_LABEL = {"head": "Head", "eyes": "Eyes", "brows": "Brows", "teeth": "Teeth", "tongue": "Tongue", "hair": "Hair",
              "body": "Body"}
_DETAIL_LABEL = {"lashes": "EyeLashes", "lid": "EyeLid", "lining": "EyeLining", "caruncle": "EyeCaruncle",
                 "shadow": "EyeShadow", "tear": "EyeTear"}
BONE_TARGETS = ("godot", "unreal_fbx", "unreal_gltf")   # eyes turn on bones; elsewhere by eyeLook shapes
LOD_TARGETS = ("godot", "unreal_fbx")                    # hair goes out with its levels of detail
# modifiers that change how many vertices there are or how they line up: refused, not guessed at
REFUSED_MODIFIERS = {"SUBSURF", "MULTIRES", "DECIMATE", "REMESH", "BOOLEAN", "NODES", "WELD", "BUILD", "EDGE_SPLIT"}
HEAD_CM = (15.0, 32.0)            # chin to crown outside this is warned about (a grown head is about 20 to 25 cm)
# Latin letters that Unicode does not split into a plain letter and a mark
_LATIN = str.maketrans({"ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L",
                        "đ": "d", "Đ": "D", "þ": "th", "Þ": "Th", "ð": "d", "ı": "i"})
_DATA = ("objects", "meshes", "materials", "images", "actions", "scenes", "armatures", "shape_keys", "node_groups",
         "collections", "textures", "cameras", "lights", "curves")


class ExportError(Exception):
	"""A problem the user can fix; the message says how."""


@dataclasses.dataclass
class ExportJob:
	target: str = "blend"
	name: str = ""                  # character name: file and object prefix (default: the session's folder name)
	out_dir: str = ""
	parts: tuple = ("head", "eyes", "brows", "teeth", "tongue", "hair")
	expressions: bool = True        # the 52 ARKit shapes
	clips: object = None            # None, "default", or {name: {"loop": bool, "keys": [(seconds, {shape: value})]}}
	textures: bool = True
	texture_size: int = 0           # 0 keeps each picture's size
	max_influences: int = 4
	keep_fit_key: bool = False      # also write the unfitted start head as the morph target "FaceOff_fit"
	eye_movement: str = ""          # "bones", "shapes", or "" for the target's own way (BONE_TARGETS)
	eye_details: bool = True        # lashes, lid margins and linings (eye shadow and tear line only for Godot)
	eye_texture_size: int = 512     # width of the one picture both irises share
	hair_lods: object = None        # True, False, or None for the target's own way (LOD_TARGETS)
	verify: bool = False            # re-import the files in a fresh Blender and compare (export_check.py)
	options: dict = dataclasses.field(default_factory=dict)   # per writer: embed, gltf, per_expression, ...

	def eyes_on_bones(self):
		if self.eye_movement not in ("", "bones", "shapes"):
			raise ExportError(f"Eye movement is 'bones' or 'shapes', not '{self.eye_movement}'.")
		return self.eye_movement == "bones" or (not self.eye_movement and self.target in BONE_TARGETS)

	def with_lods(self):
		return self.target in LOD_TARGETS if self.hair_lods is None else bool(self.hair_lods)

	def as_dict(self):
		d = dataclasses.asdict(self)
		d["parts"] = list(self.parts)
		return d

	@classmethod
	def from_dict(cls, d):
		fields = {f.name for f in dataclasses.fields(cls)}
		j = cls(**{k: v for k, v in d.items() if k in fields})
		j.parts = tuple(j.parts)
		return j


@dataclasses.dataclass
class ExportResult:
	ok: bool = False
	files: list = dataclasses.field(default_factory=list)
	counts: dict = dataclasses.field(default_factory=dict)
	warnings: list = dataclasses.field(default_factory=list)
	timings: dict = dataclasses.field(default_factory=dict)
	checks: dict = dataclasses.field(default_factory=dict)
	message: str = ""
	target: str = ""
	name: str = ""
	extra_meshes: list = dataclasses.field(default_factory=list)  # mesh files that do not hold the head (hair levels)
	expect: dict = dataclasses.field(default_factory=dict)       # what the files should hold (export_compare.py)

	def as_dict(self):
		return dataclasses.asdict(self)


@dataclasses.dataclass
class Prepared:
	scene: object = None
	objects: dict = dataclasses.field(default_factory=dict)    # part -> object (the temporary copy)
	armature: object = None
	name: str = "Character"
	warnings: list = dataclasses.field(default_factory=list)
	clips: dict = dataclasses.field(default_factory=dict)      # clip name -> {"loop", "frames"}
	textures: dict = dataclasses.field(default_factory=dict)   # filled by export_textures
	expected: dict = dataclasses.field(default_factory=dict)   # part -> {"basis", "keys"} for the checks
	temp_dir: str = ""
	session: dict = dataclasses.field(default_factory=dict)
	lods: dict = dataclasses.field(default_factory=dict)       # part -> {"slot", "level", "range_m"} of hair levels
	eye_mode: str = ""                                         # "bones", "shapes" or "" (no eyeballs)
	materials: dict = dataclasses.field(default_factory=dict)  # material name -> what it is made of (export_textures)
	temp: object = None                                        # the TempScene, when the export made one
	name_warning: str = ""                                     # set when the name asked for could not be used as it is
	heights: dict = dataclasses.field(default_factory=dict)    # {"head_height_cm": chin to crown, "mesh_height_cm"}
	bones: dict = dataclasses.field(default_factory=dict)      # {bone: parent} as prepare() made the rig

	def claim(self, kind, block, name):
		"""TempScene.claim(), or a plain rename when this Prepared has no TempScene."""
		if self.temp is None:
			block.name = name
		else:
			self.temp.claim(kind, block, name)


def label(part):
	"""The object name's last piece for a part key: "eyes_L" -> "Eyes_L", "lid_R" -> "EyeLid_R",
	"hair_scalp_LOD1" -> "Hair_LOD1"."""
	if part in PART_LABEL:
		return PART_LABEL[part]
	words = part.split("_")
	if words[0] == "hair" and len(words) > 1 and words[1] in XH.LABELS:       # not "hair_2", a second hair mesh
		return "_".join([XH.LABELS.get(words[1], words[1].title())] + words[2:])
	if words[0] in _DETAIL_LABEL:
		return "_".join([_DETAIL_LABEL[words[0]]] + words[1:])
	return safe_name(part).title()


def safe_name(text, default="Character"):
	"""ASCII letters, digits and underscores only (engines and file systems agree on those)."""
	s = re.sub(r"[^A-Za-z0-9_]+", "_", str(text or "")).strip("_")
	return s or default


def export_name(text):
	"""(the name the files carry, a warning or ""). Accents are taken off ("Rene" for an accented Rene). Letters of
	another script cannot go into file and engine names: the name then gets four characters made from the whole text
	("Character_3fa2"), so that two such characters never write over each other and the same one keeps its name."""
	raw = str(text or "").strip()
	folded = "".join(c for c in unicodedata.normalize("NFKD", raw.translate(_LATIN)) if not unicodedata.combining(c))
	plain = safe_name(folded, "")
	if plain and not any(c.isalnum() and not c.isascii() for c in folded):
		return plain, ""
	if not raw:
		return "Character", ""
	digest = hashlib.sha1(unicodedata.normalize("NFC", raw).encode("utf-8", "surrogatepass")).hexdigest()[:4]
	name = f"{plain or 'Character'}_{digest}"
	why = "no Latin letters or digits" if not plain else "letters that are not Latin"
	return name, (f"The name '{raw}' has {why}, which file and engine names cannot carry: the files are named {name}. "
	              "Type a name in Latin letters to choose it yourself.")


# ---------------------------------------------------------------- temporary scene with a leak guard
class TempScene:
	"""A throwaway scene. On exit every datablock that did not exist on entry is removed (also after an error),
	so the owner's file has the same datablocks as before."""

	def __init__(self, name="FaceOff_export"):
		self.name = name
		self.before = {}
		self.scene = None
		self.renamed = []               # [(the owner's datablock, its name)] that stepped aside for the export

	def claim(self, kind, block, name):
		"""Give a temporary datablock of bpy.data.<kind> exactly this name. One of the owner's that has it (a
		re-imported export, a rig called "Armature") is renamed until the export is over: without that the copy would
		be "<name>.001" in the files."""
		other = getattr(bpy.data, kind).get(name)
		if other is not None and other != block and other.library is None \
				and other.as_pointer() in self.before.get(kind, ()):
			other.name = name + ".source"
			self.renamed.append((other, name))
		block.name = name

	def __enter__(self):
		for kind in _DATA:
			self.before[kind] = {d.as_pointer() for d in getattr(bpy.data, kind)}
		self.scene = bpy.data.scenes.new(self.name)
		return self

	def __exit__(self, *exc):
		cleanup_new(self.before)
		for block, name in reversed(self.renamed):
			block.name = name
		self.renamed = []
		return False


def snapshot():
	return {kind: {d.as_pointer() for d in getattr(bpy.data, kind)} for kind in _DATA}


def counts():
	return {kind: len(getattr(bpy.data, kind)) for kind in _DATA}


def cleanup_new(before):
	"""Remove every datablock whose pointer was not in the snapshot (objects before meshes before materials...)."""
	for kind in ("scenes", "objects", "meshes", "armatures", "curves", "cameras", "lights", "actions", "materials",
	             "node_groups", "textures", "images", "collections"):
		coll = getattr(bpy.data, kind)
		for d in list(coll):
			if d.as_pointer() not in before.get(kind, ()):
				try:
					coll.remove(d)
				except Exception:
					pass
	# orphan shape key blocks go with their meshes; remove any that remain
	left = [k for k in bpy.data.shape_keys if k.as_pointer() not in before.get("shape_keys", ())]
	if left:
		bpy.data.batch_remove(left)          # bpy.data.shape_keys has no remove() of its own


# ---------------------------------------------------------------- gathering parts
def part_of(name, head_name):
	n = name.lower()
	if name == head_name:
		return "head"
	# "brow" before "eye": an "Eyebrows" object is brows
	for key, part in (("brow", "brows"), ("eye", "eyes"), ("teeth", "teeth"), ("tooth", "teeth"),
	                  ("tongue", "tongue"), ("hair", "hair"), ("body", "body")):
		if key in n:
			return part
	return "extra_" + safe_name(name).lower()


def gather(session, job):
	"""{key: owner's object} for the head, its followers and its hair, limited to job.parts. The key is the part's
	name; when a part is made of several objects (the two eyeballs) each key is the part's name plus _L, _R or a
	number. The small parts round the eyes are keyed by their role ("lashes", "lid_L"), hair by its slot
	("hair_scalp")."""
	head = bpy.data.objects.get(session["head"])
	if head is None:
		raise ExportError(f"The head mesh '{session['head']}' is not in this file.")
	names = list(session.get("followers", []))
	for fn in PARTS.values():
		names += list(fn(session))
	hidden = XH.hidden_by_hair(session) if "hair" in job.parts else set()    # no hair: keep the head's own brows
	groups, details = {}, {}
	for oname in dict.fromkeys(names):
		ob = bpy.data.objects.get(oname)
		if ob is None or ob.type != "MESH" or ob == head or oname in hidden:
			continue
		role = EX.role_of(ob)
		if role and not role.startswith("ball"):
			wanted = job.eye_details and job.target != "obj" and "eyes" in job.parts
			if wanted and (role.startswith(EX.DETAILS) or (role.startswith(EX.SEE_THROUGH) and job.target == "godot")):
				details[role] = ob
			continue
		part = "eyes" if role else part_of(oname, head.name)
		if part != "head" and part in job.parts:
			groups.setdefault(part, []).append(ob)
	found = {"head": head}
	for part, obs in groups.items():
		if len(obs) == 1:
			found[part] = obs[0]
			continue
		for i, ob in enumerate(obs, start=1):
			side = ob.name[-2:].upper()
			key = part + (side if side in ("_L", "_R") else f"_{i}")
			found[key if key not in found else f"{part}_{i}"] = ob
	found.update(details)
	if "hair" in job.parts:
		for slot, ob in XH.slots(session):
			found["hair_" + slot] = ob
	return found


# ---------------------------------------------------------------- shape keys
def _co(kb, n):
	a = np.empty(n * 3, np.float32)
	kb.data.foreach_get("co", a)
	return a


def fit_block(ob):
	sk = ob.data.shape_keys
	if not sk:
		return None
	return sk.key_blocks.get(E.KEY) or sk.key_blocks.get(E.OLD_KEY)


def bake_fit(ob, keep_fit_key=False):
	"""Make the fitted shape the base mesh. New basis = old basis + fit delta, every other key = its own
	coordinates + the same delta (so basis + key stays what it was at fit 1), then the fit key is removed.
	Returns True when there was a fit key. Works on a copy only."""
	me = ob.data
	sk = me.shape_keys
	fit = fit_block(ob)
	if fit is None:
		return False
	if not sk.use_relative:
		raise ExportError("The head uses absolute shape keys, which cannot be baked. Turn Relative on in the shape key list.")
	n = len(me.vertices)
	ref = sk.reference_key
	if fit == ref:
		raise ExportError("The fit key is the base key of the mesh; there is nothing to bake.")
	delta = _co(fit, n) - _co(fit.relative_key, n)
	start = _co(ref, n)
	for kb in sk.key_blocks:
		if kb == fit:
			continue
		kb.data.foreach_set("co", _co(kb, n) + delta)
	new_basis = start + delta
	me.vertices.foreach_set("co", new_basis)
	if keep_fit_key:
		fit.name = "FaceOff_fit"
		fit.data.foreach_set("co", start)
		fit.value = 0.0
		fit.relative_key = ref
	else:
		SK.remove_key(ob, fit)
	me.update()
	return True


def clean_shapes(ob, expressions=True):
	"""Keep the base key and the 52 ARKit keys (exact, case-sensitive names) in Apple's order; drop any other key
	(Face-Off's own); all values 0 and unmuted. Returns the ARKit names that are missing on this object."""
	me = ob.data
	sk = me.shape_keys
	if sk is None:
		return list(ARKIT)
	keep = set(ARKIT) | {"FaceOff_fit"} if expressions else {"FaceOff_fit"}
	ref = sk.reference_key.name
	for kb in list(sk.key_blocks):
		if kb.name != ref and kb.name not in keep:
			SK.remove_key(ob, kb)
	sk = me.shape_keys
	if len(sk.key_blocks) <= 1:
		SK.clear_keys(ob)
		return list(ARKIT) if expressions else []
	order = [n for n in ARKIT if n in sk.key_blocks] + [n for n in sk.key_blocks.keys() if n not in ARKIT][1:]
	for i, name in enumerate(order, start=1):
		cur = sk.key_blocks.keys().index(name)
		if cur != i:
			ob.shape_key_move(cur, i) if hasattr(ob, "shape_key_move") else None
	for kb in sk.key_blocks:
		kb.mute = False
		kb.value = 0.0
		kb.slider_min, kb.slider_max = 0.0, 1.0
		kb.vertex_group = ""
		kb.relative_key = sk.reference_key
	return [n for n in ARKIT if n not in sk.key_blocks]


def misspelt_shapes(ob):
	"""[(the key's name, the ARKit name it was probably meant to be)]: names that differ only in capitals, spaces or
	underscores. Engines and face capture match the names exactly, so such a key is left out."""
	sk = ob.data.shape_keys
	if sk is None:
		return []
	exact = {re.sub(r"[^a-z]", "", n.lower()): n for n in ARKIT}
	out = []
	for kb in sk.key_blocks[1:]:
		want = exact.get(re.sub(r"[^a-z]", "", kb.name.lower()))
		if want and want != kb.name and want not in sk.key_blocks:
			out.append((kb.name, want))
	return out


def apply_safe_modifiers(ob, depsgraph_scene):
	"""Apply every modifier except Armature to the base mesh and to each shape key (each key evaluated alone), so
	the exporters (which cannot export keys together with applied modifiers) see plain data. Refuses
	modifiers that change the vertex count unpredictably, and results whose count differs between keys."""
	mods = [m for m in ob.modifiers if m.type != "ARMATURE"]
	if not mods:
		return False
	for m in mods:
		if m.type in REFUSED_MODIFIERS:
			raise ExportError(f"'{ob.name}' has a {m.type.title()} modifier ('{m.name}'). It changes the mesh in a way "
			                  "the shape keys cannot follow. Apply it yourself, or remove it, then export again.")
	me = ob.data
	sk = me.shape_keys
	names = [kb.name for kb in sk.key_blocks] if sk else []
	vl = depsgraph_scene.view_layers[0]

	def evaluated(index):
		if sk:
			ob.show_only_shape_key = True
			ob.active_shape_key_index = index
		with bpy.context.temp_override(scene=depsgraph_scene, view_layer=vl):
			dgr = bpy.context.evaluated_depsgraph_get()
			dgr.update()
			ev = ob.evaluated_get(dgr)
			return bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dgr)

	base = evaluated(0)
	count = len(base.vertices)
	key_co = {}
	for i, name in enumerate(names):
		if i == 0:
			continue
		t = evaluated(i)
		if len(t.vertices) != count:
			bpy.data.meshes.remove(t)
			raise ExportError(f"The '{m.type.title()}' modifier gives a different vertex count for the shape '{name}'. "
			                  "Apply the modifier yourself, then export again.")
		a = np.empty(count * 3, np.float32)
		t.vertices.foreach_get("co", a)
		key_co[name] = a
		bpy.data.meshes.remove(t)
	old_mats = [m for m in me.materials]
	for m in list(ob.modifiers):
		if m.type != "ARMATURE":
			ob.modifiers.remove(m)
	ob.show_only_shape_key = False
	newme = base
	newme.name = me.name
	if sk:
		ob.data = newme
		ob.shape_key_add(name=names[0], from_mix=False)
		for name in names[1:]:
			kb = ob.shape_key_add(name=name, from_mix=False)
			kb.value = 0.0
			kb.data.foreach_set("co", key_co[name])
	else:
		ob.data = newme
	for m in old_mats:
		if m not in list(newme.materials):
			newme.materials.append(m)
	return True


def clean_modifiers_check(ob):
	for m in ob.modifiers:
		if m.type != "ARMATURE":
			raise ExportError(f"'{ob.name}' still has a '{m.name}' modifier.")


# ---------------------------------------------------------------- rig, weights
def minimal_rig(prep, root="root", head="head"):
	"""Two bones (root, head). Every vertex of every part is weighted 1.0 to the head bone. Unreal needs a skeleton
	for morph targets; Godot and the others do not ask for one."""
	scene = prep.scene
	arm = bpy.data.armatures.new(prep.name + "_Armature")
	ao = bpy.data.objects.new(prep.name + "_Rig", arm)
	scene.collection.objects.link(ao)
	zs = [ob.matrix_world @ v.co for ob in prep.objects.values() for v in ob.data.vertices]
	zmin = min(c.z for c in zs)
	zmax = max(c.z for c in zs)
	vl = scene.view_layers[0]
	vl.objects.active = ao
	with bpy.context.temp_override(scene=scene, view_layer=vl, active_object=ao, object=ao):
		bpy.ops.object.mode_set(mode="EDIT")
		eb = arm.edit_bones
		r = eb.new(root)
		r.head, r.tail = (0, 0, 0), (0, 0, 0.05)
		h = eb.new(head)
		h.head, h.tail = (0, 0, zmin), (0, 0, zmax)
		h.parent = r
		bpy.ops.object.mode_set(mode="OBJECT")
	for ob in prep.objects.values():
		vg = ob.vertex_groups.get(head) or ob.vertex_groups.new(name=head)
		vg.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
		mod = ob.modifiers.new("Armature", "ARMATURE")
		mod.object = ao
		ob.parent = ao
		ob.matrix_parent_inverse = ao.matrix_world.inverted()
	prep.armature = ao
	return ao


def limit_influences(prep, limit=4):
	"""At most `limit` bone weights per vertex, normalised (a no-op for the rigid head)."""
	changed = 0
	for ob in prep.objects.values():
		if not ob.vertex_groups:
			continue
		for v in ob.data.vertices:
			g = sorted(v.groups, key=lambda x: -x.weight)
			for extra in g[limit:]:
				ob.vertex_groups[extra.group].remove([v.index])
				changed += 1
			keep = g[:limit]
			tot = sum(x.weight for x in keep)
			if tot > 0 and abs(tot - 1) > 1e-6:
				for x in keep:
					x.weight /= tot
	return changed


# ---------------------------------------------------------------- clips
def clip_table(job):
	return DEFAULT_CLIPS if job.clips == "default" else (job.clips or {})


FPS = 30
DEFAULT_CLIPS = {
	"face_blink": {"loop": True, "keys": [(0.0, {}), (0.8, {}), (0.9, {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0}),
	                                      (1.0, {}), (2.0, {})]},
	"face_smile": {"loop": False, "keys": [(0.0, {}), (0.4, {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8,
	                                                          "cheekSquintLeft": 0.4, "cheekSquintRight": 0.4}),
	                                       (1.6, {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8, "cheekSquintLeft": 0.4,
	                                              "cheekSquintRight": 0.4}), (2.2, {})]},
	"face_talk": {"loop": True, "keys": [(0.0, {}), (0.2, {"jawOpen": 0.4}), (0.4, {"jawOpen": 0.1, "mouthPucker": 0.5}),
	                                     (0.6, {"jawOpen": 0.5}), (0.8, {"mouthClose": 0.3}), (1.0, {})]},
}


def build_clips(prep, job):
	"""One NLA track per clip on the shape key block of every part, the track, strip and action all named like
	the clip, so Blender's glTF exporter merges them into one animation per clip. Returns {clip: {loop, frames}}."""
	clips = clip_table(job)
	made, keyed = {}, set()
	# every clip keys every shape that any clip moves (0 where it does not): Blender sets a shape key that no strip
	# covers back to its default, which is 1, and the FBX writer bakes what it sees
	every = sorted({s for c in clips.values() for _, v in c["keys"] for s in v})
	for cname, c in clips.items():
		cname, warning = export_name(cname)
		if warning:
			prep.warnings.append("Face clip: " + warning)
		keys = sorted(((float(t), dict(v)) for t, v in c["keys"]), key=lambda x: x[0])
		shapes = {s for _, v in keys for s in v}
		end = int(round(keys[-1][0] * FPS))
		for part, ob in prep.objects.items():
			sk = ob.data.shape_keys
			if not sk:
				continue
			mine = [s for s in every if s in sk.key_blocks]
			if not mine:
				continue
			for kb in sk.key_blocks:
				kb.value = 0.0
			for t, v in keys:
				f = int(round(t * FPS))
				for s in mine:
					sk.key_blocks[s].value = float(v.get(s, 0.0))
					sk.key_blocks[s].keyframe_insert("value", frame=f)
			if shapes.intersection(mine):
				keyed.add(cname)
			ad = sk.animation_data
			act = ad.action
			act.name = f"{cname}"
			tr = ad.nla_tracks.new()
			tr.name = cname
			st = tr.strips.new(cname, 0, act)
			st.name = cname
			ad.action = None
			for kb in sk.key_blocks:
				kb.value = 0.0
		if cname in keyed:                  # a head without these shapes gets no animation, and none is counted
			made[cname] = {"loop": bool(c.get("loop", False)), "frames": end}
	prep.clips = made
	return made


# ---------------------------------------------------------------- prepare
def prepare(session, job, keep=None):
	"""Build the clean copy in a temporary scene. Call inside a TempScene; returns Prepared. `keep` is TempScene."""
	name, warning = export_name(job.name or os.path.basename(os.path.dirname(session.get("file", ""))) or session["head"])
	scene = keep.scene if keep else bpy.data.scenes.new("FaceOff_export")
	prep = Prepared(scene=scene, name=name, temp=keep, name_warning=warning)
	if warning:
		prep.warnings.append(warning)
	scene.render.fps = FPS
	originals = gather(session, job)
	for src in originals.values():
		if src.mode == "EDIT":
			src.update_from_editmode()          # what is on screen, not the mesh as it was before Edit mode
	for part, src in originals.items():
		if part.startswith("hair_") and job.with_lods():
			made = XH.levels(session, part[len("hair_"):], src, scene)
			if made:
				for lv, ob, span in made:
					key = f"{part}_LOD{lv}"
					prep.lods[key] = {"slot": part[len("hair_"):], "level": lv, "range_m": span}
					_adopt_copy(prep, key, ob)
				continue
		ob = src.copy()
		ob.data = src.data.copy()
		scene.collection.objects.link(ob)
		ob.matrix_world = src.matrix_world.copy()
		_adopt_copy(prep, part, ob)
	head = prep.objects["head"]
	baked = False
	shut = EX.shut_at(originals["head"])
	for part, ob in prep.objects.items():
		if fit_block(ob) is not None:
			bake_fit(ob, job.keep_fit_key)
			baked = baked or part == "head"
		elif not EX.role_of(ob):             # the eyeballs and lids are built on the fitted head; they need no fit key
			prep.warnings.append(f"{ob.name} has no fit key; it is exported as it is.")
		EX.fold_fixes(ob, shut)
	if not baked and session.get("U") is not None:
		prep.warnings.append("The head has no fit key although the session has a fit; exported unfitted.")
	for part, ob in prep.objects.items():
		if part == "head" and job.expressions:
			for got, want in misspelt_shapes(ob):
				prep.warnings.append(f"The shape '{got}' looks like '{want}' misspelt: it is left out (the names must be exact).")
		missing = clean_shapes(ob, job.expressions)
		if part == "head" and job.expressions and missing:
			prep.warnings.append(f"ARKit shapes missing on the head: {', '.join(missing[:6])}"
			                     + (f" and {len(missing) - 6} more" if len(missing) > 6 else ""))
		if job.target == "metahuman":
			# model parts and lighter resolutions are only ways of showing the head: MetaHuman needs all of it
			for m in list(ob.modifiers):
				if m.type in ("MASK", "DECIMATE", "SUBSURF", "MULTIRES"):
					ob.modifiers.remove(m)
		apply_safe_modifiers(ob, scene)
	_pre_checks(prep, job)
	if EX.balls(prep):
		prep.eye_mode = "bones" if job.eyes_on_bones() else "shapes"
		if prep.eye_mode == "shapes" and job.expressions:
			EX.add_look_shapes(prep)
	for part, ob in prep.objects.items():
		clean_modifiers_check(ob)
		sk = ob.data.shape_keys
		n = len(ob.data.vertices)
		prep.expected[part] = {"triangles": count_tris(ob), "basis": _co(sk.reference_key, n).reshape(-1, 3) if sk else
		                       np.array([v.co[:] for v in ob.data.vertices], np.float32),
		                       "keys": {kb.name: _co(kb, n).reshape(-1, 3) for kb in sk.key_blocks[1:]} if sk else {},
		                       "matrix": np.array(ob.matrix_world)}      # where the part stands: the files carry it
	_heights(prep, session)
	if prep.eye_mode == "bones":
		ao = minimal_rig(prep)
		EX.add_bones(prep, ao)
		prep.bones = bone_table(ao)
	if job.clips:
		build_clips(prep, job)
		table = {export_name(k)[0]: v for k, v in clip_table(job).items()}
		for n in EX.bake_bone_clips(prep, table, FPS):       # a clip that only the eye bones play
			prep.clips.setdefault(n, {"loop": bool(table[n].get("loop", False)),
			                          "frames": int(round(max(float(t) for t, _ in table[n]["keys"]) * FPS))})
		if table and not prep.clips:
			prep.warnings.append("No face clip was written: there are no expressions on this head for them to move.")
	# last, when nothing looks the owner's objects up by name any more: the exact names the files should carry
	for part, ob in prep.objects.items():
		prep.claim("objects", ob, f"{prep.name}_{label(part)}")
		prep.claim("meshes", ob.data, ob.name)
	if prep.armature is not None:
		prep.claim("objects", prep.armature, prep.name + "_Rig")
	return prep


def _pre_checks(prep, job):
	"""Things an engine will trip over, said before it does (they do not stop the export)."""
	for part, ob in prep.objects.items():
		if EX.role_of(ob) and part != "head":
			continue
		me = ob.data
		if job.textures and part == "head" and not me.uv_layers:
			prep.warnings.append(f"'{ob.name}' has no UVs: its texture cannot be shown.")
		if job.target in ("fbx", "unreal_fbx"):
			many = sum(1 for p in me.polygons if p.loop_total > 4)
			if many:
				prep.warnings.append(f"'{ob.name}' has {many} faces with more than 4 corners: the FBX gets no tangents for it.")
	if job.textures and int(job.texture_size or 0) > 4096:
		prep.warnings.append(f"Textures of {job.texture_size} pixels are larger than most games use.")


def chin_vertex(session, head):
	"""The vertex at the bottom of the chin, or None: from the fit's face points; on a built-in head that was never
	bound, the lowest point of the face's middle line."""
	lm = (session.get("bind") or {}).get("lm_vert")
	n = len(head.data.vertices)
	if lm and len(lm) > 152 and 0 <= lm[152] < n:
		return int(lm[152])
	if not head.get("faceoff_default_head"):
		return None
	sk = head.data.shape_keys
	co = _co(sk.reference_key, n).reshape(-1, 3) if sk else np.array([v.co[:] for v in head.data.vertices], np.float32)
	front = np.flatnonzero((np.abs(co[:, 0]) < 0.004) & (co[:, 1] < -0.1))
	return int(front[np.argmin(co[front, 2])]) if len(front) else None


def _heights(prep, session):
	"""Chin to crown, and the whole head mesh (which may hold the neck and shoulders), in centimetres."""
	e = prep.expected["head"]
	M = e["matrix"]
	z = (np.asarray(e["basis"], np.float64) @ M[:3, :3].T + M[:3, 3])[:, 2]
	prep.heights = {"mesh_height_cm": round(float(z.max() - z.min()) * 100, 2)}
	chin = chin_vertex(session, prep.objects["head"])
	if chin is None:
		return
	h = float(z.max() - z[chin]) * 100
	prep.heights["head_height_cm"] = round(h, 2)
	if not HEAD_CM[0] <= h <= HEAD_CM[1]:
		prep.warnings.append(f"The head is {h:.1f} cm from chin to crown; a grown person's is about 20 to 25 cm. Check "
		                     "its size (Size and parts) before using it in a game.")


def _adopt_copy(prep, part, ob):
	"""Make a temporary copy (already in the export's scene) one of the export's parts."""
	ob.animation_data_clear()
	if ob.data.shape_keys:
		ob.data.shape_keys.animation_data_clear()      # drivers would hold the values the clips key
	world = ob.matrix_world.copy()
	ob.parent = None
	ob.constraints.clear()
	ob.matrix_world = world
	ob.hide_viewport = ob.hide_render = False
	for m in list(ob.modifiers):
		if m.type == "ARMATURE":
			ob.modifiers.remove(m)          # the source rig is not exported
	ob.name = f"{prep.name}_{label(part)}"
	ob.data.name = ob.name
	for i, m in enumerate(list(ob.data.materials)):
		if m is not None:
			ob.data.materials[i] = m.copy()
	prep.objects[part] = ob


def count_tris(ob):
	ob.data.calc_loop_triangles()
	return len(ob.data.loop_triangles)


# ---------------------------------------------------------------- run
def run(session, job, progress=None):
	"""Export `session` as `job` says. Never changes the owner's objects. Returns an ExportResult (ok False with a
	message when something the user can fix went wrong; other errors are raised after clean-up)."""
	from . import export_formats      # noqa: F401  (registers the writers)
	t0 = time.time()
	res = ExportResult(target=job.target)
	if job.target not in WRITERS:
		res.message = f"Unknown export target '{job.target}'. Known: {', '.join(sorted(WRITERS))}."
		return res
	if not job.out_dir:
		res.message = "Pick an output folder."
		return res
	job = dataclasses.replace(job, options=copy.deepcopy(job.options))    # writers add to them: not to the caller's
	try:
		os.makedirs(job.out_dir, exist_ok=True)
	except OSError as e:
		res.message = f"The output folder cannot be made: {e.strerror or e} ({job.out_dir})."
		return res
	if not os.access(job.out_dir, os.W_OK):
		res.message = f"The output folder cannot be written to: {job.out_dir}."
		return res
	before_counts = counts()
	try:
		with TempScene() as ts:
			prep = prepare(session, job, keep=ts)
			res.name = prep.name
			prep.session = session
			res.timings["prepare"] = round(time.time() - t0, 2)
			t1 = time.time()
			files = WRITERS[job.target](prep, job, res)
			res.files = [f for f in files]
			res.timings["write"] = round(time.time() - t1, 2)
			res.warnings += prep.warnings
			head = prep.objects["head"]
			res.counts.update({"objects": len(prep.objects), "vertices": len(head.data.vertices),
			              "triangles": count_tris(head),
			              "expressions": len([k for k in head.data.shape_keys.key_blocks[1:]]) if head.data.shape_keys else 0,
			              "clips": len(prep.clips), "textures": sum(1 for f in files if f.lower().endswith((".png", ".jpg", ".jpeg"))),
			              **prep.heights})
			expected = prep.expected
			# a head without any picture (a custom head with no material) must not fail the check for having none
			expected["head"]["pictures"] = bool(prep.textures.get("head")) or job.target == "blend"
			res.expect = expectation(prep, job)
			name_warning = prep.name_warning
	except ExportError as e:
		res.message = str(e)
		return res
	after = counts()
	if after != before_counts:
		leak = {k: (before_counts[k], after[k]) for k in after if after[k] != before_counts[k]}
		res.warnings.append(f"Datablock counts changed: {leak}")
	res.ok = True
	write_sidecars(res, job, session)
	res.timings["total"] = round(time.time() - t0, 2)
	if job.verify:
		from . import export_presets
		export_presets.verify(res, job, expected)
	res.message = summary(res)
	if name_warning:
		res.message += f" Named {res.name}: the name asked for has letters that files cannot carry."
	_rewrite_report(res, job, session)
	return res


def bone_table(armature):
	return {b.name: b.parent.name if b.parent else "" for b in armature.data.bones}


def expectation(prep, job):
	"""What the written files should hold, as plain numbers (export_compare.py holds them against a re-import):
	the head's triangles, shape names, size and how far each shape moves, the bones with their parents, and each
	face clip with its length and the largest value of every shape it moves."""
	e = prep.expected["head"]
	M = np.asarray(e["matrix"], np.float64)

	def placed(co):
		return np.asarray(co, np.float64) @ M[:3, :3].T + M[:3, 3]

	base = placed(e["basis"])
	out = {"triangles": int(e["triangles"]), "shapes": [k for k in ARKIT if k in e["keys"]],
	       "bbox_m": [round(float(v), 6) for v in base.max(0) - base.min(0)],
	       "shape_disp_mm": {k: round(float(np.linalg.norm(placed(v) - base, axis=1).max() * 1000), 4)
	                         for k, v in e["keys"].items() if k in ARKIT},
	       "pictures": bool(job.textures and e.get("pictures", True)),
	       # the rig as it was made (a writer may add the plain one of two bones when there was none)
	       "bones": prep.bones or (bone_table(prep.armature) if prep.armature else {}),
	       "clips": {}}
	table = {export_name(k)[0]: v for k, v in clip_table(job).items()}
	have = {k for ob in prep.objects.values() if ob.data.shape_keys for k in ob.data.shape_keys.key_blocks.keys()}
	for name, info in prep.clips.items():
		keys = table.get(name) or table.get(name[:-len("_loop")] if name.endswith("_loop") else name)
		if keys is None:
			continue
		peaks = {}
		for _, pose in keys["keys"]:
			for shape, value in pose.items():
				if shape in have:
					peaks[shape] = max(peaks.get(shape, 0.0), min(max(float(value), 0.0), 1.0))
		out["clips"][name] = {"seconds": round(info["frames"] / FPS, 4), "loop": bool(info["loop"]),
		                      "peaks": {k: round(v, 4) for k, v in peaks.items() if v > 0}}
	return out


def summary(res):
	c = res.counts
	line = (f"Exported {res.name}: {c.get('objects', 0)} objects, {c.get('expressions', 0)} expressions, "
	        f"{c.get('clips', 0)} clips, {c.get('textures', 0)} textures, {res.timings.get('total', 0):.1f} s.")
	if res.checks and res.checks.get("files"):
		line += " Checks passed." if res.checks.get("ok") else " Checks FAILED: " + "; ".join(res.checks.get("problems", [])[:3])
	if res.target == "metahuman":
		line = f"Made the MetaHuman files for {res.name}. Next: run make_metahuman.py in Unreal (see READ_ME.txt)."
	if res.warnings:
		line += f" {len(res.warnings)} warning(s)."
	return line


# ---------------------------------------------------------------- sidecars
def _assets_credits():
	"""The rows of assets/ASSETS.md as text (what the character is made from)."""
	here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
	path = os.path.join(here, "assets", "ASSETS.md")
	lines = []
	if os.path.exists(path):
		with open(path, encoding="utf-8") as f:
			text = f.read()
		lines = [l for l in text.splitlines() if l.startswith("| ") and "MakeHuman" in l or "Mika Suominen" in l]
	return lines


def write_sidecars(res, job, session):
	out = job.out_dir
	credits = ["Credits for " + res.name, "",
	           "This character was made with Face-Off Character Creator from the parts below.", ""]
	rows = _assets_credits()
	if rows:
		credits.append("Parts: MakeHuman base mesh, skins, eyes, eyebrows (CC0 1.0, MakeHuman project: Data Collection AB, "
		               "Joel Palmius, Jonas Hauquier) and the 52 ARKit face shapes (Faceunits 01, CC0, Mika Suominen).")
	credits += ["", "No credit is required for CC0 material; it is listed for the record.",
	            "If hair or clothes from other sources were added, add their credits here."]
	p = os.path.join(out, "CREDITS.txt")
	with open(p, "w", encoding="utf-8") as f:
		f.write("\n".join(credits) + "\n")
	res.files.append(p)
	_rewrite_report(res, job, session)


def _rewrite_report(res, job, session):
	import platform
	p = os.path.join(job.out_dir, "export_report.json")
	d = {"name": res.name, "target": res.target, "ok": res.ok, "message": res.message, "files": [os.path.basename(f) for f in res.files],
	     "file_list": [os.path.relpath(f, job.out_dir).replace("\\", "/") for f in res.files],
	     "extra_meshes": [os.path.basename(f) for f in res.extra_meshes],
	     "counts": res.counts, "warnings": res.warnings, "timings": res.timings, "checks": res.checks,
	     "options": job.as_dict(), "blender": bpy.app.version_string, "python": platform.python_version(),
	     "session_head": session.get("head"), "expect": res.expect}
	with open(p, "w", encoding="utf-8") as f:
		json.dump(d, f, indent=1, default=str)
	if p not in res.files:
		res.files.append(p)
