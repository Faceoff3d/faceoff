# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Hair in an export (P7-06 with P5): the styles of the session's hair slots, as shown or as their three levels of
detail. Inside Blender; everything made here lives in the export's temporary scene.

The levels are made here from the library, at the slot's quality preset, so the owner's file needs no "level
copies" and is not changed. LOD0 and LOD1 are cards, LOD2 is the opaque shell (eyebrow hair has none). The
switching distances are hair_lod.LOD_RANGES_M.
"""
import bpy

from . import hair as H
from . import hair_fit as HF
from . import hair_library as HL
from . import hair_lod as HLOD
from . import hair_material as HM

LABELS = {"scalp": "Hair", "beard": "Beard", "moustache": "Moustache", "brows": "BrowHair"}


def slots(session):
	"""[(slot, the owner's hair object)] for the hair that is on the head now."""
	out = []
	for slot in H.SLOTS:
		rec = H.block(session).get(slot)
		ob = bpy.data.objects.get(rec["object"]) if rec else None
		if ob is not None and ob.type == "MESH":
			out.append((slot, ob))
	return out


def hidden_by_hair(session):
	"""Names of the head's own objects that hair takes the place of (its eyebrows, under eyebrow hair)."""
	return set((H.block(session).get("brows") or {}).get("hid", []))


def levels(session, slot, source, scene):
	"""[(level, object, [from m, to m])] new fitted objects in `scene` for the style in this slot, placed like the
	owner's hair object `source`. [] when the style is no longer in the library (the caller exports it as shown)."""
	rec = H.block(session)[slot]
	entry = HL.get(rec["id"])
	head = bpy.data.objects.get(session["head"])
	if entry is None or head is None:
		return []
	quality = rec.get("quality", "high")
	eff = H._effective_colour(session, slot)
	out = []
	for lv in range(3):
		ent = HLOD.lod_entry(entry, quality, lv)
		if lv == 2 and ent is entry:
			continue
		name = f"FaceOff_export_{slot}_{lv}"
		ob = bpy.data.objects.new(name, HF.new_mesh(ent, name))
		ob[H.PROP] = slot
		ob["faceoff_lod"] = lv
		scene.collection.objects.link(ob)
		ob.matrix_world = source.matrix_world.copy()
		ob.data.materials.append(HM.make_material(ent, HM.colour_of(entry, eff), eff["root_shade"], eff["shine"], name=name))
		HM.write_root_shade(ob, eff["root_shade"])
		HF.fit_object(ob, head, ent, lift_mm=rec.get("lift_mm", 0.0), volume=rec.get("volume", 1.0))
		out.append((lv, ob, list(HLOD.LOD_RANGES_M[lv])))
	return out
