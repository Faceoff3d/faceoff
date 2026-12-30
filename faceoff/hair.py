# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Hair on the head (P7-04, P7-05): add, swap and remove a style in each slot, Lift and Volume, colour.

Runs inside Blender. The panel (ui_hair.py), the command line (hair_cli.py / hair_headless.py) and the tests all call
these functions, so they give the same result. Every function writes session["hair"] and saves the session
(engine.save), so Blender's own undo brings the session and the scene back together.

    session["hair"] = {slot: {"id", "object", "lift_mm", "volume",
                              "colour": {"preset", "rgb", "root_shade", "shine", "match_hair"},
                              "quality": "ps2" | "game" | "high" (absent = high), "lod": 0 | 1 | 2 (absent = 0),
                              "lods": [names of the export copies made by make_lods] (absent = none)}}
    a slot with no style is absent; with no style at all the key "hair" is absent (a session without hair).

    SLOTS                      scalp, beard, moustache, brows
    styles_for(slot, filters)  the library entries for a slot, filtered
    add_style / remove_style / step / adjust / set_colour / restore
    problems(block)            what is wrong with a stored block (plain Python, see session_format.hair_problems)

The hair object is named FaceOff_Hair_<slot>, carries ob["faceoff_hair"] = slot, is parented to the head with the
world transform kept, and is never a follower: engine.apply does not bend it; hair_fit.after_apply refits it.
"""
import numpy as np

import bpy

from . import engine as E
from . import hair_fit as HF
from . import hair_library as HL
from . import hair_lod as HLOD
from . import hair_material as HM
from . import session_format as F

SLOTS = ("scalp", "beard", "moustache", "brows")
LABELS = {"scalp": "Hair", "beard": "Beard", "moustache": "Moustache / stubble", "brows": "Eyebrows"}
PROP = "faceoff_hair"
LIFT_RANGE = (-5.0, 10.0)              # millimetres along the scalp normal
VOLUME_RANGE = (0.8, 1.3)
FILTER_KEYS = ("gender", "length", "texture", "form", "search")
problems = F.hair_problems             # a stored block, in plain words; the one place is session_format


class HairError(RuntimeError):
	"""Something the user can fix (no head, a style that is not in the library); the message says what."""


def log(*a):
	print("[faceoff hair]", *a, flush=True)


# ---------------------------------------------------------------- the session block
def block(session):
	"""session["hair"] as it is (a dictionary, empty when there is no hair). Never creates the key."""
	b = session.get("hair")
	return b if isinstance(b, dict) else {}


def _store(session, slot, rec):
	if not isinstance(session.get("hair"), dict):
		session["hair"] = {}
	session["hair"][slot] = rec


def _forget(session, slot):
	b = session.get("hair")
	if isinstance(b, dict):
		b.pop(slot, None)
		if not b:
			session.pop("hair", None)


def default_colour(slot):
	return {"preset": HM.ORIGINAL, "rgb": None, "root_shade": HM.DEFAULT_ROOT, "shine": HM.DEFAULT_SHINE,
	        "match_hair": slot != "scalp"}


def _clean_colour(slot, c):
	out = default_colour(slot)
	out.update({k: c[k] for k in out if isinstance(c, dict) and k in c})
	out["root_shade"] = float(np.clip(out["root_shade"], 0.0, 1.0))
	out["shine"] = float(np.clip(out["shine"], 0.0, 1.0))
	out["match_hair"] = bool(out["match_hair"])
	return out


def _head(session):
	head = bpy.data.objects.get(session.get("head", ""))
	if head is None:
		raise HairError("Add the head first.")
	return head


def object_name(session, slot):
	head = bpy.data.objects.get(session.get("head", ""))
	hid = head.get("faceoff_head_id") if head is not None else None
	return f"FaceOff_Hair_{slot}" + (f"_{hid}" if hid else "")


def hair_object(session, slot):
	rec = block(session).get(slot)
	return bpy.data.objects.get(rec["object"]) if rec else None


def current_entry(session, slot):
	rec = block(session).get(slot)
	return HL.get(rec["id"]) if rec else None


def variant(rec, entry):
	"""The entry to build and fit for a slot record: the style at its quality preset and level (P7-06)."""
	return HLOD.lod_entry(entry, rec.get("quality", "high"), rec.get("lod", 0))


# ---------------------------------------------------------------- the library, filtered
def styles_for(slot, filters=None):
	"""Library entries that fit a slot (the moustache slot also takes stubble), filtered; in library order.
	filters: gender (all/men/women), length, texture, form (any, or a value), search (text)."""
	f = {k: (filters or {}).get(k) for k in FILTER_KEYS}
	kw = dict(gender=f["gender"] or "all", length=f["length"] or "any", texture=f["texture"] or "any",
	          form=f["form"] or "any", search=f["search"] or "")
	return HL.filtered(HL.entries(), kind=slot, **kw)


# ---------------------------------------------------------------- making the object
def _delete_object(ob):
	if ob is None:
		return
	mesh = ob.data
	mats = [m for m in (mesh.materials if mesh is not None else ()) if m is not None]
	bpy.data.objects.remove(ob, do_unlink=True)
	if mesh is not None and mesh.users == 0:
		bpy.data.meshes.remove(mesh)
	for m in mats:
		if m.users == 0 and HM.ROLE in m:
			bpy.data.materials.remove(m)


def _from_scalp(session):
	"""The colour fields a Match hair slot takes from the scalp. The scalp's "Original" is that style's own colour, so
	it is handed on as the colour itself (custom), not as "original" (which would be the beard's own)."""
	s = block(session)["scalp"]["colour"]
	return {"preset": HM.CUSTOM if s["preset"] == HM.ORIGINAL else s["preset"], "rgb": list(s["rgb"]) if s.get("rgb") else None,
	        "root_shade": s["root_shade"], "shine": s["shine"]}


def _effective_colour(session, slot):
	"""The colour block a slot is drawn with: its own, or the scalp's when Match hair is on."""
	own = block(session).get(slot, {}).get("colour") or default_colour(slot)
	if slot != "scalp" and own.get("match_hair") and block(session).get("scalp"):
		return {**_from_scalp(session), "match_hair": True}
	return own


def _put_colour_rgb(entry, c):
	"""Fill c["rgb"] (the colour as numbers) from its preset, for the session's record."""
	c["rgb"] = [round(float(v), 4) for v in HM.colour_of(entry, c)]


def _brow_objects(session):
	"""The head's own eyebrow objects (followers whose name says brow), not the hair this module made."""
	out = []
	for name in session.get("followers") or []:
		ob = bpy.data.objects.get(name)
		if ob is not None and "brow" in name.lower() and PROP not in ob:
			out.append(ob)
	return out


def _hide_brows(session, rec):
	hid = []
	for ob in _brow_objects(session):
		if not ob.hide_viewport or not ob.hide_render:
			hid.append(ob.name)
		ob.hide_viewport = True
		ob.hide_render = True
	rec["hid"] = sorted(set(rec.get("hid", [])) | set(hid))


def _show_brows(session, rec):
	for name in (rec or {}).get("hid", []):
		ob = bpy.data.objects.get(name)
		if ob is not None:
			ob.hide_viewport = False
			ob.hide_render = False


def _build(session, slot, entry, rec, head):
	"""Create the object for a slot record and fit it. rec is the (new) session record."""
	_delete_object(bpy.data.objects.get(rec.get("object", "")))
	_delete_object(bpy.data.objects.get(object_name(session, slot)))
	name = object_name(session, slot)
	full = entry
	entry = variant(rec, full)              # the level this slot shows; colours and licence stay the style's own
	ob = bpy.data.objects.new(name, HF.new_mesh(entry, name))
	ob[PROP] = slot
	ob["faceoff_hair_id"] = entry["id"]
	if head.get("faceoff_head_id") is not None:
		ob["faceoff_head_id"] = head["faceoff_head_id"]
	coll = head.users_collection[0] if head.users_collection else bpy.context.scene.collection
	coll.objects.link(ob)
	ob.parent = head
	ob.matrix_parent_inverse = head.matrix_world.inverted()
	eff = _effective_colour({"hair": {**block(session), slot: rec}}, slot)
	mat = HM.make_material(entry, HM.colour_of(full, eff), eff["root_shade"], eff["shine"], name=name)
	ob.data.materials.append(mat)
	HM.write_root_shade(ob, eff["root_shade"])
	rec["object"] = ob.name
	stats = HF.fit_object(ob, head, entry, lift_mm=rec["lift_mm"], volume=rec["volume"])
	return ob, stats


# ---------------------------------------------------------------- actions
def add_style(session, slot, style_id, save=True):
	"""Put a style on the head in this slot, in place of any style there. Lift, Volume and colour stay when a style
	is swapped for another. Returns the hair object."""
	if slot not in SLOTS:
		raise HairError(f"There is no hair slot called {slot}. Use one of: " + ", ".join(SLOTS) + ".")
	entry = HL.get(style_id)
	if entry is None:
		raise HairError(f"The library has no style called {style_id}.")
	if entry.get("kind") not in HL.SLOT_KINDS[slot]:
		raise HairError(f"{entry.get('name', style_id)} is {entry.get('kind')} hair and does not go in the {LABELS[slot].lower()} slot.")
	head = _head(session)
	old = block(session).get(slot) or {}
	rec = {"id": entry["id"], "object": old.get("object", ""), "lift_mm": float(old.get("lift_mm", 0.0)),
	       "volume": float(old.get("volume", 1.0)), "colour": _clean_colour(slot, old.get("colour"))}
	for k in ("quality", "lod"):               # the quality stays when a style is swapped for another
		if k in old:
			rec[k] = old[k]
	if "hid" in old:
		rec["hid"] = list(old["hid"])
	if not old and slot != "scalp" and rec["colour"]["match_hair"] and block(session).get("scalp"):
		rec["colour"] = {**_from_scalp(session), "match_hair": True}
	_put_colour_rgb(entry, rec["colour"])
	ob, stats = _build(session, slot, entry, rec, head)
	_store(session, slot, rec)
	if old.get("lods"):                        # the export copies are made again: they must show the style now worn
		rec["lods"] = list(old["lods"])
		make_lods(session, slot, save=False)
	if slot == "brows":
		_hide_brows(session, rec)
	from . import rig
	rig.bind_new(session)                      # P8: new hair hangs on the face skeleton too
	if save:
		E.save(session)
	return ob


def remove_style(session, slot, save=True):
	"""Take the style out of a slot (nothing happens when it is empty). Taking out eyebrow hair shows the head's own."""
	rec = block(session).get(slot)
	if not rec:
		return False
	remove_lods(session, slot, save=False)     # its export copies go with it
	_delete_object(bpy.data.objects.get(rec["object"]))
	if slot == "brows":
		_show_brows(session, rec)
	_forget(session, slot)
	if save:
		E.save(session)
	return True


def step(session, slot, delta, filters=None, save=True):
	"""The next (+1) or previous (-1) style of the filtered list for this slot, round the ends. Returns the style
	id now in the slot, or None when the list is empty."""
	lst = styles_for(slot, filters)
	if not lst:
		return None
	ids = [e["id"] for e in lst]
	cur = (block(session).get(slot) or {}).get("id")
	if cur in ids:
		i = (ids.index(cur) + (1 if delta >= 0 else -1)) % len(ids)
	else:
		i = 0 if delta >= 0 else len(ids) - 1
	add_style(session, slot, ids[i], save=save)
	return ids[i]


def adjust(session, slot, lift_mm=None, volume=None, save=True):
	"""Lift (mm along the scalp normal) and Volume (the offset from the scalp, as a factor). Needs a style in the slot."""
	rec = block(session).get(slot)
	if not rec:
		raise HairError(f"There is no style in the {LABELS.get(slot, slot).lower()} slot.")
	if lift_mm is not None:
		rec["lift_mm"] = float(np.clip(lift_mm, *LIFT_RANGE))
	if volume is not None:
		rec["volume"] = float(np.clip(volume, *VOLUME_RANGE))
	ob, entry = bpy.data.objects.get(rec["object"]), HL.get(rec["id"])
	if ob is not None and entry is not None:
		HF.fit_object(ob, _head(session), variant(rec, entry), lift_mm=rec["lift_mm"], volume=rec["volume"])
		for name in rec.get("lods", ()):
			lo = bpy.data.objects.get(name)
			if lo is not None:
				HF.fit_object(lo, _head(session), HLOD.lod_entry(entry, rec.get("quality", "high"), lo.get("faceoff_lod", 0)),
				              lift_mm=rec["lift_mm"], volume=rec["volume"])
	if save:
		E.save(session)
	return rec


def _apply_colour(session, slot, rec):
	ob, entry = bpy.data.objects.get(rec["object"]), HL.get(rec["id"])
	if ob is None:
		return
	eff = _effective_colour(session, slot)
	for o in [ob] + [bpy.data.objects.get(name) for name in rec.get("lods", ())]:       # the export copies too
		if o is not None:
			HM.set_colour(o, HM.colour_of(entry, eff), eff["root_shade"], eff["shine"])


def set_colour(session, slot, preset=None, rgb=None, root_shade=None, shine=None, match_hair=None, save=True):
	"""Colour of a style: a preset (HAIR_COLOURS or "custom" with rgb as sRGB 0..1), Root shade 0..1, Shine 0..1.
	Match hair (beard, moustache, eyebrows) takes the scalp's colour; picking a colour for such a slot turns it off.
	A change to the scalp colour reaches every slot that matches it."""
	rec = block(session).get(slot)
	if not rec:
		raise HairError(f"There is no style in the {LABELS.get(slot, slot).lower()} slot.")
	c = rec["colour"]
	entry = HL.get(rec["id"])
	if preset is not None or rgb is not None:
		if rgb is not None:
			preset = HM.CUSTOM if preset in (None, HM.CUSTOM) else preset
		if preset != HM.CUSTOM and preset not in HM.HAIR_COLOURS:
			raise HairError(f"There is no hair colour called {preset}. Use one of: " + ", ".join(HM.HAIR_COLOURS) + ", custom.")
		c["preset"] = preset
		if rgb is not None:
			c["rgb"] = [round(float(np.clip(v, 0.0, 1.0)), 4) for v in rgb[:3]]
		if slot != "scalp" and match_hair is None:
			c["match_hair"] = False
	if root_shade is not None:
		c["root_shade"] = float(np.clip(root_shade, 0.0, 1.0))
	if shine is not None:
		c["shine"] = float(np.clip(shine, 0.0, 1.0))
	if match_hair is not None and slot != "scalp":
		c["match_hair"] = bool(match_hair)
	if slot != "scalp" and c["match_hair"] and block(session).get("scalp"):
		c.update(_from_scalp(session))
	if c["preset"] != HM.CUSTOM:
		_put_colour_rgb(entry, c)
	_apply_colour(session, slot, rec)
	if slot == "scalp":                       # the slots that match the hair follow it
		for other in SLOTS[1:]:
			r = block(session).get(other)
			if r and r["colour"].get("match_hair"):
				r["colour"].update(_from_scalp(session))
				_apply_colour(session, other, r)
	if save:
		E.save(session)
	return c


def restore(session, save=True):
	"""After a load: add back any hair object the file no longer holds (a session.json opened on a bare head), and
	hide the head's own eyebrows again where eyebrow hair is in use. Returns the slots that were rebuilt."""
	done = []
	head = bpy.data.objects.get(session.get("head", ""))
	if head is None:
		return done
	for slot in SLOTS:
		rec = block(session).get(slot)
		if not rec:
			continue
		ob = bpy.data.objects.get(rec["object"])
		if ob is not None and ob.type == "MESH" and HM.material_of(ob) is not None:
			if slot == "brows":
				_hide_brows(session, rec)
			continue
		entry = HL.get(rec["id"])
		if entry is None:
			log(f"the style {rec['id']} is not in the library; the {slot} hair was left out")
			continue
		try:
			_build(session, slot, entry, rec, head)
		except (RuntimeError, OSError, KeyError, ValueError) as e:
			log(f"the {slot} hair {rec['id']} could not be added again: {e}")
			continue
		if slot == "brows":
			_hide_brows(session, rec)
		done.append(slot)
	if done and save:
		E.save(session)
	return done


# ---------------------------------------------------------------- game-ready hair (P7-06)
def set_quality(session, slot, quality=None, lod=None, save=True):
	"""Show the style of a slot at a quality preset (ps2, game, high) and level of detail (0, 1, 2). High with level 0 is
	the style as it is in the library. Eyebrows have no level 2 (too small to be seen from where it is used); asking
	for it is an error. Returns the slot's record."""
	rec = block(session).get(slot)
	if not rec:
		raise HairError(f"There is no style in the {LABELS.get(slot, slot).lower()} slot.")
	q = quality if quality is not None else rec.get("quality", "high")
	lv = int(lod if lod is not None else rec.get("lod", 0))
	if q not in HLOD.PRESETS:
		raise HairError(f"There is no quality called {q}. Use one of: " + ", ".join(HLOD.PRESETS) + ".")
	if lv not in (0, 1, 2):
		raise HairError("The level of detail is 0, 1 or 2.")
	entry = HL.get(rec["id"])
	if entry is not None and lv == 2 and HLOD.lod_entry(entry, q, 2) is entry:
		raise HairError(f"{entry['name']} has no level 2 (a shell for far away): it is too small to be seen from there.")
	for k, default, v in (("quality", "high", q), ("lod", 0, lv)):
		if v == default:
			rec.pop(k, None)
		else:
			rec[k] = v
	add_style(session, slot, rec["id"], save=False)     # makes the export copies again when there are any
	if save:
		E.save(session)
	return block(session)[slot]


def quality_line(session, slot):
	"""For the panel: "Hair: 742 / 300 / 118 triangles, 512 px" for the slot's preset, or "" when there is no style."""
	rec = block(session).get(slot)
	entry = HL.get(rec["id"]) if rec else None
	if entry is None:
		return ""
	n, px = HLOD.summary(entry, rec.get("quality", "high"))
	tri = " / ".join("-" if t is None else f"{t:,}" for t in n)
	return f"{LABELS[slot]}: {tri} triangles, {px} px"


def make_lods(session, slot, save=True):
	"""Make the three levels of the slot's style at its quality as hidden export copies, named
	<hair object>_LOD0 .. _LOD2, each with ob["faceoff_lod"] and ob["faceoff_lod_range_m"] ([from, to] in metres: the
	switching distances, 0-8, 8-20 and 20 up, proposed and not yet agreed). They follow the head with the style.
	A level the style has not (eyebrows at 2) is left out. Returns their names."""
	rec = block(session).get(slot)
	if not rec:
		raise HairError(f"There is no style in the {LABELS.get(slot, slot).lower()} slot.")
	entry = HL.get(rec["id"])
	head = _head(session)
	remove_lods(session, slot, save=False)
	q = rec.get("quality", "high")
	names = []
	for lv in range(3):
		ent = HLOD.lod_entry(entry, q, lv)
		if lv == 2 and ent is entry:
			continue
		name = f"{rec['object']}_LOD{lv}"
		ob = bpy.data.objects.new(name, HF.new_mesh(ent, name))
		ob[PROP] = slot
		ob["faceoff_hair_id"] = entry["id"]
		ob["faceoff_lod"] = lv
		ob["faceoff_lod_range_m"] = [HLOD.LOD_RANGES_M[lv][0], HLOD.LOD_RANGES_M[lv][1]]
		coll = head.users_collection[0] if head.users_collection else bpy.context.scene.collection
		coll.objects.link(ob)
		ob.parent = head
		ob.matrix_parent_inverse = head.matrix_world.inverted()
		eff = _effective_colour(session, slot)
		ob.data.materials.append(HM.make_material(ent, HM.colour_of(entry, eff), eff["root_shade"], eff["shine"], name=name))
		HM.write_root_shade(ob, eff["root_shade"])
		HF.fit_object(ob, head, ent, lift_mm=rec["lift_mm"], volume=rec["volume"])
		ob.hide_viewport = ob.hide_render = True       # hidden copies: three styles on top of each other in a render
		names.append(name)
	rec["lods"] = names
	if save:
		E.save(session)
	return names


def remove_lods(session, slot, save=True):
	"""Delete the export copies of a slot. Returns how many there were."""
	rec = block(session).get(slot)
	if not rec:
		return 0
	n = 0
	for name in rec.pop("lods", []):
		ob = bpy.data.objects.get(name)
		if ob is not None:
			_delete_object(ob)
			n += 1
	if save:
		E.save(session)
	return n


def status_line(session):
	b = block(session)
	if not b:
		return "No hair yet. Pick a style below."
	return ", ".join(f"{LABELS[s].lower()}: {HL.get(b[s]['id'])['name'] if HL.get(b[s]['id']) else b[s]['id']}" for s in SLOTS if s in b)
