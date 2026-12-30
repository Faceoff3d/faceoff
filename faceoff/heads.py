# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Several heads in one file (P1-04).

The rest of Face-Off works on one session at a time, kept in the text block `faceoff_session.json`, with its photo
cameras and pictures under the names `FF_<photo>`, its cameras in the collection `Face-Off Cameras` and its texture
as `FF_texture`. That stays true for the *current* head. Every other head is parked: its session text, cameras,
pictures and camera collection are renamed to `...@<head id>...` (and the cameras hidden), so nothing clashes and
nothing else has to know about heads. Switching heads parks the current one and brings the other back.

What ties things to a head is the id in its session (`session["id"]`), written as the custom property
`faceoff_head_id` on the head, its followers, its cameras, its pictures and its camera collection. The head object
also carries `faceoff_text`, a pointer to its session text, so appending the head into another file brings its
session along (and "Reconstruct" is just: make that head current).

    list_heads()                 [{"id", "name", "object", "current", "session_text"}]
    add_head(context, kind)      a new default head beside the others; becomes current
    switch(context, id)          make this head current (returns its session)
    delete_head(context, id)     remove the head, its cameras, pictures, text and texture
    rename_head(id, name)
    repair()                     drop what belongs to heads that are gone; returns a message or ""
"""
import json
import os

import bpy

from . import engine as E
from . import session_format as F

ID, ROLE, SLOT, TEXTP, NAME = "faceoff_head_id", "faceoff_role", "faceoff_slot", "faceoff_text", "faceoff_name"
MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
HEAD_COLLECTION = "Face-Off Head"
GAP = 0.6                       # metres between two heads side by side


def _tag_changed(*ids):
	"""Tell Blender these datablocks changed. Setting a custom pointer (the scene's head, a head's session text)
	from Python does not, and Blender's undo keeps a datablock it believes unchanged as it is in memory: after an
	undo the scene could then still point at a head that is gone, which crashes Blender the next time the scene is
	evaluated (seen when a head was added by a script with no undo step of its own, then undone)."""
	for d in ids:
		try:
			if d is not None:
				d.update_tag()
		except (AttributeError, ReferenceError, RuntimeError):
			pass


def park_name(hid, slot):
	return f"FF@{hid}@{slot}"


def _text_name(hid):
	return f"faceoff_session@{hid}.json"


def _cameras_name(hid):
	return f"{E.COLLECTION} @{hid}"


# ---------------------------------------------------------------- what belongs to a head
def tag(session):
	"""Mark the head's objects, cameras, pictures and camera collection with its id (cheap; call it before saving)."""
	hid = session["id"]
	head = bpy.data.objects.get(session["head"])
	if head is not None:
		head[ID], head[ROLE], head[NAME] = hid, "head", session["name"]
	for n in session.get("followers") or []:
		o = bpy.data.objects.get(n)
		if o is not None:
			o[ID], o[ROLE] = hid, "follower"
	for v in session.get("views") or []:
		o = bpy.data.objects.get("FF_" + v["name"])
		if o is not None and o.get(ID) in (None, hid):
			o[ID], o[ROLE], o[SLOT] = hid, "camera", v["name"]
		img = bpy.data.images.get("FF_" + v["name"])
		if img is not None and img.get(ID) in (None, hid):
			img[ID], img[SLOT] = hid, v["name"]
	img = bpy.data.images.get("FF_texture")
	if img is not None and img.get(ID) in (None, hid):
		img[ID], img[SLOT] = hid, "texture"
	col = bpy.data.collections.get(E.COLLECTION)
	if col is not None and col.get(ID) in (None, hid):
		col[ID] = hid
	t = bpy.data.texts.get(E.TEXT)
	if head is not None and t is not None and head.get(TEXTP) != t:
		head[TEXTP] = t
		_tag_changed(head)


def _owned(hid):
	"""Every datablock tagged with this head id, by kind."""
	return {"objects": [o for o in bpy.data.objects if o.get(ID) == hid],
	        "images": [i for i in bpy.data.images if i.get(ID) == hid],
	        "collections": [c for c in bpy.data.collections if c.get(ID) == hid]}


def _heads_objects():
	return [o for o in bpy.data.objects if o.get(ROLE) == "head" and o.get(ID)]


def _session_text_of(ob):
	t = ob.get(TEXTP)
	if t is not None:
		return t
	return bpy.data.texts.get(_text_name(ob[ID]))


def current_id(session):
	return session["id"] if session else None


def list_heads(session=None, do_tag=True):
	"""All heads of the file. `session` is the current one; it is tagged first (do_tag), because a head becomes
	known to the file when it is tagged. A panel draw must not write to the file: it passes do_tag=False and the
	current head is listed from its session."""
	if session and do_tag:
		tag(session)
	out = []
	seen = set()
	for ob in sorted(_heads_objects(), key=lambda o: o.name):
		hid = ob[ID]
		seen.add(hid)
		out.append({"id": hid, "name": ob.get(NAME) or ob.name, "object": ob,
		            "current": bool(session) and session["id"] == hid, "session_text": _session_text_of(ob)})
	if session and session["id"] not in seen:
		ob = bpy.data.objects.get(session["head"])
		if ob is not None:
			out.append({"id": session["id"], "name": session["name"], "object": ob, "current": True,
			            "session_text": bpy.data.texts.get(E.TEXT)})
	return out


def count(session=None):
	return len(list_heads(session))


# ---------------------------------------------------------------- parking
def _rename(idb, new):
	if idb.name != new:
		old = bpy.data.objects.get(new) if isinstance(idb, bpy.types.Object) else None
		if old is not None and old is not idb:
			old.name = new + ".stale"
		idb.name = new
		if idb.name != new:       # the name is taken: the other one was left behind from a damaged file
			raise RuntimeError(f"cannot give {idb.name!r} the name {new!r}")


def park(session):
	"""The current head's session text, cameras, pictures and camera collection get their parked names."""
	hid = session["id"]
	E.save(session)
	tag(session)
	t = bpy.data.texts.get(E.TEXT)
	if t is not None:
		t.name = _text_name(hid)
	own = _owned(hid)
	for o in own["objects"]:
		if o.get(ROLE) == "camera":
			_rename(o, park_name(hid, o[SLOT]))
			o.hide_viewport = o.hide_render = True
			if bpy.context.scene.camera == o:
				bpy.context.scene.camera = None
	for i in own["images"]:
		_rename(i, park_name(hid, i[SLOT]))
	for c in own["collections"]:
		c.name = _cameras_name(hid)
		c.hide_viewport = c.hide_render = True


def unpark(hid):
	"""Bring a parked head's names back; returns its session text block (now named faceoff_session.json)."""
	own = _owned(hid)
	for o in own["objects"]:
		if o.get(ROLE) == "camera":
			_rename(o, "FF_" + o[SLOT])
			o.hide_viewport = o.hide_render = False
	for i in own["images"]:
		_rename(i, "FF_" + i[SLOT])
	for c in own["collections"]:
		c.name = E.COLLECTION
		c.hide_viewport = c.hide_render = False
	head = next((o for o in _heads_objects() if o[ID] == hid), None)
	t = _session_text_of(head) if head is not None else None
	if t is not None:
		t.name = E.TEXT
	return t


def _fix_names(s, head_ob, hid):
	"""An appended head may have been renamed by Blender; the session follows the objects, found by their id."""
	s["head"] = head_ob.name
	s["followers"] = [o.name for o in bpy.data.objects if o.get(ID) == hid and o.get(ROLE) == "follower"]
	s["id"] = hid
	return s


def switch(context, hid, current=None):
	"""Make head `hid` the current one: park the current head, bring this one back. Returns its session (the
	caller hands it to the panel). `current` is the current session, if there is one."""
	heads = {h["id"]: h for h in list_heads(current)}
	if hid not in heads:
		raise RuntimeError("that head is no longer in the file")
	if current and current["id"] == hid:
		return current
	if current:
		park(current)
	t = unpark(hid)
	if t is None:
		raise RuntimeError("that head has lost its session (the text block is gone)")
	E.forget_caches()
	s = E.load(rehome=True)
	if s is None:
		raise RuntimeError("that head's session could not be read")
	ob = heads[hid]["object"]
	_fix_names(s, ob, hid)
	s["name"] = ob.get(NAME) or s.get("name") or ob.name
	E.save(s)
	tag(s)
	sc = context.scene
	sc.faceoff_head = ob
	_tag_changed(sc, ob)
	cams = [v for v in s["views"] if v.get("cam")]
	sc.faceoff_active = ""
	if cams:
		sc.faceoff_active = cams[0]["name"]
		E.activate_view(s, cams[0]["name"], sc)
	return s


# ---------------------------------------------------------------- adding, renaming, deleting
def _unique_name(base, taken):
	if base not in taken:
		return base
	n = 2
	while f"{base} {n}" in taken:
		n += 1
	return f"{base} {n}"


def add_head(context, kind, current=None, at_x=None):
	"""Bring in a new default head beside the others (at x = at_x when given). It becomes the current head with a
	fresh session."""
	path = os.path.join(MODELS, f"default_head_{kind}.blend")
	if not os.path.exists(path):
		raise RuntimeError(f"default head missing: {path}")
	existing = list_heads(current)
	if current:
		park(current)
	with bpy.data.libraries.load(path, link=False) as (src, dst):
		dst.collections = [HEAD_COLLECTION]
	coll = dst.collections[0]
	context.scene.collection.children.link(coll)
	objs = list(coll.all_objects)
	head = next(o for o in objs if o.name.startswith("FaceOff_Head") and not o.name.startswith(("FaceOff_Head_Eyes", "FaceOff_Head_Brows")))
	others = [o for o in objs if o is not head]
	# beside the others: the next free place along x
	xs = [h["object"].location.x for h in existing]
	dx = at_x if at_x is not None else ((max(xs) + GAP) if xs else 0.0)
	for o in objs:
		if o.parent is None:
			o.location.x += dx
			if dx:
				o["faceoff_offset"] = [float(dx), 0.0, 0.0]      # engine.home_offset: the fit works on the head at home
	if dx:
		context.view_layer.update()                # so the world matrices are right before anything reads them
	name = _unique_name(kind.title(), {h["name"] for h in existing})
	E.forget_caches()
	s = E.new_session(head, followers=[o.name for o in others], out_dir=None)
	s["id"] = _unique_id(head.name)
	s["name"] = name
	tag(s)
	E.save(s)
	tag(s)
	sc = context.scene
	sc.faceoff_head = head
	sc.faceoff_active = ""
	_tag_changed(sc, head)
	return s


def _unique_id(base):
	used = {o.get(ID) for o in bpy.data.objects} | {t.name for t in bpy.data.texts}
	hid, n = base, 1
	while hid in used or _text_name(hid) in used:
		n += 1
		hid = f"{base}.{n:03d}"
	return hid


def rename_head(hid, name):
	name = (name or "").strip()
	if not name:
		raise ValueError("a head needs a name")
	for o in bpy.data.objects:
		if o.get(ID) == hid and o.get(ROLE) == "head":
			o[NAME] = name
	return name


def delete_head(context, hid, current=None, activate_next=True):
	"""Remove a head with everything that belongs to it. Returns the session to carry on with (another head's, or
	None when no head is left); the caller hands it to the panel."""
	heads = {h["id"]: h for h in list_heads(current)}
	if hid not in heads:
		return current
	is_current = bool(current) and current["id"] == hid
	if is_current:
		E.save(current)
		tag(current)
	nxt = next((h["id"] for h in heads.values() if h["id"] != hid), None)
	head_ob = heads[hid]["object"]
	ids = []                              # datablocks to remove, collected before anything goes
	own = _owned(hid)
	objs = list(own["objects"])
	meshes = [o.data for o in objs if o.type == "MESH"] + [o.data for o in objs if o.type == "CAMERA"]
	mats = [m for o in objs if o.type == "MESH" for m in o.data.materials if m is not None]
	imgs = list(own["images"])
	for m in mats:
		if m.node_tree:
			imgs += [n.image for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
	texts = [t for t in (_session_text_of(head_ob), bpy.data.texts.get(_text_name(hid))) if t is not None]
	if is_current:
		texts += [t for t in [bpy.data.texts.get(E.TEXT)] if t is not None]
	texts += snapshot_texts(hid)                      # its snapshots' copies in the .blend go with it
	colls = list(own["collections"]) + [c for o in objs for c in o.users_collection if c.name.startswith(HEAD_COLLECTION)]
	if is_current and context.scene.camera in objs:
		context.scene.camera = None
	ids = set(objs) | set(meshes) | set(mats) | set(imgs) | set(texts)
	for c in set(colls):
		if all(o in objs for o in c.all_objects):
			ids.add(c)
	names = {m.name.removesuffix("_FaceOff") for m in mats}
	bpy.data.batch_remove(ids)
	# the toned copies of its photos (views.apply_tone) carry no head id: with its cameras gone nothing uses them
	for im in [i for i in bpy.data.images if i.name.startswith("FF_") and i.name.endswith("_view") and not i.users]:
		bpy.data.images.remove(im)
	# the skin material the texture replaced (and its picture) are left with no user: take those too
	for m in [m for m in bpy.data.materials if m.users == 0 and m.name.removesuffix("_FaceOff") in names]:
		left = [n.image for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image] if m.node_tree else []
		bpy.data.materials.remove(m)
		for im in left:
			if im.users == 0:
				bpy.data.images.remove(im)
	E.forget_caches()
	try:
		from . import snapshots
		snapshots.refresh_cache()
	except Exception as e:                            # noqa: BLE001 - only the list in memory
		E.log("snapshot list not refreshed:", e)
	if is_current:
		context.scene.faceoff_head = None
		context.scene.faceoff_active = ""
		_tag_changed(context.scene)
		if nxt and activate_next:
			return switch(context, nxt, None)
		return None
	return current


def snapshot_texts(hid):
	"""The text blocks that hold this head's snapshots (snapshots.py keeps a copy of each in the .blend, named
	faceoff_snapshot_<id>.json, whose first line says which head it belongs to). They used to stay in the file for
	good after the head was deleted. A snapshot from before snapshots named their head belongs to no head in
	particular and is left alone; the snapshot files in the session's folder are left too (nothing of the owner's
	on disk is deleted with a head)."""
	from . import snapshot_store
	out = []
	for t in bpy.data.texts:
		if t.name.startswith("faceoff_snapshot_") and t.lines:
			meta = snapshot_store.meta_from_first_line(t.lines[0].body)
			if meta and hid and meta.get("head_id") == hid:
				out.append(t)
	return out


def repair(current=None):
	"""A scene that lost a head without Face-Off knowing: drop what belongs to heads that are gone. Returns
	(message, session): the message is "" when nothing was wrong; the session is the current one, or None when its
	head object was deleted by hand (its text is dropped too)."""
	alive = {o[ID] for o in _heads_objects()}
	dropped = False
	if current and E.find_head(current) is None:      # (a head that was only renamed is still there)
		dropped = True
		t = bpy.data.texts.get(E.TEXT)
		if t is not None:
			bpy.data.texts.remove(t)
		current = None
	gone = set()
	for kind in (bpy.data.objects, bpy.data.images, bpy.data.collections):
		for d in kind:
			hid = d.get(ID)
			if hid and hid not in alive:
				gone.add(hid)
	rm = []
	for hid in gone:
		own = _owned(hid)
		rm += own["objects"] + own["images"] + own["collections"]
		t = bpy.data.texts.get(_text_name(hid))
		if t is not None:
			rm.append(t)
	if rm:
		bpy.data.batch_remove(set(rm))
	emptied = [c for c in bpy.data.collections if c.name.startswith((HEAD_COLLECTION, "FaceFit Head")) and not c.all_objects
	           and not c.children]          # the head's own collection stays behind when its head was deleted by hand
	for c in emptied:
		bpy.data.collections.remove(c)
	if rm or dropped or emptied:
		return "Scene was damaged: a head was missing, so its cameras and pictures were removed.", current
	return "", current


def show_head(session):
	"""Show the head again if it was hidden (for example by an undo). Returns True when it had to."""
	ob = bpy.data.objects.get(session["head"])
	if ob is None:
		return False
	hidden = ob.hide_viewport or ob.hide_get()
	if hidden:
		ob.hide_viewport = False
		ob.hide_set(False)
	return hidden


def is_hidden(session):
	ob = bpy.data.objects.get(session["head"]) if session else None
	return bool(ob is not None and (ob.hide_viewport or ob.hide_get()))
