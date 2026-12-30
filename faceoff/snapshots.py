# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off snapshots inside Blender (P6-03): save, list, rename, delete, restore, compare.

A snapshot is a named copy of the session. It is saved as a file in `<session folder>/snapshots/` and as a text
block `faceoff_snapshot_<id>.json` in the .blend (snapshot_store.py has the file side and the reasons). It never
replaces an older one. Restore puts the pins, cameras, shape, settings and texture back exactly, with no solve.

    save(session, name=None, auto=False)   -> meta       a new snapshot
    auto(session, why)                     -> meta|None  an automatic one, unless nothing changed since the last
    snapshots(session, force=False)        -> [meta]     oldest first (cached; changed by the calls below)
    rename(session, sid, name), delete(session, sid)
    restore(session, sid)                  -> notes      the session changes in place; the caller saves it
    compare(session, a, b="current")       -> dict       the table, the per-vertex distance in mm, the largest
    compare_open(session, result) / compare_close()      two temporary shape keys, a difference map (Blender)

The compare view adds shape keys FaceOff_A and FaceOff_B and a colour attribute FaceOff_diff to the head, switches
the real FaceOff key off while it is open (its data is never changed) and removes all of it on close, on saving the
file and on opening one. Nothing here touches any other shape key.
"""
import copy
import os
import time

import bpy
import numpy as np
from bpy.app.handlers import persistent

from . import engine as E
from . import metrics as M
from . import session_format as F
from . import shape_keys as SK
from . import snapshot_store as S
from . import views as V

SnapshotError = S.SnapshotError
TEXT_PREFIX = "faceoff_snapshot_"
KEY_A, KEY_B, DIFF = "FaceOff_A", "FaceOff_B", "FaceOff_diff"
DIFF_FULL_MM = 5.0               # the map is red at this distance or more
_cache = {"metas": None, "for": None}        # the list, and the head and folder it was read for
_cmp = {"result": None, "shown": None, "shading": [], "colour": None}


# ---------------------------------------------------------------- listing
def _text_name(sid):
	return TEXT_PREFIX + sid + ".json"


@persistent                  # it is also an undo and redo handler: without this Blender drops it when a file is opened
def refresh_cache(*_):
	_cache["metas"] = None


def snapshots(session, force=False):
	"""Every snapshot of this session's head, oldest first: those in the folder and those only in the .blend. The
	list in memory belongs to one head: choosing another head reads it again."""
	key = (session.get("id"), S.folder_for(session))
	if _cache["metas"] is not None and not force and _cache["for"] == key:
		return _cache["metas"]
	by_id = {m["id"]: m for m in S.listing(S.folder_for(session)) if S.of_head(m, session)}
	for t in bpy.data.texts:
		if t.name.startswith(TEXT_PREFIX) and t.lines:
			m = S.meta_from_first_line(t.lines[0].body)
			if m and S.of_head(m, session):
				if m["id"] in by_id:
					by_id[m["id"]]["where"] = "both"
				else:
					m["where"] = "blend"
					by_id[m["id"]] = m
	_cache["metas"], _cache["for"] = [by_id[k] for k in sorted(by_id)], key
	return _cache["metas"]


def get(session, sid):
	"""The full snapshot (meta and session). The file is read first, the text block when there is no file."""
	path = os.path.join(S.folder_for(session), sid + ".json") if S.folder_for(session) else ""
	if path and os.path.exists(path):
		return S.read(path)
	t = bpy.data.texts.get(_text_name(sid))
	if t is None:
		raise SnapshotError(f"there is no snapshot {sid}")
	return S.read(t.as_string())


# ---------------------------------------------------------------- save, rename, delete
def save(session, name=None, auto=False):
	"""A new snapshot of the session as it is now. Returns its meta. Nothing older is touched."""
	folder = S.folder_for(session)
	meta, text, _ = S.make(session, name, auto, folder)
	if folder:
		S.write(folder, meta, text)
	t = bpy.data.texts.new(_text_name(meta["id"]))
	t.write(text)
	refresh_cache()
	if auto:
		prune(session)
	return meta


def auto(session, why="automatic"):
	"""An automatic snapshot before something changes the fit, unless the session is the same as one already kept
	(any snapshot, not only the newest: then there is nothing new to keep). Only the last ten automatic ones are kept."""
	if not session or not session.get("views"):
		return None
	now = S.digest(session)
	if any(m.get("digest") == now for m in snapshots(session)):
		return None
	return save(session, f"auto: {why}, {time.strftime('%H:%M')}", auto=True)


def prune(session):
	for sid in S.auto_to_prune(snapshots(session, force=True)):
		delete(session, sid)


def rename(session, sid, name):
	name = (name or "").strip()
	if not name:
		raise SnapshotError("a snapshot needs a name")
	folder = S.folder_for(session)
	if folder and os.path.exists(os.path.join(folder, sid + ".json")):
		S.rename(folder, sid, name)
	t = bpy.data.texts.get(_text_name(sid))
	if t is not None:
		snap = S.read(t.as_string())
		meta = S.meta_of(snap)
		meta.pop("where", None)
		meta["name"] = name
		sess = snap["session"]
		t.clear()
		t.write(S.snapshot_text(meta, sess))
	refresh_cache()


def delete(session, sid):
	folder = S.folder_for(session)
	if folder:
		S.delete(folder, sid)
	t = bpy.data.texts.get(_text_name(sid))
	if t is not None:
		bpy.data.texts.remove(t)
	refresh_cache()


# ---------------------------------------------------------------- restore
def _upgraded(snap):
	"""The snapshot's session in the current format (an older snapshot goes through session_format.migrate)."""
	try:
		s, notes = F.migrate(snap["session"])
		F.check(s, "this snapshot")
	except F.SessionError as e:
		raise SnapshotError(str(e)) from None
	return s, notes


def restore(session, sid):
	"""Put the pins, cameras, shape, settings and texture of a snapshot back, in place, without solving. The
	present state is kept first as an automatic snapshot when it is not already in one. The caller saves the
	session (ui.refresh). Returns notes for the user. Raises SnapshotError and changes nothing when the snapshot
	cannot be used (a different head)."""
	snap = get(session, sid)
	s2, notes = _upgraded(snap)
	ob = bpy.data.objects.get(session["head"])
	bind = s2.get("bind")
	if s2["head"] != session["head"] or ob is None or (bind and bind.get("verts") != len(ob.data.vertices)):
		raise SnapshotError("this snapshot was made with a different head set-up; Start over and fit again instead")
	if s2.get("U") is not None:
		b = E.basis(_like(s2))          # the control layout the saved offsets belong to
		if b is None or len(s2["U"]) != b.m:
			raise SnapshotError("this snapshot was made with a different head set-up; Start over and fit again instead")
	auto(session, "before restoring")
	keep = {v["name"] for v in s2["views"]}
	for v in list(session["views"]):
		if v["name"] not in keep:
			V.remove_view_data(v["name"])
	for k in S.RESTORED:
		session[k] = copy.deepcopy(s2[k]) if s2.get(k) is not None else None
	if session.get("texture") is None:
		session.pop("texture", None)
	if not isinstance(session.get("start"), dict):      # P2-05b: a snapshot from before the sliders is the plain head
		session["start"] = copy.deepcopy(F.NEW_FIELDS["start"])
	E.apply(session)
	tex = session.get("texture")
	img = bpy.data.images.get("FF_texture")
	if tex and img is not None and os.path.exists(tex):
		img.filepath = tex
		img.reload()
	try:
		V.reapply_all(session)
	except Exception as e:
		E.log("tone not reapplied after restoring a snapshot:", e)
	return notes


# ---------------------------------------------------------------- compare
def _like(sd):
	"""The few fields the shape depends on, as a session-like dict (the engine's shape code reads only these)."""
	return {"head": sd["head"], "bind": sd.get("bind"), "settings": sd["settings"], "U": sd.get("U"),
	        "start": sd.get("start")}       # P2-05b: the shape also depends on the starting-shape sliders


def _facts(sd, label):
	views = sd.get("views") or []
	U = None if sd.get("U") is None else np.array(sd["U"])
	moves = None if U is None else np.linalg.norm(U, axis=1) * 1000
	folds = M.fold_counts(_like(sd))
	st = sd["settings"]
	return {"label": label, "photos": len(views), "fitted": sum(1 for v in views if v.get("cam")),
	        "pins": sum(len(v["pins"]) for v in views),
	        "hand_pins": sum(1 for v in views for p in v["pins"] if p["kind"] == "manual"),
	        "miss_px": {v["name"]: v["rms_px"] for v in views if v.get("rms_px") is not None},
	        "stiffness": st["rigidity"], "symmetry": st["symmetry"],
	        "inside_out": folds["inside_out"], "bent": folds["bent"],
	        "move_max_mm": None if moves is None else round(float(moves.max()), 2),
	        "move_mean_mm": None if moves is None else round(float(moves.mean()), 2),
	        "texture": os.path.basename(sd["texture"]) if sd.get("texture") else None}


def _side(session, ref):
	"""(session-like dict, label) for a snapshot id or "current"."""
	if ref == "current":
		return session, "current"
	snap = get(session, ref)
	s2, _ = _upgraded(snap)
	return s2, snap["name"]


def compare(session, a, b="current"):
	"""Two versions of the fit side by side: a table of numbers and the distance between the two head shapes at
	every vertex (millimetres). a and b are snapshot ids or "current"."""
	sa, la = _side(session, a)
	sb, lb = _side(session, b)
	if sa["head"] != sb["head"]:
		raise SnapshotError("these two were made on different heads and cannot be compared")
	Xa, Xb = E.current_coords(_like(sa)), E.current_coords(_like(sb))
	diff = np.linalg.norm(Xa - Xb, axis=1) * 1000.0
	fa, fb = _facts(sa, la), _facts(sb, lb)
	rows = [("Photos fitted", f"{fa['fitted']} of {fa['photos']}", f"{fb['fitted']} of {fb['photos']}"),
	        ("Pins (by hand)", f"{fa['pins']} ({fa['hand_pins']})", f"{fb['pins']} ({fb['hand_pins']})"),
	        ("Stiffness", f"{fa['stiffness']:g}", f"{fb['stiffness']:g}"),
	        ("Symmetry", f"{fa['symmetry']:g}", f"{fb['symmetry']:g}")]
	for name in list(fa["miss_px"]) + [n for n in fb["miss_px"] if n not in fa["miss_px"]]:
		x, y = fa["miss_px"].get(name), fb["miss_px"].get(name)
		rows.append((f"Miss on {name} (px)", "-" if x is None else f"{x:.1f}", "-" if y is None else f"{y:.1f}"))
	rows += [("Faces turned inside out", str(fa["inside_out"]), str(fb["inside_out"])),
	         ("Faces bent past 60 degrees", str(fa["bent"]), str(fb["bent"])),
	         ("Largest control move (mm)", _mm(fa["move_max_mm"]), _mm(fb["move_max_mm"])),
	         ("Texture", fa["texture"] or "none", fb["texture"] or "none")]
	i = int(diff.argmax())
	return {"a": fa, "b": fb, "rows": rows, "diff_mm": diff, "max_mm": float(diff[i]), "max_vertex": i,
	        "mean_mm": float(diff.mean()), "Xa": Xa, "Xb": Xb, "head": sa["head"],
	        "ids": [a, b], "labels": [la, lb]}


def _mm(x):
	return "-" if x is None else f"{x:.1f}"


def heat(mm, full=DIFF_FULL_MM):
	"""Blue at 0 mm, through cyan, green and yellow, to red at `full` mm or more (rows of r, g, b)."""
	t = np.clip(np.asarray(mm, float) / full, 0, 1)
	r = np.clip(4 * t - 2, 0, 1)
	g = np.clip(np.minimum(4 * t, 4 - 4 * t), 0, 1)
	b = np.clip(2 - 4 * t, 0, 1)
	return np.stack([r, g, b], 1)


def dump_for_picture(result, session, path):
	"""What the command line needs to draw the compare picture (it has Pillow; Blender does not): the head's
	triangles, the two shapes and the distance, in one .npz."""
	ob = E.head_object(session)
	me = ob.data
	me.calc_loop_triangles()
	tri = np.empty(len(me.loop_triangles) * 3, np.int32)
	me.loop_triangles.foreach_get("vertices", tri)
	np.savez_compressed(path, tri=tri.reshape(-1, 3), Xa=result["Xa"], Xb=result["Xb"], diff_mm=result["diff_mm"],
	                    labels=np.array(result["labels"]), full_mm=DIFF_FULL_MM)
	return path


# ---------------------------------------------------------------- the compare view in Blender
def _set_key(ob, name, world):
	me = ob.data
	if not me.shape_keys:
		ob.shape_key_add(name="Basis", from_mix=False)
	kb = me.shape_keys.key_blocks.get(name) or ob.shape_key_add(name=name, from_mix=False)
	Mi = np.linalg.inv(E.canon_world(ob))       # `world` is in the solver's frame (head at scale 1, at home)
	kb.data.foreach_set("co", (world @ Mi[:3, :3].T + Mi[:3, 3]).ravel())
	return kb


def compare_active():
	return any(ob.type == "MESH" and ob.data.shape_keys and (KEY_A in ob.data.shape_keys.key_blocks)
	           for ob in bpy.data.objects)


def compare_open(session, result):
	"""Show a compare result on the head: FaceOff_A and FaceOff_B shape keys (A is shown), the real FaceOff key
	switched off while this is open, and the colour attribute FaceOff_diff. Close it with compare_close()."""
	compare_close()
	ob = E.head_object(session)
	_set_key(ob, KEY_A, result["Xa"])
	_set_key(ob, KEY_B, result["Xb"])
	real = ob.data.shape_keys.key_blocks.get(E.KEY)
	if real is not None:
		ob["faceoff_cmp_prev"] = real.value
		real.value = 0.0
	me = ob.data
	_cmp["colour"] = (me.color_attributes.active_color_name, me.color_attributes.render_color_index)
	att = me.color_attributes.new(DIFF, "FLOAT_COLOR", "POINT")
	rgba = np.ones((len(me.vertices), 4), np.float32)
	rgba[:, :3] = heat(result["diff_mm"])
	att.data.foreach_set("color", rgba.ravel())
	_cmp["result"] = result
	show(ob, "A")
	return ob


def show(ob, which):
	"""Switch the head between the two versions ("A" or "B") or to the difference map ("map")."""
	kbs = ob.data.shape_keys.key_blocks
	kbs[KEY_A].value = 1.0 if which in ("A", "map") else 0.0
	kbs[KEY_B].value = 1.0 if which == "B" else 0.0
	_cmp["shown"] = which
	me = ob.data
	if which == "map":
		if DIFF in me.color_attributes:
			me.color_attributes.active_color = me.color_attributes[DIFF]
		_viewport_colours(True)
	else:
		_viewport_colours(False)
	ob.data.update()


def _viewport_colours(on):
	"""Solid shading with vertex colours in every 3D view while the difference map is shown, put back after."""
	wm = bpy.context.window_manager
	spaces = [sp for w in (wm.windows if wm else []) for a in w.screen.areas if a.type == "VIEW_3D" for sp in a.spaces
	          if sp.type == "VIEW_3D"]
	if on:
		if not _cmp["shading"]:
			_cmp["shading"] = [(sp, sp.shading.type, sp.shading.color_type) for sp in spaces]
		for sp in spaces:
			sp.shading.type, sp.shading.color_type = "SOLID", "VERTEX"
	else:
		for sp, t, c in _cmp["shading"]:
			try:
				sp.shading.type, sp.shading.color_type = t, c
			except ReferenceError:
				pass
		_cmp["shading"] = []


def compare_close(*_):
	"""Remove everything the compare view added and put the real shape key back as it was. Safe to call at any
	time, also when nothing is open."""
	_viewport_colours(False)
	for ob in bpy.data.objects:
		if ob.type != "MESH":
			continue
		me = ob.data
		keys = me.shape_keys
		if keys:
			for name in (KEY_A, KEY_B):
				kb = keys.key_blocks.get(name)
				if kb is not None:
					SK.remove_key(ob, kb)
			real = keys.key_blocks.get(E.KEY)
			if real is not None and "faceoff_cmp_prev" in ob:
				real.value = ob["faceoff_cmp_prev"]
		if "faceoff_cmp_prev" in ob:
			del ob["faceoff_cmp_prev"]
		if DIFF in me.color_attributes:
			me.color_attributes.remove(me.color_attributes[DIFF])
			prev = _cmp.get("colour")
			if prev and prev[0] and prev[0] in me.color_attributes:
				me.color_attributes.active_color = me.color_attributes[prev[0]]
		me.update()
	_cmp["result"] = _cmp["shown"] = None
	_cmp["colour"] = None


@persistent
def _before_save(*_):
	compare_close()


@persistent
def _after_load(*_):
	_cmp.update(result=None, shown=None, shading=[], colour=None)
	compare_close()
	refresh_cache()


HANDLERS = (("save_pre", _before_save), ("load_post", _after_load), ("undo_post", refresh_cache), ("redo_post", refresh_cache))


def register():
	for name, fn in HANDLERS:
		if fn not in getattr(bpy.app.handlers, name):
			getattr(bpy.app.handlers, name).append(fn)


def unregister():
	for name, fn in HANDLERS:
		if fn in getattr(bpy.app.handlers, name):
			getattr(bpy.app.handlers, name).remove(fn)
	compare_close()
