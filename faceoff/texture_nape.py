# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Faces on the outside of the head that do not use the skin's material (phase 3 finish, item 2).

An MPFB body mesh's mouth cavity reaches the back of the head: a few faces of the inner-mouth material (no picture, no
skin) lie on the outer surface at the nape and show as a white (or dark red) patch in the head's texture view,
also with the head's original texture. The bake gives them the skin's material and paints their part of the
picture from the skin around, like any other gap. Only faces that

  - are in the part of the head the texture is made for (every corner in the fitted region),
  - use another material that has no picture of its own,
  - have all corners visible from outside the head (visibility.py), so the mouth's inside is left alone, and
  - are behind the middle of the head (the lips' rim is visible too, and stays as it is)

are taken. What was changed is remembered on the object (STRAY) so Clear texture can put it back.
"""
import json

import numpy as np

STRAY = "faceoff_stray_faces"


def pick(tv, tm, slot, near_tris, fade, host_full, cen_y, back_y, other_has_picture):
	"""Loop-triangle numbers (into tv/tm) of the stray faces. tv: corners per triangle; tm: material slot per
	triangle; slot: the skin's slot; near_tris: triangle numbers in the baked region; fade: per vertex (1 inside
	the region); host_full: per vertex, whether it can be seen from outside; cen_y: each triangle's centre y;
	back_y: faces with a centre y beyond this are behind the middle; other_has_picture: {slot: bool}."""
	ok = np.zeros(len(tv), bool)
	ok[near_tris] = True
	ok &= (tm != slot) & (fade[tv] > 0.5).all(1) & host_full[tv].all(1) & (cen_y > back_y)
	for sl, has in other_has_picture.items():
		if has:
			ok &= tm != sl
	return np.where(ok)[0]


def other_slot_pictures(ob, slot):
	"""{slot index: whether that slot's material shows a picture} for every slot but the skin's."""
	out = {}
	for i, sl in enumerate(ob.material_slots):
		if i == slot:
			continue
		m = sl.material
		out[i] = bool(m is not None and m.use_nodes and any(n.type == "TEX_IMAGE" and n.image for n in m.node_tree.nodes))
	return out


def remember(ob, polys, was):
	d = {}
	try:
		d = json.loads(ob.get(STRAY) or "{}")
	except (TypeError, ValueError):
		pass
	for p, w in zip(polys, was):
		d.setdefault(str(int(p)), int(w))
	ob[STRAY] = json.dumps(d)


def assign(ob, polys, slot):
	"""Give these polygons the skin's slot; the old slots are remembered. Returns how many changed."""
	me = ob.data
	changed, was = [], []
	for p in polys:
		if me.polygons[int(p)].material_index != slot:
			was.append(me.polygons[int(p)].material_index)
			changed.append(int(p))
			me.polygons[int(p)].material_index = slot
	if changed:
		remember(ob, changed, was)
		me.update()
	return len(changed)


def restore(ob):
	"""Put the faces assign() moved back. Returns how many."""
	if STRAY not in ob:
		return 0
	try:
		d = json.loads(ob[STRAY])
	except (TypeError, ValueError):
		d = {}
	me = ob.data
	n = 0
	for p, w in d.items():
		if int(p) < len(me.polygons) and w < len(ob.material_slots):
			me.polygons[int(p)].material_index = int(w)
			n += 1
	del ob[STRAY]
	if n:
		me.update()
	return n
