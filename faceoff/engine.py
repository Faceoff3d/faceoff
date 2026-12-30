# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off engine: everything Face-Off does inside Blender, with no user interface in it.

The panel (ui.py) and the command line (headless.py, driven by cli.py) both call these functions, so
The command line and the Blender panel work on the same session and the same results.

A session is one plain dictionary (saved as JSON beside the work and inside the .blend as the text
"faceoff_session.json"; files made under the old name FaceFit are read too, see adopt_old_names).
Its format has a version number; session_format.py brings older sessions forward when they are loaded:
    version       the session format (session_format.CURRENT)
    head          name of the head mesh object (for example "FaceOff_Head")
    followers     other meshes that must move with it (eyes, teeth, tongue, hair)
    settings      rigidity, symmetry, auto_weight, manual_weight, n_controls, expression_penalty,
                  controls_visible_only (control points only where the head can be seen from outside), ...
    needs_refit   true when a format change means the saved shape must be fitted again
    bind          which mesh vertex each MediaPipe face point sits on (made once by bind())
    views         one per photo: path, size, focal, camera, pins, expression amounts, fit error
    U             the fitted control offsets (the shape)
A pin is {"v": vertex index, "uv": [u, v], "kind": "auto" | "manual", "lm": MediaPipe index or None}.
uv is measured from the picture centre in units of the picture width, v down (see solver.py).

The fitted shape is written as a new shape key named "FaceOff" (value 1) on the head and on every
follower. Nothing else on the mesh is changed: set the key to 0 to switch the fit off.
The character is expected to stand upright (z up) and face -Y, as MPFB and Blender's front view do.
"""
import atexit
import json
import os
import re
import subprocess
import tempfile

import bpy
import numpy as np
from contextlib import contextmanager
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import bake_rim
from . import eyes as EY
from . import fit_bind              # the binding looked at from the front and each side (also a Better fit feature)
from . import fit_extras as FX          # P2-00: what the Better fit features add to a fit (none: nothing changes)
from . import generated as GEN
from . import head_model as HM
from . import jobs as J
from . import model_settings as M
from . import prefs
from . import session_format as F
from . import solver as S
from . import solver_client as C
from . import texture_nape as TN
from . import texture_quality as TQ
from . import uvlayouts as UVL
from . import texture_settings as TS
from . import visibility as V

HERE = os.path.dirname(os.path.abspath(__file__))

KEY = "FaceOff"
TEXT = "faceoff_session.json"
COLLECTION = "Face-Off Cameras"
# Names used before the add-on was renamed from FaceFit (December 2026). Old files are read and converted.
OLD_KEY = "FaceFit"
OLD_TEXT = "facefit_session.json"
OLD_COLLECTION = "FaceFit"
OLD_MATERIAL_SUFFIX = "_FaceFit"
# the copy of a material that shows a made texture; Blender adds .001 when the name is taken (two heads that share a skin)
COPY_SUFFIX = re.compile(r"_(?:FaceOff|FaceFit)(?:\.\d+)?$")
DEFAULT_MODEL = os.path.normpath(os.path.join(HERE, "models", "face_landmarker.task"))
DEFAULT_SETTINGS = F.DEFAULT_SETTINGS
SessionError = F.SessionError
OVAL = {10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150,
        136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109}
EXPRESSION_PREFIXES = ("mouth", "jaw", "cheek", "eyeSquint", "eyeBlink", "noseSneer")
_cache = {}
load_notes = []       # what the last load() had to say about converting an older session (shown once by the panel)


def log(*a):
	print("[faceoff]", *a, flush=True)


def env_setting(name, default=None):
	"""FACEOFF_<name> from the environment, or the old FACEFIT_<name>, or the default. For PYTHON with nothing
	set, the first Python on this computer that has the packages (searched once, on the first job, not at start)."""
	got = os.environ.get("FACEOFF_" + name) or os.environ.get("FACEFIT_" + name)
	if not got and name == "PYTHON":
		got = prefs.find_python()
	return got or default


def adopt_old_names(session=None):
	"""Give data made under the old name FaceFit its Face-Off names: the session text, the cameras'
	collection and the fitted shape key on the head and its followers. Safe to call any number of times."""
	try:
		_adopt_old_names(session)
	except AttributeError as e:
		# a panel is being drawn: Blender allows no change to data then ("Writing to ID classes in this context is
		# not allowed"), and the panel showed a Python error for a file from before the rename. The next save renames.
		if "not allowed" not in str(e):
			raise


def _adopt_old_names(session):
	t = bpy.data.texts.get(OLD_TEXT)
	if t is not None:
		if bpy.data.texts.get(TEXT) is None:
			t.name = TEXT
		else:
			bpy.data.texts.remove(t)
	col = bpy.data.collections.get(OLD_COLLECTION)
	if col is not None and bpy.data.collections.get(COLLECTION) is None:
		col.name = COLLECTION
	if session:
		for name in [session.get("head")] + list(session.get("followers") or []):
			ob = bpy.data.objects.get(name) if name else None
			if ob is not None and ob.type == "MESH":
				_adopt_old_key(ob)


def _adopt_old_key(ob):
	keys = ob.data.shape_keys
	if keys and keys.key_blocks.get(OLD_KEY) is not None and keys.key_blocks.get(KEY) is None:
		keys.key_blocks[OLD_KEY].name = KEY


# ---------------------------------------------------------------- session
def new_session(head, followers=None, out_dir=None, mediapipe_model=None):
	head_ob = bpy.data.objects[head] if isinstance(head, str) else head
	if followers is None:
		followers = guess_followers(head_ob)
	s = {"version": F.CURRENT, "head": head_ob.name, "followers": list(followers), "out_dir": out_dir or "",
	     "mediapipe_model": mediapipe_model or "", "settings": dict(DEFAULT_SETTINGS),
	     "bind": None, "views": [], "U": None, "report": None, "needs_refit": False,
	     "id": head_ob.name, "name": head_ob.name, "head_resolution": "mid", "parts": {}, "scale": 1.0,
	     "expressions": F.new_expressions(), "texture_settings": TS.new(),
	     "eyes": EY.block_for(head_ob, followers), **json.loads(json.dumps(F.NEW_FIELDS))}
	if head_ob.get("faceoff_default_head") or head_ob.get("facefit_default_head"):
		s["settings"].update(F.DEFAULT_HEAD_SETTINGS)
	# P1-14: a new head starts with the defaults from the preferences
	prefs.apply_defaults(s)
	return prefs.apply_head_defaults(s)         # the preferences' head resolution and scale (only when not the built-in ones)


def mediapipe_model(session):
	"""The MediaPipe model file for this session: its own choice if that file exists, else Face-Off's."""
	path = session.get("mediapipe_model") or ""
	if path and not os.path.exists(path):
		log(f"the session's MediaPipe model is not at {path}; using Face-Off's own")
		path = ""
	return path or DEFAULT_MODEL


FOLLOWER_REACH = 0.1          # how far beside the head (metres, at scale 1) the middle of one of its parts may lie


def _box_in_world(ob):
	M = world_matrix(ob)
	return np.array([c[:] for c in ob.bound_box]) @ M[:3, :3].T + M[:3, 3]


def guess_followers(head_ob):
	"""Face parts that sit on the head: same parent, above the shoulders, and at the head itself. "At the head" is
	measured: a cube three metres to the side at head height used to be taken too and was given the fit's shape
	keys."""
	out = []
	H = _box_in_world(head_ob)
	top = float(H[:, 2].max())
	# where the head is, from above: the head mesh's own vertices above the shoulders (a whole body's box is as wide
	# as its arms)
	co = np.empty(len(head_ob.data.vertices) * 3)
	head_ob.data.vertices.foreach_get("co", co)
	M = world_matrix(head_ob)
	P = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
	P = P[P[:, 2] > top - 0.33]
	low, high = (P.min(0), P.max(0)) if len(P) else (H.min(0), H.max(0))
	reach = FOLLOWER_REACH * max(1.0, float(head_ob.get("faceoff_scale") or 1.0))
	for ob in bpy.data.objects:
		if EY.owns(ob) and ob != head_ob:       # Face-Off's own eye objects: by collection (an eyeball just loaded has no
			if set(ob.users_collection) & set(head_ob.users_collection) \
					and ob.get("faceoff_head_id") in (None, head_ob.get("faceoff_head_id")):      # world place yet)
				out.append(ob.name)
			continue
		if ob.type != "MESH" or ob == head_ob or ob.parent != head_ob.parent:
			continue
		if ob.get("faceoff_hair"):         # P7 hair: hair is fitted through its own binding (hair_fit), never a follower
			continue
		if ob.get("faceoff_head_id") not in (None, head_ob.get("faceoff_head_id")):
			continue            # a part of another head (P1-04)
		B = _box_in_world(ob)
		middle = (B.min(0) + B.max(0)) / 2.0
		if B[:, 2].min() > top - 0.33 and middle[2] < top + reach and all(low[i] - reach <= middle[i] <= high[i] + reach
		                                                                    for i in (0, 1)):
			out.append(ob.name)
	return out


def save(session, scene=None, path=None, text=True):
	"""Write the session into the .blend (text block) and, when it has a file, beside the work. Both copies
	are the same text, always in the current format. The panel calls this after every change, because Blender's
	undo (P0-06) brings the session back from the text block. text=False writes only the file (used after an undo,
	when the text block already holds the session)."""
	adopt_old_names(session)
	if path is None:
		if session.get("saved_in"):
			_rehome(session)        # the file was saved somewhere else (Save As) since the last change
		if text and bpy.data.filepath:
			session["saved_in"] = bpy.data.filepath      # which .blend holds this text (see _rehome)
	path = path or session.get("file")
	if path:
		session["file"] = path
	F.check(session)
	txt = F.dumps(session)       # many short lines: Blender takes seconds to store one very long line
	if text:
		t = bpy.data.texts.get(TEXT) or bpy.data.texts.new(TEXT)
		t.clear()
		t.write(txt)
	if path:
		os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
		with open(path, "w", encoding="utf-8") as f:
			f.write(txt)


def forget_caches():
	"""Drop what is kept per mesh (control layout, hidden vertices): a different file or an undo step may hold a
	different head."""
	_cache.clear()


MOVED_NOTE = ("This .blend was copied or saved away from where its session was made ({was}). Face-Off now keeps what it "
              "writes beside this file and leaves the other folder alone.")


def _same_folder(a, b):
	return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _other_session(path, session):
	"""Whether `path` is a session file of other photos than this session's (it must not be written over)."""
	try:
		with open(path, encoding="utf-8") as f:
			other = json.load(f)
		return (other.get("head") != session.get("head")
		        or [v.get("name") for v in other.get("views") or []][:1] != [v.get("name") for v in session["views"]][:1])
	except (OSError, ValueError, AttributeError, TypeError):
		return True


def _rehome(session):
	"""The session inside a .blend names the folder it was made in: its session.json ("file") and where new files go
	("out_dir"). A copy of the .blend (or of the whole folder) opened elsewhere used to go on writing there, over the
	original's session.json. Such a session moves to the folder of the .blend that is open: it takes the session.json
	beside it when that one is this session's (a copied folder), else it lives in the .blend alone. Returns the folder
	it came from, or None when the .blend is where it belongs."""
	if not bpy.data.filepath:
		return None
	here = os.path.dirname(os.path.abspath(bpy.data.filepath))
	file, blend, saved = (session.get(k) or "" for k in ("file", "blend", "saved_in"))
	homes = [os.path.dirname(os.path.abspath(p)) for p in (file, blend, saved) if p]
	if any(_same_folder(h, here) for h in homes):
		return None
	out = session.get("out_dir") or ""
	if file or blend or saved:
		was = homes[0]
	elif out and not _same_folder(out, here) and os.path.exists(os.path.join(out, os.path.basename(bpy.data.filepath))):
		was = out           # a session without any of those notes: the .blend of this name it was copied from is there
	else:
		return None
	old_folders = homes or [was]
	if out and any(_same_folder(out, h) for h in old_folders):
		session["out_dir"] = here
	if file:
		near = os.path.join(here, os.path.basename(file))
		if os.path.exists(near) and not _other_session(near, session):
			session["file"] = near
		else:
			session.pop("file")
	if blend:
		session["blend"] = bpy.data.filepath
	session["saved_in"] = bpy.data.filepath
	return was


def load(path=None, rehome=False):
	"""The session in a session.json, or with no path the one stored in the open .blend (None if there is
	none). An older format is brought forward (session_format.migrate) and old names are converted; what
	that did is left in load_notes. Raises SessionError when the session is broken or from a newer Face-Off.
	rehome: the caller is going to work in the open .blend, so a session that came with a copy of it moves to
	the folder it is in now (see _rehome). Without it the stored session is returned as it is."""
	load_notes.clear()
	if path:
		s, notes = F.load_file(path)
		s["file"] = path
	else:
		t = bpy.data.texts.get(TEXT) or bpy.data.texts.get(OLD_TEXT)
		if not (t and t.as_string().strip()):
			adopt_old_names()
			return None
		s, notes = F.load_text(t.as_string(), where="the session stored in this .blend file")
		was = _rehome(s) if rehome else None
		if was:
			notes = [*notes, MOVED_NOTE.format(was=was)]
	load_notes.extend(notes)
	for n in notes:
		log("older session:", n)
	adopt_old_names(s)
	return s


# ---------------------------------------------------------------- mesh access
REST_ROTATION = "faceoff_rest_rot"       # files from before the turn pivot: the head's rotation before an animation turned it
TURN_CONSTRAINT = "FaceOff Head Turn"    # anim_apply.TURN: the Child Of that hangs the head and its parts on the turn pivot


def rest_rotation(ob):
	"""The rotation (XYZ Euler) the object had before an animation turned it (anim_apply.py and live.py write it
	when they first key or drive the head's rotation), or None when nothing ever turned it."""
	r = ob.get(REST_ROTATION)
	return None if r is None else [float(a) for a in r]


def world_matrix(ob):
	"""The object's world matrix AT REST, as a numpy array. An animation turns the head through its turn pivot
	(anim_apply.ensure_turn; in older files by keying the head's own rotation): neither is in this matrix.
	Blender only refreshes matrix_world when the scene is evaluated, so straight after an undo, or after a script
	moved the object, it can still hold the place before: an object with no parent and no constraint is therefore
	read from its own location, rotation and scale, which are never behind.
	A head that an animation turns (a loaded take with head rotation, the webcam, a video) is read with the
	rotation it had before: the fit, the control layout and the texture belong to the head at rest, whatever
	frame the animation is on. Without this the layout was built on a turned head after a reopen ("size 236 is
	different from 240"), and a fit made on a turned frame was another fit."""
	if ob.parent is None and not any(not c.mute and c.name != TURN_CONSTRAINT for c in ob.constraints):
		# (the constraint that hangs the head on its turn pivot does not count: an unturned pivot leaves the head
		# exactly where its own location, rotation and scale put it, and that is the head at rest)
		rest = rest_rotation(ob)
		if rest is not None and ob.rotation_mode == "XYZ" and tuple(ob.rotation_euler) != tuple(rest):
			from mathutils import Euler
			return np.array(Matrix.LocRotScale(ob.location, Euler(rest, "XYZ"), ob.scale))
		return np.array(ob.matrix_basis)
	return np.array(ob.matrix_world)


def adopt_rest_rotation(session):
	"""A part of the head (eyes, brows) that an older Face-Off turned with the head without noting its rotation
	at rest takes the head's: they were given the head's own rotation curves."""
	head = bpy.data.objects.get(session["head"])
	if head is None or REST_ROTATION not in head:
		return
	for name in session.get("followers") or []:
		fo = bpy.data.objects.get(name)
		if fo is not None and REST_ROTATION not in fo:
			fo[REST_ROTATION] = list(head[REST_ROTATION])


class rest_pose:
	"""with rest_pose(session): the head and its parts stand as they do at rest (the rotation they had before any
	animation, every ARKit expression key at 0, no action playing), for a render that must show the head itself: the
	render that finds the face on the head, the check pictures. Everything is put back afterwards."""

	def __init__(self, session):
		self.session, self.saved = session, []

	def __enter__(self):
		# Only what an animation has really changed is touched. A head with no animation is left exactly as it is:
		# rewriting driven values or animation data that holds only drivers (the eyes' shapes copy the head's)
		# while a window is drawing crashed Blender in its driver evaluation.
		adopt_rest_rotation(self.session)
		from . import anim_apply           # the turn pivot is unhooked for the while: the head stands upright
		from .metrics import ARKIT_52      # the expression shapes; a character's own other keys are its shape
		head = bpy.data.objects.get(self.session["head"])
		self.turn, self.changed = None, False
		if head is not None and anim_apply.turn_object(head) is not None:
			self.turn = anim_apply.turn_paused(head)
			self.turn.__enter__()
		for name in [self.session["head"]] + list(self.session.get("followers") or []):
			ob = bpy.data.objects.get(name)
			if ob is None or ob.type != "MESH":
				continue
			keys = ob.data.shape_keys
			entry = {"ob": ob, "rot": None, "values": {}, "anim": []}
			driven = set()
			for owner in (ob, keys):
				ad = owner.animation_data if owner is not None else None
				if ad is None:
					continue
				if owner is keys:
					driven = {d.data_path for d in ad.drivers}
				if ad.action is not None:
					entry["anim"].append((ad, ad.action, getattr(ad, "action_slot", None)))
					ad.action = None
			rest = rest_rotation(ob)
			if rest is not None and ob.rotation_mode == "XYZ" and tuple(ob.rotation_euler) != tuple(rest):
				entry["rot"] = tuple(ob.rotation_euler)
				ob.rotation_euler = rest
			for kb in (keys.key_blocks[1:] if keys else ()):
				if kb.name in ARKIT_52 and kb.value != 0.0 and f'key_blocks["{kb.name}"].value' not in driven:
					entry["values"][kb.name] = kb.value
					kb.value = 0.0
			if entry["anim"] or entry["values"] or entry["rot"] is not None:
				self.saved.append(entry)
		self.changed = bool(self.saved)
		if self.changed:
			bpy.context.view_layer.update()
		return self

	def __exit__(self, *a):
		for e in self.saved:
			ob = e["ob"]
			for name, value in e["values"].items():
				ob.data.shape_keys.key_blocks[name].value = value
			if e["rot"] is not None:
				ob.rotation_euler = e["rot"]
			for ad, action, slot in e["anim"]:
				ad.action = action
				if slot is not None:
					try:
						ad.action_slot = slot
					except (AttributeError, TypeError, RuntimeError):
						pass
		if self.turn is not None:
			self.turn.__exit__(None, None, None)
		if self.changed:
			bpy.context.view_layer.update()
		return False


def home_offset(ob):
	"""How far a head (or one of its parts) has been set aside from where it was made: a second head stands beside
	the first (heads.add_head). The fit does not know about that: it works on the head at home, where its middle
	is at x = 0, which the control layout, the symmetry and everything else that mirrors rely on. Zeros for a head
	that was never moved, so nothing changes for it."""
	off = ob.get("faceoff_offset")
	if off is not None:
		return np.array([float(c) for c in off])
	return np.zeros(3)


def adopt_offset(session):
	"""A default head that an older Face-Off set beside another carries no note of it: its place is its offset
	(a default head is made at the origin), and its parts (eyes, brows, eyeballs) share it. Noted once, here."""
	head = bpy.data.objects.get(session["head"])
	if head is None or "faceoff_offset" in head or head.parent is not None 			or not (head.get("faceoff_default_head") or head.get("facefit_default_head")) 			or abs((head.get("faceoff_scale") or 1.0) - 1.0) > 1e-12:
		return
	off = [float(c) for c in head.location]
	if not any(abs(c) > 1e-9 for c in off):
		return
	for ob in [head] + [bpy.data.objects.get(n) for n in session.get("followers") or []]:
		if ob is not None and "faceoff_offset" not in ob:
			ob["faceoff_offset"] = off


def canon_world(ob):
	"""The object's world matrix as it would be at head scale 1 (P1-03) and with the head at home (home_offset):
	everything the solver knows is in that frame; the head's size and place are applied on top, to the objects and
	the cameras only (camera_world, to_world, to_canon)."""
	M = world_matrix(ob)
	off = home_offset(ob)
	if off.any():
		M = M.copy()
		M[:3, 3] -= off
	k = ob.get("faceoff_scale")
	if k and abs(k - 1.0) > 1e-12:
		return HM.scale_matrix(1.0 / k, ob["faceoff_pivot"]) @ M
	return M


def placement(session):
	"""(scale, pivot, offset) that take the solver's frame to the scene for this session's head."""
	ob = bpy.data.objects.get(session["head"])
	k = float(session.get("scale", 1.0))
	pivot = np.array(session.get("scale_pivot") or (0.0, 0.0, 0.0), float)
	return k, pivot, (np.zeros(3) if ob is None else home_offset(ob))


def to_world(session, points):
	"""Points of the solver's frame (n, 3) or (3,) as they are in the scene."""
	k, pivot, off = placement(session)
	P = np.asarray(points, float)
	if abs(k - 1.0) > 1e-12:
		P = pivot + k * (P - pivot)
	return P + off if off.any() else P


def to_canon(session, points):
	"""Scene points in the solver's frame (the opposite of to_world)."""
	k, pivot, off = placement(session)
	P = np.asarray(points, float)
	if off.any():
		P = P - off
	if abs(k - 1.0) > 1e-12:
		P = pivot + (P - pivot) / k
	return P


def rest_coords(ob):
	"""World-space rest positions (the Basis key when the mesh has shape keys)."""
	me = ob.data
	n = len(me.vertices)
	co = np.empty(n * 3)
	if me.shape_keys:
		me.shape_keys.reference_key.data.foreach_get("co", co)
	else:
		me.vertices.foreach_get("co", co)
	co = co.reshape(n, 3)
	M = canon_world(ob)
	return co @ M[:3, :3].T + M[:3, 3]


def key_coords(ob, name):
	kb = ob.data.shape_keys.key_blocks.get(name) if ob.data.shape_keys else None
	if kb is None:
		return None
	n = len(ob.data.vertices)
	co = np.empty(n * 3)
	kb.data.foreach_get("co", co)
	M = canon_world(ob)
	return co.reshape(n, 3) @ M[:3, :3].T + M[:3, 3]


def rest_normals(ob):
	me = ob.data
	n = len(me.vertices)
	no = np.empty(n * 3)
	me.vertices.foreach_get("normal", no)
	M = canon_world(ob)[:3, :3]
	no = no.reshape(n, 3) @ np.linalg.inv(M)
	return no / np.maximum(np.linalg.norm(no, axis=1)[:, None], 1e-12)


def write_key(ob, world_coords):
	"""Write world-space positions into the object's Face-Off shape key (made if missing) and switch it on."""
	me = ob.data
	if not me.shape_keys:
		ob.shape_key_add(name="Basis", from_mix=False)
	_adopt_old_key(ob)
	kb = me.shape_keys.key_blocks.get(KEY) or ob.shape_key_add(name=KEY, from_mix=False)
	Mi = np.linalg.inv(canon_world(ob))
	local = world_coords @ Mi[:3, :3].T + Mi[:3, 3]
	kb.data.foreach_set("co", local.ravel())
	kb.value = 1.0
	me.update()


HEAD_GONE = ("The head mesh {name!r} is no longer in the file. Undo (Ctrl+Z) brings it back; otherwise press Repair in "
             "the Heads list, or choose a head again in step 1.")


def find_head(session):
	"""The session's head object, or None when it was deleted. A head that was renamed is found again (by its head id,
	or as the panel's head mesh with the same number of vertices and the fitted shape) and the session takes the new
	name; it used to end every button with a Python error."""
	ob = bpy.data.objects.get(session["head"])
	if ob is not None:
		return ob
	hid = session.get("id")
	found = next((o for o in bpy.data.objects if o.type == "MESH" and o.get("faceoff_head_id") == hid
	              and o.get("faceoff_role") == "head"), None)
	if found is None:
		pick = getattr(bpy.context.scene, "faceoff_head", None) if bpy.context.scene else None
		bind = session.get("bind") or {}
		if (pick is not None and pick.name in bpy.data.objects and pick.get("faceoff_head_id") in (None, hid)
				and len(pick.data.vertices) == bind.get("verts") and pick.data.shape_keys
				and pick.data.shape_keys.key_blocks.get(KEY) is not None):
			found = pick
	if found is not None:
		log(f"the head was renamed from {session['head']!r} to {found.name!r}")
		session["head"] = found.name
	return found


def head_object(session):
	ob = find_head(session)
	if ob is None:
		raise RuntimeError(HEAD_GONE.format(name=session["head"]))
	return ob


MESH_CHANGED = ("The head mesh has changed since the photos were added: it has {now} vertices and the pins were made on "
                "{was}. Undo the change to the mesh, or choose the head again in step 1 and add the photos again.")


def check_mesh(session):
	"""Refuse in plain words when the head's mesh is no longer the one the face points and pins were made on."""
	bind = session.get("bind")
	if bind and bind.get("verts"):
		n = len(head_object(session).data.vertices)
		if n != bind["verts"]:
			raise RuntimeError(MESH_CHANGED.format(now=n, was=bind["verts"]))


def current_coords(session):
	"""Head vertices with the fitted shape applied (no expression)."""
	ob = head_object(session)
	X0 = FX.rest(session, rest_coords(ob))         # P2-00: on the starting shape, when there is one
	b = basis(session)
	U = fitted_offsets(session, b)
	if U is None:
		return X0
	X = X0.copy()
	X[b.region] += b.displace(U, b.region)
	return X


NO_SESSION = "There is nothing to work on yet: choose a head (step 1) and add photos (step 2) first."
LAYOUT_CHANGED = ("This head's fitted shape was made with a control layout that is no longer used (it belonged to a "
                  "head standing beside another). The shape and the cameras were dropped; the pins are kept. "
                  "Press Fit again.")


def need(session):
	"""Refuse in plain words when there is no session yet (no head, or a head with no photos)."""
	if not session:
		raise RuntimeError(NO_SESSION)
	return session


def fitted_offsets(session, b=None):
	"""The fitted control offsets U as an array, or None when there is no shape. Offsets that do not belong to
	this head's control layout (another number of control points) cannot be used: they are dropped with the
	cameras, the session is marked for a new fit and LAYOUT_CHANGED is left in load_notes for the panel."""
	if session.get("U") is None:
		return None
	b = b if b is not None else basis(session)
	if b is None:
		return None
	if len(session["U"]) != b.m:
		log(f"the stored shape has {len(session['U'])} control points, the head's layout {b.m}: shape and cameras dropped")
		session["U"] = None
		session["hand_edits"] = {}
		for v in session["views"]:
			v["cam"] = None
			v["expr"] = {}
			v.pop("neck", None)
			v["rms_px"] = v["max_px"] = None
		session["needs_refit"] = True
		if LAYOUT_CHANGED not in load_notes:
			load_notes.append(LAYOUT_CHANGED)
		return None
	return np.array(session["U"])


# ---------------------------------------------------------------- temporary render scene
class _TempScene:
	"""A throwaway scene that borrows the character's objects, with its own camera, light and grey world."""

	def __init__(self, objects, res):
		self._home_frame = None                 # (scene name, frame, subframe) of the file's scene before frame_set() moved it
		self.scene = bpy.data.scenes.new("FaceOff_tmp")
		for ob in objects:
			self.scene.collection.objects.link(ob)
		sc = self.scene
		for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
			try:
				sc.render.engine = eng
				break
			except TypeError:
				pass
		sc.render.resolution_x, sc.render.resolution_y = res
		sc.render.resolution_percentage = 100
		sc.render.image_settings.file_format = "PNG"
		sc.view_settings.view_transform = "Standard"
		self.world = bpy.data.worlds.new("FaceOff_tmp")
		self.world.use_nodes = True
		bg = next(n for n in self.world.node_tree.nodes if n.type == "BACKGROUND")
		bg.inputs[0].default_value = (0.5, 0.5, 0.5, 1)
		bg.inputs[1].default_value = 1.0
		sc.world = self.world
		self.light = bpy.data.lights.new("FaceOff_tmp", "SUN")
		self.light.energy = 2.5
		self.light_ob = bpy.data.objects.new("FaceOff_tmp_light", self.light)
		self.light_ob.rotation_euler = (np.radians(60), 0, np.radians(-20))
		sc.collection.objects.link(self.light_ob)
		self.cam = bpy.data.cameras.new("FaceOff_tmp")
		self.cam_ob = bpy.data.objects.new("FaceOff_tmp_cam", self.cam)
		sc.collection.objects.link(self.cam_ob)
		sc.camera = self.cam_ob

	def frame_set(self, frame, subframe=0.0):
		"""Go to a frame of the animation, so that the next render shows the borrowed objects as it poses them.
		The frame is set on the file's own scene: that is the only scene whose animation Blender writes into the
		objects themselves. `self.scene.frame_set()` alone changes nothing (this scene is shown in no window, so its
		evaluation stays in its own copies, and a render reads the objects, not the animation). This scene's frame
		number is kept in step. close() puts the file's scene back on the frame it was on."""
		home = self._home_scene()
		if self._home_frame is None:
			self._home_frame = (home.name, home.frame_current, home.frame_subframe)
		self.scene.frame_current = int(frame)
		home.frame_set(int(frame), subframe=float(subframe))

	def _home_scene(self):
		sc = bpy.context.scene
		if sc is None or sc == self.scene:
			sc = next(s for s in bpy.data.scenes if s != self.scene)
		return sc

	def render(self, path):
		self.scene.render.filepath = path
		bpy.ops.render.render(write_still=True, scene=self.scene.name)

	def close(self):
		if self._home_frame is not None:
			home = bpy.data.scenes.get(self._home_frame[0])
			if home is not None:
				home.frame_set(self._home_frame[1], subframe=self._home_frame[2])
			self._home_frame = None
		bpy.data.scenes.remove(self.scene)
		bpy.data.objects.remove(self.light_ob)
		bpy.data.lights.remove(self.light)
		bpy.data.objects.remove(self.cam_ob)
		bpy.data.cameras.remove(self.cam)
		bpy.data.worlds.remove(self.world)


def detect_command(session, images, updir, out):
	"""The command that finds the faces in these pictures (detect.py in the system Python) and writes `out`."""
	py = env_setting("PYTHON", "python")
	return [py, "-I", os.path.join(HERE, "detect.py"), out, mediapipe_model(session), updir, *images]


def photos_command(session, images, updir, out):
	"""detect_command for photos that are being added: it also counts the faces in each (the answer itself is the
	same single face as ever), so a photo of two people can be pointed out."""
	cmd = detect_command(session, images, updir, out)
	cmd[3:3] = ["--count-faces", str(COUNT_FACES)]
	return cmd


COUNT_FACES = 4


def _detect(session, images, updir, count=False):
	out = os.path.join(tempfile.gettempdir(), f"faceoff_detect_{os.getpid()}.json")
	cmd = (photos_command if count else detect_command)(session, images, updir, out)
	r = subprocess.run(cmd, capture_output=True, text=True)
	if r.returncode != 0:
		raise RuntimeError("face detection failed (needs the system Python with mediapipe): " + r.stderr[-600:])
	res = _read_json(out)
	_remove_temp(out)
	return res


def _remove_temp(path):
	"""Remove a temporary file of Face-Off's own once it has been read (they used to pile up in the temp folder)."""
	try:
		os.remove(path)
	except OSError:
		pass


# ---------------------------------------------------------------- binding
def bind(session):
	"""Find the mesh vertex under each MediaPipe face point: render the head from the front, run MediaPipe on
	the render and cast each point back onto the mesh. Done once per head (again if the mesh changes)."""
	prep = bind_prepare(session)
	found = _detect(session, bind_pictures(prep), tempfile.gettempdir())
	return bind_finish(session, prep, found[0], found[1:])


def bind_pictures(prep):
	"""The renders of a bind_prepare() that the face finder looks at: the front one, then the turned ones (fit_bind)."""
	return [prep["png"]] + [t["png"] for t in prep.get("turns") or []]


def bind_prepare(session, turns=True):
	"""The first half of bind(), on the main thread: the head's vertex positions and renders of it (about a second).
	Returns what bind_finish() needs. turns=False: the front render only."""
	with _bind_pose(session) as ob:
		prep = _bind_prepare(session, ob)
		if turns:            # the head as a camera sees it, straight on and to each side (fit_bind.py)
			prep["turns"] = fit_bind.turn_renders(session, ob, prep)
		return prep


def bind_prepare_turn(session, prep, k):
	"""One of bind_prepare's turned renders by itself (number k of fit_bind.ALL_TURNS), added to prep: the job that adds
	photos renders them one step at a time, so Blender stays alive in between."""
	with _bind_pose(session) as ob:
		prep.setdefault("turns", []).extend(fit_bind.turn_renders(session, ob, prep, only=k))


@contextmanager
def _bind_pose(session):
	"""The head at rest and at scale 1 while it is bound."""
	ob = head_object(session)
	# A head that starts at another size (the preferences' head scale) is bound at scale 1 and set back: it used to be
	# refused ("set the scale back to 1"), so with that preference set no photo could ever be added.
	k = float(ob.get("faceoff_scale") or 1.0)
	outdated = session.get("blendshapes_outdated")
	if abs(k - 1.0) > 1e-9:
		HM.set_scale(session, 1.0)
		bpy.context.view_layer.update()
	try:
		with rest_pose(session):        # an animation may have the head turned or pulling a face: bind the head at rest
			yield ob
	finally:
		if abs(k - 1.0) > 1e-9:
			HM.set_scale(session, k)
			if outdated is None:        # the size went back to what it was: no shape is out of date for that
				session.pop("blendshapes_outdated", None)


def _bind_prepare(session, ob):
	with HM.modifiers_off(ob):      # parts and resolution are modifiers; bind to the mesh itself
		dg = bpy.context.evaluated_depsgraph_get()
		ev = ob.evaluated_get(dg)
		me = ev.to_mesh()
		n = len(me.vertices)
		co = np.empty(n * 3)
		me.vertices.foreach_get("co", co)
		polys = [p.vertices[:] for p in me.polygons]
		ev.to_mesh_clear()
	M = canon_world(ob)
	co = co.reshape(n, 3) @ M[:3, :3].T + M[:3, 3]
	if n != len(ob.data.vertices):
		raise RuntimeError("the head has a modifier that changes its vertex count; switch it off first")
	top = co[:, 2].max()
	mid_x = float(np.median(co[co[:, 2] > top - 0.2, 0]))
	scale, cz = 0.36, top - 0.125
	parts = [ob] + [bpy.data.objects[f] for f in session["followers"] if "hair" not in f.lower() and f in bpy.data.objects
	                and EY.in_bind_render(bpy.data.objects[f])]
	tmp = _TempScene(parts, (1024, 1024))
	png = os.path.join(tempfile.gettempdir(), f"faceoff_bind_{os.getpid()}.png")
	try:
		tmp.cam.type = "ORTHO"
		tmp.cam.ortho_scale = scale
		off = home_offset(ob)          # the render looks at the head where it stands; the rays below are cast at home
		tmp.cam_ob.location = (mid_x + off[0], co[:, 1].min() - 3.0 + off[1], cz + off[2])
		tmp.cam_ob.rotation_euler = (np.radians(90), 0, 0)
		tmp.render(png)
	finally:
		tmp.close()
	return {"png": png, "co": co, "polys": polys, "n": n, "top": top, "mid_x": mid_x, "scale": scale, "cz": cz}


def bind_finish(session, prep, det, turned=()):
	"""The second half of bind(): `det` is detect.py's answer for the front render, `turned` its answers for the turned
	ones. Casts each face point onto the mesh."""
	co, polys, n, top = prep["co"], prep["polys"], prep["n"], prep["top"]
	mid_x, scale, cz = prep["mid_x"], prep["scale"], prep["cz"]
	if not det["found"]:
		raise RuntimeError("MediaPipe found no face on the front render of the head; is it facing -Y with a skin material?")
	bvh = BVHTree.FromPolygons([Vector(c) for c in co], polys)
	ids = []
	for i, (px, py, _) in enumerate(det["px"]):
		if i >= 468:
			ids.append(-1)
			continue
		x = mid_x + (px / 1024 - 0.5) * scale
		z = cz - (py / 1024 - 0.5) * scale
		hit = bvh.ray_cast(Vector((x, co[:, 1].min() - 1.0, z)), Vector((0, 1, 0)))
		if hit[0] is None or hit[1].y > -0.05:      # nothing there, or the inside of a hole
			ids.append(EY.bind_at_lid(session, co, x, z))      # a lid point that fell just inside a lid opening (P9-01)
			continue
		poly = polys[hit[2]]
		ids.append(int(min(poly, key=lambda v: (Vector(co[v]) - hit[0]).length)))
	ids = np.array(ids)
	_remove_temp(prep["png"])
	chin_z = float(co[ids[152], 2]) if ids[152] >= 0 else float(top - 0.24)
	session["bind"] = {"lm_vert": ids.tolist(), "chin_z": chin_z, "top_z": float(top), "bound": int((ids >= 0).sum()),
	                   "verts": n}
	seen = fit_bind.turn_bind(session, prep, turned)
	_cache.clear()
	log(f"bound {session['bind']['bound']} of 468 face points to the mesh; chin at z {chin_z:.3f}"
	    + (f"; looked at from {seen} turns" if seen else ""))
	return session["bind"]


def basis(session):
	"""The bendable-head description for this session's mesh (cached)."""
	if not session.get("bind"):
		return None
	ob = head_object(session)
	visible_only = bool(session["settings"].get("controls_visible_only"))
	X0 = rest_coords(ob)
	# everything the layout is made from: the mesh, the settings and the rest positions themselves (so a head that
	# is somewhere else, another size or another shape than when the layout was made gets a new one)
	key = (ob.name, len(ob.data.vertices), session["settings"]["n_controls"], session["bind"]["chin_z"], visible_only,
	       round(float(X0.sum()), 7), round(float(np.abs(X0).sum()), 7))
	if _cache.get("key") != key:
		chin = session["bind"]["chin_z"]
		lo = chin - 0.07
		region = np.where(X0[:, 2] > lo)[0]
		fade = np.clip((X0[:, 2] - lo) / 0.05, 0, 1)
		fade = fade * fade * (3 - 2 * fade)
		P = X0[region]
		back = P[:, 1] > np.median(P[:, 1])
		host = None
		if visible_only:
			# control points only where the head can be seen from outside: a control inside the mouth or a
			# nostril is held by no pin and folds the face around it (P0-08). No vertex is removed.
			host = visible_host(ob, X0, region)
		_cache["key"] = key
		_cache["basis"] = S.Basis(X0, region, n_controls=session["settings"]["n_controls"],
		                          sparse_scale=np.where(back, 2.2, 1.0), fade=fade, host=host)
		_cache["lo"] = lo
		_cache["hidden"] = 0 if host is None else int((~host).sum())
	return _cache["basis"]


def visible_host(ob, X0, region):
	"""For each region vertex, whether a control point may sit on it: False for vertices hidden inside the
	head (mouth and nose cavities, deep ear folds). Only the head mesh itself blocks the view: counting the
	eyeballs as well changed no fit when it was measured (1 December 2026). Kept per mesh, because the test
	takes about a second on a full body."""
	key = (ob.name, len(ob.data.vertices), len(ob.data.polygons), len(region), float(X0[region].sum()))
	if _cache.get("host_key") != key:
		hidden = V.hidden_vertices(X0, [p.vertices[:] for p in ob.data.polygons], region)
		_cache["host_key"] = key
		_cache["host"] = ~np.isin(region, hidden)
		log(f"{len(hidden)} of the head's {len(region)} vertices are hidden inside it; no control point sits on them")
	return _cache["host"]


def _fade_for(points):
	lo = _cache["lo"]
	f = np.clip((points[:, 2] - lo) / 0.05, 0, 1)
	return f * f * (3 - 2 * f)


# ---------------------------------------------------------------- photos
def focal_units(f35, size):
	"""35 mm-equivalent focal length -> Face-Off focal (units of picture width)."""
	w, h = size
	return f35 / 36.0 * max(w, h) / w


def _new_paths(session, paths):
	"""The photos in `paths` that the session does not have yet, as absolute paths."""
	have = {os.path.normcase(os.path.abspath(v.get("source") or v["path"])) for v in session["views"]}
	out = []
	for p in paths:
		key = os.path.normcase(os.path.abspath(p))
		if key not in have:          # also the same file twice in one call: it used to be added twice
			have.add(key)
			out.append(os.path.abspath(p))
	return out


def _upright_dir(session):
	return os.path.join(session.get("out_dir") or tempfile.gettempdir(), "upright")


def add_photos(session, paths):
	"""Add photos as views, with automatic pins where MediaPipe finds the face. Returns the new view names."""
	if not session.get("bind"):
		bind(session)
	check_mesh(session)
	paths = _new_paths(session, paths)
	if not paths:
		return []
	return add_detected(session, _detect(session, paths, _upright_dir(session), count=True))


def auto_pins(lm_vert, uv, px=None, width=None):
	"""A photo's automatic pins from the face finder's points. With px (detect.py's "px": x, y in pixels and
	MediaPipe's depth times the width) each pin also carries "z", that depth in image units (P2-06 reads it)."""
	pins = []
	for i, p in enumerate(uv[:468]):
		if lm_vert[i] >= 0:
			pin = {"v": lm_vert[i], "uv": p, "kind": "auto", "lm": i}
			if px is not None and width and i < len(px) and len(px[i]) > 2:
				pin["z"] = round(float(px[i][2]) / float(width), 6)
			pins.append(pin)
	return pins


def add_detected(session, detections):
	"""The second half of add_photos(): turn detect.py's answers into views with their automatic pins."""
	names = []
	lm_vert = session["bind"]["lm_vert"]
	for det in detections:
		base = os.path.splitext(os.path.basename(det["source"]))[0]
		name, k = base, 2
		while any(v["name"] == name for v in session["views"]):
			name, k = f"{base}_{k}", k + 1
		if "size" not in det:
			log(f"{name}: {det.get('error', 'cannot open')}; skipped")
			continue
		f35 = det.get("focal_35mm")
		view = {"name": name, "source": det["source"], "path": det["path"], "size": det["size"], "enabled": True,
		        "focal_35mm": f35 or session["settings"]["default_focal_35mm"], "auto_focal": not f35 and prefs.estimates_focal(),
		        "found": det["found"], "yaw": det.get("yaw"), "blendshapes": det.get("blendshapes") or {},
		        "use_expression": False, "pins": [], "cam": None, "expr": {}, "rms_px": None, "max_px": None,
		        **F.new_view_fields()}             # P2-00: outline, cam_source and the other Phase 2 fields
		view["f"] = focal_units(view["focal_35mm"], view["size"])
		if (det.get("n_faces") or 0) > 1:
			view["faces"] = int(det["n_faces"])
			log(f"{name}: {view['faces']} faces in the photo; one was used. Align this photo lets the user choose")
		if det["found"]:
			view["iris"] = [list(uv) for uv in det["uv"][468:478]]      # the ten iris points (P9-03 reads the eye colour there)
			view["pins"] += auto_pins(lm_vert, det["uv"], det.get("px"), det["size"][0])
			bs = view["blendshapes"]
			strong = max([s for k_, s in bs.items() if k_.startswith(("mouthSmile", "jawOpen", "mouthFunnel", "mouthPucker"))] or [0])
			view["use_expression"] = strong > 0.3
			log(f"{name}: {det['size'][0]}x{det['size'][1]}, face {det.get('face_px')} px, turn {det.get('yaw')} deg, "
			    f"{len(view['pins'])} automatic pins" + (", expression detected" if view["use_expression"] else ""))
		else:
			log(f"{name}: no face found automatically; add at least 6 pins by hand")
		session["views"].append(view)
		names.append(name)
	return names


# ---------------------------------------------------------------- jobs (P0-05)
def restore_session(session, backup_text):
	"""Put a session back, in place, as it was when `backup_text` (session_format.dumps) was taken."""
	if session is None:
		return
	session.clear()
	session.update(json.loads(backup_text))


def _read_json(path):
	with open(path, encoding="utf-8") as f:
		return json.load(f)


def add_photos_job(session, paths):
	"""Adding photos as a job that does not block Blender (jobs.py): render the head and find the face on it when
	the head has not been bound yet, find the faces in the photos (a process whose progress is shown), then put the
	photos in. Nothing outside the session changes, and the session only at the very end, so cancelling restores it.
	Returns None when every photo is already in the session. The caller adds the last step (fitting). The names of
	the new photos are in job.data["names"]."""
	check_mesh(session)
	paths = _new_paths(session, paths)
	if not paths:
		return None
	backup = F.dumps(session)
	tmp = tempfile.gettempdir()
	pid = os.getpid()
	bind_png = os.path.join(tmp, f"faceoff_bind_{pid}.png")
	bind_json = os.path.join(tmp, f"faceoff_bind_{pid}.json")
	photos_json = os.path.join(tmp, f"faceoff_detect_{pid}.json")
	steps = []
	if not session.get("bind"):
		def render(job):
			job.data["bind"] = bind_prepare(session, turns=False)

		def bound(job, step):
			found = _read_json(bind_json)
			bind_finish(session, job.data["bind"], found[0], found[1:])
			_remove_temp(bind_json)
			# the control layout (which vertices can be seen, the weights) is made here, in a step of its own
			# time, and kept: the fit at the end, which cannot be split up, then finds it ready
			basis(session)
		steps += [J.Immediate("Rendering the head", render, weight=0.2)]
		steps += [J.Immediate("Rendering the head from the sides", lambda job, k=k: bind_prepare_turn(session, job.data["bind"], k),
		                      weight=0.1) for k in range(len(fit_bind.ALL_TURNS))]
		steps += [
			J.ProcessStep("Finding the face on the head", lambda job: detect_command(session, bind_pictures(job.data["bind"]), tmp, bind_json),
			              weight=1.0, on_done=bound, what="face detection (needs the system Python with mediapipe)")]

	def detected(job, step):
		job.data["detections"] = _read_json(photos_json)
		_remove_temp(photos_json)
	n = len(paths)

	def outlines(job):
		# P2-02: the photos without a face are cut out here, in a step of its own: inside the fit, which cannot be
		# split up, it held Blender for a second more
		mod = dict(FX.modules()).get("fit_noface")
		if mod is not None:
			mod.prepare(session, job.data.get("names"))
	steps += [
		J.ProcessStep(f"Finding faces: photo 1 of {n}", photos_command(session, paths, _upright_dir(session), photos_json),
		              weight=1.0 * n, on_done=detected, what="face detection (needs the system Python with mediapipe)"),
		J.Immediate("Adding the photos", lambda job: job.data.__setitem__("names", add_detected(session, job.data["detections"])),
		            weight=0.2),
		J.Immediate("Finding the outline of photos without a face", outlines, weight=0.2)]
	warm_solver()                          # the fit at the end finds the solver running (it starts while the faces are found)

	def restore():
		restore_session(session, backup)
		for f in (bind_png, bind_json, photos_json, *fit_bind.turn_files()):
			_remove_temp(f)
	return J.Job("add photos", steps, restore=restore)


def get_view(session, name):
	for v in session["views"]:
		if v["name"] == name:
			return v
	raise KeyError(f"no photo named {name}; have {[v['name'] for v in session['views']]}")


# ---------------------------------------------------------------- solving
def _run_solver(b, views, U, **kw):
	"""Solve in the system Python (Blender's numpy is far too slow at this; see solver.py). The fit goes to
	the solver server that solver_client.py keeps running (no start-up, no files: a tenth of a second for a
	re-fit). If that server cannot be started, has died or fails, this one fit runs through a one-off
	process instead and the next fit starts a fresh server. FACEOFF_SERVER=0 always uses the one-off process."""
	if env_setting("INPROCESS"):
		return S.solve(b, views, U=U, **kw)
	py = env_setting("PYTHON", "python")
	threads = prefs.solver_threads()
	if env_setting("SERVER", "1") != "0":
		try:
			out = C.solve(b, views, U, python=py, threads=threads, **kw)
			if not prefs.keeps_solver():           # Preferences: do not keep the helper running between fits
				C.stop()
			return out
		except C.WorkerError as e:
			log(f"the kept-alive solver could not do this fit ({e}); using a one-off solver process instead")
	return _run_solver_once(b, views, U, py, threads, **kw)


def stop_solver():
	"""End the kept-alive solver process (Face-Off turned off, the add-on disabled, Blender quitting). The
	next fit starts it again."""
	C.stop()


def warm_solver():
	"""Start the kept-alive solver now without waiting for it (solver_client.warm): a job that ends in a fit
	calls this when it begins, so the solver's start-up is not paid inside the fit's own step."""
	if env_setting("INPROCESS") or env_setting("SERVER", "1") == "0" or not prefs.keeps_solver():
		return False
	try:
		return C.warm(python=env_setting("PYTHON", "python"), threads=prefs.solver_threads())
	except Exception as e:                 # noqa: BLE001 - only a head start; the fit starts the solver itself if need be
		log("the solver was not started ahead of the fit:", e)
		return False


atexit.register(stop_solver)


def _run_solver_once(b, views, U, py, threads, **kw):
	"""One fit in a system Python started for it and ended after it, through two files."""
	base = os.path.join(tempfile.gettempdir(), f"faceoff_solve_{os.getpid()}")
	S.pack_job(base + "_in.npz", b, views, U, **kw)
	# four maths threads: the default thread count made each step 6 to 25 times slower on the owner's machine
	env = dict(os.environ, OPENBLAS_NUM_THREADS=threads)
	r = subprocess.run([py, "-I", os.path.join(HERE, "solver.py"), "--job", base + "_in.npz", base + "_out.npz"],
	                   capture_output=True, text=True, env=env)
	if r.returncode != 0:
		raise RuntimeError("the solver failed (needs the system Python with numpy): " + r.stderr[-800:])
	res = S.unpack_result(base + "_out.npz", views)
	_remove_temp(base + "_in.npz")
	_remove_temp(base + "_out.npz")
	return res


def _expression_keys(ob):
	if not ob.data.shape_keys:
		return []
	return [kb.name for kb in ob.data.shape_keys.key_blocks if kb.name.startswith(EXPRESSION_PREFIXES)]


def _build_views(session, X0, normals, cull, fresh_cameras=False, fresh_amounts=False):
	"""The photos as the solver takes them. fresh_cameras: every camera is placed anew from the pins (not from where
	it was) and an estimated focal length starts again from the photo's own; fresh_amounts: a photo's expression
	amounts start from what the face finder saw and its neck turn from nothing, not from the last fit. A full fit
	asks for both, so that its answer depends on the pins and the settings and not on the fits before it."""
	st = session["settings"]
	ob = head_object(session)
	expr_names = _expression_keys(ob)      # which of them a photo's fit uses: model_settings.view_channels
	expr_delta = None
	out = []
	for v in session["views"]:
		if not in_fit(v):                  # switched off, or too few pins to hold a camera
			continue
		pins = v["pins"]
		vert = np.array([p["v"] for p in pins], int)
		uv = np.array([p["uv"] for p in pins], float).reshape(-1, 2)
		manual = np.array([p["kind"] == "manual" for p in pins], bool)
		turned = abs(v.get("yaw") or 0) > 12
		w = np.empty(len(pins))
		for i, p in enumerate(pins):
			if p["kind"] == "manual":
				w[i] = st["manual_weight"]
			else:
				w[i] = st["auto_weight"] * ((0.05 if turned else 0.5) if p.get("lm") in OVAL else 1.0)
				if abs(v.get("yaw") or 0) > st.get("turned_from", 30):
					w[i] *= st.get("turned_auto_weight", 1.0)
		w = w * GEN.pin_scale(v, pins, OVAL)          # P6-02: a generated (painted) view counts for less
		# a hand-placed pin overrules the automatic points around it
		if manual.any() and (~manual).any():
			d = np.linalg.norm(X0[vert[~manual]][:, None, :] - X0[vert[manual]][None, :, :], axis=2).min(1)
			w[~manual] *= np.where(d < 0.02, 0.05, 1.0)
		keep = np.ones(len(pins), bool)
		if cull and v.get("cam"):
			R, t = np.array(v["cam"]["R"]), np.array(v["cam"]["t"])
			c = -R.T @ t
			to_cam = c - X0[vert]
			to_cam /= np.linalg.norm(to_cam, axis=1)[:, None]
			facing = (normals[vert] * to_cam).sum(1)
			keep = manual | (facing > 0.15)
		keep &= HM.pin_ok(session, vert)      # pins on a switched-off part are kept but not used
		vert, uv, w = vert[keep], uv[keep], w[keep]
		if len(vert) < 4 and not outline_placed(v):      # P2-00: a photo placed from its outline needs no pins
			continue
		eb, e0 = None, None
		if v.get("use_expression") and expr_names:
			if expr_delta is None:
				expr_delta = np.stack([key_coords(ob, k) - X0 for k in expr_names])
			eb = expr_delta[:, vert, :]
			src = (v.get("blendshapes") or {}) if fresh_amounts else (v.get("expr") or v.get("blendshapes") or {})
			e0 = np.array([float(np.clip(src.get(k, 0.0), 0, 1)) for k in expr_names])
		eb, e0, channels = M.view_channels(session, {k: x for k, x in v.items() if k != "neck"} if fresh_amounts else v,
		                                   X0, vert, expr_names, eb, e0)                # model settings (P1-11)
		cam = v.get("cam")
		f = v["f"]
		if not (~manual).any():
			# pinned by hand only (no face was found): the solver starts from where the photo's camera is, or
			# from where the user saw the head while pinning; its own first guess is not safe with a few pins
			cam = cam or v.get("cam_start")
		elif fresh_cameras:
			cam = None
		if fresh_cameras and v.get("auto_focal", False):
			f = focal_units(v["focal_35mm"], v["size"])
		sv = S.View(v["name"], vert, uv, w, f=f, lock_focal=not v.get("auto_focal", False),
		            R=None if not cam else cam["R"], t=None if not cam else cam["t"], expr_basis=eb, expr=e0)
		sv.channels = channels
		sv.f0 = focal_units(v["focal_35mm"], v["size"])
		out.append((v, sv))
	return out, expr_names


def solve(session, pose_only=False, iters=30, quick=False, later=None):
	"""Fit the cameras and (unless pose_only) the head shape to every enabled photo's pins, then apply.
	quick=True is for interactive use after a pin edit: it starts from the current result and runs fewer steps.

	A full fit (neither quick nor pose_only: Fit again, Start over, the photo switches, Remove all pins, the
	first fit) starts from the untouched head and from cameras placed anew, every time. The solver stops when a
	step no longer pays, which is short of the very bottom, so a fit that carried on from the last result moved
	the head a little further on every press (0.2 to 1.2 mm), and the shape depended on what had been tried
	before (pins added and removed again, expressions allowed and disallowed). Starting afresh, the same pins and
	settings give the same head, to the last digit. A quick re-fit still carries on from where it is: it must
	answer in a fraction of a second, and the next full fit puts the head where a fresh fit puts it."""
	need(session)
	adopt_rest_rotation(session)
	adopt_offset(session)
	if not session.get("bind"):
		bind(session)
	check_mesh(session)
	ob = head_object(session)
	b = basis(session)
	X0 = rest_coords(ob)
	normals = rest_normals(ob)
	st = session["settings"]
	fresh = not quick and not pose_only
	U = fitted_offsets(session, b)
	if U is None or fresh:
		U = np.zeros((b.m, 3))
	if _slide_started(session):                # photos not in the fit yet follow their first hand pins
		place_cameras(session)
	if quick:
		# a photo pinned by hand only: place its camera first, with the shape as it is, so that a camera a few
		# pins cannot hold yet does not bend the head instead (a full fit does this for every photo below)
		pairs, _ = _build_views(session, X0, normals, cull=False)
		hand = [(v, sv) for v, sv in pairs if hand_only(v)]
		if hand:
			_place_hand_cameras(session, b, hand, U,
			                    FX.before(session, hand, b, X0, normals, quick=True, pose_only=True, stage="hand"))
	if not quick:
		# cameras first, with the shape as it is (the untouched head, in a full fit)
		pairs, _ = _build_views(session, X0, normals, cull=False, fresh_cameras=fresh, fresh_amounts=fresh)
		if not pairs:
			session["report"] = {"ok": False, "why": "no enabled photo has 4 or more pins"}
			return session["report"]
		extra = FX.before(session, pairs, b, X0, normals, quick=False, pose_only=True, stage="cameras")   # P2-00
		_, rep = _run_solver(b, [sv for _, sv in pairs], U, shape=False, iters=20,
		                     **{**M.channel_kw([sv for _, sv in pairs]), **extra})
		if not rep["ok"]:
			session["report"] = rep
			return rep
		for v, sv in pairs:
			if v["name"] not in rep["views"]:          # P2-00: the solver left it out (no pins and no outline yet)
				continue
			v["cam"] = {"R": sv.R.tolist(), "t": sv.t.tolist()}
			v["f"] = sv.f
			v.pop("cam_start", None)
	pairs, expr_names = _build_views(session, X0, normals, cull=True, fresh_amounts=fresh)
	if not pairs:
		session["report"] = {"ok": False, "why": "no enabled photo has 4 or more pins"}
		return session["report"]
	# P2-00: the Better fit features add to the solver's views and options here; with none, nothing is added
	extra = FX.before(session, pairs, b, X0, normals, quick=quick, pose_only=pose_only, stage="shape")
	U, rep = _run_solver(b, [sv for _, sv in pairs], U, shape=not pose_only, iters=6 if quick else iters,
	                     **{**M.solver_kw(session, [sv for _, sv in pairs]), **extra})
	if not rep["ok"]:
		session["report"] = rep
		return rep
	pairs = [(v, sv) for v, sv in pairs if v["name"] in rep["views"]]      # P2-00: all of them, unless the solver left one out
	for v, sv in pairs:
		v["cam"] = {"R": sv.R.tolist(), "t": sv.t.tolist()}
		v["f"] = sv.f
		v.pop("cam_start", None)               # fitted now: the starting camera has done its work
		v["focal_35mm_fitted"] = round(sv.f * 36.0 * v["size"][0] / max(v["size"]), 1)
		M.store_channels(v, sv)                # the photo's expression amounts and neck turn
		r = rep["views"][v["name"]]
		v["rms_px"] = round(r["rms"] * v["size"][0], 2) if r["pins"] else None      # P2: no pins (outline only): no miss
		v["max_px"] = round(r["max"] * v["size"][0], 2) if r["pins"] else None
		v["pins_used"] = r["pins"]
	session["U"] = U.tolist()
	GEN.consistency(session)          # P6-02: a generated view that disagrees with the photos is weighted down
	rep["views_px"] = {v["name"]: {"rms_px": v["rms_px"], "max_px": v["max_px"], "pins_used": v["pins_used"],
	                               "manual_pins": sum(1 for p in v["pins"] if p["kind"] == "manual"),
	                               "focal_35mm": v.get("focal_35mm_fitted")} for v, _ in pairs}
	if later is None:
		FX.after(session, rep, pairs, quick=quick, pose_only=pose_only)       # P2-00: outline miss, confidence, hints
	else:
		# a job that must not hold Blender for long (P0-05) places the photos without a face in a step of its own:
		# `later` gets the function that does it
		FX.after(session, rep, pairs, quick=quick, pose_only=pose_only, skip=FX.LATER)

		def rest_of_after(placed_rep=dict(rep)):
			FX.after(session, placed_rep, pairs, quick=quick, pose_only=pose_only, only=FX.LATER)
			place_cameras(session)
		later.append(rest_of_after)
	session["report"] = rep
	if not pose_only and not quick:
		session["needs_refit"] = False
	_slide_started(session)                    # the shape has moved a little: the pins of a photo not yet fitted stay under it
	apply(session)
	return rep


def _place_hand_cameras(session, b, hand, U, extra=None):
	"""Place the cameras of photos pinned by hand only, with the shape as it is. A photo that has no fitted camera
	yet is tried from several starts (where the user saw the head while pinning, that turned a quarter of a
	right angle either way, and the solver's own guess) and the start that meets the pins best is kept: six pins
	on the back of a head leave the solver more than one place to settle, and the nearest is not always the
	right one. extra: what the Better fit features add to these solver runs (fit_extras.before, stage "hand")."""
	extra = extra or {}
	c = rest_coords(head_object(session))[b.region].mean(0)
	for v, sv in hand:
		starts = [(sv.R, sv.t)]
		if not v.get("cam"):
			if sv.R is not None:
				R, t = np.array(sv.R), np.array(sv.t)
				for deg in (22.5, -22.5, 45.0, -45.0):
					a = np.radians(deg)
					Rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
					starts.append((R @ Rz, t + R @ (c - Rz @ c)))
			starts.append((None, None))
		f0, best = sv.f, None
		for R, t in starts:
			sv.R, sv.t, sv.f = (None if R is None else np.array(R)), (None if t is None else np.array(t)), f0
			try:
				_, rep = _run_solver(b, [sv], U, shape=False, iters=20, **{**M.channel_kw([sv]), **extra})
			except RuntimeError:
				continue
			if rep.get("ok") and (best is None or rep["views"][v["name"]]["rms"] < best[0]):
				best = (rep["views"][v["name"]]["rms"], np.array(sv.R), np.array(sv.t), sv.f)
			if best is not None and best[0] * v["size"][0] < 1.0:
				break                          # within a pixel: this is the place
		if best is not None:
			v["cam"] = {"R": best[1].tolist(), "t": best[2].tolist()}
			v["f"] = best[3]
			v.pop("cam_start", None)


def reset_shape(session):
	"""Forget the fitted shape and the cameras (pins are kept). Starting over also moves a session that still
	had the older control layout to the current one: control points only on the visible surface."""
	need(session)
	session["U"] = None
	session["settings"]["controls_visible_only"] = True
	for v in session["views"]:
		if v.get("cam") and all(p["kind"] == "manual" for p in v["pins"]):
			v["cam_start"] = v["cam"]          # a photo pinned by hand starts again from where it was
		v["cam"] = None
		v["expr"] = {}
	session["confidence"] = None           # P2-00: results of the fit that is forgotten (format 10)
	session["hints"] = []
	FX.reset(session)
	M.on_reset(session)
	apply(session)


# ---------------------------------------------------------------- applying
def displace_points(session, P, start=None):
	"""Rest points (n, 3) of the solver's frame moved by the fit's own deformation, as a follower is. `start` is
	where they stand before the offsets (P itself unless a starting shape moved them)."""
	Q = np.array(P if start is None else start, float)
	b = basis(session)
	U = fitted_offsets(session, b)
	if U is None or b is None:
		return Q
	return Q + b.weights_for_points(P, _fade_for(P)) @ U


def apply(session):
	"""Write the fitted shape to the Face-Off shape keys and place one camera per photo."""
	adopt_rest_rotation(session)
	adopt_offset(session)
	from . import rig                      # P8 face bones
	rig.before_apply(session)
	ob = head_object(session)
	b = basis(session)
	X0 = rest_coords(ob)
	U = fitted_offsets(session, b)
	X = FX.rest(session, X0).copy()        # P2-00: the starting shape, when there is one (else X0)
	if U is not None and b is not None:
		X[b.region] += b.displace(U, b.region)
	write_key(ob, X)
	for name in session["followers"]:
		fo = bpy.data.objects.get(name)
		if fo is None or fo.type != "MESH" or EY.owns(fo):      # Face-Off's own eye objects are seated, not bent (P9-01)
			continue
		if fo.get("faceoff_hair"):         # P7 hair: refitted below by hair_fit.after_apply
			continue
		P = FX.rest(session, rest_coords(fo), fo)
		if U is None or b is None:
			write_key(fo, P)
			continue
		if "eye" in name.lower():
			# eyeballs stay round: each side moves as one piece
			Q = P.copy()
			for side in (P[:, 0] < 0, P[:, 0] >= 0):
				if side.any():
					c = P[side].mean(0, keepdims=True)
					Q[side] += b.weights_for_points(c, _fade_for(c)) @ U
			write_key(fo, Q)
		else:
			write_key(fo, P + b.weights_for_points(P, _fade_for(P)) @ U)
	EY.after_apply(session, X)
	place_cameras(session)
	M.apply_expression_view(session)
	HM.after_apply(session)                # the low head (a mesh of its own) follows the fit
	if session.get("hair"):                # P7 hair: every hair object of the session follows the fit through its binding
		try:
			from . import hair_fit
		except ImportError as e:
			log(f"hair is not refitted: {e}")
		else:
			hair_fit.after_apply(session)
	rig.after_apply(session)               # P8: bones follow the fitted head


def camera_matrix(R, t):
	"""Solver camera (x right, y down, z forward; Xc = R X + t) -> Blender camera world matrix."""
	R, t = np.array(R), np.array(t)
	Sg = np.diag([1.0, -1.0, -1.0])
	M = np.eye(4)
	M[:3, :3] = R.T @ Sg
	M[:3, 3] = -R.T @ t
	return Matrix(M.tolist())


def camera_world(session, R, t):
	"""A photo's camera as Blender's world matrix in the scene: the solver's camera, then the head's size (P1-03:
	the cameras sit k times as far from the neck base) and the head's place beside the others."""
	M = camera_matrix(R, t)
	k, pivot, off = placement(session)
	if abs(k - 1.0) > 1e-12:
		P = Vector(pivot)
		M.translation = P + k * (M.translation - P)
	if off.any():
		M.translation = M.translation + Vector(off)
	return M


def place_cameras(session, scene=None):
	scene = scene or bpy.context.scene
	adopt_old_names()
	col = bpy.data.collections.get(COLLECTION)
	if col is None:
		col = bpy.data.collections.new(COLLECTION)
		scene.collection.children.link(col)
	for v in session["views"]:
		name = "FF_" + v["name"]
		cam_ob = bpy.data.objects.get(name)
		if cam_ob is None:
			cam_ob = bpy.data.objects.new(name, bpy.data.cameras.new(name))
			col.objects.link(cam_ob)
		cam = cam_ob.data
		cam.sensor_fit = "HORIZONTAL"
		cam.sensor_width = 36.0
		cam.lens = v["f"] * 36.0
		k = float(session.get("scale", 1.0))     # head scale (P1-03): the cameras sit k times as far from the neck base
		cam.clip_start, cam.clip_end = 0.02 * k, 50.0 * k
		c = view_cam(v)              # the fitted camera, or the one a photo with no face starts from
		if c:
			cam_ob.matrix_world = camera_world(session, c["R"], c["t"])
		img = bpy.data.images.get("FF_" + v["name"])
		if img is None and os.path.exists(v["path"]):
			img = bpy.data.images.load(v["path"])
			img.name = "FF_" + v["name"]
		if img is not None:
			cam.show_background_images = True
			bg = cam.background_images[0] if cam.background_images else cam.background_images.new()
			bg.image = img
			bg.frame_method = "STRETCH"
			bg.display_depth = "FRONT"
			if "ff_alpha_set" not in cam:
				bg.alpha = 0.5
				cam["ff_alpha_set"] = 1


def activate_view(session, name, scene=None):
	"""Make this photo's camera the scene camera and match the render size to the photo."""
	scene = scene or bpy.context.scene
	v = get_view(session, name)
	cam_ob = bpy.data.objects.get("FF_" + name)
	if cam_ob is None:
		place_cameras(session, scene)
		cam_ob = bpy.data.objects["FF_" + name]
	scene.camera = cam_ob
	scene.render.resolution_x, scene.render.resolution_y = v["size"]
	scene.render.resolution_percentage = 100
	return cam_ob


# ---------------------------------------------------------------- a camera to start from (hand pins on a photo with no face)
MIN_PINS = 4                 # a photo with automatic pins joins the fit from this many (the solver's own least)
HAND_MIN_PINS = 6            # a photo pinned by hand only joins from six: fewer do not hold a camera still
START_FILL = 0.62            # a starting camera shows the head this tall, as a share of the picture's height
BACK_VIEW = 180.0            # a photo in which no face was found is most often the back of the head


def view_cam(view):
	"""The camera to look and pin through: the fitted one, or else the one the photo starts from ("cam_start").
	Only "cam" counts as fitted: the texture, the miss figures and the lists of fitted photos never read the other."""
	return view.get("cam") or view.get("cam_start")


def start_camera(session, view, yaw=None):
	"""Give a photo with no fitted camera one to start from, so the head can be seen over it and pins can be placed
	by hand (the back of the head, where no face is found; any photo after Reset view). The camera looks at the
	head from `yaw` degrees round the vertical axis (0 the front, 90 the head's own right side,
	180 the back), far enough for the head to fill most of the picture. With yaw None a starting camera that is
	already there is kept; a new one looks from the front when a face had been found, else from behind.
	Returns the camera; a photo that has a fitted camera keeps it."""
	if view.get("cam"):
		return view["cam"]
	if yaw is None:
		if view.get("cam_start"):
			return view["cam_start"]
		yaw = 0.0 if view.get("found") else BACK_VIEW
	X = current_coords(session)
	bind = session.get("bind") or {}
	top = float(X[:, 2].max())
	chin = float(bind.get("chin_z", top - 0.24))
	head = X[X[:, 2] >= chin]
	c = (head.min(0) + head.max(0)) / 2.0
	w, h = view["size"]
	dist = view["f"] * (top - chin) / (START_FILL * h / w)
	a = np.radians(yaw)
	back = np.array([-np.sin(a), -np.cos(a), 0.0])        # from the head towards the camera
	p = c + dist * back
	forward = -back
	right = np.cross(forward, [0.0, 0.0, 1.0])
	R = np.stack([right, [0.0, 0.0, -1.0], forward])
	view["cam_start"] = {"R": R.tolist(), "t": (-R @ p).tolist()}
	return view["cam_start"]


def direction_hint(session, name, way):
	"""Say from where a photo was taken: way is "front", "left", "back" or "right" (or degrees round the head,
	as start_camera counts them). The hint is stored in the photo ("yaw_hint") and offered to the Better fit
	features (P2-02 places the camera from the photo's outline near that direction). When none of them takes
	it and the photo has no fitted camera, its starting camera is turned to look from there, so the head can be
	seen over the photo and pinned by hand."""
	view = get_view(session, name)
	yaw = FX.DIRECTIONS[way] if isinstance(way, str) else float(way)
	if FX.hint(session, view, yaw):
		return True
	if not view.get("cam"):
		view.pop("cam_start", None)
		start_camera(session, view, yaw=yaw)
	return False


def hand_only(view):
	"""A photo with pins and none of them automatic (no face was found on it: the back of the head)."""
	return bool(view["pins"]) and all(p["kind"] == "manual" for p in view["pins"])


def outline_placed(view):
	"""A photo whose camera was placed from its outline or from a direction hint (P2-02; "cam_source"): the fit
	uses it without any pin."""
	return view.get("cam_source") in ("outline", "hint") and bool(view.get("cam"))


def in_fit(view):
	"""Whether the fit uses this photo: switched on, and with enough pins to hold a camera. A photo pinned by
	hand only needs six until it has been fitted once (after that it stays in down to the solver's four)."""
	if view["enabled"] and outline_placed(view):
		return True
	if not view["enabled"] or len(view["pins"]) < MIN_PINS:
		return False
	return bool(view.get("cam")) or not hand_only(view) or len(view["pins"]) >= HAND_MIN_PINS


def _slide_started(session):
	"""Every photo that is not in the fit yet and has a starting camera follows its hand pins (_slide_start)."""
	started = [v for v in session["views"] if v["enabled"] and not v.get("cam") and v.get("cam_start") and not in_fit(v)]
	if not started:
		return False
	X = current_coords(session)
	return any([_slide_start(session, v, X) for v in started])


def _slide_start(session, view, X):
	"""A photo that is not in the fit yet (fewer than MIN_PINS pins) follows its hand pins with its starting
	camera: one pin slides the head under it, two or three also turn it in the picture and bring it nearer or
	further. X: the head's vertices as they are now."""
	cam = view.get("cam_start")
	pins = [p for p in view["pins"] if p["kind"] == "manual"]
	if view.get("cam") or not cam or not pins:
		return False
	R, t, f = np.array(cam["R"]), np.array(cam["t"]), view["f"]
	P = X[[p["v"] for p in pins]]
	target = np.array([p["uv"] for p in pins], float)
	Xc = P @ R.T + t
	if len(pins) >= 2:
		now = f * Xc[:, :2] / Xc[:, 2:3]
		a, b = now - now.mean(0), target - target.mean(0)
		den = float((a * a).sum())
		if den > 1e-12 and float((b * b).sum()) > 1e-12:
			scale = float(np.sqrt((b * b).sum() / den))
			ang = float(np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum()))
			Q = np.array([[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]])
			R, t = Q @ R, Q @ t
			Xc = P @ R.T + t
			t = t + np.array([0.0, 0.0, float(Xc[:, 2].mean()) * (1.0 / float(np.clip(scale, 0.2, 5.0)) - 1.0)])
			Xc = P @ R.T + t
	z = float(Xc[:, 2].mean())
	if z > 1e-6:
		d = (target - f * Xc[:, :2] / Xc[:, 2:3]).mean(0)
		t = t + np.array([d[0] * z / f, d[1] * z / f, 0.0])
	view["cam_start"] = {"R": R.tolist(), "t": t.tolist()}
	return True


def no_camera_note(view):
	"""What to tell the user about a photo that has no fitted camera, in true words."""
	name = view["name"]
	if in_fit(view):
		return f"{name} is not fitted yet. Press Fit again."
	if view.get("found"):
		return (f"{name} has no pins, so it is left out of the fit. Press Align this photo to find the face again, "
		        f"or place at least {HAND_MIN_PINS} pins by hand (Edit pins on this photo).")
	return (f"No face was found on {name} automatically (the back of the head?). It is shown from a starting "
	        f"camera: place at least {HAND_MIN_PINS} pins by hand (Edit pins on this photo) and it joins the fit.")


def row_note(view):
	"""The few words beside a photo in the list: its miss, or why it is not fitted, and whether it holds several
	faces of which one was taken without asking."""
	if view.get("cam"):
		text = f"{view.get('rms_px') or 0:.0f} px"
	elif in_fit(view):
		text = "not fitted"
	elif view.get("found"):
		text = "no pins"
	else:
		text = "no face"
	n = several_faces(view)
	return FX.row_note(view, text + (f", {n} faces" if n else ""))       # P2-00: "6 px, outline 4 px"


def faces_note(session, names=None):
	"""What to add to the status when photos hold more than one face: the fit took one without asking."""
	many = [v for v in session["views"] if (names is None or v["name"] in names) and several_faces(v)]
	if not many:
		return ""
	parts = ", ".join(f"{v['name']} ({several_faces(v)} faces)" for v in many)
	return (f" | More than one face in: {parts}. One was used without asking: press Align this photo to choose "
	        "the right one.")


def several_faces(view):
	"""How many faces the photo holds when it holds more than one and nobody has chosen between them yet
	(Align this photo lets the user choose); else 0."""
	n = int(view.get("faces") or 0)
	return n if n > 1 and view.get("face_index") is None else 0


# ---------------------------------------------------------------- pins by picture position
def uv_from_px(view, px, py):
	w, h = view["size"]
	return [(px - w / 2) / w, (py - h / 2) / w]


def px_from_uv(view, uv):
	w, h = view["size"]
	return [uv[0] * w + w / 2, uv[1] * w + h / 2]


def vertex_at(session, view, px, py):
	"""The head vertex drawn at this pixel of the photo (through the photo's camera, or the camera it starts
	from when it is not fitted yet), or None."""
	cam = view_cam(view)
	if not cam:
		return None
	X = current_coords(session)
	ob = head_object(session)
	polys = [p.vertices[:] for p in ob.data.polygons]
	bvh = BVHTree.FromPolygons([Vector(c) for c in X], polys)
	R, t = np.array(cam["R"]), np.array(cam["t"])
	u, v_ = uv_from_px(view, px, py)
	origin = -R.T @ t
	direction = R.T @ np.array([u / view["f"], v_ / view["f"], 1.0])
	hit = bvh.ray_cast(Vector(origin), Vector(direction / np.linalg.norm(direction)))
	if hit[0] is None:
		return None
	poly = polys[hit[2]]
	return int(min(poly, key=lambda i: (Vector(X[i]) - hit[0]).length))


def add_pin(session, view_name, at_px, to_px=None, vertex=None):
	"""Add a hand pin: the mesh point now drawn at at_px (x, y in photo pixels) should be at to_px.
	With vertex given, at_px is ignored. Returns the pin or None when at_px misses the head. A photo with no
	fitted camera is pinned through a starting camera (start_camera), which it is given here if it has none."""
	view = get_view(session, view_name)
	if vertex is None and not view_cam(view):
		start_camera(session, view)
	v = vertex if vertex is not None else vertex_at(session, view, *at_px)
	if v is None:
		return None
	target = to_px if to_px is not None else at_px
	pin = {"v": int(v), "uv": uv_from_px(view, *target), "kind": "manual", "lm": None}
	view["pins"].append(pin)
	return pin


def remove_manual_pins(session, view_name=None):
	for v in session["views"]:
		if view_name in (None, v["name"]):
			v["pins"] = [p for p in v["pins"] if p["kind"] != "manual"]


# ---------------------------------------------------------------- checks for the command line and for the overlay
def projected(session, view, with_expression=True):
	"""Every head vertex in this photo: (n, 2) pixels and a facing-the-camera flag."""
	ob = head_object(session)
	X = current_coords(session)
	if with_expression and view.get("expr"):
		X0 = rest_coords(ob)
		for k, e in view["expr"].items():
			kc = key_coords(ob, k)
			if kc is not None:
				X = X + e * (kc - X0)
	if with_expression and view.get("neck"):
		X = X + M.neck_offsets(session, view, rest_coords(ob))
	cam = view_cam(view)
	R, t = np.array(cam["R"]), np.array(cam["t"])
	uv, z = S.project(X, R, t, view["f"])
	w, h = view["size"]
	px = np.stack([uv[:, 0] * w + w / 2, uv[:, 1] * w + h / 2], 1)
	c = -R.T @ t
	to_cam = c - X
	to_cam /= np.linalg.norm(to_cam, axis=1)[:, None]
	facing = (rest_normals(ob) * to_cam).sum(1) > 0.0
	return px, facing


def overlay_data(session, view_name):
	"""What to draw over a photo to check the fit: the mesh edges facing the camera, and every pin with
	where its vertex is now."""
	view = get_view(session, view_name)
	if not view_cam(view):
		return FX.overlay(session, view, {"name": view_name, "path": view["path"], "size": view["size"], "lines": [],
		                                  "pins": []})
	ob = head_object(session)
	b = basis(session)
	px, facing = projected(session, view)
	in_region = np.zeros(len(px), bool)
	in_region[b.region] = True
	ok = facing & in_region
	edges = np.empty(len(ob.data.edges) * 2, int)
	ob.data.edges.foreach_get("vertices", edges)
	edges = edges.reshape(-1, 2)
	edges = edges[ok[edges[:, 0]] & ok[edges[:, 1]]]
	lines = np.concatenate([px[edges[:, 0]], px[edges[:, 1]]], 1).round(1).tolist()
	pins = [{"kind": p["kind"], "target": [round(c, 1) for c in px_from_uv(view, p["uv"])],
	         "now": px[p["v"]].round(1).tolist(), "v": p["v"], "lm": p.get("lm")} for p in view["pins"]]
	# P2-00: the Better fit features add the photo's outline, the pulls and the hints (fit_extras.overlay)
	return FX.overlay(session, view, {"name": view_name, "path": view["path"], "size": view["size"], "lines": lines,
	                                  "pins": pins})


def render_matches(session, out_dir, max_side=768):
	"""Render the character through every photo's camera (neutral face), for side-by-side checks."""
	with rest_pose(session):        # the photos show the head at rest, not as an animation has it on this frame
		return _render_matches(session, out_dir, max_side)


def _render_matches(session, out_dir, max_side):
	ob = head_object(session)
	parts = [ob] + [bpy.data.objects[f] for f in session["followers"] if f in bpy.data.objects]
	done = {}
	for v in session["views"]:
		if not v.get("cam"):
			continue
		w, h = v["size"]
		s = max_side / max(w, h)
		tmp = _TempScene(parts, (max(8, int(w * s)), max(8, int(h * s))))
		try:
			tmp.cam.sensor_fit = "HORIZONTAL"
			tmp.cam.sensor_width = 36.0
			tmp.cam.lens = v["f"] * 36.0
			tmp.cam.clip_start = 0.02 * float(session.get("scale", 1.0))
			tmp.cam_ob.matrix_world = camera_world(session, v["cam"]["R"], v["cam"]["t"])
			path = os.path.join(out_dir, f"match_{v['name']}.png")
			tmp.render(path)
			done[v["name"]] = path
		finally:
			tmp.close()
	return done


# ---------------------------------------------------------------- texture from the photos
NO_TEXTURE_PHOTO = ("No photo can be used for the texture yet: it needs a photo that is switched on, has a fitted "
                    "camera and is not switched out of the texture.")


def in_texture(view):
	"""Whether this photo is a source for the texture: every photo is, also one with an expression (it is baked
	through its fitted expression, or with expressions not allowed through the shape that took the expression up),
	until the user switches it out in the photo list."""
	return bool(view.get("use_in_texture", True))


PICTURE_GONE = ("The picture file of photo {name} is not there any more: {path}. Put it back, or choose it again with "
                "Change file (the Photo section's menu).")


def check_pictures(views):
	"""Refuse in plain words when a photo's file was moved or deleted (the helpers answered with a Python error)."""
	for v in views:
		if not os.path.exists(v["path"]):
			raise RuntimeError(PICTURE_GONE.format(name=v["name"], path=v["path"]))


def texture_views(session, names=None):
	"""The photos a bake would use now: switched on, with a fitted camera, and either named or not switched out of
	the texture."""
	# P2-02: a photo whose camera was placed from its outline is used only through a skin mask (fit_noface.skin_mask: no hair),
	# or when it is named: baked whole, its picture of hair made the test head's tone 4.9 dE off the photos (limit 2.5)
	return [v for v in session["views"] if v.get("cam") and v["enabled"]
	        and ((v["name"] in names) if names else (in_texture(v) and (v.get("cam_source") not in ("outline", "hint") or bool(v.get("mask_override")))))]


def _base_image(ob, slot):
	"""(material, its texture node, the picture that node shows now). After a bake that is the baked picture; a
	bake itself starts from _original_image, so that baking twice gives the same picture."""
	mat = ob.material_slots[slot].material if ob.material_slots else None
	if mat is None or not mat.use_nodes:
		return mat, None, None
	nodes = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
	for n in nodes:
		if any(l.to_socket.name == "Base Color" for o in n.outputs for l in o.links):
			return mat, n, n.image
	return (mat, nodes[0], nodes[0].image) if nodes else (mat, None, None)


def is_material_copy(mat):
	"""Whether `mat` is a copy Face-Off made to show a texture on (its name ends _FaceOff, or _FaceOff.001)."""
	return mat is not None and COPY_SUFFIX.search(mat.name) is not None


def copied_from(mat):
	"""The original material of such a copy, or None when `mat` is none or the original is gone."""
	return bpy.data.materials.get(COPY_SUFFIX.sub("", mat.name)) if is_material_copy(mat) else None


def set_picture(img, path):
	"""Point an image at another file and read it. A packed image (Pack Resources, or a file saved with auto pack)
	would go on showing what was packed, so the packed copy goes first."""
	if img.packed_file:
		img.unpack(method="REMOVE")
	img.filepath = path
	img.reload()


def _original_image(mat, node):
	"""The picture of the head's ORIGINAL material, when `mat` is the copy Face-Off made to show a texture on.
	A second bake must start from the head's own texture, not from the first bake: the
	first one's photos, shadows and hair would otherwise be kept as "the old texture's detail". None when `mat`
	is not such a copy or the original is gone."""
	if node is None:
		return None
	orig = copied_from(mat)
	if orig is None or not orig.use_nodes:
		return None
	n = orig.node_tree.nodes.get(node.name)
	if n is not None and n.type == "TEX_IMAGE" and n.image:
		return n.image
	return _base_image_of(orig)


def _base_image_of(mat):
	nodes = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
	for n in nodes:
		if any(l.to_socket.name == "Base Color" for o in n.outputs for l in o.links):
			return n.image
	return nodes[0].image if nodes else None


def bake_texture(session, out_png=None, size=None, views=None, angle_power=3.0, min_facing=0.12, feather=10,
                 equalise=True, match_base=True, assign=True, quality=None, uv_layout=None):
	"""Make the head's texture from the photos, through the fitted cameras (bake.py does the pixels).
	Uses every enabled photo that has a camera and is not an expression photo, unless views names them.
	The existing texture is kept wherever no photo sees the skin, tinted to match. The result is a NEW
	file; with assign=True a COPY of the head's material is made to show it (the original material stays)."""
	prep = bake_prepare(session, out_png, size, views, angle_power, min_facing, feather, equalise, match_base,
	                    quality=quality, uv_layout=uv_layout)
	r = subprocess.run(bake_command(prep), capture_output=True, text=True)
	if r.returncode != 0:
		raise RuntimeError("the texture bake failed: " + r.stderr[-800:])
	return bake_finish(session, prep, json.loads(r.stdout.strip().splitlines()[-1]), assign)


def bake_command(prep):
	return [env_setting("PYTHON", "python"), "-I", os.path.join(HERE, "bake.py"), prep["job"], prep["out_png"]]


def texture_job(session, **kw):
	"""Making the texture as a job that does not block Blender: gather the photos' cameras and the mesh (a moment,
	on the main thread), run the bake in the system Python while its progress is shown, then put the picture on the
	head's material. Nothing changes before the last step, so cancelling leaves the session and the scene as they
	were. job.data["report"] holds the bake's report."""
	need(session)
	if not session.get("bind") or not texture_views(session, kw.get("views")):
		raise RuntimeError(NO_TEXTURE_PHOTO)
	check_pictures(texture_views(session, kw.get("views")))
	backup = F.dumps(session)

	def prepare(job):
		job.data["prep"] = bake_prepare(session, **kw)

	def baked(job, step):
		last = [ln for ln in step.lines if ln.startswith("{")]
		if not last:
			raise RuntimeError("the texture bake gave no report")
		job.data["bake_report"] = json.loads(last[-1])

	def read_lids(job):
		job.data["rim"] = bake_rim.load(session, job.data["prep"]["out_png"], job.data["prep"].get("uv_map"))

	def clean_lids(job):
		return bake_rim.clean_steps(job.data.get("rim"))       # on a thread: Blender goes on answering

	def save_lids(job):
		bake_rim.save(job.data.pop("rim", None))

	def apply_it(job):
		job.data["report"] = bake_finish(session, job.data["prep"], job.data["bake_report"], kw.get("assign", True),
		                                 rim=False)
		clean_job_file(job)
	return J.Job("make texture", [
		J.Immediate("Gathering the photos", prepare, weight=0.15),
		J.ProcessStep("Making the texture", lambda job: bake_command(job.data["prep"]), weight=3.0, on_done=baked,
		              what="the texture bake"),
		J.Immediate("Looking at the texture beside the lids", read_lids, weight=0.05),       # in three steps: each
		J.InPieces("Cleaning the texture beside the lids", clean_lids, weight=0.05),         # holds Blender a moment
		J.Immediate("Saving the texture", save_lids, weight=0.05),
		J.Immediate("Putting the texture on the head", apply_it, weight=0.1, cancellable=False)],
		restore=lambda: (restore_session(session, backup), clean_job_file(None)), data={})


def clean_job_file(job):
	"""Remove the bake's temporary input files (the job and a copy of a packed skin picture), if there are any."""
	for name in (f"faceoff_bake_{os.getpid()}.npz", f"faceoff_base_{os.getpid()}.png"):
		_remove_temp(os.path.join(tempfile.gettempdir(), name))


def bake_prepare(session, out_png=None, size=None, views=None, angle_power=3.0, min_facing=0.12, feather=10,
                 equalise=True, match_base=True, assign=True, quality=None, uv_layout=None, keep_older=False):
	"""The first half of bake_texture(), on the main thread: read the mesh, the cameras and the existing texture and
	write the job file for bake.py. Returns what bake_command() and bake_finish() need.
	quality: see texture_quality.py; None takes the session's texture settings (texture_settings.py), and a session
	without any is baked the classic way. uv_layout: "own" or a layout of uvlayouts.py; None takes the settings'.
	With no out_png the file is named by texture_settings.texture_file: one name per UV layout, and with
	keep_older (the panel's buttons) a new numbered file each time, so no earlier texture is written over."""
	kw_size = size is not None
	need(session)
	check_mesh(session)
	adopt_rest_rotation(session)
	ob = head_object(session)
	b = basis(session)
	if b is None:
		raise RuntimeError(NO_TEXTURE_PHOTO)
	me = ob.data
	uv_map = UVL.ensure_layout(ob, uv_layout or (session.get("texture_settings") or {}).get("uv_layout"),
	                           (session.get("bind") or {}).get("chin_z"))       # P3-06: None = the mesh's own UVs
	me.calc_loop_triangles()
	nt = len(me.loop_triangles)
	tv = np.empty(nt * 3, np.int64)
	tl = np.empty(nt * 3, np.int64)
	tm = np.empty(nt, np.int64)
	me.loop_triangles.foreach_get("vertices", tv)
	me.loop_triangles.foreach_get("loops", tl)
	me.loop_triangles.foreach_get("material_index", tm)
	tv, tl = tv.reshape(nt, 3), tl.reshape(nt, 3)
	uvl = me.uv_layers.active
	if uvl is None:
		raise RuntimeError("the head has no UV map")
	uv = np.empty(len(me.loops) * 2)
	uvl.data.foreach_get("uv", uv)
	uv = uv.reshape(-1, 2)
	uv_own = uv
	if uv_map:
		uv = np.empty(len(me.loops) * 2)
		me.uv_layers[uv_map].data.foreach_get("uv", uv)
		uv = uv.reshape(-1, 2)
	in_region = np.zeros(len(me.vertices), bool)
	in_region[b.region] = True
	near = in_region[tv].any(1)
	solid = (b.fade[tv] > 0.5).all(1)
	slot = int(np.bincount(tm[solid]).argmax()) if solid.any() else 0
	keep = np.where(near)[0]
	bake_tri = np.where(solid[keep] & (tm[keep] == slot))[0]
	stray = np.zeros(0, np.int64)         # outer faces of another, picture-less material (a nape, for example): painted like skin
	if len(set(tm.tolist())) > 1:
		Xr = rest_coords(ob)
		host_full = np.zeros(len(me.vertices), bool)
		host_full[b.region] = visible_host(ob, Xr, b.region)
		stray = TN.pick(tv, tm, slot, keep, b.fade, host_full, Xr[tv][:, :, 1].mean(1), float(np.median(Xr[b.region][:, 1])),
		                TN.other_slot_pictures(ob, slot))
		if len(stray):
			bake_tri = np.union1d(bake_tri, np.where(np.isin(keep, stray))[0])
	stray_polys = []
	if len(stray):
		po = np.empty(nt, np.int64)
		me.loop_triangles.foreach_get("polygon_index", po)
		stray_polys = np.unique(po[stray]).tolist()
	mat, node, img = _base_image(ob, slot)
	img = _original_image(mat, node) or img       # never a texture Face-Off made earlier: each bake starts afresh
	base = None
	if img is not None:
		base = bpy.path.abspath(img.filepath) if img.filepath else None
		if not base or not os.path.exists(base):
			base = os.path.join(tempfile.gettempdir(), f"faceoff_base_{os.getpid()}.png")   # removed: clean_job_file
			img.save(filepath=base)
		size = size or list(img.size)
	size = size or [2048, 2048]
	ts = TS.get(session)       # P1-12: the texture panel's settings; none means the classic bake
	if ts and not kw_size and TS.has_size(session):      # a session given the classic settings keeps the head's own size
		size = [ts["width"], ts["height"]]
	use = texture_views(session, views)
	if not use:
		raise RuntimeError(NO_TEXTURE_PHOTO)
	check_pictures(use)
	X0 = rest_coords(ob)
	Xn = current_coords(session)
	d = {"tris": tv[keep], "tri_uv": uv[tl[keep]], "bake_tri": bake_tri, "occluder": np.where(tm[keep] == slot)[0]}
	meta = {"size": [int(size[0]), int(size[1])], "base": base, "angle_power": angle_power, "min_facing": min_facing,
	        "feather": feather, "equalise": equalise, "match_base": match_base, "depth_tol": 0.012, "views": []}
	for i, v in enumerate(use):
		X = Xn
		for k, e in (v.get("expr") or {}).items():
			kc = key_coords(ob, k)
			if kc is not None:
				X = X + e * (kc - X0)
		if v.get("neck"):
			X = X + M.neck_offsets(session, v, X0)
		d[f"v{i}_X"], d[f"v{i}_R"], d[f"v{i}_t"] = X, np.array(v["cam"]["R"]), np.array(v["cam"]["t"])
		meta["views"].append({"name": v["name"], "path": v["path"], "f": v["f"], "weight": float(v.get("texture_weight", 1.0))})
	if ts:
		TS.apply(ts, meta)
	if quality is None:       # the texture panel's choice; a session without texture settings gets the classic bake
		quality = TS.quality(ts) if ts else "raw"
	TQ.add_to_job(session, quality, d, meta, use, X0, b.fade, uv[tl])     # phase 3: the clean-up settings
	if uv_map:       # the old texture is drawn in the mesh's own UVs: bake.py re-draws it in the new layout
		d["all_uv"], d["base_tri_uv"] = uv[tl], uv_own[tl]
	d["meta"] = np.array(json.dumps(meta))
	out_dir = session.get("out_dir") or tempfile.gettempdir()
	layout = uv_map[len(UVL.PREFIX):] if uv_map else "own"
	out_png = out_png or TS.texture_file(out_dir, ob.name, layout, keep_older)
	os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)   # an unsaved file's folder may not exist yet
	job = os.path.join(tempfile.gettempdir(), f"faceoff_bake_{os.getpid()}.npz")
	np.savez(job, **d)
	return {"job": job, "out_png": out_png, "mat": mat, "node": node, "slot": slot, "ob": ob, "uv_map": uv_map, "layout": layout,
	        "stray_polys": stray_polys}


def bake_finish(session, prep, rep, assign=True, rim=True):
	"""The second half of bake_texture(): `rep` is bake.py's report. Records the picture and, with assign=True,
	shows it on a copy of the head's material."""
	out_png, slot = prep["out_png"], prep["slot"]
	# looked up again: the bake runs while the viewport is in use, and a head or material deleted meanwhile left
	# the references taken before it pointing at nothing
	ob = head_object(session)
	mat, node, _ = _base_image(ob, slot)
	if rim:          # (the texture job has done it already, in steps of its own)
		bake_rim.run(session, out_png, prep.get("uv_map"))     # no photo iris or white on the skin of the lids
	session["texture"] = out_png
	UVL.remember_texture(ob, prep.get("layout") or "own", out_png)       # switching the layout back can show it again
	if assign and mat is not None and node is not None:
		new_img = bpy.data.images.get("FF_texture")
		if new_img is None:
			new_img = bpy.data.images.load(out_png)
			new_img.name = "FF_texture"
		else:
			set_picture(new_img, out_png)
		if not is_material_copy(mat):
			mat.use_fake_user = True
			new_mat = mat.copy()
			new_mat.name = mat.name + "_FaceOff"
			ob.material_slots[slot].material = new_mat
			mat = new_mat
			node = next(n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.name == node.name)
		node.image = new_img
		moved = UVL.shown_layout(mat) != (prep.get("layout") or "own")
		UVL.use_uv_map(mat, node, prep.get("uv_map"))
		if moved:       # normal and roughness maps drawn in the other layout would be read across the wrong places
			from . import texture_out
			texture_out.hide_maps_of_another_layout(session)
		if len(prep.get("stray_polys", ())):       # the nape's faces of another material show the skin now
			rep["stray_faces"] = TN.assign(ob, prep["stray_polys"], slot)
		rep["material"] = mat.name
		HM.sync_low(session)                   # the low head shows the same material
		from . import eye_details
		eye_details.sync_skin(session)         # and the lid margins, which are a ring of the skin
	from . import eye_materials
	eye_materials.auto_colour(session)         # the eyes take their colour from the photos, unless one was picked
	clean_job_file(None)
	log(f"texture: {rep.get('covered_by_photos_pct', rep['covered_pct'])}% of the head's skin covered by the photos -> {out_png}")
	if rep.get("note"):
		log(rep["note"])
	return rep
