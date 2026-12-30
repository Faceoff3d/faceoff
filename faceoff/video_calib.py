# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""What the face tracker reads when THIS head makes its own shapes (P4-04, after the judge's review), inside Blender.

MediaPipe's 52 scores are not the head's shape amounts. Measured on the fitted male head (2 December 2026): with jawOpen
at 1 the score is 0.66, a smile at 0.5 scores 0.2 and at 1 scores 0.8 (not a straight line), and browInnerUp at 1 scores
0.06. An animation made from the plain scores therefore opened the jaw to 0.54 where the film had 0.8.

So the head is asked: it is rendered at rest and with each main shape at a half and at full, from the front, and the
tracker's scores for those pictures are kept. track.py turns a score back into the shape amount along that curve
(`--calibration`), for the shapes the tracker scores clearly; the others get their size from the face points
(track_calib.py, `point_gains`).

The resting face is also rendered turned and nodding (REST_YAW x REST_PITCH, nine pictures), because the tracker
scores a resting face differently as it turns: on that head mouthPucker read 0.02 turned 20 degrees one way and 0.30
the other, eyeSquintLeft 0.19 to 0.55 with the nod. track.py takes the resting score at each frame's own turn off
that frame, so a turn of the head is not read as a pucker. For those pictures the camera and the light go round the
head's turn pivot the other way; the head itself is not touched.

    ensure(session, path)     make (or copy from the cache) the calibration for this session's head; returns a report
    measure(session, folder)  render the stills and score them; returns the arrays
    signature(session)        changes when the head's shapes or its texture do

The calibration is kept beside the session (`video_calibration_<head>.npz`) with the signature of the head it was made
from, so it is rendered once per head: 27 small pictures, about twenty seconds. Nothing leaves the machine.
Left and right shapes are rendered together (a smile with both corners); each side's own score is read.
Not measured: the shapes on a turned head (their stills are from the front only; only the resting face is turned), and
a real face, which the tracker may score differently from a render of its likeness.
"""
import hashlib
import os
import shutil
import tempfile
import time

import bpy
import numpy as np

from . import engine as E
from .anim_io import ARKIT_52

GROUPS = (("jawOpen",), ("mouthSmileLeft", "mouthSmileRight"), ("browInnerUp",), ("browOuterUpLeft", "browOuterUpRight"),
          ("mouthPucker",), ("mouthFunnel",), ("mouthFrownLeft", "mouthFrownRight"), ("cheekPuff",),
          ("eyeWideLeft", "eyeWideRight"))
LEVELS = (0.5, 1.0)
REST_YAW = (-20.0, 0.0, 20.0)       # degrees: the resting face is scored at each of these turns ...
REST_PITCH = (-10.0, 0.0, 10.0)     # ... and nods
SIZE = 384                 # pixels a side
DISTANCE = 0.7             # metres from the camera to the face
LENS = 70.0                # mm on a 36 mm sensor: the picture is 0.36 m wide at the face
VERSION = 2


class CalibError(RuntimeError):
	pass


def _objects(session):
	return [bpy.data.objects[n] for n in [session["head"]] + list(session.get("followers") or [])
	        if n in bpy.data.objects and bpy.data.objects[n].type == "MESH"]


def _key_bytes(ob, name):
	kb = ob.data.shape_keys.key_blocks.get(name) if ob.data.shape_keys else None
	if kb is None:
		return b""
	a = np.empty(len(kb.data) * 3, np.float32)
	kb.data.foreach_get("co", a)
	return a.tobytes()


def signature(session):
	"""A short text that changes when the head the stills would show changes: its fitted shape, the shapes that are
	rendered, and the picture on its skin."""
	head = E.head_object(session)
	h = hashlib.sha256(f"v{VERSION} {SIZE} {DISTANCE} {LENS} {GROUPS} {LEVELS} {REST_YAW} {REST_PITCH}".encode())
	for name in ["Basis", E.KEY] + [n for g in GROUPS for n in g]:
		h.update(_key_bytes(head, name))
	try:
		_, _, img = E._base_image(head, 0)
	except Exception:           # noqa: BLE001 - a head without a skin picture still has a signature
		img = None
	if img is not None:
		path = bpy.path.abspath(img.filepath) if img.filepath else ""
		h.update(f"{img.name} {tuple(img.size)} {os.path.getmtime(path) if path and os.path.exists(path) else 0}".encode())
	return h.hexdigest()[:20]


def cache_path(session):
	folder = session.get("out_dir")
	if not folder or not os.path.isdir(folder):
		return None
	safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(session.get("id") or session.get("head") or "head"))
	return os.path.join(folder, f"video_calibration_{safe}.npz")


def _set(objs, values):
	"""Set ARKit values on the head and its parts; a part's key that copies the head's through a driver is left to it."""
	for ob in objs:
		keys = ob.data.shape_keys
		if keys is None:
			continue
		ad = keys.animation_data
		driven = {d.data_path for d in ad.drivers} if ad is not None else set()
		for name, v in values.items():
			kb = keys.key_blocks.get(name)
			if kb is not None and f'key_blocks["{name}"].value' not in driven:
				kb.value = float(v)


def measure(session, folder):
	"""Render the head at rest at each turn of REST_YAW x REST_PITCH and, from the front, with each group of GROUPS at
	each of LEVELS, and score the pictures. Returns {"names", "levels", "response" (shapes, 1 + levels): each shape's
	own score, "rest_yaw", "rest_pitch", "rest_scores" (yaws, pitches, 52), "scores" (stills, 52), "stills"}."""
	from mathutils import Euler, Matrix
	from . import anim_apply as A
	from . import personal_shapes as PS
	head = E.head_object(session)
	if not session.get("bind"):
		E.bind(session)
	present = set(head.data.shape_keys.key_blocks.keys()) if head.data.shape_keys else set()
	groups = [tuple(n for n in g if n in present) for g in GROUPS]
	groups = [g for g in groups if g]
	if not groups:
		raise CalibError("the head has none of the shapes that are measured")
	os.makedirs(folder, exist_ok=True)
	objs = _objects(session)
	turns = [(y, p) for y in REST_YAW for p in REST_PITCH]
	front = turns.index((0.0, 0.0))
	stills = [("rest", {}, os.path.join(folder, f"rest_{k}.png"), t) for k, t in enumerate(turns)]
	n_rest = len(stills)
	for g in groups:
		for lv in LEVELS:
			stills.append((g[0], {n: lv for n in g}, os.path.join(folder, f"{g[0]}_{int(lv * 100)}.png"), (0.0, 0.0)))
	c = PS._anchor(session, "nose")
	pivot = A.pivot_point(head)
	with E.rest_pose(session):
		tmp = E._TempScene(objs, (SIZE, SIZE))
		try:
			try:
				tmp.scene.eevee.taa_render_samples = 6
			except AttributeError:
				pass
			tmp.cam.type, tmp.cam.lens, tmp.cam.sensor_width = "PERSP", LENS, 36.0
			tmp.cam.clip_start, tmp.cam.clip_end = 0.05, 20.0
			tmp.cam_ob.location = E.to_world(session, np.array([c[0], c[1] - DISTANCE, c[2] - 0.005])).tolist()
			tmp.cam_ob.rotation_euler = (np.radians(90), 0, 0)
			cam0 = Matrix.Translation(tmp.cam_ob.location) @ Euler(tmp.cam_ob.rotation_euler).to_matrix().to_4x4()
			light0 = Euler(tmp.light_ob.rotation_euler).to_matrix().to_4x4()
			for _, values, path, (yaw, pitch) in stills:
				# the head turned by (yaw, pitch) about its pivot is the camera and the light taken round it the other way
				R = Euler((np.radians(pitch), 0.0, np.radians(yaw)), "XYZ").to_matrix().to_4x4()
				back = Matrix.Translation(pivot.tolist()) @ R.inverted() @ Matrix.Translation((-pivot).tolist())
				tmp.cam_ob.matrix_world = back @ cam0
				tmp.light_ob.matrix_world = back @ light0
				_set(objs, values)
				try:
					tmp.render(path)
				finally:
					_set(objs, {n: 0.0 for n in values})
		finally:
			tmp.close()
	found = E._detect(session, [s[2] for s in stills], os.path.join(folder, "upright"))
	if len(found) != len(stills) or not found[front].get("blendshapes"):
		raise CalibError("no face was found in the picture of the head at rest")
	scores = np.zeros((len(stills), len(ARKIT_52)))
	seen = np.zeros(len(stills), bool)
	for i, r in enumerate(found):
		b = r.get("blendshapes")
		if b:
			scores[i] = [b.get(n, 0.0) for n in ARKIT_52]
			seen[i] = True
	col = {n: i for i, n in enumerate(ARKIT_52)}
	names, response = [], []
	for gi, g in enumerate(groups):
		rows = [front] + [n_rest + gi * len(LEVELS) + k for k in range(len(LEVELS))]
		if not all(seen[r] for r in rows):
			continue                      # the tracker lost the face in one of this shape's pictures: not calibrated
		for n in g:
			names.append(n)
			response.append([scores[r, col[n]] for r in rows])
	rest = scores[:n_rest].reshape(len(REST_YAW), len(REST_PITCH), len(ARKIT_52)).copy()
	lost = ~seen[:n_rest].reshape(len(REST_YAW), len(REST_PITCH))
	rest[lost] = scores[front]                # a turn at which the tracker lost the face: taken as the front's
	return {"names": np.array(names), "levels": np.array((0.0,) + LEVELS), "response": np.array(response, float).reshape(len(names), 1 + len(LEVELS)),
	        "rest_yaw": np.array(REST_YAW), "rest_pitch": np.array(REST_PITCH), "rest_scores": rest,
	        "scores": scores, "stills": np.array([f"{s[0]} {max(s[1].values()) if s[1] else 0:g} {s[3][0]:g} {s[3][1]:g}" for s in stills])}


def ensure(session, path, use_cache=True):
	"""Write the calibration of this session's head to `path` (copied from the file beside the session when that was
	made from the same head). Returns {"cached", "seconds", "shapes"}."""
	t0 = time.time()
	sig = signature(session)
	kept = cache_path(session) if use_cache else None
	if kept and os.path.exists(kept):
		try:
			z = np.load(kept, allow_pickle=False)
			if str(z["signature"]) == sig:
				if os.path.abspath(kept) != os.path.abspath(path):
					shutil.copy2(kept, path)
				return {"cached": True, "seconds": round(time.time() - t0, 2), "shapes": int(len(z["names"]))}
		except (OSError, ValueError, KeyError):
			pass
	folder = tempfile.mkdtemp(prefix="faceoff_calib_")
	try:
		data = measure(session, folder)
	finally:
		shutil.rmtree(folder, ignore_errors=True)
	np.savez(path, signature=np.array(sig), **data)
	if kept and os.path.abspath(kept) != os.path.abspath(path):
		try:
			shutil.copy2(path, kept)
		except OSError:
			pass
	return {"cached": False, "seconds": round(time.time() - t0, 2), "shapes": int(len(data["names"]))}
