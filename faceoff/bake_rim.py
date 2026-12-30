# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Cleaning the baked picture beside the lids (eye_details.clean_rim_pixels) in pieces short enough for the texture
job: done in one go on the main thread it held Blender for two seconds at 2048.

    task = load(session, path, uv_name)     the mesh and the picture (Blender data, main thread)
    clean(task)                             the pixels (no Blender data: the job runs it on a thread, clean_steps)
    save(task)                              the picture back to its file
    run(session, path, uv_name)             all three (the texture made without a job)

None of them raises: the texture they follow is done either way.
"""
import threading

import bpy
import numpy as np

from . import eye_details as ED
from . import eyes as EY


def load(session, path, uv_name=None):
	"""What clean() needs, or None when there is nothing to do."""
	try:
		from . import engine as E
		blk = EY.block(session)
		head = E.head_object(session)
		rm = EY.rims(head)
		if blk["model"] != "ball" or len(rm) != 2:
			return None
		Xs, _ = EY._seated(session)
		me = head.data
		layer = me.uv_layers.get(uv_name) if uv_name else None
		layer = layer or me.uv_layers.active
		if Xs is None or layer is None:
			return None
		me.calc_loop_triangles()
		n = len(me.loop_triangles)
		tris = np.empty(n * 3, np.int32)
		loops = np.empty(n * 3, np.int32)
		me.loop_triangles.foreach_get("vertices", tris)
		me.loop_triangles.foreach_get("loops", loops)
		uv = np.empty(len(layer.data) * 2, np.float32)
		layer.data.foreach_get("uv", uv)
		img = bpy.data.images.load(path, check_existing=False)
		try:
			w, h = img.size
			a = np.empty(w * h * img.channels, np.float32)
			img.pixels.foreach_get(a)
			a = a.reshape(h, w, img.channels)[::-1].copy()
		finally:
			bpy.data.images.remove(img)
		return {"path": path, "pixels": a, "tris": tris.reshape(n, 3), "uvs": uv.reshape(-1, 2)[loops].reshape(n, 3, 2).astype(float),
		        "Xs": Xs, "rims": rm, "changed": 0}
	except Exception as e:                                 # noqa: BLE001
		EY.log("the texture beside the lids was not cleaned:", e)
		return None


def _that_matter(tris, uvs, Xs, rm, w, h):
	"""The triangles clean_rim_pixels can use: those it cleans (round each rim) and those lying near them in the
	picture, which its padding must not paint over. All the others of the head only cost time."""
	near = np.zeros(len(tris), bool)
	for sd in EY.SIDES:
		rim = Xs[rm[sd]["idx"]]
		reach = 0.5 * np.ptp(rim[:, 0]) + ED.RIM_REFERENCE[1] + 0.008
		near |= (np.linalg.norm(Xs[tris] - rim.mean(0), axis=2) < reach).any(1)
	px = np.stack([uvs[..., 0] * w, (1.0 - uvs[..., 1]) * h], -1)
	pad = max(4, w // 256) + 3                              # as far as clean_rim_pixels pads, and a pixel or two
	cell = 16
	size = np.array([w, h]) // cell + 1
	lo = np.clip((np.floor(px.min(1)) - pad) // cell, 0, size - 1).astype(int)
	hi = np.clip((np.ceil(px.max(1)) + pad) // cell, 0, size - 1).astype(int)
	mark = np.zeros((size[1], size[0]), bool)
	for i in np.where(near)[0]:
		mark[lo[i, 1]:hi[i, 1] + 1, lo[i, 0]:hi[i, 0] + 1] = True
	total = np.zeros((size[1] + 1, size[0] + 1), np.int64)
	total[1:, 1:] = mark.cumsum(0).cumsum(1)
	x0, y0, x1, y1 = lo[:, 0], lo[:, 1], hi[:, 0] + 1, hi[:, 1] + 1
	return near | (total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0] > 0)


def clean(task):
	"""Make the skin beside the lid rims skin again in the loaded picture. Returns the number of pixels changed."""
	if task is None:
		return 0
	try:
		a = task["pixels"]
		keep = _that_matter(task["tris"], task["uvs"], task["Xs"], task["rims"], a.shape[1], a.shape[0])
		task["changed"] = ED.clean_rim_pixels(a, task["tris"][keep], task["uvs"][keep], task["Xs"], task["rims"])
	except Exception as e:                                 # noqa: BLE001
		task["changed"] = 0
		EY.log("the texture beside the lids was not cleaned:", e)
	return task["changed"]


def clean_steps(task):
	"""clean() for the job (jobs.InPieces): on a thread, a tick every few hundredths of a second, so that Blender goes on
	drawing and answering however long it takes. Nothing in it touches Blender's data: it works on load()'s arrays."""
	worker = threading.Thread(target=clean, args=(task,), name="faceoff-rim", daemon=True)
	worker.start()
	while worker.is_alive():
		worker.join(0.05)
		yield


def save(task):
	"""Write the cleaned picture back over its file, when anything changed."""
	if task is None or not task["changed"]:
		return
	try:
		img = bpy.data.images.load(task["path"], check_existing=False)
		try:
			img.pixels.foreach_set(np.ascontiguousarray(task["pixels"][::-1]).ravel())
			img.filepath_raw = task["path"]
			img.file_format = "PNG"
			img.save()
		finally:
			bpy.data.images.remove(img)
	except Exception as e:                                 # noqa: BLE001
		EY.log("the cleaned texture was not saved:", e)


def run(session, path, uv_name=None):
	task = load(session, path, uv_name)
	n = clean(task)
	save(task)
	return n
