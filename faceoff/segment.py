# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off helper, run with the SYSTEM Python (numpy, Pillow and OpenCV): find the person in each photo,
split it into skin, hair and clothes, and write the head's outline.

    python -I segment.py <job.json>

job.json:  {"out": <folder>, "items": [{"name": ..., "path": <picture>, "face": [[x, y], ...] or null,
                                       "face_lm": [numbers] or null, "yaw": degrees or null}]}
"face" is the MediaPipe face points in pixels when a face was found: all of them in MediaPipe's own order, or
any of them with their MediaPipe numbers in "face_lm" (the parts of the outline are then told apart with
them), or any subset without numbers (they then only say where the face is and what colour the skin has).
"yaw" is the head's turn as the face finder gives it.

For every item it writes into <out>, or into the item's own "out" when it has one:
    mask_<name>.png      one class per pixel: 0 background, 1 hair (or a hood, a hat), 3 skin, 4 clothes
    outline_<name>.npz   uv (k, 2) outline points in Face-Off image units (from the centre, in units of the
                         picture width, v down), in order round the person; n (k, 2) their outward normals;
                         kind (k,) the class just inside the outline at that point; part (k,) which part of
                         the head the point belongs to: 0 unknown, 1 skull (hair), 2 ear, 3 cheek, jaw and the
                         face's profile, 4 neck and shoulders; size [w, h]; small, the class picture 128 pixels
                         wide (Blender's own numpy reads it, no PNG reader needed); neck_v, the height (v)
                         below which the outline is neck
and <out>/segment.json with one summary per item: "ok", and when the outline cannot be trusted "why"; "skull"
(false: the hair line is not the skull's, a hood or a hat, and is not used) with "note" saying so.

An outline that does not look like a head round the found face is refused ("ok" false), never guessed at: a
hood whose opening is all that shows, a dark or busy background the person cannot be cut out of, a picture
cropped inside the head.

How the person is found: no segmentation model ships with Face-Off yet (none was on this machine on
1 December 2026 and none may be downloaded without the owner's say), so the person is cut out with
OpenCV's GrabCut, started from the face points (or from the picture's frame when there is no face), and
skin is told from hair by colour, learnt from the face itself. If the file models/selfie_multiclass_256x256.tflite
is put beside the face model (or FACEOFF_SEGMENT_MODEL names a MediaPipe image-segmenter model), that model
gives the person mask (and, for the multiclass model, the classes) and GrabCut is not used.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
BG, HAIR, SKIN, CLOTHES = 0, 1, 3, 4
WORK = 320          # the longer side the cutting-out works at
UNKNOWN, SKULL, EAR, CHEEK, NECK = 0, 1, 2, 3, 4      # the parts of an outline
HOOD_SHARE = 0.85   # more of the outline above the neck than this is "hair": a hood or a hat, not the skull's line
HOOD_LIGHT = 45.0   # "hair" lighter than this (Lab lightness, 0 to 100) is a hood, a hat or a scarf
FULL_FACE = 468     # with at least this many face points they are MediaPipe's own, in its order


def _model_path():
	p = os.environ.get("FACEOFF_SEGMENT_MODEL") or os.path.join(HERE, "models", "selfie_multiclass_256x256.tflite")
	return p if os.path.exists(p) else None


_segmenter = None


def _model_mask(rgb):
	"""Class picture from a MediaPipe image-segmenter model, or None when there is no model or it fails.
	A two-class (person) model gives only background and 'hair' (meaning: person); colour sorts out the rest."""
	global _segmenter
	path = _model_path()
	if not path:
		return None, None
	try:
		import mediapipe as mp
		from mediapipe.tasks import python as mpt
		from mediapipe.tasks.python import vision
		if _segmenter is None:
			with open(path, "rb") as f:          # handed over in memory: MediaPipe cannot open a non-English path
				weights = f.read()
			_segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
				base_options=mpt.BaseOptions(model_asset_buffer=weights), output_category_mask=True,
				output_confidence_masks=True))
		r = _segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
		if r.confidence_masks and len(r.confidence_masks) >= 6:
			cat = np.argmax(np.stack([m.numpy_view() for m in r.confidence_masks]), 0)
			lab = np.zeros(cat.shape, np.uint8)
			lab[cat == 1] = HAIR
			lab[(cat == 2) | (cat == 3)] = SKIN
			lab[(cat == 4) | (cat == 5)] = CLOTHES
			return lab, "multiclass model"
		if r.confidence_masks:
			conf = r.confidence_masks[-1].numpy_view() if len(r.confidence_masks) > 1 else r.confidence_masks[0].numpy_view()
			return (conf > 0.5).astype(np.uint8) * 255, "person model"
	except Exception as e:           # a model that MediaPipe cannot read must not stop the fit
		print("segment: the model could not be used:", str(e)[:200], flush=True)
	return None, None


def _grabcut(bgr, face):
	"""Person mask (bool) by GrabCut. face: (n, 2) points at this size, or None."""
	h, w = bgr.shape[:2]
	mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
	bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
	m = max(3, int(0.03 * max(w, h)))
	side = int(0.6 * h)
	border = np.concatenate([bgr[:m].reshape(-1, 3), bgr[:side, :m].reshape(-1, 3), bgr[:side, -m:].reshape(-1, 3)]).astype(float)
	mean, sd = np.median(border, 0), border.std(0)
	hull = None
	if face is not None and len(face) >= 8:
		hull = cv2.convexHull(face.astype(np.float32)).astype(np.int32)
	if sd.max() < 24.0:
		# a plain backdrop: the person is whatever differs from the picture's frame (top and upper sides)
		like_bg = (np.abs(bgr.astype(float) - mean) / (sd + 4.0)).max(2) < 3.0
		mask[:] = cv2.GC_PR_FGD
		mask[like_bg] = cv2.GC_PR_BGD
		mask[:m, :] = cv2.GC_BGD
		mask[:side, :m] = cv2.GC_BGD
		mask[:side, -m:] = cv2.GC_BGD
	elif hull is not None:
		x0, y0 = face.min(0)
		x1, y1 = face.max(0)
		cx, cy, fw, fh = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
		r = max(fw, 0.8 * fh)
		# probably the person: an oval about the head, and everything below the chin under it
		cv2.ellipse(mask, (int(cx), int(cy - 0.12 * fh)), (int(0.8 * r), int(0.9 * fh)), 0, 0, 360, cv2.GC_PR_FGD, -1)
		cv2.rectangle(mask, (int(cx - 1.3 * r), int(y1)), (int(cx + 1.3 * r), h), cv2.GC_PR_FGD, -1)
		# surely not the person: above the chin, everything well outside the head (no hair reaches there)
		far = np.ones((h, w), np.uint8)
		cv2.ellipse(far, (int(cx), int(cy - 0.12 * fh)), (int(1.45 * r), int(1.45 * fh)), 0, 0, 360, 0, -1)
		yc = int(min(max(y1, 0), h))
		far[yc:, :] = 0
		mask[far > 0] = cv2.GC_BGD
		mask[:m, :] = cv2.GC_BGD
		mask[:yc, :m] = cv2.GC_BGD
		mask[:yc, -m:] = cv2.GC_BGD
	else:
		cv2.grabCut(bgr, mask, (m, m, w - 2 * m, h - m), bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
		return _largest((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD))
	if hull is not None:
		cv2.fillConvexPoly(mask, hull, cv2.GC_FGD)
	cv2.grabCut(bgr, mask, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
	person = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
	return _largest(person, keep=face)


def _largest(mask, keep=None):
	"""The largest connected piece (or the piece holding the face), holes filled, edge smoothed a little."""
	m8 = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
	n, lab, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
	if n <= 1:
		return m8.astype(bool)
	pick = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
	if keep is not None and len(keep):
		c = keep.mean(0).astype(int)
		c = np.clip(c, 0, [mask.shape[1] - 1, mask.shape[0] - 1])
		if lab[c[1], c[0]] > 0:
			pick = int(lab[c[1], c[0]])
	one = (lab == pick).astype(np.uint8)
	inv = 1 - one
	n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
	for i in range(1, n2):
		x, y, ww, hh = st2[i, :4]
		touches = x == 0 or y == 0 or x + ww == one.shape[1] or y + hh == one.shape[0]
		if not touches:
			one[lab2 == i] = 1
	return one.astype(bool)


def _skin(bgr, person, face):
	"""Skin pixels of the person (bool), by colour. With a face the colour is learnt from the face."""
	lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(float)
	ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(float)
	generic = (ycc[..., 1] > 136) & (ycc[..., 1] < 180) & (ycc[..., 2] > 85) & (ycc[..., 2] < 132) & (ycc[..., 0] > 60)
	h, w = person.shape
	sample = None
	if face is not None and len(face) >= 8:
		hull = np.zeros((h, w), np.uint8)
		cv2.fillConvexPoly(hull, cv2.convexHull(face.astype(np.float32)).astype(np.int32), 1)
		hull = cv2.erode(hull, np.ones((5, 5), np.uint8)).astype(bool)
		sample = lab[hull & person]
		if len(sample) > 50:
			# the face holds brows, eyes and lips too: keep the middle of the lightness range
			lo, hi = np.percentile(sample[:, 0], [25, 98])
			sample = sample[(sample[:, 0] >= lo) & (sample[:, 0] <= hi)]
	if sample is None or len(sample) < 50:
		sample = lab[generic & person]
	if len(sample) < 50:
		return np.zeros((h, w), bool)
	mean = sample.mean(0)
	cov = np.cov(sample.T) + np.diag([30.0, 6.0, 6.0])
	d = lab - mean
	inv = np.linalg.inv(cov)
	m2 = np.einsum("hwi,ij,hwj->hw", d, inv, d)
	# lightness may fall a long way in shadow (under the jaw, the ear): judge mostly by colour
	dc = d[..., 1:]
	invc = np.linalg.inv(cov[1:, 1:])
	c2 = np.einsum("hwi,ij,hwj->hw", dc, invc, dc)
	skin = person & ((m2 < 16.0) | ((c2 < 9.0) & (d[..., 0] > -4.0 * np.sqrt(cov[0, 0])) & (lab[..., 0] > 55)))
	skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
	skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
	return skin.astype(bool) & person


def _classes(bgr, person, face):
	lab = np.zeros(person.shape, np.uint8)
	skin = _skin(bgr, person, face)
	lab[person] = HAIR
	lab[skin] = SKIN
	h, w = person.shape
	rows = np.arange(h)[:, None]
	if face is not None and len(face) >= 8:
		y0, y1 = face[:, 1].min(), face[:, 1].max()
		below = rows > y1 + 0.30 * (y1 - y0)
	else:
		# no face: what is not skin and lies under the lowest skin of the upper half is clothing
		ys = np.where(skin.any(1))[0]
		below = rows > (ys.max() if len(ys) else h)
	lab[person & ~skin & below] = CLOTHES
	if face is not None and len(face) >= 8:
		# the face itself is skin whatever its colour (its shadow side, stubble)
		hull = np.zeros((h, w), np.uint8)
		cv2.fillConvexPoly(hull, cv2.convexHull(face.astype(np.float32)).astype(np.int32), 1)
		lab[(hull > 0) & person] = SKIN
	return lab


def _outline(lab, step=3.0):
	"""Outline points of the person, in order round it: (k, 2) pixel positions, (k, 2) outward normals,
	(k,) class inside, (k,) whether the point is where the person does end (false on the picture's frame)."""
	person = (lab > 0).astype(np.uint8)
	h, w = person.shape
	none = np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, np.uint8), np.zeros(0, bool)
	cs, _ = cv2.findContours(person, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
	if not cs:
		return none
	c = max(cs, key=len)[:, 0, :].astype(float)
	if len(c) < 40:
		return none
	# smooth the closed line, then take a point every `step` pixels
	k = 9
	pad = np.concatenate([c[-k:], c, c[:k]])
	ker = np.hanning(2 * k + 1)
	ker /= ker.sum()
	sm = np.stack([np.convolve(pad[:, i], ker, mode="valid") for i in range(2)], 1)
	seg = np.linalg.norm(np.diff(sm, axis=0, append=sm[:1]), axis=1)
	s = np.concatenate([[0], np.cumsum(seg)])[:-1]
	at = np.arange(0, s[-1], step)
	idx = np.searchsorted(s, at).clip(0, len(sm) - 1)
	p = sm[idx]
	tan = sm[(idx + 4) % len(sm)] - sm[(idx - 4) % len(sm)]
	tan /= np.linalg.norm(tan, axis=1)[:, None] + 1e-9
	n = np.stack([tan[:, 1], -tan[:, 0]], 1)
	# outward: stepping along n must leave the person
	q = (p + 4 * n).round().astype(int)
	inside = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
	flip = np.zeros(len(p), bool)
	flip[inside] = person[q[inside, 1], q[inside, 0]] > 0
	if flip.mean() > 0.5:
		n = -n
	# class a few pixels inside (the commonest of three depths)
	kinds = []
	for dpt in (3, 5, 8):
		q = (p - dpt * n).round().astype(int)
		q[:, 0] = q[:, 0].clip(0, w - 1)
		q[:, 1] = q[:, 1].clip(0, h - 1)
		kinds.append(lab[q[:, 1], q[:, 0]])
	kinds = np.stack(kinds, 1)
	kind = np.where((kinds == SKIN).sum(1) >= 2, SKIN, np.where((kinds == CLOTHES).sum(1) >= 2, CLOTHES, HAIR)).astype(np.uint8)
	# points on the picture's frame are where the picture ends, not where the person does
	m = 0.012 * max(w, h)
	real = (p[:, 0] > m) & (p[:, 0] < w - 1 - m) & (p[:, 1] > m) & (p[:, 1] < h - 1 - m)
	return p, n, kind, real


# MediaPipe's numbers of the face points the parts are told apart with
TOP, CHIN, NOSE, SIDE_A, SIDE_B, BROW_A, BROW_B, MOUTH_A, MOUTH_B = 10, 152, 1, 234, 454, 105, 334, 61, 291


def _marks(face, face_lm):
	"""{MediaPipe number: (x, y)} of the face points that are known by number, or {} when they are not."""
	if face is None:
		return {}
	if face_lm is not None and len(face_lm) == len(face):
		return {int(i): np.asarray(q, float) for i, q in zip(face_lm, face)}
	if len(face) >= FULL_FACE:
		return {i: np.asarray(face[i], float) for i in range(FULL_FACE)}
	return {}


def _dist_to_hull(p, hull):
	"""Distance of each point p (k, 2) to the edge of the polygon hull (h, 2); negative inside."""
	c = hull.reshape(-1, 1, 2).astype(np.float32)
	return np.array([-cv2.pointPolygonTest(c, (float(x), float(y)), True) for x, y in p])


def _parts(p, kind, lab, face, marks, yaw):
	"""Which part of the head each outline point belongs to -> (part (k,), kind (k,), y of the neck line).
	All in the working picture's pixels. In a front view the jaw is not on the outline at all (the cheek runs
	straight on into the neck), so the neck starts just under the chin; in a turned view the chin and the
	jaw's underside are on it, and the neck starts where that underside turns downwards."""
	k = len(p)
	h = lab.shape[0]
	part = np.where(kind == HAIR, SKULL, np.where(kind == SKIN, UNKNOWN, NECK)).astype(np.uint8)
	kind = kind.copy()
	if not k:
		return part, kind, float(h)
	if face is None or len(face) < 8:
		# no face (the back of a head): the neck is the narrowest row of the person below its widest row
		rows = (lab > 0).sum(1).astype(float)
		ys = np.where(rows > 0)[0]
		neck = float(h)
		if len(ys) > 10:
			sm = np.convolve(rows, np.ones(7) / 7, mode="same")
			top = int(ys[0])
			wide = top + int(np.argmax(sm[top:top + max(8, int(0.7 * (ys[-1] - top)))]))
			below = sm[wide:ys[-1] - 3] if ys[-1] - 3 > wide + 4 else None
			if below is not None and len(below):
				neck = float(wide + int(np.argmin(below)))
		part[p[:, 1] > neck] = NECK
		return part, kind, neck
	need = (TOP, CHIN, NOSE, SIDE_A, SIDE_B, BROW_A, BROW_B, MOUTH_A, MOUTH_B)
	y1 = float(face[:, 1].max())
	if any(i not in marks for i in need):
		# face points without their numbers: only the neck line can be told
		neck = y1 + 0.04 * float(face[:, 1].max() - face[:, 1].min())
		part[(kind == SKIN)] = CHEEK
		part[p[:, 1] > neck] = NECK
		return part, kind, neck
	top, chin, nose = marks[TOP], marks[CHIN], marks[NOSE]
	fh = float(np.linalg.norm(top - chin))
	brow_y = (marks[BROW_A][1] + marks[BROW_B][1]) / 2
	mouth_y = (marks[MOUTH_A][1] + marks[MOUTH_B][1]) / 2
	mid_x = (marks[SIDE_A][0] + marks[SIDE_B][0]) / 2
	ear = (p[:, 1] > brow_y - 0.10 * fh) & (p[:, 1] < mouth_y)
	neck = float(chin[1] + 0.04 * fh)
	turned = yaw is not None and abs(yaw) > 25
	side = 1.0 if nose[0] > mid_x else -1.0            # which way the face looks in the picture
	i0 = None
	if turned:
		near = np.where(np.linalg.norm(p - chin, axis=1) < 0.15 * fh)[0]
		if len(near):
			i0 = int(near[np.argmax(p[near, 1])])           # the chin's lowest point on the outline
	if i0 is None:
		# a front view: ears beside the face, cheeks under them, neck from just under the chin
		skin = kind == SKIN
		part[skin] = CHEEK
		beside = np.abs(p[:, 0] - mid_x) > 0.25 * fh
		if yaw is not None and abs(yaw) > 12:           # turned a little: the far ear is behind the cheek
			beside &= side * (p[:, 0] - mid_x) < 0
		part[skin & ear & beside] = EAR
		part[p[:, 1] > neck] = NECK
		return part, kind, neck
	hull = cv2.convexHull(face.astype(np.float32))[:, 0, :]
	at_face = _dist_to_hull(p, hull) < 0.06 * fh
	skin = kind == SKIN
	back = side * (p[:, 0] - mid_x) < 0
	part[skin] = CHEEK
	part[skin & back & ear & ~at_face] = EAR
	part[skin & ~at_face & (p[:, 1] > mouth_y)] = NECK          # the nape, the throat
	kind[at_face & (kind == HAIR)] = SKIN                       # the face's own edge is skin, whatever its colour
	part[at_face & (kind == SKIN) & (part != EAR)] = CHEEK
	# walk from the chin along the jaw's underside until the outline turns downwards: the neck starts there
	step = float(np.median(np.linalg.norm(np.diff(p, axis=0), axis=1))) or 1.0
	a = max(2, int(round(0.10 * fh / step)))
	d = 1 if side * (p[(i0 + a) % k, 0] - p[(i0 - a) % k, 0]) < 0 else -1      # the way that leads backwards
	look = max(2, int(round(0.05 * fh / step)))
	most = int(round(0.9 * fh / step))
	turn = most
	for j in range(most):
		i, i2 = (i0 + d * j) % k, (i0 + d * (j + look)) % k
		if p[i2, 1] - p[i, 1] > 0.75 * look * step:
			turn = j
			break
	neck = float(p[(i0 + d * turn) % k, 1])
	for j in range(turn):                                # the jaw's underside
		i = (i0 + d * j) % k
		part[i], kind[i] = CHEEK, SKIN
	hair_run = 0
	for j in range(turn, k):                             # the throat, the shoulders, as far as the hair (or all round)
		i = (i0 + d * j) % k
		hair_run = hair_run + 1 if (kind[i] == HAIR and p[i, 1] < neck) else 0
		if hair_run >= 4 or (part[i] == EAR):
			break
		part[i] = NECK
	return part, kind, neck


def _verdict(p, part, kind, real, lab, bgr, face, marks, has_face):
	"""Whether the outline can be trusted, and whether its hair line may hold the skull.
	-> (ok, why, skull, note, hair lightness)."""
	person = lab > 0
	share = float(person.mean())
	if len(p) < 20 or not 0.03 < share < 0.97 or int(real.sum()) < 20:
		return False, "no clear person was found in the picture", False, None, None
	L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0].astype(float) * (100.0 / 255.0)
	head = (part != NECK) & real
	hair_px = lab == HAIR
	light = None
	if has_face:
		h, w = person.shape
		x0, y0 = face.min(0)
		x1, y1 = face.max(0)
		fw, fh = float(x1 - x0), float(y1 - y0)
		top = marks.get(TOP, np.array([(x0 + x1) / 2, y0]))
		hull = np.zeros((h, w), np.uint8)
		cv2.fillConvexPoly(hull, cv2.convexHull(face.astype(np.float32)).astype(np.int32), 1)
		hull = hull > 0
		why = "no clear head outline was found round the face (a hood, a dark or busy background, or a tight crop)"
		if hull.sum() < 20 or (hull & person).sum() < 0.85 * hull.sum():
			return False, why, False, None, None
		# the outline must pass well above the forehead (hair or the bare skull), not across it
		# (over the middle column of the face's width; unless the picture itself ends there)
		c0, c1 = int(max(0, x0)), int(min(w, x1) + 1)
		cols = person[:int(min(h, max(1, top[1] + 0.25 * fh))), c0:c1]
		tops = np.where(cols.any(0), cols.argmax(0), h)
		if len(tops) and top[1] - 0.18 * fh > 3 and np.median(tops) > top[1] - 0.18 * fh:
			return False, why, False, None, None
		# and the person must be about a head wide beside the face, not a wall, a circle or a doorway
		r0, r1 = int(max(0, top[1])), int(min(h, y1))
		if r1 - r0 > 4:
			wide = float(np.median(person[r0:r1].sum(1)))
			if wide > 1.75 * max(fw, 0.85 * fh):
				return False, why, False, None, None
		# only the hair of the head counts, not a dark jumper
		rows = np.arange(h)[:, None]
		hair_px = hair_px & (rows < y1)
	if hair_px.sum() > 30:
		light = float(np.median(L[hair_px]))
	skull, note = True, None
	if head.sum() >= 10:
		hair_share = float((kind[head] == HAIR).mean())
		if (has_face and hair_share > HOOD_SHARE) or (light is not None and light > HOOD_LIGHT):
			skull, note = False, "skull outline not used: hood or hat"
	return True, None, skull, note, light


def segment(rgb, face=None, yaw=None, face_lm=None):
	"""rgb (H, W, 3) uint8; face (n, 2) pixel points or None; yaw: the head's turn in degrees or None; face_lm:
	MediaPipe's number of each face point when they are not all there in order.
	-> dictionary: labels (H, W) uint8 at full size, p (k, 2) outline in pixels, n (k, 2) normals, kind (k,),
	part (k,), neck (the neck line's y in pixels), method, ok, why, skull, note, hair_light."""
	H, W = rgb.shape[:2]
	f_full = None if face is None or len(face) < 8 else np.asarray(face, float)[:, :2]
	x0 = y0 = 0
	x1, y1 = W, H
	if f_full is not None:
		# work on the head and shoulders only: a small face in a large picture is then cut out as finely as a large one
		lo, hi = f_full.min(0), f_full.max(0)
		c, size = (lo + hi) / 2, float(max(hi[1] - lo[1], hi[0] - lo[0]))
		x0, x1 = int(max(0, c[0] - 1.7 * size)), int(min(W, c[0] + 1.7 * size))
		y0, y1 = int(max(0, c[1] - 1.6 * size)), int(min(H, c[1] + 1.6 * size))
	crop = rgb[y0:y1, x0:x1]
	h, w = crop.shape[:2]
	s = min(1.0, WORK / max(h, w))
	small = cv2.resize(crop, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
	bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
	f = None if f_full is None else (f_full - [x0, y0]) * s
	marks = {i: (np.asarray(q, float)[:2] - [x0, y0]) * s for i, q in _marks(f_full, face_lm).items()}
	lab, method = _model_mask(crop)
	if lab is not None and method == "multiclass model":
		lab = cv2.resize(lab, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
		lab[~_largest(lab > 0, keep=f)] = 0
	else:
		if lab is not None:
			person = _largest(cv2.resize(lab, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR) > 127, keep=f)
		else:
			person, method = _grabcut(bgr, f), "GrabCut and skin colour"
		lab = _classes(bgr, person, f)
	p, n, kind, real = _outline(lab)
	part, kind, neck = _parts(p, kind, lab, f, marks, yaw)
	ok, why, skull, note, light = _verdict(p, part, kind, real, lab, bgr, f, marks, f is not None)
	full = np.zeros((H, W), np.uint8)
	full[y0:y1, x0:x1] = cv2.resize(lab, (w, h), interpolation=cv2.INTER_NEAREST)
	p, n, kind, part = p[real], n[real], kind[real], part[real]
	return {"labels": full, "p": p / s + [x0, y0] if len(p) else p, "n": n, "kind": kind, "part": part,
	        "neck": neck / s + y0, "method": method, "ok": ok, "why": why, "skull": skull, "note": note,
	        "hair_light": light}


def main():
	job = json.load(open(sys.argv[1], encoding="utf-8"))
	out = job["out"]
	os.makedirs(out, exist_ok=True)
	res = []
	items = job["items"]
	# "PROGRESS <done> <of> <text>" lines tell Blender how far this has got (jobs.ProcessStep reads them)
	print(f"PROGRESS 0 {len(items)} Finding the outlines", flush=True)
	for i, it in enumerate(items):
		print(f"PROGRESS {i} {len(items)} Finding outlines: photo {i + 1} of {len(items)}", flush=True)
		t0 = time.perf_counter()
		item = {"name": it["name"], "ok": False}
		try:
			im = ImageOps.exif_transpose(Image.open(it["path"])).convert("RGB")
			rgb = np.asarray(im)
			H, W = rgb.shape[:2]
			face = None if not it.get("face") else np.array(it["face"], float)
			r = segment(rgb, face, it.get("yaw"), it.get("face_lm"))
			lab, p = r["labels"], r["p"]
			uv = np.stack([(p[:, 0] - W / 2) / W, (p[:, 1] - H / 2) / W], 1) if len(p) else np.zeros((0, 2))
			small = cv2.resize(lab, (128, max(1, int(round(128 * H / W)))), interpolation=cv2.INTER_NEAREST)
			own = it.get("out") or out          # an item may have a folder of its own
			os.makedirs(own, exist_ok=True)
			Image.fromarray(lab).save(os.path.join(own, f"mask_{it['name']}.png"))
			np.savez(os.path.join(own, f"outline_{it['name']}.npz"), uv=uv, n=r["n"], kind=r["kind"], part=r["part"],
			         size=np.array([W, H]), small=small, neck_v=np.array((r["neck"] - H / 2) / W))
			person = (lab > 0).mean()
			kind, part = r["kind"], r["part"]
			item.update(ok=bool(r["ok"]), points=int(len(p)), method=r["method"], skull=bool(r["skull"]),
			            person_share=round(float(person), 3), skin_share=round(float((lab == SKIN).mean()), 3),
			            hair_share=round(float((lab == HAIR).mean()), 3),
			            kinds={"skin": int((kind == SKIN).sum()), "hair": int((kind == HAIR).sum()),
			                   "clothes": int((kind == CLOTHES).sum())},
			            parts={"unknown": int((part == UNKNOWN).sum()), "skull": int((part == SKULL).sum()),
			                   "ear": int((part == EAR).sum()), "cheek": int((part == CHEEK).sum()),
			                   "neck": int((part == NECK).sum())},
			            neck_v=round(float((r["neck"] - H / 2) / W), 5),
			            hair_light=None if r["hair_light"] is None else round(r["hair_light"], 1),
			            outline=os.path.join(own, f"outline_{it['name']}.npz"), mask=os.path.join(own, f"mask_{it['name']}.png"),
			            seconds=round(time.perf_counter() - t0, 3))
			if r["note"]:
				item["note"] = r["note"]
			if not item["ok"]:
				item["why"] = r["why"] or "no clear person was found in the picture"
		except Exception as e:
			item["why"] = f"{type(e).__name__}: {e}"
		res.append(item)
	json.dump(res, open(os.path.join(out, "segment.json"), "w"), indent=1)
	print(f"PROGRESS {len(items)} {len(items)} Outlines found", flush=True)
	print("outlines", sum(1 for i in res if i["ok"]), "of", len(res))


if __name__ == "__main__":
	main()
