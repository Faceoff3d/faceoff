# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off clean texture: what bake.py does beyond the plain projection when a texture quality is set
(system Python). See texture_quality.py for the settings and skin_mask.py, delight.py, texture_fill.py for
the steps. bake.py calls view_mask() once per photo and finish() once at the end.

The order of the steps in join():
  1 each photo's weight is its facing weight times its skin mask (view_mask), faded towards the edge of what it sees
  2 one gain per photo so the photos agree where they overlap
  3 each photo's lighting is estimated from the head's shape and divided out (delight.remove_lighting)
  4 what colour difference is left where photos meet is smoothed away (delight.match_views)
  5 cast shadows are taken out, the photos' colours are matched once more with the weights that leaves,
    shine is taken down, the photos are joined, left and right are evened out
    and the whole is brought back to the skin colour the photos themselves show (no step may tint it)
  6 skin no photo saw is copied from the mirror side, then filled: the old texture's detail in the skin tone of
    the photos around it; that tone is spread over the MESH, so it is the same on both sides of every UV seam.
    Parts of the old texture that were never painted (grey streaks at the back of a head) take the paint beside them
  7 the islands are grown into the unused texture
"""
import json
import os
import threading
import time

import numpy as np
from PIL import Image, ImageDraw

import delight as DL
import skin_mask as SM
import texture_fill as TF

F32 = np.float32
SOURCES = ("base", "photo", "mirror", "filled")
SOURCE_COLOURS = np.array([[90, 90, 90], [70, 170, 80], [70, 120, 220], [230, 170, 60]], np.uint8)
PNG = {"compress_level": 1}        # quick to write; the pictures are large and Blender reads them at once
HAIR_DARK = 0.45                   # of the skin's lightness (L*): darker than this is hair, a brow, a lash, a nostril
TINT_LIMITS = (0.2, 3.0)           # the old texture's tint towards the photos' skin, per channel
APPROX_AGREE = 0.25                # how well a photo without pins must lie on the pinned ones to be used (_lines_up)
_seconds = {"masks": 0.0}
_lock = threading.Lock()


def person_masks(q, meta, d, raster):
	"""The masks of all the photos at once, from colour models learnt for this person (skin_mask.person_masks):
	the fitted head says where in each photo the sure skin, the crown and the place where hair grows are.
	raster: bake.py's rasteriser. Returns {photo number: (mask at the working size, info)}; {} when the photos
	carry no face points (or OpenCV is missing), and each photo then gets the plain colour rule."""
	t0 = time.thread_time()
	try:
		pairs = {}
		for mv in meta["views"]:
			for l, v in mv.get("lm") or []:
				pairs.setdefault(int(l), int(v))
		if "X0" not in d or 10 not in pairs or 152 not in pairs or len(pairs) < 30 or SM._cv2() is None:
			return {}
		X0, tris = d["X0"], d["tris"]
		occ = tris[d["occluder"]]
		# the head's own measures: forehead top to chin, and where hair grows (above the hair line and behind it)
		face = float(X0[pairs[10], 2] - X0[pairs[152], 2])
		if face <= 0:
			return {}
		y10, z10 = X0[pairs[10], 1], X0[pairs[10], 2]
		crown = occ[(X0[occ, 2] > z10 + 0.065 * face).all(1)]
		grows = (X0[:, 2] - z10 - 0.03 * face + 0.6 * np.maximum(X0[:, 1] - y10 - 0.11 * face, 0)) > 0
		scalp = occ[grows[occ].all(1)]
		photos = []
		for i, mv in enumerate(meta["views"]):
			X, R, t, f = d[f"v{i}_X"], d[f"v{i}_R"], d[f"v{i}_t"], mv["f"]
			im = Image.open(mv["path"]).convert("RGB")
			iw, ih = im.size
			w = min(iw, SM.PERSON_WIDTH)
			h = max(1, int(round(ih * w / iw)))
			rgb = np.asarray(im.resize((w, h), Image.BILINEAR))
			Xc = X @ R.T + t
			z = Xc[:, 2]
			px = np.stack([f * Xc[:, 0] / z * w + w / 2, f * Xc[:, 1] / z * w + h / 2], 1)
			zbuf = raster(px[occ], (h, w), payload=z[occ])
			head = np.isfinite(zbuf)
			tol = 3 * meta["depth_tol"]

			def seen(lms):
				vs = np.array([pairs[k] for k in lms if k in pairs], int)
				if not len(vs):
					return np.zeros((0, 2))
				p = px[vs]
				xi, yi = np.clip(p[:, 0].astype(int), 0, w - 1), np.clip(p[:, 1].astype(int), 0, h - 1)
				ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h) & (z[vs] <= zbuf[yi, xi] + tol)
				return p[ok]

			def part(sub):
				zs = raster(px[sub], (h, w), payload=z[sub])
				return np.isfinite(zs) & (zs <= zbuf + tol)
			cm = f * w / float(np.median(z[list(pairs.values())])) * face / 18.0
			seeds = Image.new("L", (w, h), 0)
			dr, r = ImageDraw.Draw(seeds), max(1.0, 0.4 * cm)
			for x, y in seen(SM.SEEDS):
				dr.ellipse([x - r, y - r, x + r, y + r], fill=255)
			low = seen(SM.LOWER)
			lower = Image.new("L", (w, h), 0)
			if len(low) >= 3:
				ImageDraw.Draw(lower).polygon([tuple(map(float, p)) for p in SM.hull(low)], fill=255)
			keep = []
			for lms in SM.KEEP.values():
				kp = seen(lms)
				if len(kp) >= 3 and len(kp) > 0.6 * sum(k in pairs for k in lms):
					keep.append(SM.hull(kp))
			photos.append({"rgb": rgb, "head": head, "seeds": (np.asarray(seeds) > 0) & head,
			               "lower": SM._erode((np.asarray(lower) > 0) & head, max(1, int(round(0.5 * cm)))),
			               "crown": part(crown), "scalp": part(scalp), "keep": keep, "cm": cm,
			               "approx": bool(mv.get("approx")) or not mv.get("lm")})
		masks = SM.person_masks(photos, grow=q.get("mask_grow", 6))
		return {} if masks is None else dict(enumerate(masks))
	finally:
		with _lock:
			_seconds["masks"] += time.thread_time() - t0


def view_mask(q, mv, img, X, R, t, f, zbuf, depth_tol, person=None):
	"""The skin mask of one photo. A painted mask wins; else the mask made for this person from all the photos
	(person: this photo's entry of person_masks()); else the automatic mask of a photo without a face; else the
	plain colour rule. mv["lm"] holds pairs (MediaPipe point, mesh vertex) for this photo; mv["mask"] may name a
	mask file, with mv["mask_auto"] when Face-Off made it itself. Returns (mask (H, W), info)."""
	t0 = time.thread_time()       # this thread's own time: bake.py makes the masks of several photos side by side
	try:
		ih, iw = img.shape[:2]
		named = mv.get("mask") if mv.get("mask") and os.path.exists(mv["mask"]) else None
		override = named if named and not mv.get("mask_auto") else SM.painted(mv["path"])
		if override:
			return SM.photo_mask(img, override=override)
		if person is not None:
			m, info = person
			if m.shape != (ih, iw):
				m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((iw, ih), Image.BILINEAR), np.float32) / 255.0
			return m, dict(info)
		if named:
			return SM.photo_mask(img, override=named)
		pairs = dict((int(a), int(b)) for a, b in (mv.get("lm") or []))
		if not pairs:
			return np.ones((ih, iw), np.float32), {"source": "none", "skin_pct": 100.0}

		def project(lms):
			vs = [pairs[k] for k in lms if k in pairs]
			if not vs:
				return np.zeros((0, 2)), np.zeros(0, bool)
			Pc = X[vs] @ R.T + t
			px = np.stack([f * Pc[:, 0] / Pc[:, 2] * iw + iw / 2, f * Pc[:, 1] / Pc[:, 2] * iw + ih / 2], 1)
			xi, yi = np.clip(px[:, 0].astype(int), 0, iw - 1), np.clip(px[:, 1].astype(int), 0, ih - 1)
			inside = (px[:, 0] >= 0) & (px[:, 0] < iw) & (px[:, 1] >= 0) & (px[:, 1] < ih)
			return px, inside & (Pc[:, 2] <= zbuf[yi, xi] + 3 * depth_tol)

		px, vis = project(SM.INNER)
		face = px[vis]
		keep = []
		for name, lms in SM.KEEP.items():
			kp, kv = project(lms)
			if len(kp) >= 3 and kv.mean() > 0.6:       # a feature on the far side of a turned head is not in this photo
				keep.append(SM.hull(kp))
		return SM.photo_mask(img, face if len(face) >= 5 else None, keep, grow=q.get("mask_grow", 6), inside=np.isfinite(zbuf))
	finally:
		with _lock:
			_seconds["masks"] += time.thread_time() - t0


def detail_bands(img, qx, qy, sample):
	"""The photo's fine light and dark (three widths of it) at every texel: (N, 3). What two photos show of the
	same skin agrees in this whatever their lighting; see _lines_up. sample: bake.py's bilinear."""
	from scipy import ndimage
	lum = img @ np.array([0.299, 0.587, 0.114], F32)
	k = img.shape[1] / 1024.0
	out = []
	for fine, broad in ((1.5, 6.0), (3.0, 12.0), (6.0, 24.0)):
		band = ndimage.gaussian_filter(lum, fine * k) - ndimage.gaussian_filter(lum, broad * k)
		out.append(sample(band[..., None], qx, qy, F32)[:, 0])
	return np.stack(out, 1)


def _lines_up(bands, ws, approx, i):
	"""How well photo i, whose camera was placed from its outline, lies on the photos fitted by pins: the best
	correlation of their fine detail where both see the skin (about 0 when the camera is off by a centimetre,
	0.3 to 0.9 when it is right). None when they share too little skin to tell."""
	total = sum(w for w, a in zip(ws, approx) if not a)
	ref = sum(b * w[:, None] for b, w, a in zip(bands, ws, approx) if not a) / np.maximum(total, 1e-9)[:, None]
	both = (ws[i] > 0.3 * float(ws[i].max())) & (total > 0.2)
	if both.sum() < 500:
		return None
	weight = np.minimum(ws[i], total)[both].astype(np.float64)
	weight /= weight.sum()
	a, b = bands[i][both].astype(np.float64), ref[both].astype(np.float64)
	a -= weight @ a
	b -= weight @ b
	return float(np.max((weight @ (a * b)) / np.sqrt((weight @ (a * a)) * (weight @ (b * b)) + 1e-18)))


def _own(a):
	"""a as a float32 array this code may change in place: a itself when it already is one, else a copy."""
	if isinstance(a, np.ndarray) and a.dtype == F32 and a.flags.writeable and a.flags.c_contiguous:
		return a
	return np.array(a, F32)


def _r(x, n=2):
	return None if x is None else round(float(x), n)


def _dark(raw, raw_seen, proj, seen, feat=None):
	"""Share of the photo-covered skin that is hair-dark (far darker than the skin), before and after the masks.
	Brows, lashes, pupils and nostrils are dark by nature: with the fitted face points (feat: texels on or beside
	such a feature) they are counted apart, as feature_dark_pct, and hair_dark_pct is what is dark anywhere else.
	dark_pct is all of it together (what hair_dark_pct meant before the features were told apart)."""
	out = {}
	if seen.sum() < 100:
		return out
	ref = np.median(SM.rgb_to_lab(np.clip(proj[seen], 0, 1)), axis=0)

	def dark(colours):
		return SM.rgb_to_lab(np.clip(colours, 0, 1))[:, 0] < HAIR_DARK * ref[0]
	after = dark(proj[seen])
	plain = np.ones(int(seen.sum()), bool) if feat is None else ~feat[seen]
	n = max(len(after), 1)
	out["hair_dark_pct"] = round(float((after & plain).sum() / n * 100), 2)
	out["dark_pct"] = round(float(after.mean() * 100), 2)
	if feat is not None:
		out["feature_dark_pct"] = round(float((after & ~plain).sum() / n * 100), 2)
	if raw_seen.any():
		before = dark(raw[raw_seen])
		plain = np.ones(int(raw_seen.sum()), bool) if feat is None else ~feat[raw_seen]
		out["hair_dark_pct_before"] = round(float((before & plain).sum() / max(len(before), 1) * 100), 2)
	return out


def unpainted_base(H, W, ty, tx, base_t, scale=1.0, protect=None, most=0.3):
	"""Texels where the old texture was never painted: grey (no colour of its own) and lighter than hair, in a
	patch of some size, with the grey beside it (such a patch is streaked light and dark). A body texture often
	ends in such a band of grey streaks at the back of the head; tinted with the skin colour it becomes a pink
	strip. Skin, thin grey strands in painted hair and the features (protect: texels beside the eyes, brows, lips,
	nostrils) are not it. When more than `most` of the texels look like this the texture is simply grey (a
	statue, grey hair) and nothing is marked. Returns bool per texel."""
	from scipy import ndimage
	lab = SM.rgb_to_lab(np.clip(base_t, 0, 1))
	grey = (np.hypot(lab[:, 1], lab[:, 2]) < 8.0) & (lab[:, 0] > 20.0)       # not black: painted hair is
	light = grey & (lab[:, 0] > 28.0)
	if protect is not None:
		light &= ~protect
		grey &= ~protect
	none = np.zeros(len(ty), bool)
	if not light.any():
		return none
	r = max(1, int(round(3 * scale)))
	y0, y1 = max(int(ty[light].min()) - 13 * r, 0), min(int(ty[light].max()) + 13 * r + 1, H)
	x0, x1 = max(int(tx[light].min()) - 13 * r, 0), min(int(tx[light].max()) + 13 * r + 1, W)
	box = (ty >= y0) & (ty < y1) & (tx >= x0) & (tx < x1)
	im = np.zeros((y1 - y0, x1 - x0), bool)
	im[ty[light] - y0, tx[light] - x0] = True
	im = SM._dilate(SM._erode(im, r), r)                  # strands and specks go
	lab_, n = ndimage.label(im)
	if not n:
		return none
	area = np.bincount(lab_.ravel())
	big = area >= (24 * scale) ** 2
	big[0] = False
	# out over the patch's darker streaks: the grey joined to it, no further than a centimetre or so from it
	seed = big[lab_]
	near = np.zeros(im.shape, bool)
	near[ty[box][grey[box]] - y0, tx[box][grey[box]] - x0] = True
	near &= SM._dilate(seed, 12 * r)
	im = ndimage.binary_propagation(seed, structure=np.ones((3, 3), bool), mask=near | seed)
	im |= near & SM._dilate(im, 4 * r)                    # and the odd grey texel a darker streak cuts off from it
	out = none.copy()
	out[box] = grey[box] & im[ty[box] - y0, tx[box] - x0]
	return out if out.mean() <= most else none


def fill_unpainted(H, W, ty, tx, base_t, junk, scale=1.0):
	"""The old texture's colours with the unpainted texels (junk, bool per texel) given the paint nearest to them
	in the picture, lightly blurred so the copy leaves no streaks. Returns a new (N, 3) array."""
	from scipy import ndimage
	out = np.array(base_t, F32)
	if not junk.any():
		return out
	grow = int(0.1 * max(H, W)) + 2
	y0, y1 = max(int(ty[junk].min()) - grow, 0), min(int(ty[junk].max()) + grow + 1, H)
	x0, x1 = max(int(tx[junk].min()) - grow, 0), min(int(tx[junk].max()) + grow + 1, W)
	box = (ty >= y0) & (ty < y1) & (tx >= x0) & (tx < x1)
	by, bx = ty[box] - y0, tx[box] - x0
	known = np.zeros((y1 - y0, x1 - x0), bool)
	known[by, bx] = ~junk[box]
	if not known.any():
		return out
	# an unpainted band lies in painted hair: it takes the hair beside it, not the skin at its ends (which made it
	# a smooth brown strip with a skin-coloured line). Only when hair-dark paint is near, else any paint
	lab = SM.rgb_to_lab(np.clip(out[box], 0, 1))
	hair = np.zeros_like(known)
	hair[by, bx] = (~junk[box]) & (lab[:, 0] < 9.0) & (np.hypot(lab[:, 1], lab[:, 2]) < 22.0)
	if hair.sum() > 200:
		known = hair
	col = np.zeros(known.shape + (3,), F32)
	col[by, bx] = out[box]
	iy, ix = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
	col = col[iy, ix]
	sig = max(10.0 * scale, 0.8)
	soft = np.stack([ndimage.gaussian_filter(col[..., c], sig, mode="nearest") for c in range(3)], -1)
	# next to the fur the band takes the fur's own colour (the nearest painted texel, not blurred) and goes over into
	# the smooth fill within a few texels: a hard step to a flat colour reads as a jagged hairline. Painted texels
	# are never changed
	dist = ndimage.distance_transform_edt(~known)[by, bx]
	t = np.clip(1.0 - dist / max(6.0 * scale, 2.0), 0, 1)[:, None].astype(F32)
	fill = soft[by, bx] * (1 - t) + col[by, bx] * t
	out[junk] = fill[junk[box]]
	return out


def _blend(cols, ws):
	return (sum(c * w[:, None] for c, w in zip(cols, ws)) / np.maximum(sum(ws), 1e-9)[:, None]).astype(F32)


def _colour_field(grid, field, proj, cover, scale):
	"""The skin colour of the photos, known where they cover the skin and spread over the whole mesh (so it is the
	same on both sides of every UV seam). Two scales: a broad one from the skin well inside the photos, and a
	local one that follows the colour at the edge of the photos and dies away over a few centimetres, so a patch
	of beard shadow or a red cheek does not end in a line. Returns the colour per texel (N, 3)."""
	cb, _ = grid.blur(cover, np.ones(len(cover), F32), 12.0 * scale)
	inner = ((cover > 0.9) & (cb > 0.85)).astype(np.float64)       # well inside the photos, away from hair lines
	if inner.sum() < 100:
		inner = (cover > 0.5).astype(np.float64)
	colour, share, mean = field.gather(proj, inner)
	broad = TF.smooth_on_mesh(field.n, field.tris, colour, share ** 2, mean, smooth=0.3, prior_weight=0.003)
	colour, share, _ = field.gather(proj, cover > 0.9)
	local = TF.smooth_on_mesh(field.n, field.tris, colour, 30.0 * share, broad, smooth=1.0, prior_weight=0.05)
	return field.at_texels(local)


def _features(meta, X, tv, bw, reach=0.009, fade=None):
	"""Texels on or beside a feature that is dark by nature (brows, eyes, lips, nostrils): within `reach` metres of
	one of its fitted face points. The shadow test leaves them alone. None when no photo carries face points.
	fade=(full, none): floats instead, 1 to `full` metres from a point and 0 from `none` on."""
	from scipy.spatial import cKDTree
	wanted = set(k for ks in SM.KEEP.values() for k in ks)
	verts = sorted({int(v) for mv in meta["views"] for l, v in (mv.get("lm") or []) if int(l) in wanted})
	if len(verts) < 10:
		return None
	P = (X[tv] * bw[:, :, None]).sum(1)
	dist, _ = cKDTree(X[verts]).query(P, distance_upper_bound=fade[1] if fade else reach, workers=-1)
	if fade:
		return np.clip((fade[1] - np.minimum(dist, fade[1])) / (fade[1] - fade[0]), 0, 1).astype(F32)
	return np.isfinite(dist)


def _tinted(colours, tone, ref):
	"""The old texture's colours times the tint towards the photos' skin, black left black: where the tint
	lightens (a fair person on a darker head), what is far darker than the old texture's skin (painted hair, lashes)
	is not lightened with it, or it turns grey. ref: the old skin's brightness; colours (..., 3)."""
	out = colours * tone.astype(F32)
	up = np.where(tone > 1.0)[0]
	if len(up):
		k = np.clip((colours.mean(-1) / max(ref, 1e-4) - 0.2) / 0.25, 0, 1).astype(F32)
		for c in up:
			out[..., c] = colours[..., c] * (1 + (F32(tone[c]) - 1) * k)
	return out


def _base_skin(grid, base_t, strong, scale):
	"""Where the old texture shows skin, 0..1 per texel: its colour is near the colour it has under the photos'
	skin (the face). Painted hair, a painted collar or an eye are far from it; skin of another shade, stubble or a
	shaved scalp are not. Smoothed a little, so single strands do not flicker in and out."""
	if strong.sum() < 500:
		return np.ones(len(base_t), F32)
	lab = SM.rgb_to_lab(np.clip(base_t, 0, 1))
	ref = np.median(lab[strong], axis=0)
	far = np.linalg.norm(lab - ref, axis=1)
	far = np.maximum(far, 60.0 * np.clip(0.55 - lab[:, 0] / max(float(ref[0]), 1.0), 0, 1) / 0.15)      # far darker than the skin
	k = np.clip((40.0 - far) / 14.0, 0, 1).astype(F32)
	k = grid.blur(k, np.ones(len(k), F32), 11.0 * scale)[0]
	return np.clip(k * 1.6 - 0.3, 0, 1).astype(F32)


def _skin_weight(base_t, skin_like, strong):
	"""Which texels say what the old texture's broad skin colour is (0..1): its skin, not the hair painted beside it.
	With the hair counted in, skin next to it stood far above its "broad" colour, and the fill made a bright cream rim
	round every painted hair line."""
	lum = base_t.mean(1)
	ref = strong if strong.sum() > 500 else skin_like > 0.5
	if ref.sum() < 500:
		return np.ones(len(base_t), F32)
	w = np.where(lum > 0.6 * np.median(lum[ref]), skin_like, 0).astype(F32)
	return w if w.sum() > 500 else np.ones(len(base_t), F32)


def _region_fade(d, tris, tv, bw, n_verts, rings=4):
	"""1 inside the fitted region, falling smoothly to 0 where it ends (the neck), per texel: the photos and the
	fill fade into the old texture there. It reaches 0 exactly at the last baked triangles, whatever the mesh."""
	a = np.clip((d["fade"] - 0.5) / 0.5, 0, 1)
	outside = np.ones(len(tris), bool)
	outside[d["bake_tri"]] = False
	edge = np.zeros(n_verts, bool)
	edge[np.unique(tris[outside])] = True        # vertices that touch a triangle the bake leaves alone
	e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
	ring = np.where(edge, 0, rings).astype(float)
	for _ in range(rings):
		m = ring.copy()
		np.minimum.at(m, e[:, 0], ring[e[:, 1]] + 1)
		np.minimum.at(m, e[:, 1], ring[e[:, 0]] + 1)
		ring = m
	a = np.minimum(a, ring / rings)
	a = a * a * (3 - 2 * a)
	return (a[tv] * bw).sum(1).astype(F32)


def _drop_specks(H, W, ty, tx, cover, share=0.05):
	"""Cover with small stray patches removed: a photo patch much smaller than the main one (a bit of ear or neck
	seen through the hair) only makes a blotch."""
	from scipy import ndimage
	im = np.zeros((H, W), bool)
	im[ty, tx] = cover > 0.5
	lab, n = ndimage.label(im)
	if n < 2:
		return cover
	area = np.bincount(lab.ravel())
	area[0] = 0
	small = area < share * area.max()
	small[0] = False
	return np.where(small[lab[ty, tx]], 0, cover).astype(cover.dtype)


# The skin round the eyes and beside the nose. A lamp from above leaves the eye sockets and the sides of the nose in a
# shadow that the lighting removal only half takes out, and the shadow test keeps its hands off everything near a
# feature. What was left read as grey-green or blue rings, black sockets and pale streaks, and on an eye that shuts
# it is the first thing seen. So the broad colour there is held near the colour of the face's plain skin: what is
# within the allowance stays as it is, of what goes beyond it a share is kept, and the fine detail is untouched.
EYE_POINTS = SM.KEEP["eye_a"] + SM.KEEP["eye_b"]
NOSE_POINTS = [168, 6, 197, 195, 5, 4]
SOCKET_REACH = (0.022, 0.036)           # metres from an eye or nose point: in full to here, not at all from here
SOCKET_BELOW = np.array([7.0, 0.0, 0.5], np.float32)     # CIE L*a*b*: how far under the face's skin it may be ...
SOCKET_ABOVE = np.array([4.0, 4.0, 3.0], np.float32)     # ... and how far over it (lids and nose sides are redder)
SOCKET_KEEP = 0.15                      # the share kept of what goes beyond that
SOCKET_BELOW_NOSE = 3.0                 # L* allowed under the face's skin just under the nose
SOCKET_HUE = 70                         # the percentile of the face skin's a* and b* that is taken as its hue


def even_features(grid, meta, X, tv, bw, col, cover, scale):
	"""col (N, 3) with the broad colour round the eyes and the nose brought near the face's skin colour, and the
	share of the texels changed by more than a shade (0 when the photos carry no face points)."""
	from scipy.spatial import cKDTree
	pairs = {}
	for mv in meta["views"]:
		for l, v in mv.get("lm") or []:
			pairs.setdefault(int(l), int(v))
	P = (X[tv] * bw[:, :, None]).sum(1)

	def dist(points, far=0.05):
		verts = [pairs[k] for k in points if k in pairs]
		if not verts:
			return np.full(len(P), far, F32)
		return np.minimum(cKDTree(X[verts]).query(P, distance_upper_bound=far, workers=-1)[0], far).astype(F32)
	eyes, nose = dist(EYE_POINTS), dist(EYE_POINTS + NOSE_POINTS)
	region = np.clip((SOCKET_REACH[1] - nose) / (SOCKET_REACH[1] - SOCKET_REACH[0]), 0, 1)

	def area_dist(loop, far=0.05, flat=False):
		"""To the area a closed loop of face points goes round (its outline, and lines across it from one side to
		the other): to the points alone, round dots stood out of the result and a wide margin was needed. flat: as seen from the
		front, whatever the depth."""
		if any(k not in pairs for k in loop):
			return dist(loop, far)
		at = (lambda v: v[..., [0, 2]]) if flat else (lambda v: v)
		ring = X[[pairs[k] for k in loop]]
		# (both loops used here run out along one side and back along the other, so opposite points face each other)
		rows = [ring] + [ring + f * (ring[::-1] - ring) for f in (0.25, 0.5)]
		a, b = np.concatenate(rows), np.concatenate([np.roll(v, -1, axis=0) for v in rows])
		line = (a[:, None] + (b - a)[:, None] * np.linspace(0, 1, 12)[None, :, None]).reshape(-1, 3)
		return np.minimum(cKDTree(at(line)).query(at(P), distance_upper_bound=far, workers=-1)[0], far).astype(F32)
	# eyes, brows, lips and nostrils are dark, white or red by nature: left alone, and not counted into the broad colour
	# (a brow given the skin's hue at its own darkness came out orange; the painted iris and lashes, lifted towards the
	# skin's lightness, showed as a pale patch on a shut lid, and a face tracker read the eye as half open)
	own = np.ones(len(P), F32)
	for d_, clear, full in ((area_dist(SM.KEEP["brow_a"]), 0.0015, 0.0035), (area_dist(SM.KEEP["brow_b"]), 0.0015, 0.0035),
	                        (area_dist(SM.KEEP["lips"]), 0.0015, 0.004), (dist([97, 99, 326, 328]), 0.001, 0.003)):
		own *= np.clip((d_ - clear) / (full - clear), 0, 1).astype(F32)      # (the last: the nostrils)
	# the eye openings and all that lies behind them: the lids' inner sides fold out from there as an eye shuts
	beside = np.clip((0.022 - eyes) / 0.006, 0, 1).astype(F32)               # (not the back of the head behind them)
	for loop in (SM.KEEP["eye_a"], SM.KEEP["eye_b"]):
		own *= 1.0 - beside * np.clip((0.0025 - area_dist(loop, flat=True)) / 0.002, 0, 1).astype(F32)
	seen = (own > 0.99) & (eyes > 0.004) & (cover > 0.5)      # (nearer the eye points: the eye itself and its lashes)
	skin = seen & (dist(SM.INNER) < 0.008)
	if len(pairs) < 30 or skin.sum() < 500:
		return col, 0.0
	face = SM.rgb_to_lab(np.clip(col[skin], 0, 1))
	ref = np.median(face, axis=0)
	# the hue from the warmer part of the face: what is left of shadows on it pulls its middle towards grey-green
	ref[1:] = np.percentile(face[:, 1:], SOCKET_HUE, axis=0)
	# the skin under the nose is as light as the face's (a shadow there is all shadow), an eye socket's is darker
	away = np.clip((0.016 - dist([2, 164])) / 0.008, 0, 1).astype(F32)       # 1 under the nose, 0 from 16 mm off it
	below = np.tile(SOCKET_BELOW, (len(P), 1))
	below[:, 0] += (SOCKET_BELOW_NOSE - SOCKET_BELOW[0]) * away
	out = col
	skin_rgb = np.clip(SM.lab_to_rgb(ref), 0, 1).astype(F32)
	# twice, the second time over its own result: a narrow grey shadow is greyer (and darker) than its broad colour.
	# Elsewhere the second time moves the hue alone, or the eye sockets came out too light on fair faces
	for again in (False, True):
		broad, stood = grid.blur(out, seen.astype(F32), 4.0 * scale)
		broad = np.clip(broad, 1e-3, 1).astype(F32)
		dev = SM.rgb_to_lab(broad) - ref
		held = np.where(dev < -below, -below + (dev + below) * SOCKET_KEEP, dev)
		held = np.where(dev > SOCKET_ABOVE, SOCKET_ABOVE + (dev - SOCKET_ABOVE) * SOCKET_KEEP, held)
		if again:
			held[:, 0] = dev[:, 0] + (held[:, 0] - dev[:, 0]) * away
		gain = np.clip(SM.lab_to_rgb(ref + held) / broad, 0.6, 2.5)
		w = (region * own * np.clip(stood * 10.0, 0, 1))[:, None].astype(F32)
		lifted = np.clip(out * (1.0 + (gain - 1.0) * w), 0, 1)
		# a shadow is brought up to the skin, never past it: eye white left beside a lid, multiplied by its dark
		# surroundings' gain, stood out white on the shut lid
		out = np.minimum(lifted, np.maximum(out, skin_rgb)).astype(F32)
	return out, float((np.abs(out - col).max(1) > 0.02).mean())


def join(q, meta, d, per_view, tsel, bw, ty, tx, H, W, base_a, has_base, progress=None):
	"""Join the photos' colours into the texture with the clean-up steps that are on.
	per_view: list of dictionaries per photo with w (weight, masked), w_raw (weight before the skin mask),
	col (colour), fe (how squarely the photo sees each texel, times its edge fade).
	Returns a dictionary: out (H, W, 3), alpha (H, W), photo (the lit copy or None), sources (H, W) uint8, tone,
	gains, report (numbers), maps (arrays for <texture>_maps.npz or None), weights (per photo, as used)."""
	t0 = time.time()
	rep, secs = {}, {"masks": round(_seconds["masks"], 1)}
	say = progress or (lambda *_: None)
	N, V = len(ty), len(per_view)
	scale = (W * H) ** 0.5 / 2048.0
	grid = TF.Grid(ty, tx, H, W, step=max(2, int(round(4 * scale))))
	ones = np.ones(N, F32)
	ws = [np.asarray(v["w"], F32) for v in per_view]
	wr = [np.asarray(v["w_raw"], F32) for v in per_view]
	# the colours are taken OUT of per_view and changed in place below: held twice they are the largest thing in
	# memory at 4096 with seven photos
	cols = [_own(v.pop("col")) for v in per_view]
	tone_ref = DL.photo_tone(cols, ws)       # the skin colour as the photos show it, before anything is changed
	tris = d["tris"]
	tv = tris[tsel]
	bw = np.asarray(bw, F32)
	n_verts = len(d["v0_X"])
	# broad colour is worked out on the mesh, not in the picture; only on the vertices the bake's triangles use
	# (the head may be part of a whole body)
	mesh_verts = np.unique(tris)
	to_mesh = np.zeros(n_verts, np.int64)
	to_mesh[mesh_verts] = np.arange(len(mesh_verts))
	field = TF.MeshField(len(mesh_verts), to_mesh[tris], to_mesh[tv], bw)
	rep["masked_pct"] = [round(float(100 * (1 - w.sum() / max(float(r.sum()), 1e-9))), 1) for w, r in zip(ws, wr)]
	# a camera placed from the outline alone can be centimetres off, and its photo then paints a second ear beside
	# the first: such a photo counts only when its detail lies on the pinned photos'
	approx = [bool(mv.get("approx")) for mv in meta["views"]]
	bands = [v.pop("band", None) for v in per_view]
	if any(approx) and not all(approx) and all(b is not None for b in bands):
		left = []
		rep["approx_photos"] = []
		for i, mv in enumerate(meta["views"]):
			if not approx[i]:
				continue
			fit = _lines_up(bands, ws, approx, i) if ws[i].sum() > 0 else None
			used = fit is not None and fit >= APPROX_AGREE
			rep["approx_photos"].append({"name": mv["name"], "agreement": _r(fit), "used": used})
			if not used:
				left.append(i)
		for i in left:
			ws[i] = np.zeros(N, F32)
		if left:
			names = ", ".join(meta["views"][i]["name"] for i in left)
			rep["note"] = (f"Left out of the texture: {names}. Without pins the camera could not be checked against the "
			               "other photos; add pins to a photo to use it.")
	del bands
	if meta.get("winner_only") and V > 1:       # P1-12, angle strictness 100: only the photo that sees a texel best
		win = np.argmax(np.stack(ws), axis=0)
		ws = [np.where(win == i, w, 0).astype(F32) for i, w in enumerate(ws)]
	# 2 one gain per photo
	eq_b, eq_c = meta.get("eq_brightness", meta["equalise"]), meta.get("eq_colour", meta["equalise"])
	gains = np.ones((V, 3))
	if q.get("colour_match", 0) > 0:
		gains = DL.gain_compensation(cols, ws)
	elif eq_b or eq_c:
		ref = int(np.argmax([w.sum() for w in ws]))
		for i in range(V):
			both = (ws[i] > 0.15) & (ws[ref] > 0.15)
			if i != ref and both.sum() > 200:
				g = np.clip(cols[ref][both].mean(0) / np.maximum(cols[i][both].mean(0), 1e-4), 0.5, 2.0)
				if eq_b != eq_c:
					lum = float(g @ DL.LUMA)
					g = np.full(3, lum) if eq_b else g / max(lum, 1e-4)
				gains[i] = g
	for c, g in zip(cols, gains):
		c *= g.astype(F32)
	raw_seen = sum(wr) > 1e-6
	raw = _blend(cols, wr)
	# 1 soft joins: a photo's share fades out towards the edge of what it sees
	if q.get("soft_joins"):
		for i, w in enumerate(ws):
			if w.sum() > 0:
				wb, _ = grid.blur(w, ones, 14.0 * scale)
				ws[i] = (w * np.clip(2.2 * wb / np.maximum(w, 1e-6) - 1.0, 0, 1)).astype(F32)
	if V > 1:
		rep["handover_dE_before"] = _r(DL.handover_step(grid, cols, ws, 16.0 * scale))
	# 3 lighting
	nrm = ao = None
	Xn = d["v0_X"]
	t1 = time.time()
	if q.get("delight", 0) > 0 or q.get("maps"):
		vn = DL.vertex_normals(Xn, tris)
		nrm = (vn[tv] * bw[:, :, None]).sum(1)
		nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1)[:, None], 1e-9)).astype(F32)
		ao = (DL.ambient_occlusion(Xn, tris)[tv] * bw).sum(1).astype(F32)
	lights = [None] * V
	divided = None
	if q.get("delight", 0) > 0:
		say(0.905, "Making the texture: taking the lighting out")
		cols, lights, divided = DL.remove_lighting(cols, ws, nrm, ao, q["delight"])
	secs["delight"] = time.time() - t1
	# 4 colour match
	t1 = time.time()
	say(0.92, "Making the texture: matching the photos' colours")
	if q.get("colour_match", 0) > 0 and V > 1:
		cols = DL.match_views(field, cols, ws, q["colour_match"])
		if not q.get("shadows", 0) > 0:        # with shadow removal on it is measured after that, once
			rep["handover_dE"] = _r(DL.handover_step(grid, cols, ws, 16.0 * scale))
	elif V > 1:
		rep["handover_dE"] = _r(DL.handover_step(grid, cols, ws, 16.0 * scale)) if q.get("delight", 0) > 0 else rep["handover_dE_before"]
	secs["match"] = round(time.time() - t1, 1)
	# 5 shadows, shine, join, left and right
	t1 = time.time()
	feat = _features(meta, Xn, tv, bw)        # texels beside the eyes, brows, lips and nostrils (None without face points)
	if q.get("shadows", 0) > 0:
		say(0.925, "Making the texture: taking cast shadows out")
		ws0 = ws
		ws, shadow = DL.damp_shadows(grid, field, cols, ws, _features(meta, Xn, tv, bw, fade=(0.006, 0.018)),
		                             q["shadows"], sigma=3.0 * scale)
		had = sum(ws0) > 1e-6
		rep["shadow_pct"] = round(float((shadow[had] > 0.5).mean() * 100), 1) if had.any() else 0.0
		if V > 1:
			# matched again with the weights the join will use: where the shadow test took a photo out, the others no
			# longer have to meet its colour, and what the first rounds left between them closes (with three photos of
			# unlike lighting they had not: the step where they hand over stayed visible)
			if q.get("colour_match", 0) > 0:
				cols = DL.match_views(field, cols, ws, q["colour_match"])
			rep["handover_dE"] = _r(DL.handover_step(grid, cols, ws, 16.0 * scale))
	shine = np.zeros(N, F32)
	if q.get("shine"):
		ws, shine = DL.damp_highlights(cols, ws)
	wsum = sum(ws)
	proj = _blend(cols, ws)
	proj_lit = None
	if q.get("photo_copy"):       # the same join with each photo's lighting put back
		proj_lit = proj if divided is None else _blend([c * s_ for c, s_ in zip(cols, divided)], ws)
	del divided
	best = np.zeros(N, F32)
	for v, w, r in zip(per_view, ws, wr):
		best = np.maximum(best, np.where(w > 0, v["fe"] * np.clip(w / np.maximum(r, 1e-9), 0, 1), 0))
	cover = np.clip((best - meta["min_facing"]) / 0.2, 0, 1).astype(F32)
	cover[wsum <= 1e-9] = 0
	cb, _ = grid.blur(cover, ones, max(meta.get("feather", 10), 1) * scale)
	cover = np.minimum(cover, np.clip(cb * 2 - 1, 0, 1)).astype(F32)       # feathered, never beyond what was seen
	if q.get("skin_only"):
		# no thin strips: a tongue of photo down the neck or behind the ear is mostly the edge of the mask
		cb, _ = grid.blur(cover, ones, 24.0 * scale)
		cover = np.minimum(cover, np.clip(cb * 2.2 - 0.6, 0, 1)).astype(F32)
		cover = _drop_specks(H, W, ty, tx, cover)
		inside = cover > 0.5
		if feat is not None and inside.sum() > 100:
			# hair that came through the masks all the same: skin a photo shows hair-dark, away from the features that
			# are dark by nature, is not taken from the photo (the mirror side or the fill takes over)
			L_ref = float(np.median(SM.rgb_to_lab(np.clip(proj[inside], 0, 1))[:, 0]))
			hair = ((SM.rgb_to_lab(np.clip(proj, 0, 1))[:, 0] < HAIR_DARK * L_ref) & ~feat & (cover > 0)).astype(F32)
			rep["hair_removed_texels"] = int(hair.sum())
			if hair.any():
				hb, _ = grid.blur(hair, ones, 2.0 * scale)
				cover = (cover * (1 - np.clip(np.maximum(hair, hb * 3), 0, 1))).astype(F32)
	seen0 = cover > 0.5
	rep["covered_by_photos_pct"] = round(float(seen0.mean() * 100), 1)
	rep.update(_dark(raw, raw_seen, proj, seen0, feat))
	mode = q.get("fill_mode", "base")
	idx = ok = vmirror = vok = None
	if "X0" in d and (mode == "mirror" or q.get("delight", 0) > 0):
		say(0.935, "Making the texture: finding the mirror image")
		P0 = (d["X0"][tv] * bw[:, :, None]).sum(1)
		idx, ok = TF.mirror_map(P0)
		if ok.mean() < 0.6:      # not a symmetric head
			idx = ok = None
		else:
			vmirror, vok = TF.vertex_mirror(d["X0"][mesh_verts], field.tris)
			centre = 0.5 * (P0[:, 0].min() + P0[:, 0].max())
			near_mid = np.abs(P0[:, 0] - centre) < 0.003
		rep["mirror_pairs_pct"] = round(float(ok.mean() * 100), 1) if ok is not None else 0.0
	if vmirror is not None:
		rep["cheek_asymmetry_before"] = _r(DL.asymmetry(field, raw, np.where(raw_seen, cover, 0), vmirror, vok), 4)
	if q.get("delight", 0) > 0:
		proj = DL.even_sides(field, proj, cover, vmirror, vok, q["delight"], q.get("flatten", 0.3)).astype(F32)
	if vmirror is not None:
		rep["cheek_asymmetry"] = _r(DL.asymmetry(field, proj, cover, vmirror, vok), 4)
	# the overall skin colour is the photos' own: whatever the steps above did to it (gains that lean to one
	# channel, lighting taken out with a tint) is put right with one gain per channel; brightness is not touched
	tone_fix = DL.tone_gain(proj, cover, tone_ref)
	if tone_fix is not None:
		rep["tone_gain"] = [round(float(x), 3) for x in tone_fix["gain"]]
		rep["tone_dE_before"] = _r(tone_fix["dE"])
		rep["photo_skin_rgb"] = [round(float(x), 4) for x in tone_fix["target"]]
		same = proj_lit is proj
		proj = (proj * tone_fix["gain"].astype(F32)).astype(F32)
		if proj_lit is not None:
			proj_lit = proj if same else (proj_lit * tone_fix["gain"].astype(F32)).astype(F32)
	if q.get("delight", 0) > 0:        # round the eyes and beside the nose: what shadow and tint is left there
		proj, share = even_features(grid, meta, Xn, tv, bw, proj, cover, scale)
		rep["socket_evened_pct"] = round(share * 100, 1)
	secs["delight"] = round(secs["delight"] + time.time() - t1, 1)
	# 6 gaps
	t1 = time.time()
	say(0.95, "Making the texture: filling the gaps")
	from_mirror = np.zeros(N, F32)
	if mode == "mirror" and idx is not None:
		good = ok & ~near_mid & (best[idx] > q.get("mirror_min_facing", 0.4))
		c2 = (np.where(good, cover[idx], 0.0) * (1 - cover)).astype(F32)
		c2 = np.minimum(c2, np.clip(grid.blur(c2, ones, 10.0 * scale)[0] * 2.5 - 1, 0, 1))      # no thin slivers
		tot = np.maximum(cover + c2, 1e-9)
		proj = ((proj * cover[:, None] + proj[idx] * c2[:, None]) / tot[:, None]).astype(F32)
		if proj_lit is not None:
			proj_lit = ((proj_lit * cover[:, None] + proj_lit[idx] * c2[:, None]) / tot[:, None]).astype(F32)
		from_mirror = c2.astype(F32)
		cover = np.clip(cover + c2, 0, 1).astype(F32)
	rep["mirror_filled_texels"] = int(((from_mirror > 0.5) & ~seen0).sum())
	base_t = base_a[ty, tx].astype(F32) if has_base else np.ones((N, 3), F32)
	if has_base and mode in ("nearby", "mirror"):
		junk = unpainted_base(H, W, ty, tx, base_t, scale, feat)
		rep["base_unpainted_pct"] = round(float(junk.mean() * 100), 2)
		if junk.any():
			base_t = fill_unpainted(H, W, ty, tx, base_t, junk, scale)
	strong = cover > 0.9
	fade = d["fade"] if "fade" in d else None
	a_fade = _region_fade(d, tris, tv, bw, n_verts) if fade is not None else ones
	filled = mode in ("nearby", "mirror")
	a_tex = cover * a_fade if filled else cover
	base_low = None
	# what the old texture shows that is not skin (painted hair, a collar) is not given the skin's colour
	skin_like = _base_skin(grid, base_t, strong, scale) if (has_base and filled) else ones
	a_fill = (a_fade * skin_like).astype(F32)
	# the old texture is tinted to the photos' skin: the colour it has where the made texture hands over to it (the
	# neck), so the body goes on in the face's colour. The limits are wide on purpose: a very dark or very fair
	# person on a middle-toned head needs a tint far from 1, and a narrow limit left a light neck under a dark face
	tone = np.ones(3)
	ref = 1.0                   # the old texture's skin brightness (_tinted)
	if meta["match_base"] and strong.sum() > 500 and mode != "off":
		at = strong
		if has_base and filled:
			handover = (a_fade < 0.5) & (skin_like > 0.5)
			if handover.sum() > 500:
				at = handover
		tone = proj[strong].mean(0) / np.maximum(base_t[at].mean(0), 1e-4)
		if has_base:
			tone = np.clip(tone, TINT_LIMITS[0], TINT_LIMITS[1])
			ref = float(np.median(base_t[at].mean(1)))

	def compose(colours):
		"""The texel colours: the photos where they cover, the fill elsewhere. Returns (texels, fill, the photos'
		colours as joined).
		The fill is the old texture's detail (the old texture over its own broad colour) in the photos' skin
		colour; towards the end of the fitted region it goes over into the plainly tinted old texture."""
		nonlocal base_low
		if filled:
			skin = _colour_field(grid, field, colours, cover, scale)
			if has_base:
				if base_low is None:        # the old texture's broad colour, on the mesh (the same across seams)
					base_low = np.maximum(field.at_texels(field.low(base_t, _skin_weight(base_t, skin_like, strong), smooth=2.0)[0]), 0.02)
				det = float(q.get("detail", 1.0))
				grain = (base_t / base_low) ** det if det > 0 else 1.0
				fill = skin * grain * a_fill[:, None] + _tinted(base_t, tone, ref) * (1 - a_fill[:, None])
			else:
				fill = skin
			# the join: what difference is left between the photos and the fill where they meet is taken out of
			# the photos' side, fading away inwards over a centimetre or two (a membrane, as in a Poisson join)
			edge_w = 4 * a_tex * (1 - a_tex)
			if edge_w.sum() > 10:
				diff, share, _ = field.gather(fill - colours, edge_w)
				off = TF.smooth_on_mesh(field.n, field.tris, diff, 200.0 * share, np.zeros(3), smooth=0.3, prior_weight=0.05)
				colours = colours + field.at_texels(off)
		else:
			fill = _tinted(base_t, tone, ref)
		return (colours * a_tex[:, None] + fill * (1 - a_tex[:, None])).astype(F32), fill, colours

	texel, fill, joined = compose(proj)
	border = (a_tex > 0.2) & (a_tex < 0.8)
	if border.sum() > 200:        # the colour step where the photos end, against the plain tinted texture and as made
		for key, c_, f_ in (("border_step_dE_before", proj, _tinted(base_t, tone, ref)), ("border_step_dE", joined, fill)):
			inside_c = grid.blur(c_, a_tex, 4.0 * scale)[0]
			outside_c = grid.blur(f_, 1 - a_tex, 4.0 * scale)[0]
			rep[key] = _r(SM.delta_e(np.clip(inside_c[border], 0, 1), np.clip(outside_c[border], 0, 1)).mean())
	# 7 seams (found here: the old texture's own seam step is measured before the old texture is given up)
	pairs = TF.seam_pairs(tris, d["tri_uv"], only=d["bake_tri"])
	seam_base = _r(TF.seam_step(base_a, pairs)) if (has_base and filled) else None
	# the old texture's array becomes the new picture (tinted in place): at 4096 a copy is 200 MB.
	# join() therefore changes base_a; its caller must not use it afterwards
	out = _own(base_a)
	del base_a
	if has_base and mode != "off":
		for r0 in range(0, H, 512):      # in strips: a whole second picture is 200 MB at 4096
			out[r0:r0 + 512] = _tinted(out[r0:r0 + 512], tone, ref)
		np.clip(out, 0, 1, out=out)
	if not has_base and filled:
		out[...] = np.clip(tone, 0, 1)
	out[ty, tx] = texel
	photo = None
	if proj_lit is not None:
		photo = out.copy()
		photo[ty, tx] = compose(proj_lit)[0]
	alpha = np.zeros((H, W), F32)
	alpha[ty, tx] = a_tex
	label = np.zeros(N, np.uint8)
	if filled:
		label[:] = 3
	label[(from_mirror > 0.5) & (a_tex > 0.5)] = 2
	label[seen0 & (a_tex > 0.5)] = 1
	sources = np.zeros((H, W), np.uint8)
	sources[ty, tx] = label
	rep["source_pct"] = {name: round(float((label == k).mean() * 100), 1) for k, name in enumerate(SOURCES)}
	rep["filled_pct"] = rep["source_pct"]["filled"]
	rep["uncovered_pct"] = rep["source_pct"]["base"]
	rep["largest_gap_texels"] = TF.largest_gap(H, W, ty, tx, label != 1)
	# 7 seams and padding
	rep["seams"] = int(len(pairs))
	if filled and q.get("even_seams"):       # skin on both sides of a seam is brought to one colour
		sk = np.zeros((H, W), bool)
		sk[ty, tx] = (skin_like > 0.5) | (a_tex > 0.5)
		rep["seam_step_dE_before"] = _r(TF.seam_step(out, pairs))
		rep["seams_evened"] = TF.equalise_seams(out, pairs, 10.0 * scale, sk, also=[photo] if photo is not None else [])
		np.clip(out, 0, 1, out=out)
	rep["seam_step_dE"] = _r(TF.seam_step(out, pairs))
	if has_base and filled:      # on skin only: painted hair is never even across a seam, in the old texture or the new
		sk = np.zeros((H, W), bool)
		sk[ty, tx] = (skin_like > 0.5) | (a_tex > 0.5)
		rep["seam_step_skin_dE"] = _r(TF.seam_step(out, pairs, only=sk))
		rep["seam_step_base_dE"] = seam_base
		rep["base_not_skin_pct"] = round(float((skin_like < 0.5).mean() * 100), 1)
	pad = int(round(q.get("pad", 0) * scale))
	if pad > 0 and "used" in d:
		out, n = TF.pad_islands(out, d["used"], pad, also=[photo] if photo is not None else [], in_place=True)
		rep["pad_px"] = pad
		rep["padded_texels"] = n
	secs["fill"] = round(time.time() - t1, 1)
	maps = None
	if q.get("maps") and nrm is not None:
		maps = _maps(meta, d, tsel, tv, ty, tx, H, W, nrm, ao, label, ws, shine, Xn)
	rep["clean_seconds"] = round(time.time() - t0, 1)
	rep["seconds"] = secs
	return {"out": out, "alpha": alpha, "photo": photo, "sources": sources, "tone": tone, "gains": gains, "report": rep,
	        "maps": maps, "weights": ws, "lights": lights}


def _maps(meta, d, tsel, tv, ty, tx, H, W, nrm, ao, label, ws, shine, Xn):
	"""What the game texture (gametex.py) and the extra maps (detail_maps.py) are made from, per texel."""
	tris, tri_uv = d["tris"], d["tri_uv"]
	a, b, c = Xn[tris[:, 0]], Xn[tris[:, 1]], Xn[tris[:, 2]]
	area3 = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
	px = tri_uv * np.array([W, H])
	e1, e2 = px[:, 1] - px[:, 0], px[:, 2] - px[:, 0]
	area_px = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
	metres = np.sqrt(area3 / np.maximum(area_px, 1e-9))        # the size of one texel on the head, per triangle
	# where the face points are in the texture
	vert_px = {}
	bt = d["bake_tri"]
	uvp = np.stack([tri_uv[bt][..., 0] * W, (1 - tri_uv[bt][..., 1]) * H], -1)
	for k in range(3):
		for v, p in zip(tris[bt, k], uvp[:, k]):
			vert_px[int(v)] = p
	lm = {}
	for mv in meta["views"]:
		for l, v in mv.get("lm") or []:
			if int(v) in vert_px:
				lm.setdefault(int(l), vert_px[int(v)])
	lm_px = np.array([[k, p[0], p[1]] for k, p in sorted(lm.items())], np.float32).reshape(-1, 3)
	return {"ty": ty.astype(np.int32), "tx": tx.astype(np.int32), "size": np.array([W, H]),
	        "normal": np.clip(np.round(nrm * 127), -127, 127).astype(np.int8),
	        "ao": np.clip(np.round(ao * 255), 0, 255).astype(np.uint8), "source": label,
	        "photos": sum((w > 0.05).astype(np.uint8) for w in ws).astype(np.uint8),
	        "shine": np.clip(np.round(shine * 255), 0, 255).astype(np.uint8),
	        "metres": metres[tsel].astype(np.float32), "lm_px": lm_px}


def finish(q, meta, d, per_view, mask_info, tsel, bw, ty, tx, H, W, base_a, has_base, out_path, progress=None):
	"""Join, save the pictures and the report beside out_path, and return the report (bake.py prints it)."""
	r = join(q, meta, d, per_view, tsel, bw, ty, tx, H, W, base_a, has_base, progress)
	if progress:
		progress(0.97, "Making the texture: saving the picture")
	stem = out_path[:-4] if out_path.lower().endswith(".png") else out_path

	def save(img, path):
		Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path, **PNG)
	save(r["out"], out_path)
	Image.fromarray((r["alpha"] * 255).astype(np.uint8)).save(stem + "_coverage.png", **PNG)
	# covered_pct keeps its old meaning (the share of the head's skin that is no longer the old texture);
	# covered_by_photos_pct is the share a photo shows directly
	rep = {"texels": int(len(ty)), "covered_pct": round(100.0 - r["report"]["source_pct"]["base"], 1)}
	wsum = max(float(sum(w.sum() for w in r["weights"])), 1e-9)
	rep["views"] = []
	for i, mv in enumerate(meta["views"]):
		one = {"name": mv["name"], "share_pct": round(float(r["weights"][i].sum() / wsum * 100), 1),
		       "gain": np.round(r["gains"][i], 3).tolist(), "masked_pct": r["report"]["masked_pct"][i]}
		if r["lights"][i]:
			one["light"] = {k: r["lights"][i][k] for k in ("direction", "strength")}
			if meta.get("light_spheres", True):       # a small lit ball per photo, for a look at the light found
				Image.fromarray(DL.light_sphere(r["lights"][i]["coefficients"])).save(f"{stem}_light_{mv['name']}.png")
		rep["views"].append(one)
	rep["base_tint"] = np.round(r["tone"], 3).tolist()
	rep["out"] = out_path
	if r["photo"] is not None:
		save(r["photo"], stem + "_photo.png")
		rep["photo"] = stem + "_photo.png"
	Image.fromarray(SOURCE_COLOURS[r["sources"]]).save(stem + "_sources.png", **PNG)
	rep["sources"] = stem + "_sources.png"
	if r["maps"] is not None:
		np.savez_compressed(stem + "_maps.npz", **r["maps"])
		rep["maps"] = stem + "_maps.npz"
	rep.update(r["report"], quality=q, masks=mask_info)
	json.dump(rep, open(stem + "_report.json", "w"), indent=1)
	return rep
