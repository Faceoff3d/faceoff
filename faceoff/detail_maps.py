# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off extra maps (P3-05), run with the SYSTEM Python (numpy, Pillow, scipy):

    python -I detail_maps.py --albedo <texture.png> --maps <texture_maps.npz> [--strength 0.4]

Writes, beside the texture: <texture>_height.png (16-bit, mid grey = level), <texture>_normal.png (tangent space,
OpenGL: green up, as Blender and Godot read it), <texture>_normal_dx.png (DirectX: green down, for Unreal) and
<texture>_roughness.png. Prints a JSON report.

What the photos can tell: the test photos share one soft light, so there is no real relief to measure. The height
is therefore read from the skin's own fine light and dark (dark lines such as lip lines, wrinkles and the fold
beside the nose become grooves), only where a photo covers the skin, less where a single photo does, not at all
on brows and eyes, and with small round spots (moles, freckles) left out so they do not become dents. Skin that
was filled in (no photo saw it) carries the old texture's grain, and gives a fainter relief. How strongly the
skin's light and dark shows depends on the photos' sharpness and on the texture's size, so the height is scaled
until the steeper slopes of the skin reach a set steepness (RELIEF_SLOPE at strength 1): without that the map
came out all but flat (99 texels in 100 within two levels of 128). The roughness map is painted by region from
the fitted face points (lips and nose smoother, cheeks rougher, brows roughest) and lowered where the photos
showed a shine.

The normal map is worked out from the height directly: in a tangent-space map red is the slope along U and green
the slope along V, whatever the tangents, so it reads the same in Blender, Godot and Unreal (MikkTSpace).
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # python -I leaves the script's folder out
import skin_mask as SM  # noqa: E402

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
DEPTH_PER_LUMA = 0.004       # metres of groove per unit of brightness (0..1) at strength 1, before the scaling below
RELIEF_SLOPE = 0.5           # the slope (rise over run) the steeper skin relief is brought to at strength 1
RELIEF_GAIN = (1.0, 60.0)    # the least and the most the height is scaled by to get there
MAX_HEIGHT = 0.0006          # metres: the deepest groove or highest ridge (the 16-bit height picture holds 2 mm either way)
FILLED_CONFIDENCE = 0.35     # how much relief filled skin gets, against 1 for skin two photos saw
CREASE_WIDTHS_MM = (0.8, 1.6, 2.6)   # half widths the folds are looked for at
CREASE_LENGTH_MM = 7.0       # a dark line shorter than this is not a fold
CREASE_DEPTH = 0.0016        # metres: the groove of a clear fold at strength 1
ROUGH = {"skin": 0.65, "lips": 0.35, "nose": 0.45, "forehead": 0.5, "brows": 0.8, "unseen": 0.7}
NOSE, FOREHEAD = [1, 4, 5, 195], [10, 151, 9, 109, 338]
CHEEKS = [50, 280, 205, 425, 187, 411]


def height_to_normal(height, metres, flip_green=False):
	"""A tangent-space normal map (H, W, 3 uint8) from a height (H, W) in metres and the size of a texel on the
	surface (a number or (H, W), metres). OpenGL convention (green = up the picture) unless flip_green."""
	h = np.asarray(height, np.float32)
	gy, gx = np.gradient(h)
	m = np.maximum(np.asarray(metres, np.float32), 1e-6)
	nx = -gx / m
	ny = gy / m             # the picture's rows run down, V runs up
	if flip_green:
		ny = -ny
	n = np.stack([nx, ny, np.ones_like(nx)], -1)
	n /= np.linalg.norm(n, axis=-1, keepdims=True)
	return np.clip(np.round(n * 127.5 + 127.5), 0, 255).astype(np.uint8)


def _image(maps, values, H, W, fill=0.0, dtype=np.float32):
	img = np.full((H, W), fill, dtype)
	img[maps["ty"], maps["tx"]] = values
	return img


def _polygon(points, H, W):
	im = Image.new("L", (W, H), 0)
	if len(points) >= 3:
		ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in SM.hull(points)], fill=255)
	return np.asarray(im) > 0


def regions(maps, H, W):
	"""Soft region pictures (0..1) from the fitted face points: lips, nose, forehead, brows, eyes, cheeks."""
	lm = {int(k): (x, y) for k, x, y in maps["lm_px"]}
	metres = float(np.median(maps["metres"])) if len(maps["metres"]) else 0.0005
	cm = 0.01 / max(metres, 1e-6)        # one centimetre in texels

	def pts(ids):
		return np.array([lm[i] for i in ids if i in lm], np.float32).reshape(-1, 2)

	def blob(ids, radius_cm):
		p = pts(ids)
		im = np.zeros((H, W), np.float32)
		if len(p) == 0:
			return im
		yy, xx = np.mgrid[:H, :W]
		r = radius_cm * cm
		for x, y in p:
			y0, y1, x0, x1 = int(max(y - 3 * r, 0)), int(min(y + 3 * r + 1, H)), int(max(x - 3 * r, 0)), int(min(x + 3 * r + 1, W))
			if y1 > y0 and x1 > x0:
				d2 = (xx[y0:y1, x0:x1] - x) ** 2 + (yy[y0:y1, x0:x1] - y) ** 2
				im[y0:y1, x0:x1] = np.maximum(im[y0:y1, x0:x1], np.exp(-d2 / (2 * r * r)))
		return im

	def poly(names, grow_cm, soft_cm):
		m = np.zeros((H, W), bool)
		for nme in names:
			m |= _polygon(pts(SM.KEEP[nme]), H, W)
		if grow_cm > 0:
			m = ndimage.distance_transform_edt(~m) <= grow_cm * cm if m.any() else m
		return ndimage.gaussian_filter(m.astype(np.float32), max(soft_cm * cm, 0.5))
	return {"lips": poly(["lips"], 0.0, 0.15), "brows": poly(["brow_a", "brow_b"], 0.3, 0.2),
	        "eyes": poly(["eye_a", "eye_b"], 0.2, 0.15), "nose": blob(NOSE, 1.1), "forehead": blob(FOREHEAD, 2.2),
	        "cheeks": blob(CHEEKS, 1.5), "cm": cm, "metres": metres}


def make_height(albedo, maps, reg):
	"""Height in metres at strength 1 (H, W), and how much of it the photos stand behind (H, W, 0..1)."""
	H, W = albedo.shape[:2]
	lum = albedo @ LUMA
	on = _image(maps, 1.0, H, W)
	mm = 0.1 * reg["cm"]                                   # one millimetre in texels
	s1, s2 = max(0.4 * mm, 0.7), max(2.5 * mm, 2.0)

	def blur(x, s):
		return ndimage.gaussian_filter(x * on, s) / np.maximum(ndimage.gaussian_filter(on, s), 1e-4)
	band = (blur(lum, s1) - blur(lum, s2)) * on            # fine light and dark, between about 0.4 and 2.5 mm
	# small round dark spots (moles, freckles) are colour, not dents: take them out
	noise = float(np.std(band[on > 0])) if on.any() else 0.01
	dips = band < -2.0 * noise
	lab, n = ndimage.label(dips)
	if n:
		idx = np.arange(1, n + 1)
		area = ndimage.sum(dips, lab, idx)
		sl = ndimage.find_objects(lab)
		long_side = np.array([max(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in sl], np.float32)
		spot = (long_side < 2.0 * mm + 2) & (area > 0.45 * long_side ** 2)        # small, and filled like a dot
		band = np.where(np.isin(lab, idx[spot]), 0.0, band)
	source = _image(maps, maps["source"], H, W, 0, np.uint8)
	photos = _image(maps, maps["photos"], H, W, 0, np.uint8)
	conf = np.where(source == 1, np.where(photos >= 2, 1.0, 0.6), np.where(source >= 2, FILLED_CONFIDENCE, 0.0)).astype(np.float32)
	conf *= 1 - np.clip(reg["brows"] * 1.5, 0, 1)          # hair is not relief
	conf *= 1 - np.clip(reg["eyes"] * 1.5, 0, 1)
	conf = ndimage.gaussian_filter(conf, max(mm, 1.0))
	height = ndimage.gaussian_filter(band * conf, 0.7) * DEPTH_PER_LUMA
	return height.astype(np.float32), conf


def make_creases(albedo, maps, reg, conf):
	"""The folds and lines of the skin (beside the nose, between the lips, across the forehead) as a height in
	metres at strength 1, (H, W), zero elsewhere. They are wider than the fine relief reads and were lost in it.
	A fold shows in a photo as a long dark line: the skin's brightness curves up sharply across it and hardly at
	all along it. Read from the logarithm of the brightness, so the same fold counts the same on dark and on fair
	skin; only lines longer than CREASE_LENGTH are folds, the rest are pores, moles and grain."""
	H, W = albedo.shape[:2]
	on = _image(maps, 1.0, H, W)
	mm = 0.1 * reg["cm"]
	log = np.log(albedo @ LUMA + 0.03) * on
	found = np.zeros((H, W), np.float32)
	for width in CREASE_WIDTHS_MM:
		s = max(width * mm, 1.0)
		soft = ndimage.gaussian_filter(log, s) / np.maximum(ndimage.gaussian_filter(on, s), 1e-4)
		gy, gx = np.gradient(soft)
		yy, _ = np.gradient(gy)
		xy, xx = np.gradient(gx)
		del gy, gx
		mean, diff = (xx + yy) / 2, np.hypot((xx - yy) / 2, xy)
		across, along = mean + diff, mean - diff
		found = np.maximum(found, np.clip(across - np.abs(along), 0, None) * s * s)
		del soft, xx, yy, xy, mean, diff, across, along
	# folds are looked for inside the face (the fitted face points span it) and well inside the photos' skin: the
	# jaw's edge and the line where the photos end are dark lines too
	face = _polygon(np.array([p[1:] for p in maps["lm_px"]], np.float32).reshape(-1, 2), H, W)
	inner = face & ndimage.binary_erosion((conf > 0.5) | (reg["eyes"] > 0.05) | (reg["lips"] > 0.05), iterations=max(1, int(round(3 * mm))))
	inner = ndimage.binary_erosion(face, iterations=max(1, int(round(4 * mm)))) & inner
	sel = (conf > 0.5) & inner
	if sel.sum() < 100:
		return np.zeros((H, W), np.float32)
	found *= np.clip((conf - 0.3) / 0.4, 0, 1) * ndimage.gaussian_filter(inner.astype(np.float32), 2 * mm)
	# a line stands out from the skin's grain; the grain's own strength is the yardstick
	grain = max(float(np.percentile(found[sel], 75)), 1e-5)
	line = found > 2.0 * grain
	lab, n = ndimage.label(line, structure=np.ones((3, 3), bool))
	if not n:
		return np.zeros((H, W), np.float32)
	long_side = np.array([0] + [max(a.stop - a.start, b.stop - b.start) for a, b in ndimage.find_objects(lab)], np.float32)
	# a fold runs one way: the ring the detector finds round a mole or a spot is as wide as it is long
	ys, xs = np.nonzero(lab)
	k = lab[ys, xs]
	count = np.maximum(np.bincount(k, minlength=n + 1), 1)
	dy = ys - (np.bincount(k, ys, n + 1) / count)[k]
	dx = xs - (np.bincount(k, xs, n + 1) / count)[k]
	vy, vx, vxy = (np.bincount(k, v, n + 1) / count for v in (dy * dy, dx * dx, dy * dx))
	half = (vy + vx) / 2
	spread = np.hypot((vy - vx) / 2, vxy)
	one_way = (half + spread) > 4.0 * np.maximum(half - spread, 1.0)
	long_enough = ((long_side >= CREASE_LENGTH_MM * mm) & one_way)[lab]
	depth = np.where(long_enough, np.clip((found - 2.0 * grain) / (4.0 * grain), 0, 1), 0).astype(np.float32)
	return -ndimage.gaussian_filter(depth, max(0.8 * mm, 1.0)) * CREASE_DEPTH


def scale_relief(height, metres, conf):
	"""The height scaled so that its steeper slopes (the 95th percentile, where the photos stand behind it) reach
	RELIEF_SLOPE. Skin with no light and dark at all stays flat: the scale is kept within RELIEF_GAIN, and the
	height within MAX_HEIGHT. Returns (height, the scale used)."""
	gy, gx = np.gradient(np.asarray(height, np.float32))
	slope = np.hypot(gx, gy) / np.maximum(np.asarray(metres, np.float32), 1e-6)
	sel = conf > 0.3
	if sel.sum() < 100:
		return height, 1.0
	p95 = float(np.percentile(slope[sel], 95))
	if p95 < 1e-6:
		return height, 1.0
	gain = float(np.clip(RELIEF_SLOPE / p95, *RELIEF_GAIN))
	# a few strong lines (the lash line, the lips' edge) would be metres deep at that scale: the height is bent
	# over smoothly towards MAX_HEIGHT, so the fine relief gets the full scale and the strong lines stay in range
	return (MAX_HEIGHT * np.tanh(height * (gain / MAX_HEIGHT))).astype(np.float32), gain


def make_roughness(maps, reg, H, W):
	"""Roughness (H, W, 0..1) and the mean per region."""
	on = _image(maps, 1.0, H, W) > 0
	source = _image(maps, maps["source"], H, W, 0, np.uint8)
	r = np.full((H, W), ROUGH["unseen"], np.float32)
	r[on & (source == 1)] = ROUGH["skin"]
	r = ndimage.gaussian_filter(r, max(0.3 * reg["cm"], 1.0))
	for name in ("forehead", "nose", "lips", "brows"):
		a = np.clip(reg[name], 0, 1)
		r = r * (1 - a) + ROUGH[name] * a
	shine = ndimage.gaussian_filter(_image(maps, maps["shine"].astype(np.float32) / 255.0, H, W), max(0.2 * reg["cm"], 1.0))
	r = np.clip(r - 0.15 * shine, 0.2, 1.0)
	r = np.where(on, r, ROUGH["unseen"])
	means = {}
	for name in ("lips", "nose", "forehead", "cheeks", "brows"):
		w = reg[name] * on
		means[name] = round(float((r * w).sum() / max(float(w.sum()), 1e-6)), 3)
	return r, means


def make_maps(albedo, maps, strength=0.4):
	"""All the maps from an albedo (H, W, 3 float) and the bake's map data. Returns (dict of pictures, report)."""
	H, W = albedo.shape[:2]
	if tuple(maps["size"]) != (W, H):
		raise ValueError("the texture and its map data are not the same size")
	reg = regions(maps, H, W)
	height, conf = make_height(albedo, maps, reg)
	metres = _image(maps, maps["metres"], H, W, reg["metres"])
	height, gain = scale_relief(height, metres, conf)
	creases = make_creases(albedo, maps, reg, conf)
	height = np.clip(height + creases, -0.002, 0.002).astype(np.float32)
	gl = height_to_normal(height * strength, metres)
	dx = height_to_normal(height * strength, metres, flip_green=True)
	rough, means = make_roughness(maps, reg, H, W)
	on = _image(maps, 1.0, H, W) > 0
	seen = on & (conf > 0.3)
	dev = np.abs(gl[..., :2].astype(np.int16) - 128).max(-1)
	rep = {"size": [W, H], "strength": float(strength), "relief_gain": round(gain, 2),
	       "crease_pct": round(float((creases[on] < -0.25 * CREASE_DEPTH).mean() * 100), 2) if on.any() else 0.0,
	       "normal_relief_levels": int(np.percentile(dev[seen], 95)) if seen.any() else 0,
	       "normal_flat_pct": round(float((dev[seen] <= 2).mean() * 100), 1) if seen.any() else 100.0,
	       "height_range_mm": [round(float(height.min() * 1000 * strength), 3), round(float(height.max() * 1000 * strength), 3)],
	       "photo_evidence_pct": round(float((conf[on] > 0.5).mean() * 100), 1) if on.any() else 0.0,
	       "roughness_means": means, "texel_mm": round(reg["metres"] * 1000, 3)}
	h16 = np.clip(np.round(32768 + height / 0.002 * 32767), 0, 65535).astype(np.uint16)       # +-2 mm over the range
	return {"height": h16, "normal": gl, "normal_dx": dx, "roughness": (rough * 255 + 0.5).astype(np.uint8)}, rep


def main():
	ap = argparse.ArgumentParser(description="Face-Off: normal and roughness maps for a made texture.")
	ap.add_argument("--albedo", required=True)
	ap.add_argument("--maps", required=True)
	ap.add_argument("--strength", type=float, default=0.4)
	a = ap.parse_args()
	albedo = np.asarray(Image.open(a.albedo).convert("RGB"), np.float32) / 255.0
	pics, rep = make_maps(albedo, dict(np.load(a.maps).items()), a.strength)
	stem = a.albedo[:-4]
	Image.fromarray(pics["height"]).save(stem + "_height.png")
	Image.fromarray(pics["normal"]).save(stem + "_normal.png")
	Image.fromarray(pics["normal_dx"]).save(stem + "_normal_dx.png")
	Image.fromarray(pics["roughness"]).save(stem + "_roughness.png")
	rep.update(height=stem + "_height.png", normal=stem + "_normal.png", normal_dx=stem + "_normal_dx.png",
	           roughness=stem + "_roughness.png")
	print(json.dumps(rep))


if __name__ == "__main__":
	main()
