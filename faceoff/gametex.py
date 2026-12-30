# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off game texture (P3-04), run with the SYSTEM Python (numpy, Pillow, scipy):

    python -I gametex.py --albedo <texture.png> --out <game.png> [--maps <texture_maps.npz>] [--size 1024]
                         [--shading 0.3] [--sharpen 0.3] [--palette 0|256]

Turns the clean texture into a game texture: an optional painted-shading pass in the PS2 manner (soft, fixed
shade in the eye sockets, beside the nose, under the lip and along the jaw, from the head's own shape), a resize
to the asked width, a mild sharpen so lash lines and brows stay readable when small, and an optional 256-colour
palette. The albedo is never changed; the result is a new file. Prints a JSON report.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # python -I leaves the script's folder out

SIZES = (256, 512, 1024, 2048)
LIGHT = np.array([0.0, -0.55, 0.83])       # from the front and above (the head faces -Y, up is +Z)


def painted_shading(albedo, maps, amount):
	"""The albedo (H, W, 3 float 0..1) with soft shading painted in. maps: the arrays of <texture>_maps.npz.
	amount 0 leaves it, 1 paints the full shade."""
	if amount <= 0 or maps is None:
		return albedo
	try:
		from scipy import ndimage
	except ImportError:        # no scipy in this Python: the game texture is made without the painted shading
		return albedo
	H, W = albedo.shape[:2]
	ty, tx = maps["ty"], maps["tx"]
	if tuple(maps["size"]) != (W, H):        # the maps were made at another size (a texture enlarged at the end)
		ky, kx = H / float(maps["size"][1]), W / float(maps["size"][0])
		ty, tx = np.minimum((ty * ky).astype(int), H - 1), np.minimum((tx * kx).astype(int), W - 1)
	n = maps["normal"].astype(np.float32) / 127.0
	ao = maps["ao"].astype(np.float32) / 255.0
	lit = 0.7 + 0.3 * np.clip(n @ LIGHT.astype(np.float32), 0, 1)
	shade = lit * np.clip(ao, 0.25, 1.0) ** 1.2
	shade = shade / max(float(np.percentile(shade, 85)), 1e-6)        # open, lit skin keeps its colour
	shade = np.clip(shade, 0.45, 1.08)
	factor = np.ones((H, W), np.float32)
	known = np.zeros((H, W), bool)
	factor[ty, tx] = 1 + amount * (shade - 1)
	known[ty, tx] = True
	factor = ndimage.gaussian_filter(np.where(known, factor, 0), 2.0) / np.maximum(ndimage.gaussian_filter(known.astype(np.float32), 2.0), 1e-6)
	factor = np.where(known, factor, 1.0)
	# carry the shade over the island edges into the padding, so shrinking the picture shows no light rim
	_, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
	factor = factor[iy, ix]
	return np.clip(albedo * factor[..., None], 0, 1)


def make_game_texture(albedo, maps=None, size=1024, shading=0.3, sharpen=0.3, palette=0):
	"""albedo: PIL image or (H, W, 3) float. Returns (PIL image, report)."""
	a = np.asarray(albedo.convert("RGB"), np.float32) / 255.0 if isinstance(albedo, Image.Image) else np.asarray(albedo, np.float32)
	H, W = a.shape[:2]
	size = int(size)
	out_size = (size, max(1, int(round(size * H / W))))
	shaded = painted_shading(a, maps, float(shading))
	img = Image.fromarray((shaded * 255 + 0.5).astype(np.uint8)).resize(out_size, Image.LANCZOS)
	if sharpen > 0:
		img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=int(round(160 * float(sharpen))), threshold=0))
	if palette:
		img = img.quantize(colors=int(palette), method=Image.MEDIANCUT, dither=Image.NONE)
	rgb = np.asarray(img.convert("RGB"))
	colours = len(np.unique(rgb.reshape(-1, 3), axis=0))
	ref = np.asarray(Image.fromarray((a * 255 + 0.5).astype(np.uint8)).resize(out_size, Image.LANCZOS), np.float32) / 255.0
	try:
		from skin_mask import delta_e
		d_e = round(float(delta_e(rgb.astype(np.float32) / 255.0, ref).mean()), 2)
	except ImportError:        # skin_mask needs scipy; the texture itself does not
		d_e = None
	rep = {"size": list(out_size), "colours": int(colours), "palette": int(palette or 0), "shading": float(shading),
	       "sharpen": float(sharpen), "painted": bool(shading > 0 and maps is not None),
	       "dE_to_albedo": d_e}
	return img, rep


def skin_phrase(albedo, maps=None):
	"""A plain phrase for the skin tone of a texture (for a repaint prompt), from the skin the photos covered."""
	try:
		from skin_mask import rgb_to_lab
	except ImportError:
		return "unknown", []
	a = np.asarray(albedo.convert("RGB"), np.float32) / 255.0 if isinstance(albedo, Image.Image) else albedo
	if maps is not None and tuple(maps["size"]) == (a.shape[1], a.shape[0]):
		sel = maps["source"] == 1
		px = a[maps["ty"][sel], maps["tx"][sel]] if sel.sum() > 100 else a.reshape(-1, 3)
	else:
		px = a.reshape(-1, 3)
	L, A, B = np.median(rgb_to_lab(px), axis=0)
	hue = "olive" if B > 1.45 * max(A, 1.0) else ("rosy" if A > 1.1 * B else "")
	for limit, word in ((78, "very fair"), (70, "fair"), (62, "light"), (54, "medium"), (45, "tan"), (36, "brown"), (0, "dark brown")):
		if L >= limit:
			break
	phrase = f"{word} {hue}".strip()
	return phrase, [round(float(L), 1), round(float(A), 1), round(float(B), 1)]


def main():
	ap = argparse.ArgumentParser(description="Face-Off: a game texture from the clean head texture.")
	ap.add_argument("--albedo", required=True)
	ap.add_argument("--maps")
	ap.add_argument("--out", required=True)
	ap.add_argument("--size", type=int, default=1024)
	ap.add_argument("--shading", type=float, default=0.3)
	ap.add_argument("--sharpen", type=float, default=0.3)
	ap.add_argument("--palette", type=int, default=0)
	a = ap.parse_args()
	maps = dict(np.load(a.maps).items()) if a.maps and os.path.exists(a.maps) else None
	img, rep = make_game_texture(Image.open(a.albedo), maps, a.size, a.shading, a.sharpen, a.palette)
	os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
	img.save(a.out)
	rep["out"] = os.path.abspath(a.out)
	rep["skin"], rep["skin_lab"] = skin_phrase(Image.open(a.albedo), maps)
	print(json.dumps(rep))


if __name__ == "__main__":
	main()
