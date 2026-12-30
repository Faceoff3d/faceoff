# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Make Face-Off's two eye maps from MakeHuman's painted eye sheets (CC0, installed with MPFB).

    python -I tools/make_eye_maps.py [--mpfb-data <folder>]

Writes into faceoff/data/eyes/:
    sclera.png        512 x 512 colour: the white of the eye with its veins, the iris painted out, laid out for
                      the eyeball's front-projection UVs (u = 0.5 + x / 2R, v = 0.5 + z / 2R) and brightened so its
                      median is about sRGB (200, 195, 188)
    iris_detail.png   512 x 128 grey: the iris fibres unwrapped to polar (across: the angle; up: from the pupil's
                      edge to the limbus), each ring's mean brought to mid grey, so only the fibres are left and
                      the colour can come from numbers (P9-03)

Source: <MPFB data>/eyes/materials/brownlight_eye.png (the cleanest white) and grey_eye.png (the most fibre
contrast). Both were released as CC0 by the MakeHuman project (Data Collection AB, Joel Palmius, Jonas Hauquier,
September 2020; see the header of each .mhmat beside them). Nothing is downloaded. See assets/ASSETS.md.
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "faceoff", "data", "eyes")
MPFB = os.path.join(os.environ.get("APPDATA", ""), "Blender Foundation", "Blender", "5.0", "extensions", ".user",
                    "blender_org", "mpfb", "data")
IRIS_SHARE = 5.85 / 12.0            # the iris radius as a share of the eyeball's, in the front-projection UVs


def find_eye(a):
	"""(cx, cy, pupil radius, iris radius) of the upper-right eyeball of a sheet (float RGB array, 0 to 1)."""
	h, w = a.shape[:2]
	lum = a.mean(2)
	x0, y0 = int(w * 0.55), int(h * 0.12)
	box = lum[y0:int(h * 0.48), x0:int(w * 0.88)]
	ys, xs = np.nonzero(box < 0.12)
	cx, cy = xs.mean() + x0, ys.mean() + y0
	yy, xx = np.mgrid[0:h, 0:w]
	r = np.hypot(xx - cx, yy - cy)
	prof = np.array([lum[(r >= k) & (r < k + 1)].mean() for k in range(int(w * 0.3))])
	sat = a.max(2) - a.min(2)
	sprof = np.array([sat[(r >= k) & (r < k + 1)].mean() for k in range(int(w * 0.3))])
	pupil = int(np.argmax(prof > 0.2))
	# the iris ends where the picture turns from the darker, more coloured iris to the pale white
	white = np.median(prof[int(w * 0.2):int(w * 0.26)])
	iris = pupil + 10
	for k in range(pupil + 10, int(w * 0.2)):
		if prof[k] > 0.93 * white and sprof[k] < 1.6 * np.median(sprof[int(w * 0.2):int(w * 0.26)]):
			iris = k
			break
	k = w / 1024.0
	if not 105 * k <= iris <= 125 * k:          # a pale iris has no clear edge: the sheets' irises are 110 to 118 px
		iris = 114 * k
	return float(cx), float(cy), float(pupil), float(iris)


def sample(a, x, y):
	"""Bilinear lookup of a float image at float pixel positions."""
	h, w = a.shape[:2]
	x = np.clip(x, 0, w - 1.001)
	y = np.clip(y, 0, h - 1.001)
	x0, y0 = x.astype(int), y.astype(int)
	fx, fy = (x - x0)[..., None], (y - y0)[..., None]
	if a.ndim == 2:
		fx, fy = fx[..., 0], fy[..., 0]
	return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x0 + 1] * fx * (1 - fy)
	        + a[y0 + 1, x0] * (1 - fx) * fy + a[y0 + 1, x0 + 1] * fx * fy)


def make_sclera(sheet, size=512):
	a = np.asarray(Image.open(sheet).convert("RGB"), float) / 255.0
	cx, cy, pupil, iris = find_eye(a)
	ball = 318.0 * a.shape[1] / 1024.0            # the painted eyeball's radius on the sheet
	v, u = np.mgrid[0:size, 0:size]
	x = (u + 0.5) / size * 2 - 1
	z = 1 - (v + 0.5) / size * 2                  # picture row 0 is the top: +Z
	r = np.hypot(x, z)
	ang = np.arctan2(z, x)
	# our radius -> the sheet's: the iris zone (hidden under the iris) reads the ring just outside the painted
	# iris, the rest runs out to 0.93 of the painted ball
	inner = 1.32 * iris
	rs = np.where(r <= IRIS_SHARE, inner, inner + (np.clip(r, 0, 1) - IRIS_SHARE) / (1 - IRIS_SHARE) * (0.93 * ball - inner))
	out = sample(a, cx + rs * np.cos(ang), cy - rs * np.sin(ang))
	# the hidden iris zone: smooth, so nothing shows through a soft limbus
	im = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
	soft = np.asarray(im.filter(ImageFilter.GaussianBlur(size / 40)), float) / 255.0
	k = np.clip((IRIS_SHARE * 1.12 - r) / (IRIS_SHARE * 0.12), 0, 1)[..., None]
	out = out * (1 - k) + soft * k
	# brighten: MakeHuman's white is a mid grey (sRGB 167, 164, 158)
	ring = out[(r > 0.55) & (r < 0.9)]
	gain = np.array([200.0, 195.0, 188.0]) / 255.0 / np.median(ring, axis=0)
	out = np.clip(out * gain, 0, 1)
	return Image.fromarray((out * 255 + 0.5).astype(np.uint8)), {"centre": (round(cx, 1), round(cy, 1)), "iris_px": iris,
	                                                               "pupil_px": pupil, "gain": gain.round(3).tolist()}


def make_iris_detail(sheet, width=512, height=128):
	a = np.asarray(Image.open(sheet).convert("RGB"), float) / 255.0
	cx, cy, pupil, iris = find_eye(a)
	lum = a.mean(2)
	v, u = np.mgrid[0:height, 0:width]
	ang = (u + 0.5) / width * 2 * np.pi
	t = (v + 0.5) / height                         # 0 at the pupil's edge, 1 at the limbus
	rs = 1.08 * pupil + t * (0.96 * iris - 1.08 * pupil)
	g = sample(lum, cx + rs * np.cos(ang), cy - rs * np.sin(ang))
	g = g / np.maximum(g.mean(1, keepdims=True), 1e-6) * 0.5      # each ring to mid grey: only the fibres stay
	g = 0.5 + (g - 0.5) * 1.35
	return Image.fromarray((np.clip(g, 0, 1) * 255 + 0.5).astype(np.uint8), "L"), {"iris_px": iris, "pupil_px": pupil}


def main():
	ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
	ap.add_argument("--mpfb-data", default=MPFB)
	ap.add_argument("--out", default=OUT)
	a = ap.parse_args()
	src = os.path.join(a.mpfb_data, "eyes", "materials")
	os.makedirs(a.out, exist_ok=True)
	im, info = make_sclera(os.path.join(src, "brownlight_eye.png"))
	im.save(os.path.join(a.out, "sclera.png"), optimize=True)
	print("sclera.png", im.size, info)
	im, info = make_iris_detail(os.path.join(src, "grey_eye.png"))
	im.save(os.path.join(a.out, "iris_detail.png"), optimize=True)
	print("iris_detail.png", im.size, info)


if __name__ == "__main__":
	main()
