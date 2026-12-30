# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Read a person's iris colour from their photos (P9-03). System Python with numpy and Pillow; no Blender.

    python -I eye_photo.py <job.json> <out.json>

The job: {"presets": path of eye_presets.json,
          "photos": [{"name", "path", "size": [w, h], "yaw": degrees,
                      "iris": the ten MediaPipe iris points (468 to 477) in Face-Off picture units,
                      "lids": {"R": [[u, v], ...], "L": [...]} the lid points of each eye, in order round the eye}]}
Picture units: from the picture's centre, in units of its width, v down (see solver.py). Points 468 to 472 are the
eye on the left of the picture, which is the person's right eye; 473 to 477 the person's left. 468 and 473 are
the centres, the other four lie on the iris's edge.

The answer: {"ok", "message", "srgb": [r, g, b], "lab", "preset": nearest preset or "custom", "delta_e",
"confidence" 0 to 1, "photo": the photo that counted most, "iris_px": that iris's width in pixels,
"params": {"inner", "outer"} for a custom colour, "eyes": every usable sample, "refused": [[photo, why], ...]}.

How one eye is read (iris_colour): the pixels between 0.45 and 0.9 of the iris radius that lie inside the lid
outline (so no lid and few lashes), without the brightest tenth (highlights) and the darkest fifth (pupil edge,
lash shadow); their median in CIELAB. A sample counts only from a photo turned 25 degrees or less, with an iris
radius of 12 pixels or more and at least 150 pixels left. No white balance is applied: at these sizes the "white"
of the eye in a photo is lid shadow and skin, not white (measured, RESEARCH.md 5.3).
"""
import json
import math
import sys

MAX_YAW = 25.0
MIN_RADIUS = 12.0
MIN_PIXELS = 150
CUSTOM_FROM = 15.0                  # further than this from every preset: keep the photo's own colour
RIGHT, LEFT = (0, 1, 2, 3, 4), (5, 6, 7, 8, 9)
# MediaPipe's lid points, in order round each eye (the session keeps them as automatic pins with these numbers)
LID_POINTS = {"R": (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
              "L": (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466)}


# ---------------------------------------------------------------- colour maths
def _lin(c):
	c = c / 255.0
	return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def srgb_to_lab(rgb):
	r, g, b = (_lin(float(v)) for v in rgb[:3])
	x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
	y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
	z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

	def f(t):
		return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116
	fx, fy, fz = f(x), f(y), f(z)
	return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)]


def lab_to_srgb(lab):
	L, a, b = lab
	fy = (L + 16) / 116
	fx, fz = fy + a / 500, fy - b / 200

	def inv(t):
		return t ** 3 if t ** 3 > 0.008856 else (t - 16 / 116) / 7.787
	x, y, z = inv(fx) * 0.95047, inv(fy), inv(fz) * 1.08883
	r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
	g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
	b2 = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z

	def enc(c):
		c = min(max(c, 0.0), 1.0)
		return 255 * (12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055)
	return [round(enc(r), 1), round(enc(g), 1), round(enc(b2), 1)]


def delta_e2000(lab1, lab2):
	"""CIEDE2000 colour difference."""
	L1, a1, b1 = lab1
	L2, a2, b2 = lab2
	C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
	Cm = (C1 + C2) / 2
	G = 0.5 * (1 - math.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
	a1p, a2p = (1 + G) * a1, (1 + G) * a2
	C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
	h1 = math.degrees(math.atan2(b1, a1p)) % 360 if C1p else 0.0
	h2 = math.degrees(math.atan2(b2, a2p)) % 360 if C2p else 0.0
	dL, dC = L2 - L1, C2p - C1p
	dh = 0.0
	if C1p * C2p:
		dh = h2 - h1
		if dh > 180:
			dh -= 360
		elif dh < -180:
			dh += 360
	dH = 2 * math.sqrt(C1p * C2p) * math.sin(math.radians(dh / 2))
	Lm, Cpm = (L1 + L2) / 2, (C1p + C2p) / 2
	if C1p * C2p == 0:
		hm = h1 + h2
	elif abs(h1 - h2) <= 180:
		hm = (h1 + h2) / 2
	else:
		hm = (h1 + h2 + 360) / 2 if h1 + h2 < 360 else (h1 + h2 - 360) / 2
	T = (1 - 0.17 * math.cos(math.radians(hm - 30)) + 0.24 * math.cos(math.radians(2 * hm))
	     + 0.32 * math.cos(math.radians(3 * hm + 6)) - 0.20 * math.cos(math.radians(4 * hm - 63)))
	Sl = 1 + 0.015 * (Lm - 50) ** 2 / math.sqrt(20 + (Lm - 50) ** 2)
	Sc = 1 + 0.045 * Cpm
	Sh = 1 + 0.015 * Cpm * T
	Rc = 2 * math.sqrt(Cpm ** 7 / (Cpm ** 7 + 25.0 ** 7))
	Rt = -Rc * math.sin(math.radians(60 * math.exp(-((hm - 275) / 25) ** 2)))
	return math.sqrt((dL / Sl) ** 2 + (dC / Sc) ** 2 + (dH / Sh) ** 2 + Rt * (dC / Sc) * (dH / Sh))


# ---------------------------------------------------------------- one eye
def _inside(poly, x, y):
	"""Which of the points (arrays x, y) lie inside the polygon [(px, py), ...]: even-odd rule."""
	import numpy as np
	inside = np.zeros(x.shape, bool)
	n = len(poly)
	for i in range(n):
		x1, y1 = poly[i]
		x2, y2 = poly[(i + 1) % n]
		if y1 == y2:
			continue
		cross = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
		inside ^= cross
	return inside


def iris_colour(pixels, centre, rim, lids=None):
	"""Read one iris. pixels: (h, w, 3) array of sRGB 0 to 255; centre: (x, y) in pixels; rim: the four edge points;
	lids: the lid outline in pixels, or None. Returns {"lab", "srgb", "count", "radius"} (count 0 when nothing is
	left to read)."""
	import numpy as np
	h, w = pixels.shape[:2]
	cx, cy = centre
	r = float(np.mean([math.hypot(px - cx, py - cy) for px, py in rim]))
	x0, x1 = max(0, int(cx - r - 1)), min(w, int(cx + r + 2))
	y0, y1 = max(0, int(cy - r - 1)), min(h, int(cy + r + 2))
	out = {"lab": None, "srgb": None, "count": 0, "radius": round(r, 2)}
	if x1 - x0 < 3 or y1 - y0 < 3:
		return out
	yy, xx = np.mgrid[y0:y1, x0:x1]
	d = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy)
	keep = (d > 0.45 * r) & (d < 0.9 * r)
	if lids and len(lids) >= 8:
		keep &= _inside(lids, xx + 0.5, yy + 0.5)
	px = pixels[y0:y1, x0:x1][keep].astype(float)
	if len(px) < 8:
		return out
	lum = px @ np.array([0.2126, 0.7152, 0.0722])
	lo, hi = np.quantile(lum, [0.20, 0.90])
	px = px[(lum >= lo) & (lum <= hi)]
	if len(px) < 4:
		return out
	labs = np.array([srgb_to_lab(p) for p in px])
	lab = np.median(labs, axis=0).tolist()
	out.update(lab=[round(v, 2) for v in lab], srgb=lab_to_srgb(lab), count=int(len(px)))
	return out


def _to_px(uv, size):
	w, h = size
	return (uv[0] * w + w / 2.0, uv[1] * w + h / 2.0)


def photo_samples(photo, pixels=None):
	"""The usable iris samples of one photo: ([{"side", "lab", "srgb", "count", "radius", "weight"}], why not)."""
	import numpy as np
	iris = photo.get("iris")
	if not iris or len(iris) != 10:
		return [], "no iris points"
	yaw = abs(float(photo.get("yaw") or 0.0))
	if yaw > MAX_YAW:
		return [], f"turned {yaw:.0f} degrees (limit {MAX_YAW:.0f})"
	if pixels is None:
		from PIL import Image
		with Image.open(photo["path"]) as im:
			pixels = np.asarray(im.convert("RGB"))
	size = (pixels.shape[1], pixels.shape[0])
	out, why = [], "iris too small"
	for side, ids in (("R", RIGHT), ("L", LEFT)):
		pts = [_to_px(iris[i], size) for i in ids]
		lids = [_to_px(p, size) for p in (photo.get("lids") or {}).get(side) or []]
		s = iris_colour(pixels, pts[0], pts[1:], lids)
		if s["radius"] < MIN_RADIUS:
			why = f"iris only {2 * s['radius']:.0f} px across (at least {2 * MIN_RADIUS:.0f})"
			continue
		if s["count"] < MIN_PIXELS:
			why = f"only {s['count']} iris pixels can be read (at least {MIN_PIXELS})"
			continue
		s["side"] = side
		s["weight"] = s["radius"] ** 2 * math.cos(math.radians(yaw))
		out.append(s)
	return out, ("" if out else why)


def nearest_preset(lab, presets):
	"""(name, difference) of the preset whose colour (the mean of its inner and outer colour) is nearest."""
	best = (None, 1e9)
	for name, p in presets.items():
		mid = [(a + b) / 2.0 for a, b in zip(p["inner"], p["outer"])]
		d = delta_e2000(lab, srgb_to_lab(mid))
		if d < best[1]:
			best = (name, d)
	return best


def custom_params(srgb):
	"""A photo's own colour as an eye colour: the inner colour a tenth lighter, the outer a quarter darker."""
	inner = [round(min(255.0, c + (255 - c) * 0.10), 1) for c in srgb]
	outer = [round(c * 0.75, 1) for c in srgb]
	return {"inner": inner, "outer": outer}


def best_colour(job, progress=None):
	"""Combine every usable iris of every photo. See the top of this file for the answer."""
	with open(job["presets"], encoding="utf-8") as f:
		data = json.load(f)
	natural = {k: v for k, v in data["presets"].items() if k in data["order"]}
	samples, refused = [], []
	photos = job.get("photos") or []
	for i, ph in enumerate(photos):
		if progress:
			progress(i, len(photos), f"Reading the eyes: photo {i + 1} of {len(photos)}")
		try:
			got, why = photo_samples(ph)
		except (OSError, ValueError) as e:
			got, why = [], f"cannot be read ({e})"
		for s in got:
			s["photo"] = ph["name"]
		samples += got
		if not got:
			refused.append([ph["name"], why])
	if not samples:
		return {"ok": False, "message": "No usable photo: the eye colour needs a photo from the front with the "
		                                 "irises at least 24 pixels across.", "refused": refused, "eyes": []}
	W = sum(s["weight"] for s in samples)
	lab = [sum(s["lab"][k] * s["weight"] for s in samples) / W for k in range(3)]
	spread = max(delta_e2000(lab, s["lab"]) for s in samples)
	pairs = {}
	for s in samples:
		pairs.setdefault(s["photo"], []).append(s)
	eye_diff = max([delta_e2000(p[0]["lab"], p[1]["lab"]) for p in pairs.values() if len(p) == 2] or [0.0])
	count = max(s["count"] for s in samples)
	confidence = min(1.0, count / 500.0) * (1 - min(eye_diff, 12.0) / 24.0) * (1 - min(spread, 12.0) / 24.0)
	top = max(samples, key=lambda s: s["weight"])
	srgb = lab_to_srgb(lab)
	name, d = nearest_preset(lab, natural)
	out = {"ok": True, "lab": [round(v, 2) for v in lab], "srgb": srgb, "delta_e": round(d, 2), "nearest": name,
	       "confidence": round(confidence, 2), "photo": top["photo"], "iris_px": round(2 * top["radius"]),
	       "eye_difference": round(eye_diff, 2), "spread": round(spread, 2), "eyes": samples, "refused": refused}
	label = natural[name].get("label", name)
	where = f"from photo {top['photo']} (iris {out['iris_px']} px across)"
	if lab[0] < 8.0:                      # nearly black: a dark photo, not a black iris
		dark = "dark_brown" if "dark_brown" in natural else name
		out.update(preset=dark, message=f"{natural[dark].get('label', dark)}, {where}; the photo's eyes are too dark to say more")
	elif d > CUSTOM_FROM:
		out.update(preset="custom", params=custom_params(srgb), message=f"Custom colour, {where}; nearest is {label}")
	else:
		out.update(preset=name, message=f"{label}, {where}")
	return out


def main(argv):
	job_path, out_path = argv[:2]
	with open(job_path, encoding="utf-8") as f:
		job = json.load(f)
	res = best_colour(job, lambda i, n, text: print(f"PROGRESS {i} {n} {text}", flush=True))
	with open(out_path, "w", encoding="utf-8") as f:
		json.dump(res, f)
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv[1:]))
