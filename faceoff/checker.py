# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off photo checker (P6-01). Runs with the SYSTEM Python (numpy, Pillow; mediapipe through detect.py).

Looks at every photo before any fitting and says in plain words what is wrong and what to shoot next: blurred, too
small, badly exposed, one cheek in shadow, a hood or fringe over the forehead, a smile, two faces, a duplicate, and
which head angles the set has and lacks. Thresholds are in checker_settings.json, one documented table.

    python -I checker.py run   <out.json> <mediapipe model> <work dir> <photo> [<photo> ...]
        finds the faces (detect.py), analyses, writes out.json (the result). "PROGRESS n of text" lines on stdout.
    python -I checker.py check <photo or folder> [...] [--out dir]
        the command line: prints a table, writes photo_check.json and photo_check.jpg (a contact sheet)

In code (no Blender, no mediapipe needed when the detections are given):
    analyse(detections, settings=None) -> result       detections are detect.py's answers (run with --max-faces 4)
    result["photos"][i]  name, path, level, issues [{id, level, short, text}], numbers, yaw, bin
    result["set"]        bins, missing, complete, line, advice
    sheet(result, path)  the contact sheet

Levels: "ok", "note" (said, but not a problem), "warn", "fail". Nothing here switches a photo off: the user decides.

Skin masks: when a module named segment (P3-01's skin masks) is importable and offers skin_mask(image, landmarks),
the checker uses it for the exposure numbers and, with its hair, clothes and glasses classes, for exact hood, hat
and glasses checks. Without it the hood check is a rough brightness comparison and glasses are not checked.
"""
import json
import os
import subprocess
import sys

import numpy as np

try:
	from PIL import Image, ImageDraw, ImageFont, ImageOps
except ImportError:        # Blender's Python has no Pillow: analyse_set() and the settings still work there
	Image = ImageDraw = ImageFont = ImageOps = None

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_FILE = os.path.join(HERE, "checker_settings.json")
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp")
LEVELS = ("ok", "note", "warn", "fail")

# MediaPipe face mesh point numbers
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
        150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
EYES = ([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
        [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398])
BROWS = ([70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276])
FOREHEAD = [109, 10, 338, 336, 296, 334, 293, 300, 276, 283, 282, 295, 285, 55, 65, 52, 53, 46, 124, 70, 63, 105, 66, 107]

BIN_WORDS = {"front": "front", "three_quarter_left": "three-quarter looking left",
             "three_quarter_right": "three-quarter looking right", "profile_left": "profile looking left",
             "profile_right": "profile looking right", "back": "back"}
MAKE_WORDS = {"front": "a front view", "three_quarter_left": "a three-quarter view looking left",
              "three_quarter_right": "a three-quarter view looking right", "profile_left": "a profile looking left",
              "profile_right": "a profile looking right"}


def load_settings(path=None):
	with open(path or SETTINGS_FILE, encoding="utf-8") as f:
		return json.load(f)


def _masks():
	"""P3-01's module, when it exists (an optional import: this file works without it)."""
	if HERE not in sys.path:
		sys.path.insert(0, HERE)
	try:
		import segment
		return segment if hasattr(segment, "skin_mask") else None
	except Exception:
		return None


# ---------------------------------------------------------------- measuring one photo
def _luma(a):
	return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def _poly(draw, pts, fill):
	draw.polygon([(float(x), float(y)) for x, y in pts], fill=fill)


def _region(size, rings, minus=()):
	"""A 0/1 picture of the polygons in `rings`, with those in `minus` cut out."""
	m = Image.new("L", size, 0)
	d = ImageDraw.Draw(m)
	for r in rings:
		_poly(d, r, 255)
	for r in minus:
		_poly(d, r, 0)
	return np.asarray(m) > 0


def laplacian_variance(grey):
	"""Variance of the 3 x 3 Laplacian of a grey picture (the usual focus measure; higher is sharper)."""
	g = grey.astype(np.float32)
	lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
	return float(lap.var())


def face_sharpness(im, pts, height=256):
	"""Sharpness of the face: the Laplacian variance of the face box scaled to `height` px tall, divided by the
	square of the box's brightness (against 128) so a dark photo is not mistaken for a blurred one."""
	oval = pts[OVAL, :2]
	x0, y0 = oval.min(0)
	x1, y1 = oval.max(0)
	pad = 0.05 * max(x1 - x0, y1 - y0)
	box = (max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(im.width, int(x1 + pad)), min(im.height, int(y1 + pad)))
	crop = im.crop(box).convert("L")
	w = max(8, round(crop.width * height / crop.height))
	crop = crop.resize((w, height), Image.LANCZOS)
	a = np.asarray(crop)
	return laplacian_variance(a) * (128.0 / max(float(a.mean()), 20.0)) ** 2


def hash256(im):
	"""A 256-bit picture fingerprint (difference hash on 17 x 16 grey): the same picture at another size or
	quality gives almost the same bits; a mirrored picture gives different ones."""
	g = np.asarray(im.convert("L").resize((17, 16), Image.LANCZOS), np.float32)
	return (g[:, 1:] > g[:, :-1]).ravel()


def head_turn(pts):
	"""The head's turn in degrees from the face points: the line from the left face edge (point 234) to the right
	one (454), seen from above. 0 is a front view, positive looks to the right of the picture, about 90 is a profile."""
	a, b = pts[234], pts[454]
	return float(np.degrees(np.arctan2(b[2] - a[2], b[0] - a[0])))


def head_roll(pts):
	"""How far the picture is turned in its own plane, in degrees, from the line forehead (10) to chin (152): 0 is
	upright, about +-90 is a photo lying on its side, about 180 is upside down."""
	v = pts[152, :2] - pts[10, :2]
	return float(np.degrees(np.arctan2(-v[0], v[1])))


def bin_of(yaw, st):
	a = abs(yaw)
	side = "right" if yaw > 0 else "left"
	if a < st["angles"]["front_max"]:
		return "front"
	return ("profile_" if a >= st["angles"]["profile_min"] else "three_quarter_") + side


def skin_like(rgb):
	"""A rough skin-colour test in YCbCr (a fixed rule, used only for telling a back view from a lost face)."""
	r, g, b = rgb[..., 0].astype(np.float32), rgb[..., 1].astype(np.float32), rgb[..., 2].astype(np.float32)
	cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
	cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
	return (cb > 77) & (cb < 127) & (cr > 133) & (cr < 173) & (_luma(rgb) > 40)


def back_view_share(im, st):
	"""For a photo with no face: how much of its middle top is dark hair and how much is skin coloured."""
	small = im.copy()
	small.thumbnail((256, 256))
	a = np.asarray(small.convert("RGB"))
	h, w = a.shape[:2]
	c = a[int(h * 0.05):int(h * 0.6), int(w * 0.2):int(w * 0.8)]
	hair = float((_luma(c) < st["back_view"]["hair_luma_below"]).mean())
	skin = float(skin_like(c).mean())
	return hair, skin


def _side_darkness(im, pts, st):
	"""Share of dark pixels in a strip beside each cheek, outside the face outline (eyes to mouth high);
	None when a strip falls off the photo."""
	lum = _luma(np.asarray(im))
	oval = pts[OVAL, :2]
	x0, y0 = oval.min(0)
	x1, y1 = oval.max(0)
	fw, fp = x1 - x0, float(np.linalg.norm(pts[10, :2] - pts[152, :2]))
	ya, yb = int(pts[[33, 263], 1].mean() - 0.1 * fp), int(pts[[61, 291], 1].mean() + 0.05 * fp)
	out = []
	for a, b in ((x0 - 0.40 * fw, x0 - 0.08 * fw), (x1 + 0.08 * fw, x1 + 0.40 * fw)):
		a, b = int(max(a, 0)), int(min(b, im.width))
		if b - a < 8 or yb <= ya:
			return None
		out.append(float((lum[max(ya, 0):yb, a:b] < st["dark_surround"]["luma_below"]).mean()))
	return out


def _issue(issues, id_, level, short, text):
	issues.append({"id": id_, "level": level, "short": short, "text": text})


def _graded(value, warn, fail, low=True):
	"""'fail', 'warn' or None for a value against its two limits (below them when low, above them when not)."""
	if low:
		return "fail" if value < fail else "warn" if value < warn else None
	return "fail" if value > fail else "warn" if value > warn else None


def analyse_photo(det, st, seg=None):
	"""Everything the checker says about one photo: its detection answer in, a dict out."""
	path = det.get("path") or det["source"]
	out = {"name": os.path.splitext(os.path.basename(det["source"]))[0], "source": det["source"], "path": path,
	       "found": bool(det.get("found")), "numbers": {}, "issues": [], "yaw": None, "bin": None}
	issues = out["issues"]
	if "size" not in det:
		_issue(issues, "unreadable", "fail", "Cannot open", f"This file cannot be opened as a picture ({det.get('error', 'unknown error')}).")
		out["level"] = "fail"
		return out
	w, h = det["size"]
	n = out["numbers"]
	n["width"], n["height"] = w, h
	im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
	g = _graded(min(w, h), st["photo_size"]["warn_below"], st["photo_size"]["fail_below"])
	if g:
		need = st["photo_size"]["warn_below"]
		_issue(issues, "photo_size", g, f"Small photo: {min(w, h)} px", f"The photo is only {w} x {h} px; its shorter side should be at least {need} px.")
	n["exif_focal_35mm"] = det.get("focal_35mm")      # missing lens data is said once for the set, not on every photo
	if not det.get("found"):
		hair, skin = back_view_share(im, st)
		out["numbers"]["hair_share"], out["numbers"]["skin_share"] = round(hair, 2), round(skin, 2)
		if (hair >= st["back_view"]["min_hair_share"] and skin <= st["back_view"]["max_skin_share"]
		        and h <= st["back_view"]["max_aspect"] * w):
			out["bin"] = "back"
			_issue(issues, "back", "note", "Back view, no face",
			       "Back view: no face to find, as expected. It cannot be pinned, and it helps the back of the head only.")
		else:
			_issue(issues, "no_face", "fail", "No face found",
			       "No face was found. It may be too small, too blurred, hidden or turned right away. Try a closer, sharper photo, or add pins by hand. "
			       "If this is meant to be the back of the head, that is fine, but the checker could not tell.")
		out["level"] = _worst(issues)
		return out
	pts = np.array(det["px"], np.float64)
	out["yaw"] = round(head_turn(pts), 1)
	out["bin"] = bin_of(out["yaw"], st)
	roll = head_roll(pts)
	n["roll"] = round(roll, 1)
	if abs(roll) >= st["roll"]["side_above"]:
		# the landmarks of a face on its side read as a strong head turn (a "profile"): do not count it as any angle
		out["bin"] = None
		what = "upside down" if abs(roll) > 135 else "on its side"
		_issue(issues, "sideways", "fail", f"Photo is {what}: turn it",
		       f"This photo is {what}: turn it so the head is upright, then add it again. Until then its angle is not counted.")
		out["level"] = _worst(issues)
		return out
	n["face_px"] = round(float(det.get("face_px") or np.linalg.norm(pts[10, :2] - pts[152, :2])), 1)
	n["yaw"] = out["yaw"]
	# size
	g = _graded(n["face_px"], st["face_px"]["warn_below"], st["face_px"]["fail_below"])
	if g:
		_issue(issues, "face_px", g, f"Face small: {n['face_px']:.0f} px",
		       f"The face is only {n['face_px']:.0f} px tall (forehead to chin); it should be at least {st['face_px']['warn_below']} px, or the texture comes out soft.")
	# sharpness
	sharp = face_sharpness(im, pts, st["sharpness"]["crop_height"])
	n["sharpness"] = round(sharp, 1)
	g = _graded(sharp, st["sharpness"]["warn_below"], st["sharpness"]["fail_below"])
	if g and n["face_px"] >= st["face_px"]["fail_below"]:        # a tiny face is soft because it is tiny: that is said already
		_issue(issues, "sharpness", g, f"Blurred: {sharp:.0f}",
		       f"Blurred: sharpness {sharp:.0f}, needs {st['sharpness']['warn_below']}. Hold the camera still, or focus on the face.")
	# exposure on the skin
	rgb = np.asarray(im)
	skin = _region(im.size, [pts[OVAL, :2]], [pts[LIPS, :2], pts[EYES[0], :2], pts[EYES[1], :2], pts[BROWS[0], :2], pts[BROWS[1], :2]])
	seg_used = False
	if seg is not None:
		try:
			m = np.asarray(seg.skin_mask(im, pts)) > 0
			if m.shape == skin.shape and (m & skin).sum() > 200:
				skin, seg_used = m & skin, True
		except Exception:
			pass
	n["masks_used"] = seg_used
	if skin.sum() > 200:
		lum = _luma(rgb)[skin]
		n["skin_mean"] = round(float(lum.mean()), 1)
		e = st["exposure"]
		n["clipped_pct"] = round(float((lum >= e["clipped_level"]).mean() * 100), 2)
		n["crushed_pct"] = round(float((lum <= e["crushed_level"]).mean() * 100), 2)
		g = _graded(n["clipped_pct"], e["clipped_warn_pct"], e["clipped_fail_pct"], low=False)
		if g:
			_issue(issues, "clipped", g, f"Too bright: {n['clipped_pct']:.0f}% washed out",
			       f"Too bright: {n['clipped_pct']:.0f}% of the skin is pure white, so its colour is lost. Lower the exposure and shoot again.")
		g = _graded(n["crushed_pct"], e["crushed_warn_pct"], e["crushed_fail_pct"], low=False)
		if g:
			_issue(issues, "crushed", g, f"Too dark: {n['crushed_pct']:.0f}% black",
			       f"Too dark: {n['crushed_pct']:.0f}% of the skin is black, so its detail is lost. Add light and shoot again.")
		g = _graded(n["skin_mean"], e["dark_warn_below"], e["dark_fail_below"])
		if g:
			_issue(issues, "dark", g, f"Dark: skin {n['skin_mean']:.0f} of 255", f"Dark: the skin averages {n['skin_mean']:.0f} of 255. Add light so the colour can be read.")
		g = _graded(n["skin_mean"], e["bright_warn_above"], e["bright_fail_above"], low=False)
		if g:
			_issue(issues, "bright", g, f"Bright: skin {n['skin_mean']:.0f} of 255", f"Bright: the skin averages {n['skin_mean']:.0f} of 255. Lower the exposure.")
		# one cheek in shadow
		if abs(out["yaw"]) < st["side_light"]["max_yaw"]:
			cx = pts[168, 0]
			xs = np.arange(skin.shape[1])[None, :]
			a_, b_ = skin & (xs < cx), skin & (xs >= cx)
			if a_.sum() > 100 and b_.sum() > 100:
				la, lb = _luma(rgb)[a_].mean(), _luma(rgb)[b_].mean()
				n["side_ratio"] = round(float(max(la, lb) / max(min(la, lb), 1.0)), 2)
				g = _graded(n["side_ratio"], st["side_light"]["warn_above"], st["side_light"]["fail_above"], low=False)
				if g:
					_issue(issues, "side_light", g, f"Harsh side light: {n['side_ratio']:.1f} to 1",
					       f"Harsh light from one side: one cheek is {n['side_ratio']:.1f} times brighter than the other. Use soft, even light.")
	# forehead: a hood, hat or fringe
	if abs(out["yaw"]) < st["forehead"]["max_yaw"] and skin.sum() > 200:
		fh = _region(im.size, [pts[FOREHEAD, :2]]) & ~skin
		lum_all = _luma(rgb)
		cheeks = skin & (np.arange(skin.shape[0])[:, None] > pts[1, 1] - 0.05 * n["face_px"])
		# the patch just above the eyebrows: skin on a bare forehead, dark under a hood, hat or fringe
		fp = n["face_px"]
		ytop = float(pts[[105, 66, 107, 334, 296, 336], 1].min())
		xa, xb = float(pts[107, 0]), float(pts[336, 0])
		dx = 0.1 * abs(xb - xa)
		patch = np.zeros(skin.shape, bool)
		y0, y1, x0, x1 = int(ytop - 0.14 * fp), int(ytop - 0.03 * fp), int(min(xa, xb) - dx), int(max(xa, xb) + dx)
		patch[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = True
		# the whole forehead, brows to the top of the face outline, in four bands: a dark band over the upper
		# forehead leaves the patch just above the brows bare, so each band is measured
		ytop_face = float(pts[10, 1])
		bands = []
		if ytop - ytop_face > 0.05 * fp:
			edges = np.linspace(ytop - 0.01 * fp, ytop_face, st["forehead"]["bands"] + 1)
			for b0, b1 in zip(edges[1:], edges[:-1]):
				ya_, yb_ = int(max(b0, 0)), int(max(b1, 0))
				if yb_ - ya_ >= 2:
					bands.append(lum_all[ya_:yb_, max(x0, 0):max(x1, 0)].mean())
		if seg is not None and hasattr(seg, "hair_mask"):
			try:
				hm = np.asarray(seg.hair_mask(im, pts)) > 0
				share = float((hm & fh).sum() / max(fh.sum(), 1))
				n["forehead_covered_pct"] = round(share * 100, 1)
				if share > 0.25:
					_issue(issues, "forehead", "fail" if share > 0.5 else "warn", f"Hair or hood on forehead: {share * 100:.0f}%",
					       f"Hair, a hood or a hat covers {share * 100:.0f}% of the forehead, so its skin cannot be used.")
			except Exception:
				fh = fh
		elif patch.sum() > 100 and cheeks.sum() > 100:
			cheek_l = max(lum_all[cheeks].mean(), 1.0)
			r = float(lum_all[patch].mean() / cheek_l)
			if bands:
				r = min(r, float(min(bands) / cheek_l))                  # the darkest band stands for the forehead
				n["forehead_band_drop"] = round(float(bands[-1] / max(max(bands[:-1] or bands), 1.0)), 2)
			n["forehead_ratio"] = round(r, 2)
			g = _graded(r, st["forehead"]["warn_below"], st["forehead"]["fail_below"])
			drop = _graded(n.get("forehead_band_drop", 1.0), st["forehead"]["drop_warn_below"], st["forehead"]["drop_fail_below"])
			if drop and (g is None or (drop == "fail" and g == "warn")):
				g = drop                                             # the top of the forehead is far darker than its lower part
			if g:
				_issue(issues, "forehead", g, "Hood or hair over forehead?",
				       f"The forehead is much darker than the cheeks ({r:.2f} times): a hood, hat or fringe may cover it. "
				       "This is a rough check; skin masks make it exact.")
	# dark all round the face: a hood, a hat or a dark background
	sides = _side_darkness(im, pts, st)
	if sides is not None:
		n["dark_surround"] = round(min(sides), 2)
		if min(sides) >= st["dark_surround"]["min_share"]:
			_issue(issues, "surround", "warn", "Dark all round the face",
			       "It is dark on both sides of the face: a hood, a hat or a dark background. A hood shades the face and hides the hairline, "
			       "and the texture would carry that. Skin masks tell a hood from a dark background; for now check it by eye.")
	# expression
	bs = det.get("blendshapes") or {}
	smile = max(bs.get("mouthSmileLeft", 0), bs.get("mouthSmileRight", 0))
	opened = max(bs.get("jawOpen", 0), bs.get("mouthFunnel", 0), bs.get("mouthPucker", 0))
	n["smile"], n["mouth_open"] = round(float(smile), 2), round(float(opened), 2)
	if max(smile, opened) > st["expression"]["warn_above"]:
		what = "Smiling" if smile >= opened else "Mouth open"
		_issue(issues, "expression", "warn", f"{what}: {max(smile, opened):.2f}",
		       f"{what} (score {max(smile, opened):.2f}). Mark it as an expression photo (the monkey icon) so the face shape and the texture stay neutral.")
	# other faces
	faces = det.get("faces") or []
	if len(faces) > 1:
		sizes = sorted((f["face_px"] for f in faces), reverse=True)
		big = [s for s in sizes if s >= st["second_face"]["min_relative_size"] * sizes[0]]
		n["faces"] = len(big)
		if len(big) > 1:
			_issue(issues, "second_face", "fail", f"{len(big)} faces in the photo",
			       f"{len(big)} faces were found. Face-Off fits the first one it finds, which may be the wrong person. Crop the photo to one face.")
	out["level"] = _worst(issues)
	return out


def _worst(issues):
	return max((i["level"] for i in issues), key=LEVELS.index, default="ok")


# ---------------------------------------------------------------- the set
def number_names(photos):
	"""Two photos may share a name (front.jpg and front.png, or front.jpg from two folders): number the later ones
	front_2, front_3, as the session does (engine.add_detected), so each name says one photo. A file that cannot be
	opened takes no number: the session leaves it out."""
	used = set()
	for p in photos:
		name, k = p["name"], 2
		while name in used:
			name, k = f"{p['name']}_{k}", k + 1
		p["name"] = name
		if not any(i["id"] == "unreadable" for i in p["issues"]):
			used.add(name)


def analyse_set(photos, st):
	need = st["complete_set"]["need"]
	bins = {}
	for p in photos:
		if p.get("bin"):
			bins.setdefault(p["bin"], []).append(p["name"])
	missing = [b for b in need if len(bins.get(b, [])) < need[b]]
	have = [BIN_WORDS[b] + (f" ({len(bins[b])})" if len(bins[b]) > 1 else "") for b in BIN_WORDS if b in bins and b != "back"]
	line = "Have: " + (", ".join(have) if have else "nothing yet") + "."
	if missing:
		line += " Missing: " + ", ".join(BIN_WORDS[b] for b in missing) + "."
	if "back" in bins:
		line += f" Back view: {len(bins['back'])} (optional)."
	advice = ("The set is complete." if not missing else
	          "Take or make " + " and ".join(MAKE_WORDS[b] for b in missing[:3]) + (" and more" if len(missing) > 3 else "") + ".")
	if not any(p.get("found") for p in photos):
		advice = "No photo has a face Face-Off can find yet."
	notes = []
	lensless = [p["name"] for p in photos if p.get("numbers", {}).get("width") and not p["numbers"].get("exif_focal_35mm")]
	if lensless and len(lensless) == len([p for p in photos if p.get("numbers", {}).get("width")]):
		notes.append("No photo carries lens data, so Face-Off works out each lens itself. That is normal.")
	elif lensless:
		notes.append(f"{len(lensless)} photo(s) carry no lens data; Face-Off works out their lenses itself.")
	return {"bins": bins, "missing": missing, "complete": not missing, "line": line, "advice": advice, "notes": notes}


def analyse(detections, settings=None):
	"""The whole result for a list of detections (detect.py answers). Photos without a good reading come out too."""
	st = settings or load_settings()
	seg = _masks()
	photos = [analyse_photo(d, st, seg) for d in detections]
	number_names(photos)
	# exact or near copies
	seen = []                     # (photo, fingerprint) of the ones before
	for p in photos:
		try:
			mine = hash256(Image.open(p["path"]))
		except Exception:
			continue
		for other, theirs in seen:
			if float((mine != theirs).mean()) <= st["duplicates"]["max_difference"]:
				b = other["name"]
				p["numbers"]["duplicate_of"] = b
				_issue(p["issues"], "duplicate", "warn", f"Same picture as {b}",
				       f"This is the same picture as {b}. A second copy adds nothing and counts twice in the fit.")
				p["level"] = _worst(p["issues"])
				break
		seen.append((p, mine))
	result = {"photos": photos, "set": analyse_set(photos, st), "settings_file": SETTINGS_FILE,
	          "masks": _masks() is not None}
	return result


# ---------------------------------------------------------------- running it
def detect(paths, model, work, max_faces=4):
	"""Run detect.py (system Python) on the photos; returns its answers. Its PROGRESS lines pass through."""
	os.makedirs(work, exist_ok=True)
	out = os.path.join(work, "detections.json")
	r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "detect.py"), "--max-faces", str(max_faces), out, model,
	                    os.path.join(work, "upright"), *paths])
	if r.returncode != 0:
		raise SystemExit("face detection failed")
	with open(out, encoding="utf-8") as f:
		return json.load(f)


def expand(paths):
	"""Photos from a mix of files and folders (a folder gives its pictures, sorted)."""
	out = []
	for p in paths:
		if os.path.isdir(p):
			out += [os.path.join(p, f) for f in sorted(os.listdir(p), key=lambda s: (len(s), s)) if f.lower().endswith(IMAGE_TYPES)]
		else:
			out.append(p)
	return [os.path.abspath(p) for p in out]


def short_of(p):
	"""The one line that stands for a photo in the panel and the table."""
	worst = [i for i in p["issues"] if i["level"] == p["level"]]
	if p["level"] == "ok":
		return "Good"
	return "; ".join(i["short"] for i in worst[:2]) if worst else ""


def table(result):
	rows = [f"{'photo':14} {'level':6} {'turn':>6} {'face px':>8} {'sharp':>6} {'skin':>5}  what"]
	for p in result["photos"]:
		n = p["numbers"]
		turn = str(int(round(p["yaw"]))) if p["yaw"] is not None else "-"
		said = "; ".join(i["short"] for i in p["issues"] if i["level"] != "ok") or "Good"
		rows.append(f"{p['name'][:14]:14} {p['level']:6} {turn:>6} {n.get('face_px', '-'):>8} "
		            f"{n.get('sharpness', '-'):>6} {n.get('skin_mean', '-'):>5}  {said}")
	rows.append("")
	rows.append(result["set"]["line"])
	rows.append(result["set"]["advice"])
	rows += result["set"].get("notes", [])
	return chr(10).join(rows)


def _font(size):
	for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
		try:
			return ImageFont.truetype(name, size)
		except OSError:
			pass
	return ImageFont.load_default()


def _wrap(draw, text, font, width):
	lines, line = [], ""
	for word in text.split():
		t = (line + " " + word).strip()
		if draw.textlength(t, font=font) <= width or not line:
			line = t
		else:
			lines.append(line)
			line = word
	return lines + ([line] if line else [])


def sheet(result, path, tile=320, columns=4):
	"""The contact sheet: each photo with a coloured frame (green good, amber warning, red cross, grey note), its
	face box and its reasons below, then the photo set line."""
	colours = {"ok": (60, 170, 80), "note": (110, 150, 210), "warn": (230, 160, 30), "fail": (210, 60, 60)}
	font, small = _font(14), _font(12)
	photos = result["photos"]
	cols = min(columns, max(len(photos), 1))
	rows = -(-len(photos) // cols)
	text_h = 150
	W = cols * (tile + 12) + 12
	cell_h = tile + text_h + 12
	probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
	foot = _wrap(probe, " ".join([result["set"]["line"], result["set"]["advice"]] + result["set"].get("notes", [])), font, W - 24)
	H = rows * cell_h + 12 + 22 * len(foot) + 16
	img = Image.new("RGB", (W, H), (36, 38, 42))
	d = ImageDraw.Draw(img)
	for i, p in enumerate(photos):
		x, y = 12 + (i % cols) * (tile + 12), 12 + (i // cols) * cell_h
		col = colours[p["level"]]
		try:
			im = ImageOps.exif_transpose(Image.open(p["path"])).convert("RGB")
			sc = tile / max(im.size)
			im = im.resize((max(1, round(im.width * sc)), max(1, round(im.height * sc))))
		except Exception:
			im, sc = Image.new("RGB", (tile, tile), (70, 70, 70)), 1.0
		ox, oy = x + (tile - im.width) // 2, y + (tile - im.height) // 2
		img.paste(im, (ox, oy))
		d.rectangle((x - 3, y - 3, x + tile + 2, y + tile + 2), outline=col, width=4)
		d.rectangle((x, y + tile + 6, x + tile, y + tile + text_h - 2), fill=(48, 50, 56))
		d.text((x + 6, y + tile + 10), f"{p['name']}  {'GOOD' if p['level'] == 'ok' else p['level'].upper()}" + (f"  turn {round(p['yaw'])}" if p["yaw"] is not None else ""),
		       fill=col, font=font)
		ty = y + tile + 30
		reasons = [i["text"] for i in p["issues"] if i["level"] != "ok"] or ["Good photo."]
		for r in reasons:
			for ln in _wrap(d, r, small, tile - 12)[:4]:
				if ty < y + tile + text_h - 14:
					d.text((x + 6, ty), ln, fill=(225, 225, 230), font=small)
					ty += 14
	y = rows * cell_h + 16
	for ln in foot:
		d.text((12, y), ln, fill=(235, 235, 240), font=font)
		y += 22
	os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
	img.save(path, quality=90)
	return path


def utf8_output():
	"""Print any file name, whatever the console's code page (a pipe on Windows is cp1252 and cannot hold Arabic)."""
	for stream in (sys.stdout, sys.stderr):
		try:
			stream.reconfigure(encoding="utf-8", errors="replace")
		except (AttributeError, ValueError):
			pass


def make_work():
	"""A temporary folder for one run only (never a fixed name shared between runs); the caller removes it."""
	import tempfile
	return tempfile.mkdtemp(prefix="faceoff_check_")


def keep_sources(result, work):
	"""Photos that were saved upright inside the temporary folder point back to their own files once it is gone."""
	for p in result["photos"]:
		if os.path.normcase(os.path.abspath(p["path"])).startswith(os.path.normcase(os.path.abspath(work))):
			p["upright_copy"] = False
			p["path"] = p["source"]
	return result


def run_command(out_json, model, work, photos):
	"""Used by the panel: `work` is only where to put the folder; the run uses and removes its own."""
	import shutil
	mine = make_work()
	try:
		dets = detect(photos, model, mine)
		print(f"PROGRESS {len(photos)} {len(photos) + 1} Checking the photos", flush=True)
		result = keep_sources(analyse(dets), mine)
	finally:
		shutil.rmtree(mine, ignore_errors=True)
	with open(out_json, "w", encoding="utf-8") as f:
		json.dump(result, f, indent=1)
	print(f"PROGRESS {len(photos) + 1} {len(photos) + 1} Photos checked", flush=True)


def free_names(out, stem="photo_check"):
	"""(json path, picture path) for a new check in `out`: never an existing file; a number is added when an earlier
	check is there ("photo_check_2.json")."""
	n = 1
	while True:
		tag = stem if n == 1 else f"{stem}_{n}"
		a, b = os.path.join(out, tag + ".json"), os.path.join(out, tag + ".jpg")
		if not (os.path.exists(a) or os.path.exists(b)):
			return a, b
		n += 1


def check_command(paths, out):
	import shutil
	model = os.path.join(HERE, "models", "face_landmarker.task")
	photos = expand(paths)
	if not photos:
		sys.exit("no photos found")
	os.makedirs(out, exist_ok=True)
	jpath, ipath = free_names(out)
	work = make_work()
	try:
		result = analyse(detect(photos, model, work))
		sheet(result, ipath)
		keep_sources(result, work)
	finally:
		shutil.rmtree(work, ignore_errors=True)
	with open(jpath, "w", encoding="utf-8") as f:
		json.dump(result, f, indent=1)
	print(table(result))
	if os.path.basename(jpath) != "photo_check.json":
		print("An earlier check is already in", out, "- it was kept; this one is numbered.")
	print("wrote", jpath, "and", ipath)
	return result


def cli_main(argv):
	"""`cli.py check-photos <files or folders> [--out dir]` (cli.py hands over here)."""
	import argparse
	ap = argparse.ArgumentParser(prog="cli.py check-photos", description="Look at photos before fitting.")
	ap.add_argument("paths", nargs="+", metavar="photo-or-folder")
	ap.add_argument("--out", default=os.path.join(os.getcwd(), "photo_check"),
	                help="where to write photo_check.json and photo_check.jpg (default: a photo_check folder here; an earlier "
	                     "check in it is kept, the new files are numbered)")
	a = ap.parse_args(argv)
	check_command(a.paths, os.path.abspath(a.out))


if __name__ == "__main__":
	utf8_output()
	if sys.argv[1] == "run":
		run_command(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
	elif sys.argv[1] == "check":
		cli_main(sys.argv[2:])
