# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Fit hints (P2-03b): where the next hand pin would help most. Numpy only, no Blender: the tests and the command
line use it as it is. fit_hints.py gathers the numbers from a session; this file ranks them.

A hint is a ready-made pin: the photo, the vertex, where the vertex is drawn now ("at") and where the photo wants it
("to"), in image units like a pin's "uv". On the command line it prints as `photo:x1,y1>x2,y2`, which is exactly
what `cli.py pin --pin` takes.

The score of a region on a photo (RESEARCH.md 7.3):

    score = p75(miss in px) * (1 - mean confidence) * facing

where `facing` is how squarely that photo's camera sees the region (the mean of normal . direction to the camera over
the region's vertices, 0 for a vertex turned away). A region takes its best photo; the top regions are the hints.
A region that no pin and no outline pair touches has no miss to measure: nothing checks it, so it is scored as if
it missed as badly as the worst part that was measured on that photo (at least FLOOR_PX). A part held by nothing but
stiffness then comes first unless a measured part is both worse and less sure. The hint is simply "pin here": at and
to are the same spot, the region's middle as the photo sees it. A region held by pins that all meet their targets scores nothing,
so an expert who has pinned the head down stops being asked.
"""
import numpy as np

try:
	from . import confidence as CF
except ImportError:                       # used as a plain module (the command line, the tests without Blender)
	import confidence as CF

# regions that are named left and right (the person's own sides, as MediaPipe and the ARKit shapes do)
SIDED = ("jaw", "cheeks", "eyes", "ears")
NAMES = {"jaw": "jaw and chin", "cheeks": "cheek", "mouth": "mouth", "nose": "nose", "eyes": "eye",
         "forehead": "forehead and brows", "ears": "ear", "skull": "skull", "neck": "neck"}
FLOOR_PX = 4.0          # the least miss a part with nothing to measure is scored at
MIN_FACING = 0.2        # a photo sees a region well enough to be asked to pin it above this
MIN_SCORE = 0.4         # below this the region needs no pin (px)
MIN_SIGHT = 0.1         # a vertex counts as seen from a photo above this normal . view direction
K = 3                   # hints kept


def region_codes(index, x, regions):
	"""Code of each vertex: region index * 2 + side (1 the person's left, x > 0; unsided regions have side 0).
	index: region index into `regions` (regions.REGIONS) for each vertex, x: the vertices' x."""
	index = np.asarray(index, int)
	sided = np.array([r in SIDED for r in regions])[index]
	return index * 2 + (sided & (np.asarray(x) > 0)).astype(int)


def code_name(code, regions):
	"""'Left jaw and chin', 'Skull' ... for a code of region_codes (the person's own left and right)."""
	name = regions[int(code) // 2]
	text = NAMES.get(name, name)
	if name in SIDED:
		text = ("left " if int(code) % 2 else "right ") + text
	return text[:1].upper() + text[1:]


def p75(values):
	"""The 75th percentile (as numpy's default gives it), without numpy's per-call cost: a hundred regions a fit."""
	a = sorted(values)
	if not a:
		return 0.0
	at = 0.75 * (len(a) - 1)
	lo = int(at)
	hi = min(lo + 1, len(a) - 1)
	return float(a[lo] + (a[hi] - a[lo]) * (at - lo))


def to_uv(size, p):
	"""A pixel position of the photo in image units (from the picture's centre, in widths, v down)."""
	w, h = size
	return [round((float(p[0]) - w / 2.0) / w, 5), round((float(p[1]) - h / 2.0) / w, 5)]


def miss_label(h):
	"""What the panel and the check picture say beside a hint."""
	if h["miss_px"] < 0.5:
		return f"{h['region']}: no pin holds it"
	return f"{h['region']}: misses by {h['miss_px']:.0f} px"


def pin_text(h, size):
	"""The hint as `cli.py pin --pin` takes it: photo:x1,y1>x2,y2 in the photo's own pixels."""
	w, hgt = size
	at, to = ([round(p[0] * w + w / 2.0, 1), round(p[1] * w + hgt / 2.0, 1)] for p in (h["at"], h["to"]))
	return f"{h['photo']}:{at[0]},{at[1]}>{to[0]},{to[1]}"


def rank(photos, code, conf_v, regions, vid=None, k=K, floor=FLOOR_PX):
	"""The top k hints. photos: one dictionary each of
	    name   the photo's name
	    size   (width, height) in pixels
	    px     (n, 2) where each of the n head vertices is drawn now, in pixels
	    cos    (n,) normal . direction to the camera (negative: turned away)
	    items  [{"i": vertex (0..n-1), "at": (x, y), "to": (x, y), "miss": px, "auto": True/False}]: what misses
	code (n,) region code (region_codes), conf_v (n,) confidence of each vertex, regions the region names,
	vid (n,) the mesh vertex number of each (default 0..n-1). -> [{"region", "photo", "v", "at", "to", "miss_px", "score"}]"""
	code = np.asarray(code, int)
	conf_v = np.asarray(conf_v, float)
	vid = np.arange(len(code)) if vid is None else np.asarray(vid, int)
	best = {}
	for ph in photos:
		per = {}
		for it in ph.get("items") or ():
			per.setdefault(int(code[it["i"]]), []).append(it["miss"])
		worst = max([floor] + [p75(m) for m in per.values()])
		cos = np.asarray(ph["cos"], float)
		sight = np.clip(cos, 0.0, 1.0)
		by_code = {}
		for it in ph.get("items") or ():
			by_code.setdefault(int(code[it["i"]]), []).append(it)
		for c in np.unique(code):
			mask = code == c
			facing = float(sight[mask].mean())
			if facing < MIN_FACING:
				continue
			seen = mask & (cos > MIN_SIGHT)
			conf = float(conf_v[seen].mean()) if seen.any() else float(conf_v[mask].mean())
			items = by_code.get(int(c), [])
			miss = p75([it["miss"] for it in items]) if items else worst
			score = miss * max(0.0, 1.0 - conf) * facing
			if score < MIN_SCORE or (int(c) in best and best[int(c)][0] >= score):
				continue
			if items:
				pool = [it for it in items if it.get("auto", True)] or items
				it = max(pool, key=lambda t: t["miss"])
				at, to, i, shown = it["at"], it["to"], it["i"], it["miss"]
			else:                                    # nothing measures it: the spot of the region the photo sees best
				idx = np.where(seen)[0] if seen.any() else np.where(mask)[0]
				mid = ph["px"][idx].mean(0)
				i = int(idx[np.argmin(((ph["px"][idx] - mid) ** 2).sum(1))])
				at = to = ph["px"][i]
				shown = 0.0
			best[int(c)] = (score, {"region": code_name(c, regions), "photo": ph["name"], "v": int(vid[i]),
			                        "at": to_uv(ph["size"], at), "to": to_uv(ph["size"], to),
			                        "miss_px": round(float(shown), 2), "score": round(score, 3)})
	ranked = sorted(best.values(), key=lambda t: -t[0])
	return [h for _, h in ranked[:k]]


def facing_of(conf_v, cos):
	"""A photo's bar: the mean confidence of the vertices that face its camera (confidence.photo_confidence)."""
	return CF.photo_confidence(conf_v, np.asarray(cos, float) > MIN_SIGHT)


def level_word(c):
	"""'well', 'weakly' or 'hardly': how firmly the photos hold what one photo sees (for the row beside the photo)."""
	return ("hardly", "weakly", "well")[int(CF.levels(c))]


def bar_fraction(c):
	"""0..1 for a progress bar: the confidence against the level where it counts as held (green)."""
	return float(min(1.0, max(0.0, c / CF.LEVELS["green"])))
