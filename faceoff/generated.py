# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Generated (painted) views in a session (P6-02). No Blender in this file, so the engine, the command line and the
tests all use it.

A generated view is a picture made by an image generator from the photos, not a photograph. It is added to the session
as an ordinary view with extra keys, all optional (a view without them is a photo, exactly as before, so older sessions
mean the same and the session format number is unchanged):

    kind            "generated" (absent or "photo": a photograph)
    weight          how much its face points count, as a share of a photo's (default 0.2)
    outline_weight  the same for the face-outline points (default 0.5)
    weight_base     the weight it was given when added; `weight` is this, or half of it after a failed consistency check
    consistency     {"ok", "ratio", "message", ...} what the last check said, in words, for the panel
    use_in_texture  false (the existing per-photo flag): generated views stay out of the texture

    tag(view)                        turn a freshly added view into a generated one
    pin_scale(view, pins, oval)      the factor for each pin's weight (engine._build_views calls this)
    consistency(session)             after a fit: lower the weight of a generated view that does not agree with the photos
"""
import numpy as np

WEIGHT = 0.2
OUTLINE_WEIGHT = 0.5
MISS_FACTOR = 2.0            # a generated view that misses by more than this times the photos' median is a different face
PEAK_FACTOR = 2.5            # or whose worst point misses by more than this times the photos' median worst point
RATIO_TOLERANCE = 0.12       # or whose face proportions differ by more than this share (or 1.5 times the photos' own spread)
FRONT_MAX_YAW = 20
# "same person" needs strong evidence. All of these must hold, or the message says it could not be confirmed:
CONFIRM_MISS = 0.8           # its landmark miss at most this times the photos' median (a render of the fitted head: about 0.5)
CONFIRM_MEAN_DEV = 0.08      # the mean difference of its face proportions from the photos' at most this share
CONFIRM_FEATURES = 5         # and at least this many proportions could be compared
CONFIRM_MAX_DEV = 0.12       # and none is further off than this
# Face proportions. Vertical ones are measured along the forehead-to-chin line and divided by the distance from the eye
# line to the chin, so a turn of the head hardly changes them (any view). Across ones are divided by the distance between
# the outer eye corners and are only compared between front views (yaw within FRONT_MAX_YAW). Together they include the
# height against the width, which a picture stretched one way spoils. Numbers are MediaPipe face mesh points.
ACROSS = {"mouth width": (61, 291), "nose width": (129, 358), "face width": (234, 454), "jaw width": (136, 365),
          "brow gap": (107, 336)}
NEED_POINTS = {33, 263, 152, 10, 2, 0, 17, 105, 334} | {i for pair in ACROSS.values() for i in pair}


def is_generated(view):
	return view.get("kind") == "generated"


def tag(view, weight=WEIGHT, outline_weight=OUTLINE_WEIGHT):
	view.update(kind="generated", weight=weight, weight_base=weight, outline_weight=outline_weight, use_in_texture=False)
	view.pop("consistency", None)
	return view


def pin_scale(view, pins, oval):
	"""A factor per pin for its weight: 1 for a photo; for a generated view the weight, or the outline weight for the
	face-outline points (`oval` is the set of their point numbers)."""
	if not is_generated(view):
		return 1.0
	w, o = float(view.get("weight", WEIGHT)), float(view.get("outline_weight", OUTLINE_WEIGHT))
	return np.array([o if p.get("lm") in oval else w for p in pins])


def _points(view):
	uv = {p["lm"]: np.array(p["uv"], float) for p in view["pins"] if p.get("kind") == "auto" and "lm" in p}
	return uv if NEED_POINTS <= set(uv) else None


def features(view):
	"""The face proportions of one view from its automatic pins: {name: number}. Vertical ones for any view, across
	ones only when the head is turned less than FRONT_MAX_YAW. {} when the points are missing."""
	uv = _points(view)
	if uv is None:
		return {}
	up = uv[152] - uv[10]
	if np.linalg.norm(up) <= 0:
		return {}
	up = up / np.linalg.norm(up)
	side = np.array([-up[1], up[0]])
	y = lambda i: float(uv[i] @ up)
	x = lambda i: float(uv[i] @ side)
	eye = (y(33) + y(263)) / 2
	e2c = y(152) - eye
	if e2c <= 0:
		return {}
	mouth = (y(0) + y(17)) / 2
	out = {"nose to mouth": (mouth - y(2)) / e2c, "mouth to chin": (y(152) - mouth) / e2c,
	       "eyes to nose": (y(2) - eye) / e2c, "brows to eyes": (eye - (y(105) + y(334)) / 2) / e2c,
	       "eyes to forehead": (eye - y(10)) / e2c}
	iod = abs(x(263) - x(33))
	if abs(view.get("yaw") or 0) <= FRONT_MAX_YAW and iod > 0:
		for k, (a, b) in ACROSS.items():
			out[k] = abs(x(b) - x(a)) / iod
		out["face height"] = (y(152) - y(10)) / iod
		out["eyes to chin"] = e2c / iod
	return out


def proportions(view):
	"""The proportions of a front view (the across ones and the face height), or None (turned, or points missing)."""
	f = features(view)
	return f if "face height" in f else None


def _reference(photos):
	"""Median of each proportion over the photos, and the tolerance for it: RATIO_TOLERANCE, or 1.5 times the
	photos' own largest difference from their median when that is more."""
	per = [f for f in (features(v) for v in photos) if f]
	ref, tol = {}, {}
	for k in {k for f in per for k in f}:
		vals = [f[k] for f in per if k in f]
		med = float(np.median(vals))
		ref[k] = med
		spread = max(abs(x / med - 1) for x in vals) if len(vals) > 1 and med else 0.0
		tol[k] = max(RATIO_TOLERANCE, 1.5 * spread)
	return ref, tol


def consistency(session):
	"""Compare each generated view with the photos after a fit. The evidence is the landmarks' miss in the fit (the
	average and the worst point, against the photos' medians) and the face proportions (see `features`).

	  - "different": the miss is MISS_FACTOR times the photos' (or the worst point PEAK_FACTOR times), or a proportion is
	    further off than its tolerance. The weight is halved and the reason written in `view["consistency"]["message"]`.
	  - "same": only when the evidence is strong (CONFIRM_*): a small miss, at least CONFIRM_FEATURES proportions compared,
	    all close. The message says "Consistent with your photos".
	  - otherwise "unsure": the message says "Could not confirm it is the same person" and why; the weight stays.
	A real person with a similar face passes the miss and the proportions of a MediaPipe mesh easily, which is why the
	check never says "same" for a middling miss. Idempotent: `weight` is always weight_base or half of it.
	Returns the names of the views whose weight was lowered."""
	views = session.get("views") or []
	photos = [v for v in views if not is_generated(v) and v.get("rms_px") is not None and v.get("cam")]
	# never 0: photos that fit exactly (a render of the head itself, a test) would divide by zero below, inside solve()
	med = max(float(np.median([v["rms_px"] for v in photos])), 1e-6) if photos else None
	peaks = [v["max_px"] for v in photos if v.get("max_px") is not None]
	med_peak = float(np.median(peaks)) if peaks else None
	ref, tol = _reference(photos)
	lowered = []
	for v in views:
		if not is_generated(v):
			continue
		base = float(v.get("weight_base", v.get("weight", WEIGHT)))
		v["weight_base"] = base
		reasons, doubts, info = [], [], {}
		if med is None or v.get("rms_px") is None:
			info.update(ok=True, state="unchecked", message="Not checked yet: fit the head first.")
			v["consistency"] = info
			v["weight"] = base
			continue
		info["ratio"] = round(v["rms_px"] / med, 2)
		if v["rms_px"] > MISS_FACTOR * med:
			reasons.append(f"its face points miss by {v['rms_px']:.1f} px, {info['ratio']:.1f} times the photos' median of {med:.1f} px")
		elif info["ratio"] > CONFIRM_MISS:
			doubts.append(f"its face points miss by {info['ratio']:.1f} times the photos' median, which a different person could also do")
		if med_peak and v.get("max_px") is not None:
			info["peak_ratio"] = round(v["max_px"] / med_peak, 2)
			if info["peak_ratio"] > PEAK_FACTOR:
				reasons.append(f"its worst point misses by {v['max_px']:.1f} px, {info['peak_ratio']:.1f} times the photos' worst")
			elif info["peak_ratio"] > 1.0 and not reasons:
				doubts.append("its worst point misses more than the photos' do")
		mine = features(v)
		dev = {k: abs(mine[k] / ref[k] - 1) for k in mine if k in ref and ref[k]}
		info["features_compared"] = len(dev)
		if dev:
			worst = max(dev, key=lambda k: dev[k] / tol[k])
			info["proportion_difference"] = round(dev[worst], 3)
			info["proportion_mean"] = round(float(np.mean(list(dev.values()))), 3)
			if dev[worst] > tol[worst]:
				reasons.append(f"its {worst} is {dev[worst] * 100:.0f}% off the photos'")
			elif info["proportion_mean"] > CONFIRM_MEAN_DEV or dev[worst] > CONFIRM_MAX_DEV:
				doubts.append(f"its {worst} is {dev[worst] * 100:.0f}% off the photos'")
		if len(dev) < CONFIRM_FEATURES:
			doubts.append(f"only {len(dev)} face proportions could be compared with the photos'")
		if reasons:
			v["weight"] = round(base * 0.5, 4)
			info.update(ok=False, state="different",
			            message="Looks like a different face: weight lowered to %g (%s)." % (v["weight"], "; ".join(reasons)))
			lowered.append(v["name"])
		elif doubts:
			v["weight"] = base
			info.update(ok=True, state="unsure",
			            message="Could not confirm it is the same person (%s). Look at the picture yourself; the weight stays %g." % (
			                "; ".join(doubts[:2]), base))
		else:
			v["weight"] = base
			info.update(ok=True, state="same",
			            message="Consistent with your photos (its misses are %.1f times the photos' median; %d face proportions agree)." % (
			                info["ratio"], len(dev)))
		v["consistency"] = info
	return lowered
