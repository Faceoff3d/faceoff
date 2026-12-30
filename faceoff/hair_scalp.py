# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Hair made by a rule instead of by hand (P7-07): buzz cuts, fades, stubble, short beards, goatees and moustaches.

Plain Python and numpy, no bpy. A style is a thin shell of the default head's own faces (the scalp, or the lower
face), lifted a fraction of a millimetre to a few millimetres off the skin, wearing a picture whose alpha says where
the hair is. Nothing is modelled strand by strand: the picture is computed, pixel by pixel, from where that pixel
lies on the head (a position map is drawn into the head's UV layout, then a field of rules is evaluated on it), so
the hairline and the fade stay sharp however coarse the head's mesh is, and the same rules give the same picture
for the same seed.

    generate(style_id, params, heads=None) -> dict        the files of a library entry, as arrays and a manifest
    write_entry(result, folder)                           write them (the layout of faceoff/hair_library.py)
    scalp_fields(P, lm, p) / face_fields(P, lm, p)         (presence 0..1, length in mm) at 3D points

Parameters (the "generator" block that is stored in the manifest, so a style can be rebuilt):
    type            "scalp", "stubble", "beard", "goatee" or "moustache"
    seed            any whole number
    colour          [r, g, b] sRGB 0..1, the style's own colour
    density         0..1 how thickly the hair stands where it is longer than 2 mm
    scalp:  hairline_raise (share of the face height, 0 = a normal hairline), recession (temples, 0..1),
            side_h, back_h (height of the side and back hairline as a share of the face height, up from the chin),
            soft_mm (how feathered the hairline is), top_mm (length on top), side_mm (length at the sides and back),
            fade_mm (how tall the fade zone is), fade_top (where the side length gives way to the top: share of the face
            height above the hairline, 0 = no fade, hair is top_mm everywhere)
    face:   length_mm, cheek (share of the face height: where the cheek line is), neck (share: how far down the neck),
            moustache (true: the lip is covered too), soft_mm, ...
"""
import json
import os
import struct
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.join(HERE, "data", "hair")
SIZE = 1024
SOLID_MM = 2.0          # hair at least this long fills its pixels; shorter hair thins out to bare skin at 0 mm
SHELL_MM = 0.6          # a shell stands at least this far off the skin (no z-fighting at a few metres)
_cache = {}


# ---------------------------------------------------------------- the heads
def load_heads():
	"""{kind: {co, tris, loop_total, loops, uv, mh}} from regions.npz (tools/export_head_regions.py)."""
	if "heads" not in _cache:
		with np.load(os.path.join(LIB_DIR, "regions.npz")) as z:
			_cache["heads"] = {k: {n: z[f"{k}_{n}"] for n in ("co", "tris", "loop_total", "loops", "uv", "mh")}
			                   for k in ("male", "female")}
	return _cache["heads"]


def landmarks(co):
	"""Where the parts of a head are: top, chin, the face height F between them, the skull's middle in y, and the
	heights of the nose base, mouth and cheek line (all in metres). h = (z - chin) / F is 0 at the chin, 1 at the top."""
	co = np.asarray(co, float)
	top = float(co[:, 2].max())
	mid = np.abs(co[:, 0]) < 0.004
	front = co[mid & (co[:, 1] < -0.1)]
	chin = float(front[:, 2].min())
	F = top - chin
	band = co[(co[:, 2] > top - 0.12) & (co[:, 2] < top - 0.07)]
	cy = float((band[:, 1].min() + band[:, 1].max()) / 2)
	chin_y = float(front[np.argmin(front[:, 2]), 1])
	return {"top": top, "chin": chin, "F": F, "cy": cy, "chin_y": chin_y}


def _smooth(x):
	x = np.clip(x, 0.0, 1.0)
	return x * x * (3.0 - 2.0 * x)


def _ramp(x, a, b):
	"""0 below a, 1 above b, smooth between (b < a runs the other way)."""
	return _smooth((np.asarray(x, float) - a) / (b - a))


# ---------------------------------------------------------------- the fields
# azimuth nodes (degrees from the front) and the hairline's height there, as a share of the face height from the chin
HAIRLINE_AZ = np.array([0.0, 25.0, 50.0, 75.0, 100.0, 135.0, 180.0])
HAIRLINE_H = np.array([0.835, 0.83, 0.80, 0.665, 0.60, 0.36, 0.30])


def _noise(P, seed, scale_mm):
	"""Smooth value noise in 3D, -1..1, features about scale_mm across (cheap sum of three sines, enough to keep a
	hairline from looking ruled)."""
	r = np.random.RandomState(seed & 0x7FFFFFFF)
	k = r.uniform(0.6, 1.4, (3, 3)) * (2 * np.pi / (scale_mm / 1000.0))
	ph = r.uniform(0, 2 * np.pi, 3)
	return (np.sin(P @ k[0] + ph[0]) + np.sin(P @ k[1] + ph[1]) + np.sin(P @ k[2] + ph[2])) / 3.0


def scalp_fields(P, lm, p):
	"""Presence (0..1: the share of pixels that carry a hair) and length (mm) of scalp hair at points P (n, 3)."""
	P = np.asarray(P, float)
	F = lm["F"]
	h = (P[:, 2] - lm["chin"]) / F
	az = np.degrees(np.abs(np.arctan2(P[:, 0], -(P[:, 1] - lm["cy"]))))
	line = np.interp(az, HAIRLINE_AZ, HAIRLINE_H).astype(float)
	# the sides and the back can be set apart from the front: side_h at 100 degrees, back_h at 180
	line = line + (p.get("side_h", HAIRLINE_H[4]) - HAIRLINE_H[4]) * _ramp(az, 50, 90) * (1.0 - _ramp(az, 120, 160)) 		+ (p.get("back_h", HAIRLINE_H[6]) - HAIRLINE_H[6]) * _ramp(az, 110, 170)
	rec = float(p.get("recession", 0.0))
	line = line + float(p.get("hairline_raise", 0.0)) * (1.0 - _ramp(az, 20, 70)) \
		+ rec * 0.11 * np.exp(-((az - 52.0) / 22.0) ** 2) + rec * 0.04 * np.exp(-((az - 20.0) / 20.0) ** 2)
	burn = float(p.get("sideburn", 0.0))                     # hair in front of the ear, down to about its middle
	if burn:
		w = burn * _ramp(az, 62, 70) * (1.0 - _ramp(az, 82, 88))
		line = line * (1.0 - w) + np.minimum(line, 0.47) * w
	soft = float(p.get("soft_mm", 8.0)) / 1000.0 / F          # in h units
	nz = _noise(P, p.get("seed", 0) + 11, 9.0)
	d = (h - line) + nz * soft * 0.7
	edge = _ramp(d, 0.0, max(soft, 1e-4))
	# length: the sides and the back are cut to side_mm, the top grows to top_mm above the fade
	top_mm, side_mm = float(p.get("top_mm", 2.0)), float(p.get("side_mm", p.get("top_mm", 2.0)))
	fade_top = float(p.get("fade_top", 0.0))
	if fade_top > 0:
		# the fade starts at the cut line, as a share of the face height above it, and reaches top_mm at fade_top
		fade_zone = max(float(p.get("fade_zone", 0.18)), 1e-3)
		t = _ramp(h - fade_top, 0.0, fade_zone)
		length = side_mm + (top_mm - side_mm) * t
		# below the cut line the fade runs from bare skin (0 mm) at the hairline up to side_mm
		low = _ramp(h - line, 0.0, float(p.get("fade_h", 0.10)))
		length = np.where(h < fade_top + fade_zone, length * low ** float(p.get("fade_curve", 1.0)), length)
	else:
		length = np.full(len(P), top_mm)
	length = length * (1.0 + 0.10 * _noise(P, p.get("seed", 0) + 29, 14.0))
	pres = float(p.get("density", 1.0)) * _ramp(length, 0.0, SOLID_MM) ** 0.8 * edge
	part = float(p.get("part_line", 0.0)) / 1000.0           # a parting: a line of bare skin over the front and top
	if part:
		px = float(p.get("part", 0.5)) * 0.055
		gate = _ramp(h, 0.76, 0.84) * (1.0 - _ramp(P[:, 1] - lm["cy"], 0.02, 0.05))
		pres = pres * (1.0 - 0.95 * gate * np.exp(-((P[:, 0] - px - _noise(P, p.get("seed", 0) + 3, 30.0) * 0.001) / part) ** 2))
	return np.clip(pres, 0.0, 1.0), np.where(edge > 0.0, length, 0.0)


def _mouth_hole(x, h, p):
	"""1 where the lips and the mouth opening are: hair never covers them."""
	return (1.0 - _ramp(np.abs(x), 0.027, 0.034)) * (1.0 - _ramp(np.abs(h - 0.225), 0.030, 0.040))


def face_fields(P, lm, p):
	"""Presence and length (mm) of hair on the lower face at points P."""
	P = np.asarray(P, float)
	F = lm["F"]
	x = P[:, 0]
	ax = np.abs(x)
	h = (P[:, 2] - lm["chin"]) / F
	y = P[:, 1]
	kind = p["type"]
	soft = float(p.get("soft_mm", 6.0)) / 1000.0
	sh = soft / F
	nz = _noise(P, p.get("seed", 0) + 5, 10.0) * soft * 0.4
	nzh = nz / F
	front = _ramp(y, lm["cy"] + 0.045, lm["cy"] + 0.015)              # not past the ears
	hole = 1.0 - _mouth_hole(x, h, p)
	member = np.zeros(len(P))
	if kind in ("stubble", "beard"):
		cheek = float(p.get("cheek", 0.40 if kind == "stubble" else 0.38))
		cheek_h = cheek - 0.10 * (1.0 - np.clip(ax / 0.065, 0.0, 1.0)) ** 1.5      # the line dips towards the nose
		neck = float(p.get("neck", -0.10))
		up = 1.0 - _ramp(h + nzh, cheek_h - sh, cheek_h + sh * 0.2)        # below the cheek line
		down = _ramp(h + nzh, neck - sh, neck + sh)                         # above the neck line
		member = up * down * front
		if not p.get("moustache", True):
			member = member * (1.0 - _ramp(h, 0.255, 0.28) * _ramp(ax, 0.045, 0.02) * (h > 0.25))
		member = member * hole
	elif kind == "goatee":
		w = float(p.get("width", 0.030))
		reach = float(p.get("reach", 0.21))
		shape = (1.0 - _ramp(ax + nz * 0.5, w, w + soft)) * (1.0 - _ramp(h + nzh, reach, reach + sh))
		shape = shape * _ramp(h + nzh, -0.045, -0.045 + sh) * (1.0 - _ramp(y, lm["chin_y"] + 0.025, lm["chin_y"] + 0.045))
		if p.get("moustache"):
			bar = (1.0 - _ramp(np.abs(h - 0.285 + 0.07 * np.clip(ax / 0.04, 0, 1)), 0.032, 0.032 + sh))
			bar = bar * (1.0 - _ramp(ax + nz * 0.3, 0.036, 0.036 + soft))
			side = (1.0 - _ramp(ax + nz * 0.4, 0.040, 0.040 + soft)) * _ramp(ax, 0.026, 0.034) * (1.0 - _ramp(h, 0.30, 0.31)) \
				* _ramp(h, 0.02, 0.05)
			shape = np.maximum(shape, np.maximum(bar, side))
		member = shape * hole * front
	elif kind == "moustache":
		style = p.get("shape", "chevron")
		top = 0.30                                                           # under the nose
		if style == "chevron":
			low = 0.255 - 0.04 * _ramp(ax, 0.018, 0.045)                     # the ends hang past the mouth corner
			band = _ramp(h + nzh, low - sh, low + sh) * (1.0 - _ramp(h + nzh, top - 0.006, top + sh * 0.3))
			wide = 1.0 - _ramp(ax + nz * 0.5, 0.046, 0.046 + soft)
			member = band * wide
		elif style == "horseshoe":
			low = 0.255 - 0.035 * _ramp(ax, 0.02, 0.04)
			band = _ramp(h + nzh, low - sh, low + sh) * (1.0 - _ramp(h + nzh, top - 0.006, top + sh * 0.3))
			wide = 1.0 - _ramp(ax + nz * 0.5, 0.044, 0.044 + soft)
			bars = (1.0 - _ramp(np.abs(ax - 0.037), 0.007, 0.007 + soft)) * _ramp(h + nzh, 0.0, sh) * (1.0 - _ramp(h, 0.27, 0.285))
			member = np.maximum(band * wide, bars)
		else:                                                                # a thin pencil line
			low = 0.265
			band = _ramp(h + nzh, low - sh, low + sh) * (1.0 - _ramp(h + nzh, 0.292, 0.292 + sh))
			member = band * (1.0 - _ramp(ax, 0.034, 0.034 + soft))
		member = member * hole
	length = float(p.get("length_mm", 1.0)) * (1.0 + 0.12 * _noise(P, p.get("seed", 0) + 31, 12.0))
	# the hair thins towards its edge: a soft rim of short, thin hair
	pres = float(p.get("density", 1.0)) * np.clip(member * 1.6, 0.0, 1.0) * _ramp(length, 0.0, SOLID_MM) ** 0.8
	return np.clip(pres, 0.0, 1.0), np.where(member > 0.0, length, 0.0), member


HAIRLINE_ONLY = {"top_mm": 10.0, "side_mm": 10.0, "soft_mm": 6.0, "density": 1.0}     # a plain hairline, no fade


def guide_fields(P, lm, p):
	"""Presence and length (mm) of the under-layer of hair made from the user's own guides (hair_grow.from_guides):
	round every guide's root, out to spread_mm from it but not past a normal hairline (a root drawn below the hairline
	keeps a small patch of its own)."""
	P = np.asarray(P, float)
	roots = np.array([g[0] for g in p["guides"]], float)
	d = np.empty(len(P))
	for i in range(0, len(P), 4096):
		d[i:i + 4096] = np.sqrt(((P[i:i + 4096, None, :] - roots[None, :, :]) ** 2).sum(2).min(1))
	spread = float(p.get("spread_mm", 20.0)) / 1000.0
	line, _ = scalp_fields(P, lm, dict(HAIRLINE_ONLY, seed=p.get("seed", 0)))
	d = d + _noise(P, p.get("seed", 0) + 13, 11.0) * 0.002
	near = np.maximum((1.0 - _ramp(d, 0.7 * spread, spread)) * line, 1.0 - _ramp(d, 0.004, 0.007))
	pres = float(p.get("density", 1.0)) * np.clip(near, 0.0, 1.0)
	length = float(p.get("shell_mm", 3.0)) * (1.0 + 0.10 * _noise(P, p.get("seed", 0) + 29, 14.0))
	return pres, np.where(pres > 0.0, length, 0.0)


def fields(P, lm, p):
	if p["type"] in ("scalp", "guides"):
		pres, length = (scalp_fields if p["type"] == "scalp" else guide_fields)(P, lm, p)
		return pres, length, (pres > 0).astype(float)
	return face_fields(P, lm, p)


# ---------------------------------------------------------------- the shell
def _vertex_normals(co, loop_total, loops):
	n = np.zeros_like(co)
	tri_total = 0
	i = 0
	for lt in loop_total:
		ids = loops[i:i + lt]
		i += lt
		a, b, c = co[ids[0]], co[ids[1]], co[ids[2]]
		fn = np.cross(b - a, c - a)
		if lt == 4:
			fn = fn + np.cross(co[ids[2]] - a, co[ids[3]] - a)
		for v in ids:
			n[v] += fn
		tri_total += lt - 2
	return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _face_points(co, loop_total, loops):
	"""Per face: its corners, centre and edge midpoints (to test whether the rule's zone touches the face)."""
	out = []
	i = 0
	for lt in loop_total:
		ids = loops[i:i + lt]
		i += lt
		pts = [co[v] for v in ids] + [co[ids].mean(0)] + [(co[ids[k]] + co[ids[(k + 1) % lt]]) / 2 for k in range(lt)]
		out.append(np.array(pts))
	return out


def build_shell(head, lm, p):
	"""The faces of the head that the rule reaches: (faces, old vertex ids, new positions)."""
	co = head["co"].astype(float)
	lt, loops = head["loop_total"], head["loops"]
	pts = _face_points(co, lt, loops)
	allp = np.concatenate(pts)
	_, _, mem = fields(allp, lm, p)
	reach = np.zeros(len(lt), bool)
	k = 0
	for f, q in enumerate(pts):
		reach[f] = mem[k:k + len(q)].max() > 0.0
		k += len(q)
	return reach


def _incident_tris(tris, n):
	"""For each vertex, the triangles that have it as a corner."""
	inc = [[] for _ in range(n)]
	for t, row in enumerate(tris):
		for v in row:
			inc[v].append(t)
	return inc


def _rasterize(head, reach, size=SIZE):
	"""A position map: for each pixel of the UV layout covered by a reached face, the 3D point of the head there."""
	co = head["co"].astype(float)
	lt, loops, uv = head["loop_total"], head["loops"], head["uv"].astype(float)
	pos = np.zeros((size, size, 3))
	cov = np.zeros((size, size), bool)
	i = 0
	for f, n in enumerate(lt):
		ids = loops[i:i + n]
		uvs = uv[i:i + n]
		i += n
		if not reach[f]:
			continue
		for k in range(1, n - 1):
			tri = (0, k, k + 1)
			A = np.array([[uvs[t][0] * size, (1.0 - uvs[t][1]) * size] for t in tri])
			x0, x1 = int(np.floor(A[:, 0].min())) - 1, int(np.ceil(A[:, 0].max())) + 1
			y0, y1 = int(np.floor(A[:, 1].min())) - 1, int(np.ceil(A[:, 1].max())) + 1
			x0, y0 = max(x0, 0), max(y0, 0)
			x1, y1 = min(x1, size - 1), min(y1, size - 1)
			if x1 < x0 or y1 < y0:
				continue
			gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
			d = (A[1, 1] - A[2, 1]) * (A[0, 0] - A[2, 0]) + (A[2, 0] - A[1, 0]) * (A[0, 1] - A[2, 1])
			if abs(d) < 1e-12:
				continue
			l0 = ((A[1, 1] - A[2, 1]) * (gx - A[2, 0]) + (A[2, 0] - A[1, 0]) * (gy - A[2, 1])) / d
			l1 = ((A[2, 1] - A[0, 1]) * (gx - A[2, 0]) + (A[0, 0] - A[2, 0]) * (gy - A[2, 1])) / d
			l2 = 1.0 - l0 - l1
			eps = -0.02
			ok = (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
			if not ok.any():
				continue
			P = l0[..., None] * co[ids[tri[0]]] + l1[..., None] * co[ids[tri[1]]] + l2[..., None] * co[ids[tri[2]]]
			sub_pos = pos[y0:y1 + 1, x0:x1 + 1]
			sub_cov = cov[y0:y1 + 1, x0:x1 + 1]
			sub_pos[ok] = P[ok]
			sub_cov[ok] = True
	return pos, cov


def _grow(pos, cov, rings=3):
	"""Spread the covered pixels outwards a few pixels so the picture does not go dark or clear at the seams."""
	pos, cov = pos.copy(), cov.copy()
	for _ in range(rings):
		new = np.zeros_like(cov)
		acc = np.zeros_like(pos)
		cnt = np.zeros(cov.shape)
		for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
			sh_c = np.roll(cov, (dy, dx), (0, 1))
			sh_p = np.roll(pos, (dy, dx), (0, 1))
			add = sh_c & ~cov
			acc[add] += sh_p[add]
			cnt[add] += 1
		new = cnt > 0
		pos[new] = acc[new] / cnt[new][:, None]
		cov = cov | new
	return pos, cov


def textures(pos, cov, lm, p, seed, size=SIZE):
	"""The diffuse picture (RGBA uint8) and the strand picture (LA uint8) for a style."""
	rng = np.random.RandomState(seed & 0x7FFFFFFF)
	flat = pos.reshape(-1, 3)
	idx = np.flatnonzero(cov.reshape(-1))
	pres, length, member = fields(flat[idx], lm, p)
	pr = np.zeros(size * size)
	pr[idx] = pres
	pr = pr.reshape(size, size)
	r = rng.random_sample((size, size))
	# a little clumping: hairs stand in groups, so the noise is not pure white
	r2 = (r + np.roll(r, 1, 0) + np.roll(r, 1, 1) + np.roll(np.roll(r, 1, 0), 1, 1)) / 4.0
	r = 0.8 * r + 0.2 * ((r2 - 0.5) * 2.0 + 0.5)
	r = (np.argsort(np.argsort(r.reshape(-1))) / float(r.size)).reshape(size, size)       # back to a flat 0..1 spread
	ripple = np.ones(size * size)
	if p.get("waves_mm"):          # 360 waves: rings round the crown, lighter crests, a little skin in the troughs
		crown = np.array([0.0, lm["cy"] + 0.045, lm["top"] - 0.005])
		d = np.linalg.norm(flat[idx] - crown, axis=1) + 0.0025 * _noise(flat[idx], seed + 17, 35.0)
		ripple[idx] = np.sin(2.0 * np.pi * d / (float(p["waves_mm"]) / 1000.0))
		ripple[np.setdiff1d(np.arange(size * size), idx, assume_unique=True)] = 0.0
		pr = pr * (1.0 - 0.45 * np.clip(-ripple, 0.0, 1.0) ** 0.6).reshape(size, size)
	alpha = (r < pr).astype(np.float64)
	alpha[~cov] = 0.0
	tone = np.clip(0.80 + 0.55 * (rng.random_sample((size, size)) - 0.5), 0.2, 1.0)
	if p.get("waves_mm"):
		tone = np.clip(tone * (0.85 + 0.5 * ripple.reshape(size, size)), 0.15, 1.0)
	if p.get("grain_mm"):          # tight curls: the tone varies in little knots
		k = 2.0 * np.pi / (float(p["grain_mm"]) / 1000.0)
		q = np.zeros(size * size)
		a = flat[idx] * k
		q[idx] = (np.sin(a[:, 0] + 2.0 * np.sin(a[:, 1])) + np.sin(a[:, 1] + 2.0 * np.sin(a[:, 2]))
		          + np.sin(a[:, 2] + 2.0 * np.sin(a[:, 0]))) / 3.0
		tone = np.clip(tone * (1.0 + 0.55 * q.reshape(size, size)), 0.2, 1.0)
	colour = np.array(p.get("colour", [0.13, 0.09, 0.07]), float)
	rgb = np.clip(colour[None, None, :] * (tone[..., None] / 0.8), 0.0, 1.0)
	rgb[alpha < 0.5] = colour
	px = np.empty((size, size, 4), np.uint8)
	px[..., :3] = np.round(rgb * 255)
	px[..., 3] = np.round(alpha * 255)
	vis = alpha > 0.5
	lum = tone.copy()
	if vis.sum() > 16:
		lum = np.clip(lum * (0.8 / max(float(np.percentile(lum[vis], 70)), 1e-3)), 0.0, 1.0)
	lum[~vis] = 0.8
	la = np.stack([np.round(lum * 255), np.round(alpha * 255)], -1).astype(np.uint8)
	return px, la, float(vis.mean())


def write_png(path, px):
	"""An (H, W, C) uint8 array (C = 2 grey + alpha, or 4 RGBA), top row first, as a PNG file."""
	h, w, c = px.shape
	ctype = {1: 0, 2: 4, 3: 2, 4: 6}[c]
	rows = px.reshape(h, w * c).astype(np.int16)
	best = None
	for ft in (1, 2):
		f = rows.copy()
		if ft == 1:
			f[:, c:] = rows[:, c:] - rows[:, :-c]
		else:
			f[1:] = rows[1:] - rows[:-1]
		raw = np.concatenate([np.full((h, 1), ft, np.int16), f % 256], 1).astype(np.uint8).tobytes()
		z = zlib.compress(raw, 9)
		if best is None or len(z) < len(best):
			best = z

	def chunk(tag, data):
		return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

	with open(path, "wb") as fh:
		fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
		         + chunk(b"IDAT", best) + chunk(b"IEND", b""))


# ---------------------------------------------------------------- binding
def _bind_to_head(P, head, vert_of_new, lm_unused=None):
	"""A binding for shell vertices that stand over head vertices: the triangle that has that vertex as a corner
	(one the two default heads share), barycentric (1, 0, 0) at the corner, and the offset in the triangle's frame
	in units of its size (the convention of hair_library.rebuild). Returns (tri in MakeHuman indices, bary, offset)."""
	co = head["co"].astype(float)
	tris, mh = head["tris"].astype(np.int64), head["mh"].astype(np.int64)
	inc = head["_inc"]
	tri_of, bary = [], []
	for v in vert_of_new:
		t = next((t for t in inc[v] if head["_common"][t]), None)
		if t is None:
			raise ValueError("a shell vertex touches no triangle that both default heads have")
		corner = int(np.flatnonzero(tris[t] == v)[0])
		w = np.zeros(3)
		w[corner] = 1.0
		tri_of.append(t)
		bary.append(w)
	tri_of = np.array(tri_of)
	bary = np.array(bary)
	T = tris[tri_of]
	a, b, c = co[T[:, 0]], co[T[:, 1]], co[T[:, 2]]
	e1, e2 = b - a, c - a
	n = np.cross(e1, e2)
	n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
	t_ = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
	bt = np.cross(n, t_)
	s = (np.linalg.norm(e1, axis=1) + np.linalg.norm(c - b, axis=1) + np.linalg.norm(e2, axis=1)) / 3.0
	foot = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c
	d = P - foot
	off = np.stack([(d * n).sum(1), (d * t_).sum(1), (d * bt).sum(1)], 1) / s[:, None]
	return mh[T], bary, off


def _prepare(heads):
	if "prepared" in _cache:
		return
	both = np.ones(19158, bool)
	for h in heads.values():
		has = np.zeros(19158, bool)
		has[h["mh"]] = True
		both &= has
	for h in heads.values():
		h["_common"] = both[h["mh"][h["tris"]]].all(1)
		h["_inc"] = _incident_tris(h["tris"].astype(np.int64), len(h["co"]))
	_cache["prepared"] = True


# ---------------------------------------------------------------- one style
def generate(style_id, p, heads=None):
	"""Everything a library entry holds, from the rules in p. The same p and seed give the same bytes."""
	heads = heads or load_heads()
	_prepare(heads)
	seed = int(p.get("seed", zlib.crc32(style_id.encode())))
	p = dict(p, seed=seed)
	male = heads["male"]
	lm = landmarks(male["co"])
	reach = build_shell(male, lm, p)
	# keep only faces whose corners all have a triangle both heads share
	ok = np.array([True] * len(male["loop_total"]))
	i = 0
	for f, n in enumerate(male["loop_total"]):
		ids = male["loops"][i:i + n]
		i += n
		if reach[f] and not all(any(male["_common"][t] for t in male["_inc"][v]) for v in ids):
			ok[f] = False
	reach &= ok
	faces = np.flatnonzero(reach)
	if not len(faces):
		raise ValueError(f"{style_id}: the rules reach no face of the head")
	lt = male["loop_total"][faces]
	starts = np.concatenate([[0], np.cumsum(male["loop_total"])])
	loops_old = np.concatenate([male["loops"][starts[f]:starts[f + 1]] for f in faces])
	uv = np.concatenate([male["uv"][starts[f]:starts[f + 1]] for f in faces])
	used, loops = np.unique(loops_old, return_inverse=True)
	co = male["co"].astype(float)
	nrm = _vertex_normals(co, male["loop_total"], male["loops"])
	_, length_v, _ = fields(co[used], lm, p)
	lift = SHELL_MM + 0.5 * length_v * (0.8 if p["type"] in ("scalp", "guides") else 1.0)
	P = co[used] + nrm[used] * (lift / 1000.0)[:, None]
	pos, cov = _rasterize(male, reach)
	pos, cov = _grow(pos, cov)
	diffuse, strand, visible = textures(pos, cov, lm, p, seed)
	tri, bary, off = _bind_to_head(P, male, used)
	colour = [round(float(v), 4) for v in p.get("colour", [0.13, 0.09, 0.07])]
	return {"co": P.astype(np.float32), "loop_total": lt.astype(np.int32), "loops": loops.astype(np.int32),
	        "uv": uv.astype(np.float32), "hair_t": np.ones(len(P), np.float32),
	        "bind": {"tri": tri, "bary": bary, "offset": off}, "diffuse": diffuse, "strand": strand,
	        "colour": colour, "visible": visible, "triangles": int((lt - 2).sum()), "params": p}


def write_entry(style_id, name, kind, tags, res, folder, clearance_mm=0.3):
	"""Write a library entry folder (the layout of hair_library.py) from generate()'s result; returns the manifest."""
	try:
		from . import hair_library as L
	except ImportError:
		import hair_library as L
	os.makedirs(os.path.join(folder, "textures"), exist_ok=True)
	L.save_mesh(os.path.join(folder, "mesh.npz"), res["co"], res["loop_total"], res["loops"], res["uv"], res["hair_t"])
	for k in L.HEAD_KINDS:
		b = res.get("bind_female", res["bind"]) if k == "female" else res["bind"]      # hanging hair has its own
		L.save_bind(os.path.join(folder, f"bind_{k}.npz"), b["tri"], b["bary"], b["offset"], k)
	write_png(os.path.join(folder, "textures", "diffuse.png"), res["diffuse"])
	write_png(os.path.join(folder, "textures", "strand.png"), res["strand"])
	manifest = {
		"format": L.FORMAT, "id": style_id, "name": name, "kind": kind, "tags": tags,
		"source": {"url": L.LICENCE_URLS["CC0"], "author": "Face-Off", "licence": "CC0",
		           "licence_url": L.LICENCE_URLS["CC0"], "original_file": "generated by faceoff/hair_scalp.py",
		           "retrieved": "2026-12-02"},
		"geometry": {"type": "mesh", "vertices": int(len(res["co"])), "triangles": res["triangles"]},
		"material": {"diffuse": "textures/diffuse.png", "strand": "textures/strand.png", "normal": None,
		             "alpha_mode": "clip", "alpha_cutoff": 0.5, "default_colour": res["colour"]},
		"fit": {"bind": {"male": "bind_male.npz", "female": "bind_female.npz"}, "clearance_mm": clearance_mm},
		"layer": L.LAYERS[kind], "follows_expressions": kind != "scalp",
		"generator": res["params"],
	}
	with open(os.path.join(folder, "hair.json"), "w", encoding="utf-8", newline="\n") as f:
		json.dump(manifest, f, indent=1)
		f.write("\n")
	return manifest
