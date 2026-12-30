# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Wraps the MetaHuman template head onto a Face-Off head and carries the skin texture over (system Python with
numpy, scipy and Pillow; no bpy).

    python -I mh_wrap.py <in.npz> <out.npz>

Everything is in Blender space (metres, Z up, face -Y). The input holds the template (tmpl_co, tmpl_tri,
tmpl_corner_uv, tmpl_visible, left_eye, right_eye), the fitted head (src_co, src_tri, src_corner_uv) and the
face points found on both by the same front render (tmpl_lm, src_lm: (468, 3), NaN where not found). With
texture_path and texture_out it also paints the template's own UV layout from the head's texture.

The result is in the template's own place and size (the head turned, moved and scaled back), so the neck of the
template stays where MetaHuman's body expects it. MetaHuman sizes the head to its body itself.
"""
import json
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

# MediaPipe points that lie on the outline of the face in a front view: where they land depends on the silhouette
OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149,
        150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
CHIN, NOSE_TIP, UPPER_LIP, LOWER_LIP, FOREHEAD = 152, 4, 13, 14, 10
MIN_POINTS = 200
RBF_SMOOTHING = 2e-4


class WrapError(Exception):
	pass


def similarity(a, b):
	"""s, R, t with b ~= s * a @ R.T + t (least squares, no mirroring)."""
	ca, cb = a.mean(0), b.mean(0)
	A, B = a - ca, b - cb
	U, S, Vt = np.linalg.svd(B.T @ A / len(a))
	d = np.ones(3)
	d[2] = np.sign(np.linalg.det(U @ Vt))
	R = U @ np.diag(d) @ Vt
	s = float((S * d).sum() / (A ** 2).sum() * len(a))
	return s, R, cb - s * ca @ R.T


class RBF:
	"""Smooth warp of space taking `centres` to `centres + moves` (kernel r plus an affine part)."""

	def __init__(self, centres, moves, smoothing=RBF_SMOOTHING):
		n = len(centres)
		K = self._kernel(centres, centres) - smoothing * np.eye(n)
		P = np.c_[np.ones(n), centres]
		M = np.block([[K, P], [P.T, np.zeros((4, 4))]])
		rhs = np.vstack([moves, np.zeros((4, 3))])
		self.w = np.linalg.lstsq(M, rhs, rcond=None)[0]
		self.centres = centres

	@staticmethod
	def _kernel(a, b):
		return -np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

	def __call__(self, x):
		out = np.empty_like(x)
		for i in range(0, len(x), 4000):
			q = x[i:i + 4000]
			out[i:i + 4000] = q + self._kernel(q, self.centres) @ self.w[:len(self.centres)] \
				+ np.c_[np.ones(len(q)), q] @ self.w[len(self.centres):]
		return out


def normals(co, tri):
	fn = np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
	vn = np.zeros_like(co)
	for k in range(3):
		np.add.at(vn, tri[:, k], fn)
	return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-20)


def surface_samples(co, tri, corner_uv=None, spacing=0.0008, seed=1, curved=0.0):
	"""Points spread over a surface (about one per spacing squared) with their normals and UVs; the corners too."""
	a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
	area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
	count = np.minimum(np.ceil(area / spacing ** 2).astype(int), 4000)
	which = np.repeat(np.arange(len(tri)), count)
	r = np.random.default_rng(seed).random((len(which), 2))
	flip = r.sum(1) > 1
	r[flip] = 1 - r[flip]
	bary = np.c_[1 - r.sum(1), r]
	corners = np.tile(np.eye(3), (len(tri), 1))
	which = np.r_[which, np.repeat(np.arange(len(tri)), 3)]
	bary = np.r_[bary, corners * 0.98 + 0.02 / 3]
	pts = np.einsum("ik,ikj->ij", bary, co[tri[which]])
	vn = normals(co, tri)
	if curved:
		# round the flat triangles of a coarse head (Phong tessellation), so its facets are not copied
		cv, cn = co[tri[which]], vn[tri[which]]
		down = pts[:, None, :] - cn * np.einsum("ikj,ikj->ik", pts[:, None, :] - cv, cn)[..., None]
		pts = (1 - curved) * pts + curved * np.einsum("ik,ikj->ij", bary, down)
	nor = np.einsum("ik,ikj->ij", bary, vn[tri[which]])
	nor /= np.linalg.norm(nor, axis=1, keepdims=True) + 1e-20
	uv = np.einsum("ik,ikj->ij", bary, corner_uv[which]) if corner_uv is not None else None
	return pts, nor, uv


class Graph:
	"""Neighbour averaging over the mesh's edges."""

	def __init__(self, tri, n):
		e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
		e = np.unique(np.sort(e, axis=1), axis=0)
		self.i = np.r_[e[:, 0], e[:, 1]]
		self.j = np.r_[e[:, 1], e[:, 0]]
		self.deg = np.maximum(np.bincount(self.i, minlength=n), 1)[:, None]
		self.n = n

	def mean(self, v):
		return np.stack([np.bincount(self.i, v[self.j, k], self.n) for k in range(v.shape[1])], 1) / self.deg


def snap(co, tri, weight, target_pts, target_nor):
	"""Move the template onto the target surface: only where `weight` is above 0, as a smooth field of moves."""
	tree = cKDTree(target_pts)
	graph = Graph(tri, len(co))
	start = co.copy()
	move = np.zeros_like(co)
	steps = 30
	for it in range(steps):
		t = it / (steps - 1)
		reach = 0.025 * (1 - t) + 0.006 * t
		cur = start + move
		vn = normals(cur, tri)
		dist, idx = tree.query(cur, k=12, distance_upper_bound=reach, workers=-1)
		found = np.isfinite(dist)
		safe = np.where(found, idx, 0)
		facing = np.einsum("ij,ikj->ik", vn, target_nor[safe]) > 0.4
		ok = found & facing
		first = np.argmax(ok, axis=1)
		has = ok[np.arange(len(co)), first]
		pick = safe[np.arange(len(co)), first]
		# towards the target's tangent plane there: no sliding along the surface
		n = target_nor[pick]
		pull = n * np.einsum("ij,ij->i", target_pts[pick] - cur, n)[:, None]
		w = (weight * has)[:, None]
		move = move + 0.8 * w * pull
		smooth_rounds = int(round(24 * (1 - t) + 8 * t))
		for _ in range(smooth_rounds):
			avg = graph.mean(move)
			free = (weight * has)[:, None]
			move = np.where(weight[:, None] > 0, move + (0.5 - 0.3 * free * t) * (avg - move), avg)
			move[weight < 0] = 0.0
	# a last evening-out of the moves: the head keeps its shape, the ripples of single steps go
	for _ in range(15):
		move = np.where(weight[:, None] >= 0, move + 0.5 * (graph.mean(move) - move), 0.0)
	return start + move


def ear_part(tmpl, lm):
	"""1 on the template's ears, 0 elsewhere, soft between."""
	w = np.zeros(len(tmpl))
	for side in (234, 454):                     # the face points just in front of each ear
		if not np.isfinite(lm[side]).all():
			continue
		p = lm[side]
		out = np.sign(p[0]) * (tmpl[:, 0] - p[0])
		d = np.hypot(tmpl[:, 1] - (p[1] + 0.022), (tmpl[:, 2] - p[2]) / 1.35)
		w = np.maximum(w, np.clip((0.045 - d) / 0.012, 0.0, 1.0) * np.clip((out + 0.006) / 0.006, 0.0, 1.0))
	return w


def region_weight(tmpl, lm, eyes):
	"""How much each template vertex may be pulled onto the fitted surface. The eyelids, eye sockets and ears
	are left to the smooth warp (the face points hold the lids; two heads' ears cannot be matched by closeness)."""
	w = np.ones(len(tmpl))
	for eye in eyes:
		c = eye.mean(0)
		r = float(np.ptp(eye[:, 0])) / 2
		front = tmpl[:, 1] < c[1] + r
		d = np.hypot(tmpl[:, 0] - c[0], (tmpl[:, 2] - c[2]) * 1.35)
		w *= np.where(front, np.clip((d - 1.35 * r) / (0.8 * r), 0.0, 1.0), 1.0)
	w *= 1.0 - ear_part(tmpl, lm)

	def ellipse(centre, half_x, half_z, soft=0.35):      # 0 inside the ellipse seen from the front, 1 outside
		front = tmpl[:, 1] < centre[1] + 0.035
		d = np.hypot((tmpl[:, 0] - centre[0]) / half_x, (tmpl[:, 2] - centre[2]) / half_z)
		return np.where(front, np.clip((d - 1.0) / soft, 0.0, 1.0), 1.0)

	mouth = [lm[i] for i in (61, 291, 13, 14)]            # the lips are held by their many face points
	if np.isfinite(mouth).all():
		half = abs(mouth[1][0] - mouth[0][0]) / 2
		w *= ellipse(np.mean(mouth, 0), half * 1.1, half * 0.5)
	nose = [lm[i] for i in (2, 98, 327)]                  # and the nostrils
	if np.isfinite(nose).all():
		half = abs(nose[2][0] - nose[1][0]) / 2
		w *= ellipse(np.mean(nose, 0), half * 1.1, half * 0.6, 0.5)
	return w


def unfold(warped, tmpl, tri, visible, rounds=60):
	"""Where a face of the wrapped head has turned over, even out the moves around it until it lies right."""
	graph = Graph(tri, len(tmpl))
	move = warped - tmpl
	n0 = _face_normals(tmpl, tri)
	seen = visible[tri].all(1)
	for _ in range(rounds):
		bad = ((n0 * _face_normals(tmpl + move, tri)).sum(1) < 0.0) & seen
		if not bad.any():
			break
		area = np.zeros(len(tmpl))
		area[np.unique(tri[bad])] = 1.0
		for _ in range(2):
			area = np.maximum(area, (graph.mean(area[:, None])[:, 0] > 0).astype(float))
		move = move + 0.6 * area[:, None] * (graph.mean(move) - move)
	return tmpl + move


def wrap(d):
	"""Returns {"head", "left_eye", "right_eye"} in the template's frame, and a report."""
	tmpl, src = d["tmpl_co"], d["src_co"]
	tl, sl = d["tmpl_lm"], d["src_lm"]
	ok = np.isfinite(tl).all(1) & np.isfinite(sl).all(1)
	if ok.sum() < MIN_POINTS:
		raise WrapError(f"only {int(ok.sum())} face points were found on both heads ({MIN_POINTS} are needed)")
	inner = ok.copy()
	inner[list(OVAL)] = False
	s, R, t = similarity(tl[inner], sl[inner])
	if not 0.3 < s < 3.0:
		raise WrapError(f"the head is {s:.2f} times the size of a MetaHuman head; set its size to about life size")

	def into_template(p):                 # source space -> template space, same size as the template
		return (p - t) @ R / s

	src_t, sl_t = into_template(src), into_template(sl)
	chin_z = float(tl[CHIN, 2]) if ok[CHIN] else float(np.percentile(tl[ok, 2], 1))
	# the lowest part of the template (neck base, shoulders) stays as MetaHuman has it
	low = np.where(tmpl[:, 2] < chin_z - 0.06)[0]
	anchors = tmpl[low[:: max(1, len(low) // 160)]]
	back = np.where((tmpl[:, 2] < chin_z - 0.02) & (tmpl[:, 1] > np.median(tmpl[:, 1]) + 0.03))[0]
	anchors = np.vstack([anchors, tmpl[back[:: max(1, len(back) // 40)]]])
	centres = np.vstack([tl[inner], anchors])
	moves = np.vstack([sl_t[inner] - tl[inner], np.zeros_like(anchors)])
	rbf = RBF(centres, moves)
	head = rbf(tmpl)
	# snap: full weight on what can be seen from outside, fading out below the chin; -1 pins the neck base
	fade = np.clip((tmpl[:, 2] - (chin_z - 0.045)) / 0.03, 0.0, 1.0)
	weight = d["tmpl_visible"].astype(float) * fade * region_weight(tmpl, tl, (d["left_eye"], d["right_eye"]))
	weight[tmpl[:, 2] < chin_z - 0.08] = -1.0
	pts, nor, _ = surface_samples(src_t, d["src_tri"], curved=0.7)
	warped = snap(head, d["tmpl_tri"], weight, pts, nor)
	pinned = weight < 0
	warped[pinned] = tmpl[pinned]
	warped = unfold(warped, tmpl, d["tmpl_tri"], d["tmpl_visible"])
	warped[pinned] = tmpl[pinned]

	out = {}
	for side in ("left_eye", "right_eye"):
		eye = d[side]
		moved = rbf(eye)
		c0, c1 = eye.mean(0), moved.mean(0)
		a, b = eye - c0, moved - c1
		k = float(np.clip((a * b).sum() / (a * a).sum(), 0.85, 1.18))      # size and place only: it stays a ball
		out[side] = c1 + k * a
	out["head"] = warped

	# how close the wrapped face is to the fitted head, on the visible face above the chin
	dist = cKDTree(pts).query(warped, workers=-1)[0]
	face = (weight > 0.99) & (warped[:, 1] < np.median(warped[:, 1])) & (warped[:, 2] > chin_z)
	lip_gap = float(np.linalg.norm(sl_t[UPPER_LIP] - sl_t[LOWER_LIP])) if ok[UPPER_LIP] and ok[LOWER_LIP] else 0.0
	report = {"face_points": int(ok.sum()), "size_vs_metahuman": round(s, 4),
	          "surface_median_mm": round(float(np.median(dist[face]) * 1000), 3),
	          "surface_p95_mm": round(float(np.percentile(dist[face], 95) * 1000), 3),
	          "lip_gap_mm": round(lip_gap * 1000, 2)}
	vn0, vn1 = _face_normals(tmpl, d["tmpl_tri"]), _face_normals(warped, d["tmpl_tri"])
	vis = d["tmpl_visible"][d["tmpl_tri"]].all(1)
	report["turned_triangles"] = int((((vn0 * vn1).sum(1) < -0.2) & vis).sum())
	paint_pos = warped                     # texture: where each template point sits on the fitted head
	return out, report, (paint_pos, src_t, chin_z)


def _face_normals(co, tri):
	fn = np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
	return fn / (np.linalg.norm(fn, axis=1, keepdims=True) + 1e-20)


def raster(uv, tri_co, tri_nor, size):
	"""Every texel of a UV layout (bottom-left origin): its 3D point and normal. Returns pos, nor, covered."""
	pos = np.zeros((size, size, 3), np.float32)
	nor = np.zeros((size, size, 3), np.float32)
	cover = np.zeros((size, size), bool)
	px = uv.copy()
	px[..., 1] = 1.0 - px[..., 1]
	px = px * size - 0.5
	lo = np.clip(np.floor(px.min(1)).astype(int), 0, size - 1)
	hi = np.clip(np.ceil(px.max(1)).astype(int), 0, size - 1)
	for k in range(len(px)):
		(ax, ay), (bx, by), (cx, cy) = px[k]
		den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
		if abs(den) < 1e-12:
			continue
		xs, ys = np.meshgrid(np.arange(lo[k, 0], hi[k, 0] + 1), np.arange(lo[k, 1], hi[k, 1] + 1))
		u = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
		v = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
		w = 1 - u - v
		m = (u >= -0.03) & (v >= -0.03) & (w >= -0.03)
		if not m.any():
			continue
		b = np.stack([u[m], v[m], w[m]], 1)
		pos[ys[m], xs[m]] = b @ tri_co[k]
		nor[ys[m], xs[m]] = b @ tri_nor[k]
		cover[ys[m], xs[m]] = True
	return pos, nor, cover


def paint(d, paint_pos, src_t, chin_z, size=2048):
	"""The template's UV layout painted from the fitted head's texture. Returns (rgb 0..1 face, rgb tone)."""
	from PIL import Image
	im = Image.open(str(d["texture_path"])).convert("RGB")
	tex = np.asarray(im, np.float32) / 255.0
	h, w = tex.shape[:2]
	tri = d["tmpl_tri"]
	vn = normals(paint_pos, tri)
	pos, nor, cover = raster(d["tmpl_corner_uv"], paint_pos[tri], vn[tri], size)
	skin_tri = d["src_skin"] if "src_skin" in d else np.ones(len(d["src_tri"]), bool)
	pts, pnor, puv = surface_samples(src_t, d["src_tri"][skin_tri], d["src_corner_uv"][skin_tri], spacing=0.0006)
	tree = cKDTree(pts)
	idx = np.where(cover)
	P, N = pos[idx], nor[idx]
	dist, near = tree.query(P, k=6, workers=-1)
	facing = np.einsum("ij,ikj->ik", N, pnor[near]) > 0.2
	first = np.argmax(facing, axis=1)
	row = np.arange(len(P))
	pick, gap, good = near[row, first], dist[row, first], facing[row, first]
	uv = puv[pick]
	x = uv[:, 0] % 1.0 * w - 0.5
	y = (1.0 - uv[:, 1] % 1.0) * h - 0.5
	col = np.stack([map_coordinates(tex[..., c], [y, x], order=1, mode="nearest") for c in range(3)], 1)
	# trust the photo texture near the head's surface and above the neck's cut
	cut = float(pts[:, 2].min())
	conf = good * np.clip((0.012 - gap) / 0.008, 0.0, 1.0)
	conf *= np.clip((P[:, 2] - max(cut + 0.004, chin_z - 0.06)) / 0.025, 0.0, 1.0)
	skin = (conf > 0.9) & (P[:, 2] > chin_z + 0.02) & (P[:, 2] < chin_z + 0.14) & (N[:, 1] < -0.5)
	if skin.sum() < 500:
		skin = conf > 0.9
	if not skin.any():
		raise WrapError("the head's texture does not reach the MetaHuman layout")
	tone = np.median(col[skin], 0)
	ears = np.zeros_like(paint_pos)
	ears[:, 0] = ear_part(d["tmpl_co"], d["tmpl_lm"])
	mix = 0.65 * raster(d["tmpl_corner_uv"], ears[tri], vn[tri], size)[0][idx][:, 0]
	col = col * (1 - mix[:, None]) + tone[None, :] * mix[:, None]
	face = np.tile(tone.astype(np.float32), (size, size, 1))
	alpha = np.zeros((size, size), np.float32)
	face[idx] = col
	alpha[idx] = conf
	alpha = np.minimum(alpha, gaussian_filter(alpha, 4) * 1.2)[..., None]
	face = face * alpha + tone[None, None, :] * (1 - alpha)
	# spread the edges of the UV islands outwards, so mip maps do not pick up the fill colour
	away, (iy, ix) = distance_transform_edt(~cover, return_indices=True)
	ring = (~cover) & (away <= 8)
	face[ring] = face[iy[ring], ix[ring]]
	return np.clip(face, 0, 1), tone


def main(src, dst):
	from PIL import Image
	d = dict(np.load(src, allow_pickle=False))
	meta = json.loads(str(d["meta"]))
	out, report, painting = wrap(d)
	if meta.get("face_texture"):
		d["texture_path"] = meta["texture"]
		face, tone = paint(d, *painting, size=meta.get("size", 2048))
		Image.fromarray((face * 255 + 0.5).astype(np.uint8)).save(meta["face_texture"])
		body = np.tile((tone * 255 + 0.5).astype(np.uint8), (1024, 1024, 1))
		Image.fromarray(body).save(meta["body_texture"])
		report["skin_tone"] = [round(float(c), 4) for c in tone]
	np.savez(dst, report=json.dumps(report), **out)


if __name__ == "__main__":
	try:
		main(sys.argv[1], sys.argv[2])
	except WrapError as e:
		print("WRAP_ERROR", e)
		sys.exit(3)
