# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off texture bake, run with the SYSTEM Python (numpy and PIL):

    python -I bake.py <job.npz> <out.png>

Projects the photos onto the head's UV texture through the fitted cameras. For every texel of the head:
where is it in 3D, which photos can see it (not turned away, not hidden behind the head), and what
colour does each photo show there. Photos are blended by how squarely they face that bit of skin, their
brightness is evened out against the best photo, and the result is feathered into the existing texture,
which is tinted to the photos' skin tone so the neck and body still match.
engine.bake_texture() writes the job file; see it for the fields.
"""
import json
import os
import sys
import threading
import time

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # python -I leaves the script's folder out
MAX_TEXELS = 4096 * 4096      # larger textures are worked out at this many texels and enlarged at the end (memory)


PNG = {"compress_level": 1}   # the pictures are large and are read back at once: quick to write matters more than small
_last = [0.0]
_most = [0.0]


def peak_memory_mb():
	"""The most memory this process has held so far, in MB (None where the system does not say)."""
	try:
		if os.name == "nt":
			import ctypes
			from ctypes import wintypes

			class Counters(ctypes.Structure):
				_fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
					(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
					                                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
			c = Counters()
			c.cb = ctypes.sizeof(c)
			k32 = ctypes.WinDLL("kernel32", use_last_error=True)
			k32.GetCurrentProcess.restype = wintypes.HANDLE
			psapi = ctypes.WinDLL("psapi", use_last_error=True)
			psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
			if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
				return None
			return int(round(c.PeakWorkingSetSize / 2 ** 20))
		import resource
		peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
		return int(round(peak / (2 ** 20 if sys.platform == "darwin" else 2 ** 10)))
	except Exception:
		return None


def progress(fraction, text, force=False):
	"""Tell Blender how far this has got: a line "PROGRESS <thousandths> 1000 <text>" (jobs.ProcessStep reads it).
	At most five a second, so a long loop does not flood the pipe."""
	now = time.time()
	if force or now - _last[0] > 0.2:
		_last[0] = now
		_most[0] = max(_most[0], fraction)       # the bar never goes back, whichever photo reports
		print(f"PROGRESS {int(min(max(_most[0], 0.0), 1.0) * 1000)} 1000 {text}\n", end="", flush=True)


PHOTO_WORKERS = 4            # photos worked on side by side (bake.main)
GROUP_CELLS = 128 * 128      # triangles whose box in the picture is no larger than this are drawn many at a time
GROUP_ELEMENTS = 1500000     # texels worked on at once while doing so (memory)


def _barycentric(tri, X, Y):
	"""Where the points (X, Y) lie in the triangles tri (..., 3, 2): three weights, in arrays shaped like X."""
	(ax, ay), (bx, by), (cx, cy) = (tri[..., 0, 0], tri[..., 0, 1]), (tri[..., 1, 0], tri[..., 1, 1]), (tri[..., 2, 0], tri[..., 2, 1])
	den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
	l0 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / den
	l1 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / den
	return l0, l1, 1 - l0 - l1


def raster(tri_xy, shape, payload=None, tick=None, want_bary=True):
	"""Rasterise triangles (T, 3, 2) in pixel coordinates. Returns (tri index map, barycentric map);
	with payload (T, 3) = a depth per corner, returns a nearest-depth buffer instead. Where triangles share a
	texel the later one is kept, as when they are drawn one after another. want_bary=False leaves the barycentric
	map out (None): bary_at() gives it for chosen texels, which takes far less memory for a large texture.

	Small triangles (nearly all of them) are drawn many at a time, grouped by the size of their box, which is
	some twenty times faster than one at a time and gives the same picture; a large triangle is drawn alone."""
	H, W = shape
	T = len(tri_xy)
	if payload is None:
		idx = np.full(H * W, -1, np.int32)
	else:
		zbuf = np.full(H * W, np.inf, np.float32)
	if T:
		with np.errstate(invalid="ignore"):
			lo = np.floor(tri_xy.min(1)).astype(np.int64)
			hi = np.ceil(tri_xy.max(1)).astype(np.int64)
		x0, y0 = np.maximum(lo[:, 0], 0), np.maximum(lo[:, 1], 0)
		x1, y1 = np.minimum(hi[:, 0], W - 1), np.minimum(hi[:, 1], H - 1)
		(ax, ay), (bx, by), (cx, cy) = (tri_xy[:, 0, 0], tri_xy[:, 0, 1]), (tri_xy[:, 1, 0], tri_xy[:, 1, 1]), (tri_xy[:, 2, 0], tri_xy[:, 2, 1])
		den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
		with np.errstate(invalid="ignore"):
			ok = (x1 >= x0) & (y1 >= y0) & ~(np.abs(den) < 1e-12) & np.isfinite(den)
		# the size class of each triangle's box: the next power of two of its width and of its height
		cw = np.ones(T, np.int64)
		ch = np.ones(T, np.int64)
		cw[ok] = 1 << np.ceil(np.log2(np.maximum(x1[ok] - x0[ok] + 1, 1))).astype(np.int64)
		ch[ok] = 1 << np.ceil(np.log2(np.maximum(y1[ok] - y0[ok] + 1, 1))).astype(np.int64)
		small = ok & (cw * ch <= GROUP_CELLS)
		done, todo = 0, max(int(ok.sum()), 1)
		for key in np.unique(cw[small] * 100000 + ch[small]):
			w_, h_ = int(key // 100000), int(key % 100000)
			group = np.flatnonzero(small & (cw == w_) & (ch == h_))        # in rising order, so the later triangle wins
			step = max(1, GROUP_ELEMENTS // (w_ * h_))
			ox, oy = np.arange(w_), np.arange(h_)
			for s in range(0, len(group), step):
				sel = group[s:s + step]
				xi = x0[sel][:, None] + ox[None, :]                         # (n, w)
				yi = y0[sel][:, None] + oy[None, :]                         # (n, h)
				X = (xi + 0.5)[:, None, :]
				Y = (yi + 0.5)[:, :, None]
				l0, l1, l2 = _barycentric(tri_xy[sel][:, None, None], X, Y)
				inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
				inside &= (xi <= x1[sel][:, None])[:, None, :] & (yi <= y1[sel][:, None])[:, :, None]
				pix = (yi[:, :, None] * W + xi[:, None, :])[inside]
				if payload is None:
					tt = np.broadcast_to(sel[:, None, None], inside.shape)[inside].astype(np.int32)
					idx[pix] = np.maximum(idx[pix], tt)                       # a texel named twice keeps the last, the largest
				else:
					pz = payload[sel]
					z = (l0 * pz[:, 0][:, None, None] + l1 * pz[:, 1][:, None, None] + l2 * pz[:, 2][:, None, None])[inside].astype(np.float32)
					order = np.argsort(-z, kind="stable")                     # nearest last: a texel named twice keeps the nearest
					pix, z = pix[order], z[order]
					zbuf[pix] = np.minimum(zbuf[pix], z)
				done += len(sel)
				if tick is not None:
					tick(min(done / todo, 1.0))
		if payload is None:
			idx2 = idx.reshape(H, W)
		else:
			z2 = zbuf.reshape(H, W)
		for t in np.flatnonzero(ok & ~small):                             # the few large triangles, one at a time
			xs = np.arange(x0[t], x1[t] + 1) + 0.5
			ys = np.arange(y0[t], y1[t] + 1) + 0.5
			X, Y = np.meshgrid(xs, ys)
			l0, l1, l2 = _barycentric(tri_xy[t], X, Y)
			inside = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
			done += 1
			if tick is not None and done % 64 == 0:
				tick(min(done / todo, 1.0))
			if not inside.any():
				continue
			if payload is None:
				sub = idx2[y0[t]:y1[t] + 1, x0[t]:x1[t] + 1]
				sub[inside] = np.maximum(sub[inside], t)
			else:
				z = l0 * payload[t, 0] + l1 * payload[t, 1] + l2 * payload[t, 2]
				sub = z2[y0[t]:y1[t] + 1, x0[t]:x1[t] + 1]
				m = inside & (z < sub)
				sub[m] = z[m]
	if payload is not None:
		return zbuf.reshape(H, W)
	idx = idx.reshape(H, W)
	if not want_bary:
		return idx, None
	bary = np.zeros((H, W, 3), np.float32)
	ys, xs = np.where(idx >= 0)
	bary[ys, xs] = bary_at(tri_xy, idx, ys, xs)
	return idx, bary


def bary_at(tri_xy, idx, ys, xs, chunk=1000000):
	"""The position inside its triangle of each texel (rows ys, columns xs) of a triangle index map: (N, 3)
	float32, the same numbers raster() puts in its barycentric map."""
	out = np.empty((len(ys), 3), np.float32)
	for s in range(0, len(ys), chunk):
		y, x = ys[s:s + chunk], xs[s:s + chunk]
		l0, l1, l2 = _barycentric(tri_xy[idx[y, x]], x + 0.5, y + 0.5)
		out[s:s + chunk, 0], out[s:s + chunk, 1], out[s:s + chunk, 2] = l0, l1, l2
	return out


def bilinear(img, x, y, dtype=None, chunk=500000):
	"""The picture's colour at the positions (x, y), between its pixels. Worked out a part at a time (memory);
	dtype: the type of the result (None: as the arithmetic gives it, float64)."""
	H, W = img.shape[:2]
	out = None
	for s in range(0, max(len(x), 1), chunk):
		xc = np.clip(x[s:s + chunk], 0, W - 1.001)
		yc = np.clip(y[s:s + chunk], 0, H - 1.001)
		x0, y0 = np.floor(xc).astype(int), np.floor(yc).astype(int)
		fx, fy = (xc - x0)[:, None], (yc - y0)[:, None]
		if dtype == np.float32 and img.dtype == np.float32:       # the clean join works in float32 throughout
			fx, fy = fx.astype(np.float32), fy.astype(np.float32)
		part = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
		        + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
		if out is None:
			if len(x) <= chunk and dtype is None:
				return part
			out = np.empty((len(x),) + part.shape[1:], dtype or part.dtype)
		out[s:s + chunk] = part
	return out


def view_texels(X, R, t, f, iw, ih, tris, tsel, bw, zbuf, meta, chunk=400000):
	"""One photo's look at every texel: how squarely it faces the photo (0..1), where it lies in the photo
	(qx, qy, in pixels) and whether the head itself is not in front of it. Worked out a part at a time: the
	positions and normals of a few million texels at once take several hundred MB."""
	N = len(tsel)
	facing, qx, qy = np.empty(N), np.empty(N), np.empty(N)
	visible = np.empty(N, bool)
	cam = -R.T @ t
	for s in range(0, N, chunk):
		tv = tris[tsel[s:s + chunk]]
		P = (X[tv] * bw[s:s + chunk][:, :, None]).sum(1)
		a, b, c = X[tv[:, 0]], X[tv[:, 1]], X[tv[:, 2]]
		n = np.cross(b - a, c - a)
		n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
		to_cam = cam - P
		to_cam /= np.linalg.norm(to_cam, axis=1)[:, None]
		fc = (n * to_cam).sum(1)
		facing[s:s + chunk] = np.clip(fc, 0, 1) if meta.get("backface", True) else np.abs(fc).clip(0, 1)
		Pc = P @ R.T + t
		x = f * Pc[:, 0] / Pc[:, 2] * iw + iw / 2
		y = f * Pc[:, 1] / Pc[:, 2] * iw + ih / 2
		zi = zbuf[np.clip(y.astype(int), 0, ih - 1), np.clip(x.astype(int), 0, iw - 1)]
		visible[s:s + chunk] = Pc[:, 2] <= zi + meta["depth_tol"]
		qx[s:s + chunk], qy[s:s + chunk] = x, y
	return facing, qx, qy, visible


def work_size(size):
	"""The size the bake is worked out at: the asked size, or a whole fraction of it when that has more than
	MAX_TEXELS texels (8192 x 8192 would need over 4 GB). Returns (width, height, shrink factor)."""
	W, H = int(size[0]), int(size[1])
	k = 1
	while (W // k) * (H // k) > MAX_TEXELS:
		k += 1
	return max(W // k, 1), max(H // k, 1), k


def enlarge_outputs(out_png, size):
	"""Bring the pictures of a bake worked out at a smaller size up to the asked size (P3-06)."""
	stem = out_png[:-4]
	for path, how in ((out_png, Image.LANCZOS), (stem + "_photo.png", Image.LANCZOS), (stem + "_coverage.png", Image.BILINEAR),
	                  (stem + "_sources.png", Image.NEAREST)):
		if os.path.exists(path):
			Image.open(path).resize(tuple(size), how).save(path, **PNG)


def base_in_new_layout(d, base_a, W, H):
	"""The old texture re-drawn in another UV layout (P3-06): d["base_tri_uv"] holds every triangle's corners in
	the layout the old texture was made for, d["all_uv"] the same triangles in the layout being baked."""
	new = np.stack([d["all_uv"][..., 0] * W, (1 - d["all_uv"][..., 1]) * H], -1)
	idx, _ = raster(new, (H, W), want_bary=False)
	ys, xs = np.where(idx >= 0)
	old = (d["base_tri_uv"][idx[ys, xs]] * bary_at(new, idx, ys, xs)[:, :, None]).sum(1)
	out = np.empty_like(base_a)
	out[...] = base_a[idx < 0].mean(0) if (idx < 0).any() else base_a.mean((0, 1))
	out[ys, xs] = bilinear(base_a, old[:, 0] * W - 0.5, (1 - old[:, 1]) * H - 0.5)
	return out


def dilate(img, mask, steps):
	"""Grow the coloured area by `steps` texels: each new texel takes the mean colour of its coloured neighbours.
	Returns (image, mask of the texels that were added)."""
	img = img.copy()
	known = mask.copy()
	added = np.zeros_like(known)
	for _ in range(max(0, steps)):
		acc = np.zeros_like(img)
		cnt = np.zeros(known.shape, np.float32)
		for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
			k = np.roll(known, (dy, dx), (0, 1))
			acc += np.roll(img, (dy, dx), (0, 1)) * k[..., None]
			cnt += k
		new = ~known & (cnt > 0)
		if not new.any():
			break
		img[new] = acc[new] / cnt[new][:, None]
		known |= new
		added |= new
	return img, added


def push_pull(img, known):
	"""Fill every texel that is not known from the colours around it (average down, then paint back up)."""
	levels = [(img * known[..., None], known.astype(np.float32))]
	while min(levels[-1][1].shape) > 1:
		c, w = levels[-1]
		h2, w2 = (c.shape[0] + 1) // 2, (c.shape[1] + 1) // 2
		pc = np.zeros((h2 * 2, w2 * 2, 3), np.float32)
		pw = np.zeros((h2 * 2, w2 * 2), np.float32)
		pc[:c.shape[0], :c.shape[1]], pw[:w.shape[0], :w.shape[1]] = c, w
		nc = pc.reshape(h2, 2, w2, 2, 3).sum((1, 3))
		nw = pw.reshape(h2, 2, w2, 2).sum((1, 3))
		levels.append((nc, nw))
	res = None
	for c, w in reversed(levels):
		col = c / np.maximum(w, 1e-6)[..., None]
		if res is not None:
			up = np.repeat(np.repeat(res, 2, 0), 2, 1)[:c.shape[0], :c.shape[1]]
			col = np.where((w > 1e-6)[..., None], col, up)
		res = col
	return res.astype(np.float32)


def main():
	d = np.load(sys.argv[1])
	meta = json.loads(str(d["meta"]))
	tris, tri_uv, bake_tri = d["tris"], d["tri_uv"], d["bake_tri"]
	base = Image.open(meta["base"]).convert("RGB") if meta.get("base") else None
	W, H, shrink = work_size(meta["size"])
	if base is None:
		base_a = np.full((H, W, 3), 0.5, np.float32)
	else:
		base_a = np.asarray(base.resize((W, H), Image.LANCZOS), np.float32) / 255.0
		if "base_tri_uv" in d:
			base_a = base_in_new_layout(d, base_a, W, H)
	# texel -> triangle and position inside it
	uv_px = np.stack([tri_uv[bake_tri][..., 0] * W, (1 - tri_uv[bake_tri][..., 1]) * H], -1)
	nv = max(len(meta["views"]), 1)
	progress(0.0, "Making the texture: laying out the skin", force=True)
	idx, _ = raster(uv_px, (H, W), tick=lambda f: progress(0.08 * f, "Making the texture: laying out the skin"), want_bary=False)
	ty, tx = np.where(idx >= 0)
	tsel = bake_tri[idx[ty, tx]]
	bw = bary_at(uv_px, idx, ty, tx)
	del idx, uv_px                       # a whole-picture map each: not needed again, and large at 4096
	best = np.zeros(len(ty), np.float64)      # how squarely the best photo sees each texel
	per_view = []
	quality = meta.get("quality")       # phase 3 clean-up (texture_quality.py); absent = the plain projection
	note = None
	if quality:
		try:
			import texture_clean
			clean_views, mask_info = [], []
		except ImportError as e:        # the clean-up needs scipy; without it the plain projection is still made
			quality = None
			note = f"The clean texture needs scipy in the system Python ({e}). The plain projection was made instead; install scipy with pip to get the clean one."
	occluder = tris[d["occluder"]]
	views = [(mv, d[f"v{i}_X"], d[f"v{i}_R"], d[f"v{i}_t"]) for i, mv in enumerate(meta["views"])]
	started = [0]
	lock = threading.Lock()
	person = {}
	if quality and quality.get("skin_only"):      # the skin colours of this person, learnt from all the photos
		progress(0.08, "Making the texture: finding the skin in the photos", force=True)
		person = texture_clean.person_masks(quality, meta, d, raster)

	def one(i):
		"""One photo: where each texel lies in it, how much the photo counts there, the colour it shows."""
		mv, X, R, t = views[i]
		f = mv["f"]
		with lock:       # the photos are named in the progress line in the order they are begun
			started[0] += 1
			k = started[0]
			label = f"Making the texture: photo {k} of {len(views)}"
			lo_ = 0.08 + 0.82 * (k - 1) / nv
			progress(lo_, label, force=True)
		img = np.asarray(Image.open(mv["path"]).convert("RGB"), np.float32) / 255.0
		ih, iw = img.shape[:2]
		Xc = X @ R.T + t
		z = Xc[:, 2]
		px = np.stack([f * Xc[:, 0] / z * iw + iw / 2, f * Xc[:, 1] / z * iw + ih / 2], 1)
		zbuf = raster(px[occluder], (ih, iw), payload=z[occluder],
		              tick=(lambda f_: progress(lo_ + 0.82 / nv * 0.9 * f_, label)) if workers == 1 else None)
		facing, qx, qy, visible = view_texels(X, R, t, f, iw, ih, tris, tsel, bw, zbuf, meta)
		inside = (qx > 2) & (qx < iw - 3) & (qy > 2) & (qy < ih - 3)
		edge = np.clip(np.minimum.reduce([qx, iw - qx, qy, ih - qy]) / (0.04 * iw), 0, 1)
		w = facing ** meta["angle_power"] * visible * inside * edge * mv.get("weight", 1.0)
		w[facing < meta["min_facing"]] = 0
		if quality:
			cv, info = clean_weight(texture_clean, quality, meta, mv, img, X, R, t, f, zbuf, qx, qy, w, facing * edge, person.get(i))
			return None, bilinear(img, qx, qy, np.float32), None, cv, info      # the clean join keeps its own weights (cv)
		return w, bilinear(img, qx, qy), np.where(w > 0, facing * edge, 0), None, None

	# the photos do not depend on one another, and numpy does its heavy work outside Python's lock: a few at a
	# time is about twice as fast as one after another. Each takes a few hundred MB while it is worked on.
	workers = max(1, min(len(views), int(meta.get("workers") or PHOTO_WORKERS), os.cpu_count() or 1))
	if workers > 1:
		from concurrent.futures import ThreadPoolExecutor
		with ThreadPoolExecutor(workers) as pool:
			results = list(pool.map(one, range(len(views))))
	else:
		results = [one(i) for i in range(len(views))]
	for w, col, seen, cv, info in results:        # put together in the photos' own order, whoever finished first
		per_view.append((w, col))
		if quality:
			clean_views.append(cv)
			if info is not None:
				mask_info.append(info)
		else:
			best = np.maximum(best, seen)
	del results
	progress(0.9, "Making the texture: joining the photos", force=True)
	if quality:
		rep = clean_finish(texture_clean, quality, meta, d, clean_views, per_view, mask_info, tsel, bw, ty, tx, H, W, base_a, base)
	else:
		acc = np.zeros((len(ty), 3), np.float64)
		wsum = np.zeros(len(ty), np.float64)
		rep = classic_finish(meta, per_view, acc, wsum, best, ty, tx, H, W, base_a, base)
	if shrink > 1:
		enlarge_outputs(sys.argv[2], meta["size"])
		rep["worked_at"] = [W, H]
	rep["size"] = [int(meta["size"][0]), int(meta["size"][1])]
	if note:
		rep["note"] = note
	rep["peak_memory_mb"] = peak_memory_mb()
	json.dump(rep, open(sys.argv[2].replace(".png", "_report.json"), "w"), indent=1)
	print(json.dumps(rep))


def clean_weight(texture_clean, quality, meta, mv, img, X, R, t, f, zbuf, qx, qy, w, facing_edge, person=None):
	"""Phase 3: one photo's weight with its skin mask applied. Returns (what the join needs of this photo, what
	is reported about its mask or None)."""
	w_raw = w
	info = None
	if quality.get("skin_only"):
		mask, info = texture_clean.view_mask(quality, mv, img, X, R, t, f, zbuf, meta["depth_tol"], person)
		w = w * bilinear(mask[..., None], qx, qy, np.float32)[:, 0]
		info = dict(info, name=mv["name"])
		# kept for the panel: Show mask, Edit mask. A photo without a face has the mask Face-Off made with its camera
		if info.get("source") in ("colour", "person") and not mv.get("mask_auto") and meta.get("save_masks", True):
			folder = os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), "masks")
			os.makedirs(folder, exist_ok=True)
			Image.fromarray((mask * 255).astype(np.uint8)).save(os.path.join(folder, f"{mv['name']}_skin.png"))
	cv = {"w": w.astype(np.float32), "w_raw": w_raw.astype(np.float32), "fe": facing_edge.astype(np.float32)}
	if any(v.get("approx") for v in meta["views"]):      # to check the cameras placed without pins
		cv["band"] = texture_clean.detail_bands(img, qx, qy, bilinear)
	return cv, info


def clean_finish(texture_clean, quality, meta, d, clean_views, per_view, mask_info, tsel, bw, ty, tx, H, W, base_a, base):
	"""Phase 3: the clean join (texture_clean.py) in place of the plain one. Returns the report."""
	for cv, (w, col) in zip(clean_views, per_view):
		cv["col"] = np.asarray(col, np.float32)
	del per_view[:]
	d = dict(d.items())
	if "all_uv" in d:
		auv = np.stack([d["all_uv"][..., 0] * W, (1 - d["all_uv"][..., 1]) * H], -1)
		d["used"] = raster(auv, (H, W), want_bary=False)[0] >= 0
	# P1-12 "Blend into existing texture" off: no old texture under the photos, a plain skin colour instead
	has_base = base is not None and meta.get("blend_existing", True)
	return texture_clean.finish(quality, meta, d, clean_views, mask_info, tsel, bw, ty, tx, H, W, base_a, has_base,
	                            sys.argv[2], progress=lambda f, s: progress(f, s, force=True))


def classic_finish(meta, per_view, acc, wsum, best, ty, tx, H, W, base_a, base):
	"""The plain join, as before phase 3. Returns the report."""
	if per_view and meta.get("winner_only"):
		# angle strictness 100: each texel takes its colour from the one photo that sees it most squarely
		win = np.argmax(np.stack([w for w, _ in per_view]), axis=0)
		per_view = [(np.where(win == i, w, 0.0), col) for i, (w, col) in enumerate(per_view)]
	used = np.zeros(len(ty), np.int32)
	for w, _ in per_view:
		used += (w > 0)
	# even the photos out against the one that covers most
	eq_b, eq_c = meta.get("eq_brightness", meta["equalise"]), meta.get("eq_colour", meta["equalise"])
	if per_view:
		ref = int(np.argmax([w.sum() for w, _ in per_view]))
		wr, cr = per_view[ref]
		gains = []
		for i, (w, col) in enumerate(per_view):
			gain = np.ones(3)
			both = (w > 0.15) & (wr > 0.15)
			if (eq_b or eq_c) and i != ref and both.sum() > 200:
				gain = np.clip(cr[both].mean(0) / np.maximum(col[both].mean(0), 1e-4), 0.5, 2.0)
				if eq_b != eq_c:
					lum = float(gain @ np.array([0.299, 0.587, 0.114]))
					gain = np.full(3, lum) if eq_b else gain / max(lum, 1e-4)
			gains.append(gain.round(3).tolist())
			acc += (col * gain) * w[:, None]
			wsum += w
	proj = acc / np.maximum(wsum, 1e-9)[:, None]
	cover = np.zeros((H, W), np.float32)
	cover[ty, tx] = np.clip((best - meta["min_facing"]) / 0.2, 0, 1)
	pim = np.zeros((H, W, 3), np.float32)
	pim[ty, tx] = proj
	seen_now = (cover > 0)
	if not meta.get("blend_existing", True):
		# no old texture under the photos: a flat skin colour from what the photos saw
		flat = pim[cover > 0.5].mean(0) if (cover > 0.5).any() else np.array([0.6, 0.45, 0.4])
		base_a = np.broadcast_to(flat.astype(np.float32), (H, W, 3)).copy()
		base = None
	out = base_a.copy()
	# feather the edge of the covered area, never beyond it
	blur = np.asarray(Image.fromarray((cover * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(meta["feather"])), np.float32) / 255.0
	alpha = np.minimum(cover, np.clip(blur * 2 - 1, 0, 1) if meta["feather"] > 0 else cover)
	# tint the old texture to the photos' skin tone so the join does not show
	strong = alpha > 0.9
	tone = np.ones(3)
	if meta["match_base"] and base is not None and strong.sum() > 500:
		tone = np.clip(pim[strong].mean(0) / np.maximum(base_a[strong].mean(0), 1e-4), 0.6, 1.6)
		out = np.clip(out * tone, 0, 1)
	if meta.get("expand_px", 0) > 0:
		pim, grown = dilate(pim, cover > 0.02, int(meta["expand_px"]))
		alpha = np.where(grown & (alpha < 1), 1.0, alpha).astype(np.float32)
	if meta.get("autofill"):
		isl = np.zeros((H, W), bool)
		isl[ty, tx] = True
		known = alpha > 0.5
		filled = push_pull(pim, known)
		gap = isl & ~known
		pim = np.where(gap[..., None], filled, pim)
		alpha = np.where(gap, 1.0, alpha).astype(np.float32)
	out = out * (1 - alpha[..., None]) + pim * alpha[..., None]
	progress(0.96, "Making the texture: saving the picture", force=True)
	Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)).save(sys.argv[2], **PNG)
	Image.fromarray((alpha * 255).astype(np.uint8)).save(sys.argv[2].replace(".png", "_coverage.png"), **PNG)
	rep = {"texels": int(len(ty)), "covered_pct": round(float((alpha[ty, tx] > 0.5).mean() * 100), 1),
	       "photo_pct": round(float((wsum > 0).mean() * 100), 1), "max_photos_per_texel": int(used.max()) if len(used) else 0,
	       "views": [{"name": mv["name"], "share_pct": round(float(w.sum() / max(wsum.sum(), 1e-9) * 100), 1), "gain": g}
	                 for mv, (w, _), g in zip(meta["views"], per_view, gains)],
	       "base_tint": tone.round(3).tolist(), "out": sys.argv[2]}
	return rep


if __name__ == "__main__":
	main()
