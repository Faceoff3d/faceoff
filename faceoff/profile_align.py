# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""A side-on photo's camera from what the photos with a face show (numpy only, no Blender).

The face finder finds nothing on a true profile, and the outline alone leaves its turn uncertain by 20 degrees or
more: the silhouette of a head hardly changes between 70 and 90 degrees. The photos with a face do see the side of
the head (a three-quarter photo sees the ear, the cheek, the eye and the brow), and their cameras are known. So the
skin's markings are read off those photos at points of the fitted head, and the side-on camera is turned and moved
until the same points of its own photo show the same markings.

Markings, not colour: each photo is first turned into its local contrast (every pixel against its neighbourhood), so
that light falling differently on two photos does not matter. Two neighbourhood sizes are used, wide for the first
search and narrow for the last steps.

    refine(X, N, refs, photo, R, t, f) -> {"R", "t", "score", "before", "points", "turn_deg"} or None
"""
import numpy as np

SCALES = (0.040, 0.014)      # the neighbourhood of the local contrast, as a share of the head's height in the photo
FACING = 0.45                # a point counts in a photo when its normal is within about 63 degrees of the camera
STARTS = (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0, -40.0, 40.0)      # first turns about the upright axis, degrees
ROUNDS = 7                   # the pattern search halves its steps this many times
LEAST = 250                  # fewer shared points than this say nothing
GOOD = 0.33                  # the least agreement (-1..1) for the answer to be trusted: below it, right and wrong
#                              answers came out alike on the made-up profiles
GAIN = 0.03                  # and how much it must beat the camera it started from
ENOUGH = 2200                # shared points from which an agreement counts in full
OUTLINE = 1.5                # how much the outline's cover (0..1) counts beside the markings' agreement


def _box(a, r, axis):
	p = np.pad(a, [(r + 1, r) if i == axis else (0, 0) for i in range(2)], mode="edge")
	c = np.cumsum(p, axis=axis, dtype=np.float64)
	n = a.shape[axis]
	hi = np.take(c, range(2 * r + 1, 2 * r + 1 + n), axis=axis)
	lo = np.take(c, range(0, n), axis=axis)
	return (hi - lo) / (2 * r + 1)


def _blur(a, r):
	for _ in range(2):               # two box passes: close enough to a bell
		a = _box(_box(a, r, 0), r, 1)
	return a


def contrast(grey, radius):
	"""Each pixel against its neighbourhood, in units of the neighbourhood's own spread."""
	r = max(1, int(round(radius)))
	d = grey - _blur(grey, r)
	return (d / (np.sqrt(np.maximum(_blur(d * d, 2 * r), 0.0)) + 0.015)).astype(np.float32)


def _sample(img, px, py):
	h, w = img.shape
	px, py = np.clip(px, 0, w - 1.001), np.clip(py, 0, h - 1.001)
	x0, y0 = px.astype(np.int64), py.astype(np.int64)
	ax, ay = px - x0, py - y0
	return (img[y0, x0] * (1 - ax) * (1 - ay) + img[y0, x0 + 1] * ax * (1 - ay)
	        + img[y0 + 1, x0] * (1 - ax) * ay + img[y0 + 1, x0 + 1] * ax * ay)


def _project(P, R, t, f, shape):
	h, w = shape
	Q = P @ R.T + t
	z = np.maximum(Q[:, 2], 1e-4)
	return f * Q[:, 0] / z * w + w / 2.0, f * Q[:, 1] / z * w + h / 2.0, Q[:, 2]


def seen(X, N, R, t, f, shape, margin=0.012, cells=96):
	"""(cos of the angle to the camera (n,), which points the camera sees (n,)). Hidden: behind another point of the
	same small patch of the picture by more than `margin` metres."""
	to = -(R.T @ t) - X
	cos = (N * to).sum(1) / np.maximum(np.linalg.norm(to, axis=1), 1e-9)
	px, py, z = _project(X, R, t, f, shape)
	step = shape[1] / cells
	ix, iy = np.floor(px / step).astype(np.int64), np.floor(py / step).astype(np.int64)
	gw, gh = cells + 1, int(shape[0] / step) + 2
	inside = (ix >= 0) & (ix < gw) & (iy >= 0) & (iy < gh)
	near = np.full(gw * gh, np.inf)
	front = inside & (cos > 0)
	np.minimum.at(near, iy[front] * gw + ix[front], z[front])
	vis = np.zeros(len(X), bool)
	vis[inside] = z[inside] <= near[iy[inside] * gw + ix[inside]] + margin
	return cos, vis & (cos > FACING)


def _rotation(v):
	a = float(np.linalg.norm(v))
	if a < 1e-12:
		return np.eye(3)
	k = v / a
	K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
	return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _correlation(a, b, w):
	w = w / w.sum()
	a, b = a - (w * a).sum(), b - (w * b).sum()
	den = np.sqrt((w * a * a).sum() * (w * b * b).sum())
	return float((w * a * b).sum() / den) if den > 1e-12 else -1.0


def worth(agreement, points, cover=None):
	"""What the search climbs and what cameras found from different starts are compared by: the markings' agreement, held
	down where only a few points are shared (a handful always finds something to agree with), and the outline's cover,
	which says where the head stands far better than the markings do."""
	s = agreement * min(1.0, points / float(ENOUGH)) ** 0.5
	return s if cover is None else s + OUTLINE * cover


class _Problem:
	def __init__(self, X, N, refs, photo, centre, outline=None):
		self.X, self.N, self.centre = X, N, centre
		self.photo, self.refs, self.outline = photo, refs, outline

	def camera(self, base, p):
		"""base = (R0, the head centre in that camera); p = (rotation vector, shift of the centre in the camera)."""
		R = _rotation(p[:3]) @ base[0]
		return R, base[1] + p[3:] - R @ self.centre

	def references(self, k, R, t, f):
		"""The points this camera shares with the photos that have a face, and what those show there at scale k."""
		cos, vis = seen(self.X, self.N, R, t, f, self.photo[k].shape)
		total, weight = np.zeros(len(self.X)), np.zeros(len(self.X))
		for imgs, Rr, tr, fr in self.refs:
			c, v = seen(self.X, self.N, Rr, tr, fr, imgs[k].shape)
			px, py, _ = _project(self.X[v], Rr, tr, fr, imgs[k].shape)
			w = c[v] ** 4                    # the photo that looks at a point most squarely has the say
			total[v] += w * _sample(imgs[k], px, py)
			weight[v] += w
		use = vis & (weight > 0.02)
		return use, total[use] / weight[use], np.minimum(weight[use], 1.0) * cos[use]

	def markings(self, k, R, t, f, use, ref, w):
		"""The agreement of the markings alone, -1..1."""
		px, py, _ = _project(self.X[use], R, t, f, self.photo[k].shape)
		h, wd = self.photo[k].shape
		inside = (px >= 0) & (px < wd - 1) & (py >= 0) & (py < h - 1)
		if inside.mean() < 0.8:
			return -1.0
		return _correlation(_sample(self.photo[k], px, py), ref, w)

	def score(self, k, R, t, f, use, ref, w):
		"""What the search climbs (worth)."""
		return worth(self.markings(k, R, t, f, use, ref, w), use.sum(), None if self.outline is None else self.outline(R, t))

	def search(self, k, base, p, f, steps):
		R, t = self.camera(base, p)
		use, ref, w = self.references(k, R, t, f)
		if use.sum() < LEAST:
			return -1.0, p, 0
		best = self.score(k, R, t, f, use, ref, w)
		steps = steps.copy()
		for _ in range(ROUNDS):
			for _ in range(12):
				moved = False
				for i in range(6):
					for sign in (1.0, -1.0):
						q = p.copy()
						q[i] += sign * steps[i]
						s = self.score(k, *self.camera(base, q), f, use, ref, w)
						if s > best + 1e-6:
							best, p, moved = s, q, True
							break
				if not moved:
					break
			steps *= 0.6
		return best, p, int(use.sum())


def run(steps):
	"""Run a generator of small pieces of work to its end; its return value."""
	while True:
		try:
			next(steps)
		except StopIteration as e:
			return e.value


def refine(X, N, refs, photo, R, t, f, head_px=None, outline=None):
	"""X, N: points of the fitted head and their normals. refs: [(grey picture, R, t, f)] of the photos with a face.
	photo: the side-on grey picture (rows from the top, 0..1) with the camera R, t it has now and focal length f (in
	picture widths). head_px: the head's height in the photo, in pixels. outline: (R, t) -> how well the head's
	outline covers the person in the photo, 0..1. None when the two share too little of the head to say anything."""
	return run(refine_steps(X, N, refs, photo, R, t, f, head_px, outline))


def prepared(X, refs):
	"""refs with their local-contrast pictures worked out: refine and refine_steps take these too, so that several
	searches for one photo's camera do that work once."""
	X = np.asarray(X, float)
	out = []
	for img, Rr, tr, fr in refs:
		if not isinstance(img, list):
			_, py, _ = _project(X, np.asarray(Rr, float), np.asarray(tr, float), fr, img.shape)
			h = float(py.max() - py.min())
			img = [contrast(img, s * h) for s in SCALES]
		out.append((img, np.asarray(Rr, float), np.asarray(tr, float), float(fr)))
	return out


def refine_steps(X, N, refs, photo, R, t, f, head_px=None, outline=None):
	"""refine() in pieces of well under a second each (a generator; its return value is refine's answer), so that
	the job that adds photos does not hold Blender for seconds."""
	X, N = np.asarray(X, float), np.asarray(N, float)
	R, t = np.asarray(R, float), np.asarray(t, float)
	if not refs:
		return None
	centre = (X.min(0) + X.max(0)) / 2.0
	if head_px is None:
		_, py, _ = _project(X, R, t, f, photo.shape)
		head_px = float(py.max() - py.min())
	prob = _Problem(X, N, prepared(X, refs), [contrast(photo, s * head_px) for s in SCALES], centre, outline)
	Cc = R @ centre + t
	upright = np.array([0.0, 0.0, 1.0])
	steps = np.array([np.radians(7.0), np.radians(7.0), np.radians(4.0), 0.008, 0.008, 0.02])
	tries = []
	for k, turn in enumerate(STARTS):
		if k % 3 == 0:
			yield
		# turned about the head's own upright axis, seen from the camera
		spin = _rotation(R @ upright * np.radians(turn))
		base = (spin @ R, Cc)
		s, p, n = prob.search(0, base, np.zeros(6), f, steps)
		if n:
			tries.append((s, base, p))
	if not tries:
		return None
	tries.sort(key=lambda a: -a[0])
	best = None
	for _, base, p in tries[:2]:
		yield
		s, q, n = prob.search(1, base, p, f, steps * 0.4)
		if n and (best is None or s > best[0]):
			best = (s, base, q, n)
	if best is None:
		return None
	s, base, p, n = best
	R2, t2 = prob.camera(base, p)
	use, ref, w = prob.references(1, R2, t2, f)
	agree = prob.markings(1, R2, t2, f, use, ref, w) if use.sum() >= LEAST else -1.0
	use0, ref0, w0 = prob.references(1, R, t, f)
	before = prob.markings(1, R, t, f, use0, ref0, w0) if use0.sum() >= LEAST else -1.0
	turn = float(np.degrees(np.arccos(np.clip((np.trace(R.T @ R2) - 1) / 2, -1, 1))))
	return {"R": R2, "t": t2, "score": float(agree), "before": float(before), "points": int(use.sum()), "turn_deg": turn}
