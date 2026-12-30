# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off camera from a head outline (P2-02, numpy only): where a photo was taken from when no face can be found in
it (the back of the head, a profile, a small face in a full-body photo).

    place(X, N, hair, small, size, f, ...)   the camera that makes the head's silhouette (and the hair and skin
                                              inside it) fit the photo's cut-out best

The shape is held: the head as it is now is turned and moved in front of a camera until it covers the person the
way the photo shows them. What is looked at (segment.py's class picture `small`, 128 pixels wide: 1 hair, 3 skin,
4 clothes, 0 nothing):

    silhouette   the overlap (IoU) of the head's silhouette and the person above the head's lowest point (the
                 neck and shoulders go on below it and are not the head's)
    inside       of the points facing the camera, the share whose expected class (hair on the skull, skin
                 elsewhere) is the class the photo has there. A head's outline from behind is the mirror of its
                 outline from the front, so the outline alone cannot tell a turn of 45 degrees from one of 135;
                 what is inside it can: from the front most of it is face skin, from behind most of it is hair
    a prior      a face finder finds faces up to 60 or 70 degrees, so a photo where it found none is not likely
                 to be within 60 degrees of the front (its score is halved there)

score = silhouette * (0.5 + 0.5 * inside) * prior (the half is LAB_WEIGHT). Twelve turns 30 degrees apart (or, with a direction hint, the
turns within 45 degrees of it) are tried with a few distances each; the best three are refined by a pattern search over turn,
tilt, roll, the position in the picture and the distance. The distance may be held near a given one (the other
photos of the session were most likely taken from where this one was), weakly.
"""
import numpy as np

GRID = 128                     # the silhouette is worked out at this many pixels across
HAIR, SKIN, CLOTHES = 1, 3, 4  # segment.py's classes
YAW_STEP = 15.0
FRONT_PRIOR = 0.5              # no face found: a turn within FRONT_LIMIT degrees of the front counts half
FRONT_LIMIT = 60.0
HINT_REACH = 45.0              # with a direction hint only turns this close to it are tried
CLOSE = 2                      # the silhouette's closing (pixels): the points leave gaps
GROW = 1                       # and the hair's thickness the bare head does not have (pixels)
GOOD = 0.80                    # below this the photo asks which way the head faces
AMBIGUOUS = 0.03               # two turns this close in score and more than ...
FAR = 60.0                     # ... this far apart: asks as well
DIST_WEIGHT = 0.1              # the largest share of the score the distance prior may take away
PITCH_MAX, ROLL_MAX = 30.0, 25.0
LAB_WEIGHT = 0.5              # how much of the score the inside (hair and skin) decides; 0 leaves the outline alone (the tests)
ROUNDS = 7                    # the pattern search halves its steps this many times


def camera(c, yaw, pitch=0.0, roll=0.0, d=1.0, dx=0.0, dy=0.0):
	"""(R, t) of a camera looking at c from `yaw` degrees round the head (0 the front, 90 its right side, 180 the
	back), `pitch` degrees above (positive) or below the head's centre, rolled `roll` degrees, d away, with c moved
	(dx, dy) in the camera's own plane. R's rows are the camera's right, down and forward in the world, like
	engine.start_camera's."""
	a, p, r = np.radians(yaw), np.radians(pitch), np.radians(roll)
	back = np.array([-np.sin(a) * np.cos(p), -np.cos(a) * np.cos(p), np.sin(p)])       # from the head towards the camera
	forward = -back
	right = np.cross(forward, [0.0, 0.0, 1.0])
	right /= np.linalg.norm(right)
	down = np.cross(forward, right)
	cr, sr = np.cos(r), np.sin(r)
	right, down = cr * right + sr * down, -sr * right + cr * down
	R = np.stack([right, down, forward])
	t = -R @ np.asarray(c, float) + np.array([dx, dy, d])
	return R, t


def yaw_of(R, c=None):
	"""A camera's turn round the head, in degrees (0 the front, 90 the head's right side, 180 the back)."""
	forward = np.asarray(R, float)[2]
	return float(np.degrees(np.arctan2(forward[0], forward[1])) % 360.0)


def _grow(a):
	"""Every set cell sets its eight neighbours too: up and down first, then left and right."""
	b = a.copy()
	b[1:] |= a[:-1]
	b[:-1] |= a[1:]
	out = b.copy()
	out[:, 1:] |= b[:, :-1]
	out[:, :-1] |= b[:, 1:]
	return out


def _shrink(a):
	return ~_grow(~a)


def _closed(a):
	for _ in range(CLOSE + GROW):
		a = _grow(a)
	for _ in range(CLOSE):
		a = _shrink(a)
	return a


class Target:
	"""The photo's side: the class picture, the person above a line, and where a point of the head lands in it."""

	def __init__(self, small, size, f):
		self.small = np.asarray(small)
		self.h, self.w = self.small.shape
		self.f = float(f)
		W, H = size
		self.aspect = H / W
		self.person = self.small > 0
		self.person &= self.small != CLOTHES                    # clothes are not the head: the shoulders may be

	def pix(self, uv):
		"""uv in the picture's own units (the width is 1, the centre 0) -> (column, row) in the small picture."""
		return uv[:, 0] * self.w + self.w / 2.0, uv[:, 1] * self.w + self.h / 2.0


class Head:
	def __init__(self, X, N, hair):
		self.X, self.N, self.hair = np.asarray(X, float), np.asarray(N, float), np.asarray(hair, bool)
		self.c = (self.X.min(0) + self.X.max(0)) / 2.0

	def view(self, tgt, R, t):
		Xc = self.X @ R.T + t
		z = np.maximum(Xc[:, 2], 1e-6)
		uv = tgt.f * Xc[:, :2] / z[:, None]
		return Xc, uv


def cover(head, tgt, R, t):
	"""The overlap of the silhouette alone (_score_one's second part), for a search that asks for it thousands of times."""
	return _score_one(head, tgt, R, t, want_parts=True, inside_too=False)[1]


def _score_one(head, tgt, R, t, want_parts=False, inside_too=True):
	Xc, uv = head.view(tgt, R, t)
	if (Xc[:, 2] < 1e-3).any():
		return (0.0, 0.0, 0.0) if want_parts else 0.0
	px, py = tgt.pix(uv)
	ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
	inside = (ix >= 0) & (ix < tgt.w) & (iy >= 0) & (iy < tgt.h)
	if inside.sum() < 50:
		return (0.0, 0.0, 0.0) if want_parts else 0.0
	grid = np.zeros((tgt.h, tgt.w), bool)
	grid[iy[inside], ix[inside]] = True
	grid = _closed(grid)
	cut = int(min(tgt.h - 1, iy[inside].max() + GROW + 1))
	grid[cut + 1:] = False
	person = tgt.person.copy()
	person[cut + 1:] = False
	union = (grid | person).sum()
	iou = float((grid & person).sum() / union) if union else 0.0
	if not inside_too:
		return iou, iou, 0.0
	# what is inside: the points that face the camera, the class they land on
	to_cam = -(R.T @ t) - head.X
	facing = (head.N * to_cam).sum(1) > 0
	pick = facing & inside
	if pick.sum() < 20:
		lab = 0.0
	else:
		# one point per picture cell: the face is meshed finely and the scalp coarsely, and what counts is how much
		# of the picture is right, not how many points
		cell = iy[pick] * tgt.w + ix[pick]
		_, first = np.unique(cell, return_index=True)
		cls = tgt.small[iy[pick][first], ix[pick][first]]
		want = np.where(head.hair[pick][first], HAIR, SKIN)
		lab = float((cls == want).mean())
	score = iou * ((1.0 - LAB_WEIGHT) + LAB_WEIGHT * lab)
	return (score, iou, lab) if want_parts else score


def _prior(yaw, found):
	if found:
		return 1.0
	d = abs((yaw + 180.0) % 360.0 - 180.0)
	return FRONT_PRIOR if d < FRONT_LIMIT else 1.0


def _angle_gap(a, b):
	return abs((a - b + 180.0) % 360.0 - 180.0)


def _pack(head, p):
	yaw, pitch, roll, dx, dy, d = p
	return camera(head.c, yaw, pitch, roll, d, dx, dy)


def _total(head, tgt, p, hold, found=False):
	R, t = _pack(head, p)
	s = _score_one(head, tgt, R, t)
	if hold:
		s *= 1.0 - DIST_WEIGHT * min(1.0, abs(np.log(max(p[5], 1e-6) / hold)))
	return s * _prior(p[0], found)


def _start(head, tgt, yaw, frac, aim=None):
	"""A camera for this turn with the head `frac` of the person's height, its top at the person's top and its
	middle under the middle of the upper half of the person."""
	rows = np.where(tgt.person.any(1))[0]
	if len(rows) == 0:
		return None
	top, bottom = rows[0], rows[-1]
	R0, t0 = camera(head.c, yaw)
	Xc = head.X @ R0.T + t0
	y_span = (Xc[:, 1] / Xc[:, 2]).max() - (Xc[:, 1] / Xc[:, 2]).min()          # at distance 1: v units (width 1)
	want = frac * (bottom - top + 1) / tgt.w                                  # v units of the head
	d = tgt.f * y_span / max(want, 1e-6)
	R0, t0 = camera(head.c, yaw, d=d)
	Xc = head.X @ R0.T + t0
	uv = tgt.f * Xc[:, :2] / Xc[:, 2:3]
	half = tgt.person.copy()
	half[top + max(1, (bottom - top) // 2):] = False
	cols = np.where(half.any(0))[0]
	cx = (cols[0] + cols[-1] + 1) / 2.0 if len(cols) else tgt.w / 2.0
	tx = (cx - tgt.w / 2.0) / tgt.w - (uv[:, 0].min() + uv[:, 0].max()) / 2.0
	ty = (top - tgt.h / 2.0) / tgt.w - uv[:, 1].min()
	return np.array([yaw, 0.0, 0.0, tx * d / tgt.f, ty * d / tgt.f, d])


def _refine(head, tgt, p, hold, found, rounds=None):
	rounds = rounds or ROUNDS
	steps = np.array([10.0, 6.0, 5.0, 0.02, 0.02, 0.08 * p[5]])
	lo = np.array([-1e9, -PITCH_MAX, -ROLL_MAX, -1e9, -1e9, 0.3 * p[5]])
	hi = np.array([1e9, PITCH_MAX, ROLL_MAX, 1e9, 1e9, 3.0 * p[5]])
	best, p = _total(head, tgt, p, hold, found), p.copy()
	for _ in range(rounds):
		moved = True
		while moved:
			moved = False
			for i in range(6):
				for sgn in (1.0, -1.0):
					q = p.copy()
					q[i] = np.clip(q[i] + sgn * steps[i], lo[i], hi[i])
					s = _total(head, tgt, q, hold, found)
					if s > best + 1e-9:
						best, p, moved = s, q, True
						break
		steps *= 0.5
	return best, p


def place(X, N, hair, small, size, f, found=False, hint=None, hold=None, yaws=None):
	"""The camera that puts the head in X (n, 3) (normals N, hair: which points are on the hair's side of the
	head) where the person is in the class picture `small` (128 wide), size (W, H) of the photo, f its focal length
	(in widths). hint: a turn in degrees (0 front, 90 the head's right, 180 back, 270 its left) to stay near; hold: a
	distance (camera to the head's middle) to stay near, weakly; found: a face was found (no front prior).
	-> {"R", "t", "yaw", "pitch", "roll", "score", "iou", "inside", "ambiguous", "needs_hint", "trials"}
	or None when the picture has no person."""
	head = Head(X, N, hair)
	tgt = Target(small, size, f)
	if not tgt.person.any():
		return None
	if yaws is None:
		step = YAW_STEP if hint is None else 10.0
		yaws = [y for y in np.arange(0.0, 360.0, step) if hint is None or _angle_gap(y, hint) <= HINT_REACH]
	trials = []
	for yaw in yaws:
		best = None
		for frac in (0.55, 0.7, 0.85, 1.0):
			p = _start(head, tgt, yaw, frac)
			if p is None:
				continue
			s = _total(head, tgt, p, hold, found)
			if best is None or s > best[0]:
				best = (s, p)
		if best is not None:
			trials.append(best)
	if not trials:
		return None
	trials.sort(key=lambda a: -a[0])
	done = [_refine(head, tgt, p, hold, found) for _, p in trials[:3]]
	done.sort(key=lambda a: -a[0])
	score, p = done[0]
	R, t = _pack(head, p)
	_, iou, lab = _score_one(head, tgt, R, t, want_parts=True)
	yaw = float(p[0] % 360.0)
	ambiguous = any(_angle_gap(yaw, q[1][0]) > FAR and score - q[0] < AMBIGUOUS for q in done[1:])
	ambiguous |= any(_angle_gap(yaw, q[1][0]) > FAR and score - q[0] < AMBIGUOUS for q in trials[1:])
	return {"R": R, "t": t, "yaw": yaw, "pitch": float(p[1]), "roll": float(p[2]), "score": float(score), "iou": iou,
	        "inside": lab, "distance": float(p[5]), "ambiguous": bool(ambiguous),
	        "needs_hint": bool(hint is None and (iou < GOOD or ambiguous)),
	        "trials": [(float(q[1][0] % 360.0), float(q[0])) for q in trials]}
