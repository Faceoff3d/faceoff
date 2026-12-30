# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""How large a shape is, for video to animation (P4-04, after the judge's review). SYSTEM Python, numpy only; used by track.py.

MediaPipe's scores say WHEN a shape happens well and HOW MUCH badly: on the fitted male head an open jaw at 0.8 scored
0.60, a smile at 0.9 scored 0.65 and an inner brow raise at 0.8 scored 0.13. Two things set the size instead:

1. `Calibration`: what the tracker scored when the head itself made each main shape at a half and at full, in stills
   rendered by video_calib.py (Blender). A shape the tracker scores clearly (its score rises by STRONG or more from
   rest to full: the jaw, the smiles, the pucker) is read back along that curve: score -> amount.
   The same stills hold the resting head turned and nodding: `rest_at` gives the resting scores at a frame's own turn,
   which track.clean_scores takes off that frame (a turn alone raised mouthPucker to 0.3 on the fitted male head).

2. `point_gains`: for the main shapes the tracker hardly scores on this head (the brows: 0.06 at full), or for every
   main shape when there are no stills, the size comes from the face points of the clip itself. The head's own shapes
   are fitted to the points frame by frame with nothing to lean on (the head held at its turn, the other shapes at
   their scores), which gives each shape's amount as the
   points show it: the right size, but unsteady (a nod shifts the brow points as much as a raise does; it correlated
   0.45 with the truth where the score correlated 0.85). The score gives the timing. So over the clip, with what the
   head's turn explains taken out of both, the gain is the spread of the points' amount over the spread of the score
   (both are noisy measurements of the same movement), times the square root of how well the two agree: the points'
   amount is the noisier of the two, and the plain ratio of spreads read 25% high. The animation is the score times that gain. A shape is only scaled when the two agree (PARTIAL_MIN) and the score is not just noise
   (SCORE_MIN); the gain is held to GAIN_RANGE and never lowers a shape.
"""
import numpy as np

STRONG = 0.25                 # a shape whose score rises at least this much from rest to full is read back along its curve
SCORE_MIN = 0.05              # the clip's score for a shape (99th percentile) must reach this before the points may scale it
PARTIAL_MIN = 0.5             # how well the points' amount and the score must agree once the head's turn is taken out
GAIN_RANGE = (1.0, 8.0)       # the largest gain rises to 1 / (the score at full) for a shape the stills show scoring less than an eighth ...
GAIN_MAX = 25.0               # ... but never beyond this
BROWS = ("browInnerUp", "browOuterUpLeft", "browOuterUpRight")     # one brow moves as a whole: their amounts are found together
SAMPLES = 600                 # at most this many frames of the clip are measured (spread evenly)


class Calibration:
	"""The stills' answer: for each measured shape, the score at each level (0, 0.5, 1)."""

	def __init__(self, names, levels, response, rest_yaw=None, rest_pitch=None, rest_scores=None):
		self.levels = np.asarray(levels, float)
		self.response = {str(n): np.asarray(r, float) for n, r in zip(names, response)}
		self.rest_yaw = None if rest_yaw is None else np.asarray(rest_yaw, float)          # degrees, rising
		self.rest_pitch = None if rest_pitch is None else np.asarray(rest_pitch, float)
		self.rest_scores = None if rest_scores is None else np.asarray(rest_scores, float)   # (yaws, pitches, 52)

	@classmethod
	def load(cls, path):
		z = np.load(path, allow_pickle=False)
		grid = [z[k] if k in z.files else None for k in ("rest_yaw", "rest_pitch", "rest_scores")]
		return cls([str(n) for n in z["names"]], z["levels"], z["response"], *grid)

	def rest_at(self, yaw_deg, pitch_deg):
		"""(T, 52): what the tracker scored on the resting head at each of these turns (between the measured turns:
		straight lines; beyond them: the nearest measured turn). None when the resting head was not measured turned."""
		if self.rest_scores is None:
			return None

		def place(v, grid):
			v = np.clip(np.asarray(v, float), grid[0], grid[-1])
			k = np.clip(np.searchsorted(grid, v, side="right") - 1, 0, len(grid) - 2)
			return k, (v - grid[k]) / (grid[k + 1] - grid[k])
		i, a = place(yaw_deg, self.rest_yaw)
		j, b = place(pitch_deg, self.rest_pitch)
		R = self.rest_scores
		a, b = a[:, None], b[:, None]
		return (1 - a) * (1 - b) * R[i, j] + a * (1 - b) * R[i + 1, j] + (1 - a) * b * R[i, j + 1] + a * b * R[i + 1, j + 1]

	def rise(self, name):
		r = self.response.get(name)
		return 0.0 if r is None else float(r[-1] - r[0])

	def strong(self, name):
		return self.rise(name) >= STRONG

	def amount(self, name, score):
		"""Scores with the resting level already taken off -> shape amounts, along the measured curve (straight lines
		between the levels, 1 beyond the score at full)."""
		r = self.response[name]
		rel = r - r[0]
		top = rel[-1]
		xp = [0.0]
		for k in range(1, len(rel)):                     # the curve must rise: a level that scored lower than the one before is nudged up
			lo = xp[-1] + 0.02 * top
			hi = top - 0.02 * top * (len(rel) - 1 - k)
			xp.append(float(min(max(rel[k], lo), hi)))
		return np.interp(np.asarray(score, float), xp, self.levels)


def _without(F, y):
	"""y with its least-squares fit on the columns of F taken out."""
	return y - F @ np.linalg.lstsq(F, y, rcond=None)[0]


def point_amounts(project, rotation, model, obs, R_angles, scale, d, others, free, rounds=2):
	"""The amounts of the `free` shapes (a boolean per model shape) that bring the head's points onto one frame's picture
	points, with the head held at its turn and size and every other shape at `others` (m,). project, rotation: track._project
	and track.rotation. One small least-squares solve (stray points count less, amounts held to 0..1)."""
	R = rotation(*R_angles)
	shape = model.X0 + np.tensordot(np.where(free, 0.0, others), model.D, axes=1)
	pred, Q, z = project(shape, R, scale, d)
	o = obs - obs.mean(0)
	spread = float(np.sqrt(np.mean(np.sum(o ** 2, 1)))) or 1.0
	dq = np.einsum("knj,ij->kni", model.D[free], R)
	dx = scale * d * (dq[:, :, 0] / z - Q[:, 0] * dq[:, :, 1] / z ** 2)
	dy = scale * d * (-dq[:, :, 2] / z + Q[:, 2] * dq[:, :, 1] / z ** 2)
	k = int(free.sum())
	pc = pred - pred.mean(0)
	A = np.stack([dx - dx.mean(1, keepdims=True), dy - dy.mean(1, keepdims=True)], axis=2).reshape(k, -1).T / spread
	A = np.column_stack([A, pc.ravel() / spread])          # last column: the head a little larger or smaller in the picture
	b = ((o - pc) / spread).ravel()
	w = np.ones(len(o))
	x = np.zeros(k + 1)
	lo, hi = np.r_[np.zeros(k), -0.2], np.r_[np.ones(k), 0.2]
	for _ in range(rounds):
		Wd = np.repeat(w, 2)
		x = np.clip(np.linalg.solve(A.T @ (A * Wd[:, None]) + 1e-4 * np.eye(k + 1), A.T @ (b * Wd)), lo, hi)
		r = np.linalg.norm((b - A @ x).reshape(-1, 2), axis=1)
		w = np.where(r < 0.04, 1.0, 0.04 / np.maximum(r, 1e-9))
	return x[:k]


def point_gains(project, rotation, model, lm, found, rot, scale, d, cleaned, pick, names, calibration=None):
	"""{shape: gain} for the shapes of `names` that the face points show larger than the score does. project, rotation:
	track._project and track.rotation. model, lm, found, d, calibration: as in track.run; rot (radians) and scale: track.head_pose's.
	cleaned: (T, 52) the cleaned scores; pick: the model's shapes as columns of `cleaned`. Also returns what was measured,
	for the report."""
	idx = np.nonzero(found)[0]
	if len(idx) < 30 or not names:
		return {}, {}
	idx = idx[np.unique(np.linspace(0, len(idx) - 1, min(SAMPLES, len(idx))).astype(int))]
	col = {n: k for k, n in enumerate(model.names)}
	want = [n for n in names if n in col and np.percentile(cleaned[idx, pick[col[n]]], 99) >= SCORE_MIN]
	if not want:
		return {}, {}
	# all three brow shapes share the points of one brow: with one of them free alone it also takes the others' part
	# (the inner raise's points matched the truth 0.75 alone and 0.85 with the outer two free as well)
	group = set(want) | (set(BROWS) if set(want) & set(BROWS) else set())
	free = np.array([n in group for n in model.names])
	G = np.zeros((len(idx), len(model.names)))
	for a, i in enumerate(idx):
		G[a, free] = point_amounts(project, rotation, model, lm[i][model.ids][:, :2], rot[i], scale[i], d, cleaned[i][pick], free)
	deg = np.degrees(rot[idx])
	F = np.column_stack([np.clip(deg[:, 1], 0, None), np.clip(-deg[:, 1], 0, None), np.clip(deg[:, 0], 0, None),
	                     np.clip(-deg[:, 0], 0, None), np.ones(len(idx))])
	gains, seen = {}, {}
	for n in want:
		g = _without(F, G[:, col[n]])
		c = _without(F, cleaned[idx, pick[col[n]]])
		if g.std() < 1e-9 or c.std() < 1e-9:
			continue
		agree = float(np.corrcoef(g, c)[0, 1])
		ratio = float(g.std() / c.std())
		seen[n] = {"agree": round(agree, 2), "ratio": round(ratio, 2)}
		gain = ratio * float(np.sqrt(max(agree, 0.0)))
		if agree >= PARTIAL_MIN and gain > GAIN_RANGE[0]:
			rise = calibration.rise(n) if calibration is not None else 0.0
			most = max(GAIN_RANGE[1], min(1.0 / rise, GAIN_MAX)) if rise > 0 else GAIN_RANGE[1]
			gains[n] = float(min(gain, most))
	return gains, seen
