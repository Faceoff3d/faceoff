# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""From face tracking to animation curves (P4-04), in the SYSTEM Python:

    python -I track.py <track.npz> <out.npz> --mode fast|precise [--smoothing 0.5] [--head-model head.npz] [--neutral percentile|none]

<track.npz> is what video.py wrote. The answer is a Face-Off recording (anim_io.read_faceoff_track reads it) with the 52 shapes, the
head's yaw, pitch and roll, and in its meta which frames had no face (filled in by interpolation), what was assumed and how long it took.

Fast: MediaPipe's own 52 scores, cleaned (below). Precise: the head's own shapes fitted to the face points, with the cleaned
scores as what to lean on. In both, the head's turn is found from the face points and the head's own geometry (head_pose), so both
give the same angles, measured from the head's own rest pose.

Cleaning the scores (clean_scores), because MediaPipe's numbers are not the head's shape amounts:
- the eyes' look reads sideways when only the head turns (the iris slides against the eye corners as seen by the camera); what
  rises with the head's turn over the clip is taken off, up to LOOK_BIAS_MAX a degree (see there);
- each shape's resting level over the clip is taken off (below);
- a closed eye scores about 0.5, not 1, and less on a turned head. Blinks are set from two things together: the score against the
  clip's strongest blink and how far the lid edges are apart in the face points against the clip's open and closed eye; a closed
  eye then reaches 1;
- a closed eye's look cannot be seen: the look shapes fade with the blink;
- the main shapes (jaw, blinks, smiles, brows up, pucker, funnel, frown, puff, wide eyes) are kept as they are. Every other shape
  keeps only what the head's turn and the main shapes do not explain over the clip (a squint that only ever comes with a nod or a
  smile is the camera's view of the nod or part of the smile), counts half (LESSER_TRUST: MediaPipe's pressed lips, shrug and
  squint fire on their own), and small values are dropped (DEADBAND).

Precise in detail: for every frame, the head's own shapes are fitted to the face points. The model is the head mesh at the vertices that its
468 face points are bound to (engine.bind), moved by its 52 ARKit shape keys (the person's own once P4-01 has made them, the
generic ones until then), seen through a camera that turns the head (yaw, pitch, roll as Blender's XYZ Euler: Rz Ry Rx), scales it
and moves it in the picture (a camera whose distance is picked from a short list: no focal length needed). Per frame, starting from the last frame's answer:
the head is held at the turn head_pose found, then the shape amounts (0 to 1, ridge, with Huber weights against stray points) are
found that bring the model's points onto the picture's, leaning on the cleaned scores: lightly for the main shapes, firmly for the
blinks, the eyes' look and the lesser shapes (three shapes can each close a lid, and the points alone shared a blink out among them).
The head's pose comes out relative to the head itself, so a head looking straight at the camera reads 0, not MediaPipe's few degrees
of canonical tilt. This replaces the plan's solver.solve(shape=False) call: the same idea (fixed head, per-frame pose and expression
amounts, warm start) in 200 lines with no photos or fit needed; it uses only the bound face points, not the mesh's silhouette.

Neutral: "percentile" takes each shape's 3rd percentile over the clip as its resting level (capped at 0.5) and subtracts it, because
the scores of a resting face are rarely 0 (a made-up head read 0.8 on the brows). "none" leaves the scores as they are.
Frames without a face are filled in between their neighbours and listed. Smoothing runs forwards and backwards (no lag), blinks lighter.
"""
import argparse
import json
import os
import sys
import time

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
	os.environ.setdefault(_v, "1")        # the matrices are small; many maths threads made them several times slower (HANDOFF, thing 2)

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anim_io as IO  # noqa: E402
import smoothing as SM  # noqa: E402
import track_calib as TC  # noqa: E402

NAMES = IO.ARKIT_52


# ---------------------------------------------------------------- the model
def rotation(yaw, pitch, roll):
	"""Blender's XYZ Euler (pitch about X, roll about Y, yaw about Z, applied in that order)."""
	cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
	Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
	Ry = np.array([[cr, 0, sr], [0, 1, 0], [-sr, 0, cr]])
	Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
	return Rz @ Ry @ Rx


class HeadModel:
	"""ids: the landmark numbers that are bound to the head; X0: (n, 3) their positions on the head; D: (m, n, 3) how each of m
	shapes moves them; names: the m shape names."""

	def __init__(self, ids, X0, D, names):
		self.ids = np.asarray(ids, int)
		X0 = np.asarray(X0, float)
		self.centre = X0.mean(0)
		self.X0 = X0 - self.centre
		self.D = np.asarray(D, float)
		self.names = list(names)
		self.size = float(np.sqrt(np.mean(np.sum(self.X0[:, [0, 2]] ** 2, 1))))   # the points' spread across the picture plane

	@classmethod
	def load(cls, path):
		z = np.load(path, allow_pickle=False)
		return cls(z["ids"], z["X0"], z["D"], [str(n) for n in z["names"]])


def _centred(a):
	return a - a.mean(0)


def _project(P, R, s, d):
	"""Head-space points (n, 3), turned by R, seen from d metres away (the camera looks along +Y, so a point's depth is d + its y):
	picture-plane coordinates (right, down) in pixels, s being pixels a metre at the head's centre. Returns (points, depth)."""
	Q = P @ R.T
	z = d + Q[:, 1]
	return s * d * np.stack([Q[:, 0], -Q[:, 2]], 1) / z[:, None], Q, z


def fit_frame(model, obs, prior, state, d=0.8, lam_prior=0.5, lam_ridge=0.002, pose=None, lam=None):
	"""Fit one frame. obs: (n, 2) picture points (pixels) of the model's landmarks. prior: (m,) amounts to lean on, or None.
	state: (yaw, pitch, roll, scale, w) from the last frame, or None. d: the camera's distance in metres. pose: (yaw, pitch, roll)
	to hold the head at (only the scale and the shapes are fitted), or None to fit the pose too. lam: (m,) how firmly each
	shape leans on its prior (default lam_prior for all).
	Returns the same tuple and the rms residual (fraction of the points' spread)."""
	n = len(obs)
	o = _centred(obs)
	spread = float(np.sqrt(np.mean(np.sum(o ** 2, 1)))) or 1.0
	if state is None:
		yaw = pitch = roll = 0.0
		s = spread / model.size
		w = np.zeros(len(model.names))
	else:
		yaw, pitch, roll, s, w = state[0], state[1], state[2], state[3], state[4].copy()
	if pose is not None:
		yaw, pitch, roll = pose
	m = len(model.names)
	prior = np.zeros(m) if prior is None else prior
	weights = np.ones(n)
	Dr = None                                                       # the shapes' offsets turned like the head, kept while the pose is held
	for it in range(5 if state is None else 2):             # a frame that starts from the last one needs fewer rounds
		shape = model.X0 + np.tensordot(w, model.D, axes=1)

		def predict(a):
			return _centred(_project(shape, rotation(a[0], a[1], a[2]), a[3], d)[0])

		a = np.array([yaw, pitch, roll, s])
		free_pose = (3, 0, 1, 2) if pose is None else (3,)
		for _ in range(2):                                          # pose and scale: Gauss-Newton, numeric Jacobian
			f0 = predict(a)
			r0 = ((f0 - o) * weights[:, None]).ravel()
			J = np.zeros((r0.size, 4))
			for k in free_pose:
				dk = np.zeros(4)
				dk[k] = 1e-4 if k < 3 else 1e-4 * max(a[3], 1e-9)
				J[:, k] = ((predict(a + dk) - f0) * weights[:, None]).ravel() / dk[k]
			step = np.linalg.solve(J.T @ J + 1e-6 * np.eye(4) * (J ** 2).sum() / 4 + 1e-12 * np.eye(4), -J.T @ r0)
			a = a + step
		yaw, pitch, roll, s = a
		R = rotation(yaw, pitch, roll)
		pred, Q, z = _project(shape, R, s, d)
		pred = _centred(pred)
		# each shape's effect on the picture points, linearised where the head is now (the depth makes it not quite linear)
		if Dr is None or pose is None:
			Dr = np.einsum("knj,ij->kni", model.D, R)                  # every shape's offsets, turned like the head: (m, n, 3)
		dq = Dr
		dx = s * d * (dq[:, :, 0] / z - Q[:, 0] * dq[:, :, 1] / z ** 2)
		dy = s * d * (-dq[:, :, 2] / z + Q[:, 2] * dq[:, :, 1] / z ** 2)
		cols = np.stack([dx - dx.mean(1, keepdims=True), dy - dy.mean(1, keepdims=True)], axis=2).reshape(m, 2 * n).T   # (2n, m)
		b = (o - pred).ravel() + cols @ w
		Wd = np.repeat(weights, 2)
		A = cols / spread
		bb = b / spread
		lam_v = np.full(m, lam_prior) if lam is None else lam
		H = A.T @ (A * Wd[:, None]) + np.diag(lam_v + lam_ridge)
		g = A.T @ (bb * Wd) + lam_v * prior
		x = np.clip(np.linalg.solve(H, g), 0, 1)
		for _ in range(3):                                          # box limits: hold what hit 0 or 1, solve the rest again
			free = (x > 1e-9) & (x < 1 - 1e-9)
			fixed = ~free
			if not free.any():
				break
			rhs = g[free] - H[np.ix_(free, fixed)] @ x[fixed]
			x2 = np.linalg.solve(H[np.ix_(free, free)], rhs)
			x = x.copy()
			x[free] = np.clip(x2, 0, 1)
		w = x
		res = (o - _centred(_project(model.X0 + np.tensordot(w, model.D, axes=1), R, s, d)[0])) / spread
		r = np.linalg.norm(res, axis=1)
		weights = np.where(r < 0.04, 1.0, 0.04 / np.maximum(r, 1e-9))          # Huber: stray points count less
	return (yaw, pitch, roll, s, w), float(np.sqrt(np.mean(r ** 2)))


DISTANCES = (0.4, 0.7, 1.2, 3.0)


def estimate_distance(model, lm, found, prior_scores, samples=6):
	"""The camera's distance in metres, which the video does not say: the one from a short list that fits a spread of frames
	best, shapes and all (a head close to a wide lens shows more perspective than the same head far away). The turn-only
	points cannot tell the distances apart (tried: they chose 0.4 m for a clip filmed from 0.8)."""
	idx = np.nonzero(found)[0]
	idx = idx[np.linspace(0, len(idx) - 1, min(samples, len(idx))).astype(int)]
	best, which = 1e9, DISTANCES[0]
	for d in DISTANCES:
		tot = 0.0
		for i in idx:
			_, r = fit_frame(model, lm[i][model.ids][:, :2], prior_scores[i], None, d)
			tot += r
		if tot < best:
			best, which = tot, d
	return which


# ---------------------------------------------------------------- the head's turn
FACE_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
             172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
RIGID_MM = 2.0          # a face point that no shape moves by more than about this is trusted for the head's turn


def pose_weights(model):
	"""How much each of the model's face points counts when the head's turn is found: points that expressions hardly move (nose
	bridge, forehead, temples, eye corners) count fully, the mouth and lids little; the face's outline not at all, because
	MediaPipe's outline points slide along the silhouette as the head turns and are not fixed places on the skin."""
	moved = np.linalg.norm(model.D, axis=2).max(0)
	w = 1.0 / (1.0 + (moved / (RIGID_MM / 1000.0)) ** 2)
	w[np.isin(model.ids, FACE_OVAL)] = 0.0
	return w if (w > 0.2).sum() >= 12 else np.ones(len(model.ids))


def head_pose(model, lm, found, d, w=None, rounds=3):
	"""Yaw, pitch, roll (radians, (T, 3)) and scale (pixels a metre) of the head in every frame, from its own face points: the
	turn that puts the model's points (at rest, no expression) onto the picture's, weighted by pose_weights. The angles are
	the head's own (0 = as the head stands in its file), so no offset has to be guessed and Fast and Precise agree."""
	w = pose_weights(model) if w is None else w
	sw = np.sqrt(w)[:, None]
	wsum = w.sum()
	T = len(lm)
	out, scale = np.zeros((T, 3)), np.zeros(T)
	a = None

	def centred(P):
		return P - (P * w[:, None]).sum(0) / wsum
	for i in range(T):
		if not found[i]:
			continue
		o = centred(lm[i][model.ids][:, :2])
		if a is None:
			a = np.array([0.0, 0.0, 0.0, float(np.sqrt((np.sum(o ** 2, 1) * w).sum() / wsum)) / model.size])

		def predict(q):
			return centred(_project(model.X0, rotation(q[0], q[1], q[2]), q[3], d)[0])
		for _ in range(rounds if i else rounds + 5):
			f0 = predict(a)
			r0 = ((f0 - o) * sw).ravel()
			J = np.zeros((r0.size, 4))
			for k in range(4):
				dk = np.zeros(4)
				dk[k] = 1e-4 if k < 3 else 1e-4 * max(a[3], 1e-9)
				J[:, k] = ((predict(a + dk) - f0) * sw).ravel() / dk[k]
			a = a + np.linalg.solve(J.T @ J + 1e-9 * np.eye(4) * max((J ** 2).sum(), 1e-12), -J.T @ r0)
		out[i], scale[i] = a[:3], a[3]
	return out, scale


# ---------------------------------------------------------------- cleaning MediaPipe's scores
MAIN = ("jawOpen", "eyeBlinkLeft", "eyeBlinkRight", "mouthSmileLeft", "mouthSmileRight", "browInnerUp", "browOuterUpLeft",
        "browOuterUpRight", "mouthPucker", "mouthFunnel", "mouthFrownLeft", "mouthFrownRight", "cheekPuff", "eyeWideLeft",
        "eyeWideRight", "tongueOut")
DRIVERS = ("jawOpen", "mouthSmileLeft", "mouthSmileRight", "eyeBlinkLeft", "eyeBlinkRight")      # what a lesser shape may be a side effect of
DEADBAND = {"main": 0.03, "other": 0.10}
DEADBAND_SHARE = 0.12            # a main shape's dead zone is never more than this share of what the tracker scores at full on this head
LESSER_TRUST = 0.5               # MediaPipe's lesser shapes (pressed lips, shrug, squint, roll ...) are noisy: they count half
LEAN_READ_BACK = 6.0             # Precise: how firmly a shape leans on a size read back from stills of the head (0.5 otherwise)
LEAN_BLINK = 20.0                # Precise: blinks are already read from the lids' own points (blink_curve); the whole face's fit only lowers them
LEAN_NO_SCORE = 0.03             # Precise: a main shape whose cleaned score is well under this leans as firmly as a lesser shape
BLINK_SCORE_USUAL = 0.6          # MediaPipe's score for a closed eye when the clip has no clear blink to measure it from
# The eyes' look and the head's turn. With the eyes held straight in the head, MediaPipe's look scores still rise as the head
# turns: by 0.005 to 0.018 a degree on the rendered heads (it differs from head to head, and from left to right). With eyes that
# stay on the camera while the head turns they rise by about 0.035 a degree more, and that part is real. So each look shape's rise
# per degree of turn is measured over the clip itself (open eyes only) and taken off, but never more than LOOK_BIAS_MAX a degree:
# a head whose eyes are fixed loses the whole of it, eyes kept on the camera keep most of their look.
# Per shape: the direction of yaw (+1: the head turned to the subject's left) or of pitch (+1: nose down) that raises it.
LOOK_BIAS = {"eyeLookInLeft": (1, 0), "eyeLookOutRight": (1, 0), "eyeLookInRight": (-1, 0), "eyeLookOutLeft": (-1, 0),
             "eyeLookDownLeft": (0, -1), "eyeLookDownRight": (0, -1), "eyeLookUpLeft": (0, 1), "eyeLookUpRight": (0, 1)}
LOOK_BIAS_MAX = 0.02
# Looking up or down has nothing to do with a turn to the side, yet those scores rise with it, most of all when the head also nods
# (eyes still: 0.38 for a 22 degree turn of the fitted male head). The stills of the resting head show that rise: what they score at
# the frame's turn above what they score facing forward at the same nod is taken off.
LOOK_LEVEL = ("eyeLookDownLeft", "eyeLookDownRight", "eyeLookUpLeft", "eyeLookUpRight")
# face points of each eye: (upper lid, lower lid) pairs across the opening; MediaPipe's left and right are the subject's own
LIDS = {"Left": ((385, 380), (386, 374), (387, 373)), "Right": ((160, 144), (159, 145), (158, 153))}
FACE_SIZE = ((33, 263), (168, 2))          # outer eye corners; nose bridge to under the nose: a size that a turn or a nod alone barely changes


def lid_opening(lm):
	"""{"Left"/"Right": (T,) how far the lid edges are apart, as a fraction of the face's size in the picture}."""
	def dist(a, b):
		return np.linalg.norm(lm[:, a, :2] - lm[:, b, :2], axis=1)
	size = np.sqrt(dist(*FACE_SIZE[0]) ** 2 + dist(*FACE_SIZE[1]) ** 2)
	return {side: sum(dist(u, l) for u, l in pairs) / len(pairs) / np.maximum(size, 1e-9) for side, pairs in LIDS.items()}


def blink_curve(score, opening, found):
	"""A blink amount 0 to 1 that reaches 1 when the eye is shut. score: MediaPipe's blink score with its resting level off.
	opening: lid_opening for that eye, or None. Both are set against the clip itself: the score against its strongest blink
	(BLINK_SCORE_USUAL when the clip has none), the opening against the open eye (90th percentile) and the most closed one."""
	peak = float(np.percentile(score[found], 99.7)) if found.any() else 0.0
	by_score = np.clip(score / (peak if peak >= 0.25 else BLINK_SCORE_USUAL), 0, 1)
	if opening is None:
		return np.clip((by_score - 0.1) / 0.65, 0, 1)
	wide = float(np.percentile(opening[found], 90))
	shut = float(opening[found].min())
	if shut > 0.5 * wide:                        # the eye never closes in this clip
		shut = 0.3 * wide
	by_lids = np.clip((wide - opening) / max(wide - shut, 1e-9), 0, 1)
	return np.clip((0.5 * (by_score + by_lids) - 0.15) / 0.45, 0, 1)


def _nonneg_fit(F, y, rounds=8):
	"""Least squares with coefficients that may not be negative (a few rounds of dropping the negative ones)."""
	use = np.ones(F.shape[1], bool)
	c = np.zeros(F.shape[1])
	for _ in range(rounds):
		if not use.any():
			break
		sol = np.linalg.lstsq(F[:, use], y, rcond=None)[0]
		if (sol >= 0).all():
			c[:] = 0.0
			c[use] = sol
			break
		idx = np.nonzero(use)[0]
		use[idx[sol < 0]] = False
		c[:] = 0.0
	return c


def _deadband(x, width):
	"""Values under `width` become 0, the rest are stretched so that 1 stays 1."""
	return np.clip((x - width) / (1.0 - width), 0, 1)


def clean_scores(scores, found, pose, lm=None, neutral="percentile", notes=None, calibration=None):
	"""MediaPipe's scores (T, 52) made into shape amounts: see the top of this file. pose: (T, 3) the head's turn in radians.
	lm: the face points (T, 478, 3) or None. calibration: track_calib.Calibration (what the tracker scored on stills of this
	head making its own shapes) or None. Returns (cleaned (T, 52), resting levels (52,))."""
	notes = [] if notes is None else notes
	col = {n: i for i, n in enumerate(NAMES)}
	x = np.array(scores, float)
	deg = np.degrees(np.asarray(pose, float))
	opening = lid_opening(lm) if lm is not None else {}
	at_rest = calibration.rest_at(deg[:, 0], deg[:, 1]) if calibration is not None else None
	if at_rest is not None:
		# what the tracker scores on this head's resting face at each frame's own turn (stills of the head, video_calib.py)
		keep = np.array([n in LOOK_BIAS for n in NAMES])      # the eyes' look has its own correction below, measured on the clip
		x = np.where(keep[None, :], x, np.clip(x - at_rest, 0, 1))
		level = [col[n] for n in LOOK_LEVEL]
		forward = calibration.rest_at(np.zeros(len(deg)), deg[:, 1])
		x[:, level] = np.clip(x[:, level] - np.clip(at_rest[:, level] - forward[:, level], 0, None), 0, 1)
		notes.append("resting scores of this head at each frame's turn taken off (from stills of the head)")
	for n, (sy, sp_) in LOOK_BIAS.items():
		turn = np.clip(sy * deg[:, 0] + sp_ * deg[:, 1], 0, None)            # degrees in the direction that raises this shape
		side = "Left" if n.endswith("Left") else "Right"
		seen = found & (x[:, col["eyeBlink" + side]] < 0.25)                  # open eyes: a blink hides the look
		if seen.sum() >= 30 and turn[seen].max() > 3.0:
			A = np.stack([turn[seen], np.ones(int(seen.sum()))], 1)
			slope = float(np.linalg.lstsq(A, x[seen, col[n]], rcond=None)[0][0])
			x[:, col[n]] -= float(np.clip(slope, 0.0, LOOK_BIAS_MAX)) * turn
	rest = np.zeros(52)
	if neutral == "percentile":
		rest = np.minimum(np.percentile(x[found], 3, axis=0), 0.5)
		notes.append(f"resting level taken off each shape (3rd percentile over the clip, highest {rest.max():.2f})")
	x = np.clip(x - rest, 0, 1)
	for side in ("Left", "Right"):
		b = blink_curve(x[:, col["eyeBlink" + side]], opening.get(side), found)
		x[:, col["eyeBlink" + side]] = b
		for n in LOOK_BIAS:
			if n.endswith(side):
				x[:, col[n]] *= 1.0 - b              # a closed eye's look cannot be seen
	notes.append("blinks set against the clip's own closed and open eye" + ("" if lm is not None else " (scores only)"))
	if found.sum() >= 45:
		turn = [np.clip(deg[:, 1], 0, None), np.clip(-deg[:, 1], 0, None), np.clip(deg[:, 0], 0, None), np.clip(-deg[:, 0], 0, None)]
		main = [x[:, col[n]] for n in DRIVERS]
		shut = 1.0 - x[:, col["jawOpen"]]              # a smile with the lips together reads as pressed lips, an open one does not
		main += [x[:, col["mouthSmileLeft"]] * shut, x[:, col["mouthSmileRight"]] * shut]
		for i, n in enumerate(NAMES):
			if n in MAIN or x[found, i].max() < DEADBAND["other"]:
				continue
			# the eyes' look really does go with the head's turn (eyes kept on the camera): only the main shapes are taken out of it
			F = np.stack(main if n in LOOK_BIAS else turn + main, 1)
			F = F / np.maximum(np.abs(F[found]).max(0), 1e-9)
			x[:, i] = np.clip(x[:, i] - F @ _nonneg_fit(F[found], x[found, i]), 0, 1)
		notes.append("lesser shapes keep only what the head's turn and the main shapes do not explain")
	read_back = []
	for i, n in enumerate(NAMES):
		if n.startswith("eyeBlink"):
			continue
		if n not in MAIN and n not in LOOK_BIAS:
			x[:, i] *= LESSER_TRUST
		elif n in MAIN and calibration is not None and calibration.strong(n):
			# the score read back as the amount that scored it on this head. The dead zone comes first: the noise is in the
			# score, and the curve's foot would make it larger (a flicker of 0.09 in a pucker read back as 0.23)
			x[:, i] = calibration.amount(n, _deadband(x[:, i], DEADBAND["main"]))
			read_back.append(n)
			continue
		width = DEADBAND["main" if n in MAIN else "other"]
		if n in MAIN and calibration is not None and calibration.rise(n) > 0:
			# the fitted male head's full inner brow raise scores 0.045: a dead zone of 0.03 would leave nothing of it
			width = min(width, DEADBAND_SHARE * calibration.rise(n))
		x[:, i] = _deadband(x[:, i], width)
	if read_back:
		notes.append("sizes read back from stills of this head making its own shapes: " + ", ".join(read_back))
	return x, rest


# ---------------------------------------------------------------- the whole clip
def fill_gaps(t, X, found):
	"""Fill the rows where no face was found from the rows around them. Returns (X, list of [first row, last row] gaps)."""
	gaps = []
	if found.all() or not found.any():
		return X, gaps
	i = 0
	while i < len(found):
		if not found[i]:
			j = i
			while j + 1 < len(found) and not found[j + 1]:
				j += 1
			gaps.append([i, j])
			i = j + 1
		else:
			i += 1
	good = np.nonzero(found)[0]
	out = X.copy()
	for c in range(X.shape[1]):
		out[:, c] = np.interp(t, t[good], X[good, c])
	return out, gaps


def run(track, mode="fast", smoothing=0.5, model=None, neutral="percentile", progress=None, calibration=None):
	"""track: the dictionary video.py's archive holds. calibration: track_calib.Calibration or None.
	Returns (values (T, 52), head_rot (T, 3) radians, meta, which rows were filled in)."""
	t = np.asarray(track["times"], float)
	found = np.asarray(track["found"], bool)
	scores = np.asarray(track["scores"], float)
	pose = np.asarray(track["pose"], float)
	T = len(t)
	notes = []
	t0 = time.time()
	if not found.any():
		raise SystemExit("no face was found in the video")
	pose = np.where(found[:, None], pose, 0.0)
	lm = np.asarray(track["landmarks"], float) if "landmarks" in track else None
	if lm is not None and lm.shape[0] != T:
		raise SystemExit("the landmarks do not match the frames")
	meta = {"mode": mode, "frames": T, "notes": notes}
	if mode == "precise" and (model is None or lm is None):
		raise SystemExit("Precise mode needs the head model (--head-model) and the face points (video.py --landmarks)")
	# the head's turn: from the head's own geometry when it is known (both modes), else MediaPipe's with its resting tilt taken off
	d = None
	if model is not None and lm is not None:
		col = {n: i for i, n in enumerate(NAMES)}
		pick = [col[n] for n in model.names]
		rough = np.clip(scores - np.minimum(np.percentile(scores[found], 3, axis=0), 0.5), 0, 1)
		d = estimate_distance(model, lm, found, rough[:, pick])
		rot, head_scale = head_pose(model, lm, found, d)
		meta["camera_distance_m"] = d
		meta["head_pose"] = "from the head's own face points (relative to the head itself)"
		notes.append(f"head turn from the head's own face points; camera distance taken as {d} m (the video does not say; "
		             f"chosen from {DISTANCES} by the fit)")
	else:
		rot = pose.copy()
		rot[:, 1:] -= np.median(pose[found][:, 1:], axis=0)
		meta["head_pose"] = "MediaPipe's, with the clip's middle pitch and roll taken as level"
		notes.append("head turn from MediaPipe (no head model): the clip's middle pitch and roll are taken as level")
	cleaned, rest = clean_scores(scores, found, rot, lm, neutral, notes, calibration)
	if d is not None:
		# the size of the main shapes the tracker hardly scores on this head (all of them when there are no stills): from the
		# face points of the clip, with the score's timing (track_calib.point_gains)
		ask = [n for n in MAIN if not n.startswith("eyeBlink") and not (calibration is not None and calibration.strong(n))]
		gains, seen = TC.point_gains(_project, rotation, model, lm, found, rot, head_scale, d, cleaned, pick, ask, calibration)
		for n, g in gains.items():
			cleaned[:, col[n]] = np.clip(cleaned[:, col[n]] * g, 0, 1)
		meta["point_gains"] = {n: round(g, 2) for n, g in gains.items()}
		meta["point_gains_seen"] = seen
		if gains:
			notes.append("sizes taken from the face points (score times gain): " + ", ".join(f"{n} x{g:.1f}" for n, g in gains.items()))
	if mode == "precise":
		values = np.zeros((T, 52))
		state, resid = None, np.zeros(T)
		# how firmly each shape leans on the cleaned score: the main shapes lightly (the points decide how far the jaw opens),
		# the blinks, the eyes' look and the lesser shapes firmly (the points alone share a closing lid out among three shapes)
		# A shape whose size was read back from stills of this head (track_calib) leans on that harder: the stills show that
		# the tracker's points follow a part smile less than the head's own shape does (a smile at 0.9 fitted as 0.6).
		# A main shape the tracker gives no score for in a frame is held as firmly as a lesser one: the points alone brought
		# in a frown (0.18) to make up for a smile they follow too little.
		def lean(n):
			if n.startswith("eyeBlink"):
				return LEAN_BLINK
			if n not in MAIN:
				return 6.0
			return LEAN_READ_BACK if calibration is not None and calibration.strong(n) else 0.5
		lam0 = np.array([lean(n) for n in model.names])
		is_main = lam0 < 6.0
		for i in range(T):
			if not found[i]:
				continue
			prior = cleaned[i][pick]
			lam = np.where(is_main, lam0 + (6.0 - lam0) * np.exp(-prior / LEAN_NO_SCORE), lam0)
			state, resid[i] = fit_frame(model, lm[i][model.ids][:, :2], prior, state, d, pose=rot[i], lam=lam)
			values[i, pick] = state[4]
			if progress and i % 5 == 0:
				progress(i, T)
		# shapes the head model does not carry (none, normally) keep the cleaned score
		missing = [i for i in range(52) if NAMES[i] not in model.names]
		values[:, missing] = cleaned[:, missing]
		meta["fit_rms_fraction_of_face"] = float(np.sqrt(np.mean(resid[found] ** 2)))
	else:
		values = cleaned.copy()
	interp = np.zeros(T, bool)
	values, gaps = fill_gaps(t, values, found)
	rot, _ = fill_gaps(t, rot, found)
	if gaps:
		interp = ~found
		notes.append(f"{int((~found).sum())} frames had no face and were filled in between their neighbours")
	meta["gaps"] = gaps
	# smoothing, both ways in time: blinks lighter so none is smoothed away
	if smoothing > 0 and T > 3:
		mc, beta = SM.params(smoothing)
		mcb, betab = SM.params(smoothing * 0.3)
		blink = [i for i, n in enumerate(NAMES) if n.startswith("eyeBlink")]
		rest_i = [i for i in range(52) if i not in blink]
		values[:, rest_i] = SM.zero_phase(t, values[:, rest_i], mc, beta)
		values[:, blink] = SM.zero_phase(t, values[:, blink], mcb, betab * 2)
		deg = np.degrees(rot)
		rot = np.radians(SM.zero_phase(t, deg, mc, 0.05))
	values = np.clip(values, 0, 1)
	meta["seconds"] = round(time.time() - t0, 2)
	meta["smoothing"] = smoothing
	meta["neutral"] = neutral
	meta["interpolated"] = int(interp.sum())
	return values, rot, meta, interp


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("track")
	ap.add_argument("out")
	ap.add_argument("--mode", choices=("fast", "precise"), default="fast")
	ap.add_argument("--smoothing", type=float, default=0.5)
	ap.add_argument("--head-model")
	ap.add_argument("--neutral", choices=("percentile", "none"), default="percentile")
	ap.add_argument("--calibration", help="video_calib.py's stills of the head making its own shapes, scored")
	a = ap.parse_args()
	z = np.load(a.track, allow_pickle=False)
	track = {k: z[k] for k in z.files if k != "meta"}
	vmeta = json.loads(str(z["meta"])) if "meta" in z.files else {}
	model = HeadModel.load(a.head_model) if a.head_model else None
	calibration = TC.Calibration.load(a.calibration) if a.calibration and os.path.exists(a.calibration) else None

	def progress(i, n):
		print(f"PROGRESS {i} {n} Fitting the head to frame {i} of {n}", flush=True)
	print("PROGRESS 0 1 Making the animation", flush=True)
	values, rot, meta, interp = run(track, a.mode, a.smoothing, model, a.neutral, progress, calibration)
	meta.update({"fps": float(1.0 / np.median(np.diff(track["times"]))) if len(track["times"]) > 1 else None, "video": vmeta.get("video"),
	             "finished": vmeta.get("finished", True), "video_cpu_seconds": vmeta.get("cpu_seconds"),
	             "cpu_seconds": round(time.process_time(), 2)})
	np.savez(a.out, names=np.array(NAMES), values=values.astype(np.float32), times=np.asarray(track["times"], float), head_rot=rot,
	         interpolated=interp, meta=np.array(json.dumps(meta)))
	print(f"PROGRESS 1 1 Animation made")
	print(f"{a.mode} mode: {len(values)} frames in {meta['seconds']} s")
	sys.stdout.flush()


if __name__ == "__main__":
	main()
