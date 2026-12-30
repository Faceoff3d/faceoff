# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Smoothing for face tracks (P4-03 live, P4-04 video). Pure numpy.

The One Euro filter (Casiez, Roussel and Vogel, CHI 2012) cuts jitter when a value is still and lets it through fast when it
moves: the cut-off frequency rises with the value's speed, so a blink keeps its edge while a resting brow stops trembling.

    f = OneEuro(min_cutoff=1.0, beta=2.0); y = f(x, t)         live, one sample at a time (adds a little lag)
    zero_phase(t, x, min_cutoff, beta)                         a recorded track: forward then backward, no lag
    params(smoothing)                                          the slider (0 to 1) as (min_cutoff in Hz, beta)
"""
import math

import numpy as np


def params(smoothing):
	"""Slider 0 to 1 -> (min_cutoff Hz, beta). 0 is light (15 Hz at rest), 0.5 about 2.5 Hz, 1 strong (0.4 Hz). The speed term
	beta stays at 4 so that a blink or a jaw snap still gets through (at 30 frames a second, 0.5 keeps 93% of a four-frame
	blink's height and removes about half of the noise; measured by tests/test_smoothing.py)."""
	s = min(max(float(smoothing), 0.0), 1.0)
	return 15.0 * (0.4 / 15.0) ** s, 4.0


def _alpha(cutoff, dt):
	tau = 1.0 / (2 * math.pi * cutoff)
	return 1.0 / (1.0 + tau / dt)


class OneEuro:
	"""A bank of One Euro filters, one per channel; call it with a vector (or a number) and the time in seconds."""

	def __init__(self, min_cutoff=1.0, beta=3.0, d_cutoff=1.0):
		self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
		self.x = self.dx = None
		self.t = None

	def reset(self):
		self.x = self.dx = self.t = None

	def __call__(self, x, t):
		x = np.asarray(x, float)
		if self.x is None or t <= self.t:
			self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
			return x.copy()
		dt = t - self.t
		d = (x - self.x) / dt
		a_d = _alpha(self.d_cutoff, dt)
		self.dx = a_d * d + (1 - a_d) * self.dx
		cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
		a = 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) / dt)
		self.x = a * x + (1 - a) * self.x
		self.t = t
		return self.x.copy()


def one_euro_series(t, x, min_cutoff, beta):
	"""The filter over a whole (n,) or (n, k) series, forward in time."""
	x = np.asarray(x, float)
	f = OneEuro(min_cutoff, beta)
	return np.stack([f(x[i], t[i]) for i in range(len(x))])


def zero_phase(t, x, min_cutoff, beta):
	"""Forward and backward passes averaged: the lag of one cancels the other's, peaks stay where they are."""
	x = np.asarray(x, float)
	fwd = one_euro_series(t, x, min_cutoff, beta)
	bwd = one_euro_series(t[::-1] * -1.0 + t[-1] + t[0], x[::-1], min_cutoff, beta)[::-1]
	return 0.5 * (fwd + bwd)
