# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off: one photo solved on a head that wears an expression (P4-02), in the system Python.

learnt_shapes.py (inside Blender) writes the pinned vertices, their weights on the control points and the photo's pins
to a file and starts this; the fit itself is solver.solve, unchanged, once per stage (first the camera alone, then
the camera with the photo's own bend).

    python -I faceoff/learn_solve.py <in.npz> <out.npz>
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import solver as S  # noqa: E402


class PinBasis:
	"""Only the pinned vertices, with their weights given: what solver.solve asks of a basis and no more."""

	def __init__(self, d):
		self.verts, self.W = d["verts"], d["W"]
		self.C, self.sigma, self.L, self.mirror = d["C"], float(d["sigma"]), d["L"], d["mirror"]
		self.m = len(self.C)
		self.fade = np.ones(len(self.verts))

	def weights(self, idx):
		return self.W[np.asarray(idx)]


def main(inp, out):
	with np.load(inp) as z:
		d = {k: z[k] for k in z.files}
	meta = json.loads(str(d["meta"]))
	view = S.View(meta["name"], d["vert"], d["uv"], d["weight"], f=meta["f"], R=d["R"], t=d["t"], lock_focal=meta["lock_focal"])
	view.f0 = meta["f0"]
	basis = PinBasis(d)
	o = {}
	for i, kw in enumerate(meta["stages"]):          # each stage starts from the camera the one before it found
		U, rep = S.solve(basis, [view], U=d["U"], **kw)
		o[f"U{i}"], o[f"R{i}"], o[f"t{i}"], o[f"f{i}"] = U, np.array(view.R), np.array(view.t), np.array(view.f)
		o[f"report{i}"] = np.array(json.dumps(rep))
	np.savez(out, **o)


if __name__ == "__main__":
	main(sys.argv[1], sys.argv[2])
