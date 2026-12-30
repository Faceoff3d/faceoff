# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Vertex normals with numpy only, for Blender's side of the MetaHuman export (mh_wrap.py needs scipy, which
Blender's Python does not have)."""
import numpy as np


def normals(co, tri):
	fn = np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
	vn = np.zeros_like(co)
	for k in range(3):
		np.add.at(vn, tri[:, k], fn)
	return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-20)
