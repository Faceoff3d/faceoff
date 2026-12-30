# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off measurements (inside Blender): numbers that say how good a fit or a head is. The command line
writes them into its report, tools/fold_experiment.py prints them, tools/build_default_heads.py uses
inside_vertices to cut the mouth cavity out, and the tests in tests/ hold them against thresholds.

    fold_counts(session)        faces the fit turned inside out, and faces it bent by more than 60 degrees
    fit_metrics(session)        the above plus the largest offset and each photo's miss, as one dictionary
    shape_folds(me, base, shaped)   faces an expression shape turns inside out or bends, against the neutral face (P4-01)
    inside_vertices(ob)         vertices that cannot be seen from outside (a mouth or nose cavity)
    head_metrics(ob)            vertex, shape key and hidden-vertex counts of a head mesh
"""
import numpy as np

from . import engine as E
from . import visibility as V

ARKIT_52 = (
	"browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff",
	"cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
	"eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
	"eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
	"mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
	"mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker",
	"mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
	"mouthSmileRight", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
	"noseSneerLeft", "noseSneerRight", "tongueOut")


def _face_normals(me, X):
	"""One (unnormalised) normal per polygon for the vertex positions X: the sum over its triangles."""
	me.calc_loop_triangles()
	nt = len(me.loop_triangles)
	t = np.empty(nt * 3, np.int32)
	me.loop_triangles.foreach_get("vertices", t)
	t = t.reshape(-1, 3)
	tp = np.empty(nt, np.int32)
	me.loop_triangles.foreach_get("polygon_index", tp)
	n = np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]])
	return np.stack([np.bincount(tp, weights=n[:, k], minlength=len(me.polygons)) for k in range(3)], 1)


def fold_cosines(session):
	"""Per polygon of the head: the cosine of the angle the fit turned its normal by (1 = unchanged,
	below 0 = turned inside out)."""
	ob = E.head_object(session)
	n0 = _face_normals(ob.data, E.FX.rest(session, E.rest_coords(ob)))      # P2-00: against the starting shape, when there is one
	n1 = _face_normals(ob.data, E.current_coords(session))
	return (n0 * n1).sum(1) / (np.linalg.norm(n0, axis=1) * np.linalg.norm(n1, axis=1) + 1e-12)


def fold_counts(session):
	"""{"inside_out": faces turned inside out by the fit, "bent": faces turned by more than 60 degrees}."""
	cos = fold_cosines(session)
	return {"inside_out": int((cos < 0).sum()), "bent": int((cos < 0.5).sum())}


def shape_folds(me, base, shaped):
	"""{"inside_out", "bent"}: polygons whose normal an expression turns by more than 90 and by more than 60 degrees,
	between two sets of vertex positions of the same mesh (the fitted neutral face and that face with a shape at 1)."""
	n0, n1 = _face_normals(me, base), _face_normals(me, shaped)
	cos = (n0 * n1).sum(1) / (np.linalg.norm(n0, axis=1) * np.linalg.norm(n1, axis=1) + 1e-12)
	return {"inside_out": int((cos < 0).sum()), "bent": int((cos < 0.5).sum())}


def fit_metrics(session):
	"""The numbers a fit is judged by. Lengths are in millimetres, misses in photo pixels."""
	out = dict(fold_counts(session))
	U = None if session.get("U") is None else np.array(session["U"])
	out["offset_max_mm"] = 0.0 if U is None else round(float(np.linalg.norm(U, axis=1).max()) * 1000, 2)
	out["offset_axis_max_mm"] = 0.0 if U is None else round(float(np.abs(U).max()) * 1000, 2)
	views = session.get("views") or []
	fitted = [v for v in views if v.get("cam") and v.get("rms_px") is not None]
	out["photos"] = len(views)
	# P2-02: a photo whose camera was placed from its outline has a camera and no pin miss: it counts as fitted
	out["photos_fitted"] = len(fitted) + sum(1 for v in views if v.get("cam") and v.get("rms_px") is None
	                                         and v.get("cam_source") in ("outline", "hint"))
	out["miss_px"] = {v["name"]: v["rms_px"] for v in fitted}
	out["miss_px_worst"] = max([v["rms_px"] for v in fitted], default=None)
	out["miss_px_best"] = min([v["rms_px"] for v in fitted], default=None)
	return out


def inside_vertices(ob, rays=96, closed=0.80, max_x=0.05):
	"""Indices of the vertices that cannot be seen from outside: MakeHuman's mouth and nose cavities. A vertex
	is inside when almost every ray from it hits the mesh again (visibility.hidden_vertices, the test that
	also keeps the solver's control points off hidden vertices). Only the middle of the face (|x| below
	max_x, object space) is looked at: the ears' deep folds are not cavities."""
	me = ob.data
	n = len(me.vertices)
	co = np.empty(n * 3)
	me.vertices.foreach_get("co", co)
	co = co.reshape(n, 3)
	middle = np.where(np.abs(co[:, 0]) <= max_x)[0]
	return V.hidden_vertices(co, [p.vertices[:] for p in me.polygons], middle, rays, closed).tolist()


def head_metrics(ob):
	"""What a head mesh offers: vertices, shape keys, how many of the 52 ARKit face shapes, hidden vertices."""
	keys = [kb.name for kb in ob.data.shape_keys.key_blocks][1:] if ob.data.shape_keys else []
	return {"vertices": len(ob.data.vertices), "shape_keys": len(keys),
	        "arkit_keys": sum(1 for k in ARKIT_52 if k in keys),
	        "arkit_missing": [k for k in ARKIT_52 if k not in keys],
	        "inside_vertices": len(inside_vertices(ob)), "uv_maps": len(ob.data.uv_layers)}
