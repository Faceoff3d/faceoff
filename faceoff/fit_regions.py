# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Regional stiffness (P2-04) as a Better fit feature: the head can be stiffer or softer in one part than in the
rest. fit_extras calls `before` ahead of every solver run; it returns {"stiff": (m,)}, one multiplier per control
point on the offset and smoothness penalties, or None when every region is 1x and nothing is painted (the solver
then takes exactly the path it took before regions existed).

Two sources, multiplied:
    the nine settings "region_<name>"   0.25 (soft) to 10 (nearly locked), by where each control point sits
                                        (regions.classify, from the bound face points)
    the vertex group "FaceOff_Stiffness"  when "region_paint" is on: weight 0 = 0.25x, 0.5 = 1x, 1 = 10x;
                                        a vertex that is not in the group counts as 0.5

Nothing here is needed by the other features. Plan: plan/phase_02_better_fit/RESEARCH.md, section 8.
"""
import numpy as np

from . import regions as R

GROUP = "FaceOff_Stiffness"
_cache = {"basis": None, "key": None, "value": None}


def painted_all(session):
	"""(number of vertices,) painted weights of every vertex of the head, or None when the group is not there."""
	try:
		from . import engine as E
		ob = E.head_object(session)
	except Exception:          # noqa: BLE001 - no Blender (the command line without a head, the tests): nothing painted
		return None
	vg = ob.vertex_groups.get(GROUP) if ob is not None else None
	if vg is None:
		return None
	w = np.full(len(ob.data.vertices), 0.5)
	k = vg.index
	for v in ob.data.vertices:
		for g in v.groups:
			if g.group == k:
				w[v.index] = g.weight
				break
	return w


def painted_weights(session, basis):
	"""(len(basis.region),) painted weights of the head's vertices, or None when the group is not there."""
	w = painted_all(session)
	return None if w is None else w[basis.region]


def _weights(basis):
	"""The head's interpolation weights (the same matrix Basis.displace keeps for the head)."""
	if basis._wcache.get("region") is None:
		basis._wcache["region"] = np.vstack([basis.weights(basis.region[s:s + 8192])
		                                     for s in range(0, len(basis.region), 8192)])
	return basis._wcache["region"]


def paint_log(session, basis):
	"""(m,) log multiplier per control from the painted group; None when painting is off or the group is missing."""
	if not (session.get("settings") or {}).get("region_paint"):
		return None
	p = painted_weights(session, basis)
	if p is None or float(np.abs(p - 0.5).max()) < 1e-9:
		return None
	return R.paint_log_per_control(_weights(basis), p)


def stiffness(session, basis):
	"""The (m,) multiplier for solver.solve(stiff=), or None when it would be 1 everywhere."""
	st = session.get("settings") or {}
	try:
		# the panel's Stiffness alone, without "head_stiffness": counted with it, a region at 10x was cut to 5x on the
		# built-in heads (0.05 to 20 round a product of 4)
		rig = float(st.get("rigidity", 1.0))
	except (TypeError, ValueError):
		rig = 1.0
	pl = paint_log(session, basis)
	if pl is not None:
		return R.control_stiffness(session, basis, paint_log=pl, rigidity=rig if rig > 0 else None)
	# the regions alone depend on nothing but the nine settings, the head's layout and Stiffness: keep the answer
	key = (tuple(sorted(R.stiffness_values(session).items())), rig)
	if _cache["key"] != key or _cache["basis"] is not basis:
		_cache.update(key=key, basis=basis, value=R.control_stiffness(session, basis, rigidity=rig if rig > 0 else None))
	return _cache["value"]


ANCHOR_POWER = 3.0       # measured: 1 left the painted nose at 38% of its movement, 2 at 29%, 3 at 24%, 4 at 22%


def anchor(s):
	"""Extra multiplier on the offset penalty alone, where a region is stiff (s > 1): the smoothness penalty would
	otherwise pull a stiff region along with its neighbours (measured: a nose at 10x still moved half as much)."""
	a = np.where(s > 1.0, s ** ANCHOR_POWER, 1.0)
	return None if float(np.abs(a - 1.0).max()) < 1e-9 else a


def before(session, pairs, basis, X0, normals, quick=False, pose_only=False, stage="shape"):
	if stage in ("cameras", "hand"):         # these runs keep the shape as it is: nothing to stiffen
		return None
	s = stiffness(session, basis)
	if s is None:
		return None
	return {"stiff": s, "anchor": anchor(s)}
