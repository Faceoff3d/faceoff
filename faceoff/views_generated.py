# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Generated views inside Blender (P6-02): bring pictures made from a request back in as low-weight, tagged views.

    add_generated_views(session, paths) -> names          detect the faces, add the views, mark them generated
    add_generated_job(session, paths)   -> Job or None    the same as a job that shows progress (the caller adds the fit)
    summary(session)                    -> [(name, weight, message)] for the panel

A generated view counts for less in the fit (generated.pin_scale), stays out of the texture, and is checked against the
photos after every fit (generated.consistency, called from engine.solve). Face-Off never makes or fetches these pictures.
"""
from . import engine as E
from . import generated as GEN
from . import jobs as J


def add_generated_views(session, paths):
	names = E.add_photos(session, paths)
	for n in names:
		GEN.tag(E.get_view(session, n))
	return names


def add_generated_job(session, paths):
	job = E.add_photos_job(session, paths)
	if job is None:
		return None

	def tag(j):
		for n in j.data["names"]:
			GEN.tag(E.get_view(session, n))
	job.steps.append(J.Immediate("Marking them as generated", tag, weight=0.05))
	return job


def summary(session):
	return [(v["name"], v.get("weight", GEN.WEIGHT), (v.get("consistency") or {}).get("message", "Not checked yet: fit the head."),
	         bool(v.get("cam"))) for v in session["views"] if GEN.is_generated(v)]
