# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Video to animation inside Blender (no window), started by video_cli.py:

    blender -b <file.blend> -P video_headless.py -- <job.json>

Job: session (session.json path), video, mode, smoothing, head_motion, add_audio, start, csv (path, optional), sheet (number of frames
for a contact sheet, optional), out (folder). Writes <out>/video_report.json, saves the .blend with the animation and, with sheet,
<out>/sheet_<n>.png renders of the head (video_cli.py puts them beside the video's own frames).
"""
import json
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from faceoff import anim_apply as A  # noqa: E402
from faceoff import blendshapes as B  # noqa: E402
from faceoff import engine as E  # noqa: E402
from faceoff import video_job as V  # noqa: E402


def render_head(head, path, size=640):
	"""The head and its parts, as they are at the current frame, from the front through an 85 mm lens (like tools/make_test_clip.py)."""
	parts = A.parts(head)
	tmp = E._TempScene([head] + parts, (size, size))
	try:
		co = np.array([v.co[:] for v in head.data.vertices])
		tmp.cam.type = "PERSP"
		tmp.cam.lens = 85
		tmp.scene.eevee.taa_render_samples = 6
		tmp.cam_ob.location = (0.0, float(co[:, 1].min()) - 0.75, float(co[:, 2].min() + co[:, 2].max()) / 2 - 0.03)
		tmp.cam_ob.rotation_euler = (np.radians(90), 0, 0)
		tmp.light_ob.rotation_euler = (np.radians(40), 0, np.radians(-15))
		tmp.light.energy = 3.0
		tmp.render(path)
	finally:
		tmp.close()


def main():
	job = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
	out = job["out"]
	s = E.load(job["session"])
	head = E.head_object(s)
	rep = {}
	try:
		if not B.present(head):
			B.create(head)
		rep["report"] = V.run(head, job["video"], session=s, mode=job["mode"], smoothing=job["smoothing"],
		                      head_motion=job["head_motion"], add_audio=job["add_audio"], start=job.get("start"),
		                      work_dir=os.path.join(out, "video_work"))
		rep["text"] = V.describe(rep["report"])
		if job.get("csv"):
			rep["csv_rows"] = A.save_csv(head, job["csv"])
		n = int(job.get("sheet") or 0)
		if n:
			r = rep["report"]
			frames = np.linspace(r["first"], r["last"], n).round().astype(int)
			rep["sheet_frames"] = [int(f) for f in frames]
			rep["sheet_seconds"] = [round((f - r["first"]) / A.scene_fps(bpy.context.scene), 3) for f in frames]
			for i, f in enumerate(frames):
				bpy.context.scene.frame_set(int(f))
				render_head(head, os.path.join(out, f"sheet_{i}.png"))
	except (V.VideoError, B.BlendshapeError) as e:
		rep["error"] = str(e)
	if "error" not in rep:
		bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath)
	json.dump(rep, open(os.path.join(out, "video_report.json"), "w"), indent=1)


main()
