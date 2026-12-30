# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""`cli.py video`: make an animation of a session's head from a video file (system Python; the work is done in Blender).

    python -I faceoff/cli.py video --session <dir>/session.json --video clip.mp4 [--mode fast|precise] [--smoothing 0.5]
                                   [--head-motion rotation|none] [--start 1] [--no-audio] [--csv out.csv] [--sheet 8]

The animation goes on the head in the session's .blend (do not run this on a session that is open in the panel). The work
files and the report go to <session folder>/video_work. With --sheet N, <session folder>/contact_sheet.jpg shows N frames:
the video's own frame beside the head as the animation poses it.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_run  # noqa: E402


def add_arguments(sub):
	a = sub.add_parser("video", help="track a face video and put the motion on the head")
	a.add_argument("--session", required=True)
	a.add_argument("--video", required=True)
	a.add_argument("--mode", choices=("fast", "precise"), default="fast")
	a.add_argument("--smoothing", type=float, default=0.5)
	a.add_argument("--head-motion", choices=("rotation", "none"), default="rotation")
	a.add_argument("--start", type=int, default=1)
	a.add_argument("--no-audio", action="store_true")
	a.add_argument("--csv", help="also write the animation as a Live Link Face CSV")
	a.add_argument("--sheet", type=int, default=0, help="make a contact sheet of this many frames")


def contact_sheet(folder, video, rep, out):
	import cv2
	import numpy as np
	cap = cv2.VideoCapture(video)
	tiles = []
	for i, sec in enumerate(rep["sheet_seconds"]):
		cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000.0)
		ok, fr = cap.read()
		# read and written through memory: OpenCV's own file functions fail on a path with non-English letters (Windows)
		picture = os.path.join(folder, f"sheet_{i}.png")
		head = cv2.imdecode(np.fromfile(picture, np.uint8), cv2.IMREAD_COLOR) if os.path.exists(picture) else None
		if not ok or head is None:
			continue
		h = 360
		fr = cv2.resize(fr, (int(fr.shape[1] * h / fr.shape[0]), h))
		head = cv2.resize(head, (h, h))
		cv2.putText(fr, f"{sec:.2f} s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
		tiles.append(np.hstack([fr, head]))
	if len(tiles) % 2:       # an odd picture is not dropped: its row is filled up with black
		tiles.append(np.zeros_like(tiles[-1]))
	rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
	if rows:
		ok, data = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
		if ok:
			data.tofile(out)
			return out


def run(a, blender, read_session):
	sess = read_session(a.session)
	folder = os.path.dirname(os.path.abspath(a.session))
	job = {"session": os.path.abspath(a.session), "video": os.path.abspath(a.video), "mode": a.mode, "smoothing": a.smoothing,
	       "head_motion": a.head_motion, "add_audio": not a.no_audio, "start": a.start, "csv": a.csv and os.path.abspath(a.csv),
	       "sheet": a.sheet, "out": folder}
	jp = os.path.join(folder, "video_job.json")
	json.dump(job, open(jp, "w", encoding="utf-8"))
	rp = os.path.join(folder, "video_report.json")
	ok, text = blender_run.run(blender(), blender_run.blend_of(a.session, sess), os.path.join(HERE, "video_headless.py"), jp, result_file=rp)
	if not ok:
		print("FAILED: " + blender_run.reason(text) + chr(10) + chr(10).join(text.splitlines()[-20:]))
		sys.exit(1)
	rep = json.load(open(rp, encoding="utf-8"))
	if rep.get("error"):
		print("NOT DONE:", rep["error"])
		sys.exit(1)
	print(rep["text"])
	for n in rep["report"].get("track_notes", []):
		print("  note:", n)
	if "csv_rows" in rep:
		print(f"CSV: {rep['csv_rows']} rows in {a.csv}")
	if a.sheet:
		path = contact_sheet(folder, os.path.abspath(a.video), rep, os.path.join(folder, "contact_sheet.jpg"))
		print("contact sheet:", path)
