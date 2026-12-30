# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face tracking of a video file (P4-04), in the SYSTEM Python:

    python -I video.py <video> <out.npz> [--model <face_landmarker.task>] [--landmarks] [--max-seconds N]

Reads the frames with OpenCV (the picture is turned upright when the file says it was filmed rotated), tracks the face in every
frame with MediaPipe's VIDEO mode (face_tracker.py) and writes one numpy archive:

    times      seconds from the first frame, taken from the container's own time stamps (a phone clip may be variable frame rate)
    scores     (frames, 52) ARKit scores in anim_io.ARKIT_52 order
    pose       (frames, 3) yaw, pitch, roll in radians (anim_io.Track's convention)
    found      (frames,) whether a face was found (the others hold zeros)
    landmarks  (frames, 478, 3) points in pixels, only with --landmarks (Precise mode needs them)
    size       (width, height) of the upright picture
    meta       JSON: the video's name, frames read, frames the video claims, finished (true when the whole video was read)

"PROGRESS <done> <of> <text>" lines on standard output move the progress bar (jobs.ProcessStep). The archive is rewritten every
few seconds of video, so a Cancel (the process is ended) leaves everything read so far in it: "Cancel keeps what is done".
Nothing is uploaded and nothing but the archive is written. Frames are never mirrored.
"""
import argparse
import json
import os
import queue
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CHECKPOINT_EVERY = 90          # frames between writes of the archive


def save(path, arrays, meta):
	import numpy as np
	tmp = path + ".tmp.npz"
	np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
	os.replace(tmp, path)


def main():
	import cv2
	import numpy as np
	from face_tracker import FaceTracker
	from proc_speed import full_speed
	ap = argparse.ArgumentParser()
	ap.add_argument("video")
	ap.add_argument("out")
	ap.add_argument("--model")
	ap.add_argument("--landmarks", action="store_true")
	ap.add_argument("--max-seconds", type=float, default=0)
	a = ap.parse_args()
	full_speed()
	cap = cv2.VideoCapture(a.video)
	if not cap.isOpened():
		sys.exit(f"cannot open the video file {a.video}")
	if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
		cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)          # apply the rotation the phone wrote into the file
	total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
	fps_hint = cap.get(cv2.CAP_PROP_FPS) or 0.0
	frames = queue.Queue(maxsize=8)

	def reader():
		while True:
			ok, fr = cap.read()
			if not ok:
				frames.put(None)
				return
			ms = cap.get(cv2.CAP_PROP_POS_MSEC)
			frames.put((ms, cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
	threading.Thread(target=reader, daemon=True).start()
	tracker = FaceTracker(a.model, mode="video")
	times, scores, pose, found, marks = [], [], [], [], []
	size = None
	t0 = time.time()
	print(f"PROGRESS 0 {max(total, 1)} Finding the face in the video", flush=True)

	def arrays():
		d = {"times": np.array(times) - (times[0] if times else 0.0), "scores": np.array(scores), "pose": np.array(pose),
		     "found": np.array(found, bool), "size": np.array(size or (0, 0))}
		if a.landmarks:
			d["landmarks"] = np.array(marks, np.float32)
		return d

	def meta(finished):
		return {"video": os.path.basename(a.video), "frames": len(times), "frames_claimed": total, "fps_hint": fps_hint,
		        "finished": finished, "seconds": round(time.time() - t0, 2), "cpu_seconds": round(time.process_time(), 2)}
	last_ms = -1.0
	while True:
		item = frames.get()
		if item is None:
			break
		ms, rgb = item
		if size is None:
			size = (rgb.shape[1], rgb.shape[0])
		if ms <= last_ms:                       # a container that gives no usable time stamp: step by the frame rate
			ms = last_ms + (1000.0 / fps_hint if fps_hint else 33.3)
		last_ms = ms
		r = tracker.process(rgb, int(ms))
		times.append(ms / 1000.0)
		scores.append(r.scores)
		pose.append([r.yaw, r.pitch, r.roll])
		found.append(r.found)
		if a.landmarks:
			marks.append(r.points if r.found else np.zeros((478, 3)))
		n = len(times)
		if n % 5 == 0:
			print(f"PROGRESS {n} {max(total, n)} Finding the face: frame {n} of {max(total, n)} ({n / max(time.time() - t0, 1e-6):.0f} per second)",
			      flush=True)
		if n % CHECKPOINT_EVERY == 0:
			save(a.out, arrays(), meta(False))
		if a.max_seconds and times[-1] - times[0] >= a.max_seconds:
			break
	tracker.close()
	if not times:
		sys.exit("the video has no frames")
	save(a.out, arrays(), meta(True))
	print(f"PROGRESS {len(times)} {len(times)} Face tracking done", flush=True)
	print(f"tracked {len(times)} frames, face found in {sum(found)} ({len(times) / max(time.time() - t0, 1e-6):.1f} frames per second)")
	sys.stdout.flush()
	os._exit(0)


if __name__ == "__main__":
	main()
