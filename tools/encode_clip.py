# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Turn the frames of tools/make_test_clip.py into test videos (system Python, OpenCV; PyAV for variable frame rate).

    python -I tools/encode_clip.py encode <frames folder> <out.mp4> <fps> [--pad 1280x720]
    python -I tools/encode_clip.py retime <frames folder> <out.mp4> <source fps> --fps 29.97 --jitter-ms 8 [--seed 1]

encode: a steady-rate clip; --pad puts each frame, unscaled, on a grey canvas of that size (the 720p speed test).
still: the first frame repeated with sensor noise (for jitter).
retime: a variable-frame-rate clip: frame i is shown at i / fps + a random shift of up to +/- jitter-ms (kept in order);
it shows the source frame nearest in time. The container's own timestamps are written (PyAV), and <out>.times.json holds them.
"""
import argparse
from fractions import Fraction
import glob
import json
import os
import random
import sys

import cv2
import numpy as np


def frames(folder):
	return sorted(glob.glob(os.path.join(folder, "f*.png")))


def encode(folder, out, fps, pad=None):
	files = frames(folder)
	first = cv2.imread(files[0])
	h, w = first.shape[:2]
	W, H = pad or (w, h)
	vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
	for f in files:
		im = cv2.imread(f)
		if pad:
			canvas = np.full((H, W, 3), 170, np.uint8)
			y0, x0 = (H - h) // 2, (W - w) // 2
			canvas[y0:y0 + h, x0:x0 + w] = im
			im = canvas
		vw.write(im)
	vw.release()
	return len(files)


def still(folder, out, fps, seconds=3.0, noise=3.0, seed=1):
	"""The first frame again and again, with the grain of a camera sensor (gaussian noise): what a face that does not move looks
	like to a tracker, for measuring jitter."""
	im = cv2.imread(frames(folder)[0]).astype(np.float32)
	h, w = im.shape[:2]
	vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
	rng = np.random.default_rng(seed)
	n = int(seconds * fps)
	for _ in range(n):
		vw.write(np.clip(im + rng.normal(0, noise, im.shape), 0, 255).astype(np.uint8))
	vw.release()
	return n


def audio(folder, out, fps, seconds=2.0):
	"""The first `seconds` of the clip with a 440 Hz tone as its sound (to test the sound strip)."""
	import av
	files = frames(folder)[:int(seconds * fps)]
	first = cv2.imread(files[0])
	h, w = first.shape[:2]
	c = av.open(out, "w")
	v = c.add_stream("mpeg4", rate=int(fps))
	v.width, v.height, v.pix_fmt = w, h, "yuv420p"
	au = c.add_stream("aac", rate=44100)
	au.layout = "mono"
	for f in files:
		fr = av.VideoFrame.from_ndarray(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB), format="rgb24")
		for pkt in v.encode(fr):
			c.mux(pkt)
	n = int(seconds * 44100)
	tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(n) / 44100)).astype(np.float32)[None, :]
	for i in range(0, n - 1023, 1024):
		af = av.AudioFrame.from_ndarray(tone[:, i:i + 1024], format="fltp", layout="mono")
		af.sample_rate = 44100
		af.pts = i
		for pkt in au.encode(af):
			c.mux(pkt)
	for pkt in v.encode():
		c.mux(pkt)
	for pkt in au.encode():
		c.mux(pkt)
	c.close()
	return len(files)


def gap(folder, out, fps, frames_total=150, first=60, last=80):
	"""The first frames of the clip with a grey picture, no face, from frame `first` to `last` (a face that leaves the picture)."""
	files = frames(folder)[:frames_total]
	im0 = cv2.imread(files[0])
	h, w = im0.shape[:2]
	vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
	for i, f in enumerate(files):
		vw.write(np.full((h, w, 3), 170, np.uint8) if first <= i <= last else cv2.imread(f))
	vw.release()
	return len(files)


def retime(folder, out, src_fps, fps, jitter_ms, seed=1):
	import av
	files = frames(folder)
	rnd = random.Random(seed)
	n_out = int((len(files) - 1) / src_fps * fps) + 1
	times, last = [], -1.0
	for i in range(n_out):
		t = i / fps + (rnd.uniform(-1, 1) * jitter_ms / 1000.0 if i else 0.0)
		t = max(t, last + 0.004)
		times.append(t)
		last = t
	first = cv2.imread(files[0])
	h, w = first.shape[:2]
	container = av.open(out, "w")
	stream = container.add_stream("mpeg4", rate=30)
	stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
	stream.codec_context.time_base = Fraction(1, 1000)
	for t in times:
		k = min(len(files) - 1, max(0, int(round(t * src_fps))))
		im = cv2.cvtColor(cv2.imread(files[k]), cv2.COLOR_BGR2RGB)
		frame = av.VideoFrame.from_ndarray(im, format="rgb24")
		frame.pts = int(round(t * 1000))
		frame.time_base = Fraction(1, 1000)
		for pkt in stream.encode(frame):
			container.mux(pkt)
	for pkt in stream.encode():
		container.mux(pkt)
	container.close()
	json.dump({"times": times, "fps": fps}, open(out + ".times.json", "w"))
	return n_out


def main():
	ap = argparse.ArgumentParser()
	sub = ap.add_subparsers(dest="cmd", required=True)
	e = sub.add_parser("encode")
	e.add_argument("folder")
	e.add_argument("out")
	e.add_argument("fps", type=float)
	e.add_argument("--pad")
	st = sub.add_parser("still")
	st.add_argument("folder")
	st.add_argument("out")
	st.add_argument("fps", type=float)
	st.add_argument("--seconds", type=float, default=3.0)
	st.add_argument("--noise", type=float, default=3.0)
	au = sub.add_parser("audio")
	au.add_argument("folder")
	au.add_argument("out")
	au.add_argument("fps", type=float)
	g = sub.add_parser("gap")
	g.add_argument("folder")
	g.add_argument("out")
	g.add_argument("fps", type=float)
	r = sub.add_parser("retime")
	r.add_argument("folder")
	r.add_argument("out")
	r.add_argument("src_fps", type=float)
	r.add_argument("--fps", type=float, default=29.97)
	r.add_argument("--jitter-ms", type=float, default=8.0)
	r.add_argument("--seed", type=int, default=1)
	a = ap.parse_args()
	if a.cmd == "encode":
		pad = tuple(int(x) for x in a.pad.split("x")) if a.pad else None
		print("wrote", encode(a.folder, a.out, a.fps, pad), "frames to", a.out)
	elif a.cmd == "audio":
		print("wrote", audio(a.folder, a.out, a.fps), "frames to", a.out)
	elif a.cmd == "gap":
		print("wrote", gap(a.folder, a.out, a.fps), "frames to", a.out)
	elif a.cmd == "still":
		print("wrote", still(a.folder, a.out, a.fps, a.seconds, a.noise), "frames to", a.out)
	else:
		print("wrote", retime(a.folder, a.out, a.src_fps, a.fps, a.jitter_ms, a.seed), "frames to", a.out)


if __name__ == "__main__":
	sys.exit(main())
