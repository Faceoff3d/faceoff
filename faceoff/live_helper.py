# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off live helper (P4-03): camera (or a video file standing in for one) to face scores, in the SYSTEM Python.

    python -I live_helper.py --source <camera number | video file> [--model <face_landmarker.task>] [--loop]
                              [--preview] [--width 640] [--seconds N]          (started by live.py, never by hand)

Blender's own Python has neither OpenCV nor MediaPipe, so this runs beside it, the way solver_server.py does:

- The first line on standard input is the connection key (64 hex digits), made by Blender for this one run. The helper
  listens on 127.0.0.1 only (a port the system picks), prints "FACEOFF_LIVE_PORT <n>" on its standard output, accepts one
  connection, and drops it unless the first 32 bytes it sends are the key. Nothing else can connect, and nothing leaves
  the machine.
- A grabber thread keeps only the newest frame (the camera's own queue would add lag), the main loop tracks it with
  MediaPipe (VIDEO mode, face_tracker.py) and sends one fixed-size packet per frame (PACKET below): the frame number, the
  time it was grabbed, when tracking ended, when it was sent (all time.perf_counter(), which is one clock for every process
  on the machine, so Blender can measure the whole delay), whether a face was found (0 no, 1 yes, 2 the source ended), the 52
  ARKit scores in ARKIT_52 order and yaw, pitch, roll in radians. Frames are never mirrored here: MediaPipe's left and right
  are the subject's own. --preview shows the mirrored picture in a window, for the user only.
- It ends when Blender sends "stop" or closes the connection, when its standard input closes (Blender died), when the
  source ends (a file, unless --loop), when the preview window is closed (q or Esc), or after --seconds.
- A video file is played at its own frame rate in real time, dropping frames when tracking is slower, like a camera.
- Nothing is written to disk: no frame, no picture.
"""
import argparse
import hmac
import os
import socket
import struct
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PACKET = struct.Struct("<IdddB52f3f")        # frame, grabbed, tracked, sent, state, 52 scores, yaw, pitch, roll
KEY_BYTES = 32
ACCEPT_SECONDS = 30


def log(*a):
	print("[faceoff live]", *a, file=sys.stderr, flush=True)


def die(text, code=2):
	"""End now with a message for the log (SystemExit would wait for the stdin watcher thread and print a scare)."""
	log(text)
	os._exit(code)


def _watch_stdin(stdin):
	try:
		while stdin.read(1):
			pass
	except Exception:
		pass
	os._exit(0)                         # Blender is gone


def _watch_socket(conn):
	"""Anything the client sends (or its closing) ends us. The socket is only watched here, never read with a timeout
	of its own: a copy of it shares the blocking mode with the socket the frames are sent on, and when that one was
	given its send timeout first, a read on the copy failed at once and ended the helper before its first frame
	(about one start in three)."""
	import select
	try:
		while True:
			readable, _, broken = select.select([conn], [], [conn], 1.0)
			if readable or broken:
				break
	except Exception:
		pass
	os._exit(0)


def open_source(source, width):
	import cv2
	if str(source).isdigit():
		index = int(source)
		for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
			cap = cv2.VideoCapture(index, backend)
			if cap.isOpened():
				if width:
					cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
					cap.set(cv2.CAP_PROP_FRAME_HEIGHT, width * 3 // 4)
				cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
				t0 = time.time()
				while time.time() - t0 < 5:           # some cameras take a moment to deliver
					ok, _ = cap.read()
					if ok:
						return cap, None
				cap.release()
		die(f"cannot open camera {index} (is another program using it?)")
	cap = cv2.VideoCapture(source)
	if not cap.isOpened():
		die(f"cannot open the video file {source}")
	fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
	return cap, float(fps)


class Grabber(threading.Thread):
	"""Reads frames as fast as the camera gives them (a file: at its own rate) and keeps the newest."""

	def __init__(self, cap, fps, loop):
		super().__init__(daemon=True)
		self.cap, self.fps, self.loop = cap, fps, loop
		self.lock = threading.Lock()
		self.latest = None                # (index, grabbed_time, bgr)
		self.ended = False
		self.index = 0

	def run(self):
		start = time.perf_counter()
		n = 0
		while True:
			ok, frame = self.cap.read()
			if not ok:
				if self.fps and self.loop:
					self.cap.set(1, 0)           # CAP_PROP_POS_FRAMES
					start, n = time.perf_counter(), 0
					continue
				self.ended = True
				return
			if self.fps:                           # a file: play in real time
				due = start + n / self.fps
				wait = due - time.perf_counter()
				if wait > 0:
					time.sleep(wait)
				n += 1
			with self.lock:
				self.latest = (self.index, time.perf_counter(), frame)
				self.index += 1

	def take(self, last_index):
		with self.lock:
			if self.latest is not None and self.latest[0] != last_index:
				return self.latest
		return None


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--source", required=True)
	ap.add_argument("--model")
	ap.add_argument("--loop", action="store_true")
	ap.add_argument("--preview", action="store_true")
	ap.add_argument("--width", type=int, default=640)
	ap.add_argument("--seconds", type=float, default=0)
	a = ap.parse_args()
	key = bytes.fromhex(sys.stdin.readline().strip())
	if len(key) != KEY_BYTES:
		die("no connection key on standard input")
	import cv2                          # imported before the stdin watcher starts: loading DLLs while a thread sits in a
	from face_tracker import FaceTracker  # blocking read on the pipe was seen to stall on Windows
	from proc_speed import full_speed
	threading.Thread(target=_watch_stdin, args=(sys.stdin.buffer,), daemon=True).start()
	cap, fps = open_source(a.source, a.width)
	srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
	srv.bind(("127.0.0.1", 0))
	srv.listen(1)
	out, sys.stdout = sys.stdout, sys.stderr
	out.write(f"FACEOFF_LIVE_PORT {srv.getsockname()[1]}\n")
	out.flush()
	srv.settimeout(ACCEPT_SECONDS)
	try:
		conn, _ = srv.accept()
	except socket.timeout:
		die("Blender did not connect")
	srv.close()
	conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
	conn.settimeout(5)
	got = b""
	while len(got) < KEY_BYTES:
		chunk = conn.recv(KEY_BYTES - len(got))
		if not chunk:
			die("connection closed before the key")
		got += chunk
	if not hmac.compare_digest(got, key):
		die("wrong connection key")
	conn.settimeout(1.0)
	threading.Thread(target=_watch_socket, args=(conn,), daemon=True).start()     # waits for "stop" or the connection closing
	tracker = FaceTracker(a.model, mode="video")
	grabber = Grabber(cap, fps, a.loop)
	grabber.start()
	log(f"tracking {a.source}" + (f" at {fps:g} fps" if fps else "") + f", {full_speed()}")
	t_begin = time.perf_counter()
	last, sent, shown, fps_now = -1, 0, 0.0, 0.0
	try:
		while True:
			if a.seconds and time.perf_counter() - t_begin > a.seconds:
				break
			item = grabber.take(last)
			if item is None:
				if grabber.ended:
					conn.sendall(PACKET.pack(0, time.perf_counter(), time.perf_counter(), time.perf_counter(), 2, *([0.0] * 55)))
					break
				time.sleep(0.001)
				continue
			last, grabbed, frame = item
			rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
			r = tracker.process(rgb, int((grabbed - t_begin) * 1000))
			done = time.perf_counter()
			pkt = PACKET.pack(last, grabbed, done, time.perf_counter(), 1 if r.found else 0, *map(float, r.scores),
			                  r.yaw, r.pitch, r.roll)
			try:
				conn.sendall(pkt)
			except socket.timeout:
				pass                                # Blender is not reading: drop this one
			sent += 1
			if a.preview:
				view = cv2.flip(frame, 1)          # the mirror is for the person looking, never for MediaPipe
				if time.perf_counter() - shown > 0.5:
					shown = time.perf_counter()
					fps_now = sent / max(shown - t_begin, 1e-6)
				cv2.putText(view, f"{fps_now:.0f} fps", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
				cv2.imshow("Face-Off live (q to stop)", view)
				if cv2.waitKey(1) & 0xFF in (27, ord("q")):
					break
	except (ConnectionError, OSError):
		pass
	finally:
		tracker.close()
		try:
			conn.close()
		except OSError:
			pass
		os._exit(0)


if __name__ == "__main__":
	main()
