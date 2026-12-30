# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Live drive inside Blender (P4-03): the head copies a face from a camera as it moves.

Capture and tracking run in a helper in the system Python (live_helper.py: OpenCV and MediaPipe, which Blender's Python
does not have). This file starts it, reads its packets from a loopback socket and applies them on Blender's main thread
(`tick`, called by a bpy.app.timers timer 120 times a second; nothing here touches Blender's data from another thread).

    live.start(head, source, mirror=True, smoothing=0.5, head_turn=True)     -> Live   (raises LiveError)
    live.current()                       the running Live, or None
    live.stop()                          ends the helper (also on file load, add-on removal and Blender quitting)
    Live.tick()                          one step: read packets, apply the newest. The timer calls it; tests may too
    Live.calibrate(seconds)              hold a neutral face: its scores become zero
    Live.record_start() / record_stop()  keyframes (one action, laid out as a loaded CSV: anim_apply.apply_track)
    Live.status_line()                   "Live: 30 fps, 41 ms"

Mirror (on by default, like a mirror or a selfie view): the head's side that appears on the same side of the screen as the
side you move moves, so closing your left eye closes the eye on the left of the screen (the head's own right eye, eyeBlinkRight),
and turning your head to your left turns the head to the left of the screen. With Mirror off the head's own left follows
your left. Left and right are the subject's own in the tracker's scores either way; nothing is ever mirrored before MediaPipe.

Timing: the helper stamps each frame with time.perf_counter() when it is grabbed; so does this file when the packet is
applied, and perf_counter is one clock for all processes on the machine, so latency = applied - grabbed is the whole delay.
"""
import atexit
import collections
import datetime
import os
import queue
import secrets
import socket
import struct
import subprocess
import tempfile
import threading
import time

import bpy
import numpy as np

from . import anim_apply as A
from . import anim_io as IO
from . import blendshapes as B
from . import smoothing as SM

HERE = os.path.dirname(os.path.abspath(__file__))
PACKET = struct.Struct("<IdddB52f3f")
INTERVAL = 1.0 / 120.0      # the timer's period: a packet waits at most this long for Blender to pick it up
START_SECONDS = 30
NO_FACE_SECONDS = 0.5       # pictures without a face for this long: the status line says so
NAMES = IO.ARKIT_52
SWAP = [NAMES.index(n[:-4] + "Right" if n.endswith("Left") else n[:-5] + "Left") if n.endswith(("Left", "Right")) else i
        for i, n in enumerate(NAMES)]


class LiveError(RuntimeError):
	"""Live drive could not start or has stopped; the message says why."""


def _python():
	from . import engine as E
	return E.env_setting("PYTHON", "python")


class Live:
	def __init__(self, head, source, mirror=True, smoothing=0.5, head_turn=True, preview=False, model=None, loop=False,
	             width=640, seconds=0, keep_history=False):
		self.head = head
		self.parts = A.parts(head)
		self.source, self.mirror, self.head_turn = str(source), mirror, head_turn
		self.smoothing = smoothing
		self.preview, self.model, self.loop, self.width, self.seconds = preview, model, loop, width, seconds
		self.gains = {}                              # per shape: a number to multiply it by (default 1)
		self.neutral = None                          # (52 scores, 3 pose angles) from Calibrate
		self.cal = None
		self.state = "starting"
		self.error = ""
		self.rec = None
		self.history = [] if keep_history else None      # (seconds from the first frame, raw scores, applied values, raw head angles, applied angles, the helper's frame number) for tests
		self.port = None
		self.pivot = None                            # the head's turn pivot (anim_apply.ensure_turn), made when the head first turns
		self.proc = self.sock = None
		self.buf = b""
		self.filt = None
		self._set_filter()
		self.stats = {"packets": 0, "applied": 0, "dropped_frames": 0, "lost_face": 0, "skipped_packets": 0}
		self.lat = collections.deque(maxlen=2000)    # (applied time, whole latency s, helper's share s)
		self.apply_times = collections.deque(maxlen=2000)
		self.last_index = -1
		self.no_face_since = None                    # when the camera's pictures stopped showing a face (None: a face is there)
		self.last_vec = None
		self.values = np.zeros(52)                   # what was applied last
		self.t_start = time.perf_counter()
		self._port_q = queue.Queue()
		self._key = secrets.token_bytes(32)
		self.log_path = os.path.join(tempfile.gettempdir(), f"faceoff_live_{os.getpid()}.log")
		self._launch()

	# ---- start
	def _launch(self):
		cmd = [_python(), "-I", os.path.join(HERE, "live_helper.py"), "--source", self.source, "--width", str(self.width)]
		if self.model:
			cmd += ["--model", self.model]
		if self.loop:
			cmd.append("--loop")
		if self.preview:
			cmd.append("--preview")
		if self.seconds:
			cmd += ["--seconds", str(self.seconds)]
		self.log_file = open(self.log_path, "w", encoding="utf-8", errors="replace")
		flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "ABOVE_NORMAL_PRIORITY_CLASS", 0)
		try:
			self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log_file,
			                             creationflags=flags)
		except OSError as e:
			self.log_file.close()
			raise LiveError(f"could not start {cmd[0]}: {e}") from None
		self.proc.stdin.write(self._key.hex().encode() + b"\n")
		self.proc.stdin.flush()                      # stdin stays open: the helper ends when it closes
		threading.Thread(target=lambda: self._port_q.put(self.proc.stdout.readline()), daemon=True).start()

	def _log_tail(self):
		try:
			self.log_file.flush()
			with open(self.log_path, encoding="utf-8", errors="replace") as f:
				lines = [ln for ln in f.read().strip().splitlines() if "faceoff live" in ln or "cannot" in ln or "Error" in ln]
			return " ".join(lines[-3:])
		except OSError:
			return ""

	def _fail(self, text):
		self.error = text
		self.state = "error"
		self._end_process(kill=True)

	def _connect(self, line):
		if not line.startswith(b"FACEOFF_LIVE_PORT "):
			self._fail("the live helper did not start" + (": " + self._log_tail() if self._log_tail() else ""))
			return
		try:
			self.port = int(line.split()[1])
			s = socket.create_connection(("127.0.0.1", self.port), timeout=3)
			s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
			s.sendall(self._key)
			s.setblocking(False)
		except OSError as e:
			self._fail(f"could not reach the live helper: {e}")
			return
		self.sock = s
		self.state = "running"

	# ---- settings
	def _set_filter(self):
		mc, beta = SM.params(self.smoothing)
		if self.smoothing <= 0:
			self.filt = None
		elif self.filt is None:
			self.filt = SM.OneEuro(mc, beta)
		else:
			self.filt.min_cutoff, self.filt.beta = mc, beta

	def set_smoothing(self, value):
		self.smoothing = value
		self._set_filter()

	def calibrate(self, seconds=1.0):
		"""Hold a neutral face: for `seconds` the scores and head angles are collected, and their average becomes zero."""
		self.cal = {"until": time.perf_counter() + seconds, "scores": [], "pose": []}

	def clear_calibration(self):
		self.neutral = None

	@property
	def calibrating(self):
		return self.cal is not None

	# ---- one step
	def tick(self):
		"""Read what the helper sent and apply the newest packet. Returns True when something was applied."""
		if self.state == "starting":
			try:
				line = self._port_q.get_nowait()
			except queue.Empty:
				if self.proc.poll() is not None:
					self._fail("the live helper stopped" + (": " + self._log_tail() if self._log_tail() else ""))
				elif time.perf_counter() - self.t_start > START_SECONDS:
					self._fail("the live helper did not start in time")
				return False
			self._connect(line)
		if self.state != "running":
			return False
		newest, n = None, 0
		while True:
			try:
				chunk = self.sock.recv(65536)
			except BlockingIOError:
				break
			except OSError:
				chunk = b""
			if not chunk:
				self.state = "ended"
				if not self.error:
					self.error = "the live helper stopped" + (": " + self._log_tail() if self._log_tail() else "")
				break
			self.buf += chunk
		size = PACKET.size
		while len(self.buf) >= size:
			p = PACKET.unpack_from(self.buf)
			self.buf = self.buf[size:]
			n += 1
			if p[4] == 2:
				self.state, self.error = "ended", ""
				break
			if newest is not None:
				self.stats["skipped_packets"] += 1
			newest = p
		self.stats["packets"] += n
		if newest is None:
			return False
		if self.last_index >= 0:           # the helper numbers every frame it grabs; the ones it did not track are dropped
			self.stats["dropped_frames"] += max(0, newest[0] - self.last_index - n)
		self.last_index = newest[0]
		try:
			self._apply(newest)
		except ReferenceError:
			self.stop()
			raise LiveError("the head was removed") from None
		return True

	def _apply(self, p):
		_, grabbed, tracked, _sent, found = p[:5]
		scores = np.array(p[5:57])
		pose = np.array(p[57:60])
		now = time.perf_counter()
		if self.cal is not None:
			if found == 1:
				self.cal["scores"].append(scores)
				self.cal["pose"].append(pose)
			if now >= self.cal["until"]:
				if self.cal["scores"]:
					self.neutral = (np.mean(self.cal["scores"], 0), np.mean(self.cal["pose"], 0))
				self.cal = None
		if found != 1:
			self.stats["lost_face"] += 1
			if self.no_face_since is None:
				self.no_face_since = now
			return
		self.no_face_since = None
		if self.neutral is not None:
			scores = scores - self.neutral[0]
			pose = pose - self.neutral[1]
		if self.mirror:
			scores = scores[SWAP]
			pose = np.array([-pose[0], pose[1], -pose[2]])
		vec = np.concatenate([scores, pose])
		if self.filt is not None:
			vec = self.filt(vec, grabbed)
		vals = vec[:52]
		if self.gains:
			vals = vals * np.array([self.gains.get(n, 1.0) for n in NAMES])
		vals = np.clip(vals, 0.0, 1.0)
		self.values = vals
		if self.history is not None:
			if not self.history:
				self._h0 = grabbed
			self.history.append((grabbed - self._h0, np.array(p[5:57]), vals.copy(), np.array(p[57:60]), vec[52:].copy(), p[0]))
		self._write(vals, vec[52:])
		done = time.perf_counter()
		self.apply_times.append(done)
		self.lat.append((done, done - grabbed, tracked - grabbed))
		self.stats["applied"] += 1
		if self.rec is not None:
			if self.rec["t0"] is None:
				self.rec["t0"] = grabbed
			self.rec["t"].append(grabbed - self.rec["t0"])
			self.rec["v"].append(vals.copy())
			self.rec["r"].append(vec[52:].copy() if self.head_turn else np.zeros(3))

	def _write(self, vals, rot):
		for ob in [self.head] + self.parts:
			k = ob.data.shape_keys
			if k is None:
				continue
			kb = k.key_blocks
			for i, n in enumerate(NAMES):
				b = kb.get(n)
				if b is not None:
					b.value = float(vals[i])
		if self.head_turn:
			if self.pivot is None:
				self.pivot = A.ensure_turn(self.head)      # the head turns about the top of its neck, not its origin on the floor
			self.pivot.rotation_euler = (float(rot[1]), float(rot[2]), float(rot[0]))      # pitch about X, roll about Y, yaw about Z

	# ---- numbers
	def fps(self, window=2.0):
		now = time.perf_counter()
		n = sum(1 for t in self.apply_times if now - t <= window)
		return n / window

	def latency_ms(self, window=None):
		"""(median, 95th percentile, helper's share of the median) in milliseconds over the recent updates."""
		now = time.perf_counter()
		rows = [r for r in self.lat if window is None or now - r[0] <= window]
		if not rows:
			return None
		whole = np.array([r[1] for r in rows]) * 1000
		mine = np.array([r[2] for r in rows]) * 1000
		return float(np.median(whole)), float(np.percentile(whole, 95)), float(np.median(mine))

	def status_line(self):
		if self.state == "starting":
			return "Live: starting the camera..."
		if self.state == "error":
			return "Live stopped: " + self.error
		if self.state == "ended":
			return "Live: the video ended." if not self.error else "Live stopped: " + self.error
		lat = self.latency_ms(2.0)
		extra = " (hold a neutral face...)" if self.calibrating else (" (recording)" if self.rec is not None else "")
		if self.no_face_since is not None and (lat is None or time.perf_counter() - self.no_face_since > NO_FACE_SECONDS):
			return "No face found in the camera picture" + extra       # pictures arrive, but nobody is in them
		return f"Live: {self.fps():.0f} fps, {lat[0]:.0f} ms{extra}" if lat else "Live: waiting for the first frame..."

	# ---- recording
	def record_start(self):
		self.rec = {"t0": None, "t": [], "v": [], "r": []}

	def record_stop(self, scene=None, simplify=0.003, start=None):
		"""Make an action from what was recorded (named 'Live <date time>'), laid out like a loaded CSV. Returns the
		report, or None when nothing was recorded."""
		rec, self.rec = self.rec, None
		if not rec or len(rec["t"]) < 2:
			return None
		scene = scene or bpy.context.scene
		track = IO.Track(list(NAMES), np.array(rec["v"]), np.array(rec["t"]), np.array(rec["r"]), None, None, [], [], [],
		                 source="")
		name = "Live " + datetime.datetime.now().strftime("%Y-%m-%d %H-%M-%S")
		return A.apply_track(self.head, track, head_rotation=self.head_turn, scene=scene, action_name=name, simplify=simplify,
		                     new_action=True, start=start)

	# ---- stop
	def _end_process(self, kill=False):
		s, self.sock = self.sock, None
		if s is not None:
			try:
				if not kill:
					s.sendall(b"stop")
			except OSError:
				pass
			try:
				s.close()
			except OSError:
				pass
		p = self.proc
		if p is not None:
			for pipe in (p.stdin, p.stdout):
				try:
					pipe.close()
				except OSError:
					pass
			try:
				p.wait(0.1 if kill else 2)
			except subprocess.TimeoutExpired:
				p.terminate()
				try:
					p.wait(2)
				except subprocess.TimeoutExpired:
					p.kill()
					try:
						p.wait(3)
					except subprocess.TimeoutExpired:
						pass
		try:
			self.log_file.close()
			os.remove(self.log_path)                 # what it said about a failure is already in self.error
		except OSError:
			pass

	def stop(self):
		"""End the helper (safe to call again). Leaves the head as it is."""
		if self.state not in ("stopped",):
			if self.rec is not None:      # a take in progress is kept, also when the video ended or the helper died
				try:
					self.record_stop()
				except (ReferenceError, B.BlendshapeError):
					pass              # the head or its shapes are gone: there is nothing to keep the take on
			if self.state != "error":
				self.state = "stopped"
			self._end_process()
		if _state["live"] is self:
			_state["live"] = None


_state = {"live": None}


def current():
	return _state["live"]


def _timer():
	live = _state["live"]
	if live is None:
		return None                              # ends the timer; start() registers it again
	try:
		live.tick()
	except LiveError:
		pass
	if live.state in ("error",):
		return None if not _redraw() else 0.5
	_redraw()
	return INTERVAL


def _redraw():
	try:
		for win in bpy.context.window_manager.windows:
			for area in win.screen.areas:
				if area.type == "VIEW_3D":
					area.tag_redraw()
	except Exception:
		pass
	return True


def start(head, source, **options):
	"""Start live drive on the head. Raises LiveError if one is already running or the head has no ARKit shapes."""
	if _state["live"] is not None and _state["live"].state in ("starting", "running"):
		raise LiveError("live drive is already running; stop it first")
	if not B.present(head):
		raise LiveError("The head has no ARKit shapes. Create them first.")
	if _state["live"] is not None:
		_state["live"].stop()            # one that ended by itself: its socket is closed and a take not yet stopped is kept
	live = Live(head, source, **options)
	from . import personal_shapes as PS
	PS._dark_mouth(head)                 # the jaw will open: the inside of the mouth is dark
	_state["live"] = live
	ensure_timer()
	return live


def ensure_timer(force=False):
	"""Make sure the timer that feeds the head is running (no timer without a window: tests and the command line call
	tick() themselves; force=True is for a test of the timer itself). Blender is asked whether the timer is registered:
	a remembered flag went stale when a file was opened, which removes every timer that is not persistent, and live
	drive could then not start again."""
	if (bpy.app.background and not force) or _state["live"] is None:
		return False
	if not bpy.app.timers.is_registered(_timer):
		bpy.app.timers.register(_timer, first_interval=INTERVAL, persistent=True)
	return True


def stop():
	live = _state["live"]
	if live is not None:
		live.stop()
	_state["live"] = None


@bpy.app.handlers.persistent
def _before_load(*_):
	"""A file is about to be opened (or a new one made): the head being driven is going away, so stop."""
	stop()


@bpy.app.handlers.persistent
def _after_load(*_):
	"""The new file is there: nothing of the old run may be left (a Live whose head is gone, a timer with no work), so
	that Start works at once."""
	stop()
	if bpy.app.timers.is_registered(_timer):
		bpy.app.timers.unregister(_timer)


def register():
	atexit.register(stop)
	if _before_load not in bpy.app.handlers.load_pre:
		bpy.app.handlers.load_pre.append(_before_load)
	if _after_load not in bpy.app.handlers.load_post:
		bpy.app.handlers.load_post.append(_after_load)


def unregister():
	stop()
	if bpy.app.timers.is_registered(_timer):
		bpy.app.timers.unregister(_timer)
	if _before_load in bpy.app.handlers.load_pre:
		bpy.app.handlers.load_pre.remove(_before_load)
	if _after_load in bpy.app.handlers.load_post:
		bpy.app.handlers.load_post.remove(_after_load)
	atexit.unregister(stop)
