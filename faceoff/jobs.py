# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off jobs: long work that keeps Blender drawing, shows how far it has got and can be cancelled (P0-05).

No Blender in this file, so it can be tested on its own. A job is a list of steps. Blender (ui.py) calls
Job.tick() from a timer about twenty times a second; each tick does a little and returns at once, so the window
redraws, the viewport still turns and Esc or the Cancel button is heard between ticks. Only the main thread
touches Blender's data: a step that has to (rendering, reading the mesh, writing shape keys) does it in its own
start() or finish(), which are short; the long waits (face detection, the texture bake) are processes that the
step starts and then only watches.

    Step.start(job)    begin the work (start a process, or do a short job on the main thread)
    Step.poll(job)     -> (done, fraction 0 to 1 of this step, text); called on every tick until done
    Step.finish(job)   short work on the main thread once the step is done
    Step.cancel(job)   stop what start() began (end the process)

A job can be cancelled between ticks. It then undoes whatever its steps changed through `restore`, which the
caller gives it (put the session back as it was): the steps are written so that nothing outside the session
changes before the last step, and that one is short and cannot be cancelled.

    job.tick()            one slice of work; returns True while the job is still running
    job.cancel()          stop, restore, state "cancelled"
    job.run_blocking()    tick until the job ends (command line, tests, Blender without a window)
    job.state             "ready", "running", "done", "cancelled" or "failed"
    job.fraction, job.text, job.error
"""
import atexit
import os
import queue
import subprocess
import threading
import time

TICK_SECONDS = 0.05
_live = set()           # processes started by jobs and not yet ended: killed when the program ends


def kill_tree(proc):
	"""End a process and everything it started. A step's process may start others (the photo check runs the face
	finder as a process of its own); ending only the first left those running to their end with nobody waiting for
	them, a processor core each, after Cancel or an undo. On Windows `taskkill /T` ends the whole tree; elsewhere the
	step's process leads a process group of its own (see ProcessStep.start), which is ended as one."""
	if proc is None:
		return
	if proc.poll() is None:
		try:
			if os.name == "nt":
				subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, stdin=subprocess.DEVNULL,
				               timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
			else:
				import signal
				os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
		except Exception:
			pass
	try:
		proc.kill()
	except Exception:
		pass


def _kill_all():
	for p in list(_live):
		kill_tree(p)


atexit.register(_kill_all)


class Step:
	"""One stage of a job. weight is its share of the progress bar, label what the panel says while it runs."""
	label = ""
	weight = 1.0
	cancellable = True

	def start(self, job):
		pass

	def poll(self, job):
		return True, 1.0, ""

	def finish(self, job):
		pass

	def cancel(self, job):
		pass


class Immediate(Step):
	"""A short piece of work done on the main thread in start()."""

	def __init__(self, label, func, weight=0.2, cancellable=True):
		self.label, self.func, self.weight, self.cancellable = label, func, weight, cancellable

	def start(self, job):
		self.func(job)


class InPieces(Step):
	"""Work on the main thread cut into short pieces: func(job) is a generator, and each tick runs it on to its next
	yield, so that Blender draws and answers in between."""

	def __init__(self, label, func, weight=0.2, cancellable=True):
		self.label, self.func, self.weight, self.cancellable = label, func, weight, cancellable
		self.pieces, self.done = None, 0

	def start(self, job):
		self.pieces, self.done = self.func(job), 0

	def poll(self, job):
		try:
			next(self.pieces)
		except StopIteration:
			return True, 1.0, ""
		self.done += 1
		return False, self.done / (self.done + 5.0), ""


class ProcessStep(Step):
	"""A process started for this step (a system Python running detect.py or bake.py). Its standard output is read
	by a thread, which only fills a queue (no Blender data is touched there). Lines that begin with
	"PROGRESS <done> <of> <text>" move the bar; every other line is kept in self.lines. When it has ended, finish()
	is not called until the exit code is 0; otherwise the job fails with the end of its error output."""

	def __init__(self, label, command, weight=1.0, env=None, on_done=None, what="the helper program"):
		self.label, self.command, self.weight, self.env, self.on_done, self.what = label, command, weight, env, on_done, what
		self.proc = None
		self.lines, self.err = [], []
		self.q = queue.Queue()
		self.fraction, self.text = 0.0, label

	def _read(self, stream, sink):
		for raw in iter(stream.readline, b""):
			sink(raw.decode("utf-8", "replace").rstrip("\r\n"))
		sink(None)

	def start(self, job):
		flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)          # no console window flashing up on Windows
		env = dict(os.environ, **(self.env or {}))
		command = self.command(job) if callable(self.command) else self.command
		own_group = {} if os.name == "nt" else {"start_new_session": True}      # so kill_tree can end it with its children
		self.proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
		                             env=env, creationflags=flags, **own_group)
		self.ended = 0
		_live.add(self.proc)
		threading.Thread(target=self._read, args=(self.proc.stdout, self.q.put), daemon=True).start()
		threading.Thread(target=self._read, args=(self.proc.stderr, lambda t: self.err.append(t) if t is not None else None),
		                 daemon=True).start()

	def _drain(self):
		while True:
			try:
				line = self.q.get_nowait()
			except queue.Empty:
				return
			if line is None:
				self.ended += 1
			elif line.startswith("PROGRESS "):
				parts = line.split(" ", 3)
				try:
					self.fraction = min(1.0, int(parts[1]) / max(int(parts[2]), 1))
					self.text = parts[3] if len(parts) > 3 else self.label
				except (ValueError, IndexError):
					pass
			else:
				self.lines.append(line)

	def poll(self, job):
		self._drain()
		code = self.proc.poll()
		if code is None:
			return False, self.fraction, self.text
		_live.discard(self.proc)
		if not self.ended:                    # the reader has not yet handed over the last lines
			time.sleep(0.01)
			self._drain()
			if self.ended < 1:
				return False, self.fraction, self.text
		if code != 0:
			time.sleep(0.05)                  # let the error reader finish
			raise JobError(f"{self.what} failed: " + "\n".join(self.err)[-600:])
		self._drain()
		return True, 1.0, self.label

	def finish(self, job):
		if self.on_done:
			self.on_done(job, self)

	def cancel(self, job):
		if self.proc is not None and self.proc.poll() is None:
			kill_tree(self.proc)
			try:
				self.proc.wait(5)
			except subprocess.TimeoutExpired:
				pass
		_live.discard(self.proc)


class JobError(RuntimeError):
	"""A step failed; the message says why (shown in the panel)."""


class Job:
	def __init__(self, name, steps, restore=None, data=None):
		self.name, self.steps, self.restore = name, steps, restore
		self.data = data if data is not None else {}      # what the steps hand to each other
		self.state = "ready"
		self.i = -1
		self.phase = "next"
		self.fraction, self.text, self.error = 0.0, "", ""
		self.started = None
		self.log = []             # (seconds since start, text), for the tests and the log

	# ---- progress
	def _total(self):
		return sum(s.weight for s in self.steps) or 1.0

	def _progress(self, inside, text):
		done = sum(s.weight for s in self.steps[:self.i]) if self.i > 0 else 0.0
		w = self.steps[self.i].weight if 0 <= self.i < len(self.steps) else 0.0
		self.fraction = min(1.0, (done + w * min(max(inside, 0.0), 1.0)) / self._total())
		if text != self.text:
			self.text = text
			self.log.append((round(time.time() - self.started, 2), text))

	@property
	def running(self):
		return self.state in ("ready", "running")

	@property
	def cancellable(self):
		"""False during the last, short step, which has begun changing Blender's data."""
		return self.running and not (0 <= self.i < len(self.steps) and not self.steps[self.i].cancellable)

	# ---- driving
	def tick(self):
		"""One slice of work. Returns True while the job is still running."""
		if not self.running:
			return False
		if self.started is None:
			self.started = time.time()
			self.state = "running"
		try:
			if self.phase == "next":
				self.i += 1
				if self.i >= len(self.steps):
					self._progress(1.0, "Done")
					self.state = "done"
					return False
				self._progress(0.0, self.steps[self.i].label)
				self.phase = "start"           # the label gets one redraw before a step that blocks begins
				return True
			step = self.steps[self.i]
			if self.phase == "start":
				step.start(self)
				self.phase = "poll"
				return True
			done, frac, text = step.poll(self)
			self._progress(frac, text or step.label)
			if done:
				step.finish(self)
				self.phase = "next"
			return True
		except Exception as e:        # a step failed: leave everything as it was before the job
			self._stop_current()
			self.error = str(e) if isinstance(e, (JobError, RuntimeError)) else f"{type(e).__name__}: {e}"
			self.state = "failed"
			self._restore()
			return False

	def _stop_current(self):
		if 0 <= self.i < len(self.steps):
			try:
				self.steps[self.i].cancel(self)
			except Exception:
				pass

	def _restore(self):
		if self.restore is not None:
			try:
				self.restore()
			except Exception as e:
				self.error += f" (and putting things back failed: {e})"

	def cancel(self):
		"""Stop now and put everything back. Returns False if the job cannot be cancelled any more."""
		if not self.running:
			return False
		if not self.cancellable:
			return False
		self._stop_current()
		self.state = "cancelled"
		self._restore()
		return True

	def run_blocking(self, on_tick=None, pause=0.02):
		"""Tick until the job ends. For the command line, the tests and Blender without a window."""
		while self.tick():
			if on_tick:
				on_tick(self)
			time.sleep(pause)
		return self.state
