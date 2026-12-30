# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off solver client: starts solver_server.py in the system Python, keeps it running and sends it fits.
Plain Python with numpy (no Blender), so engine.py uses it inside Blender and the tests use it outside.

    solve(basis, views, U, python="python", threads="4", **kw)   -> (U, report), like solver.solve
    warm(python="python", threads="4")                           start the server now without waiting for it
    stop()                                                       end the server (Blender quitting, Face-Off off)
    status()                                                     {"running", "pid", "starts", "solves", ...}

solve() raises WorkerError when the server cannot be started, has died, takes too long or reports an error.
The caller (engine._run_solver) then runs that fit through the one-off process instead; the next fit starts a
fresh server. The views are only changed by a solve that succeeded.

The server ends by itself when this process ends, however it ends: its connection and its standard input
both close. stop() is the tidy way and is also registered with atexit by engine.py.
"""
import hashlib
import os
import secrets
import subprocess
import tempfile
import threading
import time
from multiprocessing.connection import Client

import numpy as np

try:
	from . import solver as S
except ImportError:                                   # run from the folder itself (system Python, tests)
	import solver as S

HERE = os.path.dirname(os.path.abspath(__file__))
START_SECONDS = 30        # for the server to load numpy and say which port it listens on
SOLVE_SECONDS = 180       # a full fit takes a few seconds; far beyond that the server is stuck
RETRY_SECONDS = 60        # after a server that would not start, wait this long before trying again


class WorkerError(RuntimeError):
	"""The kept-alive solver could not do this fit (the reason is the message)."""


class Worker:
	"""One running solver_server.py and the connection to it."""

	def __init__(self, python="python", threads="4"):
		self.python, self.threads = python, str(threads)
		self.sent = set()                              # ids of the bases the server holds
		self.log_path = os.path.join(tempfile.gettempdir(), f"faceoff_solver_{os.getpid()}.log")
		key = secrets.token_bytes(32)
		# four maths threads: the default thread count made each step 6 to 25 times slower on the owner's machine
		env = dict(os.environ, OPENBLAS_NUM_THREADS=self.threads)
		flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)       # no console window flashing up on Windows
		self.log_file = open(self.log_path, "w", encoding="utf-8", errors="replace")
		try:
			self.proc = subprocess.Popen([python, "-I", os.path.join(HERE, "solver_server.py")], stdin=subprocess.PIPE,
			                             stdout=subprocess.PIPE, stderr=self.log_file, env=env, creationflags=flags)
		except OSError as e:
			self.log_file.close()
			raise WorkerError(f"could not start {python}: {e}") from None
		self.conn = None
		try:
			self.proc.stdin.write(key.hex().encode() + b"\n")
			self.proc.stdin.flush()                    # stdin stays open: the server ends when it closes
			line = self._first_line()
			if not line.startswith("FACEOFF_SOLVER_PORT "):
				raise WorkerError(f"the solver server did not start ({line.strip() or self._log_tail() or 'no answer'})")
			self.conn = Client(("127.0.0.1", int(line.split()[1])), authkey=key)
		except WorkerError:
			self.close(kill=True)
			raise
		except Exception as e:
			self.close(kill=True)
			raise WorkerError(f"could not reach the solver server: {e}") from None

	def _first_line(self):
		got = []
		t = threading.Thread(target=lambda: got.append(self.proc.stdout.readline()), daemon=True)
		t.start()
		t.join(START_SECONDS)
		return got[0].decode("ascii", "replace") if got else ""

	def _log_tail(self):
		try:
			self.log_file.flush()
			with open(self.log_path, encoding="utf-8", errors="replace") as f:
				return " ".join(f.read().strip().splitlines()[-3:])
		except OSError:
			return ""

	def alive(self):
		return self.conn is not None and self.proc.poll() is None

	def call(self, meta, arrays=None, timeout=SOLVE_SECONDS):
		"""Send one request; returns (answer's meta, answer's arrays). Raises WorkerError if the server is gone."""
		if not self.alive():
			raise WorkerError("the solver server is not running")
		try:
			self.conn.send_bytes(S.to_bytes(meta, arrays))
			if not self.conn.poll(timeout):
				raise WorkerError(f"the solver server did not answer within {timeout} s")
			return S.from_bytes(self.conn.recv_bytes())
		except WorkerError:
			raise
		except Exception as e:                         # EOFError, ConnectionError, OSError, a broken archive
			raise WorkerError(f"the solver server stopped answering ({type(e).__name__}: {e})") from None

	def solve(self, basis, views, U, **kw):
		bid = basis_id(basis)
		U = np.zeros((basis.m, 3)) if U is None else np.asarray(U, float)
		d, meta = S.job_arrays(None, views, U, **kw)
		meta.update(op="solve", basis=bid)
		for attempt in (0, 1):
			if bid not in self.sent:
				ans, _ = self.call({"op": "basis", "id": bid}, S.basis_arrays(basis))
				if not ans.get("ok"):
					raise WorkerError("the solver server refused the basis: " + str(ans.get("error")))
				self.sent.add(bid)
			ans, out = self.call(meta, d)
			if ans.get("need_basis") and attempt == 0:
				self.sent.discard(bid)                 # the server dropped it (it keeps only a few)
				continue
			if not ans.get("ok"):
				raise WorkerError("the solver server failed: " + str(ans.get("error") or ans))
			return S.read_result(out, views), ans.get("seconds")
		raise WorkerError("the solver server kept asking for the basis")

	def close(self, kill=False):
		"""End the server: ask it to quit, close the connection, and make sure the process is gone."""
		if self.conn is not None:
			if not kill and self.proc.poll() is None:
				try:
					self.call({"op": "quit"}, timeout=2)
				except WorkerError:
					pass
			try:
				self.conn.close()
			except OSError:
				pass
			self.conn = None
		for pipe in (self.proc.stdin, self.proc.stdout):
			try:
				pipe.close()
			except OSError:
				pass
		try:
			self.proc.wait(0.2 if kill else 3)
		except subprocess.TimeoutExpired:
			self.proc.kill()
			try:
				self.proc.wait(3)
			except subprocess.TimeoutExpired:
				pass
		try:
			self.log_file.close()
			if not kill:
				os.remove(self.log_path)       # the log matters only when the server went wrong; then it is kept
		except OSError:
			pass


def basis_id(basis):
	"""A name for this basis that is the same whenever its control points and weights are (kept on the object)."""
	bid = getattr(basis, "_job_id", None)
	if bid is None:
		h = hashlib.sha1()
		for a in S.basis_arrays(basis).values():
			a = np.ascontiguousarray(a)
			h.update(str((a.shape, a.dtype.str)).encode())
			h.update(a.tobytes())
		bid = h.hexdigest()
		try:
			basis._job_id = bid
		except AttributeError:
			pass
	return bid


_state = {"worker": None, "failed_at": None, "starts": 0, "solves": 0, "failures": 0, "last_error": "",
          "last_seconds": None, "warming": None}


def warm(python="python", threads="4"):
	"""Start the server now, in the background, and return at once: the caller knows a fit is coming (photos are
	being added) and has something else to wait for meanwhile (the faces being found). Starting the server takes
	the system Python half a second to a second (numpy and scipy are loaded); without this the first fit paid it
	on Blender's main thread, inside the one step of the job that cannot be split up. The thread only starts a
	process and connects to it; it touches nothing of Blender's. The next solve(), stop() or status() takes the
	server over. Returns whether a start was begun."""
	_adopt(wait=False)
	w = _state["worker"]
	if (w is not None and w.alive()) or _state["warming"] is not None:
		return False
	if _state["failed_at"] is not None and time.time() - _state["failed_at"] < RETRY_SECONDS:
		return False
	box = {}

	def start():
		try:
			box["worker"] = Worker(python, threads)
		except WorkerError as e:
			box["error"] = str(e)
		except Exception as e:                         # noqa: BLE001 - a thread must not die with a traceback
			box["error"] = f"{type(e).__name__}: {e}"

	t = threading.Thread(target=start, daemon=True)
	_state["warming"] = (t, box)
	t.start()
	return True


def _adopt(wait=True):
	"""Take over the server warm() began to start. wait: until it has started (or failed); else only if it has."""
	warming = _state["warming"]
	if warming is None:
		return
	t, box = warming
	if t.is_alive():
		if not wait:
			return
		t.join(START_SECONDS + 5)
		if t.is_alive():                               # cannot happen (the start gives up by itself); never wait for ever
			return
	_state["warming"] = None
	w = box.get("worker")
	if w is None:
		_state["failed_at"] = time.time()
		_state["failures"] += 1
		_state["last_error"] = box.get("error") or "the solver server did not start"
		return
	old = _state["worker"]
	if old is not None and old.alive():
		w.close(kill=True)                             # one was started in the meantime: one server is enough
		return
	if old is not None:
		old.close(kill=True)                           # the one before has died: free its pipes and its log file
	_state["worker"] = w
	_state["failed_at"] = None
	_state["starts"] += 1


def solve(basis, views, U, python="python", threads="4", **kw):
	"""Solve on the kept-alive server, starting it if it is not running. Raises WorkerError when it cannot."""
	_adopt()
	w = _state["worker"]
	if w is not None and (not w.alive() or (w.python, w.threads) != (python, str(threads))):
		_drop(w)
		w = None
	if w is None:
		if _state["failed_at"] is not None and time.time() - _state["failed_at"] < RETRY_SECONDS:
			raise WorkerError("the solver server would not start a moment ago; not trying again yet")
		try:
			w = Worker(python, threads)
		except WorkerError as e:
			_state["failed_at"] = time.time()
			_state["failures"] += 1
			_state["last_error"] = str(e)
			raise
		_state["failed_at"] = None
		_state["worker"] = w
		_state["starts"] += 1
	try:
		(U, rep), seconds = w.solve(basis, views, U, **kw)
	except WorkerError as e:
		_state["failures"] += 1
		_state["last_error"] = str(e) + (" | " + w._log_tail() if w._log_tail() else "")
		_drop(w)                                       # whatever went wrong, the next fit starts a fresh server
		raise
	_state["solves"] += 1
	_state["last_seconds"] = seconds
	return U, rep


def _drop(w):
	if _state["worker"] is w:
		_state["worker"] = None
	w.close(kill=True)


def stop():
	"""End the server if it is running. Safe to call at any time, any number of times."""
	_adopt()                                           # one that is still starting is ended too
	w, _state["worker"] = _state["worker"], None
	_state["failed_at"] = None
	if w is not None:
		w.close()


def status():
	_adopt(wait=False)
	w = _state["worker"]
	return {"running": bool(w and w.alive()), "pid": w.proc.pid if w and w.alive() else None,
	        "starts": _state["starts"], "solves": _state["solves"], "failures": _state["failures"],
	        "last_error": _state["last_error"], "last_seconds": _state["last_seconds"],
	        "log": w.log_path if w else None}
