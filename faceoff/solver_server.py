# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off solver server: one system-Python process that stays running and solves fit after fit.

Starting a Python, loading numpy and passing files cost about a second per fit; the solve itself takes a
tenth of that. solver_client.py (inside Blender) therefore starts this once and sends every fit to it:

    python -I solver_server.py          (started by solver_client.py, never by hand)

How it talks:
- The first line on its standard input is the connection's key (64 hex digits), made by the client for this
  one run. The server then listens on 127.0.0.1 only, on a port the system picks, and prints
  "FACEOFF_SOLVER_PORT <n>" on its standard output. Only a client that knows the key can connect
  (multiprocessing.connection's handshake), and only one connection is ever accepted.
- Every message is a numpy .npz archive sent as bytes (never pickled Python objects). Its "meta" entry is
  JSON with "op":
      basis   keep the basis arrays under meta["id"]
      solve   solve the job (solver.pack_job without a basis) on the basis meta["basis"]; the answer is what
              solver.solve_packed returns, or {"need_basis": true} when this server has not been sent it
      drag    a solve job plus "view" and "rows": how the fit answers when those pins are dragged (drag_solver.py)
      ping    answer at once
      quit    end
  An answer's meta carries "ok", and "error" (the end of the traceback) when a solve raised.
- It ends when it is told to quit, when the connection closes, or when its standard input closes. The last
  two happen by themselves when Blender quits or dies, so no solver is ever left behind.
"""
import os
import sys
import threading
import time
import traceback
from multiprocessing.connection import Listener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import solver as S  # noqa: E402

ACCEPT_SECONDS = 30       # give up when the client never connects
MAX_BASES = 4             # a session has one; keep a few for undo across layouts and several heads


def log(*a):
	print("[faceoff solver]", *a, file=sys.stderr, flush=True)


def _full_speed():
	"""Windows only: ask not to be slowed down as a background process. Windows 11 runs a process that has no
	window at reduced speed when it likes (on the slower cores of a processor that has two kinds), which made
	the same re-fit take 0.4 s in one run and 0.9 s in the next. Returns what was done, for the log."""
	if os.name != "nt" or os.environ.get("FACEOFF_SOLVER_SPEED") == "0":
		return "as started"
	try:
		import ctypes
		from ctypes import wintypes

		class State(ctypes.Structure):          # PROCESS_POWER_THROTTLING_STATE
			_fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

		k = ctypes.WinDLL("kernel32", use_last_error=True)
		k.GetCurrentProcess.restype = wintypes.HANDLE
		k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
		state = State(1, 0x1, 0)                # execution speed: under our control, and not throttled
		ok = k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))
		return "not slowed down as a background process" if ok else "as started (Windows refused the request)"
	except Exception as e:                      # an older Windows: nothing lost
		return f"as started ({type(e).__name__})"


def _watch_parent(stdin):
	"""The client keeps our standard input open and never writes to it again: when it closes, the client
	(Blender) is gone, however it went."""
	try:
		while stdin.read(1):
			pass
	except Exception:
		pass
	os._exit(0)


def serve(conn):
	bases = {}
	while True:
		try:
			data = conn.recv_bytes()
		except (EOFError, OSError):
			return                                    # the client went away
		t0 = time.perf_counter()
		try:
			meta, d = S.from_bytes(data)
			op = meta.get("op")
			if op == "quit":
				conn.send_bytes(S.to_bytes({"ok": True}))
				return
			if op == "ping":
				reply = S.to_bytes({"ok": True, "pid": os.getpid(), "bases": len(bases)})
			elif op == "basis":
				while len(bases) >= MAX_BASES:
					bases.pop(next(iter(bases)))
				bases[meta["id"]] = S.basis_from(d)
				reply = S.to_bytes({"ok": True})
			elif op == "solve":
				basis = bases.get(meta["basis"])
				if basis is None:
					reply = S.to_bytes({"ok": False, "need_basis": True})
				else:
					out = S.solve_packed(d, basis, meta)
					reply = S.to_bytes({"ok": True, "seconds": round(time.perf_counter() - t0, 4)}, out)
			elif op == "drag":                        # a pin drag begins: the linear answer for it (drag_solver.py)
				import drag_solver
				basis = bases.get(meta["basis"])
				reply = S.to_bytes({"ok": False, "need_basis": True}) if basis is None else 					S.to_bytes({"ok": True, "seconds": round(time.perf_counter() - t0, 4)}, drag_solver.gain_packed(d, basis, meta))
			else:
				reply = S.to_bytes({"ok": False, "error": f"unknown request {op!r}"})
		except Exception:
			log(traceback.format_exc())
			reply = S.to_bytes({"ok": False, "error": traceback.format_exc()[-800:]})
		try:
			conn.send_bytes(reply)
		except (EOFError, OSError):
			return


def main():
	key = bytes.fromhex(sys.stdin.readline().strip())
	if len(key) < 16:
		sys.exit("no connection key on standard input")
	listener = Listener(("127.0.0.1", 0), authkey=key)
	out, sys.stdout = sys.stdout, sys.stderr          # nothing but the port line may go to the client's pipe
	out.write(f"FACEOFF_SOLVER_PORT {listener.address[1]}\n")
	out.flush()
	threading.Thread(target=_watch_parent, args=(sys.stdin.buffer,), daemon=True).start()
	quitter = threading.Timer(ACCEPT_SECONDS, lambda: os._exit(3))
	quitter.daemon = True
	quitter.start()
	conn = listener.accept()                           # raises (and ends the server) on a wrong key
	quitter.cancel()
	listener.close()
	log(f"serving, pid {os.getpid()}, {os.environ.get('OPENBLAS_NUM_THREADS', 'default')} maths threads, {_full_speed()}")
	try:
		serve(conn)
	finally:
		conn.close()


if __name__ == "__main__":
	main()
