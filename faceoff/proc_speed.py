# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Ask Windows not to slow this process down (P4-03, P4-04). The same request solver_server.py makes: Windows 11 runs a process
that has no window at reduced speed when it likes (on the slower cores of a processor with two kinds), which made the same
work take twice as long from one run to the next. Plain Python, no Blender, safe to call on any system."""
import os


def full_speed():
	"""Switch off execution-speed throttling for this process (Windows only). Returns what was done, for a log line."""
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
