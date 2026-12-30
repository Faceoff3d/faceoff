# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""One way to start Blender in the background for Face-Off (system Python; no bpy).

Every background run goes through here: cli.py (fit, pin, solve, show, texture), workflow_cli.py (snapshots, missing
views), anim_cli.py, video_cli.py and, through cli.py, batch.py. The run starts with --factory-startup, so none of
the owner's own add-ons load (that took 10 to 60 s a start, and one of them threw errors into Face-Off's log);
Face-Off's headless scripts import `faceoff` from this folder and need nothing installed.

A run is judged by what it wrote (its result file, which is deleted first so an old one cannot count), never by
the word "Traceback" in its log: other software may print one without the run failing. When the run did fail,
reason() quotes the real error line.
"""
import os
import re
import subprocess


def command(blender, blend, script, job):
	"""The command line for `blender -b <blend> -P <script> -- <job>`, without other add-ons. blend None starts
	from Blender's empty factory scene."""
	return [blender, "-b", "--factory-startup", "--python-exit-code", "1"] + ([blend] if blend else []) + \
		["-P", script, "--", job]


def reason(text):
	"""The line that says what went wrong: the last error line after a traceback, else the last "Error"/"NOT"
	line, else the last non-empty line."""
	lines = [ln.rstrip() for ln in (text or "").splitlines() if ln.strip()]
	pat = re.compile(r"^\s*(\w+\.)*\w*(Error|Exception|Exit)\b.*:|^\s*(\w+\.)*\w*(Error|Exception)\s*$")
	for ln in reversed(lines):
		if pat.match(ln):
			return ln.strip()
	for ln in reversed(lines):
		if ln.startswith("[faceoff]") and ("fail" in ln.lower() or "error" in ln.lower()):
			return ln.strip()
	return lines[-1].strip() if lines else "Blender printed nothing"


def run(blender, blend, script, job, result_file=None, log_path=None):
	"""Run the job; returns (ok, text). ok means: Blender exited cleanly and, when `result_file` is given, wrote it
	during this run. `text` is Blender's output (also written to log_path when given)."""
	if result_file and os.path.exists(result_file):
		os.remove(result_file)
	r = subprocess.run(command(blender, blend, script, job), capture_output=True, stdin=subprocess.DEVNULL)
	text = (r.stdout + b"\n" + r.stderr).decode("utf-8", "replace")
	if log_path:
		with open(log_path, "w", encoding="utf-8", errors="replace") as f:
			f.write(text)
	ok = r.returncode == 0 and (result_file is None or os.path.exists(result_file))
	return ok, text


# ---------------------------------------------------------------- which .blend belongs to a session
BLEND_NAMES = ("faceoff.blend", "facefit.blend")


def _same(a, b):
	return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def beside(folder):
	"""The .blend that lives in the session's own folder (faceoff.blend, or facefit.blend from before the rename), or None."""
	for name in BLEND_NAMES:
		p = os.path.join(folder, name)
		if os.path.exists(p):
			return p
	return None


def resolve(session_path, sess):
	"""(the .blend to open, notes) for a session file. A session that was copied or moved still names the .blend of
	the folder it came from; when the stored path lies outside the session's own folder and a .blend sits beside the
	session, that one is used, and the notes say so. Otherwise the stored path (or, when it is gone, the one beside)."""
	folder = os.path.dirname(os.path.abspath(session_path))
	stored = sess.get("blend") or ""
	near = beside(folder)
	if stored and _same(os.path.dirname(os.path.abspath(stored)), folder) and os.path.exists(stored):
		return stored, []
	if near:
		note = []
		if stored and not _same(stored, near):
			note = [f"this session names the .blend {stored}; using the one beside the session instead: {near}"]
		return near, note
	return stored, []


def write_target(folder, stored=""):
	"""Where a background run may save the .blend: always inside the session's own folder. The stored path when it is
	there, else the .blend beside the session, else a new faceoff.blend there. Never a path outside the folder."""
	if stored and _same(os.path.dirname(os.path.abspath(stored)), folder):
		return stored
	return beside(folder) or os.path.join(folder, "faceoff.blend")


def blend_of(session_path, sess):
	"""resolve(), printing what it says (a moved session folder is announced, never silent)."""
	blend, notes = resolve(session_path, sess)
	for n in notes:
		print("note:", n)
	return blend
