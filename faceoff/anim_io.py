# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face animation files (P4-05): readers, writers and the Track that carries a recording. No Blender in this file, so
the tests, the video tracker and the command line can all use it.

A Track is a recording as plain numbers:

    times      seconds from the first row (None when the file has no timecodes: one row per frame)
    names      the ARKit shapes the file holds, spelt as the head's shape keys (eyeBlinkLeft, ...)
    values     (rows, len(names)) shape values, 0 to 1
    head_rot   None or (rows, 3) yaw, pitch, roll in radians. Yaw is positive when the head turns to its own left,
               pitch positive when the nose goes down, roll positive when the top of the head tips to its own left
    eye_rot    None or (rows, 6): left yaw, pitch, roll, right yaw, pitch, roll, in radians
    fps        the rate the file was recorded at, when it says (None otherwise)
    ignored    columns the file has and Face-Off does not use (anything unknown; the timecode and Live Link Face's
               BlendShapeCount are used and are not listed)
    rot_columns  the rotation columns the file has (reported as ignored when Head rotation is off)
    notes      things the reader had to guess, in words

Readers (all by column name, never by position, matched without regard to case):
    read_livelink_csv(path)    Live Link Face's CSV
    read_facecap_txt(path)     Face Cap's text file
    read_a2f_json(path)        Audio2Face's blendshape JSON
    read_faceoff_track(path)   Face-Off's own recording (.npz), made by write_faceoff_track
    read_any(path)             picks the reader from the file's extension and first lines
Writers: write_livelink_csv(track, path, fps=60), write_faceoff_track(track, path).
"""
import csv
import json
import os
import re
import zipfile

import numpy as np

# the same names, in the same order, as metrics.ARKIT_52 (a test holds them together); repeated here so that this
# file needs no Blender
ARKIT_52 = (
	"browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff",
	"cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
	"eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
	"eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
	"mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
	"mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker",
	"mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
	"mouthSmileRight", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
	"noseSneerLeft", "noseSneerRight", "tongueOut")

HEAD_COLUMNS = ("HeadYaw", "HeadPitch", "HeadRoll")
EYE_COLUMNS = ("LeftEyeYaw", "LeftEyePitch", "LeftEyeRoll", "RightEyeYaw", "RightEyePitch", "RightEyeRoll")
LIVELINK_FPS = 60            # the rate Live Link Face records at; used for a file whose timecode does not say
STANDARD_RATES = (24, 25, 30, 48, 50, 60, 100, 120)
DEGREES_ABOVE = 6.4          # rotation values that go past 2 pi are degrees; smaller ones are taken as radians


class AnimError(RuntimeError):
	"""A file that cannot be read as animation; the message says why, in words for the user."""


def canon(name):
	return "".join(ch for ch in str(name).lower() if ch.isalnum())


_LOOKUP = {canon(n): n for n in ARKIT_52}
_HEAD = {canon(n): i for i, n in enumerate(HEAD_COLUMNS)}
_EYE = {canon(n): i for i, n in enumerate(EYE_COLUMNS)}


def arkit_name(column):
	"""The head's name for a column heading (EyeBlinkLeft -> eyeBlinkLeft), or None."""
	return _LOOKUP.get(canon(column))


class Track:
	def __init__(self, names, values, times=None, head_rot=None, eye_rot=None, fps=None, ignored=(), rot_columns=(),
	             notes=(), source=""):
		self.names = list(names)
		self.values = np.asarray(values, float).reshape(-1, len(self.names)) if len(self.names) else np.zeros((0, 0))
		self.times = None if times is None else np.asarray(times, float)
		self.head_rot = None if head_rot is None else np.asarray(head_rot, float)
		self.eye_rot = None if eye_rot is None else np.asarray(eye_rot, float)
		self.fps, self.ignored, self.rot_columns = fps, list(ignored), list(rot_columns)
		self.notes, self.source = list(notes), source

	@property
	def rows(self):
		return len(self.values)

	@property
	def duration(self):
		return float(self.times[-1] - self.times[0]) if self.times is not None and len(self.times) > 1 else 0.0

	def channel(self, name):
		return self.values[:, self.names.index(name)]


# ---------------------------------------------------------------- timecodes
_TC = re.compile(r"^\s*(\d+):(\d+):(\d+)(?:[:;](\d+)(?:\.(\d+))?|\.(\d+))?\s*$")


def parse_timecode(text):
	"""'HH:MM:SS:FF.fff' (Live Link Face), 'HH:MM:SS:FF', 'HH:MM:SS;FF', 'HH:MM:SS.fff' or plain seconds.
	Returns ('frames', whole seconds, frame number with its fraction) or ('seconds', seconds), or None."""
	t = str(text).strip()
	m = _TC.match(t)
	if m:
		h, mi, s, ff, sub, secfrac = m.groups()
		whole = int(h) * 3600 + int(mi) * 60 + int(s)
		if ff is not None:
			return "frames", whole, float(int(ff) + (float("0." + sub) if sub else 0.0))
		return "seconds", whole + (float("0." + secfrac) if secfrac else 0.0)
	try:
		return "seconds", float(t)
	except ValueError:
		return None


def timecodes_to_seconds(texts):
	"""Seconds from the first row for a column of timecodes, and the rate they were counted at (None when they are
	seconds). The rate of 'HH:MM:SS:FF' codes is not written in the file: it is the smallest usual rate above the
	largest frame number seen, and when the file is shorter than a second (so the frame number never wraps) Live Link
	Face's 60. Returns (times, rate, note) or None when the column is not usable."""
	parsed = [parse_timecode(t) for t in texts]
	if not parsed or any(p is None for p in parsed):
		return None
	if all(p[0] == "seconds" for p in parsed):
		t = np.array([p[1] for p in parsed], float)
		return t - t[0], None, ""
	if any(p[0] == "seconds" for p in parsed):
		return None
	whole = np.array([p[1] for p in parsed], float)
	ff = np.array([p[2] for p in parsed], float)
	# the codes are the time of day: a take that runs past midnight goes on from 00:00:00, it does not go back a day
	whole += 86400.0 * np.concatenate([[0], np.cumsum(np.diff(whole) < -43200)])
	top = int(np.floor(ff.max()))
	note = ""
	rate = next((r for r in STANDARD_RATES if r > top), None)
	if rate is None:
		rate = top + 1
	if whole.max() == whole.min() and rate < LIVELINK_FPS:
		rate = LIVELINK_FPS           # under a second: the frame number has not wrapped, so it says nothing about the rate
		note = f"the timecode rate is not in the file; taken as {LIVELINK_FPS} frames per second"
	t = whole + ff / rate
	return t - t[0], float(rate), note


# ---------------------------------------------------------------- readers
def _floats(rows, cols, default=0.0):
	out = np.full((len(rows), len(cols)), default)
	for j, c in enumerate(cols):
		for i, r in enumerate(rows):
			try:
				v = float(r[c])
			except (ValueError, IndexError):
				continue
			if np.isfinite(v):       # "nan" or "inf" in a cell would be keyed on the head as it stands
				out[i, j] = v
	return out


def _to_radians(a, notes, what, assume=None):
	"""Rotation values to radians. `assume` is 'deg' or 'rad' when the format says; otherwise the range decides."""
	if a.size == 0:
		return a
	units = assume or ("deg" if np.abs(a).max() > DEGREES_ABOVE else "rad")
	if not assume:
		notes.append(f"{what}: values taken as {'degrees' if units == 'deg' else 'radians'} (the file does not say)")
	return np.radians(a) if units == "deg" else a


def read_livelink_csv(path):
	"""Live Link Face's CSV (and any CSV with ARKit names as column headings, in any order and case)."""
	with open(path, newline="", encoding="utf-8-sig") as f:
		rd = csv.reader(f)
		try:
			header = [h.strip() for h in next(rd)]
		except StopIteration:
			raise AnimError("The file is empty.") from None
		rows = [r for r in rd if r and any(c.strip() for c in r)]
	cols, ignored, rot_cols = {}, [], []
	head_idx, eye_idx, tc_col, tc_name = {}, {}, None, None
	for i, h in enumerate(header):
		name = arkit_name(h)
		if name and name not in cols.values():
			cols[i] = name
		elif canon(h) in _HEAD:
			head_idx[_HEAD[canon(h)]] = i
			rot_cols.append(h)
		elif canon(h) in _EYE:
			eye_idx[_EYE[canon(h)]] = i
			rot_cols.append(h)
		elif canon(h) == "timecode" and tc_col is None:
			tc_col, tc_name = i, h                  # read below: it says when each row happens
		elif canon(h) == "blendshapecount":
			pass                                    # Live Link Face's count of the columns that follow: nothing to key, not "ignored"
		else:
			ignored.append(h)
	if not cols:
		raise AnimError("The file has no ARKit shape columns (expected the layout Live Link Face writes: Timecode, "
		                "BlendShapeCount, EyeBlinkLeft, ...).")
	if not rows:
		raise AnimError("The file has a header but no frames.")
	idx = list(cols)
	values = np.clip(_floats(rows, idx), 0.0, 1.0)
	notes, times, fps = [], None, None
	if tc_col is not None:
		got = timecodes_to_seconds([r[tc_col] if tc_col < len(r) else "" for r in rows])
		if got is None:
			notes.append("the timecodes could not be read; one row per frame")
			ignored.insert(0, tc_name)
		else:
			times, fps, note = got
			if note:
				notes.append(note)
			if len(times) > 1 and np.any(np.diff(times) < 0):
				order = np.argsort(times, kind="stable")
				times, values = times[order], values[order]
				rows = [rows[i] for i in order]
				notes.append("rows were not in time order; sorted")
	head = eye = None
	if len(head_idx) == 3:
		head = _to_radians(_floats(rows, [head_idx[k] for k in range(3)]), notes, "head rotation")
	elif head_idx:
		notes.append("head rotation needs HeadYaw, HeadPitch and HeadRoll; not used")
	if len(eye_idx) == 6:
		eye = _to_radians(_floats(rows, [eye_idx[k] for k in range(6)]), notes, "eye rotation")
	return Track([cols[i] for i in idx], values, times, head, eye, fps, ignored, rot_cols, notes, os.fspath(path))


def read_facecap_txt(path):
	"""Face Cap's text export: a 'bs' line with the shape names and one 'k' line per frame (time in milliseconds,
	head position, head rotation in degrees, then the shape values). Whatever sits between the time and the shape
	values beyond position and rotation (eye angles) is skipped."""
	names, frames, ignored = None, [], []
	with open(path, encoding="utf-8-sig") as f:
		for line in f:
			parts = [p.strip() for p in line.strip().split(",")]
			if not parts or not parts[0]:
				continue
			tag = parts[0].lower()
			if tag == "bs":
				names = parts[1:]
			elif tag == "k":
				try:
					frames.append([float(p) for p in parts[1:]])
				except ValueError:
					continue
			elif tag not in ignored:
				ignored.append(tag)
	if not names or not frames:
		raise AnimError("This is not a Face Cap text file (no 'bs' line or no 'k' lines).")
	n = len(names)
	width = min(len(f) for f in frames)
	if width < 1 + n:
		raise AnimError("A Face Cap frame has fewer values than the 'bs' line has names.")
	arr = np.nan_to_num(np.array([f[:width] for f in frames], float), posinf=0.0, neginf=0.0)
	pose = arr[:, 1:width - n]
	vals = arr[:, width - n:]
	keep = [(j, arkit_name(nm)) for j, nm in enumerate(names)]
	use = [(j, nm) for j, nm in keep if nm]
	unknown = [names[j] for j, nm in keep if not nm]
	if not use:
		raise AnimError("The Face Cap file has no ARKit shape names.")
	t = (arr[:, 0] - arr[0, 0]) / 1000.0
	head = None
	notes = []
	if pose.shape[1] >= 6:
		head_deg = pose[:, 3:6]
		# Face Cap writes rotation about x, y, z (degrees); pitch about x, yaw about y, roll about z
		head = np.radians(np.stack([head_deg[:, 1], head_deg[:, 0], head_deg[:, 2]], 1))
		notes.append("head rotation read as degrees about x, y, z (pitch, yaw, roll); not checked against a real file")
	fps = float(1.0 / np.median(np.diff(t))) if len(t) > 1 and np.median(np.diff(t)) > 0 else None
	return Track([nm for _, nm in use], np.clip(vals[:, [j for j, _ in use]], 0.0, 1.0), t, head, None, fps,
	             ignored + unknown, [], notes, os.fspath(path))


def read_a2f_json(path):
	"""Audio2Face's blendshape JSON: facsNames, weightMat (frames x names), exportFps."""
	try:
		with open(path, encoding="utf-8-sig") as f:
			d = json.load(f)
	except (OSError, ValueError) as e:
		raise AnimError(f"Cannot read the JSON file: {e}") from None
	names = d.get("facsNames") or d.get("names") if isinstance(d, dict) else None
	mat = d.get("weightMat") or d.get("weights") if isinstance(d, dict) else None
	if not names or not mat:
		raise AnimError("This JSON file has no blendshape names and weights (expected facsNames and weightMat).")
	w = np.asarray(mat, float)
	if w.ndim != 2 or w.shape[1] != len(names):
		raise AnimError(f"weightMat is {w.shape}, but there are {len(names)} names.")
	fps = float(d.get("exportFps") or d.get("fps") or 60)
	if not 0 < fps < 10000:
		fps = 60.0
	w = np.nan_to_num(w, posinf=0.0, neginf=0.0)
	use = [(j, arkit_name(nm)) for j, nm in enumerate(names)]
	unknown = [names[j] for j, nm in use if not nm]
	use = [(j, nm) for j, nm in use if nm]
	if not use:
		raise AnimError("The JSON file has no ARKit shape names.")
	return Track([nm for _, nm in use], np.clip(w[:, [j for j, _ in use]], 0.0, 1.0), np.arange(len(w)) / fps, None, None,
	             fps, unknown, [], [], os.fspath(path))


def write_faceoff_track(track, path):
	"""Face-Off's own recording: a numpy archive (no pickled objects)."""
	meta = {"fps": track.fps, "ignored": track.ignored, "notes": track.notes, "format": 1}
	d = {"names": np.array(track.names), "values": track.values.astype(np.float32), "meta": np.array(json.dumps(meta))}
	if track.times is not None:
		d["times"] = track.times
	if track.head_rot is not None:
		d["head_rot"] = track.head_rot
	if track.eye_rot is not None:
		d["eye_rot"] = track.eye_rot
	np.savez(path, **d)


def read_faceoff_track(path):
	try:
		z = np.load(path, allow_pickle=False)
		names = [str(n) for n in z["names"]]
		values = np.nan_to_num(z["values"].astype(float), posinf=0.0, neginf=0.0)
		meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
		get = lambda k: np.nan_to_num(z[k].astype(float), posinf=0.0, neginf=0.0) if k in z.files else None   # noqa: E731
		times, head, eye = get("times"), get("head_rot"), get("eye_rot")
	except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:      # empty or cut off: not an archive
		raise AnimError(f"Cannot read the Face-Off recording: {e}") from None
	use = [(j, arkit_name(n)) for j, n in enumerate(names)]
	use = [(j, n) for j, n in use if n]
	if not use:
		raise AnimError("The recording has no ARKit shapes.")
	return Track([n for _, n in use], values[:, [j for j, _ in use]], times, head, eye, meta.get("fps"),
	             meta.get("ignored", []), [], meta.get("notes", []), os.fspath(path))


def read_any(path):
	"""The right reader for the file: .csv, .txt, .json or .npz. A file that is not what its name says (a picture
	renamed to .csv, a binary file) is refused in plain words, never with a Python error."""
	ext = os.path.splitext(path)[1].lower()
	readers = {".npz": read_faceoff_track, ".json": read_a2f_json, ".txt": read_facecap_txt, ".csv": read_livelink_csv}
	if ext in readers:
		try:
			return readers[ext](path)
		except AnimError:
			raise
		except UnicodeDecodeError:
			raise AnimError(f"{os.path.basename(path)} is not a text file, so it cannot be read as animation "
			                f"(a {ext} file must be plain text).") from None
		except (ValueError, csv.Error, IndexError, KeyError, TypeError) as e:
			raise AnimError(f"{os.path.basename(path)} cannot be read as animation: {e}") from None
	raise AnimError(f"Face-Off cannot read {ext or 'this'} files as animation (use .csv, .txt, .json or .npz).")


# ---------------------------------------------------------------- resampling and writing
def resample(track, fps):
	"""The track at a steady rate: linear between rows, from its first to its last time."""
	if track.times is None:
		t = np.arange(track.rows) / float(fps)
		return Track(track.names, track.values, t, track.head_rot, track.eye_rot, fps, track.ignored,
		             track.rot_columns, track.notes, track.source)
	n = int(np.floor(track.duration * fps + 1e-6)) + 1
	t = np.arange(n) / float(fps)
	tt = track.times - track.times[0]

	def lerp(a):
		return None if a is None else np.stack([np.interp(t, tt, a[:, j]) for j in range(a.shape[1])], 1)
	return Track(track.names, lerp(track.values), t, lerp(track.head_rot), lerp(track.eye_rot), fps, track.ignored,
	             track.rot_columns, track.notes, track.source)


def timecode_text(i, fps):
	i = int(i)
	f = int(round(fps))
	s = i // f
	return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}:{i % f:02d}.000"


def write_livelink_csv(track, path, fps=LIVELINK_FPS):
	"""Live Link Face's layout: Timecode, BlendShapeCount, the 52 shapes (capitalised), head and eye rotation.
	Shapes the track lacks are written as 0, rotation in radians. The rows are at a steady `fps`."""
	if track.rows == 0:
		raise AnimError("There is nothing to write.")
	tr = resample(track, fps)
	head = tr.head_rot if tr.head_rot is not None else np.zeros((tr.rows, 3))
	eye = tr.eye_rot if tr.eye_rot is not None else np.zeros((tr.rows, 6))
	cols = {n: j for j, n in enumerate(tr.names)}
	header = ["Timecode", "BlendShapeCount"] + [n[0].upper() + n[1:] for n in ARKIT_52] + list(HEAD_COLUMNS) + list(EYE_COLUMNS)
	with open(path, "w", newline="", encoding="utf-8") as f:
		w = csv.writer(f)
		w.writerow(header)
		for i in range(tr.rows):
			row = [timecode_text(i, fps), 61]
			row += [f"{min(max(tr.values[i, cols[n]], 0.0), 1.0):.6f}" if n in cols else "0.000000" for n in ARKIT_52]
			row += [f"{v:.6f}" for v in head[i]] + [f"{v:.6f}" for v in eye[i]]
			w.writerow(row)
	return tr.rows


# ---------------------------------------------------------------- reducing keys
def simplify_indices(t, y, tol):
	"""Indices of the samples to keep so that a straight line between kept samples stays within `tol` of every
	other sample (Ramer-Douglas-Peucker). The first and last are always kept."""
	n = len(t)
	if n <= 2 or tol <= 0:
		return np.arange(n)
	keep = np.zeros(n, bool)
	keep[0] = keep[-1] = True
	stack = [(0, n - 1)]
	while stack:
		a, b = stack.pop()
		if b - a < 2:
			continue
		seg_t = t[a + 1:b]
		line = y[a] + (y[b] - y[a]) * (seg_t - t[a]) / max(t[b] - t[a], 1e-12)
		err = np.abs(y[a + 1:b] - line)
		k = int(err.argmax())
		if err[k] > tol:
			m = a + 1 + k
			keep[m] = True
			stack.append((a, m))
			stack.append((m, b))
	return np.nonzero(keep)[0]
