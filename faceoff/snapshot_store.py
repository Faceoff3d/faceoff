# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off snapshots, the part that needs no Blender (P6-03): where snapshots are kept and how they are read.

A snapshot is one named copy of a session (pins, cameras, shape, settings, texture name). Each is its own file,
`<session folder>/snapshots/<id>.json`, and is never overwritten: saving always makes a new one. snapshots.py
(Blender) also keeps a copy of each in the .blend as a text block, so the file can travel without the folder.
Snapshots are NOT stored in session.json, so the session format version is unchanged; a snapshot carries the
session format version it was made with and is brought forward on restore like any older session.

    new_id(folder)                      an id that sorts by time and is not used yet
    snapshot_text(meta, session)        the text of a snapshot file (many short lines)
    write(folder, snap)                 write a new snapshot file; refuses to replace one
    read(path_or_text)                  a snapshot dictionary
    listing(folder)                     [meta, ...] oldest first, read from the files
    rename(folder, id, name), delete(folder, id)
    digest(session)                     a short fingerprint of what a snapshot would keep (to skip identical ones)
    default_name(session, now)          "14:05 stiffness 0.5, 12 pins"
    summary(session)                    the small numbers shown in the list
    AUTO_KEEP, WARN_ABOVE               ten automatic snapshots are kept; a warning above fifty snapshots
"""
import copy
import hashlib
import json
import os
import time

try:
	from . import session_format as F_
except ImportError:          # run from the command line with faceoff/ on the path
	import session_format as F_

FORMAT = 1
KIND = "faceoff-snapshot"
FOLDER = "snapshots"
AUTO_KEEP = 10
WARN_ABOVE = 50
# what a snapshot takes from a session and puts back on restore (the rest of a session belongs to the file)
# P2-05b: "start" (the starting-shape sliders): the saved offsets sit on the starting shape they were fitted from
RESTORED = ("views", "U", "settings", "report", "texture", "needs_refit", "bind", "start")


class SnapshotError(ValueError):
	"""A snapshot that cannot be found, read or restored, with the reason in plain words."""


def folder_for(session):
	out = session.get("out_dir") or ""
	return os.path.join(out, FOLDER) if out else ""


def new_id(folder=""):
	t = time.time()
	base = time.strftime("%Y%m%d-%H%M%S", time.localtime(t)) + f"-{int((t % 1) * 1000):03d}"
	i, sid = 1, base
	while folder and os.path.exists(os.path.join(folder, sid + ".json")):
		i += 1
		sid = f"{base}-{i}"
	return sid


def summary(session):
	views = session.get("views") or []
	fitted = [v for v in views if v.get("cam") and v.get("rms_px") is not None]
	pins = sum(len(v.get("pins") or []) for v in views)
	hand = sum(1 for v in views for p in v.get("pins") or [] if p.get("kind") == "manual")
	return {"photos": len(views), "photos_fitted": len(fitted), "pins": pins, "manual_pins": hand,
	        "miss_px_worst": max([v["rms_px"] for v in fitted], default=None),
	        "fitted": session.get("U") is not None}


def default_name(session, now=None):
	st = session.get("settings") or {}
	s = summary(session)
	return (f"{time.strftime('%H:%M', time.localtime(now or time.time()))} stiffness {st.get('rigidity', 1.0):g}, "
	        f"{s['pins']} pins")


def digest(session):
	"""A fingerprint of what a snapshot keeps. Two sessions with the same digest would give the same snapshot."""
	keep = {k: session.get(k) for k in RESTORED if k != "report"}
	return hashlib.sha1(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


def snapshot_text(meta, session):
	"""The text of a snapshot: its few facts, then the session (F.dumps keeps the lines short, which Blender needs)."""
	head = json.dumps(meta)[:-1]
	return head + ',\n"session": ' + F_.dumps(session) + "\n}"


def make(session, name=None, auto=False, folder=""):
	"""(meta, text) for a snapshot of this session. Not written anywhere yet."""
	sess = copy.deepcopy({k: v for k, v in session.items() if k != "file"})
	now = time.time()
	meta = {"kind": KIND, "format": FORMAT, "id": new_id(folder), "name": name or default_name(session, now),
	        "created": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)), "auto": bool(auto),
	        "session_version": session.get("version"), "digest": digest(session), "summary": summary(session),
	        "head_id": session.get("id")}
	return meta, snapshot_text(meta, sess), sess


def of_head(meta, session):
	"""Whether a snapshot belongs to this session's head. A file may hold several heads, and they share one folder
	and one .blend: every head used to list the snapshots of all of them (Restore then refused the others as "a
	different head set-up"). A snapshot made before snapshots carried the head's id belongs to every head, as it
	always did."""
	return meta.get("head_id") in (None, "", (session or {}).get("id"))


def write(folder, meta, text):
	"""Write a new snapshot file. Never replaces one."""
	os.makedirs(folder, exist_ok=True)
	path = os.path.join(folder, meta["id"] + ".json")
	if os.path.exists(path):
		raise SnapshotError(f"a snapshot with the id {meta['id']} already exists; nothing was overwritten")
	with open(path, "w", encoding="utf-8") as f:
		f.write(text)
	return path


def read(source):
	"""A snapshot dictionary from a file path or from its text."""
	try:
		if os.path.exists(source):
			with open(source, encoding="utf-8") as f:
				text = f.read()
		else:
			text = source
		snap = json.loads(text)
	except (OSError, ValueError) as e:
		raise SnapshotError(f"this snapshot cannot be read: {e}") from None
	if not isinstance(snap, dict) or snap.get("kind") != KIND or not isinstance(snap.get("session"), dict):
		raise SnapshotError("this is not a Face-Off snapshot")
	if snap.get("format", 1) > FORMAT:
		raise SnapshotError("this snapshot was made by a newer Face-Off; update Face-Off to use it")
	return snap


def meta_from_first_line(line):
	"""The facts of a snapshot from the first line of its text (snapshot_text puts them there), without
	parsing the session that follows. None if the line is not one."""
	try:
		m = json.loads(line.rstrip().rstrip(",") + "}")
	except ValueError:
		return None
	return m if isinstance(m, dict) and m.get("kind") == KIND else None


def read_meta(path):
	"""A snapshot file's facts, reading only its first line (the files are large)."""
	try:
		with open(path, encoding="utf-8") as f:
			return meta_from_first_line(f.readline())
	except OSError:
		return None


def meta_of(snap, where=""):
	m = {k: v for k, v in snap.items() if k != "session"}
	m["where"] = where
	return m


def listing(folder):
	"""The snapshots in a folder, oldest first (the ids start with the time). Unreadable files are skipped."""
	out = []
	if folder and os.path.isdir(folder):
		for fn in sorted(os.listdir(folder)):
			if fn.endswith(".json"):
				m = read_meta(os.path.join(folder, fn))
				if m:
					m["where"] = "file"
					out.append(m)
	return out


def rewrite_meta(folder, sid, **changes):
	"""Change a snapshot's name in its file (the only thing that may change). The file is rewritten in place:
	its session part is untouched, byte for byte."""
	path = os.path.join(folder, sid + ".json")
	snap = read(path)
	text = open(path, encoding="utf-8").read()
	meta = {k: v for k, v in snap.items() if k != "session"}
	meta.update(changes)
	tail = text[text.index(',\n"session": '):]
	with open(path, "w", encoding="utf-8") as f:
		f.write(json.dumps(meta)[:-1] + tail)


def rename(folder, sid, name):
	rewrite_meta(folder, sid, name=name)


def delete(folder, sid):
	path = os.path.join(folder, sid + ".json")
	if os.path.exists(path):
		os.remove(path)


def auto_to_prune(metas, keep=AUTO_KEEP):
	"""Ids of the oldest automatic snapshots beyond the `keep` newest."""
	autos = [m["id"] for m in metas if m.get("auto")]
	return autos[:-keep] if len(autos) > keep else []
