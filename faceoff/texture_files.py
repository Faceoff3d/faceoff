# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Older texture files of a head (phase 3 finish, item 5).

The panel's bake never writes over an earlier texture: it makes <head>_faceoff_texture.png, then ..._2.png,
..._3.png (texture_settings.texture_file), each with its companion files. This module finds the ones that are
no longer wanted and sends them to the recycle bin. Only files whose names are Face-Off's own for this head are
ever touched, only in the texture folder itself, and never the texture the session shows, the one a UV layout
remembers, or one a picture in the open file still uses. Where the system has no recycle bin Face-Off can
reach, nothing is deleted: the files are listed instead.

No Blender needed: plain Python.
"""
import os
import re
import sys

# every file one bake writes, after the texture's own name without ".png" (bake.py, texture_clean.py, detail_maps.py)
_ENDS = r"(?:\.png|_photo\.png|_sources\.png|_coverage\.png|_report\.json|_maps\.npz|_height\.png|_normal\.png" \
        r"|_normal_dx\.png|_roughness\.png|_light_[^\/]+\.png)"
_LAYOUTS = ("spherical", "butterfly", "maxface")


def _pattern(head):
	return re.compile(r"^(" + re.escape(head) + r"_faceoff_texture(?:_(?:" + "|".join(_LAYOUTS) + r"))?(?:_\d+)?)" + _ENDS + r"$")


def stem_of(name, head):
	"""The bake a file name belongs to (<head>_faceoff_texture, ..._2, ..._butterfly_3 ...), or None when the file
	is not one Face-Off made for this head."""
	m = _pattern(head).match(name)
	return m.group(1) if m else None


def older_files(folder, head, keep=()):
	"""Face-Off's texture files for `head` in `folder` that belong to a bake whose picture is not one of `keep`
	(paths of pictures that are still wanted). Returns a sorted list of full paths."""
	if not folder or not os.path.isdir(folder):
		return []
	keep_stems = set()
	for p in keep:
		if p:
			st = stem_of(os.path.basename(p), head)
			if st and os.path.normcase(os.path.abspath(os.path.dirname(p) or ".")) == os.path.normcase(os.path.abspath(folder)):
				keep_stems.add(st)
	out = []
	for name in os.listdir(folder):
		full = os.path.join(folder, name)
		st = stem_of(name, head)
		if st and st not in keep_stems and os.path.isfile(full):
			out.append(full)
	return sorted(out)


def wanted(session, head, ob=None):
	"""Pictures that must stay: the session's texture, the ones its UV layouts remember, and every picture the open
	file's images still point at."""
	keep = [session.get("texture")]
	try:
		import bpy
		for img in bpy.data.images:
			if img.filepath:
				keep.append(bpy.path.abspath(img.filepath))
		if ob is not None:
			from . import uvlayouts as UVL
			keep.extend(UVL.textures(ob).values())
	except ImportError:
		pass
	return [k for k in keep if k]


def to_recycle_bin(paths):
	"""Send files to the recycle bin. Returns (moved, left): the paths that went and those that could not (nothing
	is ever deleted for good). Windows: the shell's own recycle bin. Elsewhere: the send2trash module when it is
	there; otherwise nothing is moved."""
	paths = [os.path.abspath(p) for p in paths]
	if not paths:
		return [], []
	if sys.platform == "win32":
		try:
			import ctypes
			from ctypes import wintypes

			class OP(ctypes.Structure):
				_fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", ctypes.c_wchar_p),
				            ("pTo", ctypes.c_wchar_p), ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL),
				            ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", ctypes.c_wchar_p)]
			moved = []
			for p in paths:          # one at a time: a failure then names its file
				op = OP(None, 3, p + "\0\0", None, 0x40 | 0x10 | 0x4 | 0x400, False, None, None)   # delete to bin, no questions, no window
				if ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op)) == 0 and not op.fAnyOperationsAborted and not os.path.exists(p):
					moved.append(p)
			return moved, [p for p in paths if p not in moved]
		except Exception:
			return [], paths
	try:
		from send2trash import send2trash
	except ImportError:
		return [], paths
	moved = []
	for p in paths:
		try:
			send2trash(p)
			moved.append(p)
		except Exception:
			pass
	return moved, [p for p in paths if p not in moved]


def remove_older(folder, head, keep=(), trash=None):
	"""Send the older texture files to the recycle bin. trash: a function like to_recycle_bin (a test's own).
	Returns {"moved": [...], "left": [...]}; `left` is what could not be sent to a recycle bin, listed for the user."""
	files = older_files(folder, head, keep)
	moved, left = (trash or to_recycle_bin)(files)
	return {"moved": moved, "left": left}


def size_text(paths):
	n = sum(os.path.getsize(p) for p in paths if os.path.exists(p))
	return f"{n / 1e6:.1f} MB" if n >= 1e5 else f"{n / 1e3:.0f} KB"
