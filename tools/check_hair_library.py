# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Check Face-Off's hair library (P7-02). Plain Python with numpy, no Blender:

    python -I tools/check_hair_library.py              the shipped library (faceoff/data/hair)
    python -I tools/check_hair_library.py <folder>     another library folder (or a user folder)
    python -I tools/check_hair_library.py --no-thumbs  do not ask for thumbnails

Checks every entry: the manifest is valid (licence CC0 or CC-BY, alpha_mode clip, ...), every file it names is there,
mesh.npz agrees with itself and with the manifest, each binding has one row per vertex, every triangle corner of a
binding is a MakeHuman index that both default heads have (mh_index_male/female.json), pictures are at most 1024 px,
and library.json lists exactly the entries present. Prints the problems; the exit code is 1 when there are any.
"""
import json
import os
import struct
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "faceoff"))
import hair_library as L  # noqa: E402

MAX_PX = 1024


def png_size(path):
	with open(path, "rb") as f:
		head = f.read(24)
	if head[:8] != b"\x89PNG\r\n\x1a\n":
		return None
	return struct.unpack(">II", head[16:24])


def check(lib_dir=None, thumbs=True, heads_dir=None):
	"""Problems with the library in lib_dir (plain words, "<id>: ..."), empty when it is fine."""
	lib_dir = lib_dir or L.LIB_DIR
	heads_dir = heads_dir or (lib_dir if os.path.isfile(os.path.join(lib_dir, "mh_index_male.json")) else L.LIB_DIR)
	out = []
	have = {}
	for k in L.HEAD_KINDS:
		p = os.path.join(heads_dir, f"mh_index_{k}.json")
		if not os.path.isfile(p):
			out.append(f"mh_index_{k}.json is missing")
			continue
		mh = np.array(json.load(open(p, encoding="utf-8")))
		if len(np.unique(mh)) != len(mh) or mh.min() < 0 or mh.max() >= 13380:
			out.append(f"mh_index_{k}.json is not a list of distinct MakeHuman body indices")
		have[k] = np.zeros(19158, bool)
		have[k][mh] = True
	ids = sorted(d for d in os.listdir(lib_dir) if os.path.isfile(os.path.join(lib_dir, d, "hair.json")))
	for sid in ids:
		d = os.path.join(lib_dir, sid)
		try:
			m = json.load(open(os.path.join(d, "hair.json"), encoding="utf-8"))
		except (OSError, ValueError) as e:
			out.append(f"{sid}: hair.json cannot be read: {e}")
			continue
		probs = L.validate(m, d)
		if m.get("id") != sid:
			probs.append(f"the folder is {sid} but the id is {m.get('id')}")
		if probs:
			out += [f"{sid}: {p}" for p in probs]
			continue
		mat = m["material"]
		for f in [mat["diffuse"], mat["strand"]] + ([mat["normal"]] if mat.get("normal") else []):
			size = png_size(os.path.join(d, f))
			if size is None:
				out.append(f"{sid}: {f} is not a PNG")
			elif max(size) > MAX_PX:
				out.append(f"{sid}: {f} is {size[0]} x {size[1]} px, more than {MAX_PX}")
		if thumbs:
			t = os.path.join(d, "thumb.png")
			if not os.path.isfile(t):
				out.append(f"{sid}: thumb.png is missing")
			elif png_size(t) != (256, 256):
				out.append(f"{sid}: thumb.png is not 256 x 256")
		for k in L.HEAD_KINDS:
			if k not in have:
				continue
			b = L.load_bind({"_dir": d, "fit": m["fit"]}, k)
			tri = b["tri"]
			if tri.min() < 0 or tri.max() >= 19158 or not have[k][tri].all():
				out.append(f"{sid}: bind_{k} uses MakeHuman vertices the {k} default head does not have")
			other = [o for o in L.HEAD_KINDS if o != k and o in have]
			for o in other:
				if (tri.min() >= 0 and tri.max() < 19158) and not have[o][tri].all():
					out.append(f"{sid}: bind_{k} uses MakeHuman vertices the {o} default head does not have "
					           f"({int((~have[o][tri]).any(1).sum())} vertices)")
			if np.abs(b["bary"].sum(1) - 1).max() > 1e-3:
				out.append(f"{sid}: bind_{k} weights do not add up to 1")
	lj = os.path.join(lib_dir, "library.json")
	if os.path.isfile(lj):
		info = json.load(open(lj, encoding="utf-8"))
		if info.get("format") != L.FORMAT:
			out.append(f"library.json: format must be {L.FORMAT}")
		if sorted(info.get("ids", [])) != ids:
			missing = sorted(set(info.get("ids", [])) - set(ids))
			extra = sorted(set(ids) - set(info.get("ids", [])))
			out.append(f"library.json does not list the entries present (listed but missing {missing[:5]}, "
			           f"present but not listed {extra[:5]})")
	elif os.path.abspath(lib_dir) == os.path.abspath(L.LIB_DIR):
		out.append("library.json is missing")
	return out, ids


def main():
	args = [a for a in sys.argv[1:] if not a.startswith("--")]
	problems, ids = check(args[0] if args else None, thumbs="--no-thumbs" not in sys.argv)
	for p in problems:
		print(p)
	size = 0
	lib = args[0] if args else L.LIB_DIR
	for base, _, files in os.walk(lib):
		size += sum(os.path.getsize(os.path.join(base, f)) for f in files)
	print(f"{len(ids)} entries, {size / 1e6:.1f} MB, {len(problems)} problems")
	return 1 if problems else 0


if __name__ == "__main__":
	sys.exit(main())
