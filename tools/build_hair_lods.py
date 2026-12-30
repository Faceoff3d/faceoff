# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Make the game-ready levels of every hair style in the library (P7-06). System Python with numpy and Pillow; no Blender.

    python -I tools/build_hair_lods.py [--only id ...] [--force]

For each style folder in faceoff/data/hair it writes
    lods.npz                  the piece ranking (face_rank) and, per preset, the LOD2 shell with its bindings
    textures/ps2/*.png        the diffuse and strand pictures at 512 px (when the style's are larger)
    hair.json "lods"          {"ps2": {"tris": [LOD0, LOD1, LOD2], "texture_px": 512, "silhouette": 0.97}, ...}
and, once, faceoff/data/hair/shell.png (the flat picture every shell uses). See faceoff/hair_lod.py for how.
A style whose lods.npz is newer than its mesh is skipped unless --force.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from faceoff import hair_library as L          # noqa: E402
from faceoff import hair_lod as H              # noqa: E402

LIB = L.LIB_DIR


def load_head():
	with np.load(os.path.join(LIB, "head_male.npz")) as z:
		co, tris = z["co"].astype(float), z["tris"].astype(np.int64)
	vmaps = {}
	for k in L.HEAD_KINDS:
		mh = np.array(L.mh_index(k))
		v = np.full(19158, -1, np.int64)
		v[mh] = np.arange(len(mh))
		vmaps[k] = v
	return co, tris, vmaps


def write_shell_picture():
	from PIL import Image
	path = os.path.join(LIB, H.SHELL_FILE)
	if not os.path.exists(path):
		Image.new("LA", (8, 8), (255, 255)).save(path)


def shrink(src, dst, px):
	"""Lanczos reduction of an RGBA picture to at most px, premultiplied so edges do not go dark. True when written."""
	from PIL import Image
	im = Image.open(src)
	if max(im.size) <= px:
		return False
	k = px / max(im.size)
	size = (max(1, round(im.width * k)), max(1, round(im.height * k)))
	rgba = im.convert("RGBA").convert("RGBa").resize(size, Image.LANCZOS).convert("RGBA")
	os.makedirs(os.path.dirname(dst), exist_ok=True)
	rgba.save(dst, optimize=True)
	return True


def build_style(sid, head, force=False):
	d = os.path.join(LIB, sid)
	mp = os.path.join(d, "hair.json")
	man = json.load(open(mp, encoding="utf-8"))
	out_npz = os.path.join(d, "lods.npz")
	if not force and os.path.exists(out_npz) and os.path.getmtime(out_npz) > os.path.getmtime(os.path.join(d, "mesh.npz")) \
			and "lods" in man:
		return man["lods"], True
	entry = dict(man, _dir=d)
	mesh = L.load_mesh(entry)
	binds = {k: L.load_bind(entry, k) for k in L.HEAD_KINDS}
	src_tris = int(H.tris_of(mesh["loop_total"]).sum())
	rank, n_pieces = H.rank_pieces(mesh["co"], mesh["loop_total"], mesh["loops"])
	rank = H.under_first(rank, int(man["geometry"].get("under_faces", 0)))       # grown styles: the under-layer first
	arrays = {"face_rank": rank}
	hco, htris, vmaps = head
	info = {}
	for preset in H.PRESETS:
		tris = []
		cov = None
		for level in (0, 1):
			cap = H.budget(preset, level, man["kind"], src_tris)
			if cap is None or cap >= src_tris:
				tris.append(src_tris if level == 0 else None)
				if level == 0:
					cov = 1.0
				continue
			k = H.keep_count(rank, mesh["loop_total"], cap)
			keep = rank < k
			t = int(H.tris_of(mesh["loop_total"])[keep].sum())
			tris.append(t)
			if level == 0:
				cov = H.silhouette_cover(mesh["co"], mesh["loop_total"], mesh["loops"], keep)
		if tris[1] is None:                # High: LOD1 = LOD0 smaller than the budget; make it by the same rule
			cap = H.budget(preset, 1, man["kind"], src_tris)
			k = H.keep_count(rank, mesh["loop_total"], cap)
			tris[1] = int(H.tris_of(mesh["loop_total"])[rank < k].sum())
		shell_tris = None
		if man["kind"] not in H.NO_SHELL:
			cap = H.budget(preset, 2, man["kind"], src_tris)
			sh = H.make_shell(mesh["co"], H.shell_centre(man["kind"], mesh["co"], hco), cap)
			if sh is not None:
				nb = H.bind_shell(sh, mesh["co"], binds, hco, htris, vmaps)
				for kk, v in sh.items():
					arrays[f"{preset}_{kk}"] = v
				for kind, b in nb.items():
					arrays[f"{preset}_{kind}_tri"] = b["tri"].astype(np.int32)
					arrays[f"{preset}_{kind}_bary"] = b["bary"].astype(np.float32)
					arrays[f"{preset}_{kind}_offset"] = b["offset"].astype(np.float32)
				shell_tris = int(H.tris_of(sh["loop_total"]).sum())
		tris.append(shell_tris)
		px = H.TEXTURE_PX[preset]
		src_px = man.get("texture_px")
		info[preset] = {"tris": tris, "texture_px": px, "silhouette": round(cov, 4)}
		del src_px
	# the 512 px pictures of the PS2 preset
	big = 0
	for key in ("diffuse", "strand"):
		rel = man["material"].get(key)
		if rel and shrink(os.path.join(d, rel), os.path.join(d, "textures", "ps2", os.path.basename(rel)), 512):
			big += 1
	if not big:
		info["ps2"]["texture_px"] = min(512, _px(os.path.join(d, man["material"]["strand"])))
	for preset in ("game", "high"):
		info[preset]["texture_px"] = min(info[preset]["texture_px"], _px(os.path.join(d, man["material"]["strand"])))
	np.savez_compressed(out_npz, **arrays)
	man["lods"] = info
	with open(mp, "w", encoding="utf-8", newline="\n") as f:
		json.dump(man, f, indent=1)
		f.write("\n")
	return info, False


def _px(path):
	from PIL import Image
	with Image.open(path) as im:
		return max(im.size)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--only", nargs="*")
	ap.add_argument("--force", action="store_true")
	a = ap.parse_args()
	write_shell_picture()
	head = load_head()
	ids = sorted(n for n in os.listdir(LIB) if os.path.isfile(os.path.join(LIB, n, "hair.json")))
	if a.only:
		ids = [i for i in ids if i in a.only]
	t0 = time.time()
	for i, sid in enumerate(ids, 1):
		t = time.time()
		info, skipped = build_style(sid, head, a.force)
		p = info["ps2"]
		print(f"[{i}/{len(ids)}] {sid}: ps2 {p['tris']} sil {p['silhouette']} {'(skipped)' if skipped else f'{time.time() - t:.1f}s'}",
		      flush=True)
	print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
	main()
