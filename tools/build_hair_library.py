# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Build Face-Off's hair library (P7-02) from MakeHuman hair, beards and eyebrows, through MPFB.

Run with the owner's Blender, where MPFB and its MakeHuman system assets are installed (no window):
    "C:\\Program Files\\Blender Foundation\\Blender 5.0\\blender.exe" -b -P tools/build_hair_library.py -- [--only id ...] [--limit N]

What it does, per head kind (male, female; the macros of tools/build_default_heads.KINDS):
  1. makes the full MPFB human and finds the MakeHuman index of every default-head vertex by matching rest positions
     (writes faceoff/data/hair/mh_index_<kind>.json; the match must be exact), and keeps the male head's rest
     positions and triangles as faceoff/data/hair/head_male.npz (for heads that are not MakeHuman meshes)
  2. per style: lets MPFB fit the .mhclo to that human (subdiv 0), binds every hair vertex to the nearest triangle of
     the DEFAULT head (so styles hung on MakeHuman's helper geometry, which the default heads lack, work too), and
     writes bind_<kind>.npz with the triangle corners as MakeHuman indices
  3. per style, once: mesh.npz (the male fit, faces, UVs, hair_t), textures (diffuse and the greyscale strand
     picture, at most 1024 px), hair.json; then library.json

Styles: incoming/hair_sources/inventory.csv when it exists (P7-01), plus MPFB's 10 system hair styles and 12 system
eyebrows (CC0, MakeHuman). A style that fails is logged and skipped. The build log (numbers per style) goes to
tests/output/hair_build/build_log.json.
"""
import csv
import datetime
import json
import os
import shutil
import struct
import sys
import time
import traceback
import zlib
import heapq

import bpy
import numpy as np
from mathutils.kdtree import KDTree

REBIND = "--rebind" in sys.argv
if not REBIND:
	from bl_ext.blender_org.mpfb.services import HumanService, LocationService

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from faceoff import hair_fit as HF  # noqa: E402
from faceoff import hair_library as L  # noqa: E402

LIB = L.LIB_DIR
MODELS = os.path.join(ROOT, "faceoff", "models")
INVENTORY = os.path.join(ROOT, "incoming", "hair_sources", "inventory.csv")
SOURCES = os.path.join(ROOT, "incoming", "hair_sources")
LOG_DIR = os.path.join(ROOT, "tests", "output", "hair_build")
DATA = None if REBIND else LocationService.get_user_data()
MAX_PX = 1024
TODAY = datetime.date.today().isoformat()

# the macros of tools/build_default_heads.KINDS (setup_heads checks they are the same)
KINDS = {
	"male": {"gender": 1.0, "age": 0.5, "muscle": 0.5, "weight": 0.5, "proportions": 0.5, "height": 0.5,
	         "cupsize": 0.5, "firmness": 0.5, "race": {"caucasian": 0.34, "african": 0.33, "asian": 0.33}},
	"female": {"gender": 0.0, "age": 0.5, "muscle": 0.5, "weight": 0.5, "proportions": 0.5, "height": 0.5,
	           "cupsize": 0.5, "firmness": 0.5, "race": {"caucasian": 0.34, "african": 0.33, "asian": 0.33}},
}

MH_URL = "http://www.makehumancommunity.org/"
# MPFB's system styles: id -> (name, kind, gender, length, texture, form, words)
SYSTEM = {
	"afro01": ("Afro 01", "scalp", "any", "medium", "coily", "afro", ["afro", "round"]),
	"bob01": ("Bob 01", "scalp", "women", "medium", "straight", "bob", ["fringe"]),
	"bob02": ("Bob 02", "scalp", "women", "short", "straight", "bob", []),
	"braid01": ("Braid 01", "scalp", "women", "long", "straight", "braids", ["plait"]),
	"long01": ("Long 01", "scalp", "women", "long", "straight", "none", []),
	"ponytail01": ("Ponytail 01", "scalp", "women", "long", "straight", "ponytail", ["tied"]),
	"short01": ("Short 01", "scalp", "men", "short", "straight", "none", []),
	"short02": ("Short 02", "scalp", "men", "short", "straight", "none", []),
	"short03": ("Short 03", "scalp", "men", "short", "wavy", "none", []),
	"short04": ("Short 04", "scalp", "men", "short", "straight", "none", ["spiky"]),
}
for _i in range(1, 13):
	_id = f"eyebrow{_i:03d}"
	SYSTEM[_id] = (f"Eyebrows {_i:02d}", "brows", "women" if _i in (10, 11, 12) else "any", "short", "straight", "none",
	               ["brows"])

KIND_WORDS = {"scalp": "scalp", "hair": "scalp", "beard": "beard", "beards": "beard", "moustache": "moustache",
              "mustache": "moustache", "stubble": "stubble", "brows": "brows", "eyebrows": "brows", "eyebrow": "brows"}
GENDER_WORDS = {"men": "men", "man": "men", "male": "men", "women": "women", "woman": "women", "female": "women",
                "any": "any", "unisex": "any", "": "any"}

numbers = {}


def log(*a):
	print("[hair]", *a, flush=True)


# ---------------------------------------------------------------- PNG writer (no PIL in Blender)
def write_png(path, px):
	"""Write an (H, W, C) uint8 array (C = 2 grey + alpha, or 4 RGBA), top row first, as PNG; the smaller of the
	Sub and Up filters."""
	h, w, c = px.shape
	ctype = {1: 0, 2: 4, 3: 2, 4: 6}[c]
	rows = px.reshape(h, w * c).astype(np.int16)
	best = None
	for ft in (1, 2):
		if ft == 1:
			f = rows.copy()
			f[:, c:] = rows[:, c:] - rows[:, :-c]
		else:
			f = rows.copy()
			f[1:] = rows[1:] - rows[:-1]
		raw = np.concatenate([np.full((h, 1), ft, np.int16), f % 256], 1).astype(np.uint8).tobytes()
		z = zlib.compress(raw, 9)
		if best is None or len(z) < len(best):
			best = z

	def chunk(tag, data):
		return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

	with open(path, "wb") as fh:
		fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0))
		         + chunk(b"IDAT", best) + chunk(b"IEND", b""))


def read_image(path, max_px=MAX_PX):
	"""(H, W, 4) float array 0..1 (stored values, sRGB for colour pictures), top row first, at most max_px."""
	img = bpy.data.images.load(path, check_existing=False)
	try:
		img.alpha_mode = "STRAIGHT"
		w, h = img.size
		k = min(1.0, max_px / max(w, h))
		if k < 1.0:
			img.scale(max(1, round(w * k)), max(1, round(h * k)))
			w, h = img.size
		px = np.empty(w * h * 4, np.float32)
		img.pixels.foreach_get(px)
		return px.reshape(h, w, 4)[::-1].copy()
	finally:
		bpy.data.images.remove(img)


def textures(diffuse, normal, out_dir):
	"""Copy the diffuse picture (downscaled), write the strand picture (luminance, alpha kept, 70th percentile of the
	visible pixels at 0.8). Returns (default_colour, info)."""
	os.makedirs(out_dir, exist_ok=True)
	px = read_image(diffuse)
	a = px[..., 3]
	vis = a > 0.5
	if vis.sum() < 16:
		vis = a > 0.05
	if vis.sum() < 16:
		vis = np.ones_like(a, bool)
	colour = [round(float(v), 4) for v in px[..., :3][vis].mean(0)]
	clear = a < 0.5 / 255
	px[..., :3][clear] = colour        # fully clear pixels take the mean colour: no dark fringe when filtered, smaller file
	write_png(os.path.join(out_dir, "diffuse.png"), np.clip(np.round(px * 255), 0, 255).astype(np.uint8))
	lum = 0.2126 * px[..., 0] + 0.7152 * px[..., 1] + 0.0722 * px[..., 2]
	p70 = float(np.percentile(lum[vis], 70))
	lum = np.clip(lum * (0.8 / max(p70, 1e-3)), 0.0, 1.0)
	lum[clear] = 0.8
	la = np.stack([lum, a], -1)
	write_png(os.path.join(out_dir, "strand.png"), np.clip(np.round(la * 255), 0, 255).astype(np.uint8))
	info = {"size": [px.shape[1], px.shape[0]], "p70": round(p70, 4), "visible": round(float(vis.mean()), 3)}
	if normal and os.path.isfile(normal):
		pass        # normal maps are not shipped (size); the manifest says null
	return colour, info


def plain_textures(mhmat, out_dir):
	"""For a style with no picture (strands modelled as geometry): an 8 px picture in the material's diffuse colour
	(dark brown when it has none) and a flat strand picture."""
	os.makedirs(out_dir, exist_ok=True)
	colour = [0.16, 0.11, 0.08]
	if mhmat and os.path.isfile(mhmat):
		for line in open(mhmat, encoding="utf-8", errors="replace"):
			parts = line.split()
			if len(parts) == 4 and parts[0] == "diffuseColor":
				c = [float(v) for v in parts[1:]]
				if max(c) - min(c) > 0.05:      # a grey or white diffuseColor is MakeClothes' default, not a hair colour
					colour = [round(min(max(v, 0.0), 1.0), 4) for v in c]
	px = np.empty((8, 8, 4), np.uint8)
	px[..., :3] = np.round(np.array(colour) * 255)
	px[..., 3] = 255
	write_png(os.path.join(out_dir, "diffuse.png"), px)
	la = np.empty((8, 8, 2), np.uint8)
	la[..., 0], la[..., 1] = 204, 255
	write_png(os.path.join(out_dir, "strand.png"), la)
	return colour, {"size": [8, 8], "plain": True}


# ---------------------------------------------------------------- heads
def world_coords(ob):
	"""World positions of a mesh object with its shape keys mixed and its modifiers off."""
	saved = [(m, m.show_viewport) for m in ob.modifiers]
	for m, _ in saved:
		m.show_viewport = False
	dg = bpy.context.evaluated_depsgraph_get()
	dg.update()
	ev = ob.evaluated_get(dg)
	me = ev.to_mesh()
	n = len(me.vertices)
	co = np.empty(n * 3)
	me.vertices.foreach_get("co", co)
	ev.to_mesh_clear()
	for m, v in saved:
		m.show_viewport = v
	Mw = np.array(ob.matrix_world)
	return co.reshape(n, 3) @ Mw[:3, :3].T + Mw[:3, 3]


def default_head(kind):
	"""Rest positions and triangles of the default head (from faceoff/models)."""
	path = os.path.join(MODELS, f"default_head_{kind}.blend")
	with bpy.data.libraries.load(path, link=False) as (src, dst):
		dst.objects = ["FaceOff_Head"]
	ob = dst.objects[0]
	me = ob.data
	n = len(me.vertices)
	co = np.empty(n * 3)
	(me.shape_keys.reference_key.data if me.shape_keys else me.vertices).foreach_get("co", co)
	Mw = np.array(ob.matrix_world)
	X = co.reshape(n, 3) @ Mw[:3, :3].T + Mw[:3, 3]
	me.calc_loop_triangles()
	t = np.empty(len(me.loop_triangles) * 3, np.int64)
	me.loop_triangles.foreach_get("vertices", t)
	tris = t.reshape(-1, 3)
	bpy.data.objects.remove(ob)
	bpy.data.meshes.remove(me)
	return X, tris


def match_index(X, B):
	"""MakeHuman index of each default-head vertex: the full human's vertex at the same place."""
	kd = KDTree(len(B))
	for i, c in enumerate(B.tolist()):
		kd.insert(c, i)
	kd.balance()
	idx = np.empty(len(X), np.int64)
	dist = np.empty(len(X))
	for i, c in enumerate(X.tolist()):
		_, j, d = kd.find(c)
		idx[i], dist[i] = j, d
	return idx, float(dist.max())


def setup_heads():
	heads = {}
	import ast
	tree = ast.parse(open(os.path.join(HERE, "build_default_heads.py"), encoding="utf-8").read())
	for node in tree.body:
		if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "KINDS":
			theirs = {k: v["macro"] for k, v in ast.literal_eval(node.value).items()}
			if theirs != KINDS:
				raise RuntimeError("the macros differ from tools/build_default_heads.KINDS; update KINDS here")
	for kind, macro in KINDS.items():
		bm = HumanService.create_human(macro_detail_dict=macro)
		bm.name = f"Human_{kind}"
		B = world_coords(bm)
		X, tris = default_head(kind)
		mh, dmax = match_index(X, B)
		uniq = len(np.unique(mh)) == len(mh)
		log(f"{kind}: default head {len(X)} vertices matched to the full human ({len(B)}): max distance "
		    f"{dmax * 1000:.6f} mm, unique {uniq}, highest index {int(mh.max())}")
		if dmax > 1e-6 or not uniq or mh.max() >= 13380:
			raise RuntimeError(f"{kind}: the default head does not match the MPFB human exactly "
			                   f"({dmax * 1000:.4f} mm, unique {uniq}); were the heads built with other macros?")
		numbers.setdefault("heads", {})[kind] = {"vertices": len(X), "triangles": len(tris), "match_max_mm": dmax * 1000}
		os.makedirs(LIB, exist_ok=True)
		with open(os.path.join(LIB, f"mh_index_{kind}.json"), "w", encoding="utf-8", newline="\n") as f:
			json.dump(mh.tolist(), f, separators=(",", ":"))
		if kind == "male":
			np.savez_compressed(os.path.join(LIB, "head_male.npz"), co=X.astype(np.float32), tris=tris.astype(np.int32))
		heads[kind] = {"human": bm, "X": X, "tris": tris, "mh": mh, "surface": HF.Surface(X, tris)}
	L._cache["mh"].clear()
	common_bind_tris(heads)
	return heads


def common_bind_tris(heads):
	"""Hair is bound only to triangles whose three corners both default heads have, so either binding can be
	carried to the other head (and checked against both mh_index files)."""
	both = np.ones(19158, bool)
	for h in heads.values():
		has = np.zeros(19158, bool)
		has[h["mh"]] = True
		both &= has
	for kind, h in heads.items():
		keep = both[h["mh"][h["tris"]]].all(1)
		h["bind_tris"] = h["tris"][keep]
		log(f"{kind}: {int(keep.sum())} of {len(keep)} triangles have corners on both heads")


def rebind_all():
	"""--rebind: bind every built style again from its stored bindings (no MPFB needed): each binding is rebuilt on
	its own head (that is MPFB's fit there, exactly) and bound again to the triangles both heads share."""
	heads = {}
	for kind in KINDS:
		X, tris = default_head(kind)
		heads[kind] = {"X": X, "tris": tris, "mh": L.mh_index(kind)}
	common_bind_tris(heads)
	for sid in sorted(os.listdir(LIB)):
		d = os.path.join(LIB, sid)
		if not os.path.isfile(os.path.join(d, "hair.json")):
			continue
		m = json.load(open(os.path.join(d, "hair.json"), encoding="utf-8"))
		errs = []
		for kind, h in heads.items():
			vmap = np.full(19158, -1)
			vmap[h["mh"]] = np.arange(len(h["mh"]))
			old = L.load_bind({"_dir": d, "fit": m["fit"]}, kind)
			P = L.rebuild(old, h["X"], vmap)
			b = HF.bind(P, h["X"], h["bind_tris"])
			errs.append(float(np.linalg.norm(HF.rebuild(b, h["X"]) - P, axis=1).max()) * 1000)
			L.save_bind(os.path.join(d, f"bind_{kind}.npz"), h["mh"][b["tri"]], b["bary"], b["offset"], kind)
		log(f"{sid}: bound again, rebuild error {errs[0]:.6f} / {errs[1]:.6f} mm")


# ---------------------------------------------------------------- styles
def _find(path, sid):
	if not path:
		return ""
	if os.path.isabs(path) and os.path.exists(path):
		return path
	for base in (ROOT, SOURCES, os.path.join(SOURCES, sid), os.path.join(SOURCES, "files", sid)):
		p = os.path.join(base, path)
		if os.path.exists(p):
			return p
	return ""


def mhmat_textures(mhmat):
	out = {}
	if not mhmat or not os.path.isfile(mhmat):
		return out
	for line in open(mhmat, encoding="utf-8", errors="replace"):
		parts = line.strip().split(None, 1)
		if len(parts) == 2 and parts[0] in ("diffuseTexture", "normalmapTexture"):
			p = parts[1].strip()
			for cand in (os.path.join(os.path.dirname(mhmat), p), os.path.join(os.path.dirname(mhmat), os.path.basename(p))):
				if os.path.isfile(cand):
					out[parts[0]] = cand
					break
	return out


def _licence(text):
	t = (text or "").upper().replace(" ", "-")
	if t.startswith("CC0"):
		return "CC0"
	if t.startswith("CC-BY") and not any(x in t for x in ("-NC", "-ND", "-SA")):
		return "CC-BY"
	return None


def system_styles():
	out = []
	for sid, (name, kind, gender, length, texture, form, words) in SYSTEM.items():
		folder = os.path.join(DATA, "eyebrows" if kind == "brows" else "hair", sid)
		mhclo = os.path.join(folder, sid + ".mhclo")
		mhmat = os.path.join(folder, sid + ".mhmat")
		tex = mhmat_textures(mhmat)
		out.append({"id": sid, "name": name, "kind": kind, "gender": gender, "length": length, "texture": texture,
		            "form": form, "words": words, "mhclo": mhclo, "mhmat": mhmat,
		            "diffuse": tex.get("diffuseTexture", ""), "normal": tex.get("normalmapTexture", ""),
		            "author": "MakeHuman", "licence": "CC0", "url": MH_URL,
		            "original_file": f"mpfb/data/{'eyebrows' if kind == 'brows' else 'hair'}/{sid}/{sid}.mhclo",
		            "retrieved": TODAY})
	return out


def _hand_tags():
	"""tools/hair_tags.json: what was checked by eye (the inventory reads it too)."""
	path = os.path.join(ROOT, "tools", "hair_tags.json")
	if not os.path.isfile(path):
		return {}
	with open(path, encoding="utf-8") as f:
		return json.load(f)


def inventory_styles():
	if not os.path.isfile(INVENTORY):
		return []
	out = []
	with open(INVENTORY, encoding="utf-8-sig", newline="") as f:
		for row in csv.DictReader(f):
			sid = (row.get("id") or "").strip()
			if not sid:
				continue
			kind = KIND_WORDS.get((row.get("kind") or "").strip().lower())
			lic = _licence(row.get("licence"))
			if kind is None or lic is None:
				log(f"{sid}: skipped (kind {row.get('kind')!r}, licence {row.get('licence')!r})")
				numbers.setdefault("skipped", {})[sid] = f"kind {row.get('kind')!r}, licence {row.get('licence')!r}"
				continue
			mhclo = _find(row.get("mhclo", "").strip(), sid)
			mhmat = _find(row.get("mhmat", "").strip(), sid)
			tex = mhmat_textures(mhmat)
			diffuse = _find(row.get("diffuse", "").strip(), sid) or tex.get("diffuseTexture", "")
			normal = _find(row.get("normal", "").strip(), sid) or tex.get("normalmapTexture", "")

			def tag(key, allowed, default):
				v = (row.get(key) or "").strip().lower()
				return v if v in allowed else default

			out.append({"id": sid, "name": (row.get("name") or sid).strip(), "kind": kind,
			            "gender": GENDER_WORDS.get((row.get("gender") or "").strip().lower(), "any"),
			            "length": tag("length", L.LENGTHS, "short" if kind != "scalp" else "medium"),
			            "texture": tag("texture", L.TEXTURES, "straight"), "form": tag("form", L.FORMS, "none"),
			            "words": [w for w in (row.get("words") or row.get("tags") or "").replace(";", " ").split() if w],
			            "mhclo": mhclo, "mhmat": mhmat, "diffuse": diffuse, "normal": normal,
			            "author": (row.get("author") or "").strip(), "licence": lic, "url": (row.get("url") or row.get("source_url") or "").strip(),
			            "original_file": os.path.basename(mhclo) if mhclo else (row.get("mhclo") or ""),
			            "retrieved": (row.get("retrieved") or TODAY).strip()})
	return out


def fit_mpfb(style, human):
	"""MPFB's fit of the style on a human: (world positions, the object)."""
	t = "Eyebrows" if style["kind"] == "brows" else "Hair"
	ob = HumanService.add_mhclo_asset(style["mhclo"], human, asset_type=t, subdiv_levels=0, set_up_rigging=False)
	return world_coords(ob), ob


def drop(ob):
	me = ob.data
	mats = [s.material for s in ob.material_slots if s.material]
	bpy.data.objects.remove(ob, do_unlink=True)
	if me and me.users == 0:
		bpy.data.meshes.remove(me)
	for m in mats:
		if m.users == 0:
			bpy.data.materials.remove(m)
	for img in list(bpy.data.images):
		if img.users == 0:
			bpy.data.images.remove(img)


def components(n, edges):
	lab = np.arange(n)
	if not len(edges):
		return lab
	u, v = edges[:, 0], edges[:, 1]
	while True:
		m = np.minimum(lab[u], lab[v])
		new = lab.copy()
		np.minimum.at(new, u, m)
		np.minimum.at(new, v, m)
		new = new[new]
		if (new == lab).all():
			return lab
		lab = new


def hair_t(P, height, edges):
	"""0 at the root .. 1 at the tip: per connected piece, the distance along the mesh from the vertices nearest the
	scalp, divided by the piece's largest such distance."""
	n = len(P)
	lab = components(n, edges)
	adj = [[] for _ in range(n)]
	if len(edges):
		w = np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1)
		for (a, b), d in zip(edges.tolist(), w.tolist()):
			adj[a].append((b, d))
			adj[b].append((a, d))
	t = np.zeros(n)
	for c in np.unique(lab):
		idx = np.nonzero(lab == c)[0]
		h = height[idx]
		lo, hi = float(h.min()), float(h.max())
		roots = idx[h <= lo + max(0.002, 0.15 * (hi - lo))]
		dist = {int(r): 0.0 for r in roots}
		heap = [(0.0, int(r)) for r in roots]
		heapq.heapify(heap)
		while heap:
			d, a = heapq.heappop(heap)
			if d > dist.get(a, 1e9):
				continue
			for b, w_ in adj[a]:
				nd = d + w_
				if nd < dist.get(b, 1e9):
					dist[b] = nd
					heapq.heappush(heap, (nd, b))
		g = np.array([dist.get(int(i), 0.0) for i in idx])
		top = g.max()
		if top > 0.003:
			t[idx] = g / top
	return t


def build_style(style, heads, out_root):
	sid = style["id"]
	t0 = time.time()
	if not style["mhclo"] or not os.path.isfile(style["mhclo"]):
		raise RuntimeError(f"mhclo not found: {style['mhclo']!r}")
	if style["diffuse"] and not os.path.isfile(style["diffuse"]):
		raise RuntimeError(f"diffuse picture not found: {style['diffuse']!r}")
	out = os.path.join(out_root, sid)
	tmp = out + ".building"
	shutil.rmtree(tmp, ignore_errors=True)
	os.makedirs(tmp)
	rec = {"heads": {}}
	mesh = None
	for kind, h in heads.items():
		P, ob = fit_mpfb(style, h["human"])
		try:
			if mesh is None:
				me = ob.data
				lt = np.empty(len(me.polygons), np.int32)
				me.polygons.foreach_get("loop_total", lt)
				loops = np.empty(len(me.loops), np.int32)
				me.loops.foreach_get("vertex_index", loops)
				uv = np.zeros((len(me.loops), 2), np.float32)
				if me.uv_layers:
					f = np.empty(len(me.loops) * 2, np.float32)
					me.uv_layers[0].data.foreach_get("uv", f)
					uv = f.reshape(-1, 2)
				ed = np.empty(len(me.edges) * 2, np.int64)
				me.edges.foreach_get("vertices", ed)
				mesh = {"loop_total": lt, "loops": loops, "uv": uv, "edges": ed.reshape(-1, 2),
				        "triangles": int((lt - 2).sum())}
		finally:
			drop(ob)
		b = HF.bind(P, h["X"], h["bind_tris"])
		R = HF.rebuild(b, h["X"])
		err = float(np.linalg.norm(R - P, axis=1).max()) * 1000
		sd = h["surface"].query(P)[0]
		C, moved = HF.clearance(R, h["X"], h["tris"], 1.5, surface=h["surface"])
		sd2 = h["surface"].query(C)
		after_bad = int(((sd2[0] < 0.001) & ~sd2[3]).sum())
		L.save_bind(os.path.join(tmp, f"bind_{kind}.npz"), h["mh"][b["tri"]], b["bary"], b["offset"], kind)
		rec["heads"][kind] = {"rebuild_max_mm": round(err, 6), "inside_mpfb": int((sd < 0).sum()),
		                      "closer_than_1_5mm": int((sd < 0.0015).sum()), "clearance_moved": moved,
		                      "under_1mm_after": after_bad, "deepest_mm": round(float(sd.min()) * 1000, 2)}
		if kind == "male":
			height = np.linalg.norm(P - HF.rebuild({"tri": b["tri"], "bary": b["bary"],
			                                         "offset": np.zeros_like(b["offset"])}, h["X"]), axis=1)
			mesh["co"] = P
			mesh["hair_t"] = hair_t(P, height, mesh["edges"])
	L.save_mesh(os.path.join(tmp, "mesh.npz"), mesh["co"], mesh["loop_total"], mesh["loops"], mesh["uv"], mesh["hair_t"])
	if style["diffuse"]:
		colour, tinfo = textures(style["diffuse"], style["normal"], os.path.join(tmp, "textures"))
	else:
		colour, tinfo = plain_textures(style["mhmat"], os.path.join(tmp, "textures"))
	kind = style["kind"]
	fix = _hand_tags().get(sid, {})          # search words and unisex tags checked by eye
	manifest = {
		"format": L.FORMAT, "id": sid, "name": style["name"], "kind": kind,
		"tags": {"gender": fix.get("gender", style["gender"]), "length": style["length"], "texture": style["texture"],
		         "form": style["form"], "words": style["words"] + [w for w in fix.get("words", []) if w not in style["words"]]},
		"source": {"url": style["url"], "author": style["author"], "licence": style["licence"],
		           "licence_url": L.LICENCE_URLS[style["licence"]], "original_file": style["original_file"],
		           "retrieved": style["retrieved"]},
		"geometry": {"type": "mesh", "vertices": int(len(mesh["co"])), "triangles": mesh["triangles"]},
		"material": {"diffuse": "textures/diffuse.png", "strand": "textures/strand.png", "normal": None,
		             "alpha_mode": "clip", "alpha_cutoff": 0.5, "default_colour": colour},
		"fit": {"bind": {"male": "bind_male.npz", "female": "bind_female.npz"}, "clearance_mm": 1.5},
		"layer": L.LAYERS[kind], "follows_expressions": kind != "scalp",
	}
	with open(os.path.join(tmp, "hair.json"), "w", encoding="utf-8", newline="\n") as f:
		json.dump(manifest, f, indent=1)
	thumb = os.path.join(out, "thumb.png")
	if os.path.isfile(thumb):
		shutil.copy2(thumb, os.path.join(tmp, "thumb.png"))
	problems = L.validate(manifest, tmp)
	if problems:
		raise RuntimeError("the new entry does not validate: " + "; ".join(problems))
	shutil.rmtree(out, ignore_errors=True)
	os.replace(tmp, out)
	rec.update({"vertices": int(len(mesh["co"])), "triangles": mesh["triangles"], "textures": tinfo,
	            "default_colour": colour, "seconds": round(time.time() - t0, 1),
	            "hair_t_mean": round(float(mesh["hair_t"].mean()), 3)})
	hm, hf = rec["heads"]["male"], rec["heads"]["female"]
	log(f"{sid}: {rec['vertices']} vertices, {rec['triangles']} triangles; rebuild error male {hm['rebuild_max_mm']:.5f} mm, "
	    f"female {hf['rebuild_max_mm']:.5f} mm; inside the head as MPFB fits it {hm['inside_mpfb']} / {hf['inside_mpfb']}, "
	    f"clearance moved {hm['clearance_moved']} / {hf['clearance_moved']}, under 1 mm after {hm['under_1mm_after']} / "
	    f"{hf['under_1mm_after']}; {rec['seconds']} s")
	return rec


def main():
	if REBIND:
		return rebind_all()
	argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
	only, limit = [], None
	i = 0
	while i < len(argv):
		if argv[i] == "--only":
			i += 1
			while i < len(argv) and not argv[i].startswith("--"):
				only.append(argv[i])
				i += 1
			continue
		if argv[i] == "--limit":
			limit = int(argv[i + 1])
			i += 2
			continue
		i += 1
	for o in list(bpy.data.objects):
		bpy.data.objects.remove(o, do_unlink=True)
	t0 = time.time()
	heads = setup_heads()
	styles = {s["id"]: s for s in system_styles()}
	inv = inventory_styles()
	for s in inv:
		if s["id"] in styles:
			log(f"{s['id']}: the inventory row replaces the built-in one")
		styles[s["id"]] = s
	hand = _hand_tags()
	todo = [s for s in styles.values() if (not only or s["id"] in only) and not hand.get(s["id"], {}).get("drop")]
	if limit:
		todo = todo[:limit]
	log(f"{len(todo)} styles to build ({len(inv)} from the inventory)")
	numbers["styles"], numbers["failed"] = {}, {}
	for s in todo:
		try:
			numbers["styles"][s["id"]] = build_style(s, heads, LIB)
		except Exception as e:      # noqa: BLE001 - one style failing must not stop the others
			numbers["failed"][s["id"]] = f"{type(e).__name__}: {e}"
			log(f"{s['id']}: FAILED: {e}")
			traceback.print_exc()
			shutil.rmtree(os.path.join(LIB, s["id"] + ".building"), ignore_errors=True)
	ids = sorted(d for d in os.listdir(LIB) if os.path.isfile(os.path.join(LIB, d, "hair.json")))
	try:
		mpfb = ".".join(str(v) for v in __import__("addon_utils").module_bl_info(
			sys.modules["bl_ext.blender_org.mpfb"]).get("version", ()))
	except Exception:      # noqa: BLE001
		mpfb = ""
	if not mpfb:
		try:
			import tomllib
			with open(os.path.join(os.path.dirname(sys.modules["bl_ext.blender_org.mpfb"].__file__),
			                       "blender_manifest.toml"), "rb") as f:
				mpfb = tomllib.load(f).get("version", "")
		except Exception:      # noqa: BLE001
			mpfb = ""
	with open(os.path.join(LIB, "library.json"), "w", encoding="utf-8", newline="\n") as f:
		json.dump({"format": L.FORMAT, "mpfb_version": mpfb, "built": TODAY, "ids": ids}, f, indent=1)
	os.makedirs(LOG_DIR, exist_ok=True)
	numbers["seconds"] = round(time.time() - t0, 1)
	with open(os.path.join(LOG_DIR, "build_log.json"), "w", encoding="utf-8") as f:
		json.dump(numbers, f, indent=1)
	log(f"done: {len(numbers['styles'])} built, {len(numbers['failed'])} failed, library holds {len(ids)}; "
	    f"{numbers['seconds']} s")


main()
