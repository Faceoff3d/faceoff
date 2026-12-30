# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The hair library (P7-02): styles, beards, moustaches, stubble and eyebrows that Face-Off can put on a head.

Plain Python and numpy, no bpy: the picker, the validator (tools/check_hair_library.py) and the tests all read it.

Layout (faceoff/data/hair/, and the same layout in the user folder <Blender config>/faceoff/hair_user/):
    library.json                        {"format": 1, "mpfb_version": ..., "built": date, "ids": [...]}
    mh_index_male.json, mh_index_female.json
                                        entry i = MakeHuman hm08 index of default-head vertex i
    <id>/hair.json                      the manifest (see validate)
    <id>/mesh.npz                       co (N,3 float32, as fitted on the male default head at rest), loop_total (F),
                                        loops (L), uv (L,2), hair_t (N: 0 at the root .. 1 at the tip)
    <id>/bind_male.npz, bind_female.npz tri (N,3 MakeHuman indices), bary (N,3), offset (N,3), head, format
    <id>/thumb.png                      256 x 256
    <id>/textures/diffuse.png, strand.png (and normal.png)

A binding puts each hair vertex on one head triangle (a, b, c): foot = bary . (a, b, c); the offset is measured in
the triangle's frame (normal n, tangent t = b - a, bitangent n x t) and divided by the triangle's mean edge length,
so it grows and shrinks with the head. faceoff/hair_fit.py rebuilds positions from it on any head.
"""
import json
import os

import numpy as np

FORMAT = 1
HERE = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.join(HERE, "data", "hair")
HEAD_KINDS = ("male", "female")
KINDS = ("scalp", "beard", "moustache", "stubble", "brows")
SLOT_KINDS = {"scalp": ("scalp",), "beard": ("beard",), "moustache": ("moustache", "stubble"), "brows": ("brows",)}
LAYERS = {"brows": 10, "beard": 20, "moustache": 20, "stubble": 20, "scalp": 30}
GENDERS = ("men", "women", "any")
LENGTHS = ("buzz", "short", "medium", "long")
TEXTURES = ("straight", "wavy", "curly", "coily")
FORMS = ("none", "bob", "braids", "cornrows", "dreads", "bun", "ponytail", "afro", "fade", "updo")
LICENCES = ("CC0", "CC-BY")
LICENCE_URLS = {"CC0": "https://creativecommons.org/publicdomain/zero/1.0/",
                "CC-BY": "https://creativecommons.org/licenses/by/4.0/"}

_cache = {"entries": None, "mh": {}}


def user_dir():
	"""The user's own hair folder: <Blender config>/faceoff/hair_user (FACEOFF_HAIR_USER_DIR overrides)."""
	d = os.environ.get("FACEOFF_HAIR_USER_DIR")
	if d:
		return d
	base = os.environ.get("FACEOFF_CONFIG_DIR")
	if not base:
		try:
			import bpy
			base = bpy.utils.user_resource("CONFIG", path="faceoff", create=False)
		except Exception:
			base = _blender_config() or os.path.join(os.path.expanduser("~"), ".faceoff")
	return os.path.join(base, "hair_user")


def _blender_config():
	"""Outside Blender: <Blender config>/faceoff of the newest installed Blender, so a style made from the command
	line lands where Blender will look for it; None when no Blender config folder exists."""
	root = os.path.join(os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config"),
	                    "Blender Foundation" if os.name == "nt" else "blender", *(["Blender"] if os.name == "nt" else []))
	try:
		vers = [v for v in os.listdir(root) if os.path.isdir(os.path.join(root, v, "config"))]
	except OSError:
		return None
	if not vers:
		return None
	key = lambda v: tuple(int(p) if p.isdigit() else 0 for p in v.split("."))
	return os.path.join(root, max(vers, key=key), "config", "faceoff")


# ---------------------------------------------------------------- manifests
def _read(path):
	with open(path, encoding="utf-8-sig") as f:     # a manifest edited by hand may start with a byte-order mark
		return json.load(f)


def _folders():
	"""(folder, from_user) for every entry folder: the shipped ones first, then the user's (a user entry with the same
	id replaces the shipped one)."""
	out = []
	for base, user in ((LIB_DIR, False), (user_dir(), True)):
		if not os.path.isdir(base):
			continue
		for name in sorted(os.listdir(base)):
			d = os.path.join(base, name)
			if os.path.isfile(os.path.join(d, "hair.json")):
				out.append((d, user))
	return out


def entries(refresh=False):
	"""Every valid library entry (manifest dicts with "_dir" and "_user" added), sorted by kind then name."""
	if _cache["entries"] is not None and not refresh:
		return _cache["entries"]
	found = {}
	for d, user in _folders():
		try:
			m = _read(os.path.join(d, "hair.json"))
		except (OSError, ValueError):
			continue
		if validate(m):
			continue
		m["_dir"], m["_user"] = d, user
		found[m["id"]] = m
	out = sorted(found.values(), key=lambda m: (KINDS.index(m["kind"]), m["name"].lower()))
	_cache["entries"] = out
	return out


def get(style_id):
	"""The entry with this id, or None."""
	for m in entries():
		if m["id"] == style_id:
			return m
	for m in entries(refresh=True):
		if m["id"] == style_id:
			return m
	return None


def _need(cond, problems, text):
	if not cond:
		problems.append(text)


def validate(manifest, folder=None):
	"""Problems with a manifest, in plain words (empty when it is fine). With folder, also checks the files it names
	are there and, when numpy can read them, that the bindings match the mesh."""
	p = []
	m = manifest
	if not isinstance(m, dict):
		return ["the manifest is not a JSON object"]
	_need(m.get("format") == FORMAT, p, f"format must be {FORMAT}")
	sid = m.get("id")
	_need(isinstance(sid, str) and sid and all(c.isalnum() or c in "_-" for c in sid), p,
	      "id must be letters, digits, _ or -")
	_need(isinstance(m.get("name"), str) and m.get("name"), p, "name is missing")
	_need(m.get("kind") in KINDS, p, f"kind must be one of {', '.join(KINDS)}")
	tags = m.get("tags")
	if not isinstance(tags, dict):
		p.append("tags is missing")
	else:
		_need(tags.get("gender") in GENDERS, p, f"tags.gender must be one of {', '.join(GENDERS)}")
		_need(tags.get("length") in LENGTHS, p, f"tags.length must be one of {', '.join(LENGTHS)}")
		_need(tags.get("texture") in TEXTURES, p, f"tags.texture must be one of {', '.join(TEXTURES)}")
		_need(tags.get("form") in FORMS, p, f"tags.form must be one of {', '.join(FORMS)}")
		_need(isinstance(tags.get("words", []), list), p, "tags.words must be a list")
	src = m.get("source")
	if not isinstance(src, dict):
		p.append("source is missing")
	else:
		_need(src.get("licence") in LICENCES, p, "licence must be CC0 or CC-BY (got %r)" % (src.get("licence"),))
		_need(bool(src.get("author")), p, "source.author is missing")
		_need(bool(src.get("url")), p, "source.url is missing")
	geo = m.get("geometry")
	if not isinstance(geo, dict):
		p.append("geometry is missing")
	else:
		_need(geo.get("type") in ("mesh", "cards", "shell"), p, "geometry.type must be mesh, cards or shell")
		_need(isinstance(geo.get("vertices"), int) and geo["vertices"] > 0, p, "geometry.vertices must be a count")
		_need(isinstance(geo.get("triangles"), int) and geo["triangles"] > 0, p, "geometry.triangles must be a count")
	mat = m.get("material")
	if not isinstance(mat, dict):
		p.append("material is missing")
	else:
		_need(mat.get("alpha_mode") == "clip", p, "material.alpha_mode must be clip")
		_need(isinstance(mat.get("alpha_cutoff"), (int, float)) and 0 < mat["alpha_cutoff"] < 1, p,
		      "material.alpha_cutoff must be between 0 and 1")
		dc = mat.get("default_colour")
		_need(isinstance(dc, list) and len(dc) == 3 and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in dc), p,
		      "material.default_colour must be three numbers from 0 to 1")
		_need(bool(mat.get("diffuse")), p, "material.diffuse is missing")
		_need(bool(mat.get("strand")), p, "material.strand is missing")
	fit = m.get("fit")
	if not isinstance(fit, dict) or not isinstance(fit.get("bind"), dict):
		p.append("fit.bind is missing")
	else:
		for k in HEAD_KINDS:
			_need(bool(fit["bind"].get(k)), p, f"fit.bind.{k} is missing")
		_need(isinstance(fit.get("clearance_mm", 1.5), (int, float)) and fit.get("clearance_mm", 1.5) >= 0, p,
		      "fit.clearance_mm must be a number of 0 or more")
	_need(isinstance(m.get("layer"), int), p, "layer must be a whole number")
	_need(isinstance(m.get("follows_expressions"), bool), p, "follows_expressions must be true or false")
	if folder and not p:
		p += _check_files(m, folder)
	return p


def _check_files(m, folder):
	p = []
	mat = m["material"]
	files = ["mesh.npz", mat["diffuse"], mat["strand"]] + ([mat["normal"]] if mat.get("normal") else []) \
		+ [m["fit"]["bind"][k] for k in HEAD_KINDS]
	for f in files:
		if not os.path.isfile(os.path.join(folder, f)):
			p.append(f"file missing: {f}")
	if p:
		return p
	try:
		mesh = load_mesh({"_dir": folder})
	except Exception as e:      # noqa: BLE001 - a broken file is a problem to report, not a crash
		return [f"mesh.npz cannot be read: {e}"]
	n = len(mesh["co"])
	if n != m["geometry"]["vertices"]:
		p.append(f"mesh.npz has {n} vertices, the manifest says {m['geometry']['vertices']}")
	if len(mesh["hair_t"]) != n:
		p.append("hair_t does not have one value per vertex")
	if int(mesh["loop_total"].sum()) != len(mesh["loops"]) or len(mesh["uv"]) != len(mesh["loops"]):
		p.append("mesh.npz faces, loops and UVs do not agree")
	if len(mesh["loops"]) and (mesh["loops"].min() < 0 or mesh["loops"].max() >= n):
		p.append("mesh.npz loops point at vertices that do not exist")
	for k in HEAD_KINDS:
		try:
			b = load_bind({"_dir": folder, "fit": m["fit"]}, k)
		except Exception as e:      # noqa: BLE001
			p.append(f"{m['fit']['bind'][k]} cannot be read: {e}")
			continue
		if len(b["tri"]) != n or len(b["bary"]) != n or len(b["offset"]) != n:
			p.append(f"{m['fit']['bind'][k]} has {len(b['tri'])} rows for {n} vertices")
		if not np.isfinite(b["bary"]).all() or not np.isfinite(b["offset"]).all():
			p.append(f"{m['fit']['bind'][k]} holds numbers that are not finite")
	return p


# ---------------------------------------------------------------- data files
def _folder(entry):
	return entry["_dir"] if isinstance(entry, dict) else entry


def load_mesh(entry):
	"""The style's mesh: co (N,3), loop_total (F), loops (L), uv (L,2), hair_t (N). A level of detail (hair_lod) carries
	its own in memory as entry["_mesh"]."""
	if isinstance(entry, dict) and "_mesh" in entry:
		return entry["_mesh"]
	with np.load(os.path.join(_folder(entry), "mesh.npz")) as z:
		return {k: z[k] for k in ("co", "loop_total", "loops", "uv", "hair_t")}


def load_bind(entry, kind):
	"""The binding to the male or female default head: tri (N,3 MakeHuman indices), bary (N,3), offset (N,3), head."""
	if isinstance(entry, dict) and "_binds" in entry:
		return entry["_binds"][kind]
	name = (entry.get("fit", {}).get("bind", {}).get(kind) if isinstance(entry, dict) else None) or f"bind_{kind}.npz"
	with np.load(os.path.join(_folder(entry), name)) as z:
		return {"tri": z["tri"].astype(np.int64), "bary": z["bary"].astype(np.float64),
		        "offset": z["offset"].astype(np.float64), "head": str(z["head"]), "format": int(z["format"])}


def save_bind(path, tri, bary, offset, head):
	np.savez_compressed(path, tri=np.asarray(tri, np.int32), bary=np.asarray(bary, np.float32),
	                    offset=np.asarray(offset, np.float32), head=np.array(head), format=np.array(FORMAT))


def save_mesh(path, co, loop_total, loops, uv, hair_t):
	np.savez_compressed(path, co=np.asarray(co, np.float32), loop_total=np.asarray(loop_total, np.int32),
	                    loops=np.asarray(loops, np.int32), uv=np.asarray(uv, np.float32),
	                    hair_t=np.asarray(hair_t, np.float32))


def mh_index(kind):
	"""MakeHuman hm08 index of each vertex of the male or female default head."""
	if kind not in _cache["mh"]:
		with open(os.path.join(LIB_DIR, f"mh_index_{kind}.json"), encoding="utf-8") as f:
			_cache["mh"][kind] = np.array(json.load(f), np.int64)
	return _cache["mh"][kind]


def library_info():
	path = os.path.join(LIB_DIR, "library.json")
	return _read(path) if os.path.isfile(path) else {"format": FORMAT, "ids": []}


# ---------------------------------------------------------------- geometry (numpy; hair_fit.py adds the Blender side)
def _norm(v):
	return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def frames(head_co, tri):
	"""Per triangle: a, normal, tangent, bitangent and mean edge length."""
	a, b, c = head_co[tri[:, 0]], head_co[tri[:, 1]], head_co[tri[:, 2]]
	e1, e2 = b - a, c - a
	n = _norm(np.cross(e1, e2))
	t = _norm(e1)
	bt = np.cross(n, t)
	s = (np.linalg.norm(e1, axis=1) + np.linalg.norm(c - b, axis=1) + np.linalg.norm(e2, axis=1)) / 3.0
	return a, b, c, n, t, bt, np.maximum(s, 1e-9)


def barycentric(q, a, b, c):
	"""Barycentric weights of points q in triangles (a, b, c) (q assumed in the plane)."""
	v0, v1, v2 = b - a, c - a, q - a
	d00 = (v0 * v0).sum(1)
	d01 = (v0 * v1).sum(1)
	d11 = (v1 * v1).sum(1)
	d20 = (v2 * v0).sum(1)
	d21 = (v2 * v1).sum(1)
	den = d00 * d11 - d01 * d01
	den = np.where(np.abs(den) < 1e-30, 1e-30, den)
	v = (d11 * d20 - d01 * d21) / den
	w = (d00 * d21 - d01 * d20) / den
	return np.stack([1.0 - v - w, v, w], 1)


def rebuild(binding, head_co, vmap=None, lift_mm=0.0, volume=1.0):
	"""Hair positions (N,3) from a binding and head vertex positions. vmap turns the binding's (MakeHuman) indices
	into head vertex indices. lift_mm moves every vertex along its triangle's normal; volume scales the normal part
	of the offset."""
	tri = np.asarray(binding["tri"])
	if vmap is not None:
		tri = vmap[tri]
	head_co = np.asarray(head_co, float)
	a, b, c, n, t, bt, s = frames(head_co, tri)
	w = np.asarray(binding["bary"], float)
	o = np.asarray(binding["offset"], float)
	foot = w[:, :1] * a + w[:, 1:2] * b + w[:, 2:] * c
	on = o[:, 0] * (volume if volume != 1.0 else 1.0)
	P = foot + s[:, None] * (on[:, None] * n + o[:, 1:2] * t + o[:, 2:] * bt)
	if lift_mm:
		P = P + n * (lift_mm / 1000.0)
	return P



# ---------------------------------------------------------------- picking
def filtered(entries_, kind=None, gender="all", length="any", texture="any", form="any", search=""):
	"""Entries that pass the picker's filters. kind is a library kind or a slot (moustache also lists stubble);
	gender "all" lists everything, "men"/"women" also list "any"."""
	kinds = SLOT_KINDS.get(kind, (kind,)) if kind else None
	words = [w for w in (search or "").lower().split() if w]
	out = []
	for m in entries_:
		t = m["tags"]
		if kinds and m["kind"] not in kinds:
			continue
		if gender not in ("all", "any", None) and t["gender"] not in (gender, "any"):
			continue
		if length not in ("any", None) and t["length"] != length:
			continue
		if texture not in ("any", None) and t["texture"] != texture:
			continue
		if form not in ("any", None) and t["form"] != form:
			continue
		if words:
			hay = " ".join([m["id"], m["name"], m["source"].get("author", ""), t["length"], t["texture"], t["form"]]
			               + list(t.get("words", []))).lower()
			if not all(w in hay for w in words):
				continue
		out.append(m)
	return out


def licence_line(entry):
	"""One line for the picker: "short02, MakeHuman, CC0" or "Low Taper Fade, WojackOWL, CC-BY: credit needed"."""
	src = entry["source"]
	lic = src["licence"]
	return f"{entry['name']}, {src.get('author', '?')}, {lic}" + (": credit needed" if lic == "CC-BY" else "")
