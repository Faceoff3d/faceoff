# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Make a hair style of your own (P7-07): "Make a style..." in the Hair step, and `cli.py hair --make`.

Plain Python and numpy, no bpy. A few plain settings are turned into the rules of faceoff/hair_scalp.py (buzz cut, fade)
or faceoff/hair_grow.py (grown hair: an under-layer plus cards; "Use my guides": cards along curves sculpted in Blender,
read by faceoff/hair_guides.py), the style is made, and it is saved as a user entry (the folder hair_user in Face-Off's settings folder, the same layout as the
shipped library) that the picker lists beside the others. The rules are kept in the entry's manifest ("generator"), so
the style can be made again exactly.

    KINDS                      what can be made: id -> (label, slot, library kind)
    params(spec)               the rules for a dictionary of plain settings
    make(spec, name)           makes and saves the style; returns its id
    make_from_guides(strands, spec, name)     the same from sculpted strands (hair_guides.py reads them in Blender)
    make_from_params(p, name)  the same from the rules themselves (a "generator" block, e.g. read from a file)
    generate(sid, p) / write_entry(...)   the generator the rules' "type" names (scalp or grow)
"""
import json
import math
import os
import re
import shutil

try:
	from . import hair_grow as G
	from . import hair_library as L
	from . import hair_scalp as S
except ImportError:       # run as a plain module by cli.py (faceoff/ is on the path)
	import hair_grow as G
	import hair_library as L
	import hair_scalp as S

# id: (label, slot in the Hair step, library kind)
KINDS = {
	"buzz": ("Buzz cut", "scalp", "scalp"),
	"fade": ("Fade or taper", "scalp", "scalp"),
	"grow": ("Grow hair", "scalp", "scalp"),
}
DIRECTIONS = {"side": "Side part", "back": "Combed back", "forward": "Combed forward", "up": "Up and out (curls)"}
DEFAULTS = {"length_mm": 3.0, "side_mm": 1.5, "fade": 0.6, "hairline_raise": 0.0, "recession": 0.0, "density": 1.0,
            "colour": [0.075, 0.062, 0.058], "seed": 1, "shape": "chevron", "moustache": False,
            "direction": "side", "part": 0.5, "curl": 0.0, "clump": 0.5, "volume": 0.4}
LIMITS = {"length_mm": (0.3, 12.0), "side_mm": (0.0, 8.0), "fade": (0.0, 1.0), "hairline_raise": (0.0, 0.12),
          "recession": (0.0, 1.0), "density": (0.1, 1.0), "seed": (0, 99999),
          "part": (-1.0, 1.0), "curl": (0.0, 1.0), "clump": (0.0, 1.0), "volume": (0.0, 1.0)}
GROW_LENGTH = (8.0, 80.0)            # grown hair: length on top, mm (default 40)
GROW_SIDE = (0.0, 30.0)              # grown hair: length at the sides, mm (default 10)
TRIANGLES = 3000                     # grown hair stays within the Game preset's LOD0 budget


def clean(spec):
	"""The settings with defaults filled in and every number held inside its limits."""
	out = dict(DEFAULTS)
	grow = (spec or {}).get("kind") == "grow"
	if grow:
		out.update(length_mm=40.0, side_mm=10.0, fade=0.0)
	out.update({k: v for k, v in (spec or {}).items() if v is not None})
	limits = dict(LIMITS, length_mm=GROW_LENGTH, side_mm=GROW_SIDE) if grow else LIMITS
	for k, (lo, hi) in limits.items():
		out[k] = min(max(float(out[k]), lo), hi)
	if out.get("direction") not in DIRECTIONS:
		out["direction"] = DEFAULTS["direction"]
	out["seed"] = int(out["seed"])
	c = [min(max(float(v), 0.0), 1.0) for v in out["colour"][:3]]
	out["colour"] = c if len(c) == 3 else DEFAULTS["colour"]
	return out


def params(spec):
	"""The rules (hair_scalp.generate's p) for plain settings: kind, length_mm, side_mm, fade, hairline_raise, recession,
	density, colour, seed, shape (moustache), moustache (goatee: joined to a moustache)."""
	s = clean(spec)
	kind = s.get("kind", "buzz")
	if kind not in KINDS:
		raise ValueError(f"cannot make a {kind!r}: choose one of {', '.join(KINDS)}")
	base = {"colour": s["colour"], "density": s["density"], "seed": s["seed"]}
	if kind == "buzz":
		return dict(base, type="scalp", top_mm=s["length_mm"], side_mm=s["length_mm"], soft_mm=9, hairline_raise=s["hairline_raise"],
		            recession=s["recession"])
	if kind == "fade":
		f = s["fade"]
		return dict(base, type="scalp", top_mm=max(s["length_mm"], s["side_mm"] + 1.0), side_mm=s["side_mm"], soft_mm=6,
		            fade_top=0.50 + 0.26 * f, fade_zone=0.20 - 0.10 * f, fade_h=0.06 + 0.14 * f, side_h=0.60 + 0.06 * f,
		            back_h=0.30 + 0.20 * f, hairline_raise=s["hairline_raise"], recession=s["recession"])
	if kind == "grow":
		return grow_params(s, base)
	if kind == "stubble":
		return dict(base, type="stubble", length_mm=min(s["length_mm"], 2.0), soft_mm=8)
	if kind == "beard":
		return dict(base, type="beard", length_mm=s["length_mm"], soft_mm=3.5, cheek=0.36 + 0.08 * s["fade"], neck=-0.07 - 0.06 * s["fade"])
	if kind == "goatee":
		return dict(base, type="goatee", length_mm=s["length_mm"], soft_mm=3, width=0.028, reach=0.20, moustache=bool(s["moustache"]))
	return dict(base, type="moustache", shape=s["shape"], length_mm=s["length_mm"], soft_mm=3)


def grow_params(s, base):
	"""Grown hair from the panel's settings: length, sides, fade, direction, part, curl, clump (card width), density
	(how many cards), volume."""
	curl, f = s["curl"], s["fade"]
	curly = curl >= 0.05
	segments = 3 if curl >= 0.7 else (5 if curly else 4)
	length = s["length_mm"]
	p = dict(base, type="grow", top_mm=length, side_mm=min(s["side_mm"], length), soft_mm=6,
	         hairline_raise=s["hairline_raise"], recession=s["recession"], direction=s["direction"], part=s["part"],
	         front=0.3 if s["direction"] in ("side", "forward") else 0.15,
	         card_mm=round(5.0 + 8.0 * s["clump"], 2), segments=segments, card_min_mm=min(8.0, max(length * 0.5, 5.0)),
	         lift=round(0.15 + 0.6 * curl + (0.2 if s["direction"] == "up" else 0.0), 3),
	         volume_mm=round(2.0 + 12.0 * s["volume"], 2), messy=round(0.1 + 0.7 * curl, 3),
	         twist=round(6.0 + 40.0 * curl, 1), density=1.0)
	if f > 0:
		p.update(fade_top=0.50 + 0.26 * f, fade_zone=0.20 - 0.10 * f, fade_h=0.06 + 0.14 * f, side_h=0.60 + 0.06 * f,
		         back_h=0.30 + 0.20 * f)
	if curly:
		p.update(curl_mm=round(5.0 - 3.2 * curl, 2), turns=round(0.6 + 1.4 * curl, 2))
	# as many cards as the triangle budget allows, scaled by the density
	p["cards"] = int(round((TRIANGLES - 700) / (2 * segments) * (0.4 + 0.6 * s["density"])))
	return p


def generate(style_id, p, heads=None):
	"""The style the rules make: hair_grow for type "grow", hair_scalp for the others."""
	return (G if p.get("type") in ("grow", "guides") else S).generate(style_id, p, heads)


def write_entry(style_id, name, kind, tags, res, folder):
	return (G if res["params"].get("type") in ("grow", "guides") else S).write_entry(style_id, name, kind, tags, res, folder)


def slug(name):
	t = re.sub(r"[^a-z0-9]+", "_", (name or "style").lower()).strip("_")
	return t or "style"


def free_id(name):
	"""user_<name>, with a number added when that id is taken (in the shipped library or the user's folder)."""
	base = "user_" + slug(name)
	taken = {e["id"] for e in L.entries(refresh=True)}
	sid, k = base, 2
	while sid in taken:
		sid, k = f"{base}_{k}", k + 1
	return sid


def _guide_tags(p, label):
	"""Length and texture as the guides have them: the median strand, and how far it winds for its reach."""
	lengths, winding = [], []
	for g in p["guides"]:
		along = sum(math.dist(a, b) for a, b in zip(g, g[1:]))
		lengths.append(along * 1000.0)
		winding.append(along / max(math.dist(g[0], g[-1]), 1e-6))
	mid = sorted(lengths)[len(lengths) // 2]
	length = "buzz" if mid <= 5 else ("short" if mid <= 60 else ("medium" if mid <= 150 else "long"))
	texture = "curly" if sorted(winding)[len(winding) // 2] > 1.3 else "straight"
	return {"gender": "any", "length": length, "texture": texture, "form": "none", "words": [label.lower(), "made by me"]}


def _tags(p, label):
	if p.get("type") == "guides":
		return _guide_tags(p, label)
	if p.get("shape"):              # hair_locks' styles: the length is the pieces', not the under-layer's
		mm = float(p.get("length_mm", 15.0))
		return {"gender": "any", "length": "short" if mm <= 60 else ("medium" if mm <= 150 else "long"),
		        "texture": "curly" if p["shape"] == "ringlets" else ("straight" if p["shape"] == "knot" else "coily"),
		        "form": {"braids": "braids", "cornrows": "cornrows", "locs": "dreads", "afro": "afro",
		                 "knot": "bun"}.get(p["shape"], "none"), "words": [label.lower(), "made by me"]}
	top = float(p.get("top_mm", 3.0))
	curl = float(p.get("curl_mm", 0.0))
	texture = "straight" if curl <= 0 else ("coily" if curl < 2.5 and float(p.get("turns", 1.0)) >= 1.5 else "curly")
	return {"gender": "any", "length": "buzz" if top <= 3.5 else "short", "texture": texture,
	        "form": "fade" if float(p.get("fade_top", 0.0)) > 0 else "none", "words": [label.lower(), "made by me"]}


def make(spec, name, style_id=None, folder=None):
	"""Make a style and save it as a user entry. Returns its id."""
	kind = spec.get("kind", "buzz")
	if kind not in KINDS:
		raise ValueError(f"cannot make a {kind!r}: choose one of {', '.join(KINDS)}")
	return make_from_params(params(spec), name or KINDS[kind][0], style_id=style_id, folder=folder, label=KINDS[kind][0])


def make_from_guides(strands, spec, name, style_id=None, folder=None):
	"""Make a style from sculpted strands (male default head space, metres, root first) and the settings colour, seed,
	density, clump, fill, spread_mm (hair_grow.guide_rules), and save it as a user entry. Returns its id."""
	return make_from_params(G.guide_rules(strands, spec), name or "My guides", style_id=style_id, folder=folder,
	                        label="My guides")


def make_from_params(p, name, style_id=None, folder=None, label=None):
	"""Make a style from its rules (a "generator" block: hair_scalp's or hair_grow's parameters, with "type") and save
	it as a user entry. The same rules give the same style. Returns its id."""
	if not isinstance(p, dict) or p.get("type") not in ("scalp", "grow", "guides"):
		raise ValueError('the rules must be a JSON object with "type": "scalp", "grow" or "guides"')
	label = label or {"grow": "Grow hair", "guides": "My guides", "scalp": "Scalp hair"}[p["type"]]
	sid = style_id or free_id(name)
	res = generate(sid, p)
	root = folder or L.user_dir()
	os.makedirs(root, exist_ok=True)
	out = os.path.join(root, sid)
	tmp = out + ".building"
	shutil.rmtree(tmp, ignore_errors=True)
	man = write_entry(sid, name or label, "scalp", _tags(p, label), res, tmp)
	man["source"]["author"] = "Made in Face-Off"
	with open(os.path.join(tmp, "hair.json"), "w", encoding="utf-8", newline="\n") as f:
		json.dump(man, f, indent=1)
		f.write("\n")
	problems = L.validate(man, tmp)
	if problems:
		shutil.rmtree(tmp, ignore_errors=True)
		raise ValueError("the new style does not validate: " + "; ".join(problems))
	shutil.rmtree(out, ignore_errors=True)
	os.replace(tmp, out)
	L.entries(refresh=True)
	return sid
