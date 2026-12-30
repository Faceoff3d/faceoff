# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Write incoming/hair_sources/inventory.csv, one row per kept hair style (P7-01). System Python, Pillow needed.

    python -I tools/build_hair_inventory.py            write the csv and print counts
    python -I tools/build_hair_inventory.py --draft    print the draft table (id, name, tags, triangles) and write nothing

Styles come from tools/check_hair_licences.py (find_styles). Tags (kind, gender, length, texture, form) are guessed from
the file's own tags and name, then replaced by what tools/hair_tags.json says: that file is the hand-checked answer
(made by looking at each style's thumbnail). 'drop' there keeps a style out of the inventory with a reason.
"""
import argparse
import csv
import json
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_hair_licences as chl  # noqa: E402

TAGS = os.path.join(HERE, "hair_tags.json")
OUT = os.path.join(chl.INCOMING, "inventory.csv")
COLUMNS = ["id", "name", "kind", "gender", "length", "texture", "form", "mhclo", "obj", "mhmat", "diffuse", "normal",
           "author", "licence", "source_url", "retrieved", "triangles", "texture_size", "notes"]


def resolve(base, val):
	"""A texture path from an .mhmat: as written, else the same file name in the style's folder (authors' own
	absolute paths are common), else ''."""
	val = val.strip().replace("\\", "/")
	for cand in (os.path.join(base, val), os.path.join(base, os.path.basename(val))):
		if os.path.isfile(cand):
			return os.path.normpath(cand)
	low = os.path.basename(val).lower()
	for f in os.listdir(base):
		if f.lower() == low:
			return os.path.join(base, f)
	return ""


def mhmat_textures(path):
	"""(diffuse, normal) absolute paths from an .mhmat, '' when absent. A missing diffuse falls back to the only
	colour-looking picture in the folder."""
	diffuse = normal = ""
	if not path or not os.path.isfile(path):
		return diffuse, normal
	base = os.path.dirname(path)
	with open(path, encoding="utf-8", errors="replace") as f:
		for line in f:
			parts = line.strip().split(None, 1)
			if len(parts) != 2:
				continue
			key, val = parts[0].lower(), parts[1].strip()
			if key == "diffusetexture":
				diffuse = resolve(base, val)
			elif key == "normalmaptexture":
				normal = resolve(base, val)
	if not diffuse:
		pics = [f for f in os.listdir(base) if f.lower().endswith((".png", ".jpg", ".jpeg", ".tga"))
		        and not re.search(r"normal|flow|_ao|spec|gloss|disp|bump|\.thumb", f.lower())]
		if len(pics) == 1:
			diffuse = os.path.join(base, pics[0])
	return diffuse, normal


def count_triangles(obj):
	if not obj or not os.path.isfile(obj):
		return 0
	n = 0
	with open(obj, encoding="utf-8", errors="replace") as f:
		for line in f:
			if line.startswith("f "):
				n += max(len(line.split()) - 3, 1)
	return n


def texture_size(path):
	if not path:
		return ""
	try:
		with open(path, "rb") as f:
			head = f.read(24)
		if head[:8] == bytes([137, 80, 78, 71, 13, 10, 26, 10]):  # read the size from the header: some valid PNGs defeat Pillow
			w, h = struct.unpack(">II", head[16:24])
			return "%dx%d" % (w, h)
		from PIL import Image
		with Image.open(path) as im:
			return "%dx%d" % im.size
	except Exception:
		return ""


def guess(st):
	text = st["text"].lower()
	tags = re.findall(r"^tag\s+(.+)$", text, re.M)
	name = (chl.header_value(st["text"], "name") or os.path.basename(st["folder"])).lower()
	words = " ".join(tags) + " " + name + " " + os.path.basename(st["folder"]).lower()
	kind = {"brows": "brows"}.get(st["kind_guess"], "scalp")
	if re.search(r"brows?|eyebrow", words):
		kind = "brows"
	elif re.search(r"moustach|mustach|moustace", words):
		kind = "moustache"
	elif "beard" in words or "goatee" in words or "mutton" in words:
		kind = "beard"
	gender = "women" if re.search(r"female|ladies|women|girl", words) else ("men" if re.search(r"\bmale\b|\bmen\b|\bboy\b", words) else "any")
	length = "medium"
	if re.search(r"short|bob|fade|buzz|crop", words):
		length = "short"
	if re.search(r"long|braid|waist", words):
		length = "long"
	texture = "straight"
	if re.search(r"afro|coily|kinky", words):
		texture = "coily"
	elif re.search(r"curl|ringlet", words):
		texture = "curly"
	elif re.search(r"wav", words):
		texture = "wavy"
	form = "none"
	for pat, f in (("cornrow", "cornrows"), ("dread", "dreads"), ("fade|taper", "fade"), ("braid", "braids"), ("bun", "bun"),
	               ("ponytail|pony tail", "ponytail"), ("afro", "afro"), ("updo", "updo"), ("bob", "bob")):
		if re.search(pat, words):
			form = f
			break
	return {"name": name, "kind": kind, "gender": gender, "length": length, "texture": texture, "form": form}


def build():
	styles = chl.find_styles()
	used = set()
	for st in styles:
		st["id"] = chl.style_id(st, used)
	overrides = {}
	if os.path.isfile(TAGS):
		with open(TAGS, encoding="utf-8") as f:
			overrides = json.load(f)
	rows = []
	for st in styles:
		g = guess(st)
		o = overrides.get(st["id"], {})
		if o.get("drop"):
			continue
		g.update({k: v for k, v in o.items() if k in ("name", "kind", "gender", "length", "texture", "form")})
		diffuse, normal = mhmat_textures(st["mhmat"])
		notes = []
		if o.get("notes"):
			notes.append(o["notes"])
		if st["conflict"]:
			notes.append("licence sources differ (file %s, repository %s, pack %s): stricter kept" %
			             (st["file_licence"] or "-", st["repo_licence"] or "-", st["page_licence"] or "-"))
		if st["agpl_default"]:
			notes.append("file header carries MakeClothes' default AGPL3 line; pack/repository state %s" % st["licence"])
		if not diffuse and "no texture" not in " ".join(notes).lower():
			notes.append("no texture file found")
		if not st["evidence"]:
			notes.append("no licence line inside the files")
		rows.append({
			"id": st["id"], "name": g["name"], "kind": g["kind"], "gender": g["gender"], "length": g["length"],
			"texture": g["texture"], "form": g["form"], "mhclo": os.path.abspath(st["mhclo"]), "obj": os.path.abspath(st["obj"]) if st["obj"] else "",
			"mhmat": os.path.abspath(st["mhmat"]) if st["mhmat"] else "", "diffuse": diffuse, "normal": normal,
			"author": st["author"], "licence": st["licence"], "source_url": st["url"], "retrieved": chl.RETRIEVED,
			"triangles": count_triangles(st["obj"]), "texture_size": texture_size(diffuse), "notes": "; ".join(notes),
			"_folder": st["folder"],
		})
	return rows, overrides


START, END = "<!-- phase7-hair:start -->", "<!-- phase7-hair:end -->"


def replace_block(path, block):
	"""Put block between the markers at the end of a document, adding the markers the first time."""
	with open(path, encoding="utf-8", newline="") as f:
		text = f.read()
	block = START + "\n" + block.rstrip("\n") + "\n" + END + "\n"
	if START in text:
		head, rest = text.split(START, 1)
		tail = rest.split(END, 1)[1].lstrip("\n") if END in rest else ""
		text = head + block + tail
	else:
		text = text.rstrip("\n") + "\n\n" + block
	with open(path, "w", encoding="utf-8", newline="") as f:
		f.write(text)


def write_docs(rows):
	"""The Phase 7 hair sections of assets/ASSETS.md (every kept style) and CREDITS.md (every CC-BY author)."""
	root = os.path.dirname(HERE)
	lines = ["## Phase 7 hair (P7-01)", "",
	         "Hair styles fetched on 2 December 2026 into `incoming/hair_sources/` (not in the repository and not in the zip yet:",
	         "P7-02 builds the library from them). Each is a MakeHuman `.mhclo` + `.obj` + `.mhmat` for the hm08 base mesh.",
	         "The licence is the stricter of the file's own line, the pack page and the repository index; the evidence is in",
	         "`incoming/hair_sources/licences.csv` and the tags are in `incoming/hair_sources/inventory.csv`. CC-BY styles need",
	         "credit in Face-Off and in each game (see `CREDITS.md`). The 10 MakeHuman system styles and 12 system eyebrows are",
	         "used in place from the MPFB install, not copied.", "",
	         "| Style | What it is | Source | Author | Licence | Date added | Changes made |", "|---|---|---|---|---|---|---|"]
	for r in rows:
		what = "%s: %s, %s, %s, %d triangles" % (r["kind"], r["name"], r["length"], r["form"] if r["form"] != "none" else r["texture"], r["triangles"])
		lines.append("| %s | %s | <%s> | %s | %s | 2 December 2026 | None (original files) |" %
		             (r["id"], what.replace("|", "/"), r["source_url"], r["author"], r["licence"]))
	replace_block(os.path.join(root, "assets", "ASSETS.md"), "\n".join(lines))
	authors = {}
	for r in rows:
		if r["licence"] == "CC-BY":
			authors.setdefault(r["author"], []).append(r["id"])
	c = ["## Phase 7 hair: styles that need credit", "",
	     "These authors' hair styles are CC-BY 4.0: Face-Off and any game that ships one of them must name the author.",
	     "CC0 styles (the rest of the hair library) ask for no credit; they are listed in `assets/ASSETS.md`.", "",
	     "| Work | By | Licence | Used for |", "|---|---|---|---|"]
	for a in sorted(authors, key=str.lower):
		ids = authors[a]
		c.append("| Hair styles: %s | %s | CC-BY 4.0 | The hair library (%d styles) |" % (", ".join(ids), a, len(ids)))
	replace_block(os.path.join(root, "CREDITS.md"), "\n".join(c))
	print("wrote Phase 7 hair sections: %d styles, %d CC-BY authors" % (len(rows), len(authors)))


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
	ap.add_argument("--draft", action="store_true")
	ap.add_argument("--docs", action="store_true", help="also rewrite the Phase 7 hair sections of assets/ASSETS.md and CREDITS.md")
	a = ap.parse_args(argv)
	rows, _ = build()
	if a.draft:
		for r in rows:
			print("%-34s %-8s %-6s %-7s %-8s %-9s %6d tris %s | %s" % (r["id"], r["kind"], r["gender"], r["length"], r["texture"], r["form"],
			      r["triangles"], r["texture_size"], r["name"]))
		return 0
	with open(OUT, "w", newline="", encoding="utf-8") as f:
		w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
		w.writeheader()
		w.writerows(rows)
	by = {}
	for r in rows:
		by[r["kind"]] = by.get(r["kind"], 0) + 1
	print("inventory: %d styles -> %s" % (len(rows), OUT))
	print("per kind: " + ", ".join("%s %d" % kv for kv in sorted(by.items())))
	lic = {}
	for r in rows:
		lic[r["licence"]] = lic.get(r["licence"], 0) + 1
	print("per licence: " + ", ".join("%s %d" % kv for kv in sorted(lic.items())))
	if a.docs:
		write_docs(rows)
	return 0


if __name__ == "__main__":
	sys.exit(main())
