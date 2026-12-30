# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Licence check for the fetched hair sources (P7-01). System Python, standard library only.

    python -I tools/check_hair_licences.py                 check, write incoming/hair_sources/licences.csv, print a summary
    python -I tools/check_hair_licences.py --strict-agpl   treat MakeClothes' default "license AGPL3" line as a real licence

What it reads: every .mhclo, .mhmat and .obj under incoming/hair_sources and the MPFB system hair and eyebrow folders.
For each style (one .mhclo) it collects the licence the file lines state, the licence of the pack page
(tools/hair_sources.json) and the licence the MakeHuman repository index lists for the same item, and keeps the
STRICTER one (CC-BY beats CC0). When the values differ the row says conflict = yes.

MakeClothes 1.1 writes "# license AGPL3 (see also http://www.makehuman.org/...)" into every file it exports whatever the
author chose; the packs and the repository then state CC0 or CC-BY. That line is therefore ignored as evidence (and counted
in the summary) unless --strict-agpl is given. The owner decides whether to accept that.

Exit code 1 when any style has no licence, or a licence that is not CC0 or CC-BY.
Functions for tests: parse_licence(text), stricter(a, b), normalise(name).
"""
import argparse
import csv
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INCOMING = os.path.join(ROOT, "incoming", "hair_sources")
SOURCES = os.path.join(ROOT, "tools", "hair_sources.json")
RETRIEVED = "2026-12-02"
SYSTEM_DIRS = {
	"scalp": os.path.join(os.environ.get("APPDATA", ""), "Blender Foundation", "Blender", "5.0", "extensions", ".user",
	                      "blender_org", "mpfb", "data", "hair"),
	"brows": os.path.join(os.environ.get("APPDATA", ""), "Blender Foundation", "Blender", "5.0", "extensions", ".user",
	                      "blender_org", "mpfb", "data", "eyebrows"),
}
AUTHOR_ALIASES = {"elvs": "Elvaerwyn", "toigo": "MargaretToigo", "o4saken": "punkduck"}  # folder prefix -> repository user
SYSTEM_PAGE = "https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html"
INDEX_PAGE = "http://www.makehumancommunity.org/sites/default/files/assets.json"

# Strictness order: later is stricter. Anything not CC0 or CC-BY is not allowed.
ORDER = ["CC0", "CC-BY", "CC-BY-SA", "CC-BY-NC", "CC-BY-ND", "AGPL", "OTHER"]
ALLOWED = ("CC0", "CC-BY")
EXPORTER_DEFAULT = re.compile(r"agpl3?\s*\(see also http://www\.makehuman\.org", re.I)


def normalise(name):
	"""'cc_by', 'CC BY 4.0', 'CC-by' -> 'CC-BY'; 'CC-0' -> 'CC0'; None/'' -> None; unknown text -> 'OTHER'."""
	if name is None:
		return None
	t = re.sub(r"[\s_\-]+", "", str(name).strip().lower())
	if not t:
		return None
	if t in ORDER_LOWER:
		return ORDER_LOWER[t]
	if re.match(r"^cc0", t) or "publicdomain" in t or t == "cczero":
		return "CC0"
	if re.match(r"^ccby(nc)", t):
		return "CC-BY-NC"
	if re.match(r"^ccby(nd)", t):
		return "CC-BY-ND"
	if re.match(r"^ccby(sa)", t):
		return "CC-BY-SA"
	if re.match(r"^ccby", t):
		return "CC-BY"
	if "agpl" in t or "gpl" in t:
		return "AGPL"
	return "OTHER"


ORDER_LOWER = {re.sub(r"[\s_\-]+", "", n.lower()): n for n in ORDER}


def stricter(a, b):
	"""The stricter of two licence names. None means 'not stated' and loses to anything. CC-BY beats CC0."""
	a, b = normalise(a), normalise(b)
	if a is None:
		return b
	if b is None:
		return a
	return a if ORDER.index(a) >= ORDER.index(b) else b


def parse_licence(text, ignore_exporter_default=False):
	"""Licence named in the header lines of a .mhclo/.mhmat/.obj text, or None. Several hits give the stricter one."""
	found = None
	for line in text.splitlines()[:80]:
		s = line.strip()
		if not s:
			continue
		if not (s.startswith("#") or s.lower().startswith("license") or s.lower().startswith("licence")):
			if found is not None or s[0].isdigit() or s.startswith("v ") or s.startswith("f "):
				break
			continue
		body = s.lstrip("#").strip()
		low = body.lower()
		if ignore_exporter_default and EXPORTER_DEFAULT.search(body):
			continue
		hit = None
		m = re.search(r"licen[cs]e\s*:?\s*(.+)$", body, re.I)
		if m:
			hit = normalise(re.split(r"\s*\(|\s+-\s+", m.group(1).strip())[0])
			if hit == "OTHER":  # "CC BY 4.0 something": look for a known name inside
				hit = _find_name(m.group(1)) or hit
		else:
			hit = _find_name(low)
		if hit:
			found = stricter(found, hit)
	return found


def _find_name(text):
	t = text.lower()
	if re.search(r"cc[\s_\-]*by[\s_\-]*nc", t):
		return "CC-BY-NC"
	if re.search(r"cc[\s_\-]*by[\s_\-]*nd", t):
		return "CC-BY-ND"
	if re.search(r"cc[\s_\-]*by[\s_\-]*sa", t):
		return "CC-BY-SA"
	if re.search(r"cc[\s_\-]*by", t):
		return "CC-BY"
	if re.search(r"cc[\s_\-]*0", t):
		return "CC0"
	if "agpl" in t:
		return "AGPL"
	return None


def slug(text):
	return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def read_text(path):
	with open(path, encoding="utf-8", errors="replace") as f:
		return "".join(f.readline() for _ in range(120))


def header_value(text, key):
	"""Value of a '# author: X' / 'author X' style header line, or None."""
	for line in text.splitlines()[:40]:
		m = re.match(r"^#?\s*%s\s*:?\s+(.+)$" % key, line.strip(), re.I)
		if m:
			return m.group(1).strip()
	return None


def load_sources():
	with open(SOURCES, encoding="utf-8") as f:
		return json.load(f)


def load_index():
	path = os.path.join(INCOMING, "_index", "assets.json")
	if not os.path.exists(path):
		return {}
	with open(path, encoding="utf-8") as f:
		return json.load(f)


ALIASES = {"elvaerwyn": "elvs", "margarettoigo": "toigo", "punkduck": "o4saken", "mind": "", "mindfront": "mindfront",
           "wojackowl": "wojackowl", "elvs": "elvs", "wip": "", "test": "", "hair": "hair"}


def tokens(text):
	"""Name tokens for matching a pack folder to a repository title: aliases folded, a lone '1' or '01' dropped."""
	out = set()
	for t in slug(text).split("_"):
		t = ALIASES.get(t, t)
		if t in ("", "1", "01"):
			continue
		out.add(t)
	return frozenset(out)


def index_by_slug(index):
	"""frozenset of name tokens -> (nid, item), only where the tokens name exactly one repository item."""
	seen, out = {}, {}
	for nid, it in index.items():
		if it.get("category") in ("Hair", "Facialhair", "Eyebrows"):
			key = tokens("%s_%s" % (it.get("username", ""), it.get("title", "")))
			seen.setdefault(key, []).append((nid, it))
	for key, items in seen.items():
		if len(items) == 1:
			out[key] = items[0]
	return out


def find_styles(strict_agpl=False):
	"""Every style on disk: list of dicts with its files, licence evidence and source values."""
	src = load_sources()
	rows = {r["id"]: r for r in src["rows"]}
	index = load_index()
	by_slug = index_by_slug(index)
	by_nid = index
	styles = []

	def add(kind_guess, source_id, folder, mhclo, page, source_licence, system=False):
		text = read_text(mhclo)
		stem = os.path.splitext(os.path.basename(mhclo))[0]
		obj_name = header_value(text, "obj_file") or stem + ".obj"
		obj = os.path.join(folder, obj_name)
		mat_name = header_value(text, "material")
		mhmat = os.path.join(folder, mat_name) if mat_name else None
		files = [p for p in (mhclo, obj, mhmat) if p and os.path.isfile(p)]
		evidence = {}
		agpl_default = False
		for p in files:
			t = read_text(p)
			if EXPORTER_DEFAULT.search(t):
				agpl_default = True
			lic = parse_licence(t, ignore_exporter_default=not strict_agpl)
			if lic:
				evidence[p] = lic
		repo_nid = repo_item = None
		if source_id == "repository":
			repo_nid = os.path.basename(folder)
			repo_item = by_nid.get(repo_nid)
		elif not system:
			m = by_slug.get(tokens(os.path.basename(folder))) or by_slug.get(tokens(stem))
			if m:
				repo_nid, repo_item = m
		file_lic = None
		for v in evidence.values():
			file_lic = stricter(file_lic, v)
		repo_lic = normalise(repo_item.get("license")) if repo_item else None
		page_lic = normalise(source_licence) if source_licence and "per" not in source_licence.lower() else None
		values = [v for v in (file_lic, repo_lic, page_lic) if v]
		final = None
		for v in values:
			final = stricter(final, v)
		conflict = len(set(values)) > 1
		author = repo_item.get("username") if repo_item else None
		if not author:
			a = header_value(text, "author")
			author = a if a and "unknown" not in a.lower() else None
		if not author:
			prefix = os.path.basename(folder).split("_")[0]
			author = "MakeHuman project" if system else AUTHOR_ALIASES.get(prefix, prefix)
		if repo_item and repo_nid and source_id != "repository":
			url = page
		elif source_id == "repository" and repo_item:
			url = repo_item["files"].get("mhclo") or INDEX_PAGE
		else:
			url = page
		styles.append({
			"folder": folder, "mhclo": mhclo, "obj": obj if os.path.isfile(obj) else "", "mhmat": mhmat if mhmat and os.path.isfile(mhmat) else "",
			"source": source_id, "kind_guess": kind_guess, "licence": final, "file_licence": file_lic, "repo_licence": repo_lic,
			"page_licence": page_lic, "conflict": conflict, "author": author, "url": url, "agpl_default": agpl_default,
			"nid": repo_nid, "repo_title": repo_item.get("title") if repo_item else None, "evidence": evidence,
			"files": files, "text": text,
		})

	for kind, root in SYSTEM_DIRS.items():
		if root and os.path.isdir(root):
			for name in sorted(os.listdir(root)):
				m = os.path.join(root, name, name + ".mhclo")
				if os.path.isfile(m):
					add(kind, "mpfb_system", os.path.join(root, name), m, SYSTEM_PAGE, rows["mpfb_system"]["licence"], system=True)
	for row in src["rows"]:
		if row["kind"] == "pack":
			base = os.path.join(INCOMING, row["id"])
			for dp, dn, fn in os.walk(base):
				for f in sorted(fn):
					if f.lower().endswith(".mhclo"):
						add(None, row["id"], dp, os.path.join(dp, f), row["page"], row["licence"])
		elif row["kind"] == "repository":
			base = os.path.join(INCOMING, "repository")
			if os.path.isdir(base):
				for nid in sorted(os.listdir(base)):
					d = os.path.join(base, nid)
					for f in sorted(os.listdir(d)):
						if f.lower().endswith(".mhclo"):
							add(None, "repository", d, os.path.join(d, f), row["page"], None)
	return styles


def style_id(st, used):
	"""Lowercase a-z0-9_ id, unique."""
	if st["source"] == "mpfb_system":
		base = slug(os.path.basename(st["folder"]))
	elif st["source"] == "repository":
		base = slug(st["repo_title"] or os.path.basename(st["mhclo"]))
	else:
		base = slug(os.path.basename(st["folder"]))
	base = base or "style"
	cand, n = base, 2
	while cand in used:
		cand = "%s_%d" % (base, n)
		n += 1
	used.add(cand)
	return cand


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
	ap.add_argument("--strict-agpl", action="store_true", help="count MakeClothes' default AGPL3 line as a real licence")
	ap.add_argument("--out", default=os.path.join(INCOMING, "licences.csv"))
	a = ap.parse_args(argv)
	styles = find_styles(a.strict_agpl)
	if not styles:
		print("no styles found (run tools/fetch_hair_sources.py --yes first)")
		return 1
	used = set()
	rows = []
	for st in styles:
		st["id"] = style_id(st, used)
	counts, conflicts, bad, nolines, agpl_default = {}, [], [], [], []
	for st in styles:
		lic = st["licence"]
		counts[lic] = counts.get(lic, 0) + 1
		if st["conflict"]:
			conflicts.append(st)
		if lic not in ALLOWED:
			bad.append(st)
		if not st["evidence"]:
			nolines.append(st)
		if st["agpl_default"]:
			agpl_default.append(st)
	for p in sorted({p for st in styles for p in st["files"]}):
		pass
	os.makedirs(os.path.dirname(a.out), exist_ok=True)
	with open(a.out, "w", newline="", encoding="utf-8") as f:
		w = csv.writer(f)
		w.writerow(["id", "kind", "author", "licence", "source_url", "original_file", "retrieved", "conflict",
		            "file_licence", "repository_licence", "pack_licence", "exporter_default_agpl_line"])
		for st in styles:
			w.writerow([st["id"], st["kind_guess"] or "", st["author"], st["licence"] or "", st["url"],
			            st["mhclo"].replace("\\", "/"), RETRIEVED, "yes" if st["conflict"] else "no",
			            st["file_licence"] or "", st["repo_licence"] or "", st["page_licence"] or "",
			            "yes" if st["agpl_default"] else "no"])
	files = {p for st in styles for p in st["files"]}
	print("styles checked: %d (files read: %d)" % (len(styles), len(files)))
	print("licence counts: " + ", ".join("%s %d" % (k or "NONE", v) for k, v in sorted(counts.items(), key=lambda x: str(x[0]))))
	print("conflicts between sources (stricter kept): %d" % len(conflicts))
	for st in conflicts:
		print("  %-38s file=%s repository=%s pack=%s -> %s" % (st["id"], st["file_licence"], st["repo_licence"], st["page_licence"], st["licence"]))
	print("styles with no licence line in any file (pack/repository value used): %d" % len(nolines))
	for st in nolines:
		print("  " + st["id"])
	print("styles whose files carry MakeClothes' default 'license AGPL3' line (%s): %d" %
	      ("counted as AGPL" if a.strict_agpl else "ignored as exporter default", len(agpl_default)))
	print("written: " + a.out)
	if bad:
		print("FAIL: %d style(s) without a CC0 or CC-BY licence:" % len(bad))
		for st in bad:
			print("  %s: %s (%s)" % (st["id"], st["licence"], st["mhclo"]))
		return 1
	print("OK: every style is CC0 or CC-BY")
	return 0


if __name__ == "__main__":
	sys.exit(main())
