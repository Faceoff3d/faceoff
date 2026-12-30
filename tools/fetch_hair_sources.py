# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Fetch the approved free hair sources (P7-01) into incoming/hair_sources/<pack>/.

    python -I tools/fetch_hair_sources.py          print the download list (name, URL, size) and stop
    python -I tools/fetch_hair_sources.py --yes    download it
    python -I tools/fetch_hair_sources.py --yes --only hair01 repository

Reads tools/hair_sources.json. Each pack goes into its own new folder; a folder that already holds files is skipped.
Repository items (the 'nids' list) are looked up in the MakeHuman index (assets.json); each goes into
incoming/hair_sources/repository/<nid>/. Only makehumancommunity.org hosts are allowed. Nothing downloaded is ever
run; zips are only unpacked, with their paths checked. System Python, standard library only.
"""
import argparse
import json
import os
import shutil
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "incoming", "hair_sources")
SOURCES = os.path.join(ROOT, "tools", "hair_sources.json")
UA = {"User-Agent": "faceoff-hair-fetch/1"}
ALLOWED_HOSTS = ("makehumancommunity.org",)


def load_sources():
	with open(SOURCES, encoding="utf-8") as f:
		return json.load(f)


def check_host(url):
	host = url.split("/")[2].lower()
	if not any(host == h or host.endswith("." + h) for h in ALLOWED_HOSTS):
		raise ValueError("host not approved: " + host)


def open_url(url, method="GET"):
	check_host(url)
	return urllib.request.urlopen(urllib.request.Request(url, headers=UA, method=method), timeout=120)


def size_of(url):
	try:
		with open_url(url, "HEAD") as r:
			return int(r.headers.get("Content-Length", "0"))
	except Exception:
		return -1


def get_index(src):
	path = os.path.join(OUT, "_index", "assets.json")
	if not os.path.exists(path):
		os.makedirs(os.path.dirname(path), exist_ok=True)
		with open_url(src["index_url"]) as r, open(path, "wb") as f:
			shutil.copyfileobj(r, f)
	with open(path, encoding="utf-8") as f:
		return json.load(f)


def repo_items(src, row):
	idx = get_index(src)
	items = []
	for nid in row["nids"]:
		it = idx.get(str(nid))
		if not it:
			print("  not in index:", nid)
			continue
		if it.get("license") not in ("CC0", "CC-BY"):
			print("  skipped (licence %s): %s" % (it.get("license"), it.get("title")))
			continue
		items.append((nid, it))
	return items


def plan(src, only):
	"""List of (label, [(url, dest_dir, filename)])."""
	jobs = []
	for row in src["rows"]:
		if only and row["id"] not in only:
			continue
		if row["kind"] == "pack":
			jobs.append((row["name"], [(row["url"], os.path.join(OUT, row["id"]), os.path.basename(row["url"]))]))
		elif row["kind"] == "repository":
			for nid, it in repo_items(src, row):
				files = [(u, os.path.join(OUT, "repository", str(nid)), os.path.basename(u.split("?")[0]))
				         for k, u in it["files"].items() if k != "render" and u]
				jobs.append(("repository %s %s (%s, %s)" % (nid, it["title"], it["username"], it["license"]), files))
	return jobs


def unzip_safely(zpath, dest):
	base = os.path.realpath(dest)
	with zipfile.ZipFile(zpath) as z:
		for info in z.infolist():
			target = os.path.realpath(os.path.join(dest, info.filename))
			if target != base and not target.startswith(base + os.sep):
				raise ValueError("unsafe path in zip: " + info.filename)
		z.extractall(dest)


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
	ap.add_argument("--yes", action="store_true", help="download (without it, only the list is printed)")
	ap.add_argument("--only", nargs="*", default=[], help="source ids to fetch (default all)")
	a = ap.parse_args(argv)
	src = load_sources()
	jobs = plan(src, set(a.only))
	total = 0
	print("%-72s %10s" % ("name", "size"))
	for label, files in jobs:
		size = sum(max(size_of(u), 0) for u, _, _ in files)
		total += size
		print("%-72s %7.1f MB" % (label[:72], size / 1e6))
		print("    " + files[0][0])
	print("%-72s %7.1f MB" % ("TOTAL", total / 1e6))
	if not a.yes:
		print("Nothing downloaded. Run again with --yes to fetch.")
		return 0
	failed = []
	for label, files in jobs:
		dest = files[0][1]
		if os.path.exists(dest) and os.listdir(dest):
			print("exists, skipped:", dest)
			continue
		os.makedirs(dest, exist_ok=True)
		try:
			for u, d, name in files:
				p = os.path.join(d, name)
				with open_url(u) as r, open(p, "wb") as f:
					shutil.copyfileobj(r, f)
				if name.lower().endswith(".zip"):
					unzip_safely(p, d)
			print("done:", label)
		except Exception as e:  # keep going with what works
			failed.append((label, str(e)))
			print("FAILED:", label, e)
	if failed:
		print("%d download(s) failed" % len(failed))
		return 1
	return 0


if __name__ == "__main__":
	sys.exit(main())
