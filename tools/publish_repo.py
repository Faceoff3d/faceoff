# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Put release zips into a folder that Blender can use as an extension repository (P11-04, update path U2).

    python -I tools/publish_repo.py dist/faceoff-0.4.0.zip --repo-dir D:\\faceoff_repo
    python -I tools/publish_repo.py dist/faceoff-0.4.0.zip dist/faceoff-0.5.0.zip --repo-dir D:\\faceoff_repo --dry-run

It copies the zips into the folder and runs Blender's own `extension server-generate --repo-dir <folder> --html`, which
writes index.json and a small web page. The folder can be local, on a network share, or any static web host.
In Blender (once): Edit > Preferences > Get Extensions > Repositories > + > Add Remote Repository > the folder's
index.json URL (or Add Local Repository for a folder). Blender's own updater then shows "Update available" and keeps
Face-Off's settings (they live in Blender's config folder, not in the extension folder).

Face-Off has no updater of its own and never contacts a server: nothing here makes Blender, or Face-Off, go online. The
script only copies files and runs a Blender command-line tool; it uploads nothing and never touches the owner's
Blender profile. --dry-run lists what it would do and does not start Blender.
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile

BLENDER = os.environ.get("BLENDER_EXE") or r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"


def check_zip(path):
	if not os.path.isfile(path) or not path.lower().endswith(".zip"):
		return f"{path}: not a zip file"
	with zipfile.ZipFile(path) as z:
		if "blender_manifest.toml" not in z.namelist():
			return f"{path}: no blender_manifest.toml at the top of the zip (is it an extension build?)"
	return None


def package_id(path):
	"""The extension id in a zip's manifest (the id = "..." line), or None."""
	import re
	with zipfile.ZipFile(path) as z:
		m = re.search(r'^id\s*=\s*"([^"]+)"', z.read("blender_manifest.toml").decode("utf-8", "replace"), re.M)
	return m.group(1) if m else None


def retire_older(repo, new_zip, dry_run):
	"""A repository offers one version of each extension: an older zip with the same id is moved into older/ (kept,
	not deleted), or Blender's index would hold both and the update could pick either."""
	pid = package_id(new_zip)
	if not pid or not os.path.isdir(repo):
		return
	for name in sorted(os.listdir(repo)):
		old = os.path.join(repo, name)
		if name.lower().endswith(".zip") and name != os.path.basename(new_zip) and os.path.isfile(old) 				and check_zip(old) is None and package_id(old) == pid:
			print(("would move" if dry_run else "move"), name, "-> older/")
			if not dry_run:
				os.makedirs(os.path.join(repo, "older"), exist_ok=True)
				shutil.move(old, os.path.join(repo, "older", name))


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
	ap.add_argument("zips", nargs="+")
	ap.add_argument("--repo-dir", required=True)
	ap.add_argument("--dry-run", action="store_true")
	args = ap.parse_args(argv)
	bad = [m for m in (check_zip(z) for z in args.zips) if m]
	if bad:
		print("\n".join(bad))
		return 1
	repo = os.path.abspath(args.repo_dir)
	for z in args.zips:
		retire_older(repo, z, args.dry_run)
		print(("would copy" if args.dry_run else "copy"), os.path.basename(z), "->", repo)
		if not args.dry_run:
			os.makedirs(repo, exist_ok=True)
			shutil.copy2(z, os.path.join(repo, os.path.basename(z)))
	# --factory-startup: without it this Blender loads the owner's own add-ons, which write into their profile
	cmd = [BLENDER, "--factory-startup", "--command", "extension", "server-generate", "--repo-dir", repo, "--html"]
	print(("would run" if args.dry_run else "run"), " ".join(cmd))
	if args.dry_run:
		return 0
	if not os.path.exists(BLENDER):
		print("Blender not found: set BLENDER_EXE")
		return 1
	r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")       # Blender prints UTF-8
	print((r.stdout or "").strip())
	if r.returncode != 0:
		print((r.stderr or "").strip())
	return r.returncode


if __name__ == "__main__":
	sys.exit(main())
