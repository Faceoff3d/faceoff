# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Stage the folder that becomes the extension zip (P11-03, P11-04). Pure Python: no Blender.

One function, `stage()`, is used by install_addon.py (the developer's install), tools/build_release.py (the release)
and tools/licence_audit.py, so all of them see the same zip contents.

The stage is a copy of faceoff/ without caches and without the vendored files nothing imports, plus LICENSE,
CREDITS.md, licenses/ and docs/manual/ (the manual) from the top folder.
"""
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Files in faceoff/vendor/kt_gpl/ that the add-on imports. Everything else there stays in the repository (so the
# source tree and CREDITS.md stay complete) but is left out of the zip until something imports it.
# tools/licence_audit.py checks that no shipped module imports a file that is left out.
KT_GPL_SHIPPED = ("__init__.py", "_compat.py", "exif_info.py")

JUNK_DIRS = {"__pycache__", ".git"}
JUNK_SUFFIXES = (".pyc", ".blend1", ".blend@", ".log")

# top-folder files that travel inside the zip (name in the repository -> path inside the zip)
EXTRA_FILES = {"LICENSE": "LICENSE", "CREDITS.md": "CREDITS.md"}
# the manual travels too, so the Manual button of the installed add-on finds docs/manual beside the code (prefs.manual_url)
EXTRA_FOLDERS = {"licenses": "licenses", "docs/manual": "docs/manual"}

PLACEHOLDER = "TO-BE-SET"


def excluded(rel):
	"""True if the faceoff/-relative path (forward slashes) is left out of the zip."""
	parts = rel.split("/")
	if any(p in JUNK_DIRS for p in parts) or rel.endswith(JUNK_SUFFIXES):
		return True
	if len(parts) == 3 and parts[:2] == ["vendor", "kt_gpl"] and parts[2] not in KT_GPL_SHIPPED:
		return True
	return False


def expected_files(root=ROOT):
	"""Every path (forward slashes, as in the zip) the zip should hold, from the source tree."""
	out = []
	src = os.path.join(root, "faceoff")
	for base, dirs, files in os.walk(src):
		dirs[:] = [d for d in dirs if d not in JUNK_DIRS]
		for f in files:
			rel = os.path.relpath(os.path.join(base, f), src).replace("\\", "/")
			if not excluded(rel):
				out.append(rel)
	for name, dest in EXTRA_FILES.items():
		if os.path.isfile(os.path.join(root, name)):
			out.append(dest)
	for name, dest in EXTRA_FOLDERS.items():
		folder = os.path.join(root, name)
		for base, dirs, files in os.walk(folder):
			dirs[:] = [d for d in dirs if d not in JUNK_DIRS]
			for f in files:
				rel = os.path.relpath(os.path.join(base, f), folder).replace("\\", "/")
				out.append(f"{dest}/{rel}")
	return sorted(out)


def stage(out_dir, root=ROOT):
	"""Make out_dir/faceoff/ ready for `extension build --source-dir`. Returns that folder. Replaces an old stage."""
	target = os.path.join(out_dir, "faceoff")
	if os.path.isdir(target):
		shutil.rmtree(target)
	src = os.path.join(root, "faceoff")
	for rel in expected_files(root):
		from_path = _source_of(rel, root)
		to_path = os.path.join(target, *rel.split("/"))
		os.makedirs(os.path.dirname(to_path), exist_ok=True)
		shutil.copy2(from_path, to_path)
	return target


def _source_of(rel, root):
	if rel in EXTRA_FILES.values():
		for name, dest in EXTRA_FILES.items():
			if dest == rel:
				return os.path.join(root, name)
	for name, dest in EXTRA_FOLDERS.items():
		if rel.startswith(dest + "/"):
			return os.path.join(root, name, *rel[len(dest) + 1:].split("/"))
	return os.path.join(root, "faceoff", *rel.split("/"))


def read_manifest(root=ROOT):
	"""The few manifest fields the build needs, read with tomllib (3.11+). Returns a dict."""
	import tomllib
	with open(os.path.join(root, "faceoff", "blender_manifest.toml"), "rb") as f:
		return tomllib.load(f)


def placeholders(manifest):
	"""Manifest fields that still hold an owner placeholder, as a list of 'field: value' strings."""
	found = []
	for key in ("maintainer", "copyright", "website"):
		value = manifest.get(key)
		values = value if isinstance(value, list) else [value]
		for v in values:
			if isinstance(v, str) and PLACEHOLDER in v:
				found.append(f"{key}: {v}")
	return found


def changelog_versions(root=ROOT):
	"""Version headings of CHANGELOG.md, newest first: [('Unreleased', None), ('0.3.0', '1 December 2026'), ...]."""
	out = []
	with open(os.path.join(root, "CHANGELOG.md"), encoding="utf-8") as f:
		for line in f:
			m = re.match(r"^##\s+(\S+)(?:\s+-\s+(.*))?\s*$", line)
			if m:
				out.append((m.group(1), m.group(2)))
	return out
