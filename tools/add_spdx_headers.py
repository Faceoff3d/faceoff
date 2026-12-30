# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Add the two licence lines to every Face-Off Python file that lacks them (P11-03). Safe to run again: a file that
already has an SPDX line is left alone.

    python -I tools/add_spdx_headers.py             list what would change (writes nothing)
    python -I tools/add_spdx_headers.py --write     add the lines
    python -I tools/add_spdx_headers.py --check     exit 1 if any file still lacks them (for the audit and CI)
    python -I tools/add_spdx_headers.py --holder "Name"   copyright holder (default "Face-Off contributors")

RUN IT ONCE AFTER ALL BRANCHES ARE MERGED (it touches every faceoff/*.py, so running it earlier would conflict with
the branches that are still changing those files), then commit the result on its own.

Covered: faceoff/**/*.py, tools/**/*.py, tests/**/*.py and install_addon.py.
Left alone, on purpose:
  faceoff/vendor/exifread/      another project's BSD code, unchanged, with its own LICENSE.txt
  faceoff/vendor/kt_gpl/*.py    files that carry the original copyright and GPL header of the add-on they came from
                                (the two files Face-Off wrote there, __init__.py and _compat.py,
                                 do get the lines)
The two lines go above everything except a shebang and an encoding line. The file's line endings are kept.
"""
import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPDX = "SPDX-License-Identifier: GPL-3.0-or-later"
SKIP_DIRS = {"__pycache__", ".git", "dist", "output", "exifread"}
# Face-Off's own files inside vendor/kt_gpl (everything else there keeps its original header)
KT_GPL_OWN = {"__init__.py", "_compat.py"}


def targets(root=ROOT):
	out = [os.path.join(root, "install_addon.py")]
	for top in ("faceoff", "tools", "tests"):
		for base, dirs, files in os.walk(os.path.join(root, top)):
			dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
			out += [os.path.join(base, f) for f in files if f.endswith(".py")]
	return sorted(p for p in out if os.path.isfile(p))


def is_third_party(path, text, root=ROOT):
	rel = os.path.relpath(path, root).replace("\\", "/")
	if rel.startswith("faceoff/vendor/kt_gpl/"):
		return os.path.basename(rel) not in KT_GPL_OWN
	return rel.startswith("faceoff/vendor/exifread/")


def header_lines(holder):
	return [f"# {SPDX}", f"# Copyright (C) 2026 {holder}"]


def has_header(text):
	return SPDX in "\n".join(text.splitlines()[:12])


def add_header(text, holder):
	"""The text with the two lines added (unchanged if it has them). Keeps the file's own line ending and BOM."""
	if has_header(text):
		return text
	bom = "﻿" if text.startswith("﻿") else ""
	body = text[len(bom):]
	eol = "\r\n" if "\r\n" in body else "\n"
	lines = body.split(eol)
	keep = 0
	if lines and lines[0].startswith("#!"):
		keep = 1
	if len(lines) > keep and re.match(r"#.*coding[:=]\s*[-\w.]+", lines[keep]):
		keep += 1
	new = lines[:keep] + header_lines(holder) + lines[keep:]
	return bom + eol.join(new)


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
	ap.add_argument("--write", action="store_true", help="add the lines (default: only list)")
	ap.add_argument("--check", action="store_true", help="exit 1 if any file lacks the lines")
	ap.add_argument("--holder", default="Face-Off contributors")
	ap.add_argument("--root", default=ROOT)
	args = ap.parse_args(argv)
	todo = []
	for path in targets(args.root):
		with open(path, "rb") as f:
			raw = f.read()
		try:
			text = raw.decode("utf-8")
		except UnicodeDecodeError:
			print("SKIP (not UTF-8):", path)
			continue
		if is_third_party(path, text, args.root) or has_header(text):
			continue
		todo.append((path, text))
	for path, text in todo:
		rel = os.path.relpath(path, args.root)
		if args.write and not args.check:
			with open(path, "wb") as f:
				f.write(add_header(text, args.holder).encode("utf-8"))
			print("added  ", rel)
		else:
			print("missing", rel)
	print(f"{len(todo)} file(s) {'changed' if args.write and not args.check else 'without the licence lines'}")
	return 1 if (args.check and todo) else 0


if __name__ == "__main__":
	sys.exit(main())
