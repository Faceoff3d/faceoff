# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Licence and credits audit (P11-03). Pure Python 3.11+, no Blender, no network, nothing installed.

    python -I tools/licence_audit.py                  audit the source tree
    python -I tools/licence_audit.py --zip dist/x.zip also check a built zip
    python -I tools/licence_audit.py --release        strict: waiting items and placeholders fail too
    python -I tools/licence_audit.py --skip-headers   before tools/add_spdx_headers.py has been run after the merges
    python -I tools/licence_audit.py --write-hashes   fill the SHA-256 column of assets/ASSETS.md for single-file rows

Exit code 0 when nothing FAILs. Every line names the rule, the file and what to do. Levels:
  FAIL      a real problem (missing header, a licence that is not allowed, a forbidden name in the interface)
  WAITING   needs an answer or a file from the owner (placeholder holder name, licence text not yet saved);
            a plain run reports it, --release turns it into FAIL
  WARN      worth a look, never fails

What is checked:
  headers      every .py under faceoff/, tools/, tests/ and install_addon.py has an SPDX line, or is a vendored file
               that keeps its original header (faceoff/vendor/kt_gpl) or its own LICENSE.txt (faceoff/vendor/exifread)
  assets       every file in the zip that is not source code or Face-Off's own text is listed in assets/ASSETS.md;
               SHA-256 of a single-file row equals the file
  licences     no row of ASSETS.md or CREDITS.md names a licence that forbids use in a commercial game or
               redistribution (NonCommercial, NoDerivatives, editorial use, standard licence, unknown, blocked)
  hygiene      nothing from the other product's compiled core (no pykeentools*, *.pyd, ...); every file in
               faceoff/vendor/kt_gpl is listed in CREDITS.md; shipped code imports only shipped vendored files
  words        no user-visible string (panel and operator labels and descriptions, property names and descriptions,
               enum items, help texts, report messages, text= and similar arguments) names the other product.
               NOT scanned: comments, ordinary docstrings and identifiers (the dictionary FACEBUILDER is fine)
  zip          the zip holds exactly what tools/release_stage.py expects, and the licence texts
  version      (with --release) the manifest version is the newest numbered CHANGELOG section
  waiting      owner placeholders in the manifest; licenses/CC0-1.0.txt
"""
import argparse
import ast
import fnmatch
import hashlib
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import release_stage  # noqa: E402

ROOT = release_stage.ROOT

FORBIDDEN_LICENCE = re.compile(r"\bNC\b|Non-?Commercial|No-?Derivatives?|\bND\b|Editorial|Standard Licen[sc]e|Royalty-free|"
                               r"\bUnknown\b|\bBLOCKED\b", re.I)
ALLOWED_LICENCE = ("CC0", "CC-BY", "Apache", "BSD", "MIT", "GPL", "PSF", "0BSD", "Zlib", "Licence text")
FORBIDDEN_WORDS = re.compile(r"keen\s*tools|face\s*builder|face\s*tracker|geo\s*tracker", re.I)
FORBIDDEN_CODE = re.compile(r"pykeentools|pkt_module|license_checker|keentools_fb", re.I)
OWN_DATA_ALLOWED = ("blender_manifest.toml", "*.json", "engine_scripts/*", "models/README.md", "models/Apache-2.0.txt",
                    "vendor/exifread/LICENSE.txt", "LICENSE", "CREDITS.md", "licenses/*", "docs/manual/*")
STRING_KEYWORDS = {"name", "description", "text", "label", "title", "message", "tooltip", "placeholder", "default_text"}
NEEDED_LICENCE_FILES = ("GPL-3.0-or-later.txt", "Apache-2.0.txt", "BSD-3-Clause-ExifRead.txt", "CC0-1.0.txt")


class Report:
	def __init__(self, release):
		self.release = release
		self.items = []

	def add(self, level, rule, where, text):
		if level == "WAITING" and self.release:
			level = "FAIL"
		self.items.append((level, rule, where, text))

	def failed(self):
		return any(i[0] == "FAIL" for i in self.items)

	def print(self):
		for level, rule, where, text in self.items:
			print(f"{level:7} [{rule}] {where}: {text}")
		counts = {k: sum(1 for i in self.items if i[0] == k) for k in ("FAIL", "WAITING", "WARN")}
		print(f"-- {counts['FAIL']} FAIL, {counts['WAITING']} WAITING, {counts['WARN']} WARN")


def read(path):
	with open(path, "r", encoding="utf-8", errors="replace") as f:
		return f.read()


def py_files(root, tops=("faceoff", "tools", "tests")):
	out = [os.path.join(root, "install_addon.py")]
	for top in tops:
		for base, dirs, files in os.walk(os.path.join(root, top)):
			dirs[:] = [d for d in dirs if d not in {"__pycache__", ".git", "output"}]
			out += [os.path.join(base, f) for f in files if f.endswith(".py")]
	return sorted(p for p in out if os.path.isfile(p))


# ---------------------------------------------------------------- headers
def check_headers(root, rep):
	import add_spdx_headers as hdr
	for path in py_files(root):
		rel = os.path.relpath(path, root).replace("\\", "/")
		text = read(path)
		if hdr.has_header(text):
			continue
		if rel.startswith("faceoff/vendor/exifread/"):
			if not os.path.isfile(os.path.join(root, "faceoff/vendor/exifread/LICENSE.txt")):
				rep.add("FAIL", "headers", rel, "ExifRead file without faceoff/vendor/exifread/LICENSE.txt")
			continue
		if hdr.is_third_party(path, text, root):
			head = "\n".join(text.splitlines()[:30])
			if "Copyright" in head and "General Public License" in head:
				continue
			rep.add("FAIL", "headers", rel, "vendored file lost its original copyright and GPL header")
			continue
		rep.add("FAIL", "headers", rel, "no SPDX line: run tools/add_spdx_headers.py --write (after all merges)")


# ---------------------------------------------------------------- ASSETS.md and CREDITS.md
def table_rows(path):
	return table_rows_of(read(path))


def table_rows_of(text):
	rows = []
	for line in text.splitlines():
		if line.startswith("|") and not re.match(r"^\|[\s\-|]+\|$", line):
			rows.append([c.strip() for c in line.strip().strip("|").split("|")])
	return rows


def asset_rows(root):
	"""[(paths_cell_tokens, cells)] for every row of assets/ASSETS.md whose first cell holds a backticked path."""
	out = []
	text = read(os.path.join(root, "assets", "ASSETS.md"))
	start = text.find("## Files in the repository")
	end = text.find("\n## ", start + 5)
	section = text[start:end if end > 0 else len(text)]
	for cells in table_rows_of(section):
		tokens = re.findall(r"`([^`]+)`", cells[0])
		if tokens and ("/" in tokens[0] or "." in tokens[0]):
			out.append((tokens, cells))
	return out


def covered_by_assets(root, rows):
	"""The set of repository-relative paths ASSETS.md covers (exact, glob, or a bare name beside the first path)."""
	covered, patterns = set(), []
	for tokens, cells in rows:
		folder = ""
		for tok in tokens:
			if "/" not in tok and "." not in tok:
				continue
			if "/" in tok:
				folder = tok.rsplit("/", 1)[0] + "/"
				patterns.append(tok)
			else:
				patterns.append(folder + tok)
		# a range such as `eyelashes01.png` to `eyelashes04.png` covers the numbers between
		if len(tokens) >= 2 and re.search(r"`\s+to\s+`", cells[0]):
			a, b = tokens[0], tokens[1]
			if re.sub(r"\d+", "#", a.rsplit("/", 1)[-1]) == re.sub(r"\d+", "#", b):
				patterns.append(re.sub(r"\d+", "*", a))
	return patterns, covered


def is_covered(rel, patterns):
	return any(fnmatch.fnmatch(rel, p) for p in patterns)


def check_assets(root, rep, zip_names, zip_reader):
	rows = asset_rows(root)
	patterns, _ = covered_by_assets(root, rows)
	names = zip_names if zip_names is not None else release_stage.expected_files(root)
	for n in names:
		if n.endswith((".py", ".pyc")):
			continue
		if any(fnmatch.fnmatch(n, p) for p in OWN_DATA_ALLOWED):
			continue
		if not is_covered("faceoff/" + n, patterns) and not is_covered(n, patterns):
			rep.add("FAIL", "assets", n, "in the zip but not listed in assets/ASSETS.md (add a row with source, author, licence)")
	for tokens, cells in rows:
		sha = cells[-1] if cells else ""
		if len(tokens) == 1 and "*" not in tokens[0]:
			path = os.path.join(root, *tokens[0].split("/"))
			if not os.path.isfile(path):
				rep.add("FAIL", "assets", tokens[0], "listed in ASSETS.md but the file is not in the repository")
				continue
			m = re.search(r"\b[0-9a-f]{64}\b", sha)
			if m:
				data = zip_reader(tokens[0]) if zip_reader and tokens[0].startswith("faceoff/") else None
				if data is None:
					with open(path, "rb") as f:
						data = f.read()
				if hashlib.sha256(data).hexdigest() != m.group(0):
					rep.add("FAIL", "assets", tokens[0], "SHA-256 in ASSETS.md does not match the file (run --write-hashes if the change was meant)")
			elif tokens[0].startswith("faceoff/") and not tokens[0].endswith((".json",)):
				rep.add("WARN", "assets", tokens[0], "no SHA-256 in ASSETS.md")
	for tokens, cells in rows:
		licence = cells[4] if len(cells) > 4 else ""
		check_licence_cell(licence, tokens[0], rep)


def check_licence_cell(licence, where, rep):
	if licence.lower().startswith("as above"):
		return
	if FORBIDDEN_LICENCE.search(licence):
		rep.add("FAIL", "licences", where, f"licence not allowed in a GPL add-on used in commercial games: {licence[:80]!r}")
	elif licence and not any(a.lower() in licence.lower() for a in ALLOWED_LICENCE):
		rep.add("WARN", "licences", where, f"licence not recognised, check the allowed list: {licence[:80]!r}")


def check_credits(root, rep):
	text = read(os.path.join(root, "CREDITS.md"))
	for cells in table_rows(os.path.join(root, "CREDITS.md")):
		for c in cells:
			if FORBIDDEN_LICENCE.search(c):
				rep.add("FAIL", "licences", "CREDITS.md", f"licence not allowed: {c[:80]!r}")
	kt = os.path.join(root, "faceoff", "vendor", "kt_gpl")
	for f in sorted(os.listdir(kt)):
		if f.endswith(".py") and f not in ("__init__.py", "_compat.py") and f"`{f}`" not in text:
			rep.add("FAIL", "hygiene", f"faceoff/vendor/kt_gpl/{f}", "not listed in CREDITS.md")
	for f in release_stage.KT_GPL_SHIPPED:
		if not os.path.isfile(os.path.join(kt, f)):
			rep.add("FAIL", "hygiene", f"faceoff/vendor/kt_gpl/{f}", "listed as shipped in tools/release_stage.py but missing")


# ---------------------------------------------------------------- hygiene
def check_hygiene(root, rep, names):
	for n in names:
		base = os.path.basename(n).lower()
		if re.match(r"pykeentools|.*keentools_core", base) or base.endswith((".pyd", ".dll", ".so", ".dylib")):
			rep.add("FAIL", "hygiene", n, "compiled library or file of the other product's core must never ship")
	for path in py_files(root, ("faceoff",)):
		rel = os.path.relpath(path, root).replace("\\", "/")
		if rel.startswith("faceoff/vendor/"):
			continue
		for i, line in enumerate(read(path).splitlines(), 1):
			if not line.lstrip().startswith("#") and FORBIDDEN_CODE.search(line):
				rep.add("FAIL", "hygiene", f"{rel}:{i}", "names the other product's compiled core")
	# shipped code must import only vendored files that ship
	shipped = set(release_stage.KT_GPL_SHIPPED)
	for path in py_files(root, ("faceoff",)):
		rel = os.path.relpath(path, root).replace("\\", "/")
		if release_stage.excluded(rel[len("faceoff/"):]):
			continue
		try:
			tree = ast.parse(read(path))
		except SyntaxError as e:
			rep.add("FAIL", "hygiene", rel, f"does not parse: {e}")
			continue
		for node in ast.walk(tree):
			mods = []
			if isinstance(node, ast.ImportFrom):
				mods = [(node.module or "", [a.name for a in node.names])]
			elif isinstance(node, ast.Import):
				mods = [(a.name, []) for a in node.names]
			for mod, imported in mods:
				if "kt_gpl" not in mod and not (mod.endswith("vendor") and "kt_gpl" in imported):
					continue
				tail = mod.split("kt_gpl")[-1].lstrip(".")
				wanted = [tail] if tail else imported
				for w in wanted:
					if w and w != "kt_gpl" and f"{w.split('.')[0]}.py" not in shipped:
						rep.add("FAIL", "hygiene", rel, f"imports vendored kt_gpl.{w} which is left out of the zip "
						        "(add it to KT_GPL_SHIPPED in tools/release_stage.py)")


# ---------------------------------------------------------------- user-visible words
class _Strings(ast.NodeVisitor):
	def __init__(self):
		self.found = []

	def add(self, node, how):
		for n in ast.walk(node):
			if isinstance(n, ast.Constant) and isinstance(n.value, str):
				self.found.append((n.lineno, how, n.value))

	def visit_ClassDef(self, node):
		is_operator = any(isinstance(b, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "bl_idname" for t in b.targets)
		                  for b in node.body)
		if is_operator and ast.get_docstring(node):
			self.found.append((node.lineno, "operator description", ast.get_docstring(node)))
		self.generic_visit(node)

	def visit_Assign(self, node):
		for t in node.targets:
			if isinstance(t, ast.Name) and t.id in ("bl_label", "bl_description", "bl_category", "bl_info"):
				self.add(node.value, t.id)
		self.generic_visit(node)

	def visit_Call(self, node):
		fn = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
		for kw in node.keywords:
			if kw.arg in STRING_KEYWORDS or kw.arg == "items":
				self.add(kw.value, f"{fn}({kw.arg}=)")
		if fn == "report" and len(node.args) >= 2:
			self.add(node.args[1], "report()")
		if fn == "new" and node.args:
			self.add(node.args[0], "new()")
		self.generic_visit(node)


def check_words(root, rep):
	for path in py_files(root, ("faceoff",)):
		rel = os.path.relpath(path, root).replace("\\", "/")
		if rel.startswith("faceoff/vendor/"):
			continue
		try:
			tree = ast.parse(read(path))
		except SyntaxError:
			continue
		scan = _Strings()
		if rel == "faceoff/help_texts.py":
			scan.add(tree, "help text")
		else:
			scan.visit(tree)
		for line, how, value in scan.found:
			m = FORBIDDEN_WORDS.search(value)
			if m:
				rep.add("FAIL", "words", f"{rel}:{line}", f"user-visible text ({how}) names the other product: {m.group(0)!r}")


# ---------------------------------------------------------------- manifest, licences folder, zip, version
def check_waiting(root, rep):
	manifest = release_stage.read_manifest(root)
	for p in release_stage.placeholders(manifest):
		rep.add("WAITING", "waiting", "faceoff/blender_manifest.toml", f"owner has not answered yet ({p})")
	lic = os.path.join(root, "licenses")
	for f in NEEDED_LICENCE_FILES:
		if not os.path.isfile(os.path.join(lic, f)):
			rep.add("WAITING", "waiting", f"licenses/{f}", "licence text not saved yet (CC0: read it at creativecommons.org and save it)")
	if not manifest.get("copyright"):
		rep.add("FAIL", "manifest", "faceoff/blender_manifest.toml", "no copyright field")


def check_version(root, rep):
	version = release_stage.read_manifest(root)["version"]
	numbered = [v for v, _d in release_stage.changelog_versions(root) if v[0].isdigit()]
	if not numbered or numbered[0] != version:
		rep.add("FAIL", "version", "CHANGELOG.md", f"manifest version {version} is not the newest numbered section ({numbered[:1]}); "
		        "turn 'Unreleased' into a dated section before a release")


def check_zip(root, rep, zip_path):
	with zipfile.ZipFile(zip_path) as z:
		names = sorted(n for n in z.namelist() if not n.endswith("/"))
		bad = z.testzip()
		if bad:
			rep.add("FAIL", "zip", zip_path, f"damaged at {bad}")
		expected = release_stage.expected_files(root)
		for n in sorted(set(names) - set(expected)):
			rep.add("FAIL", "zip", n, "in the zip but not expected (tools/release_stage.py decides what ships)")
		for n in sorted(set(expected) - set(names)):
			rep.add("FAIL", "zip", n, "expected in the zip but missing")
		for n in names:
			if n.lower().endswith((".jpg", ".jpeg")) or re.match(r"(tests|plan|tools|dist)/|docs/(?!manual/)", n):
				rep.add("FAIL", "zip", n, "photos, tests, plans and docs other than the manual never ship")
		data = {n: z.read(n) for n in names}       # read now: the archive is closed when this function returns
	return names, (lambda rel: data.get(rel[len("faceoff/"):]))


def write_hashes(root):
	path = os.path.join(root, "assets", "ASSETS.md")
	lines = read(path).split("\n")
	changed = 0
	for i, line in enumerate(lines):
		if not line.startswith("|"):
			continue
		cells = [c.strip() for c in line.strip().strip("|").split("|")]
		tokens = re.findall(r"`([^`]+)`", cells[0])
		if len(tokens) == 1 and "*" not in tokens[0] and os.path.isfile(os.path.join(root, *tokens[0].split("/"))):
			if len(cells) >= 8:
				with open(os.path.join(root, *tokens[0].split("/")), "rb") as f:
					digest = hashlib.sha256(f.read()).hexdigest()
				if cells[-1].strip("`") != digest:
					cells[-1] = f"`{digest}`"
					lines[i] = "| " + " | ".join(cells) + " |"
					changed += 1
	with open(path, "w", encoding="utf-8", newline="\n") as f:
		f.write("\n".join(lines))
	print(f"{changed} hash(es) written to assets/ASSETS.md")


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
	ap.add_argument("--root", default=ROOT)
	ap.add_argument("--zip", help="also audit this built extension zip")
	ap.add_argument("--release", action="store_true", help="strict: WAITING counts as FAIL, version must match CHANGELOG")
	ap.add_argument("--skip-headers", action="store_true", help="skip the SPDX check (before add_spdx_headers.py has run)")
	ap.add_argument("--write-hashes", action="store_true")
	args = ap.parse_args(argv)
	root = os.path.abspath(args.root)
	if args.write_hashes:
		write_hashes(root)
		return 0
	rep = Report(args.release)
	names, reader = None, None
	if args.zip:
		names, reader = check_zip(root, rep, args.zip)
	if not args.skip_headers:
		check_headers(root, rep)
	check_assets(root, rep, names, reader)
	check_credits(root, rep)
	check_hygiene(root, rep, names if names is not None else release_stage.expected_files(root))
	check_words(root, rep)
	check_waiting(root, rep)
	if args.release:
		check_version(root, rep)
	rep.print()
	return 1 if rep.failed() else 0


if __name__ == "__main__":
	sys.exit(main())
