# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Build a Face-Off release zip, check it and write what a release needs (P11-04).

    python -I tools/build_release.py --dry-run      every check that needs no Blender; writes to dist/_dryrun (safe)
    python -I tools/build_release.py                a developer build: warns about owner placeholders, builds the zip
    python -I tools/build_release.py --release      strict: the tree must be clean, tests pass, no placeholders,
                                                    version agrees with CHANGELOG.md, the audit has no FAIL or WAITING

Stages run in order and stop at the first failure, each printing PASS, FAIL, SKIP or NOTE:
  1 tree      git working tree clean (release only)
  2 version   manifest version is a semantic version; with --release it is the newest numbered CHANGELOG section
  3 owner     the manifest still holds an owner placeholder (a NOTE; a FAIL with --release)
  4 tests     python -I tests/run_tests.py (release only; --skip-tests to leave out)
  5 docs      tools/docs_build.py --check and tools/docs_check.py
  6 audit     tools/licence_audit.py on the tree
  7 stage     the folder the zip is made from (tools/release_stage.py, shared with install_addon.py)
  8 validate  blender --command extension validate (needs Blender; not in --dry-run)
  9 build     blender --command extension build (needs Blender; not in --dry-run)
 10 zip       tools/licence_audit.py --zip on the result, zip size at most 400 MB (owner, 14 December 2026)
 11 notes     dist/SHA256SUMS.txt and dist/release_notes.md (changelog section, format numbers, sizes)

Never touches the owner's Blender profile: `extension validate` and `build` only read the stage and write into dist/.
Nothing is downloaded, uploaded or installed. Environment: BLENDER_EXE overrides the Blender path.
--version-override X (tests only) changes the version in the staged manifest and skips the CHANGELOG match.
"""
import argparse
import glob
import hashlib
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import release_stage  # noqa: E402

ROOT = release_stage.ROOT
BLENDER = os.environ.get("BLENDER_EXE") or r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"
MAX_ZIP_MB = 400
SEMVER = re.compile(r"^\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?(\+[0-9A-Za-z.]+)?$")


class Stop(Exception):
	pass


class Stages:
	def __init__(self):
		self.rows = []

	def add(self, name, result, text=""):
		self.rows.append((name, result, text))
		print(f"{result:5} {name:9} {text}")
		if result == "FAIL":
			raise Stop(name)


def run(cmd, cwd=ROOT):
	r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
	return r.returncode, (r.stdout or "") + (r.stderr or "")


def tail(text, n=6):
	return " | ".join(text.strip().splitlines()[-n:])


def stage_and_build(out_dir, version_override=None, blender=True, root=ROOT):
	"""Stage faceoff/ into out_dir/_stage/faceoff and, with blender=True, build the zip into out_dir. Returns
	(stage_folder, zip_path or None, message). install_addon.py uses this too, so both make the same zip."""
	stage = release_stage.stage(os.path.join(out_dir, "_stage"), root)
	if version_override:
		path = os.path.join(stage, "blender_manifest.toml")
		with open(path, encoding="utf-8") as f:
			text = f.read()
		with open(path, "w", encoding="utf-8", newline="\n") as f:
			f.write(re.sub(r'^version\s*=\s*"[^"]*"', f'version = "{version_override}"', text, count=1, flags=re.M))
	if not blender:
		return stage, None, "staged"
	if not os.path.exists(BLENDER):
		raise SystemExit(f"Blender not found at {BLENDER}: set BLENDER_EXE")
	# --factory-startup: without it this Blender loads the owner's own add-ons, which write into their profile
	code, text = run([BLENDER, "--factory-startup", "--command", "extension", "build", "--source-dir", stage,
	                  "--output-dir", out_dir], root)
	if code != 0:
		raise SystemExit("extension build failed:\n" + text)
	manifest = release_stage.read_manifest(root)
	version = version_override or manifest["version"]
	zips = sorted(glob.glob(os.path.join(out_dir, f"{manifest['id']}-{version}*.zip")), key=os.path.getmtime)
	if not zips:
		raise SystemExit("no zip was built:\n" + text)
	return stage, zips[-1], text.strip()


def main(argv=None):
	ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
	ap.add_argument("--release", action="store_true")
	ap.add_argument("--dry-run", action="store_true")
	ap.add_argument("--skip-tests", action="store_true")
	ap.add_argument("--allow-dirty", action="store_true", help="release only: build from a tree with uncommitted changes")
	ap.add_argument("--version-override")
	ap.add_argument("--out", help="output folder (default dist, or dist/_dryrun for --dry-run)")
	ap.add_argument("--root", default=ROOT)
	args = ap.parse_args(argv)
	root = os.path.abspath(args.root)
	out = os.path.abspath(args.out or os.path.join(root, "dist", "_dryrun" if args.dry_run else ""))
	os.makedirs(out, exist_ok=True)
	st = Stages()
	try:
		manifest = release_stage.read_manifest(root)
		version = args.version_override or manifest["version"]

		# 1 tree
		if args.release and not args.allow_dirty and not args.version_override:
			code, text = run(["git", "status", "--porcelain"], root)
			st.add("tree", "PASS" if code == 0 and not text.strip() else "FAIL", "clean" if not text.strip() else "uncommitted changes:\n" + text[:400])
		else:
			st.add("tree", "SKIP", "only checked with --release")

		# 2 version
		if not SEMVER.match(version):
			st.add("version", "FAIL", f"{version!r} is not a semantic version")
		numbered = [v for v, _d in release_stage.changelog_versions(root) if v[0].isdigit()]
		if args.release and not args.version_override:
			ok = bool(numbered) and numbered[0] == version
			st.add("version", "PASS" if ok else "FAIL", f"manifest {version}, newest CHANGELOG section {numbered[:1]}")
		else:
			st.add("version", "PASS", f"{version} (CHANGELOG match only checked with --release)")

		# 3 owner placeholders
		left = release_stage.placeholders(manifest)
		if left:
			st.add("owner", "FAIL" if args.release else "NOTE", "waiting for the owner: " + "; ".join(left))
		else:
			st.add("owner", "PASS", "no placeholders in the manifest")

		# 4 tests
		if args.release and not args.skip_tests and not args.dry_run:
			code, text = run([sys.executable, "-I", os.path.join(root, "tests", "run_tests.py")], root)
			st.add("tests", "PASS" if code == 0 else "FAIL", tail(text))
		else:
			st.add("tests", "SKIP", "release builds run tests/run_tests.py (not in --dry-run)")

		# 5 docs
		for tool, flags in (("docs_build.py", ["--check"]), ("docs_check.py", [])):
			path = os.path.join(root, "tools", tool)
			if not os.path.isfile(path):
				st.add("docs", "SKIP", f"{tool} not found")
				continue
			code, text = run([sys.executable, "-I", path, "--root", root] + flags, root)
			st.add("docs", "PASS" if code == 0 else "FAIL", f"{tool}: " + tail(text, 3))

		# 6 audit
		audit = [sys.executable, "-I", os.path.join(root, "tools", "licence_audit.py"), "--root", root]
		if args.release:
			audit.append("--release")
		else:
			audit.append("--skip-headers")
		code, text = run(audit, root)
		st.add("audit", "PASS" if code == 0 else "FAIL", tail(text, 12))

		# 7 stage (and 8, 9)
		stage_dir, zip_path, message = stage_and_build(out, args.version_override, blender=not args.dry_run, root=root)
		files = release_stage.expected_files(root)
		st.add("stage", "PASS", f"{len(files)} files in {stage_dir}")
		if args.dry_run:
			st.add("validate", "SKIP", "needs Blender (not in --dry-run)")
			st.add("build", "SKIP", "needs Blender (not in --dry-run)")
			st.add("zip", "SKIP", "no zip in --dry-run")
			st.add("notes", "PASS", write_notes(out, version, None, root, files, release=args.release))
			return 0
		code, text = run([BLENDER, "--factory-startup", "--command", "extension", "validate", stage_dir], root)
		st.add("validate", "PASS" if code == 0 else "FAIL", tail(text))
		st.add("build", "PASS", os.path.basename(zip_path))

		# 10 zip
		mb = os.path.getsize(zip_path) / 1e6
		if mb > MAX_ZIP_MB:
			st.add("zip", "FAIL", f"{mb:.1f} MB is over {MAX_ZIP_MB} MB")
		audit_zip = [sys.executable, "-I", os.path.join(root, "tools", "licence_audit.py"), "--root", root, "--zip", zip_path]
		audit_zip.append("--release" if args.release else "--skip-headers")
		code, text = run(audit_zip, root)
		st.add("zip", "PASS" if code == 0 else "FAIL", f"{mb:.1f} MB; " + tail(text, 8))

		# 11 notes
		st.add("notes", "PASS", write_notes(out, version, zip_path, root, files, release=args.release))
		return 0
	except Stop as e:
		print(f"\nStopped at stage '{e}'.")
		return 1


def changelog_section(text, version, release=False):
	"""The CHANGELOG section the notes quote. A developer build quotes "Unreleased" (what is new since the last
	version) when there is one, else the version's own section. A release quotes the version's own section: an
	"Unreleased" heading left above it (empty, or already holding the next version's first lines) used to be
	quoted instead, because it comes first in the file."""
	def find(heading):
		m = re.search(r"^##[ \t]+" + re.escape(heading) + r"(?![\w.]).*?(?=^##\s|\Z)", text, re.M | re.S)
		return m.group(0).strip() if m else ""
	first, second = (version, "Unreleased") if release else ("Unreleased", version)
	return find(first) or find(second)


def write_notes(out, version, zip_path, root, files, release=False):
	sys.path.insert(0, os.path.join(root, "faceoff"))
	try:
		import session_format
		fmt = session_format.CURRENT
	except Exception:
		fmt = "unknown"
	with open(os.path.join(root, "CHANGELOG.md"), encoding="utf-8") as f:
		section = changelog_section(f.read(), version, release)
	lines = [f"# Face-Off Character Creator {version}", "", section or "(no CHANGELOG section for this version)", "",
	         "## Numbers", "", f"- Session format: {fmt}", f"- Files in the zip: {len(files)}"]
	if zip_path:
		digest = hashlib.sha256(open(zip_path, "rb").read()).hexdigest()
		lines.append(f"- Zip: {os.path.basename(zip_path)}, {os.path.getsize(zip_path) / 1e6:.1f} MB, SHA-256 {digest}")
		with open(os.path.join(out, "SHA256SUMS.txt"), "w", encoding="utf-8", newline="\n") as f:
			f.write(f"{digest}  {os.path.basename(zip_path)}\n")
	lines += ["", "Install: Edit > Preferences > Get Extensions > Install from Disk, then restart Blender.",
	          "Needs a system Python with numpy, Pillow, scipy and mediapipe (the add-on's Check requirements button tests it)."]
	path = os.path.join(out, "release_notes.md")
	with open(path, "w", encoding="utf-8", newline="\n") as f:
		f.write("\n".join(lines) + "\n")
	return f"wrote {os.path.relpath(path, root) if path.startswith(root) else path}"


if __name__ == "__main__":
	sys.exit(main())
