# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Build the Face-Off Blender extension and install it into Blender, enabled.

The zip is made from a staged copy of the faceoff folder (tools/release_stage.py: no caches, no unused vendored files,
plus LICENSE, CREDITS.md and licenses/), the same copy tools/build_release.py uses, so both make the same zip.

    python -I install_addon.py            build dist/faceoff-<version>.zip and install it
    python -I install_addon.py --build    only build the zip

Run it again after changing the code; Blender copies the files, so edits here reach Blender only on a
reinstall. Restart Blender (or Edit > Preferences > Add-ons > Refresh) afterwards.
"""
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tools"))
import release_stage  # noqa: E402
BLENDER = os.environ.get("BLENDER_EXE") or r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"


def run(args, factory=False):
	print(">", " ".join(args))
	# factory (the build): the user's own add-ons stay out of it. Never for the install, which writes their preferences.
	# Blender prints UTF-8; read with the console's code page, a path with other letters in it ended the script with
	# "charmap codec can't decode" and no zip was reported
	r = subprocess.run([BLENDER] + (["--factory-startup"] if factory else []) + ["--command", "extension"] + args,
	                   capture_output=True, encoding="utf-8", errors="replace")
	print(r.stdout.strip())
	if r.returncode != 0:
		print(r.stderr.strip())
		sys.exit(r.returncode)


def main():
	for stream in (sys.stdout, sys.stderr):
		stream.reconfigure(errors="replace")       # a letter the console cannot show must not stop the build
	if not os.path.exists(BLENDER):
		sys.exit("Blender not found: set BLENDER_EXE")
	dist = os.path.join(HERE, "dist")
	os.makedirs(dist, exist_ok=True)
	left = release_stage.placeholders(release_stage.read_manifest(HERE))
	if left:
		print("note: waiting for the owner, fine for a private install, a release build refuses:", "; ".join(left))
	stage = release_stage.stage(os.path.join(dist, "_stage"), HERE)
	run(["build", "--source-dir", stage, "--output-dir", dist], factory=True)
	zips = sorted(glob.glob(os.path.join(dist, "faceoff-*.zip")), key=os.path.getmtime)
	if not zips:
		sys.exit("No zip was built")
	print("built", zips[-1])
	if "--build" in sys.argv:
		return
	run(["install-file", "--repo", "user_default", "--enable", zips[-1]])
	print("Face-Off installed and enabled. In Blender: Shift Q, then A.")


if __name__ == "__main__":
	main()
