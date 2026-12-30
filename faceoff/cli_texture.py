# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off command line, the texture part (system Python). cli.py calls into this module:

  with fit, pin or solve (which take --texture):
    --texture-quality raw|clean     the plain projection, or the clean texture (the default)
    --texture-mask on|off           skin masks: leave hair, clothes and background out
    --remove-lighting 0..1          how much of the photos' lighting is taken out
    --fill off|nearby|mirror|base   what to put where no photo sees the skin
    --texture-size 2048 or 4096x2048   any width and height from 256 to 8192
    --uv-layout own|spherical|butterfly|maxface

  commands of their own, on a session whose texture is made:
    python -I faceoff/cli.py game-texture    --session <dir>/session.json [--size 1024] [--shading 0.3] [--sharpen 0.3] [--palette 256]
    python -I faceoff/cli.py prepare-repaint --session <dir>/session.json [--out <dir>/repaint]
    python -I faceoff/cli.py use-texture     --session <dir>/session.json --image <picture.png>
    python -I faceoff/cli.py extra-maps      --session <dir>/session.json [--strength 0.4]
"""
import json
import os
import sys

import blender_run

COMMANDS = ("game-texture", "prepare-repaint", "use-texture", "extra-maps")
LAYOUTS = ("own", "spherical", "butterfly", "maxface")
try:
	from texture_settings import MIN_SIZE, MAX_SIZE       # one range for the panel, the session and the command line
except ImportError:
	MIN_SIZE, MAX_SIZE = 256, 8192


def parse_size(text):
	"""'2048' or '4096x2048' as [width, height]; each from 256 to 8192."""
	parts = str(text).lower().split("x")
	try:
		w, h = int(parts[0]), int(parts[-1])
	except ValueError:
		sys.exit(f"--texture-size: '{text}' is not a size (use 2048 or 4096x2048)")
	if len(parts) > 2 or not (MIN_SIZE <= w <= MAX_SIZE and MIN_SIZE <= h <= MAX_SIZE):
		sys.exit(f"--texture-size: width and height must each be from {MIN_SIZE} to {MAX_SIZE}")
	return [w, h]


def add_bake_arguments(parser):
	"""The texture options of fit, pin and solve."""
	parser.add_argument("--texture-quality", choices=("raw", "clean"), help="raw: the plain projection; clean: masks, lighting removed, gaps filled")
	parser.add_argument("--texture-mask", choices=("on", "off"), help="skin masks: leave hair, clothes and background out of the skin")
	parser.add_argument("--remove-lighting", type=float, help="0 to 1: how much of the photos' lighting is taken out")
	parser.add_argument("--fill", choices=("off", "nearby", "mirror", "base"), help="what to put where no photo sees the skin")
	parser.add_argument("--texture-size", help="2048 or 4096x2048: width and height, each 256 to 8192")
	parser.add_argument("--uv-layout", choices=LAYOUTS, help="bake into the mesh's own UVs (default) or a Face-Off layout")


def bake_options(a):
	"""The bake_texture() options the arguments ask for (an empty dictionary when none was given)."""
	opt = {}
	q = {}
	if a.texture_quality:
		q["preset"] = a.texture_quality
	if a.texture_mask:
		q["skin_only"] = a.texture_mask == "on"
	if a.remove_lighting is not None:
		if a.remove_lighting != a.remove_lighting:        # nan compares unequal to itself, and passed min and max untouched
			sys.exit("--remove-lighting: needs a number from 0 to 1")
		q["delight"] = min(max(a.remove_lighting, 0.0), 1.0)
	if a.fill:
		q["fill_mode"] = a.fill
	if q:
		opt["quality"] = q if len(q) > 1 or "preset" not in q else q["preset"]
	if a.texture_size:
		opt["size"] = parse_size(a.texture_size)
	if a.uv_layout:
		opt["uv_layout"] = a.uv_layout
	return opt


def add_commands(sub):
	"""The commands that work on a made texture. Returns their parsers (cli.py adds --session to each)."""
	g = sub.add_parser("game-texture", help="a game texture from the made texture")
	g.add_argument("--size", type=int, default=1024, choices=(256, 512, 1024, 2048))
	g.add_argument("--shading", type=float, default=0.3, help="0 to 1: painted shading")
	g.add_argument("--sharpen", type=float, default=0.3)
	g.add_argument("--palette", type=int, default=0, choices=(0, 256), help="256 for a palette look")
	r = sub.add_parser("prepare-repaint", help="write the hand-off folder for a repaint outside Face-Off")
	r.add_argument("--out", help="folder (default: <session folder>/repaint)")
	u = sub.add_parser("use-texture", help="show a picture on a copy of the head's material")
	u.add_argument("--image", required=True)
	e = sub.add_parser("extra-maps", help="normal and roughness maps for the made texture")
	e.add_argument("--strength", type=float, default=0.4)
	return [g, r, u, e]


def run(a, read_session, run_job):
	"""Run one of COMMANDS through Blender (headless.py) and print what was written."""
	sess = read_session(a.session)
	out = os.path.dirname(os.path.abspath(a.session))
	if a.cmd == "game-texture":
		act = {"do": "game_texture", "size": a.size, "shading": a.shading, "sharpen": a.sharpen, "palette": a.palette}
	elif a.cmd == "prepare-repaint":
		act = {"do": "prepare_repaint", "out_dir": os.path.abspath(a.out or os.path.join(out, "repaint"))}
	elif a.cmd == "use-texture":
		act = {"do": "use_texture", "png": os.path.abspath(a.image)}
	else:
		act = {"do": "extra_maps", "strength": a.strength}
	rep = run_job(blender_run.blend_of(a.session, sess), {"out": out, "session": os.path.abspath(a.session), "only": "texture_out", "texture_out": [act]})
	for r in rep.get("texture_out") or []:
		print(json.dumps(r, indent=1))
	return rep
