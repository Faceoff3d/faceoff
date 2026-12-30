# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""`cli.py hair`: put hair on a session's head, or list the library (P7-04, P7-05). System Python; the work is done in
Blender (hair_headless.py) with the same functions the Hair panel calls, so the result is the same.

    python -I faceoff/cli.py hair --list [--kind scalp|beard|moustache|stubble|brows] [--who men|women] [--search word]
    python -I faceoff/cli.py hair --session <dir>/session.json --slot scalp --style short02 [--lift 2 --volume 1.1]
                                  [--colour dark_brown | --colour "#ff66aa"] [--root-shade 0.3] [--shine 0.3]
                                  [--match-hair on|off]
    python -I faceoff/cli.py hair --session <dir>/session.json --slot scalp --remove
    python -I faceoff/cli.py hair --session <dir>/session.json --slot scalp --lift 3        (change a style already there)
    python -I faceoff/cli.py hair --session <dir>/session.json --slot scalp --quality ps2 [--lod 1] [--make-lods]
                                  (game-ready hair: quality ps2, game or high; level of detail 0 closest to 2 a plain shell;
                                   --make-lods adds hidden export copies <object>_LOD0 .. _LOD2)
    python -I faceoff/cli.py hair --make buzz|fade|grow [--name ...] [--length --side --fade --direction --part --curl --clump --fullness ...]
    python -I faceoff/cli.py hair --session <dir>/session.json --make guides [--guides <curve object>] [--name ...]
                                  [--clump 0.5] [--density 1] [--reach mm] [--no-fill] [--colour ...] [--seed n]
                                  ("Use my guides": hair along the curves sculpted on the head in the session's .blend,
                                   put on the head; without --guides the only curve object is taken)
    python -I faceoff/cli.py hair --params rules.json [--name ...]
                                  (make a style of your own; no Blender needed. --params reads the rules from a file:
                                   a style's "generator" block, or a whole hair.json that has one. Same rules, same style)

Slots: scalp, beard, moustache (also stubble), brows. Colours: black dark_brown brown light_brown dark_blonde blonde
platinum auburn red grey white original, or #rrggbb.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_run  # noqa: E402

SLOTS = ("scalp", "beard", "moustache", "brows")
COLOURS = ("black", "dark_brown", "brown", "light_brown", "dark_blonde", "blonde", "platinum", "auburn", "red", "grey", "white",
           "original")


def add_arguments(sub):
	h = sub.add_parser("hair", help="put hair, a beard, a moustache or eyebrows on the head, or list the library")
	h.add_argument("--session")
	h.add_argument("--list", action="store_true", help="list the library (no session needed)")
	h.add_argument("--kind", help="with --list: only this kind (scalp, beard, moustache, stubble, brows)")
	h.add_argument("--who", choices=("all", "men", "women"), default="all", help="with --list: for men or for women")
	h.add_argument("--search", default="", help="with --list: a word of the name or tags")
	h.add_argument("--slot", choices=SLOTS)
	h.add_argument("--style", help="the style's id (see --list)")
	h.add_argument("--remove", action="store_true", help="take the style out of the slot")
	h.add_argument("--lift", type=float, help="millimetres along the scalp normal, -5 to 10")
	h.add_argument("--volume", type=float, help="the offset from the scalp as a factor, 0.8 to 1.3")
	h.add_argument("--colour", help="a colour name (" + ", ".join(COLOURS) + ") or #rrggbb")
	h.add_argument("--root-shade", type=float, help="0 to 1")
	h.add_argument("--shine", type=float, help="0 to 1")
	h.add_argument("--match-hair", choices=("on", "off"), help="beard, moustache and brows: use the hair's colour")
	h.add_argument("--quality", choices=("ps2", "game", "high"), help="game-ready hair: the quality preset")
	h.add_argument("--lod", type=int, choices=(0, 1, 2), help="level of detail: 0 closest, 2 a plain shell for far away")
	h.add_argument("--make-lods", action="store_true", help="add the three levels as hidden export copies")
	h.add_argument("--make", choices=("buzz", "fade", "grow", "guides"),
	               help="make a style of your own and save it in your hair folder; with --session and --slot it is also put on the head. guides: along the curves in the session's .blend (needs --session)")
	h.add_argument("--guides", help="with --make guides: the name of the curve object (not needed when there is only one)")
	h.add_argument("--reach", type=float, help="with --make guides: how far from a guide the scalp is filled, mm")
	h.add_argument("--no-fill", action="store_true", help="with --make guides: only your own strands, none between them")
	h.add_argument("--name", help="with --make: the style's name")
	h.add_argument("--length", type=float, help="with --make: hair length on top or of the beard, mm")
	h.add_argument("--side", type=float, help="with --make fade: length at the sides, mm")
	h.add_argument("--fade", type=float, help="with --make fade or beard: 0 low or small, 1 high or big")
	h.add_argument("--hairline", type=float, help="with --make buzz or fade: hairline raised by this share of the face height (0 to 0.12)")
	h.add_argument("--recession", type=float, help="with --make buzz or fade: temples receding, 0 to 1")
	h.add_argument("--density", type=float, help="with --make: 0.1 to 1")
	h.add_argument("--shape", choices=("chevron", "horseshoe", "pencil"), help="with --make moustache")
	h.add_argument("--seed", type=int, help="with --make: another number gives another speckle")
	h.add_argument("--direction", choices=("side", "back", "forward", "up"), help="with --make grow: how the hair is combed")
	h.add_argument("--part", type=float, help="with --make grow --direction side: where the part is, -1 (right) to 1 (left)")
	h.add_argument("--curl", type=float, help="with --make grow: 0 straight to 1 tight coils")
	h.add_argument("--clump", type=float, help="with --make grow: 0 narrow to 1 wide cards")
	h.add_argument("--fullness", type=float, help="with --make grow: 0 flat to 1 full (how far the hair stands off the head)")
	h.add_argument("--params", help="make a style from its rules in a JSON file (a generator block, or a hair.json with one)")


def parse_colour(text):
	"""(preset, rgb) for --colour: a name, or #rrggbb as a custom colour (sRGB 0..1)."""
	if text is None:
		return None, None
	t = text.strip().lower()
	m = re.fullmatch(r"#?([0-9a-f]{6})", t)
	if t.startswith("#") or (m and t not in COLOURS):
		if not m:
			sys.exit(f"--colour {text}: use a name ({', '.join(COLOURS)}) or #rrggbb")
		h = m.group(1)
		return "custom", [round(int(h[i:i + 2], 16) / 255.0, 4) for i in (0, 2, 4)]
	t = t.replace("-", "_").replace(" ", "_")
	if t not in COLOURS:
		sys.exit(f"--colour {text}: use a name ({', '.join(COLOURS)}) or #rrggbb")
	return t, None


def describe(entry):
	"""One line for the list: id, kind, who, length, texture, form, licence line."""
	import hair_library as HL
	t = entry.get("tags") or {}
	return "  ".join([f"{entry['id']:<22}", f"{entry.get('kind', ''):<9}", f"{t.get('gender', 'any'):<5}",
	                  f"{t.get('length', ''):<6}", f"{t.get('texture', ''):<8}", f"{t.get('form', 'none'):<9}", HL.licence_line(entry)])


def listing(a):
	import hair_library as HL
	found = HL.filtered(HL.entries(), kind=a.kind, gender=a.who, search=a.search)
	for e in found:
		print(describe(e))
	print(f"{len(found)} style" + ("" if len(found) == 1 else "s"))
	return found


def run(a, blender, read_session):
	if a.list:
		listing(a)
		return
	guides = None
	if a.make == "guides" and not a.params:
		# the guides are in the session's .blend: Blender reads them, makes the style and puts it on the head
		if not a.session:
			sys.exit("hair --make guides needs --session: the guides are read from its .blend")
		if a.slot not in (None, "scalp"):
			sys.exit("hair --make guides makes hair for the scalp slot")
		if a.style or a.remove:
			sys.exit("hair: use --make guides or --style / --remove, not both")
		a.slot = "scalp"
		rgb = parse_colour(a.colour)[1] if a.colour else None
		if a.colour and rgb is None:
			sys.exit("hair --make guides: give --colour as #rrggbb (the style's own colour)")
		spec = {"clump": a.clump, "density": a.density, "spread_mm": a.reach, "fill": not a.no_fill, "seed": a.seed, "colour": rgb}
		guides = {"object": a.guides, "name": a.name or "My guides", "spec": {k: v for k, v in spec.items() if v is not None}}
		a.colour = None
	elif a.make or a.params:
		import hair_make
		if a.params:
			try:
				with open(a.params, encoding="utf-8-sig") as f:     # Notepad may put a byte-order mark first
					rules = json.load(f)
			except (OSError, ValueError) as e:
				sys.exit(f"--params {a.params}: {e}")
			rules = rules.get("generator", rules) if isinstance(rules, dict) else rules
			name = a.name or os.path.splitext(os.path.basename(a.params))[0]
			try:
				sid = hair_make.make_from_params(rules, name)
			except ValueError as e:
				sys.exit(f"--params {a.params}: {e}")
		else:
			spec = {"kind": a.make, "length_mm": a.length, "side_mm": a.side, "fade": a.fade, "hairline_raise": a.hairline,
			        "recession": a.recession, "density": a.density, "shape": a.shape, "seed": a.seed,
			        "direction": a.direction, "part": a.part, "curl": a.curl, "clump": a.clump, "volume": a.fullness,
			        "colour": parse_colour(a.colour)[1] if a.colour and parse_colour(a.colour)[1] else None}
			name = a.name or hair_make.KINDS[a.make][0]
			sid = hair_make.make(spec, name)
		print(f"made {sid} ({name}) in {hair_make.L.user_dir()}")
		if not a.session:
			return
		if not a.slot:
			a.slot = "scalp"
		a.style = sid
	if not a.session:
		sys.exit("hair needs --session (or --list)")
	if not a.slot:
		sys.exit("hair needs --slot (scalp, beard, moustache or brows)")
	if not (guides or a.style or a.remove or any(v is not None for v in (a.lift, a.volume, a.colour, a.root_shade, a.shine, a.match_hair, a.quality, a.lod)) or a.make_lods):
		sys.exit("hair: nothing to do. Give --style, --remove, --lift, --volume, --colour, --root-shade, --shine, --match-hair, "
		         "--quality, --lod or --make-lods")
	if a.remove and a.style:
		sys.exit("hair: use --style or --remove, not both")
	sess = read_session(a.session)
	preset, rgb = parse_colour(a.colour)
	folder = os.path.dirname(os.path.abspath(a.session))
	job = {"session": os.path.abspath(a.session), "slot": a.slot, "style": a.style, "remove": a.remove, "lift": a.lift,
	       "volume": a.volume, "preset": preset, "rgb": rgb, "root_shade": a.root_shade, "shine": a.shine,
	       "match_hair": None if a.match_hair is None else a.match_hair == "on", "quality": a.quality, "lod": a.lod,
	       "make_lods": a.make_lods, "guides": guides}
	jp = os.path.join(folder, "hair_job.json")
	json.dump(job, open(jp, "w", encoding="utf-8"), indent=1)
	rp = os.path.join(folder, "hair_report.json")
	ok, text = blender_run.run(blender(), blender_run.blend_of(a.session, sess), os.path.join(HERE, "hair_headless.py"), jp,
	                           result_file=rp, log_path=os.path.join(folder, "hair_blender.log"))
	if not ok:
		print("FAILED: " + blender_run.reason(text) + chr(10) + chr(10).join(text.splitlines()[-20:]))
		sys.exit(1)
	rep = json.load(open(rp, encoding="utf-8"))
	if rep.get("error"):
		print("NOT DONE:", rep["error"])
		sys.exit(1)
	print(rep["text"])
