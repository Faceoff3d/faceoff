# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off command line (system Python). Fits a head mesh to photos with pins; made so scripts and AI assistants can run it,
look at the check pictures, add or move pins by pixel position, and hand the same session to the
Blender panel.

    python -I faceoff/cli.py fit   --blend <file.blend> --object <HeadMesh> --photos a.jpg b.png --out <dir>
    python -I faceoff/cli.py pin   --session <dir>/session.json --pin "<photo>:x,y>x,y" [--pin ...]
    python -I faceoff/cli.py solve --session <dir>/session.json [--rigidity 0.5] [--symmetry 1]
                                                      [--disable photo] [--enable photo] [--expression photo=on|off]
                                                      [--focal photo=28] [--clear-manual [photo ...]] [--reset]
    python -I faceoff/cli.py check-photos <photos or folders> [--out dir]      (photo checker, P6-01)
    python -I faceoff/cli.py snapshot save|list|restore|rename|delete|compare --session <dir>/session.json   (P6-03)
    python -I faceoff/cli.py batch --in <folder of characters> --out <folder> [--jobs N] [--texture] [--game-texture SIZE] [--export PRESET] [--resume] [--force]   (P6-04)
    python -I faceoff/cli.py request-views --session <dir>/session.json [--anchors "one line about the person"] [--name Name]   (P6-02)
    python -I faceoff/cli.py add-generated --session <dir>/session.json <pictures>                                          (P6-02)
    python -I faceoff/cli.py anim ... / video ...                      (animation and video: see anim_cli.py, video_cli.py)
    python -I faceoff/cli.py hair --list / hair --session ... --slot scalp --style short02      (hair: see hair_cli.py)  # P7 hair
  add --texture to fit, pin or solve to also bake the head texture from the photos (new PNG in <dir>)
  texture options and the game-texture, prepare-repaint, use-texture and extra-maps commands: see cli_texture.py
  add --expressions fit|restore|learn|forget to rebuild the ARKit shapes for the fitted face, put the originals
  back, learn from the expression photos or remove what was learnt (check picture <dir>/expressions_check.png)
  add --set KEY=VALUE ... to fit, pin or solve for any other setting (outline_strength=1 hair_mm=8 region_ears=2;
  docs/fit.md lists them) and --hint photo=front|left|back|right to say from where a photo without a face was taken
  add --guess-start to fit or solve to set the starting-shape sliders of a built-in head from the photos first, or
  --start SLIDER=VALUE ... to set some yourself (age=0.5 jaw_wider=-0.3; an unknown name lists them all); the fit is
  then made from that starting shape, pins kept (P2-05)
    python -I faceoff/cli.py hints --session <dir>/session.json        (prints where a hand pin would help most)
    python -I faceoff/cli.py open  --session <dir>/session.json        (opens the Blender panel)
    python -I faceoff/cli.py show  --session <dir>/session.json        (prints the report again)

After every fit, pin or solve, look at <dir>/check_<photo>.jpg: the photo with the fitted mesh drawn over
it (thin lines), every pin (green = automatic, red = by hand) with a yellow line to where its mesh point
is now, and beside it the character rendered through the same camera. Pixel positions in --pin are in
the ORIGINAL photo's pixels; check pictures are scaled, and their scale is printed and drawn in the corner.
A pin "photo:x1,y1>x2,y2" means: the mesh point now drawn at (x1, y1) belongs at (x2, y2).
"""
import argparse
import json
import os
import subprocess
import sys

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_run  # noqa: E402
import cli_texture as T  # noqa: E402
import hints as HI  # noqa: E402
import session_format as F  # noqa: E402
BLENDER = [os.environ.get("BLENDER_EXE", ""), r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"]


def blender():
	for c in BLENDER:
		if c and os.path.exists(c):
			return c
	sys.exit("Blender not found: set BLENDER_EXE")


def run_job(blend, job):
	out = job["out"]
	os.makedirs(out, exist_ok=True)
	jp = os.path.join(out, "job.json")
	json.dump(job, open(jp, "w", encoding="utf-8"), indent=1)
	log = os.path.join(out, "blender.log")
	result = os.path.join(out, "texture_out_report.json" if job.get("only") == "texture_out" else "report.json")
	ok, text = blender_run.run(blender(), blend, os.path.join(HERE, "headless.py"), jp, result_file=result, log_path=log)
	for line in text.splitlines():
		if line.startswith("[faceoff]"):
			print(line)
	if not ok:
		print("FAILED:", blender_run.reason(text))
		print("end of", log)
		print(chr(10).join(text.splitlines()[-25:]))
		sys.exit(1)
	return json.load(open(os.path.join(out, "texture_out_report.json" if job.get("only") == "texture_out" else "report.json")))


def draw_checks(out, max_side=900):
	"""check_<photo>.jpg: the photo with mesh and pins drawn on it, beside the matched render."""
	made = []
	for fn in sorted(os.listdir(out)):
		if not (fn.startswith("overlay_") and fn.endswith(".json")):
			continue
		d = json.load(open(os.path.join(out, fn)))
		im = Image.open(d["path"]).convert("RGB")
		w, h = im.size
		s = min(1.0, max_side / max(w, h))
		im = im.resize((int(w * s), int(h * s)))
		over = im.copy()
		dr = ImageDraw.Draw(over, "RGBA")
		for x1, y1, x2, y2 in d["lines"]:
			dr.line((x1 * s, y1 * s, x2 * s, y2 * s), fill=(80, 200, 255, 110), width=1)
		for p in d["pins"]:
			tx, ty = p["target"][0] * s, p["target"][1] * s
			nx, ny = p["now"][0] * s, p["now"][1] * s
			manual = p["kind"] == "manual"
			if manual or (abs(tx - nx) + abs(ty - ny)) > 3:
				dr.line((tx, ty, nx, ny), fill=(255, 230, 0, 255), width=2 if manual else 1)
			r = 5 if manual else 1.5
			dr.rectangle((tx - r, ty - r, tx + r, ty + r), fill=(255, 40, 40, 255) if manual else (40, 255, 90, 200))
		draw_better_fit(dr, d, s)
		dr.rectangle((0, 0, 250, 16), fill=(0, 0, 0, 160))
		dr.text((4, 2), f"{d['name']}  scale {s:.3f}  original {w}x{h}", fill=(255, 255, 255, 255))
		tiles = [im, over]
		mp = os.path.join(out, f"match_{d['name']}.png")
		if os.path.exists(mp):
			tiles.append(Image.open(mp).convert("RGB").resize(im.size))
		sheet = Image.new("RGB", (sum(t.width for t in tiles), im.height))
		x = 0
		for t in tiles:
			sheet.paste(t, (x, 0))
			x += t.width
		path = os.path.join(out, f"check_{d['name']}.jpg")
		sheet.save(path, quality=88)
		made.append((d["name"], path, s))
	draw_hint_pictures(out, max_side)          # P2-03b: hints_<photo>.jpg
	return made


def draw_better_fit(dr, d, s):
	"""What the Better fit features add to a check picture (fit_extras.overlay; all in the photo's own pixels):
	"outline"       [[x, y, kind], ...]       the photo's own outline: orange on skin, yellow on hair
	"outline_pull"  [[x1, y1, x2, y2], ...]   from a rim vertex of the mesh to where the outline wants it: pink
	"hints"         [{"at", "to", "label"}]   where a hand pin would help: a white ring at "to" and a line to it from "at" (the hint as a ready-made pin)"""
	for x, y, k in d.get("outline") or []:
		dr.rectangle((x * s - 1, y * s - 1, x * s + 1, y * s + 1), fill=(255, 140, 0, 255) if k == 3 else (255, 235, 60, 200))
	for x1, y1, x2, y2 in d.get("outline_pull") or []:
		dr.line((x1 * s, y1 * s, x2 * s, y2 * s), fill=(255, 60, 200, 255), width=2)
	for i, h in enumerate(d.get("hints") or []):
		ax, ay, tx, ty = h["at"][0] * s, h["at"][1] * s, h["to"][0] * s, h["to"][1] * s
		dr.line((ax, ay, tx, ty), fill=(255, 255, 255, 255), width=2)
		dr.ellipse((tx - 9, ty - 9, tx + 9, ty + 9), outline=(255, 255, 255, 255), width=2)
		dr.text((tx + 12, ty - 6), f"{h.get('n', i + 1)} {h.get('label', '')}".strip(), fill=(255, 255, 255, 255))


def parse_settings(pairs):
	"""--set KEY=VALUE ...: any setting of the session, held to its kind (true or false, or a number) and, for
	the Better fit settings, to its range. Exits with a plain message on a key Face-Off does not know."""
	out = {}
	for kv in pairs or []:
		if "=" not in kv:
			sys.exit(f"--set takes KEY=VALUE, not {kv!r}")
		k, val = kv.split("=", 1)
		k = k.strip().replace("-", "_")
		if k not in F.DEFAULT_SETTINGS:
			sys.exit(f"--set: there is no setting {k!r}. Known: " + ", ".join(sorted(F.DEFAULT_SETTINGS)))
		if k in F.BOOL_SETTINGS:
			if val.lower() not in ("true", "false", "on", "off", "1", "0", "yes", "no"):
				sys.exit(f"--set {k}: true or false, not {val!r}")
			out[k] = val.lower() in ("true", "on", "1", "yes")
			continue
		try:
			x = float(val)
		except ValueError:
			sys.exit(f"--set {k}: a number, not {val!r}")
		lo, hi = F.P2_RANGES.get(k, (None, None))
		if lo is not None and not lo <= x <= hi:
			sys.exit(f"--set {k}: from {lo:g} to {hi:g}, not {val}")
		out[k] = int(x) if isinstance(F.DEFAULT_SETTINGS[k], int) and x == int(x) else x      # n_controls is a whole number
	return out


def parse_regions(pairs):
	"""--region NAME=TIMES ...  ->  {"region_NAME": times}: how stiff a part of the head is (P2-04), the same settings
	as --set region_NAME=TIMES. Exits with a plain message, and the list of parts, on a name Face-Off does not know."""
	known = sorted(k[len("region_"):] for k in F.P2_RANGES if k.startswith("region_"))
	out = {}
	for kv in pairs or []:
		name, _, val = kv.partition("=")
		name = name.strip().lower()
		if not val or name not in known:
			sys.exit(f"--region takes NAME=TIMES with a part of the head ({', '.join(known)}), not {kv!r}")
		out.update(parse_settings([f"region_{name}={val}"]))
	return out


DIRECTIONS = ("front", "left", "back", "right")


def parse_start(pairs):
	"""--start SLIDER=VALUE ...  ->  {slider: value}: the starting-shape sliders (P2-05b), each held to its range.
	Exits with a plain message, and the list of sliders, on a name Face-Off does not know."""
	import start_shape as SS
	out = {}
	for kv in pairs or []:
		if "=" not in kv:
			sys.exit(f"--start takes SLIDER=VALUE, not {kv!r}")
		k, val = kv.split("=", 1)
		k = k.strip().replace("-", "_")
		sl = SS.slider(k)
		if sl is None:
			sys.exit(f"--start: there is no starting-shape slider {k!r}. Known: " + ", ".join(x["name"] for x in SS.sliders()))
		try:
			x = float(val)
		except ValueError:
			sys.exit(f"--start {k}: a number, not {val!r}")
		if not sl["least"] <= x <= sl["most"]:
			sys.exit(f"--start {k}: from {sl['least']:g} to {sl['most']:g}, not {val}")
		out[k] = x
	return out


def parse_hints(pairs):
	"""--hint photo=front|left|back|right ...  ->  {photo: direction}"""
	out = {}
	for kv in pairs or []:
		name, _, way = kv.rpartition("=")
		if not name or way not in DIRECTIONS:
			sys.exit(f"--hint takes photo=front, left, back or right, not {kv!r}")
		out[name] = way
	return out


def print_hints(session):
	"""cli.py hints: the session's fit hints, each as the pin it proposes, in the form `cli.py pin --pin` takes."""
	s = read_session(session)
	sizes = {v["name"]: v["size"] for v in s["views"]}
	hints = s.get("hints") or []
	if not hints:
		print("no hints: fit first, or the fit needs none")
	for h in hints:
		print(f"{HI.pin_text(h, sizes.get(h['photo'], (1, 1)))}   {HI.miss_label(h)}")      # P2-03b


def draw_hint_pictures(out, max_side=900):
	"""hints_<photo>.jpg (P2-03b): the photo, the mesh faintly, and the hints that belong to it, each a ring at where the
	photo wants the point, a line from where the point is now, and its words; the hints of other photos are named at the
	bottom. One picture per photo that was fitted."""
	sp = os.path.join(out, "session.json")
	hints = (json.load(open(sp, encoding="utf-8")).get("hints") or []) if os.path.exists(sp) else []
	made = []
	for fn in sorted(os.listdir(out)):
		if not (fn.startswith("overlay_") and fn.endswith(".json")):
			continue
		d = json.load(open(os.path.join(out, fn)))
		im = Image.open(d["path"]).convert("RGB")
		w, h = im.size
		s = min(1.0, max_side / max(w, h))
		im = im.resize((int(w * s), int(h * s)))
		dr = ImageDraw.Draw(im, "RGBA")
		for x1, y1, x2, y2 in d["lines"]:
			dr.line((x1 * s, y1 * s, x2 * s, y2 * s), fill=(80, 200, 255, 70), width=1)
		other = []
		for n, hint in enumerate(hints, 1):
			if hint["photo"] != d["name"]:
				other.append(f"{n} {HI.miss_label(hint)} (on {hint['photo']})")
				continue
			ax, ay = (hint["at"][0] * w + w / 2) * s, (hint["at"][1] * w + h / 2) * s
			tx, ty = (hint["to"][0] * w + w / 2) * s, (hint["to"][1] * w + h / 2) * s
			dr.line((ax, ay, tx, ty), fill=(255, 255, 255, 230), width=2)
			dr.ellipse((ax - 3, ay - 3, ax + 3, ay + 3), fill=(255, 255, 255, 230))
			for r, col in ((16, (0, 0, 0, 200)), (14, (255, 255, 255, 255))):
				dr.ellipse((tx - r, ty - r, tx + r, ty + r), outline=col, width=2)
			text = f"{n}  {HI.miss_label(hint)}"
			dr.rectangle((tx + 18, ty - 9, tx + 24 + 6.2 * len(text), ty + 7), fill=(0, 0, 0, 170))
			dr.text((tx + 21, ty - 7), text, fill=(255, 255, 255, 255))
		notes = other or ([] if any(x["photo"] == d["name"] for x in hints) else ["no hint on this photo"])
		for k, line in enumerate(notes):
			y = im.height - 16 * (k + 1)
			dr.rectangle((0, y, 8 + 6.2 * len(line), y + 16), fill=(0, 0, 0, 170))
			dr.text((4, y + 2), line, fill=(255, 255, 255, 255))
		path = os.path.join(out, f"hints_{d['name']}.jpg")
		im.save(path, quality=88)
		made.append(path)
	return made


def print_report(rep, checks):
	if not rep.get("ok"):
		print("NOT SOLVED:", rep.get("why"))
	else:
		print(f"shape moved {rep['offset_mean_mm']:.1f} mm on average, {rep['offset_max_mm']:.1f} mm at most")
		m = rep.get("metrics")
		if m:
			print(f"faces turned inside out: {m['inside_out']}, bent past 60 degrees: {m['bent']}")
		print(f"{'photo':28} {'rms px':>7} {'max px':>7} {'pins':>5} {'hand':>5} {'focal35':>8}")
		for name, v in rep["views_px"].items():
			rms, most = ("-" if x is None else f"{x:.1f}" for x in (v["rms_px"], v["max_px"]))     # no pins: no miss
			print(f"{name:28} {rms:>7} {most:>7} {v['pins_used']:5d} {v['manual_pins']:5d} {str(v['focal_35mm']):>8}"
			      + (f"   outline {v['outline_px']:.1f} px" if v.get("outline_px") is not None else ""))
	if rep.get("ok") and rep.get("session") and os.path.exists(rep["session"]):      # P2-03b: the next pins, as `pin --pin` takes them
		sizes_hints = json.load(open(rep["session"], encoding="utf-8"))
		sizes = {v["name"]: v["size"] for v in sizes_hints.get("views") or []}
		for n, h in enumerate(sizes_hints.get("hints") or [], 1):
			print(f"hint {n}: {HI.pin_text(h, sizes.get(h['photo'], (1, 1)))}   {HI.miss_label(h)}")
	for p in rep.get("photos", []):
		flags = []
		if not p["found"]:
			flags.append("no face found automatically (needs 6+ hand pins)")
		if not p["enabled"]:
			flags.append("switched off")
		if p["use_expression"]:
			flags.append("expression allowed")
		if not p["has_camera"]:
			flags.append("no camera yet")
		if flags:
			print(f"  {p['name']}: " + "; ".join(flags))
	for n in rep.get("notes", []):
		print("  note:", n)
	for name, path, s in checks:
		print(f"check picture: {path}  (scale {s:.3f})")
	print("session:", rep.get("session"))
	print("blend:  ", rep.get("blend"))


def read_session(path):
	"""The session file, brought up to the current format in memory (Blender rewrites the file when it saves)."""
	try:
		s, notes = F.load_file(path)
	except (OSError, F.SessionError) as e:
		sys.exit(f"cannot use {path}: {e}")
	for n in notes:
		print("older session:", n)
	return s


def session_job(a):
	s = read_session(a.session)
	return s, {"out": os.path.dirname(os.path.abspath(a.session)), "session": os.path.abspath(a.session),
	           "render": not a.no_render}


# the commands that workflow_cli.py runs: listed here so that `cli.py --help` shows every command
WORKFLOW_COMMANDS = (
	("check-photos", "look at photos before fitting: blur, size, light, hood, smile, copies, missing angles (photo checker)"),
	("snapshot", "save, list, restore, rename, delete and compare named versions of a fit: snapshot save|list|restore|rename|delete|compare"),
	("batch", "fit many characters from folders without supervision: batch --in <folder> --out <folder> [--texture] [--game-texture SIZE] [--export PRESET]"),
	("request-views", "write a folder that asks for the head angles the photos lack (Face-Off never contacts an image service)"),
	("add-generated", "add pictures made from that request as low-weight generated views"),
)


def pair(text, option, kind=None):
	"""("photo", "value") from "photo=value", for --expression, --focal and --auto-focal. `kind` names the choices
	("on or off") or is "number". Anything else ends with a sentence, not with Python's ValueError."""
	name, eq, value = str(text).rpartition("=")
	if not eq or not name:
		sys.exit(f"{option}: '{text}' is not <photo>=<value>")
	if kind == "number":
		try:
			value = float(value)
		except ValueError:
			value = float("nan")
		if not (value == value and 0 < value < float("inf")):
			sys.exit(f"{option}: '{text}' needs a number above 0 after the = sign")
	else:
		value = value.strip().lower()
		if value not in ("on", "off"):
			sys.exit(f"{option}: '{text}' needs on or off after the = sign")
	return name, value


def parse_pin(spec):
	"""{"view", "at", "to"} from "photo:x1,y1>x2,y2" (original photo pixels), or a sentence saying what is wrong."""
	try:
		view, rest = spec.rsplit(":", 1)
		at, to = ([float(x) for x in part.split(",")] for part in rest.split(">"))
		if not view or len(at) != 2 or len(to) != 2 or not all(c == c and abs(c) != float("inf") for c in at + to):
			raise ValueError(spec)
	except ValueError:
		sys.exit(f"--pin: '{spec}' is not \"<photo>:x1,y1>x2,y2\" (pixel positions in the original photo)")
	return {"view": view, "at": at, "to": to}


def main():
	try:
		return _main()
	except OSError as e:                  # say it plainly: not Python's repr, which doubles every backslash in a path
		sys.exit(f"{e.strerror or e}" + (f": {e.filename}" if e.filename else ""))


def _main():
	for stream in (sys.stdout, sys.stderr):        # a pipe on Windows is cp1252 and cannot print an Arabic file name
		try:
			stream.reconfigure(encoding="utf-8", errors="replace")
		except (AttributeError, ValueError):
			pass
	if len(sys.argv) > 1 and sys.argv[1] in dict(WORKFLOW_COMMANDS):      # P6-01, 03, 04: workflow_cli.py
		import workflow_cli
		return workflow_cli.main(sys.argv[1:])
	ap = argparse.ArgumentParser(description="Face-Off: fit a head mesh to photos with pins. Every command takes --help.")
	sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")
	for name, text in WORKFLOW_COMMANDS:          # shown in --help; run by workflow_cli.py before the parser sees them
		sub.add_parser(name, help=text, add_help=False)
	f = sub.add_parser("fit", help="fit a head mesh to photos (finds the faces, places pins, solves, writes check pictures)")
	f.add_argument("--blend", required=True)
	f.add_argument("--object", required=True)
	f.add_argument("--photos", nargs="+", required=True)
	f.add_argument("--out", required=True)
	f.add_argument("--followers", nargs="*")
	f.add_argument("--mediapipe-model")
	f.add_argument("--expression", nargs="*", default=[], help="photo=on: the photo shows an expression (what the photo checker advises for a smile)")
	p = sub.add_parser("pin", help="add or move pins by pixel position and fit again")
	p.add_argument("--pin", action="append", required=True, help='"photo:x1,y1>x2,y2" in original photo pixels')
	s = sub.add_parser("solve", help="fit again with other settings, photos switched on or off, stiffness, focal length")
	s.add_argument("--disable", nargs="*", default=[])
	s.add_argument("--enable", nargs="*", default=[])
	s.add_argument("--expression", nargs="*", default=[], help="photo=on or photo=off")
	s.add_argument("--focal", nargs="*", default=[], help="photo=35mm-equivalent focal length")
	s.add_argument("--auto-focal", nargs="*", default=[], help="photo=on or photo=off")
	s.add_argument("--clear-manual", nargs="*")
	s.add_argument("--reset", action="store_true")
	s.add_argument("--pose-only", action="store_true")
	import anim_cli                                  # P4-05: cli.py anim --load / --save
	anim_cli.add_arguments(sub)
	import video_cli                                 # P4-04: cli.py video --video clip.mp4
	video_cli.add_arguments(sub)
	import hair_cli                                  # P7 hair: cli.py hair
	hair_cli.add_arguments(sub)                      # P7 hair
	import rig_cli                                   # P8: cli.py rig, check-godot, check-fbx
	rig_cli.add_arguments(sub)
	o = sub.add_parser("open", help="open the session in Blender with the Face-Off panel")
	sh = sub.add_parser("show", help="print the report of the last fit again")
	hi = sub.add_parser("hints", help="print where a hand pin would help most, as pins that `pin --pin` takes (Better fit)")
	for q in (p, s, o, sh, hi, *T.add_commands(sub)):
		q.add_argument("--session", required=True)
	for q in (f, s):                                     # P2-05b: the starting shape of a built-in head
		q.add_argument("--start", nargs="*", default=None, metavar="SLIDER=VALUE",
		               help="starting-shape sliders, e.g. age=0.5 jaw_wider=-0.3; --start alone puts every slider back to 0")
		q.add_argument("--face", choices=("standard", "broad"),
		               help="the face to start from: standard, or broad (a big, broad face; the male head only)")
		q.add_argument("--guess-start", action="store_true",
		               help="set the starting-shape sliders from the photos first (Guess from photos), then fit")
	for q in (f, p, s):
		q.add_argument("--rigidity", type=float)
		q.add_argument("--symmetry", type=float)
		q.add_argument("--auto-weight", type=float)
		q.add_argument("--manual-weight", type=float)
		q.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
		               help="any other setting, e.g. outline_strength=1 hair_mm=8 region_ears=2 single_photo=off (docs/fit.md)")
		q.add_argument("--region", nargs="*", default=[], metavar="NAME=TIMES",
		               help="how stiff a part of the head is, 0.25 to 10 (1 as it comes), e.g. ears=3 nose=0.5")
		q.add_argument("--hint", nargs="*", default=[], metavar="PHOTO=DIRECTION",
		               help="from where a photo without a face was taken: photo=front, left, back or right")
		q.add_argument("--no-render", action="store_true")
		q.add_argument("--texture", action="store_true", help="also bake the head texture from the photos")
		q.add_argument("--texture-photos", nargs="*", help="photos to use for the texture (default: all without an expression)")
		T.add_bake_arguments(q)
		q.add_argument("--expressions", choices=("fit", "restore", "learn", "forget"),
		               help="fit: rebuild the ARKit shapes for the fitted face; restore: the originals; "
		                    "learn: from the expression photos; forget: remove what was learnt")
	import export_cli                                  # P5 export
	export_cli.add_arguments(sub)
	a = ap.parse_args()
	if a.cmd in T.COMMANDS:
		T.run(a, read_session, run_job)
		return
	if a.cmd in ("export", "check"):                 # P5
		sys.exit(export_cli.run(a, blender(), read_session))

	if a.cmd == "anim":
		anim_cli.run(a, blender, read_session)
		return
	if a.cmd == "video":
		video_cli.run(a, blender, read_session)
		return
	if a.cmd == "hair":                              # P7 hair
		hair_cli.run(a, blender, read_session)
		return
	if a.cmd in rig_cli.COMMANDS:
		rig_cli.run(a, blender, read_session)
		return
	if a.cmd == "hints":
		print_hints(a.session)
		return
	if a.cmd == "show":
		out = os.path.dirname(os.path.abspath(a.session))
		print_report(json.load(open(os.path.join(out, "report.json"))), draw_checks(out))
		return
	if a.cmd == "open":
		sess = read_session(a.session)
		subprocess.Popen([blender(), blender_run.blend_of(a.session, sess), "--python", os.path.join(HERE, "open_ui.py"), "--", os.path.abspath(a.session)])
		print("opened Blender with the Face-Off panel (3D view, press N, tab Face-Off)")
		return

	settings = {k: v for k, v in (("rigidity", a.rigidity), ("symmetry", a.symmetry), ("auto_weight", a.auto_weight),
	                              ("manual_weight", a.manual_weight)) if v is not None}
	settings.update(parse_settings(a.set))               # P2-00: --set KEY=VALUE
	settings.update(parse_regions(a.region))             # P2-04: --region name=times
	hints = parse_hints(a.hint)                          # P2-00: --hint photo=direction
	if a.cmd == "fit":
		out = os.path.abspath(a.out)
		job = {"out": out, "object": a.object, "photos": [os.path.abspath(x) for x in a.photos], "render": not a.no_render,
		       "followers": a.followers, "mediapipe_model": a.mediapipe_model, "settings": settings}
		sp = os.path.join(out, "session.json")
		if os.path.exists(sp):
			job["session"] = sp
		blend = os.path.abspath(a.blend)
		views = {}
		for kv in a.expression:
			n, val = pair(kv, "--expression")
			views.setdefault(n, {})["use_expression"] = val == "on"
		if views:
			job["views"] = views
	else:
		sess, job = session_job(a)
		job["settings"] = settings
		blend = blender_run.blend_of(a.session, sess)
		if a.cmd == "pin":
			job["pins"] = [parse_pin(spec) for spec in a.pin]
		else:
			views = {}
			for n in a.disable:
				views.setdefault(n, {})["enabled"] = False
			for n in a.enable:
				views.setdefault(n, {})["enabled"] = True
			for kv in a.expression:
				n, val = pair(kv, "--expression")
				views.setdefault(n, {})["use_expression"] = val == "on"
			for kv in a.auto_focal:
				n, val = pair(kv, "--auto-focal")
				views.setdefault(n, {})["auto_focal"] = val == "on"
			for kv in a.focal:
				n, val = pair(kv, "--focal", "number")
				views.setdefault(n, {})["focal_35mm"] = val
			job["views"] = views
			if a.clear_manual is not None:
				job["clear_manual"] = a.clear_manual or True
			job["reset"] = a.reset
			job["pose_only"] = a.pose_only
	if hints:
		job["hints"] = hints
	if a.cmd in ("fit", "solve"):                        # P2-05b: --start slider=value, --guess-start
		if a.start is not None:
			job["start"] = parse_start(a.start)
		if a.face:
			job["face"] = "" if a.face == "standard" else a.face
		if a.guess_start:
			job["guess_start"] = True
	if a.texture:
		job["texture"] = dict({"views": a.texture_photos} if a.texture_photos else {}, **T.bake_options(a)) or True
	if a.expressions:
		job["expressions"] = a.expressions
	rep = run_job(blend, job)
	print_report(rep, draw_checks(job["out"]))
	if rep.get("start"):                                 # P2-05b
		st = rep["start"]
		vals = ", ".join(f"{k} {v:+.2f}" for k, v in st["values"].items()) or "the plain head"
		print(f"starting shape{' (guessed from the photos)' if st.get('guessed') else ''}: {vals}")
	if rep.get("expressions"):
		for line in rep["expressions"].get("lines", []):
			print("expressions:", line)
	if rep.get("texture"):
		t = rep["texture"]
		print(f"texture: {t['out']}  ({t.get('covered_by_photos_pct', t['covered_pct'])}% of the head skin from photos; shares "
		      + ", ".join(f"{v['name']} {v['share_pct']}%" for v in t["views"]) + ")")


if __name__ == "__main__":
	main()
