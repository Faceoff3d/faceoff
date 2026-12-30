# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off batch fitting (P6-04). System Python, no Blender in this file.

    python -I faceoff/cli.py batch --in <folder> --out <folder> [--jobs N] [--texture] [--light] [--timeout S]
                                   [--resume] [--force] [--dated]
                                   [--game-texture 256|512|1024|2048] [--game-shading 0.3] [--game-sharpen 0.3]
                                   [--game-palette 0|256]
                                   [--export godot4|unreal5_fbx|unreal5_gltf|fbx_games|glb|obj|metahuman]

Every sub-folder of --in is one character: its photos (in a `photos` folder or straight in the folder) and an optional
`character.json`:

    {"head": "male" | "male_broad" | "female" | "<file.blend>",   which head to fit (default male; the blend needs "object" too)
     "object": "<head mesh name>",                 for a .blend of your own
     "followers": ["<mesh>", ...],                 parts that follow the head (default: found by position)
     "settings": {"rigidity": 1, "symmetry": 1, "auto_weight": 1, "manual_weight": 25},
     "texture": true,                              bake the texture (the command's --texture does it for all)
     "game_texture": 1024 | false | {"size": 1024, "shading": 0.3, "sharpen": 0.3, "palette": 0 | 256},
                                                   a game texture from the baked texture, as `cli.py game-texture`
                                                   makes it (implies "texture"); the command's --game-texture does
                                                   it for all, and this overrides it (false: none for this character)
     "export": "godot4" | false,                   write the head for a game engine, as `cli.py export --preset` does, into
                                                   <out>/<character>/export; overrides the command's --export
     "pins": [{"view": "<photo name>", "at": [x, y], "to": [x, y]}]}     hand pins, in photo pixels

For each character the worker (this file run as `batch.py item ...`) checks the photos (checker.py), fits (cli.py fit),
adds the hand pins, makes the texture if asked, then the game texture if asked (cli.py game-texture:
<head>_game_<size>.png beside the texture), saves a snapshot named "batch", and last exports the head if asked
(cli.py export; the export reads its own files back to check them). Everything goes into
<out>/<character>/: session.json, faceoff.blend, check pictures, report.json, photo_check.json and .jpg, status.json
(queued, running, done or failed, with the reason) and batch.log. A failing character does not stop the others. At the
top of <out>: batch_report.csv and batch_report.html (no scripts, thumbnails link to the character's own folder).

--out must be new or empty, unless --resume (finished characters are skipped) or --force (every character is run again;
the old folder is moved aside as <name>.old-<time>, never overwritten). --dated adds a dated sub-folder to --out.
Each character runs in its own process, with its own temporary folder inside <out>, and is stopped (with everything it
started) when it runs over --timeout seconds (default 600). Exit code 0 when every character is done, else 1.
"""
import concurrent.futures
import csv
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import blender_run  # noqa: E402
import export_cli  # noqa: E402
IMAGES =(".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp")
HEADS = {"male": "default_head_male.blend", "male_broad": "default_head_male.blend", "female": "default_head_female.blend"}
KEYS = {"head": str, "object": str, "followers": list, "settings": dict, "texture": bool, "pins": list, "note": str,
        "game_texture": (int, bool, dict), "export": (str, bool)}
SETTINGS = ("rigidity", "symmetry", "auto_weight", "manual_weight")
DEFAULT_TIMEOUT = 600
# the game texture's options: the same names, choices and defaults as `cli.py game-texture` (cli_texture.add_commands)
GAME_SIZES = (256, 512, 1024, 2048)
GAME_PALETTES = (0, 256)
GAME_DEFAULTS = {"size": 1024, "shading": 0.3, "sharpen": 0.3, "palette": 0}


class ItemError(ValueError):
	"""A character that cannot be fitted, with the reason in plain words."""


# ---------------------------------------------------------------- finding and checking the input
def natural(name):
	return (len(name), name)


def discover(folder):
	return [{"name": d, "dir": os.path.join(folder, d)} for d in sorted(os.listdir(folder), key=natural)
	        if os.path.isdir(os.path.join(folder, d)) and not d.startswith((".", "_"))]


def photos_of(item_dir):
	for base in (os.path.join(item_dir, "photos"), item_dir):
		if os.path.isdir(base):
			found = [os.path.join(base, f) for f in sorted(os.listdir(base), key=natural) if f.lower().endswith(IMAGES)]
			if found:
				return found
	return []


def _xy(value):
	"""Whether this is a picture position: a list of two numbers (true and false are not numbers here)."""
	return isinstance(value, list) and len(value) == 2 and all(
		isinstance(c, (int, float)) and not isinstance(c, bool) and c == c and abs(c) != float("inf") for c in value)


def read_status(out):
	"""The character's status.json as a dictionary; {} when there is none or it cannot be read (a run that was
	stopped while writing it leaves half a file: that character is simply run again)."""
	try:
		with open(os.path.join(out, "status.json"), encoding="utf-8") as f:
			st = json.load(f)
	except (OSError, ValueError):
		return {}
	return st if isinstance(st, dict) else {}


def load_item(item):
	"""(spec, photos) for a character, or ItemError saying what is wrong."""
	spec = {}
	path = os.path.join(item["dir"], "character.json")
	if os.path.exists(path):
		try:
			with open(path, encoding="utf-8-sig") as f:       # Notepad may put a byte-order mark first
				spec = json.load(f)
		except ValueError as e:
			raise ItemError(f"character.json is not valid JSON ({e})") from None
		if not isinstance(spec, dict):
			raise ItemError("character.json must hold one object {...}")
	for k, v in spec.items():
		if k not in KEYS:
			raise ItemError(f"character.json has an unknown key {k!r}; the keys are {', '.join(KEYS)}")
		if k in ("game_texture", "export"):
			continue                        # checked by game_options() and export_preset() below, with their own messages
		if not isinstance(v, KEYS[k]):
			raise ItemError(f"character.json: {k!r} must be {KEYS[k].__name__}")
	if "game_texture" in spec:
		try:
			game_options(spec["game_texture"])
		except ValueError as e:
			raise ItemError(f"character.json: \"game_texture\" {e}") from None
	if "export" in spec:
		try:
			export_preset(spec["export"])
		except ValueError as e:
			raise ItemError(f"character.json: \"export\" {e}") from None
	head = spec.get("head", "male")
	if head not in HEADS:
		blend = head if os.path.isabs(head) else os.path.join(item["dir"], head)
		if not os.path.isfile(blend):
			raise ItemError(f"character.json: head {head!r} is not male, male_broad, female or a .blend file that exists")
		if not spec.get("object"):
			raise ItemError("character.json: a head from a .blend file needs \"object\" (the head mesh's name)")
		spec["blend"] = blend
	else:
		spec["blend"], spec["object"] = os.path.join(HERE, "models", HEADS[head]), spec.get("object") or "FaceOff_Head"
	bad = [k for k in spec.get("settings", {}) if k not in SETTINGS]
	if bad or not all(isinstance(v, (int, float)) for v in spec.get("settings", {}).values()):
		raise ItemError(f"character.json: settings may hold only numbers named {', '.join(SETTINGS)}")
	if not all(isinstance(f, str) and f for f in spec.get("followers", [])):
		raise ItemError("character.json: \"followers\" must be a list of mesh names")
	for p in spec.get("pins", []):
		if not (isinstance(p, dict) and isinstance(p.get("view"), str) and p["view"] and _xy(p.get("at")) and _xy(p.get("to"))):
			raise ItemError("character.json: each pin needs \"view\", \"at\": [x, y] and \"to\": [x, y] (numbers, in photo pixels)")
	photos = photos_of(item["dir"])
	if not photos:
		raise ItemError(f"no photos found in {item['dir']} (put them in a photos folder; types {', '.join(IMAGES)})")
	return spec, photos


def _number(v):
	return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def game_options(value, base=None):
	"""The game texture's options {size, shading, sharpen, palette} for one character, or None for none.
	value: the character.json "game_texture" (a size, false, true or a dictionary of the options), or None when the
	character says nothing; base: the command's own options (--game-texture and the rest), or None. A size, a
	dictionary or true starts from base, else from GAME_DEFAULTS (the defaults of cli.py game-texture).
	ValueError says what is wrong, in words."""
	if value is None:
		return dict(base) if base else None
	if value is False:
		return None
	start = dict(base or GAME_DEFAULTS)
	if value is True:
		return start
	if isinstance(value, int) and not isinstance(value, bool):
		value = {"size": value}
	if not isinstance(value, dict):
		raise ValueError("must be a size (" + ", ".join(map(str, GAME_SIZES)) + "), false, or "
		                 "{\"size\", \"shading\", \"sharpen\", \"palette\"}")
	bad = [k for k in value if k not in GAME_DEFAULTS]
	if bad:
		raise ValueError(f"has an unknown key {bad[0]!r}; the keys are {', '.join(GAME_DEFAULTS)}")
	start.update(value)
	if isinstance(start["size"], bool) or start["size"] not in GAME_SIZES:
		raise ValueError(f"size must be one of {', '.join(map(str, GAME_SIZES))}, not {start['size']!r}")
	for k in ("shading", "sharpen"):
		if not (_number(start[k]) and 0 <= start[k] <= 1):
			raise ValueError(f"{k} must be a number from 0 to 1, not {start[k]!r}")
	if isinstance(start["palette"], bool) or start["palette"] not in GAME_PALETTES:
		raise ValueError(f"palette must be 0 or 256, not {start['palette']!r}")
	start["size"], start["palette"] = int(start["size"]), int(start["palette"])     # 1024.0 in a JSON file is 1024
	return start


def export_preset(value, base=None):
	"""The export preset for one character, or None for no export. value: the character.json "export" (a preset id or
	false), or None when the character says nothing; base: the command's --export. ValueError says what is wrong."""
	if value is None:
		return base
	if value is False:
		return None
	if not isinstance(value, str) or value not in export_cli.PRESET_IDS:
		raise ValueError(f"must be one of {', '.join(export_cli.PRESET_IDS)}, or false, not {value!r}")
	return value


def export_why(folder):
	"""Why an export failed, from what it left in `folder`: its report's message or check problems, else the last
	error line of Blender's log."""
	try:
		with open(os.path.join(folder, "export_report.json"), encoding="utf-8") as f:
			rep = json.load(f)
		why = list((rep.get("checks") or {}).get("problems") or []) if rep.get("ok") else [rep.get("message")]
		why = "; ".join(str(w) for w in why[:3] if w)
		if why:
			return why
	except (OSError, ValueError, AttributeError):
		pass
	try:
		with open(os.path.join(folder, "export_blender.log"), encoding="utf-8", errors="replace") as f:
			return blender_run.reason(f.read())
	except OSError:
		return "see batch.log"


# ---------------------------------------------------------------- the worker: one character
def _run(cmd, log, env=None):
	log.write("\n$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd) + "\n")
	log.flush()
	r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
	return r.returncode


def failed_line(log_path, since=0):
	"""The real reason a cli.py run gave: its last "FAILED:" or "NOT SOLVED:" line in the log after byte `since`."""
	try:
		with open(log_path, encoding="utf-8", errors="replace") as f:
			f.seek(since)
			lines = f.read().splitlines()
	except OSError:
		return ""
	for ln in reversed(lines):
		if ln.startswith(("FAILED:", "NOT SOLVED:")):
			return ln.split(":", 1)[1].strip()
	return ""


NO_FACE = ("No face found on any photo: every photo needs at least 4 pins, and none could be placed automatically. "
           "Use clearer, closer photos, or add pins by hand.")


def plain_why(why):
	"""The solver's reason in plain words for the batch report."""
	why = str(why or "")
	if "no enabled photo has 4 or more pins" in why:
		return NO_FACE
	return why


def write_status(out, **kw):
	path = os.path.join(out, "status.json")
	old = read_status(out)
	old.update(kw)
	# a temporary file, then os.replace: whoever reads status.json (the panel's timer, --resume) sees the old one or
	# the new one, never half of it, and a write that fails leaves the old one as it was
	fd, tmp = tempfile.mkstemp(prefix="status.", suffix=".tmp", dir=out)
	try:
		with os.fdopen(fd, "w", encoding="utf-8") as f:
			json.dump(old, f, indent=1)
		for attempt in range(20):
			try:
				os.replace(tmp, path)
				break
			except PermissionError:           # Windows: a reader has the file open this instant
				if attempt == 19:
					raise
				time.sleep(0.05)
	except BaseException:
		try:
			os.remove(tmp)
		except OSError:
			pass
		raise
	return old


def worker(name, item_dir, out, opts):
	"""Check, fit, pin, texture and snapshot one character. Writes status.json; exit code 0 when done."""
	import checker
	t0 = time.time()
	item = {"name": name, "dir": item_dir}
	try:
		spec, photos = load_item(item)
	except ItemError as e:
		write_status(out, state="failed", reason=str(e), seconds=0)
		return 1
	os.makedirs(out, exist_ok=True)
	write_status(out, state="running", reason="", started=time.strftime("%Y-%m-%d %H:%M:%S"), photos=len(photos))
	py, cli = sys.executable, os.path.join(HERE, "cli.py")
	try:
		with open(os.path.join(out, "batch.log"), "a", encoding="utf-8", errors="replace") as log:
			# 1. the photo check (writes photo_check.json and the contact sheet)
			model = os.path.join(HERE, "models", "face_landmarker.task")
			res = checker.analyse(checker.detect(photos, model, os.path.join(out, "check_work")))
			with open(os.path.join(out, "photo_check.json"), "w", encoding="utf-8") as f:
				json.dump(res, f, indent=1)
			checker.sheet(res, os.path.join(out, "photo_check.jpg"))
			shutil.rmtree(os.path.join(out, "check_work"), ignore_errors=True)
			warnings = [f"{p['name']}: {i['short']}" for p in res["photos"] for i in p["issues"] if i["level"] in ("warn", "fail")]
			write_status(out, warnings=warnings, coverage=res["set"]["line"])
			# photos that cannot be opened at all are left out (named); when none can be opened the character fails saying so
			bad = {p["source"]: next(i["text"] for i in p["issues"] if i["id"] == "unreadable") for p in res["photos"]
			       if any(i["id"] == "unreadable" for i in p["issues"])}
			if bad:
				photos = [p for p in photos if p not in bad]
				write_status(out, warnings=warnings + [f"{os.path.basename(p)} skipped: {t}" for p, t in bad.items()])
				if not photos:
					raise ItemError("; ".join(f"{os.path.basename(p)}: {t}" for p, t in list(bad.items())[:3]))
			if not any(p.get("found") for p in res["photos"]) and not spec.get("pins"):
				raise ItemError(NO_FACE)          # no face anywhere and no hand pins to rescue it: say so without fitting
			# 2. the fit (a photo the checker says shows an expression is marked as an expression photo, as it advises)
			smiling = [p["name"] for p in res["photos"] if any(i["id"] == "expression" for i in p["issues"])]
			cmd = [py, "-I", cli, "fit", "--blend", spec["blend"], "--object", spec["object"], "--photos", *photos, "--out", out]
			if smiling:
				cmd += ["--expression", *[f"{n}=on" for n in smiling]]
			if spec.get("head") == "male_broad":
				cmd += ["--face", "broad"]
			if spec.get("followers"):
				cmd += ["--followers", *spec["followers"]]
			for k, v in spec.get("settings", {}).items():
				cmd += ["--" + k.replace("_", "-"), str(v)]
			if opts.get("light"):
				cmd.append("--no-render")
			game = game_options(spec.get("game_texture"), opts.get("game_texture"))
			texture = opts.get("texture") or spec.get("texture") or bool(game)     # the game texture is made from it
			if texture and not spec.get("pins"):
				cmd.append("--texture")
			mark = log.tell()
			if _run(cmd, log):
				raise ItemError("the fit failed: " + (failed_line(os.path.join(out, "batch.log"), mark) or "see batch.log"))
			session = os.path.join(out, "session.json")
			# 3. hand pins, then the texture from the pinned fit
			if spec.get("pins"):
				cmd = [py, "-I", cli, "pin", "--session", session, "--no-render"]
				for p in spec["pins"]:
					cmd += ["--pin", f"{p['view']}:{p['at'][0]},{p['at'][1]}>{p['to'][0]},{p['to'][1]}"]
				if texture:
					cmd.append("--texture")
				mark = log.tell()
				if _run(cmd, log):
					raise ItemError("adding the hand pins failed: " + (failed_line(os.path.join(out, "batch.log"), mark) or "see batch.log"))
			rep = json.load(open(os.path.join(out, "report.json"), encoding="utf-8"))
			if not rep.get("ok"):
				raise ItemError(plain_why(rep.get("why")) if "no enabled photo" in str(rep.get("why")) else
				                "the fit did not solve: " + str(rep.get("why")))
			# 4. the game texture, from the texture just made (the same command and options as cli.py game-texture)
			if game:
				mark = log.tell()
				if _run([py, "-I", cli, "game-texture", "--session", session, "--size", str(game["size"]),
				         "--shading", str(game["shading"]), "--sharpen", str(game["sharpen"]),
				         "--palette", str(game["palette"])], log):
					raise ItemError("the game texture failed: " + (failed_line(os.path.join(out, "batch.log"), mark) or "see batch.log"))
				with open(os.path.join(out, "texture_out_report.json"), encoding="utf-8") as f:
					g = (json.load(f).get("texture_out") or [{}])[0]
				if not (g.get("out") and os.path.exists(g["out"])):
					raise ItemError("the game texture failed: no picture was written; see batch.log")
				gout = os.path.abspath(g["out"])
				write_status(out, game_texture=os.path.relpath(gout, out) if is_inside(gout, out) else gout,
				             game_texture_size=g.get("size"), game_texture_colours=g.get("colours"),
				             game_texture_options=game)
			# 5. the snapshot
			mark = log.tell()
			if _run([py, "-I", cli, "snapshot", "save", "--session", session, "--name", "batch"], log):
				raise ItemError("the snapshot failed: " + (failed_line(os.path.join(out, "batch.log"), mark) or "see batch.log"))
			# 6. the game export, from the fitted head (and its texture) in the character's own .blend
			preset = export_preset(spec.get("export"), opts.get("export"))
			if preset:
				folder = os.path.join(out, "export")
				if _run([py, "-I", cli, "export", "--session", session, "--preset", preset, "--out", folder, "--name", name], log):
					raise ItemError(f"the {preset} export failed: {export_why(folder)}")
				with open(os.path.join(folder, "export_report.json"), encoding="utf-8") as f:
					ex = json.load(f)
				write_status(out, export=preset, export_files=list(ex.get("files") or []),
				             export_warnings=list(ex.get("warnings") or []))
	except ItemError as e:
		write_status(out, state="failed", reason=str(e), seconds=round(time.time() - t0, 1))
		return 1
	except Exception as e:                  # anything else is this character's failure, not the batch's
		write_status(out, state="failed", reason=f"{type(e).__name__}: {e}", seconds=round(time.time() - t0, 1))
		return 1
	m = rep.get("metrics") or {}
	miss = list((m.get("miss_px") or {}).values())
	# the thumbnail: the check picture of the fitted photo that looks most nearly at the camera
	turn = {p["name"]: abs(p["yaw"]) for p in res["photos"] if p.get("yaw") is not None}
	fitted = [n for n in (m.get("miss_px") or {}) if os.path.exists(os.path.join(out, f"check_{n}.jpg"))]
	checks = [f"check_{n}.jpg" for n in sorted(fitted, key=lambda n: turn.get(n, 999))]
	write_status(out, state="done", reason="", seconds=round(time.time() - t0, 1), head=os.path.basename(spec["blend"]),
	             photos_fitted=m.get("photos_fitted"), miss_px=m.get("miss_px"),
	             miss_px_worst=m.get("miss_px_worst"), miss_px_mean=round(sum(miss) / len(miss), 2) if miss else None,
	             inside_out=m.get("inside_out"), bent=m.get("bent"),
	             texture_photo_pct=(rep.get("texture") or {}).get("covered_by_photos_pct", (rep.get("texture") or {}).get("photo_pct")),
	             picture=(checks[0] if checks else "photo_check.jpg"))
	return 0


# ---------------------------------------------------------------- the batch
def is_inside(path, folder):
	"""Whether `path` is `folder` itself or lies inside it. Upper and lower case count as the same where the file
	system says so (Windows), and two paths on different drives are simply not inside one another:
	os.path.commonpath raises ValueError for those, which used to end a batch from drive C to drive D with a
	Python error before anything ran."""
	a, b = (os.path.normcase(os.path.abspath(p)) for p in (path, folder))
	try:
		return os.path.commonpath([a, b]) == b
	except ValueError:                      # different drives, or one of them is not a usable path
		return False


class _Job:
	"""A Windows job object round a character's process: everything the process starts is in it, and all of it ends
	together (end), also when the batch itself is stopped. taskkill /T alone reads the tree once: a helper that was
	being started at that moment was left running. Elsewhere, or when Windows refuses, it does nothing."""

	def __init__(self, proc):
		self.handle = None
		if os.name != "nt":
			return
		import ctypes
		from ctypes import wintypes as W

		class Basic(ctypes.Structure):
			_fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", W.DWORD),
			            ("min_set", ctypes.c_size_t), ("max_set", ctypes.c_size_t), ("active", W.DWORD),
			            ("affinity", ctypes.c_size_t), ("priority", W.DWORD), ("scheduling", W.DWORD)]

		class Extended(ctypes.Structure):
			_fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]

		k = self.k = ctypes.WinDLL("kernel32", use_last_error=True)
		k.CreateJobObjectW.restype = W.HANDLE
		k.CreateJobObjectW.argtypes = (ctypes.c_void_p, W.LPCWSTR)
		k.SetInformationJobObject.argtypes = (W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD)
		k.AssignProcessToJobObject.argtypes = (W.HANDLE, W.HANDLE)
		k.TerminateJobObject.argtypes = (W.HANDLE, W.UINT)
		k.CloseHandle.argtypes = (W.HANDLE,)
		h = k.CreateJobObjectW(None, None)
		if not h:
			return
		info = Extended()
		info.basic.flags = 0x2000                  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
		if k.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)) \
				and k.AssignProcessToJobObject(h, int(proc._handle)):
			self.handle = h
		else:
			k.CloseHandle(h)

	def end(self):
		"""End whatever is still running in the job."""
		if self.handle:
			self.k.TerminateJobObject(self.handle, 1)
			self.k.CloseHandle(self.handle)
			self.handle = None


def kill_tree(proc):
	"""End a process and everything it started (Blender, the solver, the face finder)."""
	try:
		if os.name == "nt":
			subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
		else:
			import signal
			os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
	except Exception:
		pass
	try:
		proc.kill()
	except Exception:
		pass
	try:
		proc.wait(10)
	except Exception:
		pass


def run_item(item, out_root, opts):
	"""Run one character in its own process; returns its status dict. Never raises: whatever goes wrong with one
	character (a character.json nobody foresaw, a folder that cannot be written) is that character's failure, and the
	others and the report still follow."""
	out = os.path.join(out_root, item["name"])
	try:
		return _run_item(item, out, opts)
	except Exception as e:                  # noqa: BLE001
		st = {"state": "failed", "reason": f"{type(e).__name__}: {e}", "seconds": 0}
		try:
			os.makedirs(out, exist_ok=True)
			return write_status(out, **st)
		except OSError:
			return st


def _run_item(item, out, opts):
	try:
		load_item(item)
	except ItemError as e:
		os.makedirs(out, exist_ok=True)
		return write_status(out, state="failed", reason=str(e), seconds=0)
	os.makedirs(out, exist_ok=True)
	tmp = os.path.join(out, "tmp")
	os.makedirs(tmp, exist_ok=True)
	write_status(out, state="running", reason="")
	env = dict(os.environ, TMP=tmp, TEMP=tmp, TMPDIR=tmp)
	cmd = [sys.executable, "-I", os.path.join(HERE, "batch.py"), "item", item["name"], item["dir"], out, json.dumps(opts)]
	kw = {"start_new_session": True} if os.name != "nt" else {}
	t0 = time.time()
	proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
	job = _Job(proc)
	try:
		proc.wait(opts["timeout"])
	except subprocess.TimeoutExpired:
		kill_tree(proc)
		job.end()
		st = write_status(out, state="failed", reason=f"timeout: it was still running after {opts['timeout']} s and was stopped",
		                  seconds=round(time.time() - t0, 1))
	else:
		st = write_status(out)
		if proc.returncode != 0 and st.get("state") != "failed":
			st = write_status(out, state="failed", reason=f"the worker ended with code {proc.returncode}; see batch.log")
	finally:
		job.end()
	remove_tree(tmp)
	return st


# what the batch itself leaves of a character that failed before the fit: nothing here is worth keeping
FAILED_LEFTOVERS = ("status.json", "batch.log", "photo_check.json", "photo_check.jpg", "check_work", "tmp")


def has_work(folder):
	"""Whether a character's folder holds anything worth keeping: anything but the few files a character that failed
	at once leaves. A folder with other files in it (an earlier fit, or files of the user's own in an --out folder) is
	moved aside, never removed."""
	if not os.path.isdir(folder):
		return True
	names = os.listdir(folder)
	if not names:
		return False
	return "status.json" not in names or any(
		n not in FAILED_LEFTOVERS and not (n.startswith("status.") and n.endswith(".tmp")) for n in names)


def remove_tree(path, tries=10):
	"""Remove a folder even when a process that was just stopped still holds it for a moment (Windows)."""
	for _ in range(tries):
		shutil.rmtree(path, ignore_errors=True)
		if not os.path.exists(path):
			return
		time.sleep(0.5)


def move_aside(path):
	stamp = time.strftime("%Y%m%d-%H%M%S")
	new = f"{path}.old-{stamp}"
	n = 1
	while os.path.exists(new):
		n += 1
		new = f"{path}.old-{stamp}-{n}"
	os.rename(path, new)
	return new


# plain column heads, in the order of the report (the outline miss is not measured, so it has no column)
COLUMNS = ["Character", "Status", "Reason", "Photos", "Photos fitted", "Worst miss (px)", "Average miss (px)",
           "Faces turned inside out", "Faces bent", "Texture from photos (%)", "Game texture", "Export", "Warnings", "Seconds"]


def row_of(name, st):
	"""One report row. The texture column is the share of the head's texture seen directly in the photos (the rest is
	filled in), not the share covered after filling, which is always 100."""
	return {"Character": name, "Status": st.get("state", ""), "Reason": st.get("reason", ""), "Photos": st.get("photos", ""),
	        "Photos fitted": st.get("photos_fitted", ""), "Worst miss (px)": st.get("miss_px_worst", ""),
	        "Average miss (px)": st.get("miss_px_mean", ""), "Faces turned inside out": st.get("inside_out", ""),
	        "Faces bent": st.get("bent", ""), "Texture from photos (%)": st.get("texture_photo_pct", ""),
	        "Game texture": game_cell(st), "Export": export_cell(st),
	        "Warnings": " | ".join(st.get("warnings", [])), "Seconds": st.get("seconds", "")}


def game_cell(st):
	"""The report's game texture cell: the picture (its path inside the character's folder) and its size, or empty."""
	if not st.get("game_texture"):
		return ""
	size = st.get("game_texture_size")
	return st["game_texture"].replace(os.sep, "/") + (f" ({size[0]} x {size[1]})" if isinstance(size, list) and len(size) == 2 else "")


def export_cell(st):
	"""The report's export cell: the preset and how many files are in the character's export folder, or empty."""
	if not st.get("export"):
		return ""
	n = len(st.get("export_files") or [])
	return f"{st['export']}: {n} file" + ("" if n == 1 else "s") + " in export/"


def link(name):
	"""A file or folder name as the report's links need it: a #, a %, a ? or a space in the name is escaped, or the
	browser reads it as the end of the address (a character folder "no#3" opened the report's own folder, and its
	picture did not show). Written out here, letters, digits and - . _ ~ kept and every other byte as %XX, because
	Face-Off imports nothing of urllib (tests/test_no_network.py)."""
	return "".join(c if c.isascii() and (c.isalnum() or c in "-._~") else "".join(f"%{b:02X}" for b in c.encode("utf-8"))
	               for c in str(name))


def write_reports(out_root, results):
	rows = [row_of(n, s) for n, s in results]
	with open(os.path.join(out_root, "batch_report.csv"), "w", encoding="utf-8", newline="") as f:
		w = csv.DictWriter(f, COLUMNS)
		w.writeheader()
		w.writerows(rows)
	done = sum(1 for r in rows if r["Status"] == "done")
	e = html.escape
	body = []
	for (name, st), r in zip(results, rows):
		pic = st.get("picture")
		folder = link(name)
		img = f'<a href="{folder}/{link(pic)}"><img src="{folder}/{link(pic)}" width="240" alt="{e(name)}"></a>' \
			if pic and os.path.exists(os.path.join(out_root, name, pic)) else ""
		cls = "ok" if r["Status"] == "done" else "bad"
		game = st.get("game_texture")
		cells = ""
		for c in COLUMNS[1:]:
			if c == "Game texture" and game and not os.path.isabs(game):       # the cell links to the picture
				target = "/".join(link(p) for p in game.replace(os.sep, "/").split("/"))
				cells += f'<td><a href="{folder}/{target}">{e(str(r[c]))}</a></td>'
			elif c == "Export" and r[c]:
				cells += f'<td><a href="{folder}/export/">{e(str(r[c]))}</a></td>'
			else:
				cells += f"<td>{e(str(r[c]))}</td>"
		body.append(f'<tr class="{cls}"><td><a href="{folder}/">{e(name)}</a></td>{cells}<td>{img}</td></tr>')
	page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Face-Off batch report</title>
<style>body{{font:14px sans-serif;margin:24px}}table{{border-collapse:collapse}}td,th{{border:1px solid #bbb;padding:4px 8px;
vertical-align:top;text-align:left}}tr.ok td:nth-child(2){{color:#17803d}}tr.bad td:nth-child(2){{color:#b42318;font-weight:bold}}</style>
</head><body><h1>Face-Off batch report</h1><p>{len(rows)} characters: {done} done, {len(rows) - done} not done. Made {time.strftime("%Y-%m-%d %H:%M")}.</p>
<table><tr>{"".join(f"<th>{e(c)}</th>" for c in COLUMNS)}<th>picture</th></tr>{"".join(body)}</table>
<p>Misses are in photo pixels. "Texture from photos" is the share of the head's texture seen directly in the photos; the rest is filled in. "Game texture" is the picture made from it as cli.py game-texture makes it, and "Export" the files written for a game engine as cli.py export writes them, when asked for. Each character's folder holds its session, check pictures,
photo_check.jpg, status.json and batch.log.</p></body></html>"""
	with open(os.path.join(out_root, "batch_report.html"), "w", encoding="utf-8") as f:
		f.write(page)


GB_PER_JOB = 4.5     # one character with its texture holds up to 4.3 GB of committed memory (measured, 7 photos)


def free_memory_gb():
	"""Memory new processes can still get, in GB; None when it cannot be asked. Windows: the commit left, which is
	what runs out beside other work (never more than the machine holds). Elsewhere: the machine's whole memory."""
	try:
		if os.name == "nt":
			import ctypes

			class Status(ctypes.Structure):
				_fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [
					(n, ctypes.c_uint64) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
					                               "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]

			s = Status()
			s.dwLength = ctypes.sizeof(s)
			if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(s)):
				return None
			return min(s.ullTotalPhys, s.ullAvailPageFile) / 2 ** 30
		return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
	except (OSError, ValueError, AttributeError):
		return None


def default_jobs():
	"""How many characters run at once when --jobs is not given: by the processor, and no more than memory holds."""
	jobs = max(1, min(4, (os.cpu_count() or 4) // 4))
	gb = free_memory_gb()
	if gb is not None:
		jobs = max(1, min(jobs, int(gb // GB_PER_JOB)))
	return jobs


def run_batch(in_dir, out_root, jobs=None, texture=False, light=False, timeout=DEFAULT_TIMEOUT, resume=False, force=False,
              dated=False, say=print, game_texture=None, export=None):
	"""Run the whole batch; returns (exit code, [(name, status)]). game_texture: None, a size, or a dictionary of the
	game texture's options (size, shading, sharpen, palette) for every character; a character.json "game_texture"
	overrides it for that character. export: None or an export preset id (cli.py export) for every character; a
	character.json "export" overrides it."""
	try:
		game = game_options(game_texture) if game_texture is not None else None
	except ValueError as e:
		raise SystemExit(f"--game-texture: {e}") from None
	try:
		export = export_preset(export)
	except ValueError as e:
		raise SystemExit(f"--export: {e}") from None
	in_dir = os.path.abspath(in_dir)
	if not os.path.isdir(in_dir):
		raise SystemExit(f"--in {in_dir} is not a folder")
	out_root = os.path.abspath(out_root)
	if dated:
		out_root = os.path.join(out_root, time.strftime("%Y%m%d-%H%M%S"))
	if is_inside(out_root, in_dir):
		raise SystemExit("--out must not be inside --in")
	if os.path.isdir(out_root) and os.listdir(out_root) and not (resume or force):
		raise SystemExit(f"{out_root} is not empty. Nothing is overwritten: use a new folder, --dated, --resume or --force")
	items = discover(in_dir)
	if not items:
		raise SystemExit(f"no character folders in {in_dir}")
	os.makedirs(out_root, exist_ok=True)
	opts = {"texture": bool(texture), "light": bool(light), "timeout": timeout, "game_texture": game, "export": export}
	todo, results = [], {}
	for it in items:
		out = os.path.join(out_root, it["name"])
		old = read_status(out)
		if old.get("state") == "done" and resume and not force:
			results[it["name"]] = dict(old, skipped=True)
			say(f"{it['name']}: already done, skipped")
			continue
		if os.path.exists(out):
			if has_work(out):
				say(f"{it['name']}: the earlier folder is moved to {os.path.basename(move_aside(out))}")
			else:                       # a character that failed at once left only a status file: nothing to keep
				shutil.rmtree(out, ignore_errors=True)
		os.makedirs(out, exist_ok=True)        # a file held open may have kept the old folder from being removed
		write_status(out, state="queued", reason="")
		todo.append(it)
	n = max(1, jobs or default_jobs())
	say(f"{len(todo)} to run, {n} at a time, up to {timeout} s each")
	with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
		futs = {pool.submit(run_item, it, out_root, opts): it for it in todo}
		for fut in concurrent.futures.as_completed(futs):
			it = futs[fut]
			st = fut.result()
			results[it["name"]] = st
			say(f"{it['name']}: {st.get('state')}" + (f" ({st.get('reason')})" if st.get("reason") else f" in {st.get('seconds')} s"))
	ordered = [(it["name"], results[it["name"]]) for it in items]
	write_reports(out_root, ordered)
	failed = [n_ for n_, s in ordered if s.get("state") != "done"]
	say(f"{len(ordered) - len(failed)} done, {len(failed)} failed. Report: {os.path.join(out_root, 'batch_report.html')}")
	return (1 if failed else 0), ordered


def cli_main(argv):
	import argparse
	ap = argparse.ArgumentParser(prog="cli.py batch", description="Fit many characters from folders.")
	ap.add_argument("--in", dest="inp", required=True)
	ap.add_argument("--out", required=True)
	ap.add_argument("--jobs", type=int)
	ap.add_argument("--texture", action="store_true")
	ap.add_argument("--light", action="store_true", help="no match renders")
	ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
	ap.add_argument("--resume", action="store_true")
	ap.add_argument("--force", action="store_true")
	ap.add_argument("--dated", action="store_true")
	# the game texture: the options of `cli.py game-texture` with "game-" in front (its --size is --game-texture)
	ap.add_argument("--game-texture", type=int, choices=GAME_SIZES, metavar="SIZE",
	                help="also make a game texture of this size (256, 512, 1024 or 2048) from the texture; implies --texture")
	ap.add_argument("--game-shading", type=float, default=GAME_DEFAULTS["shading"], help="0 to 1: painted shading")
	ap.add_argument("--game-sharpen", type=float, default=GAME_DEFAULTS["sharpen"])
	ap.add_argument("--game-palette", type=int, default=GAME_DEFAULTS["palette"], choices=GAME_PALETTES,
	                help="256 for a palette look")
	ap.add_argument("--export", choices=export_cli.PRESET_IDS, metavar="PRESET",
	                help="also export each head for a game engine (" + ", ".join(export_cli.PRESET_IDS) + "), as cli.py export does")
	a = ap.parse_args(argv)
	game = None
	if a.game_texture:
		game = {"size": a.game_texture, "shading": a.game_shading, "sharpen": a.game_sharpen, "palette": a.game_palette}
	elif (a.game_shading, a.game_sharpen, a.game_palette) != tuple(GAME_DEFAULTS[k] for k in ("shading", "sharpen", "palette")):
		ap.error("--game-shading, --game-sharpen and --game-palette need --game-texture SIZE")
	code, _ = run_batch(a.inp, a.out, a.jobs, a.texture, a.light, a.timeout, a.resume, a.force, a.dated, game_texture=game,
	                    export=a.export)
	sys.exit(code)


if __name__ == "__main__":
	if len(sys.argv) > 1 and sys.argv[1] == "item":
		sys.exit(worker(sys.argv[2], sys.argv[3], sys.argv[4], json.loads(sys.argv[5])))
	cli_main(sys.argv[1:])
