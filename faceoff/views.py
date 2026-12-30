# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off views (P1-05, P1-06, P1-07): what a user does with one photo of a head.

Session functions first (they change the session dictionary only), then the few that touch Blender's cameras and
pictures. Nothing here draws; faceoff/ui_views.py holds the panels and operators.

Photos (P1-05)
    delete_view            remove a photo, its camera and its pictures from Blender (the file is left alone)
    replace_job            change the file of a photo: finds the face again, keeps hand pins when the size matches
    rotate_view            turn a photo in quarter turns: the picture, its size, every pin and the camera
    set_tone               exposure and gamma, for looking at the photo only (never the texture or detection)
    image_info             file, size, camera, lens and date of a photo

Camera (P1-06)
    focal_source, set_focal, set_estimate, set_sensor, sensor_warning, read_exif, reset_camera, reset_view

Align (P1-07)
    detect_faces_job, realign_apply, turn_head

Session fields added to a view, all optional (read with .get): rotation (quarter turns clockwise, 0 to 3),
path0 (the picture before any turn), exposure (stops, 0), gamma (1), focal_source ("exif", "default", "user",
"fitted"), sensor_w / sensor_h (mm, -1 unknown), exif (summary), face_index.
"""
import json
import math
import os
import subprocess
import tempfile

import numpy as np

from . import engine as E
from . import fit_noface as FN
from . import jobs as J

try:
	import bpy
except ImportError:          # the pure functions can be used without Blender
	bpy = None

TOOL = os.path.join(E.HERE, "view_tool.py")
EXPOSURE_RANGE = (-10.0, 10.0)
GAMMA_RANGE = (0.01, 10.0)
MAX_DISPLAY_SIDE = 2048           # the tone-adjusted copy shown in the camera is at most this big on its long side
FOCAL_MIN = 5.0


# ---------------------------------------------------------------- helpers
def _tool(*args):
	r = subprocess.run([E.env_setting("PYTHON", "python"), "-I", TOOL, *map(str, args)], capture_output=True,
	                   text=True, encoding="utf-8", errors="replace")
	if r.returncode != 0:
		raise RuntimeError("the picture helper failed (needs the system Python with Pillow): " + r.stderr[-400:])
	return r.stdout


def _view(session, name):
	return E.get_view(session, name)


def _manual(pins):
	return [p for p in pins if p["kind"] == "manual"]


# ---------------------------------------------------------------- delete
def remove_view_data(name):
	"""Take a photo's camera, camera data and pictures out of Blender. Files on disk are never touched."""
	if bpy is None:
		return
	ob = bpy.data.objects.get("FF_" + name)
	if ob is not None:
		cam = ob.data
		for sc in bpy.data.scenes:
			if sc.camera == ob:
				sc.camera = None
		bpy.data.objects.remove(ob)
		if cam is not None and cam.users == 0:
			bpy.data.cameras.remove(cam)
	for n in ("FF_" + name, "FF_" + name + "_view"):
		img = bpy.data.images.get(n)
		if img is not None:
			bpy.data.images.remove(img)
	_display.pop(name, None)


def delete_view(session, name):
	"""Remove a photo from the session and its camera and pictures from Blender. Returns the photos left."""
	v = _view(session, name)
	session["views"].remove(v)
	remove_view_data(name)
	return len(session["views"])


# ---------------------------------------------------------------- rotate
Q_CW = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _quarter(v, cw):
	"""One quarter turn of the data of a photo. In pixels a clockwise turn takes (x, y) of a w by h picture to
	(h - y, x); in Face-Off's units (from the centre, in picture widths) a pin (u, v) goes to (-v w/h, u w/h).
	The camera turns about its own axis by the same angle (Xc' = Q Xc) and its focal length, counted in picture
	widths, becomes f w/h."""
	w, h = v["size"]
	s = w / h
	for p in v["pins"]:
		u, t = p["uv"]
		p["uv"] = [-t * s, u * s] if cw else [t * s, -u * s]
	Q = Q_CW if cw else Q_CW.T
	for k in ("cam", "cam_start"):             # the fitted camera, or the one a photo with no face starts from
		if v.get(k):
			v[k] = {"R": (Q @ np.array(v[k]["R"])).tolist(), "t": (Q @ np.array(v[k]["t"])).tolist()}
	v["f"] = v["f"] * s
	v["size"] = [h, w]


def rotate_data(v, turns):
	"""Turn the session data of a photo by quarter turns (positive: clockwise)."""
	for _ in range(abs(turns)):
		_quarter(v, turns > 0)
	v["rotation"] = (v.get("rotation", 0) + turns) % 4


def rotate_file(session, v, turns):
	"""Make the picture file for the photo after `turns` more quarter turns; the original is never changed.
	Returns the new path. The data (rotate_data) is turned separately."""
	total = (v.get("rotation", 0) + turns) % 4
	source = v.get("path0") or v["path"]
	if not os.path.exists(source):
		raise RuntimeError(E.PICTURE_GONE.format(name=v["name"], path=source))
	v.setdefault("path0", v["path"])
	if total == 0:
		return v["path0"]
	dst = os.path.join(E._upright_dir(session), f"{v['name']}_rot{total}.png")
	said = _tool("rotate", v["path0"], dst, total)
	return json.loads(said.strip().splitlines()[-1]).get("path") or dst     # another name when that one is taken


def rotate_view(session, name, turns):
	"""Turn a photo by quarter turns (positive clockwise): the picture, its size, every pin and the camera. Pins stay
	on the same features. Rotation by 0 does nothing."""
	v = _view(session, name)
	turns = int(turns)
	if turns % 4 == 0:
		return v
	turns = turns % 4 if turns > 0 else -((-turns) % 4)
	path = rotate_file(session, v, turns)
	rotate_data(v, turns)
	v["path"] = path
	FN.picture_changed(session, v)           # P2: the outline and the skin mask were of the picture as it was
	return v


def reset_rotation(session, name):
	v = _view(session, name)
	return rotate_view(session, name, (-v.get("rotation", 0)) % 4)


def reload_pictures(session, name, scene=None):
	"""After the file or the turn of a photo changed: Blender's picture, the camera and the render size follow."""
	if bpy is None:
		return
	v = _view(session, name)
	img = bpy.data.images.get("FF_" + name)
	if img is not None:
		img.filepath = v["path"]
		img.reload()
	_display.pop(name, None)
	old = bpy.data.images.get("FF_" + name + "_view")
	if old is not None:
		bpy.data.images.remove(old)
	E.place_cameras(session, scene)
	scene = scene or bpy.context.scene
	cam_ob = bpy.data.objects.get("FF_" + name)
	if cam_ob is not None and scene.camera == cam_ob:
		E.activate_view(session, name, scene)
	apply_tone(session, name)


# ---------------------------------------------------------------- exposure and gamma (display only)
_display = {}      # name -> {"path", "base": float32 array (h, w, 4), "size": (w, h)}


def tone_gain(exposure):
	return 2.0 ** (exposure / 2.2)


def tone_curve(base, exposure, gamma):
	"""gain = 2^(exposure / 2.2); colour = (gain x colour)^(1 / gamma); the alpha channel is left alone."""
	out = base.copy()
	g = tone_gain(exposure)
	out[..., :3] = np.clip(np.power(np.clip(base[..., :3] * g, 0.0, None), 1.0 / gamma), 0.0, 1.0)
	return out


def is_neutral(v):
	return abs(v.get("exposure", 0.0)) < 1e-9 and abs(v.get("gamma", 1.0) - 1.0) < 1e-9


def set_tone(session, name, exposure=None, gamma=None):
	v = _view(session, name)
	if exposure is not None:
		v["exposure"] = float(min(max(exposure, EXPOSURE_RANGE[0]), EXPOSURE_RANGE[1]))
	if gamma is not None:
		v["gamma"] = float(min(max(gamma, GAMMA_RANGE[0]), GAMMA_RANGE[1]))
	apply_tone(session, name)
	return v


def reset_tone(session, name, which="both"):
	v = _view(session, name)
	if which in ("both", "exposure"):
		v["exposure"] = 0.0
	if which in ("both", "gamma"):
		v["gamma"] = 1.0
	apply_tone(session, name)


def _background(name):
	ob = bpy.data.objects.get("FF_" + name)
	if ob is None or not ob.data.background_images:
		return None
	return ob.data.background_images[0]


def apply_tone(session, name):
	"""Show the photo with its exposure and gamma in the camera. The background shows a reduced copy
	("FF_<name>_view", at most 2048 px on its long side) that is recomputed here; with exposure 0 and gamma 1 the
	photo itself is shown again. Detection, pins and the texture bake read the file and never see this."""
	if bpy is None:
		return False
	v = _view(session, name)
	img = bpy.data.images.get("FF_" + name)
	bg = _background(name)
	if img is None or bg is None:
		return False
	disp = bpy.data.images.get("FF_" + name + "_view")
	if is_neutral(v):
		bg.image = img
		if disp is not None:
			bpy.data.images.remove(disp)
		_display.pop(name, None)
		return True
	entry = _display.get(name)
	if disp is None or entry is None or entry["path"] != v["path"]:
		if disp is not None:
			bpy.data.images.remove(disp)
		w, h = img.size
		if max(w, h) > MAX_DISPLAY_SIDE:
			k = MAX_DISPLAY_SIDE / max(w, h)
			small = img.copy()
			small.scale(max(1, round(w * k)), max(1, round(h * k)))
			w, h = small.size
			base = np.empty(w * h * 4, np.float32)
			small.pixels.foreach_get(base)
			bpy.data.images.remove(small)
		else:
			base = np.empty(w * h * 4, np.float32)
			img.pixels.foreach_get(base)
		disp = bpy.data.images.new("FF_" + name + "_view", w, h, alpha=True)
		entry = _display[name] = {"path": v["path"], "base": base.reshape(h, w, 4), "size": (w, h)}
	disp.pixels.foreach_set(tone_curve(entry["base"], v.get("exposure", 0.0), v.get("gamma", 1.0)).ravel())
	disp.update()
	bg.image = disp
	return True


def reapply_all(session):
	"""After a file is opened or the cameras were rebuilt: show every photo with its own exposure and gamma."""
	if bpy is None or not session:
		return
	for v in session["views"]:
		if not is_neutral(v):
			apply_tone(session, v["name"])


# ---------------------------------------------------------------- image info
def image_info(session, name):
	"""What is known about a photo's file, as a dictionary and as plain lines for a pop-up."""
	v = _view(session, name)
	src = v.get("source") or v["path"]
	info = {"file": src, "size": list(v["size"]), "make": None, "model": None, "date": None, "focal_mm": None,
	        "focal_35mm": None, "bytes": None}
	try:
		info.update({k: x for k, x in json.loads(_tool("info", src)).items() if k not in ("size", "file")})
	except Exception as e:
		E.log("image info:", e)
	try:
		from .vendor.kt_gpl import exif_info
		ex = exif_info.read(src)
		info["make"] = info["make"] or ex.get("make")
		info["model"] = info["model"] or ex.get("model")
		info["focal_mm"] = info["focal_mm"] or ex.get("focal")
		info["focal_35mm"] = info["focal_35mm"] or ex.get("focal35mm")
		info["sensor"] = [ex.get("sensor_width"), ex.get("sensor_height")]
	except Exception as e:
		E.log("exif reader:", e)
	lines = [os.path.basename(src), f"{v['size'][0]} x {v['size'][1]} px"
	         + (f", turned {v.get('rotation', 0) * 90} degrees" if v.get("rotation") else "")]
	if info["bytes"]:
		lines.append(f"{info['bytes'] / 1e6:.1f} MB")
	cam = " ".join(str(x) for x in (info["make"], info["model"]) if x)
	lines.append("Camera: " + (cam.strip() or "not in the file"))
	lines.append("Lens: " + (f"{info['focal_mm']:.1f} mm" if info["focal_mm"] else "not in the file")
	             + (f" ({info['focal_35mm']:.0f} mm in 35 mm terms)" if info["focal_35mm"] else ""))
	lines.append("Taken: " + (str(info["date"]) if info["date"] else "not in the file"))
	info["lines"] = lines
	return info


# ---------------------------------------------------------------- change file
def _detect_cmd(session, paths, out, max_faces=1):
	cmd = E.detect_command(session, paths, E._upright_dir(session), out)
	if max_faces > 1:
		cmd[3:3] = ["--max-faces", str(max_faces)]
	return cmd


def replace_apply(session, name, det):
	"""Point a photo at another file, from detect.py's answer for it. Hand pins stay when the new picture has the same
	size; the automatic pins are the new picture's. The camera is started again when a face was found."""
	v = _view(session, name)
	if "size" not in det:
		raise RuntimeError(det.get("error", "that file cannot be opened"))
	same = list(det["size"]) == list(v["size"]) and not v.get("rotation")
	keep = _manual(v["pins"]) if same else []
	auto = []
	lm_vert = session["bind"]["lm_vert"]
	if det["found"]:
		auto = E.auto_pins(lm_vert, det["uv"], det.get("px"), det["size"][0])      # P2-00: with each point's depth ("z")
	v.pop("path0", None)
	v.update({"source": det["source"], "path": det["path"], "size": list(det["size"]), "found": det["found"],
	          "yaw": det.get("yaw"), "blendshapes": det.get("blendshapes") or {}, "rotation": 0,
	          "pins": keep + auto, "expr": {}})
	f35 = det.get("focal_35mm")
	if f35:
		v.update({"focal_35mm": f35, "auto_focal": False, "focal_source": "exif"})
	v["f"] = E.focal_units(v["focal_35mm"], v["size"])
	# another picture: the old camera and the old miss say nothing about it, whether a face was found or not
	# (with no face the photo used to keep both and still read as fitted)
	v["cam"] = None
	v["rms_px"] = v["max_px"] = None
	for k in ("cam_start", "pins_used", "focal_35mm_fitted", "neck", "faces", "face_index"):
		v.pop(k, None)
	if det.get("n_faces"):
		v["faces"] = int(det["n_faces"])
	FN.picture_changed(session, v, replaced=True)      # P2: outline, outline camera and its mask were the old picture's
	return v


def replace_job(session, name, path):
	"""Change the file of a photo as a job (finding the face takes a few seconds). The last step is short; the caller
	adds the fit after it. Cancelling puts the session back."""
	from . import session_format as F
	_view(session, name)
	backup = F.dumps(session)
	out = os.path.join(tempfile.gettempdir(), f"faceoff_replace_{os.getpid()}.json")
	path = os.path.abspath(path)

	def found(job, step):
		job.data["det"] = E._read_json(out)[0]
		E._remove_temp(out)

	def apply(job):
		replace_apply(session, name, job.data["det"])
		if bpy is not None:
			reload_pictures(session, name)
	return J.Job("change file", [
		J.ProcessStep("Finding the face", E.photos_command(session, [path], E._upright_dir(session), out), weight=1.0, on_done=found,
		              what="face detection (needs the system Python with mediapipe)"),
		J.Immediate("Changing the photo", apply, weight=0.2, cancellable=False)],
		restore=lambda: E.restore_session(session, backup))


# ---------------------------------------------------------------- camera (P1-06)
def focal35_of(v):
	"""The focal length the photo's camera has now, in 35 mm terms, from its focal length in picture widths."""
	w, h = v["size"]
	return v["f"] * 36.0 * w / max(w, h)


def focal_source(v):
	"""Where the focal length came from: "exif", "default", "user" or "fitted"."""
	if v.get("auto_focal") and v.get("focal_35mm_fitted"):
		return "fitted"
	s = v.get("focal_source")
	if s:
		return s
	return "default" if v.get("auto_focal") else "exif"


def set_focal(session, name, f35):
	"""The user's focal length (35 mm terms). With estimation off it is used as it is; with estimation on it is the
	value the estimate is pulled towards."""
	v = _view(session, name)
	v["focal_35mm"] = float(max(f35, FOCAL_MIN))
	v["f"] = E.focal_units(v["focal_35mm"], v["size"])
	v["focal_source"] = "user"
	v.pop("focal_35mm_fitted", None)
	return v


def set_estimate(session, name, on):
	"""Estimate the focal length on this photo (on) or keep it fixed at what it is now (off)."""
	v = _view(session, name)
	on = bool(on)
	if not on and v.get("auto_focal"):
		fitted = v.get("focal_35mm_fitted")
		if fitted:
			v["focal_35mm"] = float(fitted)
			v["f"] = E.focal_units(v["focal_35mm"], v["size"])
			v["focal_source"] = "fitted"
	v["auto_focal"] = on
	return v


def set_sensor(session, name, width=None, height=None):
	v = _view(session, name)
	if width is not None:
		v["sensor_w"] = float(width)
	if height is not None:
		v["sensor_h"] = float(height)
	return v


def sensor_warning(v):
	sw = v.get("sensor_w", -1)
	if sw and sw > 0 and abs(sw - 36.0) > 0.5:
		return (f"The sensor is {sw:g} mm wide. Face-Off counts the focal length in 35 mm terms (36 mm wide), "
		        "so the value shown is already converted.")
	return ""


def real_to_35(focal_mm, sensor_w, sensor_h=-1):
	"""A real focal length and the sensor's long side -> the 35 mm equivalent."""
	long_side = max(sensor_w, sensor_h or -1)
	if long_side <= 0:
		raise ValueError("the sensor size is not known")
	return focal_mm * 36.0 / long_side


def read_exif(session, name=None):
	"""Take focal length and sensor from the photo files again (one photo, or all when name is None). Returns the
	names that had a focal length in their EXIF."""
	from .vendor.kt_gpl import exif_info
	done = []
	for v in session["views"]:
		if name not in (None, v["name"]):
			continue
		ex = exif_info.read(v.get("source") or v["path"])
		f35 = ex.get("focal35mm")
		if not f35 and ex.get("focal") and (ex.get("sensor_width") or 0) > 0:
			f35 = real_to_35(ex["focal"], ex["sensor_width"], ex.get("sensor_height") or -1)
		v["exif"] = {k: ex.get(k) for k in ("make", "model", "focal", "focal35mm") if ex.get(k)}
		if ex.get("sensor_width"):
			v["sensor_w"], v["sensor_h"] = float(ex["sensor_width"]), float(ex.get("sensor_height") or -1)
		if f35:
			v["focal_35mm"] = float(f35)
			v["auto_focal"] = False
			v["focal_source"] = "exif"
			v["f"] = E.focal_units(v["focal_35mm"], v["size"])
			v.pop("focal_35mm_fitted", None)
			done.append(v["name"])
	return done


def reset_camera(session, name):
	"""Forget the photo's camera and place it again from the pins (pose only; the shape stays)."""
	v = _view(session, name)
	v["cam"] = None
	return E.solve(session, pose_only=True)


def reset_view(session, name):
	"""Remove every pin and the camera of a photo (pins can be made again with Align this photo)."""
	v = _view(session, name)
	if v.get("cam"):
		v["cam_start"] = v["cam"]              # kept to look and pin through; it is no longer a fitted camera
	v["pins"], v["cam"], v["expr"] = [], None, {}
	v["rms_px"] = v["max_px"] = None
	v.pop("pins_used", None)
	return v


# ---------------------------------------------------------------- align one photo (P1-07)
def faces_of(det):
	"""The faces in detect.py's answer for one picture, left to right: [{"box", "px", "uv", "face_px"}]."""
	if det.get("faces"):
		return det["faces"]
	if det.get("found"):
		px = det["px"]
		xs, ys = [p[0] for p in px], [p[1] for p in px]
		return [{"box": [min(xs), min(ys), max(xs), max(ys)], "px": px, "uv": det["uv"], "face_px": det.get("face_px")}]
	return []


def detect_faces_job(session, name, max_faces=6):
	"""Find every face in a photo (job). The faces are left in job.data["faces"], left to right; nothing else changes."""
	v = _view(session, name)
	out = os.path.join(tempfile.gettempdir(), f"faceoff_faces_{os.getpid()}_{abs(hash(name)) % 10000}.json")

	def found(job, step):
		det = E._read_json(out)[0]
		E._remove_temp(out)
		if det.get("error"):              # not "no face found": the file could not be read at all
			raise RuntimeError(f"the picture of {name} {det['error']}")
		job.data["faces"] = faces_of(det)
	return J.Job("find faces", [J.ProcessStep("Finding faces", _detect_cmd(session, [v["path"]], out, max_faces),
	                                         weight=1.0, on_done=found,
	                                         what="face detection (needs the system Python with mediapipe)")])


def turn_head(session, name, degrees):
	"""Start the photo's camera with the head turned `degrees` about its vertical axis (help for profile photos).
	A photo with no fitted camera turns the camera it starts from (it is given one if it has none), so a photo
	in which no face is found can be brought to the right side before it is pinned by hand."""
	v = _view(session, name)
	key = "cam" if v.get("cam") else "cam_start"
	if key == "cam_start":
		E.start_camera(session, v)
	c = E.rest_coords(E.head_object(session)).mean(0)
	a = math.radians(degrees)
	Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
	R, t = np.array(v[key]["R"]), np.array(v[key]["t"])
	v[key] = {"R": (R @ Rz).tolist(), "t": (t + R @ (c - Rz @ c)).tolist()}
	return True


def realign_apply(session, name, faces, index=0, turn=0.0):
	"""Put the head on this photo again using face number `index` (left to right) of `faces`: its automatic pins
	replace the old ones, hand pins stay, the camera is solved again (pose only, starting from where it is, or from
	the head turned `turn` degrees), then a quick shape fit. Returns the solver's report."""
	v = _view(session, name)
	if not faces:
		return {"ok": False, "why": "no face found; place pins by hand"}
	face = faces[min(max(index, 0), len(faces) - 1)]
	lm_vert = session["bind"]["lm_vert"]
	auto = E.auto_pins(lm_vert, face["uv"], face.get("px"), v["size"][0])       # P2-00: with each point's depth ("z")
	v["pins"] = auto + _manual(v["pins"])
	v["found"] = True
	v["face_index"] = int(index)
	if len(faces) > 1:
		v["faces"] = len(faces)                # several faces, and this one was chosen (engine.several_faces)
	if turn and not v.get("cam"):
		turn = 0.0                             # a photo that is not fitted starts from the solver's own placing
	if turn:
		turn_head(session, name, turn)
	rep = E.solve(session, pose_only=True)
	if rep.get("ok"):
		rep = E.solve(session, quick=True)
	return rep
