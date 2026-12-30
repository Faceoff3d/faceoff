# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off cameras for photos without a found face (P2-02): one of the Better fit features (fit_extras.FEATURES).

A photo where the face finder finds nothing (the back of the head, a profile, a small face in a full-body photo) gets
a camera from the head's outline in it (outline_camera.py). It runs after a full fit of the photos that have faces,
with the shape as it is:

    after(...)    each photo with no face and no camera of its own is cut out (segment.py) and its camera is found:
                  cam, cam_source "outline", cam_score (the silhouette overlap, 0 to 1) and needs_hint when the
                  placement is unsure (overlap under 0.80, or two turns far apart that score alike)
    hint(...)     "which way does the head face?" (Front, Left, Back, Right; --hint on the command line): the
                  placement again, with only turns within 45 degrees of the answer tried; cam_source "hint"
    before(...)   with the outline on (Outline strength above 0) such a photo's outline shapes the head at half
                  the weight of a photo with a face, once its camera is sure (overlap 0.85 or more) or the user said
                  from where it was taken; it never moves the cameras of the others, and its own is held
    row_note(...) "placed from outline, overlap 93 %" beside the photo, and the question when it needs a hint
    reset(...)    Start over
    picture_changed(...)  (views.py: another file, or turned) the old picture's cut-out, mask and camera source go

Photos placed by hand pins (six or more, no automatic ones) are left alone: their camera comes from the pins.
Without OpenCV (segment.py) nothing here can run: the photo keeps what it had and the log says so.
"""
import os

import numpy as np

from . import fit_extras as FX
from . import outline_camera as OC

SHARE = 0.5                # the outline of such a photo pulls at half the weight of one with a face
SURE = 0.85                # the overlap from which the placement takes part in the shape without being asked
LABELS = {0.0: "front", 90.0: "right", 180.0: "back", 270.0: "left"}


def _engine():
	from . import engine as E
	return E


def _outline():
	from . import fit_outline as FO
	return FO


def has_face(view):
	return bool(view.get("found")) and any(p.get("kind") == "auto" for p in view.get("pins") or [])


def candidates(session):
	"""The photos this feature places: switched on, no face found, and no camera yet."""
	out = []
	for v in session.get("views") or []:
		if not v.get("enabled", True) or has_face(v):
			continue
		if v.get("cam"):
			continue                                   # it has one (from pins, or placed already: a camera stays until a hint, Start over
			                                           # or a new picture takes it away, so that full fits stay repeatable)
		out.append(v)
	return out


NECK = 0.10      # metres of neck below the chin that take part in the second look at a side-on photo (_with_neck)
SIDE = 45.0      # degrees either side of a true profile that count as side-on
BACK = 65.0      # up to here the markings are still tried, from two starts that must agree (_two_starts)
TIP = 15.0       # degrees behind the side that the second of those starts sets out from
BEHIND = 20.0    # degrees behind the side that a side-on photo is also looked for from (_side_starts)
LEAST_COVER = 0.6  # a camera whose outline covers less of the person than this is not taken, whatever its markings say
AGREE = 8.0      # degrees the two answers may differ by
SKIN_SHARE = 0.4 # of the head's part of the person that must be skin for the photo to show a face from the side


def _head(session, neck=0.0):
	"""(X, N, hair) of the head above the chin (and `neck` metres below it) as it is now."""
	from . import regions as RG
	E = _engine()
	ob = E.head_object(session)
	X0 = E.rest_coords(ob)
	X = E.current_coords(session)
	N = E.rest_normals(ob)
	chin = float((session.get("bind") or {}).get("chin_z", X[:, 2].max() - 0.24))
	keep = X[:, 2] >= chin - neck
	hair = np.asarray(RG.classify(X0, RG.landmarks(session, X0))) == RG.REGIONS.index("skull")
	return X[keep], N[keep], hair[keep]


def _small(session, view):
	"""The photo's class picture (segment.py), found now when it is not there yet; None when there is none."""
	FO = _outline()
	info = view.get("outline")
	if not (isinstance(info, dict) and info.get("file") and FO._has_outline(view)):      # none, or its file is gone
		view["outline"] = None
		FO.ensure_outlines(session, [view["name"]])
		info = view.get("outline")
	if not (isinstance(info, dict) and info.get("file")):
		return None
	d = np.load(info["file"])
	return d["small"] if "small" in d.files else None


def _others(session, X, view):
	"""The lens and the distance the session's other photos have: medians over the photos with a camera from a face."""
	fs, ds = [], []
	c = (X.min(0) + X.max(0)) / 2.0
	for v in session.get("views") or []:
		if v is view or not v.get("cam") or v.get("cam_source", "pins") != "pins":
			continue
		R, t = np.asarray(v["cam"]["R"], float), np.asarray(v["cam"]["t"], float)
		fs.append(float(v["f"]))
		ds.append(float(np.linalg.norm(-R.T @ t - c)))
	return (float(np.median(fs)) if fs else None), (float(np.median(ds)) if ds else None)


def prepare(session, names=None):
	"""Cut out the photos that have no face before the fit, so that the fit itself (on the main thread) only has the
	placement to do. Photos that have an outline already are left alone. Never raises."""
	try:
		todo = [v["name"] for v in candidates(session) if names is None or v["name"] in names]
		if todo:
			_outline().ensure_outlines(session, todo)
	except Exception as e:                     # noqa: BLE001
		_engine().log(f"the outlines of photos without a face could not be found now ({type(e).__name__}: {e})")


def skin_mask(view):
	"""A skin mask for the texture from the photo's cut-out (segment.py's skin class at the photo's own size, the fringe of hair
	taken off by growing everything else): the path of a PNG beside the outline, or None. The texture bakes such a photo through it
	and so takes the bare skin of the neck, the ear and the cheek and none of the hair."""
	info = view.get("outline")
	src = info.get("mask") if isinstance(info, dict) else None
	if not src or not os.path.exists(src):
		return None
	path = os.path.join(os.path.dirname(src), f"skin_{view['name']}.png")
	try:
		from PIL import Image, ImageFilter
	except ImportError:                     # Blender's own Python has no PIL: same steps with numpy and bpy
		lab = _read_labels(src)
		skin = (lab == OC.SKIN).astype(np.float32)
		skin = _blur(_min_filter(skin, 2 * max(2, round(lab.shape[1] / 128)) + 1), 2.0)
		_write_grey(skin, path)
		return path
	lab = np.asarray(Image.open(src))
	skin = Image.fromarray(((lab == OC.SKIN) * 255).astype(np.uint8))
	skin = skin.filter(ImageFilter.MinFilter(2 * max(2, round(lab.shape[1] / 128)) + 1))
	skin.filter(ImageFilter.GaussianBlur(2)).save(path)
	return path


def _read_labels(src):
	"""The label PNG as integers (rows from the top), read through Blender."""
	import bpy
	img = bpy.data.images.load(src, check_existing=False)
	try:
		img.colorspace_settings.name = "Non-Color"
		w, h = img.size
		px = np.empty(w * h * img.channels, np.float32)
		img.pixels.foreach_get(px)
		return np.rint(px.reshape(h, w, img.channels)[::-1, :, 0] * 255).astype(np.int32)
	finally:
		bpy.data.images.remove(img)


def _min_filter(a, k):
	"""Square minimum filter of odd size k (PIL's MinFilter), edges repeated."""
	r = k // 2
	for axis in (0, 1):
		p = np.pad(a, [(r, r) if i == axis else (0, 0) for i in range(2)], mode="edge")
		n = a.shape[axis]
		a = np.min([np.take(p, range(i, i + n), axis=axis) for i in range(k)], axis=0)
	return a


def _blur(a, sigma):
	"""Gaussian blur (PIL's GaussianBlur radius is its sigma), edges repeated."""
	r = int(3 * sigma)
	g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
	g /= g.sum()
	for axis in (0, 1):
		p = np.pad(a, [(r, r) if i == axis else (0, 0) for i in range(2)], mode="edge")
		n = a.shape[axis]
		a = sum(w * np.take(p, range(i, i + n), axis=axis) for i, w in enumerate(g))
	return a


def _write_grey(a, path):
	"""Write a 0..1 array (rows from the top) as a PNG through Blender."""
	import bpy
	h, w = a.shape
	img = bpy.data.images.new("faceoff_skin_mask", w, h, alpha=False)
	try:
		img.colorspace_settings.name = "Non-Color"
		v = np.clip(a[::-1], 0, 1).astype(np.float32)
		img.pixels.foreach_set(np.stack([v, v, v, np.ones_like(v)], -1).ravel())
		img.filepath_raw = path
		img.file_format = "PNG"
		img.save()
	finally:
		bpy.data.images.remove(img)


def _with_neck(session, view, small, f, first):
	"""A profile's camera, looked at again with the neck. Cut at the chin, the silhouette of a profile looks much like
	that of a head turned 60 degrees, and such photos were placed up to 32 degrees off; the neck's slant and depth tell
	them apart (ten made-up profiles, 14 December 2026, tools/universal_faces.py: mean error 20 degrees without, 10
	with). Only for a photo the first look found side-on and that shows mostly skin: a back view, a hood or a
	silhouette drawn without a neck keeps the first answer."""
	side = 90.0 if abs(first["yaw"] - 90.0) <= SIDE else 270.0 if abs(first["yaw"] - 270.0) <= SIDE else None
	if side is None:
		return first
	person = (small > 0) & (small != OC.CLOTHES)
	rows = np.where(person.any(1))[0]
	if not len(rows):
		return first
	top = person[:rows[0] + max(1, (rows[-1] - rows[0]) // 2)]
	if (small[:len(top)][top] == OC.SKIN).mean() < SKIN_SHARE:
		return first
	X, N, hair = _head(session, neck=NECK)
	again = OC.place(X, N, hair, small, view["size"], f, hint=first["yaw"],
	                 hold=_others(session, X, view)[1])
	if again is None or again["iou"] < SURE:
		return first
	again["needs_hint"] = first["needs_hint"]
	return again


def _grey(path, longest=640):
	"""A photo as grey values 0..1, rows from the top, about `longest` pixels on its longer side (read through Blender)."""
	import bpy
	img = bpy.data.images.load(path, check_existing=False)
	try:
		w, h = img.size
		px = np.empty(w * h * img.channels, np.float32)
		img.pixels.foreach_get(px)
		a = px.reshape(h, w, img.channels)[::-1]
		a = a[:, :, :3].mean(2) if img.channels >= 3 else a[:, :, 0]
		k = max(1, int(round(max(w, h) / float(longest))))
		if k > 1:
			a = a[:h // k * k, :w // k * k].reshape(h // k, k, w // k, k).mean((1, 3))
		return np.array(a, np.float32)
	finally:
		bpy.data.images.remove(img)


def _two_starts(session, view, small, f, r, d_med, refine):
	"""The markings' camera of a photo taken from a little behind a side: found from two different starts, and taken
	only when both end up trusted and within AGREE degrees of each other, else None. From behind little skin is shared
	with the photos that have a face, and one start alone can end far off with a good-looking agreement."""
	from . import profile_align as PA
	side = 90.0 if r["yaw"] < 180.0 else 270.0
	towards_back = side + (TIP if side == 90.0 else -TIP)
	got = []
	for neck, hint in ((NECK / 2, None), (0.0, towards_back)):
		yield
		X, N, hair = _head(session, neck=neck)
		start = OC.place(X, N, hair, small, view["size"], f, hint=hint, hold=d_med, yaws=None if hint is None else [hint])
		g = None if start is None else (yield from refine(start))
		if g is None or g["score"] < PA.GOOD:
			return None
		got.append(g)
	apart = np.degrees(np.arccos(np.clip((np.trace(got[0]["R"].T @ got[1]["R"]) - 1) / 2, -1.0, 1.0)))
	return max(got, key=lambda g: g["score"]) if apart <= AGREE else None


def _side_starts(session, view, small, f, yaw, d_med, refine, outline):
	"""The markings' camera of a side-on photo, looked for from the true side and from a little behind it as well, with
	and without the neck: the trusted answers. The outline puts a profile too far to the front as a rule (60 to 75
	degrees for 90), and from there the search can stop at a false agreement (one made-up face stood 35 degrees off)."""
	from . import profile_align as PA
	side = 90.0 if yaw < 180.0 else 270.0
	behind = side + (BEHIND if side == 90.0 else -BEHIND)
	got = []
	for neck, turn in ((0.0, behind), (NECK, side), (NECK, behind)):
		yield
		X, N, hair = _head(session, neck=neck)
		start = OC.place(X, N, hair, small, view["size"], f, hint=turn, hold=d_med, yaws=[turn])
		g = None if start is None else (yield from refine(start))
		if g is not None and g["score"] >= PA.GOOD and outline(g["R"], g["t"]) >= LEAST_COVER:
			got.append(g)
	return got


def _by_markings(session, view, small, f, r, d_med=None, hint=None):
	"""The camera of an outline-placed photo, turned and moved until it shows the same skin markings as the photos with
	a face do at the same places of the head (profile_align.py). The outline alone leaves a profile's turn uncertain by
	tens of degrees. Returns r, or r with the better camera; needs two photos with a face.
	A generator (profile_align.refine_steps): its return value is that camera."""
	from . import profile_align as PA
	E = _engine()
	others = [v for v in session["views"] if v is not view and v.get("enabled", True) and v.get("cam") and has_face(v)
	          and v.get("cam_source", "pins") == "pins" and os.path.exists(v["path"])]
	# side-on photos, and those from a little behind a side (two starts must agree there, and the user's own direction
	# is kept): a back view shares no skin with the photos that have a face, and what it "agrees" with is chance
	gap = min(abs(r["yaw"] - 90.0), abs(r["yaw"] - 270.0))
	if gap > BACK or (gap > SIDE and hint is not None) or len(others) < 2 or not os.path.exists(view["path"]):
		return r
	ob = E.head_object(session)
	X, N = E.current_coords(session), E.rest_normals(ob)
	chin = float((session.get("bind") or {}).get("chin_z", X[:, 2].max() - 0.24))
	polys = [list(p.vertices) for p in ob.data.polygons if all(X[i, 2] >= chin - NECK for i in p.vertices)]
	used = sorted({i for p in polys for i in p})
	if len(used) < PA.LEAST:
		return r
	# the vertices and the middle of every polygon: enough places for the markings to be told apart
	middles = np.array([X[p].mean(0) for p in polys])
	normals = np.array([N[p].sum(0) for p in polys])
	normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
	P, PN = np.concatenate([X[used], middles]), np.concatenate([N[used], normals])
	head = OC.Head(*_head(session, neck=NECK))
	target = OC.Target(small, view["size"], f)

	def outline(R, t):
		return OC.cover(head, target, R, t)
	refs = [(_grey(v["path"]), np.asarray(v["cam"]["R"], float), np.asarray(v["cam"]["t"], float), float(v["f"]))
	        for v in others]
	refs = PA.prepared(P, refs)              # once for all the starts
	grey = _grey(view["path"])

	def refine(start):
		return PA.refine_steps(P, PN, refs, grey, start["R"], start["t"], f, outline=outline)
	if gap <= SIDE:
		got = yield from refine(r)
		# before -1: the outline's camera shared too little skin with the other photos to be compared at all
		mine = [] if got is None or got["before"] <= -1.0 or got["score"] < PA.GOOD or got["score"] < got["before"] + PA.GAIN else [got]
		mine += yield from _side_starts(session, view, small, f, r["yaw"], d_med, refine, outline)
		if hint is not None:                 # the user's own direction is kept
			mine = [g for g in mine if OC._angle_gap(OC.yaw_of(g["R"]), hint) <= OC.HINT_REACH]
		if not mine:
			return r
		got = max(mine, key=lambda g: PA.worth(g["score"], g["points"], outline(g["R"], g["t"])))
		had = outline(r["R"], r["t"])
	else:
		got = yield from _two_starts(session, view, small, f, r, d_med, refine)
		if got is None:
			return r
		had = outline(r["R"], r["t"])
	# both covers are measured on the same head, with its neck: r["iou"] may come from a head cut at the chin
	cover = outline(got["R"], got["t"])
	if cover < had - 0.1:
		return r
	moved = np.degrees(np.arccos(np.clip((np.trace(np.asarray(r["R"]).T @ got["R"]) - 1) / 2, -1.0, 1.0)))
	E.log(f"{view['name']}: camera checked against the photos with a face: moved {moved:.0f} degrees, "
	      f"agreement {got['score']:.2f}")
	# "checked": two starts agreed on it, which says more than the outline's overlap does (from behind, the hair's
	# volume decides that: the made-up and test photos' wrong cameras overlapped better than the right ones)
	return dict(r, R=got["R"], t=got["t"], iou=float(cover), yaw=OC.yaw_of(got["R"]), needs_hint=False,
	            checked=gap > SIDE)


def place_view(session, view, hint=None):
	"""Find the camera of one photo from its outline; stores it and returns the answer of outline_camera.place, or
	None when it could not be done (no outline, no head)."""
	from . import profile_align as PA
	return PA.run(place_view_steps(session, view, hint))


def place_view_steps(session, view, hint=None):
	"""place_view() in pieces (a generator; its return value is place_view's answer)."""
	E = _engine()
	small = _small(session, view)
	if small is None:
		return None
	X, N, hair = _head(session)
	f_med, d_med = _others(session, X, view)
	no_exif = abs(float(view.get("focal_35mm") or 0) - float(session["settings"].get("default_focal_35mm", 35.0))) < 1e-6
	f = f_med if (f_med and no_exif) else float(view["f"])
	r = OC.place(X, N, hair, small, view["size"], f, found=bool(view.get("found")), hint=hint, hold=d_med)
	if r is None:
		return None
	if hint is None and not view.get("found"):
		r = _with_neck(session, view, small, f, r)
	if not view.get("found"):
		try:
			r = yield from _by_markings(session, view, small, f, r, d_med=d_med, hint=hint)
		except Exception as e:           # noqa: BLE001 - the outline's camera still stands
			_engine().log(f"{view['name']}: the camera could not be checked against the photos with a face "
			              f"({type(e).__name__}: {e})")
	view["f"] = float(f)
	view["cam"] = {"R": np.asarray(r["R"]).tolist(), "t": np.asarray(r["t"]).tolist()}
	view.pop("cam_start", None)
	view["cam_source"] = "hint" if hint is not None else "outline"
	view["cam_score"] = round(float(r["iou"]), 3)
	view["needs_hint"] = bool(r["needs_hint"])
	view["cam_checked"] = bool(r.get("checked"))
	try:
		path = skin_mask(view)
	except Exception as e:                  # noqa: BLE001 - without it the photo stays out of the texture
		_engine().log(f"{view['name']}: no skin mask for the texture ({type(e).__name__}: {e})")
		path = None
	if path and (not view.get("mask_override") or view.get("mask_auto")):
		view["mask_override"], view["mask_auto"] = path, True
	view["rms_px"] = view["max_px"] = None
	view["pins_used"] = 0
	E.log(f"{view['name']}: no face found; camera placed from the outline: turn {r['yaw']:.0f} degrees, overlap "
	      f"{r['iou']:.2f}" + (", unsure: which way does the head face?" if r["needs_hint"] else ""))
	return r


def place_all(session):
	"""Every candidate photo, after a full fit. Returns the names placed."""
	from . import profile_align as PA
	return PA.run(place_all_steps(session))


def place_all_steps(session):
	"""place_all() in pieces: the job that adds photos runs it a tick at a time (ui.add_fit_steps), so that placing
	does not hold Blender for seconds. A generator; its return value is place_all's answer."""
	done = []
	for v in candidates(session):
		hint = v.get("yaw_hint") if v.get("cam_source") == "hint" else None       # Start over keeps the direction the user gave
		yield
		try:
			if (yield from place_view_steps(session, v, hint)) is not None:
				done.append(v["name"])
			elif not v.get("cam"):
				v["needs_hint"] = True              # no outline to place it from: the four buttons give it a starting camera
		except Exception as e:                  # noqa: BLE001 - one photo that cannot be placed must not stop the rest
			_engine().log(f"{v['name']}: the camera could not be placed from the outline ({type(e).__name__}: {e})")
	return done


def _drop_auto_mask(view):
	"""The skin mask made from a photo's cut-out goes; a mask the user painted stays."""
	if view.get("mask_auto"):
		view["mask_override"] = ""
		view.pop("mask_auto", None)


def picture_changed(session, view, replaced=False):
	"""The photo shows another picture (replaced) or has been turned (views.py): what was read from the old one
	goes. A turned photo keeps its camera (it turns with the picture); its cut-out is made again when wanted."""
	view["outline"] = view["outline_px"] = view["skull_out_px"] = None
	_drop_auto_mask(view)
	if replaced:
		view.update(cam_source="pins", cam_score=None, needs_hint=False, yaw_hint=None)
		view.pop("cam_checked", None)
		view.pop("conf_bar", None)
	session["hints"] = [h for h in session.get("hints") or [] if h.get("photo") != view["name"]]      # drawn on the old one


def _remask(session):
	"""A photo placed from its outline whose automatic skin mask went (it was turned) gets it again."""
	for v in session.get("views") or []:
		if (v.get("enabled", True) and v.get("cam") and v.get("cam_source") in ("outline", "hint") and not has_face(v)
		        and not v.get("mask_override")):
			try:
				if _small(session, v) is None:
					continue
				path = skin_mask(v)
				if path:
					v["mask_override"], v["mask_auto"] = path, True
			except Exception as e:              # noqa: BLE001 - without it the photo stays out of the texture
				_engine().log(f"{v['name']}: no skin mask for the texture ({type(e).__name__}: {e})")


# ---------------------------------------------------------------- fit_extras hooks
def after(session, report, pairs, quick=False, pose_only=False):
	E = _engine()
	for v, _ in pairs:         # a photo that a face or hand pins now hold: its camera comes from the pins, not from its outline
		if v.get("cam_source") not in ("outline", "hint"):
			continue
		face = has_face(v)         # a face again: Reset view, then Align this photo
		if face or sum(1 for p in v["pins"] if p["kind"] == "manual") >= E.HAND_MIN_PINS:
			v["cam_source"], v["needs_hint"] = "pins", False
			v.pop("cam_checked", None)
			if face:
				v["cam_score"] = None
				_drop_auto_mask(v)         # hair-free, for a photo without a face
	if quick or pose_only:
		return
	place_all(session)
	_remask(session)


def hint(session, view, yaw):
	"""A direction hint: place the photo's camera near that turn. True when it is placed."""
	if has_face(view) or (view.get("cam") and view.get("cam_source", "pins") == "pins"):
		return False
	if yaw is None:
		return False
	try:
		return place_view(session, view, float(yaw)) is not None
	except Exception as e:                      # noqa: BLE001
		_engine().log(f"{view['name']}: the direction hint could not be used ({type(e).__name__}: {e})")
		return False


def _joins(view):
	E = _engine()
	return (E.outline_placed(view) and not view.get("pins") and not has_face(view)
	        and (view.get("cam_source") == "hint" or bool(view.get("cam_checked")) or (view.get("cam_score") or 0.0) >= SURE))


def before(session, pairs, basis, X0, normals, quick=False, pose_only=False, stage="shape"):
	"""Photos with no face: those placed from their outline hold that camera and lens, and (outline on) their outline
	shapes the head at half the weight of a photo with a face. A photo of this kind with hand pins gets the same pull
	(its camera comes from the pins then, and the outline never moves it). Nothing for a quick re-fit or a drag."""
	mine = [(v, sv) for v, sv in pairs if _joins(v)]
	for v, sv in mine:
		sv.lock_focal, sv.f = True, float(v["f"])
		sv.R, sv.t = np.asarray(v["cam"]["R"], float), np.asarray(v["cam"]["t"], float)
	FO = _outline()
	if stage != "shape" or quick or pose_only or FO.strength(session) <= 0:
		return None
	pinned = [(v, sv) for v, sv in pairs if not has_face(v) and v.get("pins") and not v.get("generated")]
	todo = mine + pinned
	if not todo:
		return None
	ref = [FO._auto_weight(v, sv) for v, sv in pairs if has_face(v)]
	wsum = float(np.median(ref)) if ref else 0.0
	if wsum <= 0:
		return None
	FO.ensure_outlines(session, [v["name"] for v, _ in todo])
	for v, sv in todo:
		data = FO.outline_data(session, v, None, basis, X0, normals)
		if data is None:
			continue
		data["wsum"] = np.array([wsum])
		data["par"] = np.array([FO.strength(session) * FO.SHARE * SHARE, FO.hair_m(session), 0.0])
		sv.outline = data
	return None


def row_note(view, text):
	if view.get("cam_source") not in ("outline", "hint") or not view.get("cam"):
		return text
	how = "direction given" if view["cam_source"] == "hint" else "placed from outline"
	out = f"{how}, overlap {round(100 * (view.get('cam_score') or 0))} %"
	if view.get("needs_hint"):
		out += ", which way does the head face?"
	return out


def reset(session):
	for v in session.get("views") or []:
		if v.get("cam_source") in ("outline", "hint"):
			v["needs_hint"] = False
			v["cam_score"] = None
			v.pop("cam_checked", None)
