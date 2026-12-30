# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off helper, run with the SYSTEM Python (it has mediapipe and PIL; Blender's Python does not).

    python -I detect.py [--max-faces N] [--count-faces N] <out.json> <mediapipe face_landmarker.task> <upright_dir> <image> [<image> ...]

With --count-faces N every picture in which a face is found also gets "n_faces": how many faces (up to N) are at
least 0.4 times as tall as the largest. The count is made by a second finder; the answer in the usual keys is still
the single-face finder's, to the last digit, so counting changes no fit.

With --max-faces N (N above 1) every picture also gets "faces": up to N faces sorted left to right, each with its
"box" ([x0, y0, x1, y1] pixels), "px", "uv" and "face_px"; the first face found stays the answer in the usual keys.

For every picture: the 478 MediaPipe face points, the 52 expression scores, the head turn, the picture
size and the 35 mm-equivalent focal length from EXIF when the camera wrote one. Pictures that are not
stored upright (EXIF orientation), or that Blender cannot open, are saved as upright PNG copies in
<upright_dir> and that copy's path is returned as "path".
Points are returned in pixels ("px") and in Face-Off image units ("uv": from the centre, in units of the
picture width, v down).
"""
import json
import os
import sys

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from PIL import Image, ImageOps

SECOND_FACE = 0.4       # another face this much as tall as the largest counts (the photo checker's rule)
BLENDER_OK = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".tga", ".exr")


def focal_35mm(im):
	try:
		ex = im.getexif()
		sub = ex.get_ifd(0x8769)
		f35 = sub.get(0xA405)            # FocalLengthIn35mmFilm
		return float(f35) if f35 else None
	except Exception:
		return None


def upright_path(updir, source, im):
	"""Where the upright copy of `source` goes: <name>_upright.png, or <name>_upright_2.png and so on when that file
	already holds another picture. Two photos called front.jpg in two folders must not share one copy: the second
	used to replace the first, and the first view then showed the other photo."""
	stem = os.path.splitext(os.path.basename(source))[0]
	k = 1
	while True:
		path = os.path.join(updir, stem + ("_upright.png" if k == 1 else f"_upright_{k}.png"))
		if not os.path.exists(path):
			return path
		try:
			with Image.open(path) as old:
				if old.size == im.size and old.convert("RGB").tobytes() == im.tobytes():
					return path                     # the same picture, found again
		except Exception:
			return path                             # half a file from a run that was stopped: of no use to anyone
		k += 1


def main():
	args = sys.argv[1:]
	max_faces, count_faces = 1, 0
	while args and args[0] in ("--max-faces", "--count-faces"):
		if args[0] == "--max-faces":
			max_faces = max(1, int(args[1]))
		else:
			count_faces = max(0, int(args[1]))
		args = args[2:]
	out, model, updir = args[:3]
	files = args[3:]
	# "PROGRESS <done> <of> <text>" lines tell Blender how far this has got (jobs.ProcessStep reads them)
	print(f"PROGRESS 0 {len(files)} Starting the face finder", flush=True)

	# the model is read here and handed over in memory: MediaPipe cannot open a path with non-English letters in it
	# (an add-on installed under such a user name found no face at all)
	with open(model, "rb") as f:
		weights = f.read()

	def make(conf):
		return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
			base_options=mpt.BaseOptions(model_asset_buffer=weights), num_faces=max_faces,
			min_face_detection_confidence=conf, min_face_presence_confidence=conf,
			output_face_blendshapes=True, output_facial_transformation_matrixes=True))
	strict, lenient = make(0.5), make(0.2)
	counter = None
	if count_faces > 1 and max_faces == 1:
		counter = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
			base_options=mpt.BaseOptions(model_asset_buffer=weights), num_faces=count_faces,
			min_face_detection_confidence=0.5, min_face_presence_confidence=0.5))
	res = []
	for n, path in enumerate(files):
		print(f"PROGRESS {n} {len(files)} Finding faces: photo {n + 1} of {len(files)}", flush=True)
		item = {"source": path, "path": path, "found": False}
		try:                        # the whole read: a cut-off file opens and only fails when its pixels are read
			raw = Image.open(path)
			item["focal_35mm"] = focal_35mm(raw)
			up = ImageOps.exif_transpose(raw)
			changed = up.size != raw.size or (raw.getexif().get(0x0112, 1) not in (1, None))
			im = up.convert("RGB")
		except Exception as e:
			item["error"] = f"cannot open: {e}"
			res.append(item)
			continue
		if changed or not path.lower().endswith(BLENDER_OK):
			os.makedirs(updir, exist_ok=True)
			item["path"] = upright_path(updir, path, im)
			im.save(item["path"])
		w, h = im.size
		item["size"] = [w, h]
		arr = np.asarray(im)
		r = strict.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
		if not r.face_landmarks:
			r = lenient.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
			item["lenient"] = True
		if r.face_landmarks:
			pts = np.array([[p.x * w, p.y * h, p.z * w] for p in r.face_landmarks[0]])
			item["found"] = True
			item["px"] = pts.round(2).tolist()
			item["uv"] = np.stack([(pts[:, 0] - w / 2) / w, (pts[:, 1] - h / 2) / w], 1).round(6).tolist()
			if r.facial_transformation_matrixes:
				M = np.array(r.facial_transformation_matrixes[0])
				R = M[:3, :3] / np.cbrt(abs(np.linalg.det(M[:3, :3])))
				item["yaw"] = round(float(np.degrees(np.arctan2(R[0, 2], R[2, 2]))), 1)
				item["pitch"] = round(float(np.degrees(np.arcsin(-np.clip(R[1, 2], -1, 1)))), 1)
				item["roll"] = round(float(np.degrees(np.arctan2(R[1, 0], R[1, 1]))), 1)
			if r.face_blendshapes:
				item["blendshapes"] = {c.category_name: round(float(c.score), 4) for c in r.face_blendshapes[0]}
			item["face_px"] = round(float(np.linalg.norm(pts[10, :2] - pts[152, :2])), 1)   # forehead top to chin
			if max_faces > 1:
				faces = []
				for lm in r.face_landmarks:
					q = np.array([[p.x * w, p.y * h, p.z * w] for p in lm])
					faces.append({"box": [round(float(q[:, 0].min()), 1), round(float(q[:, 1].min()), 1),
					                      round(float(q[:, 0].max()), 1), round(float(q[:, 1].max()), 1)],
					              "px": q.round(2).tolist(),
					              "uv": np.stack([(q[:, 0] - w / 2) / w, (q[:, 1] - h / 2) / w], 1).round(6).tolist(),
					              "face_px": round(float(np.linalg.norm(q[10, :2] - q[152, :2])), 1)})
				item["faces"] = sorted(faces, key=lambda f: f["box"][0] + f["box"][2])
				tall = [f["face_px"] for f in faces]
				item["n_faces"] = sum(1 for t in tall if t >= SECOND_FACE * max(tall))
			elif counter is not None:
				rc = counter.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
				tall = [float(np.hypot((lm[10].x - lm[152].x) * w, (lm[10].y - lm[152].y) * h)) for lm in rc.face_landmarks]
				item["n_faces"] = sum(1 for t in tall if t >= SECOND_FACE * max(tall)) if tall else 1
		res.append(item)
	json.dump(res, open(out, "w"))
	print(f"PROGRESS {len(files)} {len(files)} Faces found", flush=True)
	print("found", sum(1 for i in res if i["found"]), "of", len(res))


if __name__ == "__main__":
	main()
