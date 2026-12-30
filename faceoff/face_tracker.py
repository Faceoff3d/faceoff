# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face tracking in the system Python (P4-03 live, P4-04 video): MediaPipe's face landmarker turned into what Face-Off
wants per frame: the 52 ARKit scores in ARKIT_52 order, the head's yaw, pitch and roll (radians, the convention of
anim_io.Track) and the 478 points. No Blender and no Blender's Python: this needs mediapipe, numpy and (for the callers)
OpenCV, which Blender's Python does not have.

    t = FaceTracker(mode="video")           "video": frames in time order with timestamps (a file or a camera);
                                            "image": every frame on its own
    r = t.process(rgb, timestamp_ms)        rgb is a (h, w, 3) uint8 array in the real, un-mirrored orientation
    r.found, r.scores, r.yaw, r.pitch, r.roll, r.points
    t.close()

Never pass a mirrored frame: MediaPipe's left and right are the subject's own, and a mirrored picture swaps them.
"""
import os

import numpy as np

try:
	from . import anim_io as IO
except ImportError:                                  # run from the folder itself (a helper process)
	import anim_io as IO

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(HERE, "models", "face_landmarker.task")


class Result:
	__slots__ = ("found", "scores", "yaw", "pitch", "roll", "points", "matrix")

	def __init__(self, found=False, scores=None, yaw=0.0, pitch=0.0, roll=0.0, points=None, matrix=None):
		self.found, self.yaw, self.pitch, self.roll, self.points, self.matrix = found, yaw, pitch, roll, points, matrix
		self.scores = np.zeros(52) if scores is None else scores


def pose_from_matrix(M):
	"""Yaw, pitch, roll in radians from MediaPipe's 4x4 facial transformation matrix (face model space to camera space:
	x right, y up, z towards the viewer, so the face's own z axis is the direction the nose points).
	yaw: positive when the nose turns towards the subject's left (the image's right for a face looking at the camera);
	pitch: positive when the nose goes down; roll: positive when the top of the head tips towards the subject's left."""
	R = np.asarray(M, float)[:3, :3]
	R = R / np.cbrt(abs(np.linalg.det(R)))
	yaw = np.arctan2(R[0, 2], R[2, 2])
	pitch = np.arcsin(-np.clip(R[1, 2], -1, 1))
	roll = -np.arctan2(R[1, 0], R[1, 1])
	return float(yaw), float(pitch), float(roll)


class FaceTracker:
	def __init__(self, model=None, mode="video", confidence=0.5):
		import mediapipe as mp
		from mediapipe.tasks import python as mpt
		from mediapipe.tasks.python import vision
		self._mp = mp
		self.mode = mode
		running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
		with open(model or DEFAULT_MODEL, "rb") as f:     # handed over in memory: MediaPipe cannot open a non-English path
			weights = f.read()
		self.lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
			base_options=mpt.BaseOptions(model_asset_buffer=weights), running_mode=running, num_faces=1,
			min_face_detection_confidence=confidence, min_face_presence_confidence=confidence,
			min_tracking_confidence=confidence, output_face_blendshapes=True, output_facial_transformation_matrixes=True))
		self._order = None
		self._last_ts = -1

	def process(self, rgb, timestamp_ms=0):
		mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
		if self.mode == "video":
			ts = max(int(timestamp_ms), self._last_ts + 1)         # MediaPipe wants strictly rising timestamps
			self._last_ts = ts
			r = self.lm.detect_for_video(mp_image, ts)
		else:
			r = self.lm.detect(mp_image)
		if not r.face_landmarks or not r.face_blendshapes:
			return Result()
		cats = r.face_blendshapes[0]
		if self._order is None:
			index = {c.category_name: i for i, c in enumerate(cats)}
			self._order = [index.get(n, -1) for n in IO.ARKIT_52]
		scores = np.array([cats[i].score if i >= 0 else 0.0 for i in self._order])
		h, w = rgb.shape[:2]
		pts = np.array([[p.x * w, p.y * h, p.z * w] for p in r.face_landmarks[0]])
		yaw = pitch = roll = 0.0
		M = None
		if r.facial_transformation_matrixes:
			M = np.array(r.facial_transformation_matrixes[0])
			yaw, pitch, roll = pose_from_matrix(M)
		return Result(True, scores, yaw, pitch, roll, pts, M)

	def close(self):
		try:
			self.lm.close()
		except Exception:
			pass
