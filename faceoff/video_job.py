# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Video to animation inside Blender (P4-04): the job that tracks a video file and puts the result on the head.

    export_head_model(session, path)      the head's face-point vertices and its shapes' offsets there, for track.py's Precise mode
    make_job(head, video, mode=..., ...)  a jobs.Job: tracking (video.py), fitting and smoothing (track.py), then the action
    run(head, video, ...)                 the same, run to the end here (command line, tests)
    apply_result(head, npz, ...)          a track.py answer as keys on the head (also used for a cancelled, partial job)

The long parts are system-Python processes that jobs.ProcessStep watches, so Blender keeps drawing and Cancel works. Cancel keeps
what is done: video.py rewrites its archive every few seconds of video, and a cancelled job turns that into an animation of the
part that was read. The action is named after the video file (as a loaded CSV is), laid out as a loaded CSV is (anim_apply.apply_track:
bulk linear keys on the head's shapes and on its eyes and brows, rotation on the head and those parts), at the scene's frame rate on
whole frames, from the start frame; the scene's frame range is set to it, and the video's sound goes in as a strip.
"""
import json
import os
import shutil
import tempfile

import bpy
import numpy as np

from . import anim_apply as A
from . import anim_io as IO
from . import blendshapes as B
from . import engine as E
from . import jobs

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ("fast", "precise")


class VideoError(RuntimeError):
	pass


def _python():
	return E.env_setting("PYTHON", "python")


def export_head_model(session, path):
	"""Write the model Precise mode fits: for each face point bound to the head, its vertex position (the fitted shape when there is
	one) and the offset each ARKit shape key gives that vertex. Needs the session's `bind` (made by engine.bind)."""
	head = E.head_object(session)
	bind = session.get("bind")
	if not bind:
		E.bind(session)
		bind = session["bind"]
	ids = np.array(bind["lm_vert"][:468])
	ok = np.nonzero(ids >= 0)[0]
	verts = ids[ok]
	base = E.rest_coords(head)
	X0 = E.current_coords(session)[verts]
	names = B.present(head)
	if not names:
		raise VideoError("The head has no ARKit shapes. Create them first.")
	D = np.stack([E.key_coords(head, n)[verts] - base[verts] for n in names])
	np.savez(path, ids=ok, X0=X0, D=D, names=np.array(names))
	return {"landmarks": int(len(ok)), "shapes": len(names)}


def video_name(path):
	return os.path.splitext(os.path.basename(path))[0] or "video"


def add_sound(scene, video, start):
	"""The video's sound as a strip from the start frame. Returns True when a strip was added (False: the video has no sound, or
	Blender could not read it)."""
	try:
		se = scene.sequence_editor or scene.sequence_editor_create()
		strips = se.strips if hasattr(se, "strips") else se.sequences
		for s in list(strips):
			if s.name == "Face-Off " + video_name(video):
				strips.remove(s)
		strip = strips.new_sound("Face-Off " + video_name(video), video, 1, int(start))
		if strip is not None and strip.frame_final_duration > 1:
			return True
		if strip is not None:                        # a video with no sound gives an empty strip: take it out again
			strips.remove(strip)
		return False
	except (RuntimeError, TypeError, AttributeError, ValueError):
		return False


def apply_result(head, npz, start=1, head_motion="rotation", add_audio=True, video=None, scene=None, resample=True):
	"""Key a track.py answer on the head. Returns the report apply_track gives, plus the frames that were filled in."""
	scene = scene or bpy.context.scene
	try:
		track = IO.read_faceoff_track(npz)
	except IO.AnimError as e:
		raise VideoError(str(e)) from None
	z = np.load(npz, allow_pickle=False)
	meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
	interp = z["interpolated"] if "interpolated" in z.files else np.zeros(track.rows, bool)
	fps = A.scene_fps(scene)
	if resample and track.rows > 1:
		track = IO.resample(track, fps)                  # one key per scene frame, on whole frames
	track.source = video or npz
	if head_motion == "none":
		track.head_rot = None
	rep = A.apply_track(head, track, head_rotation=head_motion != "none" and track.head_rot is not None, start=start, scene=scene,
	                    action_name=video_name(video) if video else None, new_action=True)
	scene.frame_start = int(start)
	scene.frame_end = int(np.ceil(rep["last"]))
	rep["sound"] = bool(add_audio and video and add_sound(scene, video, start))
	gaps = meta.get("gaps") or []
	times = z["times"]
	rep["no_face_frames"] = int(interp.sum())
	rep["no_face_spans"] = [[round(float(times[a]), 2), round(float(times[b]), 2)] for a, b in gaps]
	rep["video_seconds"] = float(times[-1] - times[0]) if len(times) > 1 else 0.0
	rep["video_frames"] = int(len(times))
	rep["mode"] = meta.get("mode")
	rep["track_notes"] = list(meta.get("notes", []))
	rep["finished"] = bool(meta.get("finished", True))
	# processor seconds the two helper processes used (all their threads): the speed that does not depend on what else the machine is doing
	rep["cpu_seconds"] = float((meta.get("video_cpu_seconds") or 0.0) + (meta.get("cpu_seconds") or 0.0))
	return rep


def describe(rep):
	text = f"{rep['action']}: {rep['video_frames']} video frames, {rep['video_seconds']:.1f} s, {rep['mode']} mode"
	if not rep["finished"]:
		text += " (cancelled: the part that was read)"
	if rep["no_face_frames"]:
		text += f"; no face in {rep['no_face_frames']} frames (filled in: " + ", ".join(f"{a}-{b} s" for a, b in rep["no_face_spans"][:4]) + ")"
	if rep.get("sound"):
		text += "; sound added"
	return text + "."


# ---------------------------------------------------------------- the job
def make_job(head, video, session=None, mode="fast", smoothing=0.5, head_motion="rotation", add_audio=True, start=None,
             work_dir=None, on_done=None, neutral="percentile", scene=None, calibrate=True):
	"""A jobs.Job: Find the face in each frame (video.py) > fit and smooth (track.py) > make the animation. `on_done(report)` is
	called with the report when the animation has been made, a cancelled job included (its report says finished False).
	calibrate: measure first what the tracker scores on stills of this head making its own shapes (video_calib.py; kept
	beside the session, so only the first video of a head waits for it), so that the shapes come out at their true size."""
	if mode not in MODES:
		raise VideoError(f"mode must be one of {MODES}")
	if not os.path.exists(video):
		raise VideoError(f"The video file is not there: {video}")
	if not B.present(head):
		raise VideoError("The head has no ARKit shapes. Create them first.")
	scene = scene or bpy.context.scene
	start = scene.frame_current if start is None else start
	own_work = work_dir is None                  # a folder made here is taken away again when the job ends, however it ends
	work = work_dir or tempfile.mkdtemp(prefix="faceoff_video_")
	os.makedirs(work, exist_ok=True)
	paths = {"track": os.path.join(work, "track.npz"), "answer": os.path.join(work, "answer.npz"),
	         "model": os.path.join(work, "head_model.npz"), "calibration": os.path.join(work, "calibration.npz")}
	for p in paths.values():
		if os.path.exists(p):
			os.remove(p)
	py = _python()
	# the face points are kept in both modes: the head's turn and the blinks are read from them (track.py)
	tracking = [py, "-I", os.path.join(HERE, "video.py"), video, paths["track"], "--landmarks"]
	job = jobs.Job("Animation from video", [], data={"paths": paths, "report": None})

	def fitting(j=None):
		return [py, "-I", os.path.join(HERE, "track.py"), paths["track"], paths["answer"], "--mode", mode, "--smoothing", str(smoothing),
		        "--neutral", neutral] + (["--head-model", paths["model"]] if os.path.exists(paths["model"]) else []) + (
		        ["--calibration", paths["calibration"]] if os.path.exists(paths["calibration"]) else [])

	def cleanup():
		if own_work:
			shutil.rmtree(work, ignore_errors=True)

	def prepare(j):
		# the head's own face points: Precise fits the shapes to them, and both modes find the head's turn from them, so both
		# give the same angles. Fast mode goes on without them when the head cannot be bound (MediaPipe's own pose is then used)
		try:
			s = session or E.new_session(head, out_dir=work)
			j.data["head_model"] = export_head_model(s, paths["model"])
		except Exception as e:           # noqa: BLE001 - reported below for Precise, logged for Fast
			if mode == "precise":
				raise VideoError(f"Precise mode needs the head's face points, and they could not be found: {e}") from None
			E.log("video: no head model, MediaPipe's own head pose is used:", e)
			return
		if calibrate:
			# what the tracker reads on this head's own shapes; without it the animation is still made, from the plain scores
			try:
				from . import video_calib
				j.data["calibration"] = video_calib.ensure(s, paths["calibration"])
			except Exception as e:       # noqa: BLE001 - the stills are a refinement, never a reason to fail the job
				E.log("video: the head could not be measured for the tracker, the plain scores are used:", e)
				if os.path.exists(paths["calibration"]):
					os.remove(paths["calibration"])

	def make(j):
		rep = apply_result(head, paths["answer"], start, head_motion, add_audio, video, scene)
		j.data["report"] = rep
		cleanup()
		if on_done:
			on_done(rep)

	def keep_part():
		"""Cancel keeps what is done: fit what video.py had written so far and make that the animation."""
		if job.state != "cancelled" or not os.path.exists(paths["track"]):
			return
		import subprocess
		r = subprocess.run(fitting(), capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
		if r.returncode == 0 and os.path.exists(paths["answer"]):
			rep = apply_result(head, paths["answer"], start, head_motion, add_audio, video, scene)
			rep["finished"] = False
			job.data["report"] = rep
			job.cancel_text = f"Cancelled. Kept the first {rep['video_seconds']:.1f} s of the video as an animation."
			if on_done:
				on_done(rep)
	def ended_early():
		try:
			keep_part()
		finally:
			cleanup()
	job.restore = ended_early
	job.steps = [
		jobs.Immediate("Preparing the head", prepare, weight=0.06),
		jobs.ProcessStep("Finding the face in each frame", tracking, weight=0.7 if mode == "fast" else 0.4, what="Face tracking"),
		jobs.ProcessStep("Fitting the head" if mode == "precise" else "Smoothing", fitting, weight=0.05 if mode == "fast" else 0.5,
		                 what="The animation maker"),
		jobs.Immediate("Making the animation", make, weight=0.05, cancellable=False)]
	return job


def run(head, video, **kw):
	"""Run the job to the end here. Returns its report; raises VideoError with the reason when it failed."""
	job = make_job(head, video, **kw)
	state = job.run_blocking()
	if state != "done":
		raise VideoError(job.error or f"the job ended as {state}")
	return job.data["report"]
