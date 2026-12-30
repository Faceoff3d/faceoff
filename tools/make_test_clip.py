# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Render a test clip of a head performing known ARKit curves (P4-03, P4-04 tests). Runs in Blender:

    blender -b -P tools/make_test_clip.py -- --out <folder> [--seconds 10] [--fps 30] [--size 640] [--blend <head.blend>]
    blender -b <fitted.blend> -P tools/make_test_clip.py -- --out <folder> --current [--object FaceOff_Head]

Without --current it is the male default head; with it, the head of the open file (a fitted, textured head with its own
expression shapes: what a user animates).

Writes <folder>/frames/f0000.png ..., <folder>/truth.csv (the curves in Live Link Face's layout at the clip's rate, head
rotation in radians) and <folder>/truth.json. tools/encode_clip.py turns the frames into a video in the system Python
(Blender has no OpenCV).

The curves: jawOpen opens and closes about four times; both eyes blink at 1, 3, 5 and 8 s, the left eye alone winks at 6 s and
the right alone at 7 s; both mouth corners smile twice (the right one a little later); browInnerUp lifts slowly; the head
turns +/-25 degrees (yaw, over 8 s), nods +/-10 degrees (pitch, over 5 s) and tips +/-8 degrees (roll, over 6.5 s), all
about its turn pivot at the top of the neck (anim_apply.ensure_turn), as a loaded animation turns it. The head is lit from
the front and above, the camera looks at it from the front through an 85 mm lens.
"""
import argparse
import json
import os
import sys

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from faceoff import anim_apply as A  # noqa: E402
from faceoff import anim_io as IO  # noqa: E402
from faceoff import engine as E  # noqa: E402


def bump(t, t0, t1):
	"""0 to 1 and back between t0 and t1, smooth."""
	u = np.clip((t - t0) / (t1 - t0), 0, 1)
	return np.sin(np.pi * u) ** 2


def blink(t, at, dur=0.2):
	return bump(t, at - dur / 2, at + dur / 2)


def curves(fps, seconds):
	t = np.arange(int(round(seconds * fps)) + 1) / fps
	c = {}
	c["jawOpen"] = 0.8 * sum(bump(t, a, a + 1.2) for a in (0.5, 2.6, 4.6, 7.0)) + 0.0
	c["eyeBlinkLeft"] = np.clip(sum(blink(t, a) for a in (1.0, 3.0, 5.0, 6.0, 8.0)), 0, 1)
	c["eyeBlinkRight"] = np.clip(sum(blink(t, a) for a in (1.0, 3.0, 5.0, 7.0, 8.0)), 0, 1)
	c["mouthSmileLeft"] = 0.9 * (bump(t, 1.5, 4.5) + bump(t, 6.5, 9.5))
	c["mouthSmileRight"] = 0.9 * (bump(t, 1.8, 4.8) + bump(t, 6.2, 9.2))
	c["browInnerUp"] = 0.8 * bump(t, 2.0, 7.0)
	c["jawOpen"] = np.clip(c["jawOpen"], 0, 1)
	yaw = np.radians(25) * np.sin(2 * np.pi * t / 8.0)
	pitch = np.radians(10) * np.sin(2 * np.pi * t / 5.0)
	roll = np.radians(8) * np.sin(2 * np.pi * (t - 1.0) / 6.5) * np.clip(t / 1.0, 0, 1)      # starts level
	return t, c, np.stack([yaw, pitch, roll], 1)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--out", required=True)
	ap.add_argument("--seconds", type=float, default=10)
	ap.add_argument("--fps", type=float, default=30)
	ap.add_argument("--size", type=int, default=640)
	ap.add_argument("--blend", default=os.path.join(ROOT, "faceoff", "models", "default_head_male.blend"))
	ap.add_argument("--max-frames", type=int, default=0)
	ap.add_argument("--current", action="store_true", help="use the head of the open file")
	ap.add_argument("--object", default="FaceOff_Head")
	a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
	frames_dir = os.path.join(a.out, "frames")
	os.makedirs(frames_dir, exist_ok=True)
	if not a.current:
		with bpy.data.libraries.load(a.blend, link=False) as (src, dst):
			dst.collections = ["Face-Off Head"]
		bpy.context.scene.collection.children.link(dst.collections[0])
	head = bpy.data.objects[a.object]
	for owner in (head.data.shape_keys, A.turn_object(head)):      # the open file's own animation must not fight the curves
		if owner is not None and owner.animation_data is not None:
			owner.animation_data.action = None
	objs = A.turning(head)
	t, c, rot = curves(a.fps, a.seconds)
	pivot = A.ensure_turn(head)
	tmp = E._TempScene(objs, (a.size, a.size))
	tmp.cam.type = "PERSP"
	tmp.cam.lens = 85
	tmp.cam.clip_start, tmp.cam.clip_end = 0.1, 20
	tmp.cam_ob.location = (0.0, -0.8, 1.56)
	tmp.cam_ob.rotation_euler = (np.radians(90), 0, 0)
	tmp.light.energy = 3.0
	tmp.scene.eevee.taa_render_samples = 6        # the default 64 takes a second a frame; 6 is plenty for a tracker
	tmp.light_ob.rotation_euler = (np.radians(40), 0, np.radians(-15))
	n = len(t) if not a.max_frames else min(len(t), a.max_frames)
	for i in range(n):
		for name, y in c.items():
			for ob in objs:
				k = ob.data.shape_keys
				if k and name in k.key_blocks:
					k.key_blocks[name].value = float(y[i])
		pivot.rotation_euler = (float(rot[i, 1]), float(rot[i, 2]), float(rot[i, 0]))      # pitch X, roll Y, yaw Z
		tmp.render(os.path.join(frames_dir, f"f{i:04d}.png"))
	tmp.close()
	pivot.rotation_euler = (0.0, 0.0, 0.0)
	names = list(c)
	track = IO.Track(names, np.stack([c[k] for k in names], 1)[:n], t[:n], rot[:n], None, a.fps)
	IO.write_livelink_csv(track, os.path.join(a.out, "truth.csv"), fps=a.fps)
	json.dump({"fps": a.fps, "frames": n, "size": a.size, "names": names, "blinks_both": [1, 3, 5, 8],
	           "wink_left": [6], "wink_right": [7], "yaw_deg_peak": 25, "pitch_deg_peak": 10, "roll_deg_peak": 8,
	           "pivot": [round(float(v), 4) for v in pivot.location]}, open(os.path.join(a.out, "truth.json"), "w"), indent=1)
	print("rendered", n, "frames to", frames_dir)


if __name__ == "__main__":
	main()
