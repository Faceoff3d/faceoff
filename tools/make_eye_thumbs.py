# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Render the eye colour thumbnails of the Eyes panel (P9-03): one 96 x 96 picture per preset.

    "C:\\Program Files\\Blender Foundation\\Blender 5.0\\blender.exe" -b --factory-startup -P tools/make_eye_thumbs.py

Writes faceoff/data/eyes/thumbs/<preset>.png for every colour in faceoff/data/eyes/eye_presets.json, and custom.png
(a neutral grey eye for "Custom"). Each is Face-Off's own eyeball (the High mesh) with Face-Off's own eye material,
seen from the front on a clear background: our own renders, recorded in assets/ASSETS.md. Run it again after a
preset or the eye material changes.
"""
import math
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from faceoff import eye_materials as EM  # noqa: E402
from faceoff import eyes as EY  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "faceoff", "data", "eyes", "thumbs")
SIZE = 96


def main():
	os.makedirs(OUT, exist_ok=True)
	bpy.ops.wm.read_factory_settings(use_empty=True)
	sc = bpy.context.scene
	for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
		try:
			sc.render.engine = eng
			break
		except TypeError:
			pass
	sc.render.resolution_x = sc.render.resolution_y = SIZE
	sc.render.resolution_percentage = 100
	sc.render.film_transparent = True
	sc.render.image_settings.file_format = "PNG"
	sc.render.image_settings.color_mode = "RGBA"
	sc.view_settings.view_transform = "Standard"
	sc.eevee.taa_render_samples = 64
	world = bpy.data.worlds.new("thumb")
	world.use_nodes = True
	bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
	bg.inputs[0].default_value = (0.5, 0.5, 0.5, 1)
	bg.inputs[1].default_value = 0.6
	sc.world = world
	session = {"eyes": EY.default_block("ball"), "followers": []}
	session["eyes"]["level"] = "high"
	ball = EY.build_eyeball("thumb", 0.012, "high")
	sc.collection.objects.link(ball)
	mat = EM._eye_material(ball)
	ball.data.materials.clear()
	ball.data.materials.append(mat)
	ball.data.materials.append(mat)
	cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
	cam.data.type = "ORTHO"
	cam.data.ortho_scale = 0.0185
	cam.location = (0.0, -0.3, 0.0)
	cam.rotation_euler = (math.radians(90), 0.0, 0.0)
	sc.collection.objects.link(cam)
	sc.camera = cam
	light = bpy.data.objects.new("key", bpy.data.lights.new("key", "AREA"))
	light.data.shape = "DISK"
	light.data.size = 0.08
	light.data.energy = 3.0
	light.location = (-0.14, -0.42, 0.16)
	light.rotation_euler = (math.radians(70), 0.0, math.radians(-18))
	sc.collection.objects.link(light)
	todo = [(k, EM.PRESETS[k]) for k in list(EM.ORDER) + list(EM.EFFECTS)]
	todo.append(("custom", {**EM.DEFAULT, "inner": [128, 128, 128], "outer": [90, 90, 90], "ring": 0.5}))
	for name, preset in todo:
		p = dict(EM.DEFAULT)
		p.update({k: v for k, v in preset.items() if k != "label"})
		EM._write(mat, p, session)
		sc.render.filepath = os.path.join(OUT, name + ".png")
		bpy.ops.render.render(write_still=True)
		print("[thumbs]", name, flush=True)


main()
