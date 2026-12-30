# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Five made-up people whose true head shape is known, each photographed from five angles.

Why: the fit must work for any face, not for one test subject. These five differ in sex, head and face shape,
skin, hair, eyes, lighting, lens and backdrop, and because they are made here their true shape is known to the
vertex, so a fit can be measured against it and against doing nothing (the untouched default head).

No photo of any person is used: everything comes out of this repository (the two default heads, MakeHuman's CC0
targets in faceoff/models/start_targets_*.npz, the eye parts, the hair library). Nothing is downloaded. The result
is the same on every run of the same code (all randomness is seeded).

Run it either way:

    py -3.12 -I tools/universal_faces.py <folder> [--only dark_man fair_woman ...]
    "C:\\Program Files\\Blender Foundation\\Blender 5.0\\blender.exe" -b --factory-startup -P tools/universal_faces.py -- <folder>

(the first starts Blender itself; set BLENDER_EXE if Blender is somewhere else). From a script that already runs
inside Blender: `import universal_faces; universal_faces.make(folder)` (this changes the open file).

What is written:

    <folder>/truth.json                    the people and their photos (the same as below, all in one)
    <folder>/<person>/front.jpg            1024 x 1280 JPEG
    <folder>/<person>/left34.jpg           three-quarter view that shows the person's LEFT cheek
    <folder>/<person>/right34.jpg          ... the right cheek
    <folder>/<person>/left90.jpg           profile, the person's left side
    <folder>/<person>/right90.jpg          profile, the right side
    <folder>/<person>/truth.json           sex, shape sliders, bumps, skin, hair, eyes, light, lens, and per photo the
                                           true camera: R (3x3), t, f in Face-Off's solver convention (x right,
                                           y down, z forward, Xc = R X + t; f in units of the picture width), and
                                           yaw / pitch / roll of the view in degrees
    <folder>/<person>/truth.npz            X  (n, 3) the true head, in the head's rest frame (metres, the frame
                                              engine.current_coords gives for a fitted head)
                                           X0 (n, 3) the untouched default head of that sex, same vertices
                                           face (n,) bool: the face region errors are measured over
                                           tris (m, 3) the head's triangles
    <folder>/<person>/albedo.png           the true skin picture (the head's own UVs), for texture work

Some photos carry the lens in EXIF (FocalLengthIn35mmFilm) and some do not, as real photos do.

The true shape of each person is: the default head, plus MakeHuman's sliders (PEOPLE below), plus smooth mirrored
bumps and a small one-sided one that no slider holds (so the person is not simply "in the model"), with the eyes
seated in the lids exactly as a fit seats them.

Limits, so nobody reads more into a pass than is there: these are renders, not photographs (no pores, simple
light, no make-up, a neutral face, sharp focus), and the shapes are MakeHuman's kind of head.

error(truth, shape, face) is the measure used everywhere: the mean distance in mm over the face region after the
best move, turn and size (absolute size is not scored: photos cannot give it).
"""
import json
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BLENDER_EXE = os.environ.get("BLENDER_EXE") or r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"

SIZE = (1024, 1280)
FRAME_M = 0.42          # height of what a photo shows at the head's distance, metres
VIEWS = (  # name, camera azimuth (positive: the camera goes to the person's left, +X), elevation, roll
	("front", 0.0, 0.0, 0.0),
	("left34", 37.0, 3.0, 1.0),
	("right34", -40.0, -2.0, -1.5),
	("left90", 88.0, 1.0, 0.5),
	("right90", -91.0, -1.0, -0.5),
)

# Each person: sex, sliders (name -> -1..1), bumps (seed, how many, largest mm), skin colour (sRGB of the
# cheek), brows colour, eyes (preset), hair (library style, colour preset), lens (35 mm-equivalent mm), exif,
# lights (list of azimuth, elevation relative to the camera, energy, colour), world (colour, strength, mottled),
# jitter (degrees added to each view's azimuth and elevation).
PEOPLE = {
	"dark_man": {
		"sex": "male", "seed": 11,
		"sliders": {"jaw_wider": 0.45, "nose_wider": 0.8, "nostrils_wider": 0.6, "lips_fuller": 0.85,
		            "mouth_forward": 0.4, "cheekbones": 0.6, "chin_forward": -0.25, "forehead_forward": 0.35,
		            "head_back_deeper": 0.3, "head_deeper": 0.3, "eyes_apart": 0.3},
		"bumps": (6, 2.5), "skin": (0.30, 0.19, 0.14), "brows": (0.05, 0.035, 0.03), "eyes": "dark_brown",
		"hair": ("fo_buzz_3", "black"), "lens": 85, "exif": True,
		"lights": [(-40.0, 40.0, 3.2, (1.0, 0.91, 0.80)), (60.0, 10.0, 0.7, (0.85, 0.90, 1.0))],
		"world": ((0.55, 0.58, 0.62), 0.55, False), "jitter": (2.0, -1.0),
	},
	"fair_woman": {
		"sex": "female", "seed": 23,
		"sliders": {"head_wider": -0.5, "head_taller": 0.25, "jaw_wider": -0.7, "chin_wider": -0.5,
		            "chin_forward": -0.25, "nose_wider": -0.6, "nose_forward": -0.35, "nose_tip_up": 0.45,
		            "eyes_larger": 0.6, "lips_fuller": -0.3, "cheekbones": 0.45, "forehead_taller": 0.25,
		            "head_triangular": 0.35},
		"bumps": (6, 2.5), "skin": (0.86, 0.66, 0.57), "brows": (0.55, 0.40, 0.24), "eyes": "blue",
		"hair": ("ponytail01", "blonde"), "lens": 50, "exif": False,
		"lights": [(15.0, 55.0, 2.2, (0.93, 0.95, 1.0)), (-55.0, 5.0, 1.0, (1.0, 0.97, 0.94))],
		"world": ((0.34, 0.45, 0.55), 0.85, False), "jitter": (-2.0, 2.0),
	},
	"long_man": {
		"sex": "male", "seed": 37,
		"sliders": {"head_taller": 0.4, "head_wider": -0.3, "chin_longer": 0.45, "nose_longer": 0.5,
		            "nose_forward": 0.45, "nose_hump": 0.55, "mouth_wider": -0.25, "brows_higher": -0.35,
		            "eyes_apart": -0.3, "ears_larger": 0.45, "head_rectangular": 0.3},
		"bumps": (6, 2.5), "skin": (0.82, 0.59, 0.49), "brows": (0.20, 0.12, 0.07), "eyes": "green",
		"hair": ("fo_side_part", "brown"), "lens": 35, "exif": True,
		"lights": [(0.0, 15.0, 1.9, (1.0, 1.0, 1.0)), (35.0, 35.0, 0.9, (1.0, 0.95, 0.90))],
		"world": ((0.78, 0.76, 0.72), 0.75, False), "jitter": (1.0, -3.0),
	},
	"round_woman": {
		"sex": "female", "seed": 41,
		"sliders": {"head_round": 0.65, "face_fuller": 0.6, "cheeks_fuller": 0.55, "chin_longer": -0.55,
		            "mouth_wider": 0.45, "lips_fuller": 0.65, "nose_wider": 0.45, "nose_longer": -0.45,
		            "eyes_apart": 0.4, "forehead_taller": -0.25, "mouth_forward": 0.25},
		"bumps": (6, 2.5), "skin": (0.43, 0.28, 0.20), "brows": (0.07, 0.045, 0.035), "eyes": "brown",
		"hair": ("fo_short_coily", "black"), "lens": 105, "exif": False,
		"lights": [(-75.0, 20.0, 3.4, (1.0, 0.96, 0.90)), (45.0, 0.0, 0.55, (0.80, 0.86, 1.0))],
		"world": ((0.45, 0.38, 0.32), 0.6, True), "jitter": (-1.5, 3.0),
	},
	"square_man": {
		"sex": "male", "seed": 53,
		"sliders": {"age": 0.55, "weight": 0.45, "head_square": 0.65, "jaw_wider": 0.6, "chin_wider": 0.55,
		            "head_wider": 0.35, "nose_wider": 0.35, "nose_hump": -0.4, "brows_higher": -0.35,
		            "lips_fuller": -0.5, "ears_larger": 0.3, "temples_wider": 0.25},
		"bumps": (6, 2.5), "skin": (0.70, 0.50, 0.37), "brows": (0.30, 0.28, 0.27), "eyes": "hazel",
		"hair": ("fo_receding_buzz", "grey"), "lens": 70, "exif": True,
		"lights": [(20.0, 70.0, 3.0, (1.0, 0.98, 0.95)), (-65.0, 0.0, 0.8, (0.92, 0.95, 1.0))],
		"world": ((0.22, 0.25, 0.28), 1.0, False), "jitter": (2.0, 2.0),
	},
}


# ---------------------------------------------------------------- the measure (numpy only)
def aligned(A, B, mask):
	"""A moved, turned and scaled (one similarity, found on the vertices of mask) to lie on B."""
	import numpy as np
	a0, b0 = A[mask].mean(0), B[mask].mean(0)
	a, b = A[mask] - a0, B[mask] - b0
	U, S, Vt = np.linalg.svd(a.T @ b)
	d = np.sign(np.linalg.det(U @ Vt))
	R = (U * [1, 1, d]) @ Vt
	k = (S * [1, 1, d]).sum() / (a ** 2).sum()
	return (A - a0) @ R * k + b0


def distances_mm(truth, shape, mask):
	import numpy as np
	return np.linalg.norm(aligned(shape, truth, mask) - truth, axis=1) * 1000.0


def error(truth, shape, mask):
	"""Mean distance in mm between `shape` and `truth` over `mask`, after the best similarity."""
	return float(distances_mm(truth, shape, mask)[mask].mean())


# ---------------------------------------------------------------- EXIF
def add_focal_exif(path, f35):
	"""Put FocalLengthIn35mmFilm into a JPEG (a little-endian TIFF block with two one-entry directories)."""
	tiff = b"II*\x00" + struct.pack("<I", 8)
	tiff += struct.pack("<H", 1) + struct.pack("<HHII", 0x8769, 4, 1, 26) + struct.pack("<I", 0)
	tiff += struct.pack("<H", 1) + struct.pack("<HHIHH", 0xA405, 3, 1, int(f35), 0) + struct.pack("<I", 0)
	body = b"Exif\x00\x00" + tiff
	with open(path, "rb") as f:
		data = f.read()
	with open(path, "wb") as f:
		f.write(data[:2] + b"\xff\xe1" + struct.pack(">H", len(body) + 2) + body + data[2:])


# ---------------------------------------------------------------- inside Blender
def _image_of(mat):
	return next(n.image for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image)


def _pixels(img):
	import numpy as np
	w, h = img.size
	a = np.empty(w * h * 4, np.float32)
	img.pixels.foreach_get(a)
	return a.reshape(h, w, 4)


def _set_pixels(img, a):
	img.pixels.foreach_set(a.astype("float32").ravel())
	img.update()


def _smooth_noise(rng, size, cells):
	"""Value noise: a cells x cells grid of numbers in -1..1, blended up to size x size."""
	import numpy as np
	g = rng.uniform(-1, 1, (cells + 1, cells + 1))
	x = np.linspace(0, cells - 1e-6, size)
	i = x.astype(int)
	f = x - i
	f = f * f * (3 - 2 * f)
	top = g[i][:, i] * (1 - f) + g[i][:, i + 1] * f
	low = g[i + 1][:, i] * (1 - f) + g[i + 1][:, i + 1] * f
	return top * (1 - f)[:, None] + low * f[:, None]


def _recolour_skin(head, face_mask, colour, rng, albedo_path):
	"""The head's own skin picture brought to this person's colour (the cheek's median becomes `colour`), with
	blotches of their own, so the face finder does not meet the same picture as on the default head."""
	import numpy as np
	img = _image_of(head.data.materials[0])
	a = _pixels(img)
	h, w = a.shape[:2]
	me = head.data
	uv = np.empty(len(me.loops) * 2, np.float32)
	me.uv_layers[0].data.foreach_get("uv", uv)
	uv = uv.reshape(-1, 2)
	lv = np.empty(len(me.loops), np.int32)
	me.loops.foreach_get("vertex_index", lv)
	at = uv[face_mask[lv]]
	seen = a[np.clip((at[:, 1] * h).astype(int), 0, h - 1), np.clip((at[:, 0] * w).astype(int), 0, w - 1), :3]
	mean = np.median(seen, axis=0)
	rgb = np.clip(a[..., :3] / np.maximum(mean, 1e-3), 0, 4) ** 1.1 * np.asarray(colour, np.float32)
	blot = 1.0 + 0.05 * _smooth_noise(rng, h, 24) + 0.035 * _smooth_noise(rng, h, 160)
	red = 1.0 + 0.04 * _smooth_noise(rng, h, 12)
	rgb *= blot[..., None].astype(np.float32)
	rgb[..., 0] *= red.astype(np.float32)
	a[..., :3] = np.clip(rgb, 0, 1)
	_set_pixels(img, a)
	img.filepath_raw = albedo_path
	img.file_format = "PNG"
	img.save()
	img.pack()


def _recolour_brows(objects, colour):
	import numpy as np
	for ob in objects:
		img = _image_of(ob.data.materials[0])
		a = _pixels(img)
		tone = a[..., :3].mean(-1)
		ref = max(float(np.average(tone, weights=a[..., 3] + 1e-6)), 1e-3)
		a[..., :3] = np.clip(np.asarray(colour, np.float32) * np.clip(tone / ref, 0.5, 1.6)[..., None], 0, 1)
		_set_pixels(img, a)
		img.pack()


def _face_region(X, eyes, hidden):
	"""The face: from just under the chin's height to the upper forehead, in front of the ears (the ears themselves
	are left out: no face point lies on them, and the measure is of the face)."""
	import numpy as np
	ey, ez = eyes[:, 1].mean(), eyes[:, 2].mean()
	m = (X[:, 2] > ez - 0.108) & (X[:, 2] < ez + 0.085) & (X[:, 1] < ey + 0.075) & (np.abs(X[:, 0]) < 0.085)
	m &= ~((np.abs(X[:, 0]) > 0.06) & (X[:, 1] > ey + 0.042))            # the ears' front edge
	m[hidden] = False
	return m


def _bumps(rng, X0, normals, region, count, largest_mm):
	"""A function of position (n, 3) -> moves: `count` smooth bumps, each with its mirror image, and one small
	one-sided bump. Their centres are vertices of the face."""
	import numpy as np
	parts = []
	pool = np.where(region & (X0[:, 0] > 0.004))[0]
	for k in range(count):
		i = int(rng.choice(pool))
		amp = float(rng.uniform(0.45, 1.0) * largest_mm / 1000.0 * rng.choice((-1.0, 1.0)))
		sigma = float(rng.uniform(0.012, 0.028))
		c, n = X0[i].copy(), normals[i].copy()
		parts.append((c, n, amp, sigma))
		parts.append((c * [-1, 1, 1], n * [-1, 1, 1], amp, sigma))
	i = int(rng.choice(pool))
	side = float(rng.choice((-1.0, 1.0)))
	parts.append((X0[i] * [side, 1, 1], normals[i] * [side, 1, 1], float(rng.choice((-1.0, 1.0))) * 0.0012, 0.018))

	def moves(P):
		out = np.zeros_like(P)
		for c, n, amp, sigma in parts:
			out += amp * np.exp(-((P - c) ** 2).sum(1) / (2 * sigma * sigma))[:, None] * n
		return out
	return moves, [{"at": [round(float(v), 5) for v in c], "mm": round(amp * 1000, 3), "sigma_mm": round(s * 1000, 2)}
	               for c, _, amp, s in parts]


def _make_truth(name, spec, out):
	"""Open the default head of the person's sex and turn it into this person. -> (session, info)"""
	import bpy
	import numpy as np
	from faceoff import engine as E
	from faceoff import eye_materials as EM
	from faceoff import eyes as EY
	from faceoff import fit_extras as FX
	from faceoff import visibility as V
	bpy.ops.wm.open_mainfile(filepath=os.path.join(ROOT, "faceoff", "models", f"default_head_{spec['sex']}.blend"))
	E.forget_caches()
	FX.forget()
	rng = np.random.default_rng(spec["seed"])
	scene = bpy.context.scene
	for col in list(bpy.data.collections):       # the head files keep their objects in a collection no scene holds
		if col.name not in scene.collection.children:
			scene.collection.children.link(col)
	bpy.context.view_layer.update()
	head = bpy.data.objects["FaceOff_Head"]
	X0 = E.current_coords({"head": head.name}).copy()
	eyes = np.array([list(bpy.data.objects[f"FaceOff_Eye_{s}"].matrix_world.translation) for s in "LR"])
	polys = [p.vertices[:] for p in head.data.polygons]
	hidden = V.hidden_vertices(X0, polys, np.arange(len(X0)))
	face = _face_region(X0, eyes, hidden)
	normals = E.rest_normals(head)

	s = E.new_session(head.name, out_dir=os.path.join(out, "work"))
	s["start"] = {"values": dict(spec["sliders"]), "guessed": False}
	E.apply(s)                                           # the sliders, on the head and its parts; eyes seated
	K = E.key_coords(head, E.KEY)
	move, bumps = _bumps(rng, K, normals, face, *spec["bumps"])
	K2 = K + move(K)
	E.write_key(head, K2)
	for fname in s["followers"]:
		fo = bpy.data.objects.get(fname)
		if fo is not None and fo.type == "MESH" and not EY.owns(fo):
			P = E.key_coords(fo, E.KEY)
			E.write_key(fo, P + move(P))
	EY.after_apply(s, K2)
	EM.apply_colour(s, spec["eyes"])
	bpy.context.view_layer.update()
	X = E.current_coords(s).copy()

	_recolour_skin(head, face, spec["skin"], rng, os.path.join(out, name, "albedo.png"))
	_recolour_brows([bpy.data.objects[f] for f in s["followers"] if f.endswith("_Brows")], spec["brows"])
	hair_note = ""
	if spec.get("hair"):
		from faceoff import hair
		style, colour = spec["hair"]
		try:
			hair.add_style(s, "scalp", style, save=False)
			hair.set_colour(s, "scalp", preset=colour, save=False)
		except Exception as e:               # noqa: BLE001 - a hair library that cannot be read leaves a bald person
			hair_note = f"hair {style} not put on: {e}"
			print("[universal_faces]", hair_note, flush=True)
	bpy.context.view_layer.update()
	head.data.calc_loop_triangles()
	tris = np.array([t.vertices[:] for t in head.data.loop_triangles], np.int32)
	np.savez_compressed(os.path.join(out, name, "truth.npz"), X=X, X0=X0, face=face, tris=tris)
	info = {"name": name, "sex": spec["sex"], "seed": spec["seed"], "sliders": spec["sliders"], "bumps": bumps,
	        "skin": list(spec["skin"]), "brows": list(spec["brows"]), "eyes": spec["eyes"],
	        "hair": list(spec["hair"]) if spec.get("hair") and not hair_note else None, "hair_note": hair_note,
	        "lens_35mm": spec["lens"], "exif": spec["exif"],
	        "lights": [list(x[:3]) + [list(x[3])] for x in spec["lights"]],
	        "world": [list(spec["world"][0]), spec["world"][1], spec["world"][2]],
	        "default_error_mm": round(error(X, X0, face), 3), "views": []}
	target = [0.0, float(np.median(X0[face, 1]) + 0.045), float(eyes[:, 2].mean() - 0.012)]
	return s, info, target, rng


def _scene(spec):
	"""A scene of its own with every mesh of the person, a camera, sun lights and a backdrop."""
	import bpy
	sc = bpy.data.scenes.new("universal_faces")
	for ob in list(bpy.context.scene.collection.all_objects):
		if ob.type == "MESH" and not ob.hide_render:
			sc.collection.objects.link(ob)
	for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
		try:
			sc.render.engine = eng
			break
		except TypeError:
			pass
	sc.render.resolution_x, sc.render.resolution_y = SIZE
	sc.render.resolution_percentage = 100
	sc.render.image_settings.file_format = "PNG"
	sc.render.image_settings.color_mode = "RGB"
	sc.view_settings.view_transform = "Standard"
	world = bpy.data.worlds.new("universal_faces")
	world.use_nodes = True
	nt = world.node_tree
	bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
	colour, strength, mottled = spec["world"]
	bg.inputs[0].default_value = (*[c ** 2.2 for c in colour], 1.0)
	bg.inputs[1].default_value = 1.0
	if mottled:                              # a busy backdrop for one of the five: real rooms are not plain
		tc, noise = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeTexNoise")
		ramp = nt.nodes.new("ShaderNodeValToRGB")
		noise.inputs["Scale"].default_value = 9.0
		ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = 0.35, 0.65
		ramp.color_ramp.elements[0].color = (*[(c * 0.6) ** 2.2 for c in colour], 1.0)
		ramp.color_ramp.elements[1].color = (*[min(1.0, c * 1.5) ** 2.2 for c in colour], 1.0)
		nt.links.new(tc.outputs["Generated"], noise.inputs["Vector"])
		nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
		nt.links.new(ramp.outputs["Color"], bg.inputs[0])
	sc.world = world
	# the backdrop is what the camera sees; the light it throws on the person is the world's strength alone
	lp, mix = nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeMapRange")
	mix.inputs["To Min"].default_value, mix.inputs["To Max"].default_value = strength, 1.0
	nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Value"])
	nt.links.new(mix.outputs["Result"], bg.inputs[1])
	lights = []
	for i, (_, _, energy, col) in enumerate(spec["lights"]):
		li = bpy.data.lights.new(f"uf_sun{i}", "SUN")
		li.energy, li.color, li.angle = energy, col, 0.15
		ob = bpy.data.objects.new(f"uf_sun{i}", li)
		sc.collection.objects.link(ob)
		lights.append(ob)
	cam = bpy.data.cameras.new("uf_cam")
	cam_ob = bpy.data.objects.new("uf_cam", cam)
	sc.collection.objects.link(cam_ob)
	sc.camera = cam_ob
	return sc, cam_ob, lights


def _direction(az, el):
	"""The unit vector from the head towards something at this azimuth and elevation (0, 0: straight ahead, -Y)."""
	import math
	a, e = math.radians(az), math.radians(el)
	return (math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))


def _photograph(name, spec, info, target, rng, out):
	import bpy
	import numpy as np
	from mathutils import Matrix, Vector
	sc, cam_ob, lights = _scene(spec)
	cam = cam_ob.data
	f35 = spec["lens"]
	cam.sensor_fit, cam.sensor_width, cam.lens = "AUTO", 36.0, f35      # AUTO: 36 mm along the longer side
	dist = FRAME_M * f35 / 36.0
	cam.clip_start, cam.clip_end = 0.02, 50.0
	T = Vector(target)
	for view, az, el, roll in VIEWS:
		az, el = az + spec["jitter"][0] * (0.5 if view == "front" else 1.0), el + spec["jitter"][1]
		c = T + Vector(_direction(az, el)) * dist
		rot = (T - c).to_track_quat("-Z", "Y").to_matrix() @ Matrix.Rotation(np.radians(roll), 3, "Z")
		M = rot.to_4x4()
		M.translation = c
		cam_ob.matrix_world = M
		for ob, (laz, lel, _, _) in zip(lights, spec["lights"]):       # the lights stay put round the camera
			d = Vector(_direction(az + laz, lel))
			ob.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
		png = os.path.join(out, name, view + ".png")
		sc.render.filepath = png
		bpy.ops.render.render(write_still=True, scene=sc.name)
		img = bpy.data.images.load(png)
		a = _pixels(img)
		a[..., :3] = np.clip(a[..., :3] + rng.normal(0, 1.6 / 255, a.shape[:2])[..., None], 0, 1)     # sensor noise
		out_img = bpy.data.images.new("uf_jpg", SIZE[0], SIZE[1], alpha=False)
		_set_pixels(out_img, a)
		jpg = os.path.join(out, name, view + ".jpg")
		out_img.filepath_raw, out_img.file_format = jpg, "JPEG"
		out_img.save(quality=92)
		bpy.data.images.remove(out_img)
		bpy.data.images.remove(img)
		os.remove(png)
		if spec["exif"]:
			add_focal_exif(jpg, f35)
		Rb = np.array(cam_ob.matrix_world.to_3x3().normalized())
		R = np.diag([1.0, -1.0, -1.0]) @ Rb.T
		t = -R @ np.array(c)
		info["views"].append({"name": view, "file": view + ".jpg", "yaw": round(az, 2), "pitch": round(el, 2),
		                      "roll": roll, "R": R.round(8).tolist(), "t": t.round(8).tolist(),
		                      "f": round(f35 / 36.0 * max(SIZE) / SIZE[0], 6), "distance_m": round(dist, 4),
		                      "size": list(SIZE)})


def make(folder, only=None):
	"""Make the people (all five, or those named in `only`) into `folder`. Runs inside Blender. -> {name: info}"""
	if ROOT not in sys.path:
		sys.path.insert(0, ROOT)
	folder = os.path.abspath(folder)
	people = {}
	for name, spec in PEOPLE.items():
		if only and name not in only:
			continue
		os.makedirs(os.path.join(folder, name), exist_ok=True)
		_, info, target, rng = _make_truth(name, spec, folder)
		_photograph(name, spec, info, target, rng, folder)
		with open(os.path.join(folder, name, "truth.json"), "w", encoding="utf-8") as f:
			json.dump(info, f, indent=1)
		people[name] = info
		print(f"[universal_faces] {name}: 5 photos; default head is {info['default_error_mm']} mm from the truth",
		      flush=True)
	path = os.path.join(folder, "truth.json")
	everyone = {}
	if only and os.path.exists(path):
		with open(path, encoding="utf-8") as f:
			everyone = json.load(f)["people"]
	everyone.update(people)
	with open(path, "w", encoding="utf-8") as f:
		json.dump({"about": "written by tools/universal_faces.py", "views": [v[0] for v in VIEWS], "people": everyone},
		          f, indent=1)
	return people


def _arguments(argv):
	only = []
	if "--only" in argv:
		i = argv.index("--only")
		only, argv = argv[i + 1:], argv[:i]
	if len(argv) != 1:
		raise SystemExit("use: universal_faces.py <folder> [--only name ...]; the names are " + ", ".join(PEOPLE))
	wrong = [n for n in only if n not in PEOPLE]
	if wrong:
		raise SystemExit(f"no person named {wrong[0]}; the names are " + ", ".join(PEOPLE))
	return os.path.abspath(argv[0]), only


if __name__ == "__main__":
	try:
		import bpy  # noqa: F401
		inside = True
	except ImportError:
		inside = False
	if inside:
		make(*_arguments(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []))
	else:
		folder, only = _arguments(sys.argv[1:])
		extra = ["--only", *only] if only else []
		sys.exit(subprocess.call([BLENDER_EXE, "-b", "--factory-startup", "--python-exit-code", "1", "-P",
		                          os.path.abspath(__file__), "--", folder, *extra]))
