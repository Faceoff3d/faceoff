# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Materials for Face-Off's eyes (P9-02, P9-03, P9-05), inside Blender.

One node group, FaceOff_EyeShader, draws the whole eye on an opaque surface: white, veins, limbus, iris, pupil.
The iris is found with a ray, not painted on the surface: the view ray is bent as it enters the eye (index
1.376) and followed to the iris plane inside the ball, so the iris sits behind the surface and shifts as the
view turns. The same maths works on the plain Game ball and on the High ball's cornea bulge, in EEVEE and
Cycles, with no transparency, and is what the Godot shaders in faceoff/engine_scripts repeat.

    assign(session, ob, role)            give an eye object its material(s)
    apply_colour(session, ...)           write a colour (a preset's name or numbers) to the eyes (P9-03)
    params(session, side)                the numbers an eye is drawn with
    PRESETS, SCLERAS                     the named colours and whites (faceoff/data/eyes/eye_presets.json)

A colour is a set of numbers, never a picture: {"inner": [r, g, b], "outer": [r, g, b] (sRGB 0 to 255),
"ring": darkness of the limbal ring 0 to 1, "ring_width": share of the iris radius, "pupil_mm": 2 to 8,
"sclera": "clear" | "warm" | "tired"}.
"""
import json
import math
import os

import bpy

from . import eyes as EY

GROUP = "FaceOff_EyeShader"
VERSION = 13
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "eyes")
IOR = 1.376
DEFAULT = {"inner": [110, 70, 40], "outer": [70, 42, 24], "ring": 0.5, "ring_width": 0.12, "pupil_mm": 3.4,
           "sclera": "clear"}
SCLERAS = {"clear": {"label": "Clear", "tint": [1.0, 0.985, 0.96], "veins": 0.8},
           "warm": {"label": "Warm", "tint": [1.0, 0.96, 0.91], "veins": 0.9},
           "tired": {"label": "Tired", "tint": [1.0, 0.93, 0.90], "veins": 1.0}}
PUPIL_MM = (2.0, 8.0)


def _load_presets():
	path = os.path.join(DATA, "eye_presets.json")
	if os.path.exists(path):
		with open(path, encoding="utf-8") as f:
			return json.load(f)
	return {"presets": {"brown": {"label": "Brown", **DEFAULT}}, "order": ["brown"], "effects": []}


_P = _load_presets()
PRESETS = _P["presets"]
ORDER = _P["order"]
EFFECTS = _P.get("effects", [])


def linear(c255):
	"""sRGB 0 to 255 -> linear 0 to 1 (what a colour socket holds)."""
	out = []
	for v in c255[:3]:
		v = max(0.0, min(1.0, v / 255.0))
		out.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
	return out


# ---------------------------------------------------------------- a small node-graph writer
class _G:
	def __init__(self, nt):
		self.nt, self.x = nt, 0

	def node(self, kind, **props):
		n = self.nt.nodes.new(kind)
		self.x += 40
		n.location = (self.x * 4, -self.x % 600)
		n.hide = True
		for k, v in props.items():
			setattr(n, k, v)
		return n

	def put(self, sock, v):
		if isinstance(v, bpy.types.NodeSocket):
			self.nt.links.new(v, sock)
		elif v is not None:
			sock.default_value = v

	def math(self, op, a, b=None, c=None, clamp=False):
		n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
		for i, v in enumerate((a, b, c)):
			self.put(n.inputs[i], v)
		return n.outputs[0]

	def vmath(self, op, a, b=None, scale=None, out=0):
		n = self.node("ShaderNodeVectorMath", operation=op)
		self.put(n.inputs[0], a)
		if b is not None:
			self.put(n.inputs[1], b)
		if scale is not None:
			self.put(n.inputs["Scale"], scale)
		return n.outputs[out]

	def smooth(self, v, lo, hi):
		n = self.node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
		self.put(n.inputs["Value"], v)
		self.put(n.inputs["From Min"], lo)
		self.put(n.inputs["From Max"], hi)
		return n.outputs["Result"]

	def mix(self, fac, a, b, colour=True, blend="MIX", clamp=True):
		n = self.node("ShaderNodeMix", data_type="RGBA" if colour else "FLOAT")
		n.clamp_factor = clamp
		if colour:
			n.blend_type = blend
		self.put(n.inputs[0], fac)
		self.put(n.inputs[6 if colour else 2], a)
		self.put(n.inputs[7 if colour else 3], b)
		return n.outputs[2 if colour else 0]

	def xyz(self, v):
		n = self.node("ShaderNodeSeparateXYZ")
		self.put(n.inputs[0], v)
		return n.outputs

	def vec(self, x, y, z):
		n = self.node("ShaderNodeCombineXYZ")
		for i, v in enumerate((x, y, z)):
			self.put(n.inputs[i], v)
		return n.outputs[0]

	def to_object(self, v, kind):
		n = self.node("ShaderNodeVectorTransform", vector_type=kind, convert_from="WORLD", convert_to="OBJECT")
		self.put(n.inputs[0], v)
		return n.outputs[0]


def image(name):
	"""One of Face-Off's own eye pictures (faceoff/data/eyes), packed into the file so the .blend can travel."""
	img = bpy.data.images.get("FaceOff_" + name)
	if img is None:
		path = os.path.join(DATA, name)
		if not os.path.exists(path):
			return None
		img = bpy.data.images.load(path)
		img.name = "FaceOff_" + name
		try:
			img.pack()
		except RuntimeError:
			pass
	return img


INPUTS = (("Iris inner", "NodeSocketColor", (0.16, 0.06, 0.02, 1)), ("Iris outer", "NodeSocketColor", (0.06, 0.02, 0.01, 1)),
          ("Ring darkness", "NodeSocketFloat", 0.5), ("Ring width", "NodeSocketFloat", 0.12),
          ("Pupil size", "NodeSocketFloat", 4.0), ("Sclera tint", "NodeSocketColor", (1, 1, 1, 1)),
          ("Veins", "NodeSocketFloat", 0.3), ("Wetness", "NodeSocketFloat", 1.0), ("Iris depth", "NodeSocketFloat", 1.0),
          ("Eye radius", "NodeSocketFloat", 0.012), ("Iris plane", "NodeSocketFloat", 0.010418),
          ("Iris scale", "NodeSocketFloat", 1.0))


def ensure_group():
	"""The node group FaceOff_EyeShader (made once per file; made again when this code's version is newer)."""
	nt = bpy.data.node_groups.get(GROUP)
	if nt is not None and nt.get("faceoff_version") == VERSION:
		return nt
	if nt is not None:
		nt.name = GROUP + ".old"
	nt = bpy.data.node_groups.new(GROUP, "ShaderNodeTree")
	nt["faceoff_version"] = VERSION
	for name, kind, default in INPUTS:
		s = nt.interface.new_socket(name, in_out="INPUT", socket_type=kind)
		s.default_value = default
	nt.interface.new_socket("BSDF", in_out="OUTPUT", socket_type="NodeSocketShader")
	g = _G(nt)
	gin = g.node("NodeGroupInput").outputs
	gout = g.node("NodeGroupOutput")
	geo = g.node("ShaderNodeNewGeometry").outputs
	a = EY.IRIS_R
	P = g.to_object(geo["Position"], "POINT")
	Nrm = g.vmath("NORMALIZE", g.to_object(geo["Normal"], "NORMAL"))
	V = g.vmath("SCALE", g.vmath("NORMALIZE", g.to_object(geo["Incoming"], "VECTOR")), scale=-1.0)
	Vr = g.vmath("REFRACT", V, Nrm, scale=1.0 / IOR)
	px, py, pz = g.xyz(P)
	vx, vy, vz = g.xyz(Vr)
	fwd = g.math("MULTIPLY", py, -1.0)                                      # how far forward the surface point is
	over = g.math("SUBTRACT", fwd, gin["Iris plane"])                       # above the iris plane (> 0 inside the limbus)
	in_iris = g.math("GREATER_THAN", over, 0.0)
	t = g.math("DIVIDE", over, g.math("MAXIMUM", vy, 0.15))
	t = g.math("MINIMUM", g.math("MAXIMUM", t, 0.0), 0.004)
	t = g.math("MULTIPLY", t, g.math("MULTIPLY", gin["Iris depth"], g.math("GREATER_THAN", vy, 0.02)))
	qx = g.math("ADD", px, g.math("MULTIPLY", vx, t))
	qz = g.math("ADD", pz, g.math("MULTIPLY", vz, t))
	r = g.math("DIVIDE", g.math("SQRT", g.math("ADD", g.math("MULTIPLY", qx, qx), g.math("MULTIPLY", qz, qz))),
	           g.math("MULTIPLY", gin["Iris scale"], a))
	ang = g.math("ARCTAN2", qz, qx)
	rp = g.math("DIVIDE", gin["Pupil size"], 11.7)
	# the iris: two colours, the fibre picture, the dark outer ring
	tone = g.smooth(r, 0.25, 0.9)
	iris = g.mix(tone, gin["Iris inner"], gin["Iris outer"])
	u = g.math("ADD", g.math("DIVIDE", ang, 2 * math.pi), 0.5)
	v = g.math("DIVIDE", g.math("SUBTRACT", r, rp), g.math("MAXIMUM", g.math("SUBTRACT", 1.0, rp), 0.05))
	v = g.math("MINIMUM", g.math("MAXIMUM", v, 0.02), 0.98)
	tex = g.node("ShaderNodeTexImage", interpolation="Cubic", extension="REPEAT")
	tex.image = image("iris_detail.png")
	if tex.image is not None:
		tex.image.colorspace_settings.name = "Non-Color"
	g.put(tex.inputs["Vector"], g.vec(u, g.math("SUBTRACT", 1.0, v), 0.0))
	fibre = g.math("ADD", -0.1, g.math("MULTIPLY", tex.outputs["Color"], 1.9)) if tex.image is not None else 1.0
	iris = g.mix(1.0, iris, g.vec(fibre, fibre, fibre) if tex.image is not None else (1, 1, 1, 1), blend="MULTIPLY")
	# a lighter collar round the pupil, as real irises have
	collar = g.math("SUBTRACT", 1.0, g.smooth(g.math("SUBTRACT", r, rp), 0.03, 0.22))
	iris = g.mix(g.math("MULTIPLY", collar, 0.2), iris, gin["Iris inner"], blend="ADD")
	# light that has crossed the cornea gathers on the side of the iris away from the lamp: a soft brighter crescent
	# low on the nose side is what makes an iris read as a lit dish rather than a print
	cres = g.math("DIVIDE", g.math("ADD", g.math("MULTIPLY", qx, 0.5), g.math("MULTIPLY", qz, -0.85)),
	              g.math("MAXIMUM", g.math("SQRT", g.math("ADD", g.math("MULTIPLY", qx, qx), g.math("MULTIPLY", qz, qz))), 0.0001))
	cres = g.math("MULTIPLY", g.math("MAXIMUM", cres, 0.0), g.smooth(r, 0.3, 0.85))
	iris = g.mix(g.math("MULTIPLY", cres, 0.9), iris, iris, blend="ADD")
	ring = g.math("MULTIPLY", gin["Ring darkness"], g.smooth(r, g.math("SUBTRACT", 1.0, g.math("MULTIPLY", gin["Ring width"], 2.0)), 1.0))
	iris = g.mix(ring, iris, (0.004, 0.003, 0.003, 1))
	pupil = g.math("SUBTRACT", 1.0, g.smooth(r, g.math("SUBTRACT", rp, 0.025), g.math("ADD", rp, 0.025)))
	iris = g.mix(pupil, iris, (0.012, 0.010, 0.010, 1))
	# the white: the picture's veins over a plain off-white, tinted, darker and pinker towards the corners
	st = g.node("ShaderNodeTexImage", interpolation="Cubic", extension="EXTEND")
	st.image = image("sclera.png")
	uvn = g.node("ShaderNodeUVMap")
	g.put(st.inputs["Vector"], uvn.outputs[0])
	flat = (0.578, 0.546, 0.503, 1.0)
	white = g.mix(g.math("MULTIPLY", gin["Veins"], 1.6), flat, st.outputs["Color"], clamp=False) if st.image is not None else flat
	white = g.mix(1.0, white, gin["Sclera tint"], blend="MULTIPLY")
	rho = g.math("DIVIDE", g.math("SQRT", g.math("ADD", g.math("MULTIPLY", px, px), g.math("MULTIPLY", pz, pz))), gin["Eye radius"])
	white = g.mix(1.0, white, (0.84, 0.83, 0.83, 1.0), blend="MULTIPLY")
	edge = g.smooth(rho, 0.38, 0.95)                     # warmer and darker away from the iris, as the white turns back
	white = g.mix(g.math("MULTIPLY", edge, 0.7), white, (0.33, 0.16, 0.13, 1.0))
	# the limbus: soft, and the white just outside it a little darker
	halo = g.math("MULTIPLY", g.math("MULTIPLY", gin["Ring darkness"], 0.5), g.math("SUBTRACT", 1.0, g.smooth(r, 1.0, 1.28)))
	white = g.mix(halo, white, (0.05, 0.035, 0.03, 1.0))
	sclera = g.math("MAXIMUM", g.smooth(r, 0.93, 1.07), g.math("SUBTRACT", 1.0, in_iris))
	colour = g.mix(sclera, iris, white)
	cornea = g.math("SUBTRACT", 1.0, g.smooth(g.math("DIVIDE", g.math("SQRT", g.math(
		"ADD", g.math("MULTIPLY", px, px), g.math("MULTIPLY", pz, pz))), a), 0.95, 1.15))
	cornea = g.math("MULTIPLY", cornea, g.math("GREATER_THAN", fwd, 0.0))
	bsdf = g.node("ShaderNodeBsdfPrincipled")
	bsdf.hide = False
	g.put(bsdf.inputs["Base Color"], colour)
	g.put(bsdf.inputs["Roughness"], g.mix(cornea, 0.32, 0.5, colour=False))
	g.put(bsdf.inputs["Specular IOR Level"], g.mix(cornea, 0.4, 0.0, colour=False))
	g.put(bsdf.inputs["Coat Weight"], g.math("MULTIPLY", gin["Wetness"], g.mix(cornea, 0.45, 1.0, colour=False)))
	g.put(bsdf.inputs["Coat Roughness"], g.mix(cornea, 0.12, 0.05, colour=False))
	g.put(bsdf.inputs["Coat IOR"], IOR)
	# the iris is lit as the dish it is, not as the ball in front of it: its normal leans back towards the axis
	n_iris = g.vmath("NORMALIZE", g.vmath("ADD", g.vmath("SCALE", g.vec(qx, 0.0, qz), scale=-45.0), (0.0, -1.0, 0.0)))
	k_iris = g.math("MULTIPLY", g.math("SUBTRACT", 1.0, sclera), 0.85)
	n_obj = g.vmath("NORMALIZE", g.vmath("ADD", g.vmath("SCALE", Nrm, scale=g.math("SUBTRACT", 1.0, k_iris)),
	                                     g.vmath("SCALE", n_iris, scale=k_iris)))
	back = g.node("ShaderNodeVectorTransform", vector_type="NORMAL", convert_from="OBJECT", convert_to="WORLD")
	g.put(back.inputs[0], n_obj)
	g.put(bsdf.inputs["Normal"], back.outputs[0])
	nt.links.new(bsdf.outputs[0], gout.inputs[0])
	return nt


# ---------------------------------------------------------------- colours
def params(session, side="L"):
	"""The numbers one eye is drawn with: the preset's, with the session's own on top."""
	c = EY.block(session)["colour"]
	p = dict(DEFAULT)
	p.update({k: v for k, v in (PRESETS.get(c.get("preset")) or {}).items() if k != "label"})
	p.update(c.get("L" if c.get("same_both", True) else side) or {})
	return p


def iris_scale(session):
	"""How large the iris is drawn, against the anatomical 11.7 mm. A lid opening lower than about 10 mm shows less
	iris than a real one does (MakeHuman's is 7.3 mm high where an adult's is 9 to 11), and a full-size iris then
	fills it and reads as too big: it is drawn at 0.90 of its size there (never under 0.88). From about 8.7 mm it is
	full size: an iris drawn small in an open eye stands clear of both lids, which reads as a startled stare."""
	seat = EY.block(session).get("seat") or {}
	h = (seat.get("opening_mm") or [0, 10.5])[1]
	return float(min(1.0, max(0.88, 0.90 + (h - 7.3) * 0.07)))


def _write(mat, p, session):
	node = mat.node_tree.nodes.get("FaceOff Eye")
	if node is None:
		return
	blk = EY.block(session)
	R = blk["radius_mm"] / 1000.0
	sc = SCLERAS.get(p.get("sclera"), SCLERAS["clear"])
	i = node.inputs
	i["Iris inner"].default_value = (*linear(p["inner"]), 1.0)
	i["Iris outer"].default_value = (*linear(p["outer"]), 1.0)
	i["Ring darkness"].default_value = float(p["ring"])
	i["Ring width"].default_value = float(p.get("ring_width", 0.12))
	i["Pupil size"].default_value = float(min(max(p["pupil_mm"], PUPIL_MM[0]), PUPIL_MM[1]))
	i["Sclera tint"].default_value = (*sc["tint"], 1.0)
	i["Veins"].default_value = float(sc["veins"])
	i["Eye radius"].default_value = R
	i["Iris plane"].default_value = EY.shape(R)["iris_plane"]
	i["Iris scale"].default_value = iris_scale(session)


def _eye_material(ob):
	mat = next((m for m in ob.data.materials if m is not None and m.get("faceoff_eye_material")), None)
	if mat is None:
		mat = bpy.data.materials.new(ob.name)
		mat["faceoff_eye_material"] = 1
		mat.use_nodes = True
		nt = mat.node_tree
		nt.nodes.clear()
		node = nt.nodes.new("ShaderNodeGroup")
		node.name = node.label = "FaceOff Eye"
		out = nt.nodes.new("ShaderNodeOutputMaterial")
		out.location = (300, 0)
		node.node_tree = ensure_group()
		nt.links.new(node.outputs[0], out.inputs[0])
	else:
		node = mat.node_tree.nodes.get("FaceOff Eye")
		grp = ensure_group()
		if node is not None and node.node_tree is not grp:
			node.node_tree = grp
			mat.node_tree.links.new(node.outputs[0], mat.node_tree.nodes["Material Output"].inputs[0])
	return mat


def lining_material():
	from . import eye_details as ED
	mat, new = ED._fresh("FaceOff_EyeLining")
	if new:
		nt = mat.node_tree
		bsdf = ED._principled(mat)
		col = nt.nodes.new("ShaderNodeVertexColor")
		col.layer_name = "Col"
		col.location = (-300, 200)
		nt.links.new(col.outputs["Color"], bsdf.inputs["Base Color"])
		bsdf.inputs["Roughness"].default_value = 0.6
		bsdf.inputs["Specular IOR Level"].default_value = 0.1      # seen edge-on along a lid it must not catch the light
	return mat


def assign(session, ob, role):
	"""Give an eye object the material(s) its role needs."""
	me = ob.data
	if role.startswith("ball_"):
		mat = _eye_material(ob)
		me.materials.clear()
		me.materials.append(mat)
		if EY.block(session)["level"] == "high":
			me.materials.append(mat)             # slot 1: the cornea shell, drawn by the same shader
		_write(mat, params(session, role[-1]), session)
	elif role.startswith("lining_"):
		me.materials.clear()
		me.materials.append(lining_material())
	else:
		try:
			from . import eye_details as ED
		except ImportError:
			return
		ED.assign_material(session, ob, role)


def apply_colour(session, colour=None, side="both"):
	"""Set the eye colour. colour: a preset's name, a dictionary of numbers (see the top of this file) laid over
	what is there, or None to write again what the session holds. side: "both", "L" or "R" (a single side only
	counts when "same_both" is off). Only the eye materials change. Returns the numbers per side."""
	c = EY.block(session)["colour"]
	if colour is not None:
		c["chosen"] = True                  # picked by hand: the photos no longer set it (auto_colour)
	if isinstance(colour, str):
		if colour not in PRESETS:
			raise ValueError(f"no eye colour named {colour!r}")
		c["preset"], c["source"], c["photo"] = colour, "preset", ""
		c["L"], c["R"] = {}, {}
	elif isinstance(colour, dict):
		sides = ("L", "R") if side == "both" or c.get("same_both", True) else (side,)
		for sd in sides:
			own = dict(c.get(sd) or {})
			own.update(colour)
			c[sd] = own
		if c.get("source") == "preset":
			c["source"] = "custom"
	out = {}
	for sd in EY.SIDES:
		ob = EY.find(session, "ball_" + sd)
		out[sd] = params(session, sd)
		if ob is not None:
			_write(_eye_material(ob), out[sd], session)
	return out


# ---------------------------------------------------------------- the colour from the photos (P9-03)
def ensure_iris(session):
	"""Old sessions did not keep MediaPipe's iris points: find the faces again in the photos that lack them (the
	same process the photo step uses) and store the ten points. Returns how many photos were filled in."""
	from . import engine as E
	import tempfile
	todo = [v for v in session["views"] if v.get("found") and not v.get("iris") and os.path.exists(v.get("path") or "")]
	if not todo:
		return 0
	dets = E._detect(session, [v["path"] for v in todo], tempfile.gettempdir())
	n = 0
	for v, det in zip(todo, dets):
		if det.get("found") and len(det.get("uv") or []) >= 478:
			v["iris"] = [list(p) for p in det["uv"][468:478]]
			n += 1
	return n


def photo_job_data(session):
	"""What eye_photo.py needs: every photo with iris points, its lid points (from the automatic pins) and turn."""
	from . import eye_photo as EP
	photos = []
	for v in session["views"]:
		if not v.get("iris") or v.get("kind") == "generated":
			continue
		by_lm = {p.get("lm"): p["uv"] for p in v["pins"] if p.get("kind") == "auto" and p.get("lm") is not None}
		lids = {sd: [by_lm[i] for i in EP.LID_POINTS[sd] if i in by_lm] for sd in ("L", "R")}
		photos.append({"name": v["name"], "path": v["path"], "size": v["size"], "yaw": v.get("yaw") or 0.0,
		               "iris": v["iris"], "lids": lids})
	return {"presets": os.path.join(DATA, "eye_presets.json"), "photos": photos}


def photo_colour_job(session):
	"""The eye colour from the photos as a job (jobs.py): the iris points are fetched when an older session lacks
	them, a process reads the photos, and the last step writes the colour. Cancel leaves the session as it was."""
	import tempfile
	from . import engine as E
	from . import jobs as J
	from . import session_format as F
	backup = F.dumps(session)
	tmp = tempfile.gettempdir()
	job_path = os.path.join(tmp, f"faceoff_eyes_{os.getpid()}.json")
	out_path = os.path.join(tmp, f"faceoff_eyes_{os.getpid()}_out.json")

	def prepare(job):
		ensure_iris(session)
		with open(job_path, "w", encoding="utf-8") as f:
			json.dump(photo_job_data(session), f)

	def read(job, step):
		with open(out_path, encoding="utf-8") as f:
			job.data["result"] = json.load(f)

	def command(job):
		return [E.env_setting("PYTHON", "python"), "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "eye_photo.py"),
		        job_path, out_path]

	steps = [J.Immediate("Finding the irises", prepare, weight=0.5),
	         J.ProcessStep("Reading the eyes", command, weight=1.0, on_done=read,
	                       what="the eye colour reader (needs the system Python with numpy and Pillow)"),
	         J.Immediate("Setting the colour", lambda job: job.data.__setitem__("message", apply_photo_result(session, job.data["result"])),
	                     weight=0.1, cancellable=False)]
	return J.Job("eye colour from photos", steps, restore=lambda: E.restore_session(session, backup))


def apply_photo_result(session, res):
	"""Write eye_photo.py's answer to the eyes. Returns the line for the status bar."""
	if not res.get("ok"):
		return res.get("message") or "No usable photo."
	c = EY.block(session)["colour"]
	if res["preset"] == "custom":
		near = res.get("nearest") or "brown"
		c["preset"], c["L"], c["R"] = near, dict(res["params"]), dict(res["params"])
		c["same_both"] = True
	else:
		c["preset"], c["L"], c["R"] = res["preset"], {}, {}
	c["source"], c["photo"] = "photo", res.get("photo") or ""
	apply_colour(session)
	return f"{res['message']}. Confidence {round(res.get('confidence', 0) * 100)}%"


def _pixels(path):
	"""A photo as (h, w, 3) sRGB 0 to 255, top row first, read by Blender (its Python has no Pillow)."""
	import numpy as np
	img = bpy.data.images.load(path, check_existing=False)
	try:
		w, h = img.size
		a = np.empty(w * h * img.channels, np.float32)
		img.pixels.foreach_get(a)
		a = a.reshape(h, w, img.channels)[::-1, :, :3]
		return np.round(a * 255.0).astype(np.uint8)
	finally:
		bpy.data.images.remove(img)


def auto_colour(session):
	"""The eye colour from the photos, without being asked: engine.bake_finish calls this, so that "add photos,
	fit, texture" gives a person their own eyes. Only while the colour is the one a new head starts with (nothing
	picked by hand, nothing read before). Returns the line about it, or "" when nothing was changed. Never raises:
	the texture it follows is done either way."""
	try:
		blk = EY.block(session)
		c = blk["colour"]
		if (blk["model"] != "ball" or c.get("chosen") or c.get("source") != "preset" or c.get("preset") != "brown"
		        or c.get("L") or c.get("R")):
			return ""
		from . import eye_photo as EP
		job = photo_job_data(session)
		with open(job["presets"], encoding="utf-8") as f:
			data = json.load(f)
		samples = []
		for ph in job["photos"]:
			if abs(float(ph.get("yaw") or 0.0)) > EP.MAX_YAW or not os.path.exists(ph.get("path") or ""):
				continue
			got, _ = EP.photo_samples(ph, _pixels(ph["path"]))
			samples += [dict(s, photo=ph["name"]) for s in got]
		if not samples:
			return ""
		total = sum(s["weight"] for s in samples)
		lab = [sum(s["lab"][k] * s["weight"] for s in samples) / total for k in range(3)]
		if lab[0] < 8.0:                                   # nearly black: a dark photo, not an iris colour
			return ""
		natural = {k: v for k, v in data["presets"].items() if k in data["order"]}
		name, d = EP.nearest_preset(lab, natural)
		top = max(samples, key=lambda s: s["weight"])
		res = {"ok": True, "preset": name if d <= EP.CUSTOM_FROM else "custom", "nearest": name,
		       "params": EP.custom_params(EP.lab_to_srgb(lab)), "photo": top["photo"],
		       "confidence": min(1.0, max(s["count"] for s in samples) / 500.0),
		       "message": f"Eye colour from photo {top['photo']}"}
		line = apply_photo_result(session, res)
		EY.log(line)
		return line
	except Exception as e:                                 # noqa: BLE001
		EY.log("the eye colour was not read from the photos:", e)
		return ""


def from_photos(session):
	"""Run the whole thing at once (no window, tests). Returns eye_photo.py's answer with "status" added."""
	job = photo_colour_job(session)
	job.run_blocking()
	if job.state != "done":
		return {"ok": False, "message": job.error or job.state, "status": job.error or job.state}
	res = job.data["result"]
	res["status"] = job.data.get("message")
	return res
