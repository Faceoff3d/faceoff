# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""The MetaHuman target: from the fitted head to a MetaHuman Creator character in Unreal Engine 5.8.

Blender side. MetaHuman's template head is read from the user's own engine (mh_dna.py), wrapped onto the fitted
head in the system Python (mh_wrap.py), and written as plain vertex lists in MetaHuman's own vertex order, with
the photo texture repainted into MetaHuman's face layout. A script (metahuman_ue_script.py, copied unchanged
beside the data) makes the character in Unreal with an exact vertex fit.

    write_metahuman(prep, job, res) -> files        registered as export_core.WRITERS["metahuman"]

Options (job.options): "engine" (UE folder; found by itself when empty), "texture_size" (2048). The head's own
size is not carried over: MetaHuman sizes the head to its body (measured in UE 5.8).

No Epic data is stored in Face-Off. The files written here do hold MetaHuman's vertex layout and are for the
user's own Unreal project.
"""
import json
import os
import shutil
import subprocess
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from . import engine as E
from . import export_core as X
from . import export_textures as T
from . import mh_dna as D

HERE = os.path.dirname(os.path.abspath(__file__))
UE_VERSION = (5, 8)
SKIN = (0.55, 0.36, 0.27, 1.0)


def _triangles(faces, uvs=None):
	tri, corner = [], []
	for k, f in enumerate(faces):
		for i in range(1, len(f) - 1):
			tri.append((f[0], f[i], f[i + 1]))
			if uvs is not None:
				corner.append((uvs[k][0], uvs[k][i], uvs[k][i + 1]))
	return np.array(tri, np.int64), (np.array(corner, np.float64) if uvs is not None else None)


def _mesh_arrays(ob, matrix=None):
	"""World positions, triangles and per-corner UVs of a mesh at rest."""
	me = ob.data
	sk = me.shape_keys
	n = len(me.vertices)
	co = np.empty(n * 3, np.float32)
	if sk:
		sk.reference_key.data.foreach_get("co", co)
	else:
		me.vertices.foreach_get("co", co)
	M = np.array(ob.matrix_world if matrix is None else matrix, np.float64)
	co = co.reshape(n, 3).astype(np.float64) @ M[:3, :3].T + M[:3, 3]
	me.calc_loop_triangles()
	tri = np.array([t.vertices[:] for t in me.loop_triangles], np.int64)
	flip = np.linalg.det(M[:3, :3]) < 0                     # a mirrored object: keep the faces pointing out
	corner = None
	if me.uv_layers.active:
		uv = np.array([d.uv[:] for d in me.uv_layers.active.data], np.float64)
		corner = uv[np.array([t.loops[:] for t in me.loop_triangles], np.int64)]
	if flip:
		tri = tri[:, ::-1]
		corner = corner[:, ::-1] if corner is not None else None
	return co, tri, corner


def _head_only(ob, co, tri, corner, below=0.42):
	"""The triangles within `below` metres of the top (a whole body is cut to head and shoulders), the positions
	they use, and each triangle's material slot."""
	me = ob.data
	slot = np.array([me.polygons[t.polygon_index].material_index for t in me.loop_triangles], np.int64)
	keep = (co[tri][:, :, 2] > co[:, 2].max() - below).all(1)
	if not keep.any():
		raise X.ExportError("The head mesh is empty.")
	tri, corner, slot = tri[keep], corner[keep], slot[keep]
	used = np.unique(tri)
	remap = np.full(len(co), -1, np.int64)
	remap[used] = np.arange(len(used))
	return co[used], remap[tri], corner, slot


def _plain_material(name, colour, rough=0.65):
	m = bpy.data.materials.new(name)
	m.use_nodes = True
	b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
	b.inputs["Base Color"].default_value = colour
	b.inputs["Roughness"].default_value = rough
	return m


def _object(name, co, tri, mats, which=None):
	me = bpy.data.meshes.new(name)
	me.from_pydata([tuple(p) for p in co], [], [tuple(int(i) for i in t) for t in tri])
	for m in mats:
		me.materials.append(m)
	if which is not None:
		me.polygons.foreach_set("material_index", np.asarray(which, np.int32))
	me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
	me.update()
	return bpy.data.objects.new(name, me)


def _eye_parts(co, tri):
	"""Which triangles of an eyeball are white, iris and pupil, judged from its front (-Y)."""
	c = (co.max(0) + co.min(0)) / 2
	r = float(np.ptp(co[:, 0])) / 2
	mid = co[tri].mean(1)
	off = np.hypot(mid[:, 0] - c[0], mid[:, 2] - c[2])
	front = mid[:, 1] < c[1]
	return np.where(front & (off < r * 0.18), 2, np.where(front & (off < r * 0.46), 1, 0))


def _front_points(session, name, head, eyes, folder):
	"""The 468 face points of a head (world metres, NaN where not found): a plain front render, the face finder,
	and a ray back onto the mesh. Both heads are looked at in exactly this way, so the finder's habits cancel."""
	co, tri = head
	top = co[:, 2].max()
	upper = co[co[:, 2] > top - 0.2]
	mid_x = float((upper[:, 0].min() + upper[:, 0].max()) / 2)
	scale, cz = 0.36, top - 0.125
	skin = _plain_material(name + "_skin", SKIN)
	white = _plain_material(name + "_white", (0.8, 0.78, 0.76, 1.0), 0.3)
	iris = _plain_material(name + "_iris", (0.09, 0.05, 0.025, 1.0), 0.3)
	pupil = _plain_material(name + "_pupil", (0.004, 0.004, 0.004, 1.0), 0.3)
	obs = [_object(name + "_head", co, tri, [skin])]
	for i, (eco, etri) in enumerate(eyes):
		obs.append(_object(f"{name}_eye{i}", eco, etri, [white, iris, pupil], _eye_parts(eco, etri)))
	tmp = E._TempScene(obs, (1024, 1024))
	png = os.path.join(folder, name + ".png")
	try:
		tmp.cam.type = "ORTHO"
		tmp.cam.ortho_scale = scale
		tmp.cam_ob.location = (mid_x, co[:, 1].min() - 3.0, cz)
		tmp.cam_ob.rotation_euler = (np.radians(90), 0, 0)
		tmp.render(png)
	finally:
		tmp.close()
	found = E._detect(session, [png], folder)[0]
	if not found["found"]:
		raise X.ExportError(f"No face was found on the front view of the {name} head. The head must face -Y and "
		                    "stand upright.")
	bvh = BVHTree.FromPolygons([Vector(c) for c in co], [tuple(int(i) for i in t) for t in tri])
	trees = [bvh]
	for eco, etri in eyes:
		trees.append(BVHTree.FromPolygons([Vector(c) for c in eco], [tuple(int(i) for i in t) for t in etri]))
	out = np.full((468, 3), np.nan)
	y0 = float(co[:, 1].min()) - 1.0
	for i, (px, py, _) in enumerate(found["px"][:468]):
		origin = Vector((mid_x + (px / 1024 - 0.5) * scale, y0, cz - (py / 1024 - 0.5) * scale))
		hits = [t.ray_cast(origin, Vector((0, 1, 0))) for t in trees]
		hits = [h for h in hits if h[0] is not None]
		if not hits:
			continue
		hit = min(hits, key=lambda h: h[3])
		if hit[0].y - co[:, 1].min() < 0.12:         # not through an opening onto the back of the head
			out[i] = hit[0][:]
	return out


def _visible(co, tri):
	"""True where a vertex can be seen from outside: a ray along its normal does not run back into the head."""
	from . import mh_wrap_normals as N
	vn = N.normals(co, tri)
	bvh = BVHTree.FromPolygons([Vector(c) for c in co], [tuple(int(i) for i in t) for t in tri])
	out = np.zeros(len(co), bool)
	for i, (p, n) in enumerate(zip(co, vn)):
		d = Vector(n)
		out[i] = bvh.ray_cast(Vector(p) + d * 0.0003, d, 0.05)[0] is None
	return out


def _check_engine(job):
	asked = (job.options.get("engine") or "").strip()
	engines = D.find_engines([asked] if asked else [])
	if asked and not os.path.isfile(D.dna_path(asked)):
		raise X.ExportError(f"No MetaHuman head in '{asked}'. Pick the engine folder (for example "
		                    r"C:\Program Files\Epic Games\UE_5.8) with MetaHuman Creator Core Data installed.")
	engines = [e for e in engines if D.version_of(e) == UE_VERSION or e == asked]
	if not engines:
		raise X.ExportError("The MetaHuman export needs Unreal Engine 5.8 with 'MetaHuman Creator Core Data' "
		                    "(Epic Games Launcher, the engine's Options). None was found; set its folder, or export "
		                    "with another target (that file will not be a MetaHuman).")
	if D.version_of(engines[0]) != UE_VERSION:
		raise X.ExportError(f"'{engines[0]}' is not Unreal Engine 5.8, the only version this export supports.")
	if not os.path.isfile(os.path.join(engines[0], D.PLUGIN_IN_ENGINE)):
		raise X.ExportError("This engine has no MetaHuman Creator plugin.")
	return engines[0]


def _eyeballs(session):
	"""[(positions, triangles)] of the character's eyeballs, one entry per side: Face-Off's own balls, or else an
	older eye mesh. Lashes, lids, lining and shadows are not eyeballs."""
	obs = [bpy.data.objects.get(n) for n in session.get("followers", [])]
	obs = [o for o in obs if o is not None and o.type == "MESH"]
	balls = [o for o in obs if str(o.get("faceoff_eye", "")).startswith("ball")]
	if not balls:
		other = ("lash", "lid", "lining", "shadow", "brow", "tear", "caruncle")
		balls = [o for o in obs if "eye" in o.name.lower() and not any(w in o.name.lower() for w in other)]
	# the owner's own objects: read where they stand from their settings (matrix_world is not always up to date)
	parts = [_mesh_arrays(o, E.world_matrix(o))[:2] for o in balls]
	if not parts:
		return []
	offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
	co = np.vstack([p[0] for p in parts])
	tri = np.vstack([p[1] + k for p, k in zip(parts, offsets)])
	middle = (co[:, 0].max() + co[:, 0].min()) / 2
	out = []
	for sign in (1, -1):
		keep = sign * (co[tri].mean(1)[:, 0] - middle) > 0
		used = np.unique(tri[keep])
		if len(used):
			remap = np.zeros(len(co), np.int64)
			remap[used] = np.arange(len(used))
			out.append((co[used], remap[tri[keep]]))
	return out


def _clear_old(folder, name):
	"""Take away an earlier export's files, so a failed run never leaves old data to be run in Unreal."""
	for fn in ("metahuman.json", "make_metahuman.py", "make_metahuman_log.json", "READ_ME.txt",
	           f"{name}_metahuman_head.obj", f"T_{name}_Face_BC.png", f"T_{name}_Body_BC.png"):
		p = os.path.join(folder, fn)
		if os.path.isfile(p):
			os.remove(p)


def write_metahuman(prep, job, res):
	folder = os.path.join(job.out_dir, f"{prep.name}_metahuman")
	_clear_old(folder, prep.name)
	engine = _check_engine(job)
	session = prep.session
	try:
		dna = D.read_dna(D.dna_path(engine))
	except D.DnaError as e:
		raise X.ExportError(f"MetaHuman's head could not be read: {e}") from e
	head_ob = prep.objects["head"]
	src_co, src_tri, src_corner = _mesh_arrays(head_ob)
	if src_corner is None:
		if job.textures:
			raise X.ExportError("The head has no UV map, so its skin cannot be carried to MetaHuman. Add one, or "
			                    "export with Textures off.")
		src_corner = np.zeros((len(src_tri), 3, 2))
	# A head that is not life size is measured by its eyes and brought to MetaHuman's size before anything looks at it
	src_eyes = _eyeballs(session)
	dna_gap = abs(float(D.to_blender(dna["left_eye"]["co"])[:, 0].mean() - D.to_blender(dna["right_eye"]["co"])[:, 0].mean()))
	size = 1.0
	if len(src_eyes) == 2:
		size = float(np.linalg.norm(src_eyes[0][0].mean(0) - src_eyes[1][0].mean(0))) / dna_gap
		if not 0.02 < size < 50:
			size = 1.0
	if abs(size - 1.0) > 0.15:
		src_co = src_co / size
		src_eyes = [(c / size, t) for c, t in src_eyes]
	else:
		size = 1.0
	src_co, src_tri, src_corner, tri_mat = _head_only(head_ob, src_co, src_tri, src_corner)
	# the skin: the material most of the face wears; other materials (lips of a game mesh, clothes) are not copied
	front = (src_co[src_tri][:, :, 2].mean(1) > src_co[:, 2].max() - 0.2)
	front &= src_co[src_tri][:, :, 1].mean(1) < np.median(src_co[:, 1])
	skin_slot = int(np.bincount(tri_mat[front] if front.any() else tri_mat).argmax())
	tmpl_co = D.to_blender(dna["head"]["co"])
	tmpl_tri, tmpl_corner = _triangles(dna["head"]["faces"], dna["head"]["uv"])
	eyes = {}
	for side in ("left_eye", "right_eye"):
		eyes[side] = (D.to_blender(dna[side]["co"]), _triangles(dna[side]["faces"])[0])
	os.makedirs(folder, exist_ok=True)
	tmp = tempfile.mkdtemp(prefix="faceoff_mh_")
	try:
		try:
			tmpl_lm = _front_points(session, "MetaHuman", (tmpl_co, tmpl_tri), [eyes["left_eye"], eyes["right_eye"]], tmp)
			src_lm = _front_points(session, "fitted", (src_co, src_tri), src_eyes, tmp)
		except X.ExportError:
			raise
		except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
			raise X.ExportError(f"The face finder did not run (check the System Python setting): {e}") from e
		meta = {"size": int(job.options.get("texture_size", 2048)), "face_texture": "", "body_texture": "", "texture": ""}
		if job.textures:
			mats = head_ob.data.materials
			image = T.collect(mats[min(skin_slot, len(mats) - 1)] if mats else None)["albedo"]
			if image is None or 0 in tuple(image.size):
				res.warnings.append("The head's skin picture is missing (no texture, or its file is gone); the "
				                    "MetaHuman keeps its own skin.")
			else:
				meta["texture"] = os.path.join(tmp, "source.png")
				a = T._pixels(image)
				made = T._save(a, meta["texture"], "mh_source", "sRGB")
				bpy.data.images.remove(made)
				meta["face_texture"] = os.path.join(folder, f"T_{prep.name}_Face_BC.png")
				meta["body_texture"] = os.path.join(folder, f"T_{prep.name}_Body_BC.png")
		npz_in, npz_out = os.path.join(tmp, "in.npz"), os.path.join(tmp, "out.npz")
		data = dict(tmpl_co=tmpl_co, tmpl_tri=tmpl_tri, tmpl_corner_uv=tmpl_corner,
		            tmpl_visible=_visible(tmpl_co, tmpl_tri), left_eye=eyes["left_eye"][0],
		            right_eye=eyes["right_eye"][0], src_co=src_co, src_tri=src_tri, src_corner_uv=src_corner,
		            tmpl_lm=tmpl_lm, src_lm=src_lm, src_skin=tri_mat == skin_slot, meta=json.dumps(meta))
		np.savez(npz_in, **data)
		try:
			r = subprocess.run([E.env_setting("PYTHON", "python"), "-I", os.path.join(HERE, "mh_wrap.py"), npz_in,
			                    npz_out], capture_output=True, text=True, encoding="utf-8", errors="replace",
			                   timeout=600, stdin=subprocess.DEVNULL)
		except (OSError, subprocess.SubprocessError) as e:
			raise X.ExportError(f"Wrapping the MetaHuman head did not run (check the System Python setting): {e}") from e
		if r.returncode == 3:
			raise X.ExportError(r.stdout.split("WRAP_ERROR", 1)[-1].strip())
		if r.returncode != 0 or not os.path.exists(npz_out):
			raise X.ExportError("Wrapping the MetaHuman head failed (needs the system Python with numpy, scipy and "
			                    "Pillow): " + r.stderr[-600:])
		with np.load(npz_out, allow_pickle=False) as z:
			wrapped = {k: z[k] for k in ("head", "left_eye", "right_eye")}
			report = json.loads(str(z["report"]))
	finally:
		shutil.rmtree(tmp, ignore_errors=True)

	for key, count in (("head", 24049), ("left_eye", 770), ("right_eye", 770)):
		if wrapped[key].shape != (count, 3) or not np.isfinite(wrapped[key]).all():
			raise X.ExportError(f"The wrapped {key} is not usable ({wrapped[key].shape}).")
	report["size_vs_metahuman"] = round(report["size_vs_metahuman"] * size, 4)
	if len(src_eyes) < 2 and not 0.75 < report["size_vs_metahuman"] < 1.35:
		raise X.ExportError("The head is far from life size and has no eyeballs to measure it by. Scale it to about "
		                    "life size, then export again.")
	if report["lip_gap_mm"] > 6.0:
		res.warnings.append(f"The mouth looks open ({report['lip_gap_mm']} mm). MetaHuman expects a neutral face with "
		                    "the lips together.")
	if report["surface_p95_mm"] > 4.0:
		res.warnings.append(f"Parts of the face are more than {report['surface_p95_mm']} mm from your head; compare "
		                    "the result with your photos.")
	if report["turned_triangles"] > 40:
		res.warnings.append(f"{report['turned_triangles']} faces of the wrapped head are folded over; check the result "
		                    "around the lips, eyes and ears.")

	data = {"format": "faceoff-metahuman", "version": 1, "name": prep.name, "engine_version": "5.8",
	        "head": np.round(D.to_unreal(wrapped["head"]), 5).tolist(),
	        "left_eye": np.round(D.to_unreal(wrapped["left_eye"]), 5).tolist(),
	        "right_eye": np.round(D.to_unreal(wrapped["right_eye"]), 5).tolist(),
	        "face_texture": os.path.basename(meta["face_texture"]), "body_texture": os.path.basename(meta["body_texture"]),
	        "report": report}
	path = os.path.join(folder, "metahuman.json")
	with open(path, "w", encoding="utf-8") as f:
		json.dump(data, f, separators=(",", ":"))
	script = os.path.join(folder, "make_metahuman.py")
	shutil.copyfile(os.path.join(HERE, "metahuman_ue_script.py"), script)
	obj = os.path.join(folder, f"{prep.name}_metahuman_head.obj")
	_write_obj(obj, wrapped["head"], dna["head"])
	readme = os.path.join(folder, "READ_ME.txt")
	with open(readme, "w", encoding="utf-8") as f:
		f.write(README.format(name=prep.name, folder=folder))
	res.counts["metahuman"] = report
	files = [path, script, obj, readme]
	return files + [p for p in (meta["face_texture"], meta["body_texture"]) if p and os.path.exists(p)]


def _write_obj(path, co, part):
	"""The wrapped head as an OBJ with MetaHuman's vertex order and UVs, for looking at and for the manual route."""
	ue_like = np.asarray(co) * 100.0
	with open(path, "w", encoding="utf-8") as f:
		f.write("# Face-Off head in MetaHuman layout, centimetres, Y up\n")
		for x, y, z in ue_like:
			f.write(f"v {x:.5f} {z:.5f} {-y:.5f}\n")
		for uv in part["uv"]:
			for u, v in uv:
				f.write(f"vt {u:.6f} {v:.6f}\n")
		k = 1
		for face in part["faces"]:
			f.write("f " + " ".join(f"{int(v) + 1}/{k + i}" for i, v in enumerate(face)) + "\n")
			k += len(face)


README = """{name}: your head as a MetaHuman (Unreal Engine 5.8)

One time, in your Unreal project:
  1. Edit > Plugins: enable "MetaHuman Creator" and "Python Editor Script Plugin", then restart.
  2. The engine needs "MetaHuman Creator Core Data" (Epic Games Launcher > the engine's Options).

Make the character:
  3. Tools > Execute Python Script... and pick
       {folder}{sep}make_metahuman.py
     It creates /Game/FaceOff/{name}/MHC_{name}, shapes the face vertex for vertex, applies your skin texture
     and saves. The result is written to make_metahuman_log.json in this folder.

Then continue in MetaHuman Creator as usual (open MHC_{name}): eyes, hair, body, clothes, then Rig and
Download Textures, then Assemble. Rigging and texture download need an Epic account and SEND THE FACE SHAPE TO
EPIC'S SERVERS; the script never does this for you.

Things to know:
  - The head gets the size MetaHuman gives it for its body; set the body's height there.
  - Leave "Texture Position Offset" (face settings) at 0. Raising it changes the face shape.
  - Your photo texture is a texture override. Changing the skin in Creator may hide it; run the script again.
  - Without Python: Conform > From Template with the .obj in this folder (keeps less of the likeness; untested).
  - The files here follow MetaHuman's vertex layout. Use them in your own project; do not redistribute them.
"""
README = README.replace("{sep}", os.sep)

X.WRITERS["metahuman"] = write_metahuman
