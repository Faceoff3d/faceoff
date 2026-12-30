# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Godot 4 target (P5-02, P9-06, P7-06): a GLB with the 52 ARKit shapes as blend shapes under their exact names,
one animation per face clip (blend shape tracks; looping clips get the _loop suffix Godot reads), textures inside
the file, the eyes on the bones eye_l and eye_r, and hair at three levels of detail.

Beside the GLB (options["scripts"], on by default) go <Name>_faceoff.json and the engine files: faceoff_import.gd
(Godot's Import Script: eye shaders, eye shadow, hair distances, faceoff_eyes.gd), faceoff_eyes.gd, the shaders
and the two eye pictures. In a Godot project the GLB's .import entry is made to use the script; an entry that is
already there keeps the user's own settings. Without the script the GLB still loads with plain materials: only the
nearest hair level shows (the others are marked hidden) and the eye shadow is clear.

check_in_godot() imports a GLB or FBX in a throwaway project (Godot found by engine_check.find_godot);
compare_in_godot() holds what it sees against the export (the export's option "godot_check")."""
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile

from . import export_core as X
from . import export_eyes as EX
from . import export_formats as FMT

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = ("faceoff_import.gd", "faceoff_eyes.gd", "faceoff_eye.gdshader", "faceoff_eye_lashes.gdshader",
           "faceoff_eye_shadow.gdshader", "faceoff_tear_line.gdshader")
PICTURES = ("sclera.png", "iris_detail.png")


def _loop_suffix(prep):
	"""Godot's importer makes an animation loop when its name ends in _loop (or -loop): rename looping clips so the
	loop flag survives the GLB, which has no loop field."""
	owners = [ob.data.shape_keys for ob in prep.objects.values()] + [prep.armature]
	for owner in owners:
		if not (owner and owner.animation_data):
			continue
		for tr in owner.animation_data.nla_tracks:
			if prep.clips.get(tr.name, {}).get("loop"):
				for st in tr.strips:
					st.action.name = tr.name + "_loop"
					st.name = tr.name + "_loop"
				tr.name = tr.name + "_loop"
	for n in [n for n, c in prep.clips.items() if c["loop"]]:
		prep.clips[n + "_loop"] = prep.clips.pop(n)


def hide_nodes(path, names):
	"""Mark these nodes of a GLB as not visible (KHR_node_visibility, which Godot 4.7 reads), so that without the
	import script only the nearest hair level shows."""
	if not names:
		return
	with open(path, "rb") as f:
		data = f.read()
	length = struct.unpack_from("<I", data, 12)[0]
	doc = json.loads(data[20:20 + length])
	for node in doc.get("nodes", []):
		if node.get("name") in names:
			node.setdefault("extensions", {})["KHR_node_visibility"] = {"visible": False}
	used = doc.setdefault("extensionsUsed", [])
	if "KHR_node_visibility" not in used:
		used.append("KHR_node_visibility")
	text = json.dumps(doc, separators=(",", ":")).encode("utf-8")
	text += b" " * (-len(text) % 4)
	out = data[:12] + struct.pack("<I", len(text)) + data[16:20] + text + data[20 + length:]
	out = out[:8] + struct.pack("<I", len(out)) + out[12:]
	with open(path, "wb") as f:
		f.write(out)


def description(prep, job):
	"""What faceoff_import.gd needs to know about the file."""
	session = prep.session
	info = {"name": prep.name, "eye_movement": prep.eye_mode, "eyes": {}, "details": {}, "hair_levels": {}}
	balls = EX.balls(prep)
	if balls:
		look = EX.look_of(session)
		info["eyes"] = {side: {"node": ob.name, "bone": EX.BONES[side], "look": look[side]} for side, ob in balls.items()}
		info["limits"] = {k: v for k, v in EX.limits().items() if k in ("in", "out", "up", "down")}
	for part, ob in prep.objects.items():
		role = EX.role_of(ob)
		if role and not role.startswith("ball"):
			info["details"][ob.name] = role
			if role == "lashes":
				mat = ob.data.materials[0]
				info["lash_colour"] = prep.materials.get(mat.name, {}).get("lash_colour", [0.012, 0.009, 0.008])
		if part in prep.lods:
			info["hair_levels"][ob.name] = prep.lods[part]
	return info


def find_project(folder):
	"""The Godot project folder above `folder`, or ""."""
	d = os.path.abspath(folder)
	while True:
		if os.path.isfile(os.path.join(d, "project.godot")):
			return d
		up = os.path.dirname(d)
		if up == d:
			return ""
		d = up


def write_import(glb, project):
	"""Make the GLB's .import entry use faceoff_import.gd (beside the GLB). A new entry holds only that; in an
	existing one only an empty or missing import script is filled. Returns (the file written or "", a note)."""
	script = "res://" + os.path.relpath(os.path.join(os.path.dirname(glb), "faceoff_import.gd"), project).replace("\\", "/")
	line = 'import_script/path="%s"' % script
	p = glb + ".import"
	if not os.path.exists(p):
		with open(p, "w", encoding="utf-8", newline="\n") as f:
			f.write('[remap]\n\nimporter="scene"\ntype="PackedScene"\n\n[params]\n\n' + line + "\n")
		return p, ""
	with open(p, encoding="utf-8") as f:
		text = f.read()
	old = re.search(r'^import_script/path=(.*)$', text, re.M)
	if old and old.group(1).strip().strip('"') not in ("", script):
		return "", (os.path.basename(p) + " already runs another import script; it was left alone. Run "
		            "faceoff_import.gd from it, or set it as the Import Script.")
	if old:
		text = text[:old.start()] + line + text[old.end():]
	elif "[params]" in text:
		text = text.replace("[params]\n", "[params]\n\n" + line + "\n", 1)
	else:
		text += "\n[params]\n\n" + line + "\n"
	with open(p, "w", encoding="utf-8", newline="\n") as f:
		f.write(text)
	return p, ""


def _plain_uvs(prep):
	"""A flat front projection for the meshes without UVs (eye linings and shadow): Godot's importer makes tangents
	for every mesh and prints an error for each one that has none."""
	for ob in prep.objects.values():
		me = ob.data
		if me.uv_layers or not me.loops:
			continue
		uv = me.uv_layers.new(name="UVMap")
		lo = [min(v.co[i] for v in me.vertices) for i in (0, 2)]
		span = [max(max(v.co[i] for v in me.vertices) - lo[k], 1e-6) for k, i in enumerate((0, 2))]
		for loop, item in zip(me.loops, uv.data):
			co = me.vertices[loop.vertex_index].co
			item.uv = ((co.x - lo[0]) / span[0], (co.z - lo[1]) / span[1])


def write_godot(prep, job, res):
	if job.options.get("loop_suffix", True):
		_loop_suffix(prep)
	_plain_uvs(prep)
	files = FMT.write_gltf(prep, job, res, "GLB", "godot")
	glb = os.path.join(job.out_dir, prep.name + ".glb")
	hide_nodes(glb, {prep.objects[part].name for part, info in prep.lods.items() if info["level"]})
	loops = {n: c["loop"] for n, c in prep.clips.items()}
	if loops:
		p = os.path.join(job.out_dir, prep.name + "_clips.json")
		with open(p, "w", encoding="utf-8") as f:
			json.dump({"clips": {n: {"loop": loops[n], "frames": prep.clips[n]["frames"], "fps": X.FPS} for n in loops}}, f, indent=1)
		files.append(p)
	if job.options.get("scripts", True):
		p = os.path.join(job.out_dir, prep.name + "_faceoff.json")
		with open(p, "w", encoding="utf-8") as f:
			json.dump(description(prep, job), f, indent=1)
		files.append(p)
		for folder, names in (("engine_scripts", SCRIPTS), (os.path.join("data", "eyes"), PICTURES)):
			for name in names:
				dst = os.path.join(job.out_dir, name)
				shutil.copyfile(os.path.join(HERE, folder, name), dst)
				files.append(dst)
		project = find_project(job.out_dir)
		if project:
			written, note = write_import(glb, project)
			if written:
				files.append(written)
			if note:
				res.warnings.append(note)
	return files


X.WRITERS["godot"] = write_godot

CHECK_GD = '''extends SceneTree
# Face-Off Godot check: prints one JSON line starting with FACEOFF_CHECK, and writes the head's points (as they stand
# in the scene, through its skin) to head.bin and the points of its jawOpen shape to jaw.bin.
func _place(n: Node) -> Transform3D:
	var t := Transform3D()
	while n != null:
		if n is Node3D:
			t = (n as Node3D).transform * t
		n = n.get_parent()
	return t

func _skinned(m: MeshInstance3D, arrays: Array, points: PackedVector3Array) -> PackedVector3Array:
	var out := PackedVector3Array()
	var skeleton := m.get_node_or_null(m.skeleton) as Skeleton3D
	var bones = arrays[Mesh.ARRAY_BONES]
	if m.skin == null or skeleton == null or bones == null:
		var t := _place(m)
		for p in points:
			out.append(t * p)
		return out
	var per: int = bones.size() / points.size()
	var weights: PackedFloat32Array = arrays[Mesh.ARRAY_WEIGHTS]
	var base := _place(skeleton)
	for i in points.size():
		var v := Vector3()
		var total := 0.0
		for k in per:
			var w := weights[i * per + k]
			if w <= 0.0:
				continue
			var bind: int = bones[i * per + k]
			var bone := m.skin.get_bind_bone(bind)
			if bone < 0:
				bone = skeleton.find_bone(m.skin.get_bind_name(bind))
			v += (base * skeleton.get_bone_global_rest(bone) * m.skin.get_bind_pose(bind) * points[i]) * w
			total += w
		out.append(v / max(total, 0.000001))
	return out

func _dump(m: MeshInstance3D) -> void:
	var mesh := m.mesh as ArrayMesh
	if mesh == null:
		return
	var rest := PackedFloat32Array()
	var jaw := PackedFloat32Array()
	var key := m.find_blend_shape_by_name("jawOpen")
	for s in mesh.get_surface_count():
		var arrays := mesh.surface_get_arrays(s)
		var points: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
		for p in _skinned(m, arrays, points):
			rest.append_array(PackedFloat32Array([p.x, p.y, p.z]))
		if key >= 0:
			var shape: PackedVector3Array = mesh.surface_get_blend_shape_arrays(s)[key][Mesh.ARRAY_VERTEX]
			if mesh.blend_shape_mode == Mesh.BLEND_SHAPE_MODE_RELATIVE:
				for i in shape.size():
					shape[i] += points[i]
			for p in _skinned(m, arrays, shape):
				jaw.append_array(PackedFloat32Array([p.x, p.y, p.z]))
	for pair in [["res://head.bin", rest], ["res://jaw.bin", jaw]]:
		var f := FileAccess.open(pair[0], FileAccess.WRITE)
		f.store_buffer((pair[1] as PackedFloat32Array).to_byte_array())

func _walk(n: Node, out: Dictionary) -> void:
	if n is MeshInstance3D and n.mesh:
		var shapes = []
		for i in n.mesh.get_blend_shape_count():
			shapes.append(String(n.mesh.get_blend_shape_name(i)))
		var tex = []
		for s in n.mesh.get_surface_count():
			var m = n.get_active_material(s)
			if m is BaseMaterial3D and m.albedo_texture:
				tex.append(m.albedo_texture.get_size().x)
		out["meshes"].append({"name": String(n.name), "blend_shapes": shapes, "surfaces": n.mesh.get_surface_count(),
			"albedo_widths": tex, "aabb": [n.mesh.get_aabb().size.x, n.mesh.get_aabb().size.y, n.mesh.get_aabb().size.z]})
		if String(n.name).ends_with("_Head"):
			_dump(n)
	if n is Skeleton3D:
		for i in n.get_bone_count():
			var parent: int = n.get_bone_parent(i)
			out["bones"][n.get_bone_name(i)] = "" if parent < 0 else n.get_bone_name(parent)
	for c in n.get_children():
		_walk(c, out)

func _initialize():
	var path = OS.get_environment("FACEOFF_FILE")
	var res = load(path)
	var out = {"loaded": res != null, "version": Engine.get_version_info()["string"], "meshes": [], "bones": {},
		"animations": {}}
	if res:
		var root = res.instantiate()
		_walk(root, out)
		for ap in root.find_children("*", "AnimationPlayer", true, false):
			for a in ap.get_animation_list():
				var an = ap.get_animation(a)
				var blend_tracks = 0
				for t in an.get_track_count():
					if an.track_get_type(t) == Animation.TYPE_BLEND_SHAPE:
						blend_tracks += 1
				out["animations"][String(a)] = {"length": an.length, "loop": an.loop_mode, "blend_tracks": blend_tracks}
		root.free()
	print("FACEOFF_CHECK " + JSON.stringify(out))
	quit()
'''


def godot_exe():
	from . import engine_check as EC
	return EC.find_godot() or ""


def check_in_godot(path, timeout=240, points=False):
	"""Import `path` (.glb, .gltf or .fbx; Godot reads FBX with ufbx) in a throwaway project (temp folder, removed
	after) and return what Godot sees: meshes with their blend shapes, bones with their parents, animations. With
	points, also "head_points" and "jaw_points" (n, 3) of the head in the scene, in Godot's axes. {"error": ...} when
	it could not be done."""
	exe = godot_exe()
	if not exe:
		return {"error": "Godot 4 was not found (put godot on the PATH or set GODOT_EXE)"}
	proj = tempfile.mkdtemp(prefix="faceoff_godot_")
	ext = os.path.splitext(path)[1].lower()
	try:
		with open(os.path.join(proj, "project.godot"), "w") as f:
			f.write('config_version=5\n[application]\nconfig/name="faceoff_check"\n'
			        '[rendering]\nrenderer/rendering_method="gl_compatibility"\n')
		shutil.copyfile(path, os.path.join(proj, "character" + ext))
		if ext == ".gltf":                              # its .bin and pictures lie beside it
			folder = os.path.dirname(os.path.abspath(path))
			for name in os.listdir(folder):
				p = os.path.join(folder, name)
				if name.lower().endswith(".bin") and os.path.isfile(p):
					shutil.copyfile(p, os.path.join(proj, name))
				elif name == "textures" and os.path.isdir(p):
					shutil.copytree(p, os.path.join(proj, name))
		elif ext == ".fbx" and os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(path)), "textures")):
			shutil.copytree(os.path.join(os.path.dirname(os.path.abspath(path)), "textures"), os.path.join(proj, "textures"))
		with open(os.path.join(proj, "check.gd"), "w") as f:
			f.write(CHECK_GD)
		env = dict(os.environ, FACEOFF_FILE="res://character" + ext)

		def run(*args):
			return subprocess.run([exe, "--headless", "--path", proj, *args], capture_output=True, text=True,
			                      encoding="utf-8", errors="replace", timeout=timeout, env=env, stdin=subprocess.DEVNULL)

		try:
			r1 = run("--import")
			r2 = run("-s", "res://check.gd")
		except (OSError, subprocess.TimeoutExpired) as e:
			return {"error": f"Godot did not finish: {e}"}
		for line in (r2.stdout or "").splitlines():
			if line.startswith("FACEOFF_CHECK "):
				out = json.loads(line[len("FACEOFF_CHECK "):])
				out["log_errors"] = [x.strip() for x in (r1.stdout + r1.stderr + r2.stderr).splitlines()
				                     if x.startswith(("ERROR:", "SCRIPT ERROR"))][:8]
				if points:
					import numpy as np
					for key, name in (("head_points", "head.bin"), ("jaw_points", "jaw.bin")):
						p = os.path.join(proj, name)
						out[key] = (np.fromfile(p, np.float32).reshape(-1, 3) if os.path.exists(p)
						            else np.zeros((0, 3), np.float32))
				return out
		return {"error": "no result from Godot", "stdout": (r1.stdout + r1.stderr + r2.stdout + r2.stderr)[-800:]}
	finally:
		shutil.rmtree(proj, ignore_errors=True)


def _nearest(points, want, chunk=256):
	"""For each row of want the index and distance of the nearest row of points."""
	import numpy as np
	idx, dist = np.empty(len(want), int), np.empty(len(want))
	for i in range(0, len(want), chunk):
		d = ((want[i:i + chunk, None, :] - points[None, :, :]) ** 2).sum(-1)
		idx[i:i + chunk] = d.argmin(1)
		dist[i:i + chunk] = np.sqrt(d.min(1))
	return idx, dist


def compare_in_godot(path, expect, basis, jaw=None):
	"""Godot's view of `path` held against what the export meant to write: 52 names on the head, bones, clips with
	their lengths, and the head's points (basis: (n, 3) in Blender's axes, metres; jaw: the same for jawOpen) within
	0.1 mm. Returns (problems, numbers)."""
	import numpy as np
	from . import export_compare as C
	got = check_in_godot(path, points=True)
	if "error" in got:
		return [], {"unverified": got["error"]}
	problems = [f"Godot: {e}" for e in got.get("log_errors", [])[:3]]
	head = next((m for m in got["meshes"] if m["name"].endswith("_Head")), None)
	num = {"godot": got.get("version", ""), "shapes": len(head["blend_shapes"]) if head else 0,
	       "clips": len(got["animations"]), "bones": len(got["bones"])}
	if head is None:
		return problems + ["no head mesh arrived in Godot"], num
	missing = [k for k in expect["shapes"] if k not in head["blend_shapes"]]
	if missing:
		problems.append(f"Godot lacks {len(missing)} shape(s): {', '.join(missing[:4])}")
	problems += C.bones_problems(expect.get("bones", {}), got["bones"])
	# Godot takes a "_loop" ending as "this clip loops"
	anims = {k: {"seconds": v["length"]} for k, v in got["animations"].items() if k != "RESET"}
	want = {k: {"seconds": v["seconds"]} for k, v in expect.get("clips", {}).items()}
	if set(want) != set(anims):
		want = {k[:-len("_loop")] if k.endswith("_loop") else k: v for k, v in want.items()}
	problems += C.clips_problems(want, anims)
	pts = got["head_points"].astype(np.float64)
	if not len(pts):
		return problems + ["Godot gave no points for the head"], num
	# glTF's axes: Blender's (x, y, z) is (x, z, -y), the face towards +Z. An FBX may arrive turned half round.
	turns = {"+Z": lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1),
	         "-Z": lambda a: np.stack([-a[:, 0], a[:, 2], a[:, 1]], 1)}
	best = min(turns, key=lambda t: _nearest(pts, turns[t](basis)[::40])[1].mean())
	idx, dist = _nearest(pts, turns[best](basis))
	num.update({"faces": best, "position_err_max_mm": round(float(dist.max() * 1000), 4),
	            "height_cm": round(float(np.ptp(pts[:, 1])) * 100, 2)})
	if dist.max() * 1000 > C.LIMITS["basis_err_max_mm"]:
		problems.append(f"Godot's head is up to {dist.max() * 1000:.2f} mm from the fitted one")
	moved = got["jaw_points"].astype(np.float64)
	if jaw is not None and len(moved) == len(pts):
		err = np.linalg.norm((moved - pts)[idx] - turns[best](jaw - basis), axis=1).max() * 1000
		num["jaw_err_max_mm"] = round(float(err), 4)
		if err > C.LIMITS["shape_err_max_mm"]:
			problems.append(f"Godot's jawOpen is off by up to {err:.2f} mm")
	return problems, num
