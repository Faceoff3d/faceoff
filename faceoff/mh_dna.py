# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Reads the MetaHuman template head from the user's own Unreal Engine install (no bpy; numpy only).

Face-Off ships none of Epic's data: the head layout (positions, UVs, faces) is read at export time from
SKM_Face.dna inside the user's engine folder and stays on the user's computer.

    find_engines()          UE install folders found on this machine, newest first
    dna_path(engine)        where the template head DNA is inside one
    read_dna(path)          {part: {"co", "uv", "faces"}} for the head, teeth and eyes
    to_blender(co)          DNA space (cm, Y up, face +Z) -> Blender space (m, Z up, face -Y)
    to_unreal(co)           Blender space -> what fit_state_to_target_vertices takes (cm, Z up)

The file layout used here: "DNA", u16 version, u16 version, u32 section count, then per section a four letter
name, two u16 versions, u32 offset and u32 size; everything is big-endian. The "geom" section is a mesh count
followed by the meshes, each led by the number of bytes it takes; arrays are a u32 length and their values.
"""
import json
import os
import struct

import numpy as np

# part -> (mesh number in the DNA, vertex count it must have)
PARTS = {"head": (0, 24049), "teeth": (1, 4246), "left_eye": (3, 770), "right_eye": (4, 770)}
DNA_IN_ENGINE = os.path.join("Engine", "Plugins", "MetaHuman", "MetaHumanCoreTechLib", "Content", "ArchetypeDNA",
                             "SKM_Face.dna")
PLUGIN_IN_ENGINE = os.path.join("Engine", "Plugins", "MetaHuman", "MetaHumanCharacter", "MetaHumanCharacter.uplugin")


class DnaError(Exception):
	"""The template head cannot be read; the message says why."""


def version_of(engine):
	"""(major, minor) of an engine folder, or None."""
	try:
		with open(os.path.join(engine, "Engine", "Build", "Build.version"), encoding="utf-8") as f:
			d = json.load(f)
		return int(d["MajorVersion"]), int(d["MinorVersion"])
	except (OSError, ValueError, KeyError, TypeError):
		return None


def find_engines(extra=()):
	"""Engine folders that hold the MetaHuman template head: those named in `extra` or FACEOFF_UE first, then the
	ones the Epic launcher knows about and the usual places, newest version first."""
	first = [p for p in list(extra) + [os.environ.get("FACEOFF_UE", "")] if p]
	found = []
	launcher = os.path.join(os.environ.get("PROGRAMDATA", r"C:\ProgramData"), "Epic", "UnrealEngineLauncher",
	                        "LauncherInstalled.dat")
	try:
		with open(launcher, encoding="utf-8-sig") as f:
			found += [i.get("InstallLocation", "") for i in json.load(f).get("InstallationList", [])]
	except (OSError, ValueError, AttributeError):
		pass
	for root in (r"C:\Program Files\Epic Games", r"D:\Program Files\Epic Games", r"C:\Epic Games",
	             r"D:\Epic Games", "/Users/Shared/Epic Games"):
		if os.path.isdir(root):
			found += [os.path.join(root, d) for d in os.listdir(root) if d.startswith("UE_")]
	found = sorted(found, key=lambda p: version_of(p) or (0, 0), reverse=True)
	out, seen = [], set()
	for p in first + found:
		key = os.path.normcase(os.path.abspath(p)) if p else ""
		if p and key not in seen and os.path.isfile(os.path.join(p, DNA_IN_ENGINE)):
			seen.add(key)
			out.append(p)
	return out


def dna_path(engine):
	return os.path.join(engine, DNA_IN_ENGINE)


class _Reader:
	def __init__(self, data, at):
		self.data, self.at = data, at

	def u32(self):
		if self.at + 4 > len(self.data):
			raise DnaError("the head file ends too early (damaged or an unknown layout)")
		v = struct.unpack_from(">I", self.data, self.at)[0]
		self.at += 4
		return v

	def array(self, kind):
		n = self.u32()
		size = n * np.dtype(kind).itemsize
		if self.at + size > len(self.data):
			raise DnaError("the head file ends too early (damaged or an unknown layout)")
		a = np.frombuffer(self.data, kind, n, self.at)
		self.at += size
		return a


def _sections(data):
	if len(data) < 11 or data[:3] != b"DNA":
		raise DnaError("not a DNA file")
	major = struct.unpack_from(">H", data, 3)[0]
	if major != 2:
		raise DnaError(f"DNA version {major} is not known to this Face-Off")
	r = _Reader(data, 7)
	out = {}
	for _ in range(r.u32()):
		if r.at + 16 > len(data):
			raise DnaError("the head file ends too early (damaged or an unknown layout)")
		name, _major, _minor, off, size = struct.unpack_from(">4sHHII", data, r.at)
		r.at += 16
		out[name] = (off, size)
	return out


def _mesh(r):
	"""One mesh: positions, texture points, normals, the corner table and the faces."""
	pos = [r.array(">f4") for _ in range(3)]
	tex = [r.array(">f4") for _ in range(2)]
	for _ in range(3):
		r.array(">f4")                       # normals
	corner_pos, corner_uv = r.array(">u4"), r.array(">u4")
	r.array(">u4")                           # corner normals
	faces = [r.array(">u4") for _ in range(r.u32())]
	n = len(pos[0])
	if not (len(pos[1]) == n and len(pos[2]) == n and len(tex[0]) == len(tex[1]) and len(corner_pos) == len(corner_uv)):
		raise DnaError("the head file has an unknown layout")
	if len(corner_pos) and (corner_pos.max() >= n or corner_uv.max() >= len(tex[0])):
		raise DnaError("the head file has an unknown layout")
	co = np.stack(pos, 1).astype(np.float64)
	uvs = np.stack(tex, 1).astype(np.float64)
	if not (np.isfinite(co).all() and np.isfinite(uvs).all()):
		raise DnaError("the head file holds values that are not numbers")
	if any(len(f) < 3 or f.max() >= len(corner_pos) for f in faces):
		raise DnaError("the head file has an unknown layout")
	return {"co": co, "faces": [corner_pos[f].astype(np.int64) for f in faces],
	        "uv": [uvs[corner_uv[f]] for f in faces]}


def read_dna(path, parts=PARTS):
	"""{part: {"co": (n, 3) in DNA space, "faces": [vertex numbers], "uv": [(corners, 2)]}}; the vertex counts are
	checked against what MetaHuman expects."""
	try:
		with open(path, "rb") as f:
			data = f.read()
	except OSError as e:
		raise DnaError(f"cannot read {path}: {e}") from e
	sections = _sections(data)
	if b"geom" not in sections:
		raise DnaError("the head file holds no geometry")
	r = _Reader(data, sections[b"geom"][0])
	count = r.u32()
	wanted = {number: name for name, (number, _) in parts.items()}
	if not wanted or count <= max(wanted):
		raise DnaError("the head file holds fewer meshes than a MetaHuman head")
	out, at = {}, r.at
	for number in range(max(wanted) + 1):
		head = _Reader(data, at)
		size = head.u32()
		if number in wanted:
			name = wanted[number]
			out[name] = _mesh(head)
			expect = parts[name][1]
			if len(out[name]["co"]) != expect:
				raise DnaError(f"the {name} has {len(out[name]['co'])} vertices, MetaHuman's has {expect}: "
				               "this engine version is not supported")
		at += 4 + size
	return out


def to_blender(co):
	co = np.asarray(co, np.float64)
	return np.stack([co[:, 0], -co[:, 2], co[:, 1]], 1) / 100.0


def to_unreal(co):
	"""Blender metres -> Unreal centimetres, Z up. A mirror of Y: the same step as DNA (x, y, z) -> (x, z, y)."""
	return np.asarray(co, np.float64) * [100.0, -100.0, 100.0]
