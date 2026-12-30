# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Read Face-Off's interface from the source text, without Blender (P11-01). Used by docs_build.py and docs_check.py.

The plan wanted a dump made inside Blender; this reads the same facts from the code with Python's `ast`, so the manual's
checks need no Blender and no add-on registration. What it finds:

    panels      every class with a bl_label and bl_idname starting FACEOFF_PT: label, parent id, file
    operators   every class with a bl_idname: idname, label, description (the class docstring), file, internal flag
                (labels that start "Face-Off:" are undo-step names, not buttons)
    texts       every label a user can read: panel and operator labels, text= of layout calls, name= of properties,
                items of enums, the titles of help_texts, the labels of settings_store
    commands    the command-line commands of faceoff/cli.py and the other *cli.py files, with their help text
"""
import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _py(root):
	base = os.path.join(root, "faceoff")
	for name in sorted(os.listdir(base)):
		if name.endswith(".py"):
			yield name, os.path.join(base, name)


def _const(node):
	return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _class_attrs(cls):
	out = {}
	for stmt in cls.body:
		if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
			s = _const(stmt.value)
			if s is not None:
				out[stmt.targets[0].id] = s
	return out


def scan(root=ROOT):
	panels, operators, texts, commands = [], [], set(), []
	for name, path in _py(root):
		with open(path, encoding="utf-8") as f:
			tree = ast.parse(f.read())
		doc_ids = set()
		for node in ast.walk(tree):
			if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
				first = node.body[0]
				if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
					doc_ids.add(id(first.value))
		for node in ast.walk(tree):
			if isinstance(node, ast.ClassDef):
				a = _class_attrs(node)
				idname = a.get("bl_idname", "")
				label = a.get("bl_label", "")
				if label:
					texts.add(label)
				if idname.startswith("FACEOFF_PT") or (label and node.name.startswith("FACEOFF_PT")):
					panels.append({"class": node.name, "label": label, "parent": a.get("bl_parent_id", ""), "file": name})
				elif "bl_idname" in a and ("." in idname):
					doc = (ast.get_docstring(node) or "").strip().split("\n")[0]
					operators.append({"idname": idname, "label": label, "description": doc, "file": name,
					                  "internal": label.startswith("Face-Off:") or not label})
			if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
				v = node.value
				if 2 <= len(v) <= 60 and "\n" not in v and v[:1].isupper():
					texts.add(v)                       # any short capitalised string: buttons made through helper functions too
			if isinstance(node, ast.Call):
				for kw in node.keywords:
					if kw.arg in ("text", "name") and _const(kw.value):
						texts.add(_const(kw.value))
			if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "WORKFLOW_COMMANDS" for t in node.targets):
				try:
					for cmd, text in ast.literal_eval(node.value):
						commands.append({"command": cmd, "help": text, "file": name})
				except (ValueError, SyntaxError):
					pass
			if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_parser" and node.args and _const(node.args[0]):
				helptext = ""
				for kw in node.keywords:
					if kw.arg == "help" and _const(kw.value):
						helptext = _const(kw.value)
				commands.append({"command": _const(node.args[0]), "help": helptext, "file": name})
	import sys
	sys.path.insert(0, os.path.join(root, "faceoff"))
	import importlib
	for mod in ("help_texts", "settings_store"):
		sys.modules.pop(mod, None)
	help_texts = importlib.import_module("help_texts")
	for key in help_texts.SECTIONS:
		texts.add(help_texts.HELP[key]["title"])
	try:
		settings_store = importlib.import_module("settings_store")
		for spec in settings_store.SPEC.values():
			texts.add(spec["label"])
		for label in settings_store.GROUP_LABELS.values():
			texts.add(label)
	except Exception:
		pass
	seen, unique = set(), []
	for c in commands:
		if c["command"] not in seen:
			seen.add(c["command"])
			unique.append(c)
	return {"panels": panels, "operators": operators, "texts": texts, "commands": unique, "help": help_texts}
