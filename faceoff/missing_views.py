# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off request for missing views (P6-02). No Blender in this file.

When the photo checker says angles are missing (a profile, a three-quarter), Face-Off writes a request folder. A person
can fulfil it with their
own Gemini app and put the pictures in the folder's `gemini` sub-folder. Face-Off itself never opens Gemini,
never calls an API, never needs a key or an account, and uploads nothing: it only writes files and, later, reads the
pictures back (generated.py, views_generated.py).

    wanted(session, check_result, include_back=False) -> (coverage, [view dicts])
    write_request(session, check_result, out_dir=None, anchors="", include_back=False) -> dict about the folder

The folder (always new, never written into again) holds: README.txt, gemini_request.json, photos/ (copies of the
photographs, not the generated views), prompts/<view>.txt (one prompt per wanted view) and an empty gemini/ folder for
the results.
"""
import json
import os
import shutil
import time

try:
	from . import checker
except ImportError:          # run from the command line with faceoff/ on the path
	import checker

# what the generator is asked for, per head angle. The wording follows the gemini-characterify skill's prompts
# (soft shadowless light, long lens, flat plain background, neutral closed mouth) and adds the side where it matters.
VIEWS = {
	"three_quarter_left": ("face_three_quarter_left.png", "three-quarter view looking left",
		"head turned 45 degrees to look towards the LEFT edge of the picture (we see more of the right side of the face)",
		"mid-grey (#858585)"),
	"three_quarter_right": ("face_three_quarter_right.png", "three-quarter view looking right",
		"head turned 45 degrees to look towards the RIGHT edge of the picture (we see more of the left side of the face)",
		"mid-grey (#858585)"),
	"profile_left": ("face_side_left.png", "profile looking left",
		"exact 90 degree side profile facing LEFT: the nose points to the left edge of the picture and only one eye is visible",
		"blue-grey (#767F89)"),
	"profile_right": ("face_side_right.png", "profile looking right",
		"exact 90 degree side profile facing RIGHT: the nose points to the right edge of the picture and only one eye is visible",
		"blue-grey (#767F89)"),
	"front": ("face_front.png", "front view",
		"looking straight into the camera, head perfectly level", "mid-grey (#858585)"),
	"back": ("face_back.png", "back view",
		"seen from directly behind, head level, showing the back of the head, the hair and the ears", "mid-grey (#858585)"),
}
PROMPT = ("Using the attached photos of this same person, make a photorealistic studio head-and-shoulders picture of {who}: {pose}. "
          "Neutral relaxed expression, mouth closed. Soft, even, shadowless lighting like an overcast day; no rim light, no "
          "dramatic shadows. Long telephoto lens look with no wide-angle distortion. Square picture with a plain flat "
          "{background} background. The whole head, both ears and the neck are visible; the face fills about half of the "
          "picture height. Keep the exact identity of the person in the photos{anchors}. No glasses, jewellery, hat or text.")
GENERIC_NAMES = ("", "head", "male", "female", "faceoff_head", "face-off head", "f1", "session")
README = """Face-Off request for missing views
Made {when} for {character}.

Face-Off cannot make these views itself. It never opens Gemini, calls an API or needs a key: it only wrote this folder.

What is wanted: {wanted}.

How to fulfil it, in your own Gemini app:
  1. Use the pictures in photos/ as the reference photos of the person.
  2. For each file in prompts/, make one picture with the Gemini app, in the same chat as the photos, one per message.
  3. Save each result in the gemini/ folder under the name gemini_request.json gives ("expected_file"), e.g. gemini/{example}.
  4. Only upload pictures of yourself, or of someone who agreed to it. Gemini's own terms apply.
Then, in Face-Off, press "Add generated views" and choose the pictures, or run
  python -I faceoff/cli.py add-generated --session <session.json> <pictures>

Generated pictures are paintings, not photos. Face-Off counts their face points at 0.2 of a photo's and their outline at
0.5, keeps them out of the texture, and lowers them further if they do not look like the same face as the photos.
To help the generator keep the likeness you may add one line about the person (age, skin, hair, brows, eyes, nose, lips)
to the prompts; none was given when this folder was made unless "identity_anchors" in gemini_request.json says so.
"""


def character_name(session, name=None):
	"""The name to use in the request: the one given, else the session's own when it is a real name (not the head's
	default "FaceOff_Head", "Male" or "Female"), else
	None (the prompts then say "the person")."""
	def ok(n):
		n = (n or "").strip()
		return n if n and n.lower() not in GENERIC_NAMES and not n.lower().startswith("faceoff_") else ""
	return ok(name) or ok(session.get("name")) or None


def source_of(view):
	"""The photo's own file: "source", or "path" for a view that has none (a session need not carry "source":
	session_format.validate does not ask for it, and a session.json written by hand passes without)."""
	return view.get("source") or view["path"]


def wanted(session, check_result, include_back=False):
	"""(coverage, wanted views): the checker's angle coverage over the switched-on photographs of this session, and
	the VIEWS keys to ask for. Generated views do not count as coverage."""
	on = {os.path.normcase(os.path.abspath(v["path"])) for v in session["views"]
	      if v.get("enabled", True) and v.get("kind") != "generated"}
	on |= {os.path.normcase(os.path.abspath(source_of(v))) for v in session["views"]
	       if v.get("enabled", True) and v.get("kind") != "generated"}
	photos = [p for p in check_result["photos"]
	          if os.path.normcase(os.path.abspath(p["path"])) in on or os.path.normcase(os.path.abspath(p["source"])) in on]
	cov = checker.analyse_set(photos, checker.load_settings())
	keys = list(cov["missing"])
	if include_back and "back" not in cov["bins"]:
		keys.append("back")
	return cov, keys


def coverage_lines(session, check_result, advice=True):
	"""The coverage text the panels show: the same count as `cli.py request-views` (switched-on photographs only,
	no generated views), so the panel never says the set is complete while Make missing views asks for profiles."""
	cov = wanted(session, check_result)[0]
	return [cov["line"]] + ([cov["advice"]] if advice else []) + list(cov.get("notes", []))


def write_request(session, check_result, out_dir=None, anchors="", include_back=False, name=None):
	"""Write a new request folder. Returns {"folder", "views", "coverage", "files"}. Raises ValueError when nothing is
	missing and no back view was asked for. `name` is the person's name for the prompts; without one they say "the
	person". `anchors` is one line about the person; without one the prompts leave it out (nothing is left to fill in)."""
	cov, keys = wanted(session, check_result, include_back)
	if not keys:
		raise ValueError("No views are missing: " + cov["line"])
	base = out_dir or os.path.join(session.get("out_dir") or os.getcwd(), "gemini_requests")
	folder = os.path.join(base, "request_" + time.strftime("%Y%m%d-%H%M%S"))
	n = 1
	while os.path.exists(folder):
		n += 1
		folder = os.path.join(base, f"request_{time.strftime('%Y%m%d-%H%M%S')}_{n}")
	for sub in ("photos", "prompts", "gemini"):
		os.makedirs(os.path.join(folder, sub))
	copied = []
	for v in session["views"]:
		if v.get("kind") == "generated" or not v.get("enabled", True):
			continue
		src = source_of(v) if os.path.exists(source_of(v)) else v["path"]
		# two photos may share a file name (front.jpg from two folders): the second copy gets a number, it does not
		# replace the first
		stem, ext = os.path.splitext(os.path.basename(src))
		fname, k = stem + ext, 2
		while fname.lower() in {c.lower() for c in copied}:
			fname, k = f"{stem}_{k}{ext}", k + 1
		shutil.copy2(src, os.path.join(folder, "photos", fname))
		copied.append(fname)
	who = character_name(session, name)
	line = anchors.strip().rstrip(".")
	views = []
	for k in keys:
		fname, label, pose, bg = VIEWS[k]
		prompt = PROMPT.format(who=who or "the person", pose=pose, background=bg, anchors=(": " + line) if line else "")
		with open(os.path.join(folder, "prompts", fname.replace(".png", ".txt")), "w", encoding="utf-8") as f:
			f.write(prompt + "\n")
		views.append({"view": k, "label": label, "expected_file": "gemini/" + fname,
		              "prompt_file": "prompts/" + fname.replace(".png", ".txt")})
	req = {"kind": "faceoff-views-request", "format": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
	       "character": who or "the person", "coverage": cov["line"], "views": views,
	       "photos": copied, "identity_anchors": anchors.strip(),
	       "rules": ["no sign-ins, terms or permission prompts approved for the owner",
	                 "generated views count much less than photos and stay out of the texture"]}
	with open(os.path.join(folder, "gemini_request.json"), "w", encoding="utf-8") as f:
		json.dump(req, f, indent=1)
	with open(os.path.join(folder, "README.txt"), "w", encoding="utf-8") as f:
		f.write(README.format(when=req["created"], character=who or "this character", example=views[0]["expected_file"].split("/")[1],
		                      wanted="; ".join(v["label"] for v in views)))
	return {"folder": folder, "views": views, "coverage": cov, "files": sorted(
		os.path.relpath(os.path.join(b, f), folder) for b, _, fs in os.walk(folder) for f in fs)}
