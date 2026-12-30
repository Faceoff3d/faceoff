# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Build Face-Off's own hair styles (P7-07) with faceoff/hair_scalp.py (scalp rules) and faceoff/hair_grow.py (grown
cards), into faceoff/data/hair/<id>/.

System Python with numpy and Pillow (the level-of-detail step needs Pillow); no Blender. After this run
    python -I tools/build_hair_lods.py            (the levels of detail and the 512 px pictures)
    blender -b --factory-startup -P tools/render_hair_thumbs.py -- --missing     (thumbnails)
    python -I tools/check_hair_library.py

    python -I tools/build_hair_originals.py [--only id ...] [--list] [--out DIR]

--out writes the entries into another folder (a trial run; the library and library.json are left alone).

Every style is CC0, author "Face-Off". Its manifest carries the "generator" block, so it can be rebuilt from it.
"""
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from faceoff import hair_library as L  # noqa: E402
from faceoff import hair_make as M  # noqa: E402
from faceoff import hair_scalp as S  # noqa: E402

DARK = [0.075, 0.062, 0.058]        # black
BROWN = [0.200, 0.115, 0.070]       # dark brown
GREY = [0.46, 0.45, 0.45]


def T(gender="men", length="buzz", texture="straight", form="none", words=()):
	return {"gender": gender, "length": length, "texture": texture, "form": form, "words": list(words)}


# id, name, kind, tags, generator parameters
ORIGINALS = [
	("fo_buzz_1", "Buzz cut 1 (1 mm)", "scalp", T("any", words=["buzz", "clippers", "grade 1", "shaved"]),
	 {"type": "scalp", "colour": DARK, "top_mm": 1.0, "side_mm": 1.0, "density": 0.92, "soft_mm": 7, "sideburn": 0.8,
	  "seed": 101}),
	("fo_buzz_3", "Buzz cut 3 (3 mm)", "scalp", T("any", words=["buzz", "clippers", "grade 3", "twa"]),
	 {"type": "scalp", "colour": DARK, "top_mm": 3.0, "side_mm": 3.0, "density": 1.0, "soft_mm": 7, "sideburn": 0.8,
	  "seed": 103}),
	("fo_crew_cut", "Crew cut", "scalp", T(length="short", words=["crew", "military", "short back and sides", "grown"]),
	 {"type": "grow", "colour": BROWN, "top_mm": 15.0, "side_mm": 2.5, "fade_top": 0.66, "fade_zone": 0.14, "fade_h": 0.10,
	  "sideburn": 0.8, "soft_mm": 5, "direction": "forward", "front": 0.6, "cards": 380, "card_mm": 7, "segments": 3,
	  "card_min_mm": 8, "lift": 0.6, "volume_mm": 3, "messy": 0.2, "twist": 10, "seed": 105}),
	("fo_low_fade", "Low fade", "scalp", T(length="short", form="fade", words=["fade", "barber", "low"]),
	 {"type": "scalp", "colour": DARK, "top_mm": 9.0, "side_mm": 1.6, "fade_top": 0.66, "fade_zone": 0.14, "fade_h": 0.19,
	  "back_h": 0.34, "sideburn": 0.8, "density": 1.0, "soft_mm": 5, "seed": 107}),
	("fo_mid_fade", "Mid fade", "scalp", T(length="short", form="fade", words=["fade", "barber", "mid"]),
	 {"type": "scalp", "colour": DARK, "top_mm": 9.0, "side_mm": 1.5, "fade_top": 0.68, "fade_zone": 0.12, "fade_h": 0.17,
	  "side_h": 0.62, "back_h": 0.42, "sideburn": 0.7, "density": 1.0, "soft_mm": 5, "seed": 109}),
	("fo_high_fade", "High fade", "scalp", T(length="short", form="fade", words=["fade", "barber", "high", "skin fade"]),
	 {"type": "scalp", "colour": DARK, "top_mm": 10.0, "side_mm": 1.0, "fade_top": 0.74, "fade_zone": 0.10, "fade_h": 0.20,
	  "side_h": 0.66, "back_h": 0.50, "density": 1.0, "soft_mm": 4, "seed": 111}),
	("fo_taper", "Taper", "scalp", T(length="short", form="fade", words=["taper", "barber", "neckline"]),
	 {"type": "scalp", "colour": BROWN, "top_mm": 10.0, "side_mm": 4.0, "fade_top": 0.54, "fade_zone": 0.18, "fade_h": 0.07,
	  "sideburn": 1.0, "density": 1.0, "soft_mm": 6, "seed": 113}),
	("fo_receding_buzz", "Receding buzz", "scalp", T(words=["receding", "thinning", "widow's peak", "buzz", "balding"]),
	 {"type": "scalp", "colour": BROWN, "top_mm": 2.5, "side_mm": 2.0, "recession": 0.9, "hairline_raise": 0.05,
	  "sideburn": 0.8, "density": 0.95, "soft_mm": 10, "seed": 115}),
	("fo_grey_buzz", "Grey buzz cut", "scalp", T(words=["buzz", "grey", "older"]),
	 {"type": "scalp", "colour": GREY, "top_mm": 2.0, "side_mm": 1.5, "recession": 0.4, "sideburn": 0.8, "density": 0.85,
	  "soft_mm": 9, "seed": 117}),
	("fo_waves", "360 waves", "scalp", T(length="buzz", texture="coily", words=["waves", "360", "brush cut"]),
	 {"type": "scalp", "colour": DARK, "top_mm": 3.5, "side_mm": 1.5, "fade_top": 0.66, "fade_zone": 0.12, "fade_h": 0.14,
	  "sideburn": 0.6, "density": 1.0, "soft_mm": 5, "waves_mm": 13, "seed": 119}),
	# grown: an under-layer from the scalp rules plus cards (faceoff/hair_grow.py)
	("fo_side_part", "Side part", "scalp", T(length="short", words=["side part", "parting", "classic", "office", "grown"]),
	 {"type": "grow", "colour": BROWN, "top_mm": 62.0, "side_mm": 8.0, "fade_top": 0.64, "fade_zone": 0.12, "fade_h": 0.10,
	  "sideburn": 0.8, "part_line": 3.2, "soft_mm": 5, "direction": "side", "part": 0.55, "front": 0.45, "cards": 225,
	  "card_mm": 10, "segments": 5, "card_min_mm": 10, "lift": 0.18, "volume_mm": 6, "messy": 0.04, "twist": 4,
	  "seed": 201}),
	("fo_slick_back", "Slick back", "scalp", T(length="short", words=["slick back", "slicked", "combed back", "gel", "grown"]),
	 {"type": "grow", "colour": DARK, "top_mm": 90.0, "side_mm": 6.0, "fade_top": 0.66, "fade_zone": 0.10, "fade_h": 0.12,
	  "side_h": 0.62, "soft_mm": 5, "direction": "back", "front": 0.25, "cards": 230, "card_mm": 14, "segments": 5,
	  "card_min_mm": 10, "lift": 0.22, "volume_mm": 7, "messy": 0.04, "twist": 4, "seed": 203}),
	("fo_undercut", "Undercut", "scalp", T(length="short", words=["undercut", "disconnected", "swept over", "grown"]),
	 {"type": "grow", "colour": BROWN, "top_mm": 85.0, "side_mm": 2.5, "fade_top": 0.775, "fade_zone": 0.012, "fade_h": 0.03,
	  "side_h": 0.62, "soft_mm": 4, "direction": "side", "part": 0.8, "front": 0.4, "cards": 230, "card_mm": 13,
	  "segments": 5, "card_min_mm": 20, "lift": 0.3, "volume_mm": 11, "messy": 0.08, "twist": 6, "seed": 213}),
	("fo_short_curly", "Short curly top, fade", "scalp", T(length="short", texture="curly", form="fade",
	                                                        words=["curly", "curls", "fade", "high top", "grown"]),
	 {"type": "grow", "colour": DARK, "top_mm": 28.0, "side_mm": 1.5, "fade_top": 0.70, "fade_zone": 0.10, "fade_h": 0.18,
	  "side_h": 0.64, "back_h": 0.46, "soft_mm": 5, "direction": "up", "curl_mm": 3.5, "turns": 1.0, "cards": 250,
	  "card_mm": 8, "segments": 5, "card_min_mm": 8, "lift": 0.65, "volume_mm": 12, "messy": 0.6, "twist": 35, "seed": 205}),
	("fo_short_coily", "Short coily", "scalp", T("any", length="short", texture="coily",
	                                             words=["coily", "afro", "kinky", "4c", "twa", "grown"]),
	 {"type": "grow", "colour": DARK, "top_mm": 14.0, "side_mm": 6.0, "fade_top": 0.55, "fade_zone": 0.20, "fade_h": 0.07,
	  "soft_mm": 5, "direction": "up", "curl_mm": 2.0, "turns": 1.8, "cards": 400, "card_mm": 6, "segments": 3,
	  "card_min_mm": 6, "lift": 0.8, "volume_mm": 7, "messy": 0.8, "twist": 45, "seed": 207}),
	("fo_textured_crop", "Textured crop", "scalp", T(length="short", form="fade", words=["crop", "caesar", "french crop", "fringe", "grown"]),
	 {"type": "grow", "colour": BROWN, "top_mm": 22.0, "side_mm": 3.0, "fade_top": 0.62, "fade_zone": 0.12, "fade_h": 0.14,
	  "recession": 0.3, "sideburn": 0.6, "soft_mm": 6, "direction": "forward", "front": 0.2, "cards": 380, "card_mm": 9,
	  "segments": 3, "card_min_mm": 8, "lift": 0.35, "volume_mm": 5, "messy": 0.3, "twist": 15, "seed": 209}),
	# grown with a shape (faceoff/hair_locks.py): afro, twists, locs, braids, cornrows, ringlets, knots
	("fo_big_afro", "Afro, large", "scalp", T("any", length="medium", texture="coily", form="afro",
	                                          words=["afro", "big", "natural", "4c", "grown"]),
	 {"type": "grow", "shape": "afro", "colour": DARK, "under_mm": 8.0, "soft_mm": 1.5, "rise_m": 0.05, "height_mm": 54, "grain_mm": 9,
	  "count": 460, "spacing_mm": 8, "length_mm": 11, "card_mm": 10, "seed": 301}),
	("fo_twists", "Two-strand twists", "scalp", T("any", length="short", texture="coily",
	                                              words=["twists", "two strand", "sponge", "natural", "grown"]),
	 {"type": "grow", "shape": "twists", "colour": DARK, "under_mm": 2.5, "soft_mm": 4, "count": 96, "spacing_mm": 10.5,
	  "length_mm": 48, "radius_mm": 3.8, "sides": 3, "segments": 4, "lift": 0.7, "gravity": 0.45, "comb": 0.3, "twist": 65,
	  "tip": 0.65, "layer_mm": 8, "seed": 303}),
	("fo_locs", "Locs, shoulder length", "scalp", T("any", length="medium", texture="coily", form="dreads",
	                                                words=["locs", "dreadlocks", "dreads", "grown"]),
	 {"type": "grow", "shape": "locs", "colour": DARK, "under_mm": 3.0, "soft_mm": 4, "count": 56, "spacing_mm": 14,
	  "length_mm": 210, "radius_mm": 5.2, "sides": 3, "segments": 7, "lift": 0.45, "gravity": 0.9, "comb": 0.7, "twist": 14,
	  "tip": 0.8, "layer_mm": 14, "seed": 305}),
	("fo_box_braids", "Box braids, long", "scalp", T("women", length="long", texture="coily", form="braids",
	                                                 words=["box braids", "braids", "knotless", "protective", "grown"]),
	 {"type": "grow", "shape": "braids", "colour": DARK, "under_mm": 3.0, "soft_mm": 4, "count": 130, "spacing_mm": 9,
	  "length_mm": 340, "radius_mm": 6.0, "sides": 2, "segments": 9, "lift": 0.3, "gravity": 0.9, "comb": 0.65,
	  "twist": 26, "tip": 0.75, "layer_mm": 14, "seed": 307}),
	("fo_cornrows", "Cornrows, straight back", "scalp", T("any", length="short", texture="coily", form="cornrows",
	                                                      words=["cornrows", "braids", "straight back", "canerows", "grown"]),
	 {"type": "grow", "shape": "cornrows", "colour": DARK, "under_mm": 1.5, "under_density": 0.6, "soft_mm": 3, "rows": 10,
	  "radius_mm": 5.4, "sides": 4, "segments": 14, "tail_mm": 55, "flat": 0.75, "seed": 309}),
	("fo_curly_medium", "Curly, medium", "scalp", T("any", length="medium", texture="curly",
	                                                words=["curly", "curls", "mop", "grown"]),
	 {"type": "grow", "shape": "ringlets", "colour": BROWN, "under_mm": 4.0, "soft_mm": 5, "count": 130, "spacing_mm": 9,
	  "length_mm": 85, "curl_mm": 7.0, "turns": 1.8, "card_mm": 13, "segments": 9, "lift": 0.65, "gravity": 0.35,
	  "comb": 0.3, "layer_mm": 14, "twist": 80, "face_h": 0.72, "seed": 311}),
	("fo_curly_bob", "Curly bob", "scalp", T("women", length="medium", texture="curly", form="bob",
	                                         words=["curly", "curls", "bob", "shoulder", "grown"]),
	 {"type": "grow", "shape": "ringlets", "colour": DARK, "under_mm": 4.0, "soft_mm": 5, "count": 115, "spacing_mm": 9.5,
	  "length_mm": 165, "curl_mm": 9.0, "turns": 2.2, "card_mm": 18, "segments": 10, "lift": 0.55, "gravity": 0.8,
	  "comb": 0.45, "layer_mm": 18, "twist": 80, "seed": 313}),
	("fo_top_knot", "Top knot", "scalp", T("any", length="medium", form="bun",
	                                      words=["top knot", "man bun", "bun", "grown"]),
	 {"type": "grow", "shape": "knot", "colour": BROWN, "under_mm": 3.0, "soft_mm": 4, "sideburn": 0.5, "count": 170,
	  "spacing_mm": 8, "card_mm": 13, "segments": 5, "at": [180, 0.97], "knot_mm": 24, "radius_mm": 10.5, "lift": 0.05,
	  "comb": 0.0, "gravity": 0.0, "messy": 0.02, "seed": 315}),
	("fo_low_bun", "Low bun", "scalp", T("women", length="long", form="bun",
	                                     words=["low bun", "bun", "chignon", "tied back", "grown"]),
	 {"type": "grow", "shape": "knot", "colour": DARK, "under_mm": 3.0, "soft_mm": 4, "count": 170, "spacing_mm": 8,
	  "card_mm": 14, "segments": 5, "at": [180, 0.45], "knot_mm": 34, "radius_mm": 13.0, "lift": 0.05, "comb": 0.0,
	  "gravity": 0.0, "messy": 0.02, "seed": 317}),
]


def build(sid, name, kind, tags, p, heads, lib_dir=None):
	t0 = time.time()
	res = M.generate(sid, p, heads)
	out = os.path.join(lib_dir or L.LIB_DIR, sid)
	tmp = out + ".building"
	shutil.rmtree(tmp, ignore_errors=True)
	man = M.write_entry(sid, name, kind, tags, res, tmp)
	for keep in ("thumb.png",):
		if os.path.isfile(os.path.join(out, keep)):
			shutil.copy2(os.path.join(out, keep), os.path.join(tmp, keep))
	problems = L.validate(man, tmp)
	if problems:
		shutil.rmtree(tmp, ignore_errors=True)
		raise RuntimeError(f"{sid} does not validate: " + "; ".join(problems))
	shutil.rmtree(out, ignore_errors=True)
	os.replace(tmp, out)
	print(f"{sid}: {res['triangles']} triangles, {res['visible'] * 100:.1f}% of the picture is hair, {time.time() - t0:.1f} s", flush=True)


def update_library_json():
	"""library.json lists exactly the entries that are present."""
	path = os.path.join(L.LIB_DIR, "library.json")
	info = json.load(open(path, encoding="utf-8"))
	info["ids"] = sorted(d for d in os.listdir(L.LIB_DIR) if os.path.isfile(os.path.join(L.LIB_DIR, d, "hair.json")))
	with open(path, "w", encoding="utf-8", newline="\n") as f:
		json.dump(info, f, indent=1)
		f.write("\n")


def main():
	argv = sys.argv[1:]
	if "--list" in argv:
		for sid, name, kind, *_ in ORIGINALS:
			print(sid, "|", name, "|", kind)
		return
	out = None
	if "--out" in argv:
		i = argv.index("--out")
		out = argv[i + 1]
		del argv[i:i + 2]
		os.makedirs(out, exist_ok=True)
	only = [a for a in argv if not a.startswith("--")]
	heads = S.load_heads()
	for sid, name, kind, tags, p in ORIGINALS:
		if only and sid not in only:
			continue
		build(sid, name, kind, tags, p, heads, out)
	if out is None:
		update_library_json()


if __name__ == "__main__":
	main()
