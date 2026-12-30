# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off texture quality settings (plain Python: Blender, the bake and the tests all import it).

One dictionary says how the photo projection is cleaned up. engine.bake_texture(quality=...) takes a preset
name ("raw", "clean") or a dictionary of the keys below; with nothing given it uses the "quality" of the
session's texture settings (texture_settings.py: one home for every texture option), and a session without
texture settings gets "raw". "raw" is the bake as it was before phase 3, to the last pixel.
"""

FILL_MODES = (("off", "Off", "Leave the old texture, as it is, wherever no photo sees the skin"),
              ("nearby", "Nearby colour", "Fill what no photo sees with the skin tone around it"),
              ("mirror", "Mirror then nearby", "Copy unseen skin from the other side of the face, then fill the rest with the skin tone around it"),
              ("base", "Base texture", "Keep the old texture, tinted to the photos' skin tone, wherever no photo sees the skin"))

RAW = {
	"skin_only": False,     # per-photo skin masks: hair, clothes and background are left out of the skin
	"mask_grow": 6,         # pixels (at a 1024 photo) the non-skin area is grown by, to lose hair fringes
	"soft_joins": False,    # each photo's share fades out towards the edge of what it sees
	"colour_match": 0.0,    # 0..1: photos are pulled to one another's colour where they meet
	"delight": 0.0,         # 0..1: how much of each photo's estimated lighting is taken out
	"flatten": 0.3,         # 0..1: how much of the broad shading left after that is flattened
	"shine": False,         # a photo much brighter than the others at a spot (a highlight) counts less there
	"shadows": 0.0,         # 0..1: a photo much darker than well-lit skin at a spot (a cast shadow) counts less there
	"fill_mode": "base",    # what happens where no photo sees the skin: off, nearby, mirror, base
	"mirror_min_facing": 0.4,   # how squarely a photo must see the other side before it is copied across
	"detail": 1.0,          # 0..1: how much of the old texture's detail is kept in filled skin
	"pad": 0,               # pixels (at 2048) the islands are grown by into unused texture, against seams
	"even_seams": False,    # skin on the two sides of a UV seam is brought to one colour
	"photo_copy": False,    # also write <texture>_photo.png: the same texture with the photos' lighting left in
	"maps": False,          # also write <texture>_maps.npz: what the game texture and the extra maps are made from
}
CLEAN = dict(RAW, skin_only=True, soft_joins=True, colour_match=1.0, delight=0.8, shine=True, shadows=1.0, fill_mode="mirror", pad=16, even_seams=True,
             photo_copy=True, maps=True)
PRESETS = {"raw": RAW, "clean": CLEAN}
DEFAULT = "clean"
APPROX_WEIGHT = 0.2      # how much a photo whose camera came from its outline counts, against one fitted by pins
LABELS = {
	"skin_only": ("Skin only", "Leave hair, clothes and background out of the skin"),
	"mask_grow": ("Hair margin", "How far the hair line is pushed back, in pixels of a 1024 photo"),
	"soft_joins": ("Soft joins", "Fade each photo out towards the edge of what it sees"),
	"colour_match": ("Match colours across photos", "Pull the photos to one colour where they meet"),
	"delight": ("Remove lighting", "Take the photos' light and shade out of the skin. 0 leaves it, 1 removes all that was found"),
	"flatten": ("Flatten", "How much of the broad shading that is left is evened out"),
	"shine": ("Remove shine", "Where one photo is much brighter than the others (a highlight), use the others"),
	"shadows": ("Remove shadows", "Where a photo shows the skin much darker than well-lit skin (a hood's or a chin's shadow, beard shadow), use another photo, the other side of the face or the skin tone around it"),
	"fill_mode": ("Fill gaps", "What to put where no photo sees the skin"),
	"mirror_min_facing": ("Mirror strictness", "How squarely a photo must see the other side before it is copied across"),
	"detail": ("Keep detail", "How much of the old texture's detail stays in filled skin"),
	"pad": ("Edge padding", "Grow the islands into unused texture, in pixels at 2048"),
	"even_seams": ("Even seams", "Bring the skin on the two sides of every UV seam to one colour"),
	"photo_copy": ("Keep lit copy", "Also save the texture with the photos' lighting left in"),
	"maps": ("Keep map data", "Also save what the game texture and the extra maps are made from"),
}


def resolve(quality=None):
	"""The full settings dictionary for a bake. quality: None (the default preset), a preset name, or a (partial)
	dictionary, which may hold "preset" to start from."""
	if quality is None:
		quality = DEFAULT
	if isinstance(quality, str):
		if quality not in PRESETS:
			raise ValueError(f"unknown texture quality '{quality}' (known: {', '.join(PRESETS)})")
		return dict(PRESETS[quality])
	q = dict(PRESETS[quality.get("preset", DEFAULT)])
	for k, v in quality.items():
		if k != "preset":
			if k not in RAW:
				raise ValueError(f"unknown texture quality setting '{k}'")
			q[k] = type(RAW[k])(v)
	if q["fill_mode"] not in [m[0] for m in FILL_MODES]:
		raise ValueError(f"unknown way to fill gaps '{q['fill_mode']}' (known: {', '.join(m[0] for m in FILL_MODES)})")
	return q


def is_raw(q):
	"""True when no clean-up step is on: the bake then runs exactly the old code path."""
	return not (q.get("skin_only") or q.get("soft_joins") or q.get("colour_match", 0) > 0 or q.get("delight", 0) > 0
	            or q.get("shine") or q.get("shadows", 0) > 0 or q.get("fill_mode", "base") != "base" or q.get("pad", 0) > 0)


def add_to_job(session, quality, d, meta, views, X0, fade, all_uv):
	"""engine.bake_prepare's hook: put the settings and what the clean-up steps need into the bake's job
	(d = arrays, meta = the rest). With the "raw" settings nothing is added and the job is the old one."""
	q = resolve(quality)
	if is_raw(q):
		return q
	meta["quality"] = q
	d["X0"], d["fade"], d["all_uv"] = X0, fade, all_uv       # the unfitted head (for mirroring), the neck fade, every UV
	for mv, v in zip(meta["views"], views):
		mv["lm"] = [[p["lm"], p["v"]] for p in v.get("pins") or [] if p.get("lm") is not None and p.get("v") is not None]
		if v.get("mask_override"):       # a painted skin mask for this photo (white = skin)
			mv["mask"] = v["mask_override"]
			mv["mask_auto"] = bool(v.get("mask_auto"))     # made by Face-Off for a photo without a face, not painted
		if v.get("cam_source") in ("outline", "hint"):
			# a camera placed from the outline can sit a centimetre or two off: where a pinned photo sees the same
			# skin, that one counts, so features are not doubled
			mv["approx"] = True
			mv["weight"] = mv.get("weight", 1.0) * APPROX_WEIGHT
	return q
