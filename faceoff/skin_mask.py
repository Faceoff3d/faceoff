# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off skin masks (system Python: numpy, Pillow, scipy).

For one photo, which pixels are bare skin. No hair or skin segmentation model is shipped with Face-Off (only
MediaPipe's face landmarker), so the mask is made from colour and from the fitted face points:

  - the skin's own colour is measured inside the face (the median of the pixels the face points cover);
  - a pixel is skin when its colour leans the same way as that (warm, not grey) and it is not far darker:
    black or grey hair, grey background and most clothes fail this;
  - the eyes, brows, lips and nostrils are always kept (their outlines come from the fitted face points);
  - only skin joined to the face is kept, and the non-skin area is grown a little to lose hair fringes.

A painted mask can replace it: a picture next to the photo named <photo>_skin.png (white = skin), or the
file a photo names as its "mask_override" in the session.
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

# MediaPipe face landmark numbers of the features that are kept whatever their colour
KEEP = {
	"lips": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185],
	"eye_a": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
	"eye_b": [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
	"brow_a": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
	"brow_b": [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
	"nose": [98, 97, 2, 326, 327, 64, 294, 240, 460, 75, 305],
}
# points well inside the face, used to measure the skin's colour (cheeks, nose, chin, lower forehead)
INNER = [1, 4, 5, 6, 195, 197, 50, 280, 205, 425, 101, 330, 36, 266, 187, 411, 123, 352, 199, 175, 152, 200,
         9, 8, 151, 108, 337, 69, 299, 118, 347, 207, 427, 147, 376, 192, 416, 135, 364]


def rgb_to_lab(rgb):
	"""sRGB (0..1, any shape ending in 3) to CIE L*a*b* (D65)."""
	rgb = np.asarray(rgb, np.float32)
	lin = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
	m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
	              [0.0193339, 0.1191920, 0.9503041]], np.float32)
	xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883], np.float32)
	f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
	return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_rgb(lab):
	"""The inverse of rgb_to_lab, held to 0..1."""
	lab = np.asarray(lab, np.float32)
	fy = (lab[..., 0] + 16) / 116
	f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
	xyz = np.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883], np.float32)
	m = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
	              [0.0556434, -0.2040259, 1.0572252]], np.float32)
	lin = np.clip(xyz @ m.T, 0, 1)
	return np.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin).astype(np.float32)


def delta_e(rgb_a, rgb_b):
	"""CIE76 colour difference between two sRGB arrays."""
	return np.linalg.norm(rgb_to_lab(rgb_a) - rgb_to_lab(rgb_b), axis=-1)


def skin_reference(img, points):
	"""Median L*a*b* of the photo at the given pixel positions (N, 2), each with a small patch around it."""
	H, W = img.shape[:2]
	r = max(2, W // 200)
	pts = np.asarray(points, float).reshape(-1, 2)
	pts = pts[(pts[:, 0] > r) & (pts[:, 0] < W - r) & (pts[:, 1] > r) & (pts[:, 1] < H - r)]
	if len(pts) < 5:
		return None
	patch = np.concatenate([img[int(y) - r:int(y) + r + 1, int(x) - r:int(x) + r + 1].reshape(-1, 3) for x, y in pts])
	return np.median(rgb_to_lab(patch), axis=0)


def colour_skin(lab, ref):
	"""Which pixels have the skin's colour: warm like the reference and not far darker. Returns bool (H, W)."""
	L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
	ra, rb = max(float(ref[1]), 4.0), max(float(ref[2]), 4.0)
	warm = (a * ra + b * rb) / (ra * ra + rb * rb)      # 1 = as coloured as the skin, 0 = grey
	chroma = np.hypot(a, b)
	off = np.abs(a * rb - b * ra) / np.hypot(ra, rb)     # distance from the skin's hue line
	skin = (warm > 0.42) & (warm < 2.6) & (L > 0.36 * ref[0]) & (off < 0.75 * chroma + 3)
	skin |= (L > ref[0]) & (warm > 0.2) & (off < 8)      # highlights are paler but still warm
	return skin


def painted(path):
	"""The painted mask for a photo, if there is one: <photo without extension>_skin.png."""
	p = os.path.splitext(path)[0] + "_skin.png"
	return p if os.path.exists(p) else None


MASK_WIDTH = 512       # the mask is worked out on a copy of the photo this wide: fast, and fine enough for a mask


def _erode(mask, n):
	"""The mask shrunk by n pixels (a square neighbourhood, two passes along the rows and columns: fast)."""
	if n <= 0:
		return mask
	m = ndimage.minimum_filter1d(mask.astype(np.uint8), 2 * n + 1, axis=0, mode="constant", cval=0)
	return ndimage.minimum_filter1d(m, 2 * n + 1, axis=1, mode="constant", cval=0) > 0


def _dilate(mask, n):
	if n <= 0:
		return mask
	m = ndimage.maximum_filter1d(mask.astype(np.uint8), 2 * n + 1, axis=0, mode="constant", cval=0)
	return ndimage.maximum_filter1d(m, 2 * n + 1, axis=1, mode="constant", cval=0) > 0


def photo_mask(img, face_points=None, keep=None, grow=6, override=None, inside=None):
	"""Skin mask of a photo: see _photo_mask. A photo wider than MASK_WIDTH is looked at on a smaller copy."""
	H, W = img.shape[:2]
	if override or W <= MASK_WIDTH:
		return _photo_mask(img, face_points, keep, grow, override, inside)
	k = MASK_WIDTH / W
	w, h = MASK_WIDTH, max(1, int(round(H * k)))
	small = np.asarray(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR), np.float32) / 255.0
	ins = None if inside is None else np.asarray(Image.fromarray(inside.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
	m, info = _photo_mask(small, None if face_points is None else np.asarray(face_points, float) * k,
	                      None if keep is None else [np.asarray(p, float) * k for p in keep], grow, None, ins)
	m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR), np.float32) / 255.0
	return m, info


def _photo_mask(img, face_points=None, keep=None, grow=6, override=None, inside=None):
	"""Skin mask of a photo.
	img          float RGB (H, W, 3), 0..1
	face_points  (N, 2) pixel positions known to lie inside the face (measure the skin colour, seed the area)
	keep         list of (M, 2) pixel outlines that are kept whatever their colour (eyes, brows, lips)
	grow         pixels, at a 1024-wide photo, the non-skin area is grown by
	override     path of a painted mask (white = skin); used instead of everything else
	inside       bool (H, W): where the fitted head is in this photo; kept outlines never reach outside it
	Returns (mask float32 (H, W) 0..1, info dict)."""
	H, W = img.shape[:2]
	if override:
		m = np.asarray(Image.open(override).convert("L").resize((W, H), Image.BILINEAR), np.float32) / 255.0
		return m, {"source": "painted", "skin_pct": round(float(m.mean() * 100), 1)}
	ref = skin_reference(img, face_points) if face_points is not None else None
	if ref is None:
		return np.ones((H, W), np.float32), {"source": "none", "skin_pct": 100.0}
	scale = W / 1024.0
	lab = rgb_to_lab(img)
	loose = colour_skin(lab, ref)
	# near the edge of the skin (the hair line, sideburns, the jaw against the background) the test is stricter:
	# a pixel there must be as coloured as skin and about as light as the skin around it
	L = lab[..., 0]
	sig = 20 * scale
	wl = ndimage.gaussian_filter(loose.astype(np.float32), sig)
	Ll = ndimage.gaussian_filter(np.where(loose, L, 0).astype(np.float32), sig) / np.maximum(wl, 1e-3)
	a, b = lab[..., 1], lab[..., 2]
	ra, rb = max(float(ref[1]), 4.0), max(float(ref[2]), 4.0)
	warm = (a * ra + b * rb) / (ra * ra + rb * rb)
	strict = loose & (warm > 0.62) & (L > Ll - 9)
	core = _erode(loose, max(1, int(round(22 * scale))))
	skin = (core | strict) & (L > Ll - 16)        # nowhere far darker than the skin around it (hair, deep shadow)
	kept = zone = None
	if keep:
		pim = Image.new("L", (W, H), 0)
		dr = ImageDraw.Draw(pim)
		for poly in keep:
			if len(poly) >= 3:
				dr.polygon([tuple(map(float, p)) for p in poly], fill=255)
		kept = _dilate(np.asarray(pim) > 0, max(1, int(round(14 * scale))))
		if inside is not None:      # a feature at the outline of a turned head must not bring the background in
			kept &= _erode(inside, max(1, int(round(10 * scale))))
			kept &= ~((warm < 0.25) & (L > 0.5 * ref[0]) & ~_erode(inside, int(round(30 * scale))))
		# around the features the plain colour test stands: brows, lashes and nostrils are dark and are not hair
		zone = _dilate(kept, max(1, int(round(14 * scale)))) & loose
		skin |= zone
	k = max(1, int(round(2 * scale)))
	skin = ndimage.binary_opening(skin, iterations=k)
	# only the skin joined to the face
	lab_, n = ndimage.label(skin)
	if n > 1:
		pts = np.asarray(face_points, int).reshape(-1, 2)
		pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)]
		ids = np.unique(lab_[pts[:, 1], pts[:, 0]])
		skin = np.isin(lab_, ids[ids > 0])
	# small dark holes in the skin (moles, stubble, nostril edges) are skin; big ones (hair) are not
	holes = ndimage.binary_fill_holes(skin) & ~skin
	hl, hn = ndimage.label(holes)
	if hn:
		area = ndimage.sum(holes, hl, np.arange(1, hn + 1))
		skin |= np.isin(hl, 1 + np.where(area < (30 * scale) ** 2)[0])
	g = int(round(grow * scale))
	if g > 0:
		skin = _erode(skin, g)
	# the hair line follows the colour test pixel by pixel and comes out in teeth: round the outline off
	skin = ndimage.gaussian_filter(skin.astype(np.float32), 8.0 * scale) > 0.5
	if kept is not None:
		skin |= kept | _erode(zone, max(1, int(round(3 * scale))))
	m = np.asarray(Image.fromarray((skin * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4.0 * scale)), np.float32) / 255.0
	m = np.clip(m * 2 - 1, 0, 1)        # soft on the skin side only: nothing outside the hard mask gets weight
	return m.astype(np.float32), {"source": "colour", "skin_pct": round(float(skin.mean() * 100), 1),
	                              "skin_lab": [round(float(x), 1) for x in ref]}


# ---------------------------------------------------------------- the person's own colours, learnt from all photos
# The colour rule above knows one thing about a photo: what the skin inside the face looks like. Blond, grey or
# brown hair is as warm as skin and passes it, and skin in a shadow fails it. With the fitted head's geometry
# much more is known about THIS person: which pixels are surely skin (cheeks, chin), which are surely not (well
# outside the head: backdrop, clothes, long hair) and where hair grows if there is any (the crown, the back of
# the head). Two colour models are learnt from all the photos together, skin and not-skin, and each pixel goes to
# the one that explains it better (then GrabCut tidies the border). Nothing about any one person is built in:
# lightness and colour are measured against the person's own skin, so dark and very fair skin are treated alike.
PERSON_WIDTH = 320           # the photos are looked at this wide: a face is then about 1 pixel a millimetre
# MediaPipe points round the mouth and chin: the area they span is the lower face (beard and stubble are the
# person's own and stay)
LOWER = [2, 98, 327, 205, 425, 187, 411, 192, 416, 135, 364, 169, 394, 170, 395, 140, 369, 171, 396, 175, 152, 199, 200]
SEEDS = [1, 4, 5, 6, 195, 197, 50, 280, 205, 425, 101, 330, 36, 266, 187, 411, 123, 352, 199, 175, 152, 200, 118, 347,
         207, 427, 147, 376, 192, 416, 135, 364]          # points that are bare skin on anyone (no forehead: hair may cover it)
_LIGHT_AT = 80.0             # the skin's own lightness is brought to this in the features
_CHROMA_AT = 30.0            # and its colourfulness to this
_ALIKE = 6.0                 # a not-skin colour the skin model explains nearly as well as skin itself is no evidence
_SCALP = 8.0                 # how much less likely skin is taken to be where hair grows (natural log)


def _cv2():
	try:
		import cv2
		return cv2
	except Exception:          # OpenCV comes with MediaPipe; without it the plain colour rule is used
		return None


def _gmm(cv2, X, k, rng):
	"""A mixture of up to k Gaussians over the samples X (N, 4), by k-means: [(share, mean, inverse, log det)]."""
	if len(X) > 20000:
		X = X[rng.choice(len(X), 20000, replace=False)]
	X = np.ascontiguousarray(X, np.float32)
	k = min(k, max(1, len(X) // 50))
	cv2.setRNGSeed(3)
	_, label, _ = cv2.kmeans(X, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.1), 3, cv2.KMEANS_PP_CENTERS)
	label = label.ravel()
	out = []
	for j in range(k):
		P = X[label == j]
		if len(P) < 20:
			continue
		cov = np.cov(P.T) + np.diag([16.0, 9.0, 9.0, 4.0])
		out.append((len(P) / len(X), P.mean(0), np.linalg.inv(cov).astype(np.float32), float(np.linalg.slogdet(cov)[1])))
	return out


def _log_likely(F, mix):
	"""The log likelihood (up to a constant) of the best component of a mixture for each feature vector of F."""
	best = np.full(F.shape[:-1], -1e9, np.float32)
	for share, mean, inv, logdet in mix:
		d = F - mean
		m = np.einsum("...i,ij,...j->...", d, inv, d, optimize=True)
		best = np.maximum(best, np.log(max(share, 0.05)) - 0.5 * (m + logdet))
	return best


def person_masks(photos, grow=6):
	"""Skin masks for all the photos of one person, from colour models learnt over all of them.

	photos: a list of dictionaries, all pictures (h, w) at the working size:
	  rgb (h, w, 3) uint8      the photo
	  head bool                where the fitted head is in it
	  seeds, lower bool        surely bare skin (cheeks, nose, chin) and the lower face
	  crown, scalp bool        the top of the head (hair colour is read there) and everywhere hair grows
	  keep                     outlines (M, 2) of eyes, brows, lips and nostrils seen in this photo
	  cm                       pixels to a centimetre at the head
	  approx                   the camera was placed from the outline, not from pins: the head may sit a little off
	Returns a list of (mask float32 (h, w) 0..1, info), or None when there is not enough to learn from (the plain
	colour rule is then used)."""
	cv2 = _cv2()
	if cv2 is None or not photos:
		return None
	rng = np.random.default_rng(5)
	sure = [i for i, p in enumerate(photos) if not p["approx"] and p["seeds"].sum() > 20]
	if not sure:
		return None
	labs = [cv2.cvtColor(p["rgb"], cv2.COLOR_RGB2LAB).astype(np.float32) for p in photos]
	ref = np.median(np.concatenate([labs[i][photos[i]["seeds"]] for i in sure]), axis=0)
	light = _LIGHT_AT / max(float(ref[0]), 25.0)
	chroma = float(np.clip(_CHROMA_AT / max(float(np.hypot(ref[1] - 128, ref[2] - 128)), 6.0), 0.7, 2.5))

	def features(lab):
		L = lab[..., 0]
		mean = cv2.blur(L, (5, 5))
		tex = np.sqrt(np.maximum(cv2.blur(L * L, (5, 5)) - mean * mean, 0))      # hair is busier than skin
		return np.dstack([L * 0.5 * light, (lab[..., 1] - 128) * 2.0 * chroma, (lab[..., 2] - 128) * 1.5 * chroma,
		                  np.minimum(tex * light, 30.0)]).astype(np.float32)
	F = [features(l) for l in labs]
	# each photo's exposure and white balance against the others, read from its own sure skin
	meds = {i: np.median(F[i][photos[i]["seeds"]], axis=0) for i in sure}
	middle = np.median(np.stack(list(meds.values())), axis=0)
	shift = [np.zeros(4, np.float32) for _ in photos]
	for i, m in meds.items():
		shift[i] = (middle - m).astype(np.float32)
		shift[i][3] = 0
	skin = np.concatenate([F[i][photos[i]["seeds"] | photos[i]["lower"]] + shift[i] for i in sure])
	skin_mix = _gmm(cv2, skin, 4, rng)
	dists, rest = [], []
	for i, p in enumerate(photos):
		dists.append(cv2.distanceTransform((~p["head"]).astype(np.uint8), cv2.DIST_L2, 5))
		for sel, most, add in ((dists[i] > 2.5 * p["cm"], 3000, 0), (p["crown"] & (not p["approx"]), 6000, shift[i])):
			s = F[i][sel]
			if len(s):
				rest.append(s[rng.choice(len(s), min(len(s), most), replace=False)] + add)
	if not skin_mix or not rest or sum(len(r) for r in rest) < 200:
		return None
	other_mix = _gmm(cv2, np.concatenate(rest), 10, rng)
	# a bald crown, shoulders beside the head: a "not-skin" colour that is skin says nothing
	bar = float(_log_likely(np.median(skin, axis=0)[None], skin_mix)[0]) - _ALIKE
	other_mix = [c for c in other_mix if float(_log_likely(c[1][None], skin_mix)[0]) < bar]
	out = []
	for i, p in enumerate(photos):
		head, cm, dist = p["head"], p["cm"], dists[i]
		h, w = head.shape
		Fi = F[i] + shift[i]
		ratio = _log_likely(Fi, skin_mix) - _log_likely(Fi, other_mix) if other_mix else np.ones((h, w), np.float32)
		ratio = cv2.GaussianBlur(ratio.astype(np.float32), (0, 0), 1.2)
		ratio -= _SCALP * cv2.GaussianBlur(p["scalp"].astype(np.float32), (0, 0), 3.0)
		area = dist <= (2.0 * cm if p["approx"] else 0.0)
		start = np.full((h, w), cv2.GC_BGD, np.uint8)
		start[dist <= 2.5 * cm] = cv2.GC_PR_BGD
		start[area & (ratio > 0)] = cv2.GC_PR_FGD
		core = (p["lower"] | p["seeds"]) & head
		if not p["approx"]:
			start[core] = cv2.GC_FGD
		if ((start == cv2.GC_PR_FGD) | (start == cv2.GC_FGD)).sum() > 100 and (start == cv2.GC_BGD).sum() > 100:
			f = F[i]
			picture = np.dstack([f[..., 0] * 2, f[..., 1] * 2 + 128, f[..., 2] * 2 + 128]).clip(0, 255).astype(np.uint8)
			cv2.setRNGSeed(1)
			cv2.grabCut(picture, start, None, np.zeros((1, 65)), np.zeros((1, 65)), 1, cv2.GC_INIT_WITH_MASK)
		skinm = (start == cv2.GC_FGD) | (start == cv2.GC_PR_FGD)
		# stray patches go: skin is one piece, or a good few square centimetres (an ear cut off by hair)
		lab_, n = ndimage.label(skinm)
		if n > 1:
			size = np.bincount(lab_.ravel())
			good = size >= 4.0 * cm * cm
			good[np.unique(lab_[core & skinm])] = True
			good[0] = False
			skinm = good[lab_]
		holes = ndimage.binary_fill_holes(skinm) & ~skinm          # a mole, a nostril, a catch light
		hl, hn = ndimage.label(holes)
		if hn:
			skinm |= np.isin(hl, 1 + np.where(np.bincount(hl.ravel())[1:] < cm * cm)[0])
		g = int(round(grow * w / 1024.0))
		if g > 0:
			skinm = _erode(skinm, g)
		# eyes, brows, lips and nostrils are dark or coloured by nature and are kept, unless the skin round the
		# feature is gone too: then something (a fringe) hangs in front of it
		for poly in p["keep"]:
			if len(poly) < 3:
				continue
			pim = Image.new("L", (w, h), 0)
			ImageDraw.Draw(pim).polygon([tuple(map(float, q)) for q in poly], fill=255)
			feature = _dilate(np.asarray(pim) > 0, max(1, int(round(0.35 * cm))))
			ring = _dilate(feature, max(2, int(round(0.7 * cm)))) & ~feature & head
			if ring.sum() and skinm[ring].mean() > 0.45:
				skinm |= feature & _erode(head, max(1, int(round(0.25 * cm))))
		m = np.asarray(Image.fromarray((skinm * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4.0 * w / 1024.0)), np.float32) / 255.0
		m = np.clip(m * 2 - 1, 0, 1).astype(np.float32)        # soft on the skin side only
		out.append((m, {"source": "person", "skin_pct": round(float(skinm.mean() * 100), 1),
		                "skin_lab": [round(float(ref[0]) / 2.55, 1), round(float(ref[1]) - 128, 1), round(float(ref[2]) - 128, 1)]}))
	return out


def hull(points):
	"""Convex outline (M, 2) of a set of pixel positions (a monotone chain: the sets are a few dozen points, and
	this keeps scipy.spatial, slow to load, out of the mask's time)."""
	pts = sorted(set(map(tuple, np.asarray(points, float).reshape(-1, 2).tolist())))
	if len(pts) < 3:
		return np.array(pts, float).reshape(-1, 2)

	def half(seq):
		out = []
		for p in seq:
			while len(out) >= 2 and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0]) <= 0:
				out.pop()
			out.append(p)
		return out
	lower, upper = half(pts), half(reversed(pts))
	return np.array(lower[:-1] + upper[:-1], float)
