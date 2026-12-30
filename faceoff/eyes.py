# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off eyes (P9-01, P9-02): two separate eyeballs per head, seated under the lids after every fit.

Runs inside Blender. Every length here is in metres, in the unscaled frame that engine.rest_coords gives (the
head at scale 1, with its sideways offset when a file holds several heads). L is the character's left eye,
which is at +X; the eyes look along -Y.

    default_block()              what session["eyes"] holds for a head with no Face-Off eyeballs yet
    owns(ob)                     True for every object this module (or eye_details, eye_look) made
    rims(head)                   the two lid openings: ordered rim vertices, corners, which part is central
    sdf(P, c, g, R, level)       distance from points to the eye surface (negative inside)
    after_apply(session, X)      called by engine.apply: seat, lid snap, look-key fix, eyeballs, lining, details
    clearance_report(session)    how close the lids come to the eye in a list of poses
    convert_old_eyes(session)    replace a one-mesh pair of eyes with two eyeballs (also: add them to a head)
    centres(session)             each eye's rotation centre and forward axis (what a face rig needs)
    tuck_old_eyes(session)       a head that keeps an older one-mesh pair of eyes: nothing of them shows through the face
    old_eye_showing(session)     how much of such a pair is out through the face (a measurement)
    set_level, set_radius, set_depth, reseat     what the panel calls

What the seat does, in order (plan/phase_09_eyes/RESEARCH.md section 3): the height of each centre comes from the
lid opening; sideways and depth come from a least-squares fit of the ball to the middle part of the rim; both eyes
get the same depth; then the lids are moved onto the ball (a separate shape key, FaceOff_EyeSeat, so the fit
itself is untouched), the lid part of the eight eyeLook shapes is pushed clear of the turned eye, and a small
shape (FaceOff_EyeBlinkFix...) keeps the lid outside the eye half-way through a blink.
"""
import json
import math
from collections import Counter

import bpy
import numpy as np

from . import shape_keys as SK

PROP = "faceoff_eye"                # custom property on every object made here: "ball_L", "lining_R", "lashes", ...
SPEC = "faceoff_eye_spec"           # what the mesh was built for (radius, level, ...): rebuilt when it changes
SEAT_KEY = "FaceOff_EyeSeat"        # the lid snap, a shape key on the head (value 1)
BLINK_FIX = "FaceOff_EyeBlinkFix"   # + "Left" / "Right": keeps the lid outside the eye half-way through a blink
BLINK_STOP = BLINK_FIX + "Stop"     # + "Left" / "Right": holds the lids shut where they meet, up to a blink of 1
STOP_FROM = 0.98                    # a blink that meets this late needs no stop
# (OVER, HUG_KEEP and SHUT_PASS also set how far past the ARKit shape a part-way blink goes: at 0.7 under 1.5 mm)
BLINK_OVER = BLINK_FIX + "Over"     # + "Left" / "Right": lays the shutting upper lid in front of the lower one
OVER = 0.0005                       # by this much
OVER_REACH = 0.005                  # the skin this far up the upper lid comes with it
HUG, HUG_KEEP = 0.0017, 0.4         # a shut upper lid lies this far off the eye; of what it stands further, this share is kept
HUG_FROM = 0.0012                   # ...from here up its skin, in full from twice as far (the edge stays where it was)
# a shut upper edge ends this far below the lower one (below 0: above it, where the lower lid's edge fills the line;
# any further down, the upper lid's own edge shows as a pale strip); the skin SHUT_REACH up comes along
SHUT_PASS, SHUT_REACH = -0.00015, 0.009
FIX_PREFIX = "FaceOff_EyeFix_"      # + an ARKit shape's name: the correction that keeps the lids clear of the eye in it
KEYFIX_PROP = "faceoff_eye_keyfix"  # on a head seated by the first build: the ARKit offsets it changed (put back on sight)
LEVELS = (("game", "Game", "A plain ball of about 140 triangles; the iris gets its depth from the material"),
          ("high", "High", "A ball with the cornea bulge, about 750 triangles, for close-ups"))
SIDES = ("L", "R")
SIDE_NAME = {"L": "Left", "R": "Right"}
SIGN = {"L": 1.0, "R": -1.0}        # which way +X is "out" for that eye

GAP = 0.0003                        # the lid rests this far off the eye
FIX_GAP = 0.0002                    # the least the look-key fix leaves between a lid and the turned eye
IRIS_R = 0.00585                    # visible iris 11.7 mm across
CORNEA_R = 0.0078                   # radius of the cornea's front surface
CHAMBER = 0.0027                    # the iris plane lies this far behind the cornea's apex
HEIGHT_SHARE = 0.56                 # the eye centre's height, as a share of the lid opening from the lower lid
NASAL = 0.0003                      # the eye centre sits this far towards the nose from the middle of the lid corners
LOOK_WIDE, LOOK_REST = 0.0007, 0.0005      # a central rim point further than this from the turned eye is brought to this
CORNER_PULL = 0.0028               # an inner corner vertex is pulled towards the ball by this much at most
OUTER_PULL = 0.004                  # an outer corner vertex by this much: the outer corner always lies on the eye
SNAP_REACH = 0.008                  # skin within this distance of the rim follows the rim's correction
NEAR = 0.024                        # only skin this close to an eye centre is ever tested against the eye
RADIUS_MM = (11.0, 13.0)
DEPTH_MM = (-3.0, 3.0)
OPENING_MIN = 0.005                 # a lid opening lower than this is "half closed"
# what one unit of each ARKit eyeLook key stands for, in degrees of eyeball turn (RESEARCH.md finding 5)
KEY_ANGLE = {"In": 29.0, "Out": 28.5, "Down": 23.4, "Up": 14.0}
LIMITS = {"in": 30.0, "out": 30.0, "down": 25.0, "up": 20.0}


def _load_limits():
	"""faceoff/data/eyes/eye_limits.json holds the same numbers for the engine scripts; when it is there it wins."""
	import os
	path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "eyes", "eye_limits.json")
	if not os.path.exists(path):
		return
	with open(path, encoding="utf-8") as f:
		d = json.load(f)
	for k in ("in", "out", "down", "up", "min_target_m"):
		if k in d:
			LIMITS[k] = float(d[k])
	for k in KEY_ANGLE:
		if "key_" + k.lower() in d:
			KEY_ANGLE[k] = float(d["key_" + k.lower()])


_load_limits()
LOOK_KEYS = tuple(f"eyeLook{d}{s}" for d in ("In", "Out", "Up", "Down") for s in ("Left", "Right"))
LID_KEYS = tuple(f"eye{d}{s}" for d in ("Blink", "Squint", "Wide") for s in ("Left", "Right"))

_cache = {}


def _E():
	from . import engine
	return engine


def log(*a):
	print("[faceoff eyes]", *a, flush=True)


# ---------------------------------------------------------------- session block
def default_block(model="legacy"):
	"""session["eyes"]: one block for the whole of Phase 9 (session format 6)."""
	from . import session_format as F
	b = json.loads(json.dumps(F.EYES_DEFAULT))
	b["model"] = model
	return b


def block(session):
	if not isinstance(session.get("eyes"), dict):
		session["eyes"] = default_block()
	return session["eyes"]


def block_for(head_ob, followers):
	"""The block of a new session: "ball" when the head already comes with Face-Off eyeballs."""
	names = [f for f in followers or []]
	has = any(bpy.data.objects.get(n) is not None and owns(bpy.data.objects[n]) for n in names)
	b = default_block("ball" if has else "legacy")
	kind = head_ob.get("faceoff_default_head") if head_ob is not None else None
	if kind == "female":                # longer on the female head, shorter on the male one
		b["details"]["lash_length"] = 1.1
	elif kind == "male":
		b["details"]["lash_length"] = 0.82
	for n in names:              # the head file may have been built with other choices: read them back
		ob = bpy.data.objects.get(n)
		if ob is not None and str(ob.get(PROP, "")).startswith("ball_") and ob.get(SPEC):
			spec = json.loads(ob[SPEC])
			b["level"], b["radius_mm"] = spec.get("level", "game"), float(spec.get("radius_mm", 12.0))
	return b


def owns(ob):
	return ob is not None and ob.get(PROP) is not None


def bind_at_lid(session, X, x, z, reach=0.002):
	"""For engine.bind: a face point whose ray went through a lid opening (so it met no skin) belongs to the lid
	rim when it is within `reach` of it, seen from the front. Returns that rim vertex, or -1. With the lids laid
	on a 24 mm eyeball the openings are a fraction of a millimetre larger than MakeHuman made them, and the face
	finder's lid points land just inside."""
	head = bpy.data.objects.get(session["head"])
	if head is None or block(session)["model"] != "ball":
		return -1
	best, at = reach, -1
	for r in rims(head).values():
		idx = r["idx"]
		d = np.hypot(X[idx, 0] - x, X[idx, 2] - z)
		k = int(d.argmin())
		if d[k] < best:
			best, at = float(d[k]), int(idx[k])
	return at


def in_bind_render(ob):
	"""Whether an object belongs in the front render that finds the face on the head (engine.bind_prepare): the
	eyeballs and linings do; lashes and the clear shells only blur the lid line for the face finder."""
	return str(ob.get(PROP) or "").startswith(("ball_", "lining_")) or not owns(ob)


def find(session, role):
	"""The object with this role ("ball_L", "lining_R", ...) among the session's followers, or None."""
	for n in session.get("followers") or []:
		ob = bpy.data.objects.get(n)
		if ob is not None and ob.get(PROP) == role:
			return ob
	return None


def eye_objects(session):
	return [bpy.data.objects[n] for n in session.get("followers") or []
	        if n in bpy.data.objects and owns(bpy.data.objects[n])]


def old_eye_mesh(session):
	"""A follower that is an older pair of eyes (one mesh, not made here), or None."""
	for n in session.get("followers") or []:
		ob = bpy.data.objects.get(n)
		if ob is not None and ob.type == "MESH" and "eye" in n.lower() and "brow" not in n.lower() \
				and "lash" not in n.lower() and not owns(ob):
			return ob
	return None


# ---------------------------------------------------------------- the eye shape
def shape(R):
	"""Numbers of the eye of radius R: where the cornea ball sits and how far the apex and the iris plane are
	from the centre, all along the gaze axis."""
	fwd = math.sqrt(R * R - IRIS_R * IRIS_R)               # the limbus circle's distance from the centre
	apex = fwd + CORNEA_R - math.sqrt(CORNEA_R ** 2 - IRIS_R ** 2)
	return {"limbus_fwd": fwd, "apex": apex, "dc": apex - CORNEA_R, "iris_plane": apex - CHAMBER,
	        "limbus_deg": math.degrees(math.asin(IRIS_R / R))}


def gaze(yaw_deg=0.0, pitch_deg=0.0):
	"""Unit gaze direction. yaw is positive towards +X (the character's left), pitch positive upwards."""
	y, p = math.radians(yaw_deg), math.radians(pitch_deg)
	return np.array([math.sin(y) * math.cos(p), -math.cos(y) * math.cos(p), math.sin(p)])


def sdf(P, c, g=None, R=0.012, level="game", grad=False):
	"""Distance from the points P to the surface of the eye centred at c and looking along g: a ball of radius R
	and, at the high level, the cornea bulge. Negative inside. With grad=True also the outward direction."""
	d = P - c
	n = np.linalg.norm(d, axis=1)
	s = n - R
	if level == "high":
		g = np.array([0.0, -1.0, 0.0]) if g is None else np.asarray(g, float)
		d2 = P - (c + shape(R)["dc"] * g)
		n2 = np.linalg.norm(d2, axis=1)
		s2 = n2 - CORNEA_R
		use = s2 < s
		if grad:
			G = np.where(use[:, None], d2 / np.maximum(n2, 1e-12)[:, None], d / np.maximum(n, 1e-12)[:, None])
			return np.where(use, s2, s), G
		return np.where(use, s2, s)
	if grad:
		return s, d / np.maximum(n, 1e-12)[:, None]
	return s


# ---------------------------------------------------------------- the lid rim
def _head_middle(X):
	top = X[:, 2].max()
	return float(np.median(X[X[:, 2] > top - 0.2, 0])), float(top)


def rims(head):
	"""{"L": rim, "R": rim} for a head with two lid openings (an open edge loop round each eye), else {}.
	A rim holds: idx (the loop's vertices in order), t (0 at the inner corner to 1 at the outer one), central,
	corner and upper (masks over idx). Read from the mesh itself, never the modified one, and kept per mesh."""
	me = head.data
	key = (me.name, len(me.vertices), len(me.polygons))
	if _cache.get("rim_key") == key:
		return _cache["rims"]
	X = _E().rest_coords(head)
	cnt = Counter()
	for p in me.polygons:
		vs = p.vertices[:]
		for i in range(len(vs)):
			a, b = vs[i], vs[i - 1]
			cnt[(a, b) if a < b else (b, a)] += 1
	nb = {}
	for (a, b), k in cnt.items():
		if k == 1:
			nb.setdefault(a, []).append(b)
			nb.setdefault(b, []).append(a)
	mid, top = _head_middle(X)
	out, seen = {}, set()
	for v0 in sorted(nb):
		if v0 in seen or len(nb[v0]) != 2:
			continue
		loop, prev, cur = [v0], None, v0
		seen.add(v0)
		while True:
			pair = nb.get(cur) or []
			if len(pair) != 2:
				loop = []
				break
			nxt = pair[0] if pair[0] != prev else pair[1]
			if nxt == v0:
				break
			if nxt in seen:
				loop = []
				break
			loop.append(nxt)
			seen.add(nxt)
			prev, cur = cur, nxt
		if len(loop) < 8:
			continue
		P = X[loop]
		width, height = np.ptp(P[:, 0]), np.ptp(P[:, 2])
		off = float(np.abs(P[:, 0] - mid).mean())
		if not (0.012 <= width <= 0.040 and height < 0.020 and 0.015 <= off <= 0.050 and P[:, 2].mean() > top - 0.16):
			continue
		side = "L" if P[:, 0].mean() > mid else "R"
		if side in out:              # two loops on one side: not a head this code understands
			_cache["rim_key"], _cache["rims"] = key, {}
			return {}
		out[side] = _rim_info(np.array(loop), P, mid)
	if len(out) != 2:
		out = {}
	_cache["rim_key"], _cache["rims"] = key, out
	return out


def _rim_info(idx, P, mid):
	ax = np.abs(P[:, 0] - mid)
	i_in, i_out = int(np.argmin(ax)), int(np.argmax(ax))
	t = (ax - ax[i_in]) / max(ax[i_out] - ax[i_in], 1e-9)
	n = len(idx)
	a, b = sorted((i_in, i_out))
	chain1 = list(range(a, b + 1))
	chain2 = list(range(b, n)) + list(range(0, a + 1))
	up = chain1 if P[chain1, 2].mean() > P[chain2, 2].mean() else chain2
	upper = np.zeros(n, bool)
	upper[up] = True
	upper[[i_in, i_out]] = False
	seg = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)        # each vertex's place along the rim's length, 0 to 1
	arc = np.concatenate([[0.0], np.cumsum(seg)[:-1]]) / seg.sum()
	return {"idx": idx, "t": t, "central": (t > 0.2) & (t < 0.8), "corner": (t < 0.12) | (t > 0.88), "upper": upper,
	        "inner": i_in, "outer": i_out, "mid": mid, "arc": arc, "height": float(np.ptp(P[:, 2]))}


def lid_gap(rimP, r):
	"""How far the middle of the upper lid stands above the middle of the lower one (rimP: the rim's positions)."""
	up = r["upper"] & r["central"]
	lo = ~r["upper"] & (r["t"] > 0.2) & (r["t"] < 0.8)
	return float(rimP[up, 2].mean() - rimP[lo, 2].mean())


def openness(rimP, r):
	"""0 (shut) to 1 (open as fitted): the gap between the lids against what it is at rest after the seat
	(r["open_gap"]). The height of the whole rim does not say this: a shut lid line is curved and still a few
	millimetres high."""
	rest = r.get("open_gap") or lid_gap(rimP, r)
	return float(np.clip(lid_gap(rimP, r) / max(rest, 1e-6), 0.0, 1.0))


# ---------------------------------------------------------------- the seat
def seat_centres(X, rm, R, depth=0.0, start=None):
	"""Where each eye's centre goes for the head shape X (lids neutral). Returns {"L": c, "R": c} and, per
	side, the opening's width and height."""
	out, opening = {}, {}
	for side in SIDES:
		r = rm[side]
		P = X[r["idx"]]
		z0, z1 = P[:, 2].min(), P[:, 2].max()
		opening[side] = (float(np.ptp(P[:, 0])), float(z1 - z0))
		cz = z0 + HEIGHT_SHARE * (z1 - z0)
		C = P[r["central"]]
		# sideways: the middle of the two lid corners, a little towards the nose (where the pupil of an eye looking
		# straight ahead is). A least-squares fit of the ball to the rim puts it 1 to 1.7 mm further towards the nose
		# (the rim holds the ball only weakly sideways), which reads as cross-eyed and was 3.4 mm short of the
		# distance between the irises in the test photos; the corners give that distance within a millimetre.
		x_in, x_out = float(P[r["inner"], 0]), float(P[r["outer"], 0])
		cx = 0.5 * (x_in + x_out) + NASAL * (1.0 if x_in > x_out else -1.0)
		cy = float(P[:, 1].mean() + 0.009)
		for _ in range(12):                    # depth: least squares of the ball against the middle part of the rim
			d = C - np.array([cx, cy, cz])
			n = np.linalg.norm(d, axis=1)
			res = n - R - GAP
			J = -d[:, 1] / n
			step = float(-(J @ res) / max(J @ J, 1e-12))
			cy += step
			if abs(step) < 1e-7:
				break
		if cy < P[:, 1].max():            # the fit put the ball in front of the lids: a rim that is not a lid opening
			cy = float(P[:, 1].mean() + 0.009)
		out[side] = np.array([cx, cy, cz])
	y = 0.5 * (out["L"][1] + out["R"][1]) - depth      # one depth for both; the user's nudge is forwards (-Y)
	# the two eyes are mirror images across x = 0 (the head's middle at home): a mesh whose lid corners are not
	# (the female default head's inner corners differ by 1.1 mm) would otherwise put one eye 0.5 mm off its mirror,
	# and a fit makes that more. The sideways place and the height are the mean of the two sides.
	half = 0.5 * (abs(out["L"][0]) + abs(out["R"][0]))
	z = 0.5 * (out["L"][2] + out["R"][2])
	for side in SIDES:
		out[side][0] = half if out[side][0] >= 0 else -half
		out[side][1] = y
		out[side][2] = z
	return out, opening


def snap_lids(X, rm, centre, R, level):
	"""The displacement that lays the lids on the eyes: rim vertices go to GAP off the surface (a vertex of the
	inner corner is pulled in by CORNER_PULL at most, where the caruncle fills what is left; one of the outer corner
	by OUTER_PULL, so that corner lies on the eye), skin near the rim follows with a falloff, and anything still closer
	than GAP is pushed out. Radial from the eye, so mostly in depth. Returns D (n, 3) and numbers."""
	D = np.zeros_like(X)
	stats = {}
	for side in SIDES:
		r, c = rm[side], centre[side]
		idx = r["idx"]
		near = np.where(np.linalg.norm(X - c, axis=1) < NEAR + SNAP_REACH)[0]
		s, G = sdf(X[idx], c, None, R, level, grad=True)
		want = GAP - s                                          # positive: push out
		blend = np.clip((np.minimum(r["t"], 1 - r["t"]) - 0.12) / 0.08, 0, 1)      # 0 at a corner, 1 from t = 0.2
		cap = np.where(r["t"] > 0.5, OUTER_PULL, CORNER_PULL) + blend * 0.004
		amount = np.where(want < 0, np.maximum(want, -cap), want)
		D[idx] = amount[:, None] * G
		rest = np.setdiff1d(near, idx)
		if len(rest):
			dist = np.linalg.norm(X[rest][:, None, :] - X[idx][None, :, :], axis=2)
			k = dist.argmin(1)
			d = dist[np.arange(len(rest)), k]
			w = np.where(d < SNAP_REACH, (1 - d / SNAP_REACH) ** 2, 0.0)
			_, G2 = sdf(X[rest], c, None, R, level, grad=True)
			D[rest] = (amount[k] * w)[:, None] * G2
		for _ in range(3):                                      # nothing may be left closer than the gap
			s3, G3 = sdf(X[near] + D[near], c, None, R, level, grad=True)
			low = s3 < GAP - 1e-7
			if not low.any():
				break
			D[near[low]] += (GAP - s3[low])[:, None] * G3[low]
		moved = np.linalg.norm(D[near], axis=1)
		stats[side] = {"moved": int((moved > 1e-6).sum()), "max_mm": float(moved.max() * 1000)}
	return D, stats


def read_keys(head):
	"""(rest, {key name: offsets}) of the head, both in the unscaled frame: what each key adds, per unit of its value,
	which is its difference from the shape it is relative to (the rest shape, except for the blink stop). Read as 32-bit
	numbers, which Blender hands over in one piece (64-bit reads go value by value and take thirty times as long)."""
	E = _E()
	me = head.data
	n = len(me.vertices)
	M = E.canon_world(head)
	A = M[:3, :3].T
	buf = np.empty(n * 3, np.float32)
	if not me.shape_keys:
		me.vertices.foreach_get("co", buf)
		return buf.reshape(n, 3).astype(float) @ A + M[:3, 3], {}
	kbs = me.shape_keys.key_blocks
	_points(kbs[0]).foreach_get("co", buf)
	base = buf.reshape(n, 3).astype(float)
	out = {}
	for kb in kbs[1:]:
		_points(kb).foreach_get("co", buf)
		data = buf.reshape(n, 3).astype(float)
		from_ = base
		if kb.relative_key is not None and kb.relative_key != kbs[0]:
			_points(kb.relative_key).foreach_get("co", buf)
			from_ = buf.reshape(n, 3).astype(float)
		out[kb.name] = (data - from_) @ A
	return base @ A + M[:3, 3], out


def _points(kb):
	"""A shape key's points: `points` hands 32-bit numbers over in one piece, a thousand times faster than `data`."""
	return kb.points if hasattr(kb, "points") else kb.data


def _write_named_key(ob, name, world, value=None):
	"""Write unscaled world positions into a shape key of this name (made if missing, relative to the Basis)."""
	E = _E()
	me = ob.data
	if not me.shape_keys:
		ob.shape_key_add(name="Basis", from_mix=False)
	kb = me.shape_keys.key_blocks.get(name)
	if kb is None:
		kb = ob.shape_key_add(name=name, from_mix=False)
		kb.slider_min, kb.slider_max = 0.0, 1.0
	Mi = np.linalg.inv(E.canon_world(ob))
	_points(kb).foreach_set("co", (world @ Mi[:3, :3].T + Mi[:3, 3]).astype(np.float32).ravel())
	if value is not None:
		kb.value = value
	return kb


def _key_gaze(key):
	"""(side, yaw, pitch) of the eyeball turn that one unit of an eyeLook key stands for (none for a lid key)."""
	side = "L" if key.endswith("Left") else "R"
	if not key.startswith("eyeLook"):
		return side, 0.0, 0.0
	d = key[len("eyeLook"):-len("Left" if side == "L" else "Right")]
	a = KEY_ANGLE[d]
	if d == "In":
		return side, -SIGN[side] * a, 0.0
	if d == "Out":
		return side, SIGN[side] * a, 0.0
	return side, 0.0, a if d == "Up" else -a


def fix_look_keys(session, Xs=None, centre=None, rest=None, O=None):
	"""Keep the lids clear of the eye in the eight eyeLook shapes (with the eye turned as each stands for,
	RESEARCH.md 3.4) and in the blink, squint and wide shapes (on a fitted head a squint took three lid points
	0.45 mm into the eye). The ARKit shapes themselves are never changed: other code owns them (they are rebuilt
	from the head's file, fitted to the head by personal_shapes.py, compared with their originals). Each gets a
	small companion shape, "FaceOff_EyeFix_<name>", that holds the correction and takes its value from the shape it
	corrects through a driver. It is made again at every seat, for the shapes as they then are. O ({key:
	offsets}, from read_keys) gets the companion shapes. Returns {key: vertices corrected}."""
	E = _E()
	blk = block(session)
	head = E.head_object(session)
	rm = rims(head)
	if blk["model"] != "ball" or len(rm) != 2 or not head.data.shape_keys:
		return {}
	R, level = blk["radius_mm"] / 1000.0, blk["level"]
	if O is None:
		rest, O = read_keys(head)
	if Xs is None or centre is None:
		Xs, centre = _seated(session, rest, O)
		if centre is None:
			return {}
	if head.get(KEYFIX_PROP) not in (None, "", "{}"):      # a head seated by the first build of this module, which changed
		unfix_look_keys(head)                              # the ARKit shapes themselves: put them back as they were
		rest, O = read_keys(head)
	out = {}
	keys = head.data.shape_keys
	for kb in [k for k in keys.key_blocks if k.name.startswith(FIX_PREFIX) and k.name[len(FIX_PREFIX):] not in O]:
		O.pop(kb.name, None)                               # the shape it corrected is gone
		SK.remove_key(head, kb)               # its driver first: see shape_keys.py
	near_of = {sd: np.where(np.linalg.norm(Xs - centre[sd], axis=1) < NEAR)[0] for sd in SIDES}
	rim_in, rim_of, rim_w = {}, {}, {}
	for sd in SIDES:                       # each near vertex's nearest rim vertex, and how much of its move it shares
		near, ridx = near_of[sd], rm[sd]["idx"]
		where = {int(v): i for i, v in enumerate(near)}
		rim_in[sd] = np.array([where[int(v)] for v in ridx if int(v) in where])
		dist = np.linalg.norm(Xs[near][:, None, :] - Xs[ridx][None, :, :], axis=2)
		rim_of[sd] = dist.argmin(1)
		dmin = dist.min(1)
		rim_w[sd] = np.where(dmin < 0.005, (1 - dmin / 0.005) ** 2, 0.0)
	for key in LOOK_KEYS + LID_KEYS:
		if key not in O:
			continue
		Ok = O[key]
		side, yaw, pitch = _key_gaze(key)
		c, near = centre[side], near_of[side]
		g = gaze(yaw, pitch)
		P0 = Xs[near] + Ok[near]
		P = P0.copy()
		if key in LOOK_KEYS and len(rim_in[side]) == len(rm[side]["idx"]):
			# where the turned eye leaves a central rim point standing off (the cornea bulge has moved from under it),
			# the lid comes in again, and the skin beside it follows
			sr = sdf(P[rim_in[side]], c, g, R, level)
			pull = np.where(rm[side]["central"] & (sr > LOOK_WIDE), sr - LOOK_REST, 0.0)
			amount = pull[rim_of[side]] * rim_w[side]
			moved = amount > 1e-6
			if moved.any():
				_, G = sdf(P, c, g, R, level, grad=True)
				P[moved] -= amount[moved, None] * G[moved]
		for _ in range(3):
			sv, G = sdf(P, c, g, R, level, grad=True)
			low = sv < FIX_GAP - 1e-7
			if not low.any():
				break
			P[low] += (FIX_GAP - sv[low])[:, None] * G[low]
		full = np.zeros_like(rest)
		full[near] = P - P0
		name = FIX_PREFIX + key
		changed = int((np.abs(P - P0).max(1) > 1e-7).sum())
		if changed or keys.key_blocks.get(name) is not None:
			kb = _write_named_key(head, name, rest + full)
			_ensure_drive(kb, keys, {"v": key}, "v")
			O[name] = full
		out[key] = changed
	return out


def unfix_look_keys(head):
	"""Put the eight eyeLook shapes back as they were before fix_look_keys (the default head files keep them so,
	and each head is fixed for its own shape when it is first seated)."""
	try:
		store = json.loads(head.get(KEYFIX_PROP) or "{}")
	except ValueError:
		store = {}
	if store:
		rest, O = read_keys(head)
		for key, had in store.items():
			if key in O:
				for v, o in had.items():
					O[key][int(v)] = o
				_write_named_key(head, key, rest + O[key])
	head[KEYFIX_PROP] = "{}"
	return len(store)


def keys_rewritten(head, session=None):
	"""Someone wrote the head's ARKit shapes again (blendshapes.create / update, personal_shapes.finish / restore):
	the corrections that keep the lids clear of the eyes, and the shape keys of the eye parts, belong to the
	shapes as they were. Seat again, which makes them for the shapes as they are. Never raises."""
	try:
		s = session if session is not None else _E().load()
		if s and s.get("head") == head.name and block(s)["model"] == "ball" and block(s).get("seat"):
			after_apply(s)
		elif s and s.get("head") == head.name and block(s)["model"] != "ball" and len(rims(head)) != 2:
			tuck_old_eyes(s)               # an older pair of eyes: tucked under the skin again for the shapes as they now are
	except Exception as e:                # noqa: BLE001 - the shapes were written; a broken session is the panel's business
		log("eyes not seated again after the shapes changed:", e)


def forget_key_fix(head):
	"""The eyeLook shapes were written again from their source (blendshapes.create / update): what was kept of
	the older offsets no longer applies."""
	if head is not None and KEYFIX_PROP in head:
		head[KEYFIX_PROP] = "{}"


def _blink_stop(head, rest, O, meet):
	"""MakeHuman's eyeBlink shapes overshoot: the lids meet at a value of about 0.6 and at 1 the upper lid hangs
	far below the lower one, which reads as a melted eye when a blink slider or a capture goes to 1. A companion
	shape per eye takes the overshoot off again (value: how far the blink is past the meeting point), so the eye
	stays shut from there to 1. The ARKit shape itself is not changed. O gets the new shapes too.
	The companion is relative to the blink shape it holds back, not to the Basis: at a blink of 1 the two together
	give the stored shut eye, so a script that writes the blink shape anew does not get the two added twice."""
	keys = head.data.shape_keys
	for side in SIDES:
		blink = "eyeBlink" + SIDE_NAME[side]
		name = BLINK_STOP + SIDE_NAME[side]
		m = round(float(meet.get(side, 1.0)), 3)
		if blink not in O:
			O.pop(name, None)
			if keys.key_blocks.get(name) is not None:
				SK.remove_key(head, keys.key_blocks[name])
			continue
		# lids that meet late need no stop: the shape stays, empty, so a head always has the same shapes in the same order
		late = m >= STOP_FROM
		full = -(0.0 if late else 1.0 - m) * (O[blink] + O.get(FIX_PREFIX + blink, 0.0))
		kb = _write_named_key(head, name, rest + O[blink] + full)
		kb.relative_key = keys.key_blocks[blink]
		_ensure_drive(kb, keys, {"v": blink}, "0*v" if late else f"max(v-{m},0)/{round(1.0 - m, 3)}")
		O[name] = full


def _lid_over(head, rest, O, Xs, centre, rm, meet):
	"""The shape of the shut lids. The blink shapes and their correction bring both lids to the same distance off
	the eye, and where they meet the lower one's skin then stood in front of the upper lid's edge and hid the roots
	of its lashes (a pale jagged band along the shut line), so the upper lid passes in front. MakeHuman's shut upper
	lid also stood up to 3 mm off the eye, a lump that from the side stuck out like a beak: above its edge it is laid
	closer round the eye (which leaves a fold under the brow, as a shut eye has). A companion shape per eye, more the
	further the eye is shut. O gets the new shapes too."""
	keys = head.data.shape_keys
	for side in SIDES:
		blink = "eyeBlink" + SIDE_NAME[side]
		name = BLINK_OVER + SIDE_NAME[side]
		if blink not in O:
			continue
		r, c = rm[side], centre[side]
		R = float(np.median(np.linalg.norm(Xs[r["idx"]] - c, axis=1))) - GAP
		m = round(float(min(meet.get(side, 1.0), 1.0)), 3)
		near = np.where(np.linalg.norm(Xs - c, axis=1) < NEAR)[0]
		dist = np.linalg.norm(Xs[near][:, None, :] - Xs[r["idx"]][None, :, :], axis=2)
		k = dist.argmin(1)
		d = dist[np.arange(len(near)), k]
		bow = np.clip(np.sin(np.pi * np.clip(r["t"], 0, 1)) * 2.0, 0.0, 1.0)      # 0 at the corners
		upper = r["upper"][k]
		Ob = O[blink] + O.get(FIX_PREFIX + blink, 0.0)
		F = O.get(BLINK_FIX + SIDE_NAME[side], np.zeros_like(rest))
		shut = Xs[near] + m * Ob[near] + 4 * m * (1 - m) * F[near]
		# the upper lid's own skin is what the blink carries (as far as its rim vertex goes: 1, near the brow: 0)
		carry = np.linalg.norm(Ob[near], axis=1) / np.maximum(np.linalg.norm(Ob[r["idx"]], axis=1)[k], 1e-4)
		# the two edges meet along the whole lid: the blink alone brought the middle of the upper one to the lower
		# one, took its outer part well past it and left a zigzag as it was, so the shut line bent like a beak. Each
		# point of the upper edge goes to the lower edge's height there, round the eye
		rimS = Xs[r["idx"]] + m * Ob[r["idx"]] + 4 * m * (1 - m) * F[r["idx"]]
		lo = rimS[~r["upper"]]
		lo = lo[np.argsort(lo[:, 0])]
		lift = np.clip(np.interp(rimS[:, 0], lo[:, 0], lo[:, 2]) - SHUT_PASS - rimS[:, 2], -0.003, 0.003)
		lift *= r["upper"] * np.clip((np.minimum(r["t"], 1 - r["t"]) - 0.03) / 0.12, 0.0, 1.0)
		moved = shut.copy()
		moved[:, 2] += np.where(upper, lift[k] * np.clip(1.0 - d / SHUT_REACH, 0.0, 1.0) ** 2, 0.0) * np.clip(2 * carry, 0.0, 1.0)
		to = moved - c
		moved = c + to * (np.linalg.norm(shut - c, axis=1) / np.maximum(np.linalg.norm(to, axis=1), 1e-9))[:, None]
		u = moved - c
		off = np.linalg.norm(u, axis=1)
		u /= np.maximum(off, 1e-9)[:, None]
		off -= R
		over = OVER * np.where(upper & (d < OVER_REACH), 1 - (d / OVER_REACH) ** 2, 0.0) * bow[k]
		# (not right at the edge, which must go on standing in front of the lower lid)
		lay = np.where(upper, np.clip(1.4 * carry - 0.1, 0.0, 1.0), 0.0) * bow[k]
		lay *= np.clip((d - HUG_FROM) / HUG_FROM, 0.0, 1.0)
		up = over - lay * (1.0 - HUG_KEEP) * np.clip(off + over - HUG, 0.0, None)
		# never into the eye half-way shut, where this shape is a quarter on
		half = np.linalg.norm(Xs[near] + 0.5 * m * Ob[near] + m * (2 - m) * F[near] - c, axis=1) - R
		up = np.maximum(up, np.minimum(-4.0 * (half - FIX_GAP), 0.0))
		full = np.zeros_like(rest)
		full[near] = moved - shut + up[:, None] * u
		kb = _write_named_key(head, name, rest + full)
		at = f"min(b,{m})"
		_ensure_drive(kb, keys, {"b": blink}, f"{at}*{at}/{round(m * m, 4)}")
		O[name] = full


def stop_at(O, side):
	"""The blink value at which this eye's lids are held (1 without a stop shape), from the shapes themselves."""
	blink = "eyeBlink" + SIDE_NAME[side]
	stop = O.get(BLINK_STOP + SIDE_NAME[side])
	if stop is None or blink not in O:
		return 1.0
	Ob = O[blink] + O.get(FIX_PREFIX + blink, 0.0)
	den = float((Ob * Ob).sum())
	return float(np.clip(1.0 + (stop * Ob).sum() / den, 0.0, 1.0)) if den > 0 else 1.0


def _blink_fix(head, rest, O, Xs, centre, R, level, meet):
	"""A small shape per eye, driven by 4 b (1 - b) of that eye's blink (so it is 0 open and closed and 1
	half-way): it moves the lid vertices that a straight-line blink would take through the eye back outside.
	(A shape key moves along a straight line; a lid goes round a ball.) O gets the new shapes too."""
	out = {}
	keys = head.data.shape_keys
	for side in SIDES:
		blink = "eyeBlink" + SIDE_NAME[side]
		name = BLINK_FIX + SIDE_NAME[side]
		if blink not in O:
			continue
		Ob = O[blink] + O.get(FIX_PREFIX + blink, 0.0)       # the blink with its own correction at 1
		c = centre[side]
		near = np.where(np.linalg.norm(Xs - c, axis=1) < NEAR)[0]
		F = np.zeros((len(near), 3))
		m = meet.get(side, 1.0) if meet.get(side, 1.0) < STOP_FROM else 1.0
		for b in (0.5, 0.25, 0.75, 0.4, 0.6, 0.5):
			b = min(b, m)                                  # past the meeting point the lids are held (_blink_stop)
			w = 4 * b * (1 - b)
			if w <= 0:
				continue
			for _ in range(2):
				sv, G = sdf(Xs[near] + b * Ob[near] + w * F, c, None, R, level, grad=True)
				low = sv < FIX_GAP
				if not low.any():
					break
				F[low] += ((FIX_GAP - sv[low]) / w)[:, None] * G[low]
		full = np.zeros_like(rest)
		full[near] = F
		kb = _write_named_key(head, name, rest + full)
		at = f"min(b,{round(float(m), 3)})"
		_ensure_drive(kb, keys, {"b": blink}, f"4*{at}*(1-{at})")
		O[name] = full
		moved = np.linalg.norm(F, axis=1)
		out[side] = {"moved": int((moved > 1e-6).sum()), "max_mm": float(moved.max() * 1000)}
	return out


def _ensure_drive(kb, keys, variables, expression):
	"""_drive, unless the shape key already has this very driver."""
	path = f'key_blocks["{kb.name}"].value'
	ad = kb.id_data.animation_data
	for fc in (ad.drivers if ad is not None else ()):
		if fc.data_path == path and fc.driver.expression == expression and fc.driver.is_valid \
				and len(fc.driver.variables) == len(variables):
			return fc
	return _drive(kb, keys, variables, expression)


def base_key(name):
	"""The ARKit shape a companion shape corrects ("FaceOff_EyeFix_eyeLookDownLeft" -> "eyeLookDownLeft"); any other
	name comes back as it is."""
	return name[len(FIX_PREFIX):] if name.startswith(FIX_PREFIX) else name


def with_fixes(keys, O):
	"""{key: value} with the driven companion shapes added as their drivers set them."""
	out = dict(keys)
	for sd in SIDES:
		b = out.get("eyeBlink" + SIDE_NAME[sd], 0.0)
		if b:
			m = stop_at(O, sd)
			c = min(b, m)
			out[BLINK_FIX + SIDE_NAME[sd]] = 4 * c * (1 - c)
			out[BLINK_OVER + SIDE_NAME[sd]] = (c / m) ** 2
			if BLINK_STOP + SIDE_NAME[sd] in O:
				out[BLINK_STOP + SIDE_NAME[sd]] = max(b - m, 0.0) / max(1.0 - m, 1e-6)
	for k, v in keys.items():
		if FIX_PREFIX + k in O:
			out[FIX_PREFIX + k] = v
	return out


def _drive(kb, keys, variables, expression):
	"""Drive a shape key's value from other shape key values of `keys` with a simple expression (the kind
	Blender evaluates by itself, so it works with "Auto Run Python Scripts" off)."""
	path = f'key_blocks["{kb.name}"].value'
	owner = kb.id_data
	ad = owner.animation_data
	if ad is not None:
		for fc in list(ad.drivers):
			if fc.data_path == path:
				ad.drivers.remove(fc)
	fc = owner.driver_add(path)
	drv = fc.driver
	drv.type = "SCRIPTED"
	for var_name, src in variables.items():
		v = drv.variables.new()
		v.name = var_name
		v.type = "SINGLE_PROP"
		v.targets[0].id_type = "KEY"
		v.targets[0].id = keys
		v.targets[0].data_path = f'key_blocks["{src}"].value'
	drv.expression = expression
	return fc


def _seated(session, rest=None, O=None):
	"""(head coordinates with the fit and the lid snap, {"L": centre, "R": centre}) from what is stored."""
	E = _E()
	blk = block(session)
	head = E.head_object(session)
	seat = blk.get("seat")
	if not seat:
		return None, None
	if O is None:
		rest, O = read_keys(head)
	X = rest + O[E.KEY] if E.KEY in O else rest.copy()
	if SEAT_KEY in O:
		X = X + O[SEAT_KEY]
	return X, {sd: np.array(seat[sd]["centre"]) for sd in SIDES}


def centres(session):
	"""{"L": {"centre": [x, y, z], "forward": [0, -1, 0]}, "R": ...} in the unscaled frame, or None before the
	first seat. This is the "eye_centre" rule a face rig (P8-01, P8-02) builds its eye bones on."""
	seat = block(session).get("seat")
	if not seat:
		return None
	return {s: {"centre": list(seat[s]["centre"]), "forward": [0.0, -1.0, 0.0]} for s in SIDES}


# ---------------------------------------------------------------- meshes
def ball_geometry(R=0.012, level="game"):
	"""Vertices, faces, per-vertex normals and per-face material slots of an eyeball: origin at the centre, -Y
	forward, +Z up. Game: a plain closed ball, 10 segments, 140 triangles, every vertex exactly R from the origin.
	High: 24 segments, the white from the limbus back, a flat iris disc on the iris plane (slot 0), and the
	cornea shell over them (slot 1), about 750 triangles."""
	sh = shape(R)
	lim = sh["limbus_deg"]

	def ring(theta_deg, seg, radius=R, centre_fwd=0.0, phase=0.0):
		th = math.radians(theta_deg)
		out = []
		for j in range(seg):
			ph = 2 * math.pi * (j + phase) / seg
			out.append((radius * math.sin(th) * math.cos(ph), -(centre_fwd + radius * math.cos(th)),
			            radius * math.sin(th) * math.sin(ph)))
		return out

	V, F, N, S = [], [], [], []

	def add(points, normals):
		i0 = len(V)
		V.extend(points)
		N.extend(normals)
		return list(range(i0, i0 + len(points)))

	def unit(p, c=(0.0, 0.0, 0.0)):
		d = np.array(p) - np.array(c)
		return tuple(d / max(np.linalg.norm(d), 1e-12))

	def band(a, b, slot):
		n = len(a)
		for j in range(n):
			F.append((a[j], a[(j + 1) % n], b[(j + 1) % n], b[j]))
			S.append(slot)

	def fan(pole, a, slot):
		n = len(a)
		for j in range(n):
			F.append((pole, a[(j + 1) % n], a[j]))
			S.append(slot)

	if level == "game":
		seg = 10
		thetas = [15.0, lim, 45.0, 65.0, 90.0, 120.0, 150.0]
		front = add([(0.0, -R, 0.0)], [(0.0, -1.0, 0.0)])[0]
		rings = []
		for t in thetas:
			pts = ring(t, seg)
			rings.append(add(pts, [unit(p) for p in pts]))
		back = add([(0.0, R, 0.0)], [(0.0, 1.0, 0.0)])[0]
		fan(front, rings[0], 0)
		for a, b in zip(rings[:-1], rings[1:]):
			band(a, b, 0)
		fan(back, rings[-1][::-1], 0)
	else:
		seg = 24
		# the white, from the limbus back
		thetas = [lim, 40.0, 52.0, 66.0, 80.0, 95.0, 112.0, 130.0, 150.0]
		rings = []
		for t in thetas:
			pts = ring(t, seg)
			rings.append(add(pts, [unit(p) for p in pts]))
		back = add([(0.0, R, 0.0)], [(0.0, 1.0, 0.0)])[0]
		for a, b in zip(rings[:-1], rings[1:]):
			band(a, b, 0)
		fan(back, rings[-1][::-1], 0)
		# the iris: a disc on the iris plane, its middle 0.3 mm deeper, joined to the limbus ring
		plane = sh["iris_plane"]
		prev = rings[0]
		for k in (0.82, 0.55, 0.28):
			pts = [(IRIS_R * k * math.cos(2 * math.pi * j / seg), -(plane - 0.0003 * (1 - k)),
			        IRIS_R * k * math.sin(2 * math.pi * j / seg)) for j in range(seg)]
			cur = add(pts, [(0.0, -1.0, 0.0)] * seg)
			band(cur, prev, 0)
			prev = cur
		mid = add([(0.0, -(plane - 0.0003), 0.0)], [(0.0, -1.0, 0.0)])[0]
		fan(mid, prev, 0)
		# the cornea shell: the cap of the cornea ball, and one ring lying on the white just outside the limbus
		dc = sh["dc"]
		cap_deg = math.degrees(math.asin(IRIS_R / CORNEA_R))
		cc = (0.0, -dc, 0.0)
		apex = add([(0.0, -sh["apex"], 0.0)], [(0.0, -1.0, 0.0)])[0]
		prev = None
		for k in (0.3, 0.55, 0.78, 1.0):
			pts = ring(cap_deg * k, seg, CORNEA_R, dc)
			cur = add(pts, [unit(p, cc) for p in pts])
			if prev is None:
				fan(apex, cur, 1)
			else:
				band(prev, cur, 1)
			prev = cur
		pts = ring(lim + 3.8, seg, R + 0.00002)
		cur = add(pts, [unit(p) for p in pts])
		band(prev, cur, 1)
	V = np.array(V)
	# every face must look outwards (the iris disc and the cornea look forwards)
	faces = []
	for f, slot in zip(F, S):
		p = V[list(f)]
		n = np.cross(p[1] - p[0], p[2] - p[0])
		ref = p.mean(0)
		if level == "high" and (slot == 1 or abs(p[:, 1].max() - p[:, 1].min()) < 0.0004 and p[:, 1].mean() < 0):
			ref = np.array([0.0, -1.0, 0.0])
		faces.append(tuple(f) if np.dot(n, ref) >= 0 else tuple(f[::-1]))
	return V, faces, np.array(N), S


def triangles(ob):
	"""How many triangles an object's mesh has."""
	return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def _fill_ball(me, R, level):
	V, faces, N, slots = ball_geometry(R, level)
	me.clear_geometry()
	me.from_pydata(V.tolist(), [], faces)
	uv = me.uv_layers.new(name="UVMap") if not me.uv_layers else me.uv_layers[0]
	lv = np.empty(len(me.loops), np.int32)
	me.loops.foreach_get("vertex_index", lv)
	co = np.stack([0.5 + V[lv, 0] / (2 * R), 0.5 + V[lv, 2] / (2 * R)], 1)
	uv.data.foreach_set("uv", co.ravel())
	me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
	me.polygons.foreach_set("material_index", slots)
	me.update()
	try:
		me.normals_split_custom_set_from_vertices(N.tolist())       # exact ball normals: ten segments still shade round
	except (RuntimeError, AttributeError) as e:
		log("custom normals not set:", e)


def build_eyeball(name, R=0.012, level="game"):
	"""A new eyeball object (not linked to any collection): origin at its rotation centre, -Y forward, +Z up."""
	me = bpy.data.meshes.new(name)
	_fill_ball(me, R, level)
	ob = bpy.data.objects.new(name, me)
	ob.rotation_mode = "XYZ"
	ob[SPEC] = json.dumps({"radius_mm": round(R * 1000, 4), "level": level})
	return ob


def _materials(session, ob, role):
	"""Give an eye object its material(s). eye_materials.py (P9-02) makes them; without it a plain stand-in."""
	try:
		from . import eye_materials as EM
	except ImportError:
		EM = None
	if EM is not None:
		EM.assign(session, ob, role)
		return
	mat = bpy.data.materials.get("FaceOff_Eye_plain") or _plain_material()
	ob.data.materials.clear()
	ob.data.materials.append(mat)
	if role.startswith("ball") and block(session)["level"] == "high":
		ob.data.materials.append(mat)


def _plain_material():
	mat = bpy.data.materials.new("FaceOff_Eye_plain")
	mat.use_nodes = True
	bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
	bsdf.inputs["Base Color"].default_value = (0.6, 0.58, 0.55, 1)
	bsdf.inputs["Roughness"].default_value = 0.2
	return mat


def _adopt(session, ob, role, head):
	"""Make a new object one of the head's eye objects: role, follower, collection, the head's tags and scale."""
	ob[PROP] = role
	for k in ("faceoff_default_head", "faceoff_head_id"):
		if head.get(k) is not None:
			ob[k] = head[k]
	if head.get("faceoff_head_id") is not None:
		ob["faceoff_role"] = "follower"
	coll = head.users_collection[0] if head.users_collection else bpy.context.scene.collection
	if ob.name not in coll.objects:
		coll.objects.link(ob)
	if ob.name not in session["followers"]:
		session["followers"].append(ob.name)
	on = bool((session.get("parts") or {}).get("eyes", True))
	ob.hide_viewport = ob.hide_render = not on


def remove_object(session, ob):
	if ob is None:
		return
	name, data = ob.name, ob.data
	if name in session["followers"]:
		session["followers"].remove(name)
	bpy.data.objects.remove(ob, do_unlink=True)
	if isinstance(data, bpy.types.Mesh) and data.users == 0:
		bpy.data.meshes.remove(data)


def _scale_of(head):
	k = head.get("faceoff_scale") or 1.0
	pivot = np.array(head.get("faceoff_pivot") or (0.0, 0.0, 0.0), float)
	return float(k), pivot


def _offset_of(ob, head):
	"""How far the head stands from where it was made (a head beside another, engine.home_offset): its eye
	objects stand as far, and say so, so that the solver's frame is theirs as well."""
	off = _E().home_offset(head)
	if off.any():
		ob["faceoff_offset"] = [float(c) for c in off]
	elif "faceoff_offset" in ob:
		del ob["faceoff_offset"]
	return off


def _match_scale(ob, head):
	"""A generated mesh object sits where the head's frame is: its mesh is in the unscaled frame."""
	from mathutils import Matrix
	from . import head_model as HM
	k, pivot = _scale_of(head)
	off = _offset_of(ob, head)
	if abs(k - 1.0) > 1e-12:
		ob["faceoff_scale"], ob["faceoff_pivot"] = k, pivot.tolist()
		M = HM.scale_matrix(k, pivot)
		M[:3, 3] += off
		ob.matrix_world = Matrix(M.tolist())
	else:
		for p in ("faceoff_scale", "faceoff_pivot"):
			if p in ob:
				del ob[p]
		ob.matrix_world = Matrix.Translation(off.tolist()) if off.any() else Matrix.Identity(4)


def _place_ball(ob, c, head):
	"""Put an eyeball's origin at centre c (unscaled frame). Its rotation is left alone: that is the look."""
	k, pivot = _scale_of(head)
	ob.location = (pivot + k * (np.asarray(c) - pivot) + _offset_of(ob, head)).tolist()
	ob.scale = (k, k, k)
	if abs(k - 1.0) > 1e-12:
		ob["faceoff_scale"], ob["faceoff_pivot"] = k, pivot.tolist()
	else:
		for p in ("faceoff_scale", "faceoff_pivot"):
			if p in ob:
				del ob[p]


def set_mesh(ob, P, faces=None, keys=None, head=None, colours=None, uvs=None):
	"""Write a generated mesh: positions P (unscaled frame), its faces (kept when None and the vertex count is
	the same), one shape key per entry of keys ({head key name: positions at that key's value 1}) with a driver
	that copies the head key's value, and optionally a colour per vertex and a UV per vertex."""
	E = _E()
	me = ob.data
	Mi = np.linalg.inv(E.canon_world(ob))

	def local(Q):
		return (np.asarray(Q) @ Mi[:3, :3].T + Mi[:3, 3]).astype(np.float32)

	rebuild = faces is not None and (len(me.vertices) != len(P) or len(me.polygons) != len(faces)
	                                 or [tuple(p.vertices) for p in me.polygons] != [tuple(f) for f in faces])
	if rebuild:
		SK.clear_keys(ob)
		me.clear_geometry()
		me.from_pydata(local(P).tolist(), [], [tuple(f) for f in faces])
		me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
	elif me.shape_keys:
		me.vertices.foreach_set("co", local(P).ravel())
	else:
		me.vertices.foreach_set("co", local(P).ravel())
	keys = keys or {}
	if keys or me.shape_keys:
		if not me.shape_keys:
			ob.shape_key_add(name="Basis", from_mix=False)
		kbs = me.shape_keys.key_blocks
		_points(kbs[0]).foreach_set("co", local(P).ravel())
		for kb in [k for k in kbs[1:] if k.name not in keys]:
			SK.remove_key(ob, kb)              # each copies a head key through a driver: see shape_keys.py
		head_keys = head.data.shape_keys if head is not None else None
		for name, Q in keys.items():
			kb = kbs.get(name)
			new = kb is None
			if new:
				kb = ob.shape_key_add(name=name, from_mix=False)
				kb.slider_min, kb.slider_max = 0.0, 1.0
			_points(kb).foreach_set("co", local(Q).ravel())
			if new and head_keys is not None and name in head_keys.key_blocks:
				_drive(kb, head_keys, {"v": name}, "v")
	if colours is not None:
		ca = me.color_attributes.get("Col") or me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
		ca.data.foreach_set("color", np.asarray(colours, float).ravel())
	if uvs is not None:
		uv = me.uv_layers[0] if me.uv_layers else me.uv_layers.new(name="UVMap")
		lv = np.empty(len(me.loops), np.int32)
		me.loops.foreach_get("vertex_index", lv)
		uv.data.foreach_set("uv", np.asarray(uvs, float)[lv].ravel())
	me.update()


def rim_keys(head, rm, O, least=0.00001):
	"""{key name: offsets (n, 3)} for every shape key of the head that moves a lid rim vertex by more than
	`least`: the keys a part glued to the lids has to follow. The fitted shape and the lid snap are not in it."""
	E = _E()
	idx = np.concatenate([rm[sd]["idx"] for sd in SIDES])
	return {name: Ok for name, Ok in O.items()
	        if name not in (E.KEY, SEAT_KEY, E.OLD_KEY) and np.abs(Ok[idx]).max() > least}


def part_keys(build, K, P, meet, carry=True):
	"""{key name: positions} of a part glued to the lids, P at rest. build(O) makes the part again for the rim moved
	by the head offsets O; K is rim_keys(); meet {"L": b, "R": b} the blink values at which the lids meet.

	A part is not a linear function of the lids' place, and a shut lid wants its own shape (lashes hanging down,
	no shadow shell). So the blink shape of a part is made from the part as it is where the lids meet, carried on to
	1, and its stop shape takes the carried-on share off again: at the meeting point, and from there to 1, the part
	is exactly the one made for the shut lid.

	carry=False (the eye shadow, which a shut lid covers): the blink shape is the shut part itself, so the part is
	never past the lid even when only the blink shape is set, and there is no stop to take off."""
	keys = {name: build(O) for name, O in K.items() if not name.startswith(BLINK_STOP)}
	for sd in SIDES:
		blink, stop, m = "eyeBlink" + SIDE_NAME[sd], BLINK_STOP + SIDE_NAME[sd], float(meet.get(sd, 1.0))
		if blink not in K or stop not in K or not 0.0 < m < STOP_FROM:
			continue
		m = round(m, 3)
		fix = keys.get(FIX_PREFIX + blink, P)
		shut = build(m * (K[blink] + K.get(FIX_PREFIX + blink, 0.0)))
		if carry:
			full = (shut - P) / m
			keys[blink] = P + full - (fix - P)
			keys[stop] = P - (1.0 - m) * full
		else:                                  # the blink shape is the shut part; its companions add nothing
			keys[blink], keys[stop] = shut, P.copy()
			if FIX_PREFIX + blink in keys:
				keys[FIX_PREFIX + blink] = P.copy()
		# half-way shut the part is not the average of open and shut either (it would sink through the eye with the
		# chord, and show as a pale strip under the upper lid): its half-blink shape is made to give the true part there
		half, over = BLINK_FIX + SIDE_NAME[sd], BLINK_OVER + SIDE_NAME[sd]
		if half in K:
			b, w = 0.5 * m, m * (2.0 - m)                  # the half fix's value at this blink: 4 b (1 - b)
			O = b * (K[blink] + K.get(FIX_PREFIX + blink, 0.0)) + w * K[half] + 0.25 * K.get(over, 0.0)
			others = 0.25 * (keys.get(over, P) - P)
			for name in (blink, FIX_PREFIX + blink):
				if name in keys:
					others = others + b * (keys[name] - P)
			keys[half] = P + (build(O) - P - others) / w
	return keys


LINING_COLOUR = (0.16, 0.075, 0.062, 1.0)        # the shadowed inside of a lid: dark, a little red
CARUNCLE_COLOUR = (0.24, 0.10, 0.085, 1.0)


def lining_geometry(Xs, r, c, R, level, K, meet=None):
	"""The socket lining of one eye: ring 0 on the rim, ring 1 dropped onto the ball, ring 2 (high) further under
	the lids. Returns positions, faces, {key: positions}, colours."""
	idx = r["idx"]
	n = len(idx)

	def build(P0):
		d = P0 - c
		u = d / np.linalg.norm(d, axis=1)[:, None]
		P1 = c + u * (R + 0.00005)
		rings = [P0, P1]
		if level == "high":
			mid = P0.mean(0)
			away = P1 - mid
			away -= (away * u).sum(1)[:, None] * u                   # along the ball, away from the opening
			away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
			q = P1 + away * 0.004 - c
			rings.append(c + q / np.linalg.norm(q, axis=1)[:, None] * (R + 0.00005))
		return rings
	rings = build(Xs[idx])
	P = np.concatenate(rings)
	faces = []
	for b in range(len(rings) - 1):
		for j in range(n):
			a0, a1 = b * n + j, b * n + (j + 1) % n
			faces.append((a0, a1, a1 + n, a0 + n))
	fwd = np.array([0.0, -1.0, 0.0])
	p = P[list(faces[0])]
	if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), fwd) < 0:
		faces = [f[::-1] for f in faces]
	# every ring again with the rim where a shape puts it: with the rim ring alone moved, a raised lid (looking up)
	# dragged a dark band of lining down across the eye
	moving = {name: O for name, O in K.items() if np.abs(O[idx]).max() > 0.00001}
	keys = part_keys(lambda O: np.concatenate(build(Xs[idx] + O[idx])), moving, P, meet or {})
	col = np.tile(np.array(LINING_COLOUR), (len(P), 1))
	col[n:] *= np.array([0.7, 0.7, 0.7, 1.0])
	if len(rings) > 2:
		col[2 * n:] *= np.array([0.6, 0.6, 0.6, 1.0])
	pink = np.clip((0.2 - r["t"]) / 0.14, 0, 1)                    # the caruncle's flesh colour in the inner corner, not a dark hole
	for b in range(len(rings)):
		col[b * n:(b + 1) * n] = col[b * n:(b + 1) * n] * (1 - pink[:, None]) + np.array(CARUNCLE_COLOUR) * pink[:, None]
	return P, faces, keys, col


# ---------------------------------------------------------------- the whole seat
def _ensure_ball(session, side, head, R, level):
	role = "ball_" + side
	ob = find(session, role)
	spec = {"radius_mm": round(R * 1000, 4), "level": level}
	if ob is None:
		ob = build_eyeball("FaceOff_Eye_" + side, R, level)
		_adopt(session, ob, role, head)
		_materials(session, ob, role)
	elif json.loads(ob.get(SPEC) or "{}") != spec:
		_fill_ball(ob.data, R, level)
		ob[SPEC] = json.dumps(spec)
		_materials(session, ob, role)
	return ob


def _ensure_mesh(session, role, name, head):
	ob = find(session, role)
	if ob is None:
		ob = bpy.data.objects.new(name, bpy.data.meshes.new(name))
		_adopt(session, ob, role, head)
		ob.visible_shadow = False
	_match_scale(ob, head)
	return ob


def after_apply(session, X=None):
	"""_seat, with the face skeleton (Phase 8) put in step round it."""
	from . import rig
	rig.before_apply(session)
	seat = _seat(session, X)
	rig.after_apply(session)
	return seat


def _seat(session, X=None):
	"""Seat the eyes on the head as it is now. engine.apply calls this after writing the fitted shape; X is the
	head's fitted coordinates (unscaled frame, no expression). Returns the seat report, or None for a head
	without Face-Off eyeballs."""
	E = _E()
	blk = block(session)
	head = E.head_object(session)
	if blk["model"] != "ball":
		if _convert_by_itself(session, head):
			return convert_old_eyes(session)
		if len(rims(head)) != 2:           # the head keeps its older eyes: they at least stay under its skin
			try:
				tuck_old_eyes(session)
			except Exception as e:         # noqa: BLE001 - the fit itself is done; an odd eye mesh must not undo it
				log("older eyes not tucked under the skin:", e)
		return None
	rm = rims(head)
	if len(rm) != 2:
		blk["seat"] = None
		return None
	if X is None:
		X = E.current_coords(session)
	R = float(np.clip(blk["radius_mm"], *RADIUS_MM)) / 1000.0
	level = blk["level"] if blk["level"] in ("game", "high") else "game"
	rest, O = read_keys(head)
	centre, opening = seat_centres(X, rm, R, float(np.clip(blk["depth_mm"], *DEPTH_MM)) / 1000.0, None)
	D, snap = snap_lids(X, rm, centre, R, level)
	_write_named_key(head, SEAT_KEY, rest + D, 1.0)
	Xs = X + D
	seat = {s: {"centre": [round(float(v), 7) for v in centre[s]]} for s in SIDES}
	blk["seat"] = seat
	fix_look_keys(session, Xs, centre, rest, O)
	for side in SIDES:
		rm[side]["open_gap"] = lid_gap(Xs[rm[side]["idx"]], rm[side])
	meet = blink_meet(session, rest, O, Xs)
	_blink_stop(head, rest, O, meet)
	_blink_fix(head, rest, O, Xs, centre, R, level, meet)
	_lid_over(head, rest, O, Xs, centre, rm, meet)
	for side in SIDES:
		_place_ball(_ensure_ball(session, side, head, R, level), centre[side], head)
	K = rim_keys(head, rm, O)
	for side in SIDES:
		role = "lining_" + side
		if blk["details"].get("lining", True):
			ob = _ensure_mesh(session, role, "FaceOff_EyeLining_" + side, head)
			P, faces, keys, col = lining_geometry(Xs, rm[side], centre[side], R, level, K, meet)
			set_mesh(ob, P, faces, keys, head, col)
			if not ob.data.materials:
				_materials(session, ob, role)
		else:
			remove_object(session, find(session, role))
	ctx = {"X": X, "Xs": Xs, "rest": rest, "rims": rm, "centre": centre, "R": R, "level": level, "keys": K, "head": head,
	       "meet": meet}
	for mod in ("eye_details", "eye_look"):
		try:
			m = __import__(__package__ + "." + mod, fromlist=["after_seat"])
		except ImportError:
			continue
		m.after_seat(session, ctx)
	gaps = []
	inside = 0
	for side in SIDES:
		near = np.where(np.linalg.norm(Xs - centre[side], axis=1) < NEAR)[0]
		s_all = sdf(Xs[near], centre[side], None, R, level)
		inside += int((s_all < -0.0001).sum())
		gaps.append(sdf(Xs[rm[side]["idx"]], centre[side], None, R, level))
	g = np.concatenate(gaps)
	central = np.concatenate([gaps[i][rm[s]["central"]] for i, s in enumerate(SIDES)])
	seat.update({"gap_mean_mm": round(float(g.mean()) * 1000, 3), "gap_max_mm": round(float(g.max()) * 1000, 3),
	             "gap_central_max_mm": round(float(central.max()) * 1000, 3), "inside": inside,
	             "opening_mm": [round(float(np.mean([opening[s][0] for s in SIDES])) * 1000, 2),
	                            round(float(np.mean([opening[s][1] for s in SIDES])) * 1000, 2)],
	             "snap_max_mm": round(max(snap[s]["max_mm"] for s in SIDES), 3)})
	head.data.update()
	try:                                   # the iris is drawn to suit the lid opening (eye_materials.iris_scale)
		from . import eye_materials as EM
		EM.apply_colour(session)
	except ImportError:
		pass
	return seat


def problem_points(session, verts):
	"""Where these head vertices are in the scene now (fit, lid snap, the head's scale): for drawing them."""
	E = _E()
	head = E.head_object(session)
	Xs, _ = _seated(session)
	if Xs is None or not len(verts):
		return []
	k, pivot = _scale_of(head)
	return (pivot + k * (Xs[np.asarray(verts, int)] - pivot) + E.home_offset(head)).tolist()      # a head beside another


def status_line(session):
	"""One line for the panel about the seat."""
	blk = block(session)
	seat = blk.get("seat")
	if blk["model"] != "ball":
		return "This head has no separate eyeballs yet."
	if not seat:
		return "The eyes are seated when the head is next fitted, or press Re-seat eyes."
	if seat["opening_mm"][1] < OPENING_MIN * 1000:
		return "The eyes look half closed in the photos: allow expressions or pin the lids."
	touch = "no contact" if not seat["inside"] else f"{seat['inside']} points touch"
	return f"Eyes seated: gap {seat['gap_mean_mm']:.1f} mm, {touch}"


def reseat(session):
	"""Seat again from scratch (the panel's Re-seat eyes)."""
	block(session)["seat"] = None
	return after_apply(session)


def set_radius(session, radius_mm):
	block(session)["radius_mm"] = float(np.clip(radius_mm, *RADIUS_MM))
	return after_apply(session)


def set_depth(session, depth_mm):
	block(session)["depth_mm"] = float(np.clip(depth_mm, *DEPTH_MM))
	return after_apply(session)


def set_level(session, level):
	if level not in ("game", "high"):
		raise ValueError(level)
	block(session)["level"] = level
	return after_apply(session)


def attach(session, rig=None):
	"""Put the eyeballs where they belong. With a face rig (P8-02, not built yet) they would be parented to its
	eye bones; today they stay unparented and are placed at their centres."""
	if rig is not None:
		raise NotImplementedError("face rigs arrive with Phase 8; the eyeballs are placed as objects for now")
	return after_apply(session)


# ---------------------------------------------------------------- old eyes
def _convert_by_itself(session, head):
	"""Only Face-Off's own default heads are converted without being asked."""
	return bool(head.get("faceoff_default_head") or head.get("facefit_default_head")) \
		and old_eye_mesh(session) is not None and len(rims(head)) == 2


def can_convert(session):
	"""(ok, why not) for the panel's Convert eyes button."""
	E = _E()
	head = bpy.data.objects.get(session["head"])
	if head is None:
		return False, "There is no head."
	if block(session)["model"] == "ball":
		return False, "This head already has separate eyeballs."
	if len(rims(head)) != 2:
		return False, "No lid openings were found on this head (its eyes are part of the skin)."
	return True, ""


def convert_old_eyes(session):
	"""Replace an older pair of eyes (one mesh for both) with two eyeballs and their linings, and seat them. On a
	head that has no eye mesh at all the eyeballs are simply added. Returns the seat report."""
	ok, why = can_convert(session)
	if not ok:
		raise RuntimeError(why)
	old = old_eye_mesh(session)
	if old is not None:
		mats = [m for m in old.data.materials if m is not None]
		remove_object(session, old)
		for m in mats:
			if m.users == 0:
				bpy.data.materials.remove(m)
	blk = block(session)
	blk["model"] = "ball"
	blk["seat"] = None
	return after_apply(session)


# ---------------------------------------------------------------- an older pair of eyes that stays
TUCK_MARGIN = 0.0004                # an older eye mesh is kept this far under the skin it had come through
TUCK_KEYS = ("eyeBlink", "eyeSquint", "eyeWide")


def _skin_tree(X, polygons):
	from mathutils import Vector
	from mathutils.bvhtree import BVHTree
	return BVHTree.FromPolygons([Vector(v) for v in X.tolist()], polygons)


def _second_skin(bvh, c, Q):
	"""For each point of Q: how far from c, on the straight line to the point, the skin is crossed for the second
	time (inf when it is crossed less than twice before the point). c lies in the pocket behind the lids, so one
	crossing is the pocket's wall or the back of a lid, where the eye is still hidden, and the second is the face
	itself: a point beyond it is seen from outside."""
	from mathutils import Vector
	out = np.full(len(Q), np.inf)
	o = Vector(c.tolist())
	for i, q in enumerate(Q):
		d = q - c
		r = float(np.linalg.norm(d))
		if r < 1e-9:
			continue
		u = Vector((d / r).tolist())
		at, hits = 0.0, 0
		while hits < 2:
			h = bvh.ray_cast(o + u * (at + 1e-5), u, r - at)
			if h[0] is None:
				break
			at += h[3] + 1e-5
			hits += 1
		if hits == 2:
			out[i] = at
	return out


def _old_eye_sides(old, P, head_mid):
	"""[(vertex mask, faces as index lists)] for the two eyes of a one-mesh pair."""
	out = []
	polys = [p.vertices[:] for p in old.data.polygons]
	for mask in (P[:, 0] > head_mid, P[:, 0] <= head_mid):
		if mask.any():
			out.append((mask, [f for f in polys if mask[f[0]]]))
	return out


def _tuck(P, mask, faces, bvh):
	"""Positions of an older eye mesh with everything of one eye that had come out through the face pulled back
	under it, along the line to that eye's middle: first the vertices, then the vertices of any face whose middle
	still shows. Returns (positions, how many vertices moved)."""
	P = P.copy()
	c = P[mask].mean(0)
	idx = np.where(mask)[0]
	moved = set()
	R0 = np.linalg.norm(P - c, axis=1)

	def settle():
		for _ in range(4):
			again = False
			Q = P[idx]
			t2 = _second_skin(bvh, c, Q)
			for i in np.where(np.isfinite(t2))[0]:
				d = Q[i] - c
				r = np.linalg.norm(d)
				P[idx[i]] = c + d / r * max(t2[i] - TUCK_MARGIN, 0.3 * r)
				moved.add(int(idx[i]))
				again = True
			if faces:
				mids = np.array([P[list(f)].mean(0) for f in faces])
				t2 = _second_skin(bvh, c, mids)
				for k in np.where(np.isfinite(t2))[0]:
					over = float(np.linalg.norm(mids[k] - c) - (t2[k] - TUCK_MARGIN))
					for v in faces[k]:
						d = P[v] - c
						r = np.linalg.norm(d)
						P[v] = c + d / r * max(r - over, 0.3 * r)
						moved.add(int(v))
					again = True
			if not again:
				break
	settle()
	if moved:                                  # the vertices next to those that moved come in part of the way (0.6 of it,
		nb = {}                                # then 0.3): a dent with a slope, not a step, where it is seen through the lids
		for f in faces:
			for a, b in zip(f, f[1:] + f[:1]):
				nb.setdefault(a, set()).add(b)
				nb.setdefault(b, set()).add(a)
		ratio = {v: float(np.linalg.norm(P[v] - c) / max(R0[v], 1e-9)) for v in moved}
		edge = set(moved)
		for share in (0.6, 0.3):
			ring = {}
			for v in edge:
				for q in nb.get(v, ()):
					if q not in ratio:
						ring[q] = min(ring.get(q, 1.0), 1.0 - share * (1.0 - ratio[v]))
			for q, k in ring.items():
				P[q] = c + (P[q] - c) * k
			ratio.update(ring)
			edge = set(ring)
		settle()                               # a face beside the slope may have tipped out: once more
	return P, len(moved)


def _old_eye_coords(old, keys=None):
	"""An older eye mesh with its fitted shape, and with the companion shapes of these head key values."""
	E = _E()
	rest, Oe = read_keys(old)
	P = rest + Oe[E.KEY] if E.KEY in Oe else rest.copy()
	for k, v in (keys or {}).items():
		if FIX_PREFIX + k in Oe and v:
			P = P + v * Oe[FIX_PREFIX + k]
		half = BLINK_FIX + k[len("eyeBlink"):]
		if k.startswith("eyeBlink") and half in Oe and v:
			P = P + 4 * v * (1 - v) * Oe[half]
	return P


def tuck_old_eyes(session):
	"""A head that keeps an older pair of eyes (one mesh; MPFB's characters: the lids are closed skin round a
	pocket, so there is no lid opening to seat an eyeball in): after a fit each eye is moved as one piece, and where
	the fitted skin is tighter than the eye is wide the eye comes out through the face, beside the outer corner of
	the lids, and shows as a hole there, most plainly in a blink. This pulls what shows back under the skin: on the
	eye's own fitted shape for the face at rest, in a companion shape per blink, squint and wide key
	("FaceOff_EyeFix_<name>" on the eye mesh, driven by the head's key) for what a closing lid would leave showing,
	and in one more per eye for the lid half-way through a blink ("FaceOff_EyeBlinkFixLeft" / "Right").
	Only vertices that are out in the open move, and they end up where they cannot be seen. Returns numbers."""
	E = _E()
	head = E.head_object(session)
	old = old_eye_mesh(session)
	if old is None or old.data.shape_keys is None or old.data.shape_keys.key_blocks.get(E.KEY) is None \
			or not head.data.shape_keys:
		return None
	rest, O = read_keys(head)
	X = rest + O[E.KEY] if E.KEY in O else rest
	polygons = [p.vertices[:] for p in head.data.polygons]
	mid, _ = _head_middle(X)
	rest_e, Oe = read_keys(old)
	P = rest_e + Oe[E.KEY]
	sides = _old_eye_sides(old, P, mid)
	bvh = _skin_tree(X, polygons)
	out = {"moved": 0, "keys": {}}
	for mask, faces in sides:
		P, n = _tuck(P, mask, faces, bvh)
		out["moved"] += n
	if out["moved"]:
		E.write_key(old, P)
	keys = old.data.shape_keys
	for base in TUCK_KEYS:
		for mask, faces in sides:
			left = P[mask][:, 0].mean() > mid
			name = base + ("Left" if left else "Right")
			if name not in O:
				continue
			fix = FIX_PREFIX + name
			Q, n = _tuck(P, mask, faces, _skin_tree(X + O[name], polygons))
			if n or keys.key_blocks.get(fix) is not None:
				kb = _write_named_key(old, fix, rest_e + (Q - P))
				_ensure_drive(kb, head.data.shape_keys, {"v": name}, "v")
			out["keys"][name] = n
			if base == "eyeBlink":         # half-way through a blink the lid is somewhere else again: a shape that is
				half = BLINK_FIX + ("Left" if left else "Right")        # 1 there and 0 with the eye open or shut
				M = 0.5 * (P + Q)
				H, n = _tuck(M, mask, faces, _skin_tree(X + 0.5 * O[name], polygons))
				if n or keys.key_blocks.get(half) is not None:
					kb = _write_named_key(old, half, rest_e + (H - M))
					_ensure_drive(kb, head.data.shape_keys, {"b": name}, "4*b*(1-b)")
				out["keys"][half] = n
	for kb in [k for k in keys.key_blocks if k.name.startswith(FIX_PREFIX) and k.name[len(FIX_PREFIX):] not in O]:
		SK.remove_key(old, kb)
	old.data.update()
	return out


def old_eye_showing(session, keys=None):
	"""How much of an older pair of eyes is out through the face with these head key values: {"points": vertices
	and face middles of the eye mesh that lie beyond the skin, "deepest_mm": how far the worst is out}. The lid
	opening itself does not count (nothing is crossed on the way to a point seen through it)."""
	E = _E()
	head = E.head_object(session)
	old = old_eye_mesh(session)
	if old is None:
		return None
	rest, O = read_keys(head)
	X = rest + O[E.KEY] if E.KEY in O else rest.copy()
	for k, v in (keys or {}).items():
		if k in O and v:
			X = X + v * O[k]
	P = _old_eye_coords(old, keys)
	bvh = _skin_tree(X, [p.vertices[:] for p in head.data.polygons])
	mid, _ = _head_middle(X)
	points, deepest = 0, 0.0
	for mask, faces in _old_eye_sides(old, P, mid):
		c = P[mask].mean(0)
		Q = np.concatenate([P[mask], np.array([P[list(f)].mean(0) for f in faces])])
		t2 = _second_skin(bvh, c, Q)
		show = np.isfinite(t2)
		points += int(show.sum())
		if show.any():
			deepest = max(deepest, float((np.linalg.norm(Q[show] - c, axis=1) - t2[show]).max()))
	return {"points": points, "deepest_mm": round(deepest * 1000, 3)}


# ---------------------------------------------------------------- clearance
def blink_meet(session, rest=None, O=None, Xs=None):
	"""The blink value at which the lids meet, per eye: {"L": b, "R": b}. MakeHuman's eyeBlink shapes overshoot (at
	1 the upper lid has gone past the lower one), so a closed eye is this value, about 0.6 to 0.7, not 1. Found by
	halving: the first value at which half the points along the middle of the upper rim are no higher than the lower
	rim beneath them (the rule of exprfit.closing_amount). At the first single touch, which was used before, most of
	the lid was still about a millimetre open and the iris showed through the slit."""
	E = _E()
	head = E.head_object(session)
	rm = rims(head)
	if O is None:
		rest, O = read_keys(head)
		Xs, _ = _seated(session, rest, O)
	out = {}
	for sd in SIDES:
		key = "eyeBlink" + SIDE_NAME[sd]
		if key not in O or Xs is None or sd not in rm:
			out[sd] = 1.0
			continue
		r = rm[sd]
		up = r["idx"][r["upper"] & r["central"]]
		lo = r["idx"][~r["upper"] & (r["t"] > 0.1) & (r["t"] < 0.9)]

		Ok = O[key] + O.get(FIX_PREFIX + key, 0.0)

		def gap(b):
			P = Xs + b * Ok
			order = np.argsort(P[lo, 0])
			return float(np.median(P[up, 2] - np.interp(P[up, 0], P[lo, 0][order], P[lo, 2][order])))
		if gap(1.0) > 0:
			out[sd] = 1.0
			continue
		a, b = 0.0, 1.0
		for _ in range(12):
			m = 0.5 * (a + b)
			a, b = (m, b) if gap(m) > 0 else (a, m)
		out[sd] = round(b, 3)
	return out


def default_poses():
	"""(name, {key: value}, {"L": (yaw, pitch), "R": ...}) for the turn test. Yaw is positive to the character's
	left, pitch up. Each eyeLook key is tried at 0.25, 0.5, 0.75 and 1 with the eye turned to match, then the eye
	at its limits, then the lid keys."""
	poses = [("rest", {}, {"L": (0, 0), "R": (0, 0)})]
	for d, lim in (("Out", "out"), ("In", "in"), ("Down", "down"), ("Up", "up")):
		for v in (0.25, 0.5, 0.75, 1.0):
			keys, look = {}, {}
			for s in SIDES:
				k = f"eyeLook{d}{SIDE_NAME[s]}"
				_, yaw, pitch = _key_gaze(k)
				keys[k] = v
				look[s] = (yaw * v, pitch * v)
			poses.append((f"{d.lower()} {v:g}", keys, look))
		keys, look = {}, {}
		for s in SIDES:
			k = f"eyeLook{d}{SIDE_NAME[s]}"
			_, yaw, pitch = _key_gaze(k)
			a = LIMITS[lim] / KEY_ANGLE[d]
			keys[k] = 1.0
			look[s] = (yaw * a, pitch * a)
		poses.append((f"{d.lower()} limit", keys, look))
	both = lambda k, v: {k + "Left": v, k + "Right": v}      # noqa: E731
	z = {"L": (0, 0), "R": (0, 0)}
	poses += [("blink 0.5", both("eyeBlink", 0.5), z), ("blink 1", both("eyeBlink", 1.0), z),
	          ("squint 1", both("eyeSquint", 1.0), z), ("wide 1", both("eyeWide", 1.0), z)]
	down = {s: (0.0, -KEY_ANGLE["Down"]) for s in SIDES}
	poses.append(("blink 1 look down", {**both("eyeBlink", 1.0), **both("eyeLookDown", 1.0)}, down))
	return poses


def pose_coords(session, keys, Xs=None, O=None):
	"""Head coordinates (fit and lid snap) with these key values on top; the blink fix follows the blink as its
	driver does."""
	E = _E()
	head = E.head_object(session)
	if O is None:
		rest, O = read_keys(head)
		Xs, _ = _seated(session, rest, O)
	P = Xs.copy()
	keys = with_fixes(keys, O)
	for k, v in keys.items():
		if k in O and v:
			P += v * O[k]
	return P


def clearance_report(session, poses=None):
	"""Per pose and eye: the deepest skin point against the eye (mm, negative is inside), how many points are
	deeper than 0.1 mm, and the rim's gap (least, mean, most, most over the central part)."""
	E = _E()
	blk = block(session)
	head = E.head_object(session)
	rm = rims(head)
	rest, O = read_keys(head)
	Xs, centre = _seated(session, rest, O)
	if Xs is None or len(rm) != 2:
		return None
	R, level = blk["radius_mm"] / 1000.0, blk["level"]
	out = {}
	todo = list(poses or default_poses())
	if poses is None:                      # the closed eye: the blink value at which the lids meet, not 1 (see blink_meet)
		bm = blink_meet(session, rest, O, Xs)
		todo.append(("blink meet", {"eyeBlink" + SIDE_NAME[sd]: bm[sd] for sd in SIDES}, {sd: (0, 0) for sd in SIDES}))
	for name, keys, look in todo:
		P = pose_coords(session, keys, Xs, O)
		row = {}
		for s in SIDES:
			c = centre[s]
			g = gaze(*look[s])
			near = np.where(np.linalg.norm(Xs - c, axis=1) < NEAR)[0]
			sv = sdf(P[near], c, g, R, level)
			gr = sdf(P[rm[s]["idx"]], c, g, R, level)
			row[s] = {"deepest_mm": round(float(sv.min()) * 1000, 3), "inside": int((sv < -0.0001).sum()),
			          "inside_verts": near[sv < -0.0001].tolist(),
			          "rim_min_mm": round(float(gr.min()) * 1000, 3), "rim_mean_mm": round(float(gr.mean()) * 1000, 3),
			          "rim_max_mm": round(float(gr.max()) * 1000, 3),
			          "central_max_mm": round(float(gr[rm[s]["central"]].max()) * 1000, 3)}
		out[name] = row
	return out


def turn_summary(report):
	"""What Test turn says: the worst of the turned poses (the half blink is reported apart)."""
	turned = {k: v for k, v in report.items() if not k.startswith("blink")}
	inside = sum(v[s]["inside"] for v in turned.values() for s in SIDES)
	deepest = min(v[s]["deepest_mm"] for v in turned.values() for s in SIDES)
	gap = max(v[s]["central_max_mm"] for k, v in turned.items() for s in SIDES if k.startswith(("rest", "out", "in", "down", "up")))
	verts = sorted({i for v in turned.values() for s in SIDES for i in v[s]["inside_verts"]})
	return {"inside": inside, "deepest_mm": deepest, "central_gap_max_mm": gap, "verts": verts,
	        "half_blink_mm": min(report["blink 0.5"][s]["deepest_mm"] for s in SIDES) if "blink 0.5" in report else None}
