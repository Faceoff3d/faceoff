# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off helper, run with the SYSTEM Python (it has Pillow; Blender's Python does not).

    python -I view_tool.py rotate <in image> <out png> <quarter turns clockwise>
    python -I view_tool.py info <image>        (prints one JSON line)

rotate: saves the picture turned clockwise by 0 to 3 quarter turns as a PNG.
info:   the picture's size, file size, format and the camera facts Pillow can read (make, model, date, lens).
"""
import json
import os
import sys

from PIL import Image, ImageOps


def rotate(src, dst, turns):
	im = ImageOps.exif_transpose(Image.open(src))
	turns %= 4
	if turns:
		im = im.transpose([None, Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_90][turns])
	os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
	im = im.convert("RGBA" if im.mode in ("RGBA", "LA") else "RGB")
	dst = free_path(dst, im)
	im.save(dst)
	return {"size": list(im.size), "path": dst}


def free_path(dst, im):
	"""`dst`, or <name>_2.png and so on when that file already holds another picture: two photos of the same name (two
	heads, two folders) used to share one turned copy, and the first then showed the other photo."""
	stem, ext = os.path.splitext(dst)
	k = 1
	while True:
		path = dst if k == 1 else f"{stem}_{k}{ext}"
		if not os.path.exists(path):
			return path
		try:
			with Image.open(path) as old:
				if old.size == im.size and old.convert(im.mode).tobytes() == im.tobytes():
					return path
		except Exception:
			return path                      # half a file from a run that was stopped
		k += 1


def info(path):
	out = {"file": path, "bytes": os.path.getsize(path)}
	im = Image.open(path)
	out["size"], out["format"] = list(im.size), im.format
	try:
		ex = im.getexif()
		sub = ex.get_ifd(0x8769)
		out["make"], out["model"] = ex.get(0x010F), ex.get(0x0110)
		out["date"] = sub.get(0x9003) or ex.get(0x0132)
		fl, f35 = sub.get(0x920A), sub.get(0xA405)
		out["focal_mm"] = float(fl) if fl else None
		out["focal_35mm"] = float(f35) if f35 else None
	except Exception:
		pass
	return out


if __name__ == "__main__":
	cmd = sys.argv[1]
	if cmd == "rotate":
		print(json.dumps(rotate(sys.argv[2], sys.argv[3], int(sys.argv[4]))))
	elif cmd == "info":
		print(json.dumps(info(sys.argv[2])))
	else:
		sys.exit("unknown command " + cmd)
