# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""One picture from tools/texture_views.py's renders: python -I tools/contact_sheet.py <folder> [lit|flat] [width]
Writes <folder>/sheet_<lit|flat>.png with front, three-quarter, both profiles and back side by side."""
import os
import sys

from PIL import Image

folder = sys.argv[1]
kind = sys.argv[2] if len(sys.argv) > 2 else "lit"
width = int(sys.argv[3]) if len(sys.argv) > 3 else 400
names = ["front", "threequarter", "profile", "back", "profile_left"]
ims = [Image.open(os.path.join(folder, f"{kind}_{n}.png")).convert("RGB") for n in names if os.path.exists(os.path.join(folder, f"{kind}_{n}.png"))]
ims = [i.resize((width, width * i.height // i.width), Image.LANCZOS) for i in ims]
sheet = Image.new("RGB", (width * len(ims), ims[0].height))
for k, i in enumerate(ims):
    sheet.paste(i, (k * width, 0))
sheet.save(os.path.join(folder, f"sheet_{kind}.png"))
print(os.path.join(folder, f"sheet_{kind}.png"))
