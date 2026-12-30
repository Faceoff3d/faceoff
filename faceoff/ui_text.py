# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Small helpers for the panel's text (judge's panel report): measure a label against the sidebar, wrap a long note
over several lines by measuring (a label never wraps by itself and is cut off with "..." when it is too wide),
and the "?" help button every section header carries.

Measuring uses blf at the size Blender draws labels in, so the test (tests/smoke_panel.py) and the panel use
the same numbers.
"""
import bpy

DEFAULT_WIDTH = 280          # the sidebar's width in pixels when no region is known (no window)
SIDE = 56                    # what the sidebar loses to its tab strip and the panel's margins (width 280: a box is 225 wide)
BOX = 16                     # what each box takes from both sides together
ICON_PX = 22                 # an icon beside a label
BUTTON_PAD = 14              # a button's own margin round its text


def ui_scale(context=None):
	try:
		return (context or bpy.context).preferences.system.ui_scale
	except AttributeError:
		return 1.0


def region_width(context=None):
	"""The width in pixels of the sidebar being drawn (or a default without a window)."""
	ctx = context or bpy.context
	region = getattr(ctx, "region", None)
	if region is not None and region.type == "UI" and region.width > 1:
		return region.width
	return int(DEFAULT_WIDTH * ui_scale(ctx))


def text_px(text, context=None):
	"""How wide Blender draws this text as a label, in pixels."""
	import blf
	ctx = context or bpy.context
	try:
		points = ctx.preferences.ui_styles[0].widget_label.points
	except (AttributeError, IndexError):
		points = 11
	blf.size(0, points * ui_scale(ctx))
	return blf.dimensions(0, text)[0]


def available(context=None, depth=1, share=1):
	"""Pixels a label may use: the sidebar less its margins (depth: how many boxes it sits in), shared by `share`
	items in a row."""
	ctx = context or bpy.context
	pad = (SIDE + BOX * depth) * ui_scale(ctx)
	return max(40.0, (region_width(ctx) - pad) / max(1, share))


def wrap_text(text, avail, context=None):
	"""A paragraph cut into lines that each fit in `avail` pixels (a word wider than that stays alone)."""
	lines, line = [], ""
	for word in text.split():
		trial = (line + " " + word).strip()
		if line and text_px(trial, context) > avail:
			lines.append(line)
			line = word
		else:
			line = trial
	if line:
		lines.append(line)
	return lines


def note(layout, text, icon="NONE", context=None, depth=1):
	"""A long note drawn as several labels, wrapped to the sidebar. A short text is one label."""
	if not text:
		return
	room = available(context, depth) - (ICON_PX * ui_scale(context) if icon != "NONE" else 0)
	first = True
	for line in wrap_text(text, room, context):
		layout.label(text=line, icon=icon if first else "NONE")
		first = False


def notes(layout, texts, icon="NONE", context=None, depth=1):
	for t in texts:
		note(layout, t, icon, context, depth)


def head_row(layout, title, icon, section):
	"""The title line of a step: the label and the "?" help button at its end."""
	row = layout.row()
	row.label(text=title, icon=icon)
	row.operator("faceoff.help", text="", icon="QUESTION", emboss=False).section = section
	return row


class HelpHeader:
	"""Mixin for a sub-panel: a "?" button in its header opens the help of `help_section` (help_texts.HELP)."""
	help_section = "photos"

	def draw_header(self, context):
		self.layout.operator("faceoff.help", text="", icon="QUESTION", emboss=False).section = self.help_section
