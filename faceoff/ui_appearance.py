# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off appearance in the panel: the settings (scene.faceoff_look), the "Appearance" sub-panel, the colour
schemes, the Reset buttons and the presets. What the settings do is in appearance.py; the pin tool's own
operators (pin_tool.py) are registered here too, so ui.py needs one call.

Presets are Blender's own: small files in the user's presets folder under faceoff/appearance.
"""
import bpy
from bl_operators.presets import AddPresetBase
from bpy.app.handlers import persistent

from . import appearance as AP
from . import grab, pin_tool
from . import ui_text as T

PRESET_FOLDER = "faceoff/appearance"
D = AP.DEFAULTS


def _redraw(self, context):
	for win in context.window_manager.windows:
		for area in win.screen.areas:
			if area.type == "VIEW_3D":
				area.tag_redraw()


def _scheme_update(self, context):
	base, feature = AP.SCHEMES[self.scheme]
	self.base_color, self.feature_color = base, feature
	_redraw(self, context)


# P1-14: the appearance settings whose first values are the user's defaults in the preferences (prefs.py)
# (P11-02: the whole Appearance table. The scheme comes first: choosing it sets the two colours, which the lines after it set again.)
FROM_PREFS = {"scheme": "scheme", "base_color": "base_color", "feature_color": "feature_color", "midline_color": "midline_color",
              "outline_color": "outline_color", "opacity": "opacity", "adaptive_opacity": "adaptive_opacity",
              "backface_culling": "backface_culling", "pin_size": "pin_size", "pin_sensitivity": "pin_sensitivity",
              "live_drag": "live_drag", "lock_view": "lock_view", "grab_size": "grab_size"}


def apply_prefs(scene, names=None, only_untouched=True):
	"""Give this scene's appearance settings the defaults from the preferences. only_untouched: a setting that
	was ever set in this scene (by hand, a preset or an earlier call) keeps its value, so this is safe to call
	whenever a head is added. Returns the names that were set."""
	from . import prefs
	look = getattr(scene, "faceoff_look", None)
	done = []
	if look is None:
		return done
	untouched = {n for n in FROM_PREFS if not look.is_property_set(n)}      # before the scheme sets its colours
	for name, pref in FROM_PREFS.items():
		if names is not None and name not in names:
			continue
		if only_untouched and name not in untouched:
			continue
		value = prefs.get(pref)
		if isinstance(value, list):
			value = tuple(value)
		elif isinstance(value, (int, float)) and not isinstance(value, bool):
			value = float(value)
		setattr(look, name, value)
		done.append(name)
	return done


def _colour(name, default, description):
	return bpy.props.FloatVectorProperty(name=name, subtype="COLOR", size=3, min=0.0, max=1.0, default=default,
	                                     description=description, update=_redraw)


class FaceOffLook(bpy.types.PropertyGroup):
	"""How the net and the pins are drawn over a photo"""
	scheme: bpy.props.EnumProperty(
		name="Colour scheme", description="A ready-made pair of colours for the net and the facial features",
		items=[(k, k, f"{AP.SCHEME_NAMES[k]} net") for k in ("R", "G", "B", "C", "M", "Y", "K", "W")],
		default=D["scheme"], update=_scheme_update)
	base_color: _colour("Base mesh", D["base_color"], "Colour of the net")
	feature_color: _colour("Facial features", D["feature_color"], "Colour of the lines round the lips, eyes, brows and nose")
	midline_color: _colour("Midlines", D["midline_color"], "Colour of the centre line of the face and the line through the eyes")
	outline_color: _colour("Outline", D["outline_color"], "Colour of the head's outline, where the surface turns away")
	show_features: bpy.props.BoolProperty(name="Highlight facial features", default=D["show_features"], update=_redraw,
	                                      description="Draw the lips, eyes, brows and nose in their own colour")
	show_midlines: bpy.props.BoolProperty(name="Show midlines", default=D["show_midlines"], update=_redraw,
	                                      description="Draw the centre line of the face and the line through the eyes in their own colour")
	show_outline: bpy.props.BoolProperty(name="Show outline", default=D["show_outline"], update=_redraw,
	                                     description="Draw a bright line where the head's surface turns away from the camera")
	opacity: bpy.props.FloatProperty(name="Opacity", min=0.0, max=1.0, default=D["opacity"], update=_redraw,
	                                 description="How strongly the net is drawn over the photo")
	adaptive_opacity: bpy.props.BoolProperty(name="Adaptive opacity", default=D["adaptive_opacity"], update=_redraw,
	                                         description="Fade the net when the photo is drawn small, so it does not cover the face")
	backface_culling: bpy.props.BoolProperty(name="Backface culling", default=D["backface_culling"], update=_redraw,
	                                         description="Hide the far side of the head and the edges behind the nose and the ears")
	pin_size: bpy.props.FloatProperty(name="Size", min=1.0, max=100.0, default=D["pin_size"], update=_redraw,
	                                  description="Pin size in pixels")
	pin_sensitivity: bpy.props.FloatProperty(name="Sensitivity", min=1.0, max=100.0, default=D["pin_sensitivity"],
	                                         description="Active area in pixels: how near the mouse must be to take hold of a pin")
	live_drag: bpy.props.BoolProperty(name="Head follows the pin", default=D["live_drag"],
	                                  description="While a pin is dragged the head moves with it; off: only the pin moves until it is let go")
	lock_view: bpy.props.BoolProperty(name="Keep the photo's view", default=D["lock_view"],
	                                  description="In pin mode the middle mouse button slides the view, and a view turned away from the photo snaps back")


	grab_size: bpy.props.FloatProperty(name="Grab size", min=grab.MIN_SIZE, max=grab.MAX_SIZE, default=D["grab_size"],
	                                   subtype="DISTANCE", unit="LENGTH", update=_redraw,
	                                   description="How far round the mouse the surface moves when it is moved by hand (also the mouse wheel)")


class FACEOFF_OT_look_reset(bpy.types.Operator):
	"""Put these settings back to their defaults"""
	bl_idname = "faceoff.look_reset"
	bl_label = "Face-Off: reset appearance"
	bl_options = {"REGISTER", "UNDO"}
	group: bpy.props.EnumProperty(items=[("WIRE", "Net", "Colours, opacity and what is drawn"),
	                                     ("PINS", "Pins", "Pin size and sensitivity"),
	                                     ("TOOL", "Pin mode", "How pin mode behaves"),
	                                     ("BACKGROUND", "Background", "The photo display: Model <-> Photo, exposure and gamma")])

	def execute(self, context):
		if self.group == "BACKGROUND":          # A9: the photo display group (scene mix, and the chosen photo's tone)
			context.scene.faceoff_photo_mix = 0.5
			from . import ui, views as V
			v = ui.active_view(context)
			if v is not None:
				V.reset_tone(ui.session(), v["name"], "both")
				ui.refresh(context)
			_redraw(self, context)
			return {"FINISHED"}
		look = context.scene.faceoff_look
		values = {"WIRE": AP.WIRE_DEFAULTS, "PINS": AP.PIN_DEFAULTS, "TOOL": AP.TOOL_DEFAULTS}[self.group]
		for k, v in values.items():
			setattr(look, k, v)
		apply_prefs(context.scene, names=values, only_untouched=False)     # the user's own defaults (Preferences)
		_redraw(self, context)
		return {"FINISHED"}


class FACEOFF_MT_appearance_presets(bpy.types.Menu):
	bl_label = "Appearance presets"
	preset_subdir = PRESET_FOLDER
	preset_operator = "script.execute_preset"
	draw = bpy.types.Menu.draw_preset


class FACEOFF_OT_appearance_preset_add(AddPresetBase, bpy.types.Operator):
	"""Keep these appearance settings as a preset, or remove the chosen preset"""
	bl_idname = "faceoff.appearance_preset_add"
	bl_label = "Add appearance preset"
	preset_menu = "FACEOFF_MT_appearance_presets"
	preset_defines = ["look = bpy.context.scene.faceoff_look"]
	# the scheme first: choosing a scheme sets the two colours, which the lines after it then set to their own
	preset_values = ["look.scheme"] + [f"look.{k}" for k in list(AP.WIRE_DEFAULTS)[1:]] + [f"look.{k}" for k in AP.PIN_DEFAULTS]
	preset_subdir = PRESET_FOLDER


class FACEOFF_PT_appearance(T.HelpHeader, bpy.types.Panel):
	help_section = "appearance"
	bl_label = "Appearance"
	bl_idname = "FACEOFF_PT_appearance"
	bl_space_type = "VIEW_3D"
	bl_region_type = "UI"
	bl_category = "Face-Off"
	bl_parent_id = "FACEOFF_PT_panel"
	bl_options = {"DEFAULT_CLOSED"}

	def draw_header_preset(self, context):
		row = self.layout.row(align=True)
		row.menu("FACEOFF_MT_appearance_presets", text="", icon="PRESET")
		row.operator("faceoff.appearance_preset_add", text="", icon="ADD")
		row.operator("faceoff.appearance_preset_add", text="", icon="REMOVE").remove_active = True

	def draw(self, context):
		look = context.scene.faceoff_look
		lay = self.layout
		box = lay.box()
		row = box.row()
		row.label(text="Net", icon="MESH_GRID")
		row.operator("faceoff.look_reset", text="Reset").group = "WIRE"
		box.row(align=True).prop(look, "scheme", expand=True)
		col = box.column(align=True)
		col.prop(look, "base_color")
		col.prop(look, "feature_color")
		col.prop(look, "midline_color")
		col.prop(look, "outline_color")
		col = box.column(align=True)
		col.prop(look, "show_features")
		col.prop(look, "show_midlines")
		col.prop(look, "show_outline")
		box.prop(look, "opacity", slider=True)
		col = box.column(align=True)
		col.prop(look, "adaptive_opacity")
		col.prop(look, "backface_culling")
		box = lay.box()
		row = box.row()
		row.label(text="Pins", icon="PINNED")
		row.operator("faceoff.look_reset", text="Reset").group = "PINS"
		col = box.column(align=True)
		col.prop(look, "pin_size")
		col.prop(look, "pin_sensitivity")
		box = lay.box()
		row = box.row()
		row.label(text="Pin mode", icon="RESTRICT_SELECT_OFF")
		row.operator("faceoff.look_reset", text="Reset").group = "TOOL"
		col = box.column(align=True)
		col.prop(look, "live_drag")
		col.prop(look, "lock_view")
		box.prop(look, "grab_size")
		from . import ui
		if ui.active_view(context) is not None:        # the chosen photo's own display, with its Reset (parity A9)
			box = lay.box()
			row = box.row()
			row.label(text="Background", icon="IMAGE_BACKGROUND")
			row.operator("faceoff.look_reset", text="Reset").group = "BACKGROUND"
			col = box.column(align=True)
			col.prop(context.scene, "faceoff_photo_mix", slider=True)
			col.prop(context.scene, "faceoff_exposure", slider=True)
			col.prop(context.scene, "faceoff_gamma", slider=True)


@persistent
def _after_history(*_):
	"""After an undo or redo the pins may be other pins: nothing stays selected or half dragged."""
	st = pin_tool.state()
	st["selected"] = set()
	st["box"] = None
	st.pop("drag_stats", None)


CLASSES = (FaceOffLook, FACEOFF_OT_look_reset, FACEOFF_MT_appearance_presets, FACEOFF_OT_appearance_preset_add,
           FACEOFF_PT_appearance) + pin_tool.CLASSES
_HANDLERS = ("undo_post", "redo_post", "load_post")


def register():
	for c in CLASSES:
		bpy.utils.register_class(c)
	bpy.types.Scene.faceoff_look = bpy.props.PointerProperty(type=FaceOffLook)
	grab.register()
	for name in _HANDLERS:
		if _after_history not in getattr(bpy.app.handlers, name):
			getattr(bpy.app.handlers, name).append(_after_history)


def unregister():
	for name in _HANDLERS:
		if _after_history in getattr(bpy.app.handlers, name):
			getattr(bpy.app.handlers, name).remove(_after_history)
	grab.unregister()
	del bpy.types.Scene.faceoff_look
	for c in reversed(CLASSES):
		bpy.utils.unregister_class(c)
