# ##### BEGIN GPL LICENSE BLOCK #####
# KeenTools for blender is a blender addon for using KeenTools in Blender.
# Copyright (C) 2019  KeenTools

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
# ##### END GPL LICENSE BLOCK #####
#
# Taken from the KeenTools add-on for Blender 2026.4.0, original path keentools/utils/ui_redraw.py.
# Modified for Face-Off Character Creator, 1 December 2026: dropped the four
#     functions that only manage the other add-on's own entries
#     (find_modules_by_name_starting_with,
#     filter_module_list_by_name_starting_with, collapse_all_modules,
#     mark_old_modules) and the addon_utils import they needed; the logger
#     import now comes from ._compat (Face-Off's logger shim). Imports now
#     come from the flat folder. Nothing else changed.

from typing import List, Any, Dict, Tuple

from bpy.types import Area, Window

from ._compat import KTLogger
from .bpy_common import bpy_background_mode, operator_with_context
from .coords import get_area_region
from .bpy_common import bpy_window_manager, bpy_winman, bpy_ops


_log = KTLogger(__name__)


def get_areas_by_type(area_type: str = 'VIEW_3D') -> List[Tuple[Area, Window]]:
    pairs: List[Tuple[Area, Window]] = []
    for window in bpy_winman().windows:
        for area in window.screen.areas:
            if area.type == area_type:
                pairs.append((area, window))
    return pairs


def get_all_areas() -> List[Area]:
    return [area for window in bpy_winman().windows
                 for area in window.screen.areas]


def force_ui_redraw(area_type: str = 'PREFERENCES') -> None:
    pairs = get_areas_by_type(area_type)
    for area, _ in pairs:
        area.tag_redraw()


def show_ui_panel(context: Any) -> None:
    try:
        area = context.area
        area.spaces[0].show_region_ui = True
    except Exception:
        pass


def total_redraw_ui() -> None:
    ''' This call also updates all texture nodes in scene depsgraph '''
    if not bpy_background_mode():
        bpy_ops().wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=1)
        _log.output(_log.color('red', 'total_redraw_ui'))


def total_redraw_ui_overriding_window() -> None:
    ''' This function is actual for Blender 2.80 only '''
    if not bpy_background_mode():
        wm = bpy_window_manager()
        override = {
            'window': wm.windows[0],
            'screen': wm.windows[0].screen,
        }
        bpy_ops().wm.redraw_timer(override, type='DRAW_WIN_SWAP', iterations=1)
        _log.output(_log.color('red', 'total_redraw_ui_overriding_window'))



def timeline_view_all() -> None:
    _log.yellow('timeline_view_all start')
    pairs = get_areas_by_type('DOPESHEET_EDITOR')
    for area, window in pairs:
        region = get_area_region(area)
        if not region:
            continue
        _log.output(f'area: {area}')
        operator_with_context(bpy_ops().action.view_all,
                              {'area': area, 'region': region,
                               'window': window})
    _log.output('timeline_view_all end >>>')
