# ##### BEGIN GPL LICENSE BLOCK #####
# KeenTools for blender is a blender addon for using KeenTools in Blender.
# Copyright (C) 2019-2022 KeenTools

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
# Taken from the KeenTools add-on for Blender 2026.4.0, original path keentools/utils/bpy_common.py.
# Modified for Face-Off Character Creator, 1 December 2026: cut down to the
#     functions that the other files in this folder call, plus the action and
#     slot helpers the animation tasks need. The import of addon_config (the
#     other add-on's settings) is gone and the logger now comes from ._compat.
#     The default slot name in bpy_init_action_slot is now 'faceoff_slot' (a
#     slot name is visible in Blender); this is the only line changed inside a
#     kept function. Kept, unchanged: bpy_app_version, use_gpu_instead_of_bgl,
#     bpy_background_mode, bpy_context, bpy_window, bpy_window_manager,
#     bpy_winman, bpy_screen, bpy_ops, bpy_render_frame, bpy_render_aspect,
#     _operator_with_context_old, _operator_with_context_new,
#     operator_with_context, bpy_timer_register, bpy_timer_unregister,
#     bpy_new_action, _get_slot_by_type, bpy_init_action_slot,
#     bpy_new_action_with_slot. Dropped: every other function of the original
#     (scene, object, image, mesh, frame, progress, FBX, URL and shape-key
#     helpers, bpy_show_addon_preferences and the rest).

from typing import Any, Callable, Dict, Tuple

import bpy
from bpy.types import Operator, Action

from .version import BVersion
from ._compat import KTLogger


_log = KTLogger(__name__)


def bpy_app_version() -> Tuple:
    return bpy.app.version


use_gpu_instead_of_bgl: bool = not BVersion.use_old_bgl_shaders


def bpy_background_mode() -> bool:
    return bpy.app.background


def bpy_context() -> Any:
    return bpy.context


def bpy_window() -> Any:
    return bpy.context.window


def bpy_window_manager() -> Any:
    return bpy.context.window_manager


def bpy_winman() -> Any:
    return bpy.data.window_managers['WinMan']


def bpy_screen() -> Any:
    return bpy.context.screen


def bpy_ops() -> Any:
    return bpy.ops


def bpy_render_frame() -> Tuple[int, int]:
    scene = bpy.context.scene
    rx = scene.render.resolution_x
    ry = scene.render.resolution_y
    w = rx if rx != 0 else 1
    h = ry if ry != 0 else 1
    return w, h


def bpy_render_aspect() -> float:
    w, h = bpy_render_frame()
    return w / h


def _operator_with_context_old(operator: Operator,
                               context_override_dict: Dict,
                               *args, **kwargs) -> None:
    _log.output(f'_operator_with_context_old: {operator}')
    return operator(context_override_dict, *args, **kwargs)


def _operator_with_context_new(operator: Operator,
                               context_override_dict: Dict,
                               *args, **kwargs) -> None:
    _log.output(f'_operator_with_context_new: {operator}')
    with bpy.context.temp_override(**context_override_dict):
        return operator(*args, **kwargs)


operator_with_context: Callable = _operator_with_context_new \
    if BVersion.operator_with_context_exists else _operator_with_context_old


def bpy_timer_register(func: Callable, *, first_interval: float=0.01,
                       persistent: bool=False) -> None:
    bpy.app.timers.register(func, first_interval=first_interval,
                            persistent=persistent)


def bpy_timer_unregister(func: Callable) -> bool:
    if bpy.app.timers.is_registered(func):
        bpy.app.timers.unregister(func)
        return True
    return False


def bpy_new_action(name: str) -> Any:
    return bpy.data.actions.new(name)


def _get_slot_by_type(action: Any, slot_type: str = 'OBJECT',
                      new_slot_name: str = 'some_slot') -> Any:
    for slot in action.slots:
        if slot.target_id_type == slot_type:
            return slot
    return action.slots.new(slot_type, new_slot_name)


def bpy_init_action_slot(animation_data: Any, slot_type: str = 'OBJECT',
                         new_slot_name: str = 'faceoff_slot') -> bool:
    if BVersion.action_slots_exist and not animation_data.action_slot:
        slot = _get_slot_by_type(animation_data.action, slot_type, new_slot_name)
        animation_data.action_slot = slot
        return True
    return False


def bpy_new_action_with_slot(animation_data: Any, action_name: str,
                             slot_type: str = 'OBJECT') -> Action:
    animation_data.action = bpy_new_action(action_name)
    bpy_init_action_slot(animation_data, slot_type)
    return animation_data.action
