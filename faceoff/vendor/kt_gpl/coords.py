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
# Taken from the KeenTools add-on for Blender 2026.4.0, original path keentools/utils/coords.py.
# Modified for Face-Off Character Creator, 1 December 2026: cut down to the
#     area, camera-frame, image-space and projection helpers; the logger now
#     comes from ._compat, the other imports come from the flat folder, and
#     the import of animation.get_safe_evaluated_fcurve is gone. Kept,
#     unchanged: nearest_point, xy_to_xz_rotation_matrix_3x3,
#     xz_to_xy_rotation_matrix_3x3, xy_to_xz_rotation_matrix_4x4,
#     xz_to_xy_rotation_matrix_4x4, projection_matrix, _compensate_view_scale,
#     custom_projection_matrix, focal_by_projection_matrix_mm,
#     focal_by_projection_matrix_px, focal_mm_to_px, focal_px_to_mm,
#     camera_sensor_width, camera_focal_length, image_space_to_frame,
#     frame_to_image_space, image_space_to_region, get_image_space_coord,
#     region_to_image_space, get_area_region_3d, get_area_region,
#     check_area_is_wrong, blender_zoom_formula, blender_zoom_scale_factor,
#     get_camera_border_old, get_camera_border_new, get_camera_border,
#     calc_camera_zoom_and_offset_old, calc_camera_zoom_and_offset_new,
#     calc_camera_zoom_and_offset, point_is_in_area,
#     point_is_in_service_region, get_pixel_relative_size, get_mesh_verts,
#     get_obj_verts, to_homogeneous, multiply_verts_on_matrix_4x4,
#     get_triangulation_indices, make_indices_for_wide_edges. Dropped:
#     update_head_mesh_geom, update_head_mesh_neutral,
#     update_head_mesh_expressions, update_head_mesh_non_neutral,
#     geom_to_npbuffer, pin_to_xyz_from_geo_mesh, pin_to_normal_from_geo_mesh,
#     pin_to_xyz_from_mesh, calc_model_mat (they need the other add-on's
#     compiled core objects), camera_projection (needs the animation module; a
#     later task may bring it back) and the matrix, vertex-group, clip-plane
#     and shape helpers that nothing here calls.

import math
from typing import Any, Tuple, List, Optional, Callable

import numpy as np
from bpy.types import Area

from .version import BVersion
from ._compat import KTLogger
from .fake_context import get_fake_context
from .bpy_common import bpy_render_frame, bpy_render_aspect, bpy_background_mode


_log = KTLogger(__name__)


def nearest_point(x: float, y: float, points: List[Tuple[float, float]],
                  dist: float=4000000.0) -> Tuple[int, float]:  # dist squared
    dist2 = dist
    nearest = -1
    for i, p in enumerate(points):
        d2 = (x - p[0]) ** 2 + (y - p[1]) ** 2
        if d2 < dist2:
            dist2 = d2
            nearest = i
    return nearest, dist2


def xy_to_xz_rotation_matrix_3x3() -> Any:
    return np.array([[1., 0., 0.],
                     [0., 0., 1.],
                     [0., -1., 0.]], dtype=np.float32)


def xz_to_xy_rotation_matrix_3x3() -> Any:
    return np.array([[1., 0., 0.],
                     [0., 0., -1.],
                     [0., 1., 0.]], dtype=np.float32)


def xy_to_xz_rotation_matrix_4x4() -> Any:
    return np.array([[1., 0., 0., 0.],
                     [0., 0., 1., 0.],
                     [0., -1., 0., 0.],
                     [0., 0., 0., 1.]], dtype=np.float32)


def xz_to_xy_rotation_matrix_4x4() -> Any:
    return np.array([[1., 0., 0., 0.],
                     [0., 0., -1., 0.],
                     [0., 1., 0., 0.],
                     [0., 0., 0., 1.]], dtype=np.float32)


def projection_matrix(w: float, h: float, fl: float, sw: float,
                      near: float, far: float, scale: float = 1.0,
                      shift_x: float = 0.0, shift_y: float = 0.0) -> Any:
    z_diff = near - far
    fl_to_sw = fl / sw
    return np.array(
        [[scale * w * fl_to_sw, 0, 0, 0],
         [0, scale * w * fl_to_sw, 0, 0],
         [w * (2 * shift_x - 0.5), h * (2 * shift_y - 0.5), (near + far) / z_diff, -1],
         [0, 0, 2 * near * far / z_diff, 0]]
    ).transpose()


def _compensate_view_scale(w: float, h: float, inverse=False) -> float:
    if w == 0 or h == 0:
        return 1.0
    if w >= h:
        return 1.0
    if inverse:
        return w / h
    else:
        return h / w


def custom_projection_matrix(w: float, h: float, fl: float, sw: float,
                             near: float, far: float,
                             shift_x: float = 0, shift_y: float = 0) -> Any:
    return projection_matrix(w, h, fl, sw, near, far,
                             _compensate_view_scale(w, h), shift_x, shift_y)


def focal_by_projection_matrix_mm(pm: Any, sw: float) -> float:
    return -0.5 * pm[0][0] * sw / pm[0][2]


def focal_by_projection_matrix_px(pm: Any) -> float:
    return pm[0][0]


def focal_mm_to_px(fl_mm: float, image_width: float, image_height: float,
                   sensor_width: float=36.0) -> float:
    sc = _compensate_view_scale(image_width, image_height)
    return  sc * fl_mm * image_width / sensor_width


def focal_px_to_mm(fl_px: float, image_width: float, image_height: float,
                   sensor_width: float=36.0) -> float:
    sc = _compensate_view_scale(image_width, image_height, inverse=True)
    return sc * fl_px * sensor_width / image_width


def camera_sensor_width(camobj: Any) -> float:
    if not camobj or not camobj.data:
        return 36.0
    return camobj.data.sensor_width


def camera_focal_length(camobj: Any) -> float:
    if not camobj or not camobj.data:
        return 50.0
    return camobj.data.lens


def image_space_to_frame(x: float, y: float, shift_x: float=0.0,
                         shift_y: float=0.0) -> Tuple[float, float]:
    """ Image centered Relative coords to Frame pixels """
    w, h = bpy_render_frame()
    asp = 1.0 if w >= h else h / w
    return (x + shift_x * asp + 0.5) * w, (y + shift_y * asp) * w + 0.5 * h


def frame_to_image_space(frame_x: float, frame_y: float,
                         frame_w: float, frame_h: float,
                         shift_x: float=0.0,
                         shift_y: float=0.0) -> Tuple[float, float]:
    asp = 1.0 if frame_w >= frame_h else frame_h / frame_w
    return (frame_x / frame_w - 0.5 - shift_x * asp,
            (frame_y - 0.5 * frame_h) / frame_w - shift_y * asp)


def image_space_to_region(x: float, y: float, x1: float, y1: float,
                          x2: float, y2: float, shift_x: float = 0.0,
                          shift_y: float = 0.0) -> Tuple[float, float]:
    """ Relative coords to Region (screen) space """
    w = (x2 - x1)
    h = (y2 - y1)
    sc = w
    return x1 + (x + 0.5 + 2 * shift_x) * sc, \
           (y1 + y2) * 0.5 + y * sc + 2 * shift_y * h


def get_image_space_coord(px: float, py: float, area: Area,
                          shift_x: float = 0.0,
                          shift_y: float = 0.0) -> Tuple[float, float]:
    x1, y1, x2, y2 = get_camera_border(area)
    x, y = region_to_image_space(px, py, x1, y1, x2, y2, shift_x, shift_y)
    return x, y


def region_to_image_space(x: float, y: float, x1: float, y1: float,
                          x2: float, y2: float, shift_x: float = 0.0,
                          shift_y: float = 0.0) -> Tuple[float, float]:
    w = (x2 - x1) if x2 != x1 else 1.0
    h = (y2 - y1) if y2 != y1 else 1.0
    sc = w
    asp = h / w if w != 0 else 1.0
    return (x - (x1 + x2) * 0.5) / sc - 2 * shift_x,\
           (y - (y1 + y2) * 0.5) / sc - 2 * asp * shift_y


def get_area_region_3d(area: Optional[Area]) -> Optional[Any]:
    if not area or not area.spaces or not area.spaces.active:
        return None
    return area.spaces.active.region_3d


def get_area_region(area: Area) -> Optional[Any]:
    return area.regions[-1]


def check_area_is_wrong(area: Optional[Area]) -> bool:
    return not area or len(area.regions) == 0


def blender_zoom_formula(factor: float) -> float:
    if factor < 0:
        factor = 0
    return (math.sqrt(factor) - math.sqrt(0.5)) * 100.0


def blender_zoom_scale_factor(z: float) -> float:
    return (z * 0.01 + math.sqrt(0.5)) ** 2


def get_camera_border_old(area: Area) -> Tuple[float, float, float, float]:
    if bpy_background_mode():
        context = get_fake_context()
        area = context.area

    region = get_area_region(area)
    assert region.type == 'WINDOW'
    reg_w, reg_h = region.width, region.height

    rv3d = get_area_region_3d(area)
    z = rv3d.view_camera_zoom
    f = blender_zoom_scale_factor(z)

    region_aspect = reg_w / reg_h
    render_aspect = bpy_render_aspect()

    offset = (rv3d.view_camera_offset[0] * reg_w * 2 * f,
              rv3d.view_camera_offset[1] * reg_h * 2 * f)

    # This works when Camera Sensor Mode is Auto
    if region_aspect >= 1.0:
        if render_aspect >= 1.0:
            # Horizontal image in horizontal View
            kx = f
            ky = f * region_aspect / render_aspect  # (ry / rx) * (w / h)
        else:
            kx = f * render_aspect  # (rx / ry)
            ky = f * region_aspect  # (w / h)

    else:
        if render_aspect < 1.0:
            # Vertical image in vertical View
            kx = f * render_aspect / region_aspect  # (rx / ry) * (h / w)
            ky = f
        else:
            kx = f / region_aspect  # (h / w)
            ky = f / render_aspect  # (ry / rx)

    x1 = reg_w * 0.5 - kx * reg_w * 0.5 - offset[0]
    x2 = reg_w * 0.5 + kx * reg_w * 0.5 - offset[0]
    y1 = reg_h * 0.5 - ky * reg_h * 0.5 - offset[1]
    y2 = reg_h * 0.5 + ky * reg_h * 0.5 - offset[1]
    return x1, y1, x2, y2


def get_camera_border_new(area: Area) -> Tuple[float, float, float, float]:
    if bpy_background_mode():
        context = get_fake_context()
        area = context.area

    region = get_area_region(area)
    assert region.type == 'WINDOW'
    reg_w, reg_h = region.width, region.height

    rv3d = get_area_region_3d(area)
    z = rv3d.view_camera_zoom
    f = blender_zoom_scale_factor(z)

    render_aspect = bpy_render_aspect()

    offset = (rv3d.view_camera_offset[0] * reg_w * 2 * f,
              rv3d.view_camera_offset[1] * reg_h * 2 * f)

    # Blender 5.3+: camera frame is fitted inside the viewport
    # by render aspect, Camera Sensor Fit does not affect it
    frame_w = f * min(reg_w, reg_h * render_aspect)
    frame_h = frame_w / render_aspect

    x1 = (reg_w - frame_w) * 0.5 - offset[0]
    x2 = (reg_w + frame_w) * 0.5 - offset[0]
    y1 = (reg_h - frame_h) * 0.5 - offset[1]
    y2 = (reg_h + frame_h) * 0.5 - offset[1]
    return x1, y1, x2, y2


get_camera_border: Callable[[Area], Tuple[float, float, float, float]] = (
    get_camera_border_new if BVersion.camera_frame_fit_to_render_aspect
    else get_camera_border_old)


def calc_camera_zoom_and_offset_old(
        area: Area, region_x1: float, region_y1: float,
        width: float) -> Tuple[float, Tuple[float, float]]:
    region = get_area_region(area)
    reg_w, reg_h = region.width, region.height
    reg_asp = reg_w / reg_h
    render_asp = bpy_render_aspect()
    kx = width / reg_w
    if reg_asp >= 1.0:
        if render_asp >= 1.0:
            f = kx
            ky = f * reg_asp / render_asp
        else:
            f = kx / render_asp
            ky = f * reg_asp
    else:
        if render_asp < 1.0:
            f = kx * reg_asp / render_asp
            ky = f
        else:
            f = kx * reg_asp
            ky = f / render_asp
    z = blender_zoom_formula(f)
    offset_x = reg_w * 0.5 * (1.0 - kx) - region_x1
    offset_y = reg_h * 0.5 * (1.0 - ky) - region_y1
    offset = (offset_x / (reg_w * 2 * f),
              offset_y / (reg_h * 2 * f))
    return z, offset


def calc_camera_zoom_and_offset_new(
        area: Area, region_x1: float, region_y1: float,
        width: float) -> Tuple[float, Tuple[float, float]]:
    region = get_area_region(area)
    reg_w, reg_h = region.width, region.height
    render_asp = bpy_render_aspect()
    kx = width / reg_w
    # Blender 5.3+: camera frame is fitted inside the viewport
    # by render aspect, Camera Sensor Fit does not affect it
    f = width / min(reg_w, reg_h * render_asp)
    ky = width / render_asp / reg_h
    z = blender_zoom_formula(f)
    offset_x = reg_w * 0.5 * (1.0 - kx) - region_x1
    offset_y = reg_h * 0.5 * (1.0 - ky) - region_y1
    offset = (offset_x / (reg_w * 2 * f),
              offset_y / (reg_h * 2 * f))
    return z, offset


calc_camera_zoom_and_offset: Callable[
    [Area, float, float, float], Tuple[float, Tuple[float, float]]] = (
    calc_camera_zoom_and_offset_new
    if BVersion.camera_frame_fit_to_render_aspect
    else calc_camera_zoom_and_offset_old)


def point_is_in_area(area: Area, x: float, y: float, *,
                     bottom_limit: float = 0, left_limit: float = 0) -> bool:
    if bpy_background_mode():
        context = get_fake_context()
        area = context.area
    return (left_limit <= x <= area.width) and (bottom_limit <= y <= area.height)


def point_is_in_service_region(area: Area, x: float, y: float) -> bool:
    """ No guarantee that point is in area!
        Only check if point is in service region  """
    if bpy_background_mode():
        context = get_fake_context()
        area = context.area

    x0 = area.x
    y0 = area.y
    for r in area.regions:
        if r.type != 'WINDOW':
            if (r.x <= x + x0 <= r.x + r.width) and (
                    r.y <= y + y0 <= r.y + r.height):
                return True
    return False


def get_pixel_relative_size(area: Area) -> float:
    """ One Pixel size in relative coords via current zoom """
    if bpy_background_mode():
        context = get_fake_context()
        area = context.area

    w = area.width if area.width > 0 else 1.0
    space = area.spaces.active
    rv3d = space.region_3d
    f = blender_zoom_scale_factor(rv3d.view_camera_zoom)
    ps = 1.0 / (w * f)
    return ps


def get_mesh_verts(mesh: Any) -> Any:
    verts = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get('co', verts.ravel())
    return verts


def get_obj_verts(obj: Any) -> Any:
    assert obj.type == 'MESH'
    return get_mesh_verts(obj.data)


def to_homogeneous(verts: Any) -> Any:
    vv = np.ones((len(verts), 4), dtype=np.float32)
    vv[:, :-1] = verts
    return vv


def multiply_verts_on_matrix_4x4(verts: Any, mat: Any) -> Any:
    vv = to_homogeneous(verts) @ mat
    return vv[:, :3]


def get_triangulation_indices(mesh: Any, calculate: bool = True) -> Any:
    if calculate:
        mesh.calc_loop_triangles()
    indices = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    mesh.loop_triangles.foreach_get(
        'vertices', np.reshape(indices, len(mesh.loop_triangles) * 3))
    return indices


def make_indices_for_wide_edges(numb: int) -> Tuple[Any, Any]:
    arr = np.tile(np.arange(0, numb).reshape((-1, 2)), (1, 3))
    return arr.reshape((-1, 3)).ravel(), \
           np.flip(arr, 1).reshape((-1, 3)).ravel()
