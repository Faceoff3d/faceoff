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
# Taken from the KeenTools add-on for Blender 2026.4.0, original path keentools/facebuilder/utils/exif_reader.py.
# Modified for Face-Off Character Creator, 1 December 2026: only the part that
#     reads a picture file is kept. The imports now point at the exifread
#     folder next to this one, the logger comes from ._compat, and everything
#     that needed the other add-on's settings, heads or cameras is dropped
#     (get_sensor_size_35mm_equivalent, _exif_sizes_message,
#     reload_all_camera_exif, read_exif_to_camera, update_exif_sizes_message,
#     auto_setup_camera_from_exif, the copy functions, read_exif_from_camera,
#     _print_out_exif_data and the other add-on's own message text). In
#     _read_exif, `except IOError` became `except Exception` (a damaged tag
#     must not stop the reader) and the commented-out debug call is gone. The
#     other kept functions are unchanged: _frac_to_float,
#     _get_safe_exif_param_num, _get_safe_exif_param_str, _get_exif_units,
#     _get_units_scale_in_mm, _get_sensor_size, _safe_parameter,
#     _orientation_to_index, _sensor_size_by_focals, _init_exif_settings. New
#     in this file: read(path), _info_message (Face-Off's own British English
#     wording) and a plain SimpleNamespace that _init_exif_settings fills.

"""Reads what a photo's EXIF block says about the camera: focal length, 35 mm equivalent, sensor size, the way the
camera was turned, make and model. Works in Blender's Python (no Pillow needed).

    read(path) -> dict

The dictionary is empty when the file cannot be read or has no EXIF block. Otherwise it holds
    focal          focal length in mm, or None
    focal35mm      35 mm equivalent focal length in mm, or None
    sensor_width   sensor width in mm (worked out from the two focal lengths, else from the focal-plane
                   resolution), or None
    sensor_height  sensor height in mm, or None
    orientation    how the camera was turned, 0 to 3: 0 upright, 1 turned 90 degrees clockwise, 2 upside down,
                   3 turned 90 degrees anticlockwise (the other EXIF values count as 0)
    make, model    camera make and model as text, or None
    exif_width, exif_height   picture size the EXIF block states, or None
    image_width, image_height picture size in the main image tag, or None
    info_message   a few plain lines for a pop-up ("" when there is nothing to say)
It never raises.
"""
import os
from types import SimpleNamespace
from typing import Optional, Any, Tuple, Dict

from ..exifread import process_file, DEFAULT_STOP_TAG

from ._compat import KTLogger


_log = KTLogger(__name__)



def _frac_to_float(s: str) -> Optional[float]:
    try:
        arr = str(s).split('/')
        if len(arr) == 1:
            val = float(s)
            return val
        elif len(arr) == 2:
            val = float(arr[0]) / float(arr[1])
            return val
    except (ValueError, ZeroDivisionError):
        pass
    return None


def _get_safe_exif_param_num(p: str, data: Dict) -> Optional[float]:
    if data is not None and p in data.keys():
        val = _frac_to_float(data[p].printable)
        _log.output(f'exif_param: {p}={val}')
        return val
    return None


def _get_safe_exif_param_str(p: str, data: Dict) -> Optional[str]:
    if data is not None and p in data.keys():
        return data[p]
    return None


def _get_exif_units(tag: float) -> str:
    if tag == 4.0:
        return 'mm'
    elif tag == 3.0:
        return 'cm'
    elif tag == 2.0:
        return 'inch'
    else:
        return str(-1.0)


def _get_units_scale_in_mm(exif_units: str) -> float:
    if exif_units == 'mm':
        return 1.0
    elif exif_units == 'cm':
        return 10.0
    elif exif_units == 'inch':
        return 25.4
    else:
        return 25.4


def _get_sensor_size(exif_size: float, exif_focal_res: float,
                     exif_units: str) -> float:
    wrong_result = -1.0
    try:
        if exif_size > 0.0 and exif_focal_res > 0.0:
            scale = _get_units_scale_in_mm(exif_units)
            return scale * float(exif_size) / float(exif_focal_res)
        else:
            return wrong_result
    except (TypeError, ValueError, ZeroDivisionError):
        return wrong_result


def _read_exif(filepath: str) -> Dict:
    status = False
    try:
        with open(str(filepath), 'rb') as img_file:
            data = process_file(img_file, stop_tag=DEFAULT_STOP_TAG,
                                details=True, strict=False,
                                debug=False)
            status = True

    except Exception:
        _log.error(f'{filepath} cannot be read for EXIF')
        data = None

    return {
        'filepath': os.path.basename(filepath),
        'exif_focal': _get_safe_exif_param_num('EXIF FocalLength', data),
        'exif_focal35mm': _get_safe_exif_param_num(
            'EXIF FocalLengthIn35mmFilm', data),
        'exif_focal_x_res': _get_safe_exif_param_num(
            'EXIF FocalPlaneXResolution', data),
        'exif_focal_y_res': _get_safe_exif_param_num(
            'EXIF FocalPlaneYResolution', data),
        'exif_width': _get_safe_exif_param_num('EXIF ExifImageWidth', data),
        'exif_length': _get_safe_exif_param_num('EXIF ExifImageLength', data),
        'image_width': _get_safe_exif_param_num('Image ImageWidth', data),
        'image_length': _get_safe_exif_param_num('Image ImageLength', data),
        'exif_units': _get_safe_exif_param_num(
            'EXIF FocalPlaneResolutionUnit', data),
        'image_orientation': _get_safe_exif_param_str(
            'Image Orientation', data),
        'exif_make': _get_safe_exif_param_str('Image Make', data),
        'exif_model': _get_safe_exif_param_str('Image Model', data),
        'status': status
    }


def _safe_parameter(data: Dict, name: str) -> float:
    if data[name] is not None:
        return data[name]
    else:
        return -1.0


def _orientation_to_index(data: Dict, name: str = 'image_orientation') -> int:
    param = str(_safe_parameter(data, name))
    orient_to_index = {
        'Horizontal (normal)': 0,
        'Mirrored horizontal': 0,
        'Rotated 180': 2,
        'Mirrored vertical': 1,
        'Mirrored horizontal then rotated 90 CCW': 0,
        'Rotated 90 CW': 1,
        'Mirrored horizontal then rotated 90 CW': 0,
        'Rotated 90 CCW': 3
    }
    if param not in orient_to_index.keys():
        return 0
    return orient_to_index[param]


def _sensor_size_by_focals(focal: float, focal35mm: float) -> Tuple[float, float]:
    w = -1.0
    h = -1.0
    if focal > 0 and focal35mm > 0:
        w = 36.0 * focal / focal35mm
        h = 24.0 * focal / focal35mm
    return w, h


def _init_exif_settings(exif: Any, data: Dict) -> None:
    exif.units = _get_exif_units(data['exif_units'])

    exif.image_width = _safe_parameter(data, 'image_width')
    exif.image_length = _safe_parameter(data, 'image_length')
    exif.exif_width = _safe_parameter(data, 'exif_width')
    exif.exif_length = _safe_parameter(data, 'exif_length')

    exif.focal = _safe_parameter(data, 'exif_focal')
    exif.focal35mm = _safe_parameter(data, 'exif_focal35mm')
    exif.focal_x_res = _safe_parameter(data, 'exif_focal_x_res')
    exif.focal_y_res = _safe_parameter(data, 'exif_focal_y_res')

    exif.orientation = _orientation_to_index(data)

    w, h = _sensor_size_by_focals(exif.focal, exif.focal35mm)
    if w > 0 and h > 0:
        exif.sensor_width = w
        exif.sensor_length = h
        return

    w = _get_sensor_size(exif.image_width, exif.focal_x_res, exif.units)
    if w > 0:
        exif.sensor_width = w
    else:
        exif.sensor_width = _get_sensor_size(exif.exif_width,
                                             exif.focal_x_res,
                                             exif.units)

    h = _get_sensor_size(exif.image_length, exif.focal_y_res, exif.units)
    if h > 0:
        exif.sensor_length = h
    else:
        exif.sensor_length = _get_sensor_size(exif.exif_length,
                                              exif.focal_y_res,
                                              exif.units)


def _none_if_negative(value: float) -> Optional[float]:
    return value if value is not None and value > 0 else None


def _info_message(focal: Optional[float], focal35mm: Optional[float], sensor_w: Optional[float],
                  sensor_h: Optional[float], make: Optional[str], model: Optional[str]) -> str:
    rows = []
    if focal:
        rows.append(f"Focal length: {focal:.2f} mm")
    if focal35mm:
        rows.append(f"35 mm equivalent: {focal35mm:.2f} mm")
    if sensor_w and sensor_h:
        rows.append(f"Sensor: {sensor_w:.2f} x {sensor_h:.2f} mm")
    elif sensor_w:
        rows.append(f"Sensor width: {sensor_w:.2f} mm")
    elif sensor_h:
        rows.append(f"Sensor height: {sensor_h:.2f} mm")
    if model:
        rows.append(f"Camera: {str(make) + ' ' if make else ''}{model}")
    return "\n".join(rows)


def _text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().strip("\x00").strip()
    return text or None


def read(path: str) -> Dict[str, Any]:
    """The EXIF facts of one picture file as a plain dictionary (see the top of this file); {} when there are none."""
    try:
        data = _read_exif(str(path))
        if not data.get("status"):
            return {}
        keys = [k for k, v in data.items() if k not in ("filepath", "status") and v is not None]
        if not keys:
            return {}
        exif = SimpleNamespace()
        _init_exif_settings(exif, data)
        focal = _none_if_negative(exif.focal)
        focal35 = _none_if_negative(exif.focal35mm)
        sensor_w = _none_if_negative(exif.sensor_width)
        sensor_h = _none_if_negative(exif.sensor_length)
        make = _text(data["exif_make"])
        model = _text(data["exif_model"])
        return {
            "focal": focal,
            "focal35mm": focal35,
            "sensor_width": sensor_w,
            "sensor_height": sensor_h,
            "orientation": int(exif.orientation),
            "make": make,
            "model": model,
            "exif_width": _none_if_negative(exif.exif_width),
            "exif_height": _none_if_negative(exif.exif_length),
            "image_width": _none_if_negative(exif.image_width),
            "image_height": _none_if_negative(exif.image_length),
            "info_message": _info_message(focal, focal35, sensor_w, sensor_h, make, model),
        }
    except Exception as err:
        _log.error(f"read: {err}")
        return {}
