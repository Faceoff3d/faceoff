# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
# Face-Off Character Creator: fit a head mesh to photos with pins.
# Copyright (C) 2026 Face-Off contributors. Free software under the GNU General Public License, version 3 or
# (at your option) any later version; see LICENSE in the top folder.

"""Face-Off's replacement for the logger class of the files in this folder (the original is `utils/kt_logging.py`
of the KeenTools add-on for Blender 2026.4.0; only the method names are the same, the code is written here).

The vendored files make a `KTLogger(__name__)` and call info, warning, debug, error, output and the colour
methods (red, green, yellow ...). Everything goes to Python's logging under the name "faceoff.vendor" and nothing
is printed unless the program turns that logger on. The original printed a line for every module it imported and
wrote colour codes into the text; this one does neither.
"""
import logging
from typing import List, Optional

_LOGGER = logging.getLogger("faceoff.vendor")
_module_names: List[str] = []


class KTLogger:
	def __init__(self, name, *, output: str = "debug", info_color: Optional[str] = None,
	             debug_color: Optional[str] = None, warning_color: Optional[str] = "yellow",
	             error_color: Optional[str] = "red"):
		self._name = str(name)
		_module_names.append(self._name)
		self.output = {"info": self.info, "warning": self.warning, "error": self.error}.get(output, self.debug)

	def _text(self, message) -> str:
		return f"{self._name}: {message}"

	def info(self, message: str) -> None:
		_LOGGER.info(self._text(message))

	def warning(self, message: str) -> None:
		_LOGGER.warning(self._text(message))

	def debug(self, message: str) -> None:
		_LOGGER.debug(self._text(message))

	def error(self, message: str) -> None:
		_LOGGER.error(self._text(message))

	def color(self, color: str, txt: str) -> str:
		"""The original wrapped the text in a colour code; here it comes back as it is."""
		return txt

	def gray(self, txt: str) -> None:
		self.output(txt)

	def red(self, txt: str) -> None:
		self.output(txt)

	def green(self, txt: str) -> None:
		self.output(txt)

	def yellow(self, txt: str) -> None:
		self.output(txt)

	def blue(self, txt: str) -> None:
		self.output(txt)

	def magenta(self, txt: str) -> None:
		self.output(txt)

	def cyan(self, txt: str) -> None:
		self.output(txt)

	def module_names(self) -> List[str]:
		return list(_module_names)
