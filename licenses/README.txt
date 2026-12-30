Licence texts for the work Face-Off carries or ships. They are copied into the extension zip by tools/release_stage.py.

GPL-3.0-or-later.txt        Face-Off itself, and the helper files taken from another GPL add-on (see CREDITS.md)
Apache-2.0.txt              the MediaPipe Face Landmarker model (faceoff/models/face_landmarker.task)
BSD-3-Clause-ExifRead.txt   the ExifRead library (faceoff/vendor/exifread/), with its own holders named
CC0-1.0.txt                 NOT HERE YET: the legal code of the default heads' licence. Waiting for the owner:
                            read it at creativecommons.org (reading only) and save it as licenses/CC0-1.0.txt.
                            tools/licence_audit.py reports it missing; a release build refuses without it.

Wheels (numpy, scipy, Pillow, mediapipe and so on) are not shipped in this version, so their licence files do not
travel; see CREDITS.md, "Software Face-Off relies on".
