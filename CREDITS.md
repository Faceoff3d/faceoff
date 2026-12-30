# Credits

Face-Off Character Creator is free software under the GNU General Public License, version 3 or later
(`LICENSE`). It uses the work below. Sources and licence evidence for every file are in `assets/ASSETS.md`; the
licence texts that travel inside the zip are in `licenses/`.

Face-Off's own files: Copyright (C) 2026 Face-Off contributors (SPDX line `GPL-3.0-or-later` on every source file).
The extension manifest names the copyright holder; **waiting for the owner** (see `plan/phase_11_release/OWNER_QUESTIONS.md`).

The licence of Face-Off covers the add-on, not the characters, textures or animations made with it. The default
heads are CC0 and ask for no credit.

## Assets shipped with Face-Off

| Work | By | Licence | Used for |
|---|---|---|---|
| MakeHuman base mesh, skins and eyebrows | Data Collection AB, Joel Palmius, Jonas Hauquier and the MakeHuman community | CC0 1.0 | The default male and female heads |
| MakeHuman eye pictures (`brownlight_eye.png`, `grey_eye.png`) | the same | CC0 1.0 | The white and the iris fibres of Face-Off's eyes (`sclera.png`, `iris_detail.png`). The eyelashes are Face-Off's own, drawn by `faceoff/eye_details.py` |
| MakeHuman modelling targets (head, chin, nose, mouth, eyes, eyebrows, cheeks, forehead, ears, and the age, weight, muscle and proportions macros) | the same | CC0 1.0 | The starting-shape sliders of the default heads and Guess from photos (`start_targets_*.npz`, `start_targets.json`) |
| Faceunits 01 (ARKit face shapes for the MakeHuman mesh) | Mika Suominen | CC0 | The 52 face shape keys on the default heads |
| MediaPipe Face Landmarker | Google | Apache License 2.0 | Finding face points and expression scores in photos |

## Software Face-Off relies on (not shipped)

Nothing in this table is inside the zip: it runs in the system Python (Face-Off checks it with **Check requirements**).
Versions are the ones the add-on was developed and tested with on 2 December 2026, read with `importlib.metadata`.
If wheels are ever bundled, each wheel's own licence files must travel with it (`licenses/wheels/`).

| Software | Version | Licence | Used for |
|---|---|---|---|
| Blender | 5.0.1 | GPL-3.0-or-later | The host application |
| MPFB, the MakeHuman Plugin For Blender, by Joel Palmius and contributors | 2.0.18 | GPL-3.0-or-later | Building the default heads (`tools/build_default_heads.py`) and their starting-shape data (`tools/build_start_targets.py`); not needed to use them |
| MediaPipe Python package, by Google | 1.2.2 | Apache-2.0 | Running the face model |
| NumPy | 2.5.4 | BSD-3-Clause (and 0BSD, MIT, Zlib, CC0-1.0 parts) | The solver and the texture bake |
| SciPy | 1.18.1 | BSD-3-Clause | Texture clean-up (skin masks, gap fill) |
| Pillow | 12.2.0 | MIT-CMU | Reading and writing pictures |
| OpenCV (opencv-contrib-python) | 5.0.0.93 | Apache-2.0 (its wheel also holds LGPL-2.1 video code: check before bundling) | Webcam and video features; also pulled in by MediaPipe |

## Code taken from other projects (inside `faceoff/vendor/`)

Brought in on 1 December 2026 (plan task P0-07). Every file keeps its original copyright and licence header
unchanged; under it a short note says where the file came from and what Face-Off changed.

### From the KeenTools add-on for Blender, version 2026.4.0 (GPL-3.0-or-later, copyright KeenTools)

Only its open Python layer was used. Its compiled core library has not been opened, copied, loaded or imitated, and
nothing here calls it. The original paths are inside the `keentools/` folder of the 2026.4.0 download. The files
are in `faceoff/vendor/kt_gpl/`. **Only `exif_info.py` is used** (with `_compat.py` and the two `__init__.py` files); the other
fourteen stay in the repository, are listed here, and are left out of the release zip until something imports them
(`tools/release_stage.py`, list `KT_GPL_SHIPPED`; `tools/licence_audit.py` checks that no shipped file imports one that is left out).

| Face-Off file | Original path | Copied or adapted | Header years |
|---|---|---|---|
| `gpu_shaders.py` | `utils/gpu_shaders.py` | copied, logger import changed | 2019-2023 |
| `base_shaders.py` | `utils/base_shaders.py` | copied, logger import changed | 2019-2022 |
| `gpu_control.py` | `utils/gpu_control.py` | copied, no code change | 2019-2023 |
| `viewport_state.py` | `utils/viewport_state.py` | copied, logger import changed, property group renamed `FACEOFF_ViewportStateItem` | 2019-2023 |
| `localview.py` | `utils/localview.py` | copied, logger import changed | 2019-2022 |
| `screen_text.py` | `utils/screen_text.py` | copied, logger import changed, default help text replaced by Face-Off wording | 2022 |
| `timer.py` | `utils/timer.py` | copied, logger import changed | 2019 |
| `ui_redraw.py` | `utils/ui_redraw.py` | copied, four functions that manage the other add-on's own entries removed | 2019 |
| `fake_context.py` | `utils/fake_context.py` | copied, no code change | 2019 |
| `fcurve_operations.py` | `utils/fcurve_operations.py` | copied, one import path changed | 2022 |
| `formatting.py` | `preferences/formatting.py` | copied, no code change | 2019 |
| `bpy_common.py` | `utils/bpy_common.py` | adapted: cut down to the functions the files above call, settings import removed | 2019-2022 |
| `version.py` | `utils/version.py` | adapted: version flags kept, two environment switches removed | 2019-2023 |
| `coords.py` | `utils/coords.py` | adapted: area, camera-frame, image-space and projection helpers kept, functions needing the core removed | 2019 |
| `exif_info.py` | `facebuilder/utils/exif_reader.py` | adapted: the EXIF-reading part kept, new `read(path)` and Face-Off message wording added | 2019 |

Written by Face-Off, not taken: `faceoff/vendor/kt_gpl/_compat.py` (a small logger class with the same method names
as the original's, on Python `logging`) and the two `__init__.py` files.

### ExifRead 2.1.2 (BSD 3-clause)

| Face-Off folder | Original path | By | Licence |
|---|---|---|---|
| `faceoff/vendor/exifread/` (13 files, copied unchanged) and `LICENSE.txt` | `blender_independent_packages/exifread/` in the KeenTools download, which bundles it | Gene Cash (2002-2007), Ianaré Sévi and contributors (2007-2015) | BSD 3-clause; the licence file is kept next to the code |

## Design reference

The rest of the open Python layer of the KeenTools add-on was read to learn how a pin-based head fit is organised;
nothing else has been copied from it. Modules planned for later reuse are listed in
`plan/00_overview/licence_and_reuse.md` and `docs/keentools_reuse.md` (1 December 2026); when one is brought in, its
header stays on the file and it gets a line above. Face-Off's interface never uses that add-on's name or its
products' names.

<!-- phase7-hair:start -->
## Phase 7 hair: styles that need credit

These authors' hair styles are CC-BY 4.0: Face-Off and any game that ships one of them must name the author.
CC0 styles (the rest of the hair library) ask for no credit; they are listed in `assets/ASSETS.md`.

| Work | By | Licence | Used for |
|---|---|---|---|
| Hair styles: culturalibre_hair_01, culturalibre_hair_02, culturalibre_hair_13, culturalibre_hair_14, culturalibre_hair_17, culturalibre_hair_18, culturalibre_dal_moustache | culturalibre | CC-BY 4.0 | The hair library (7 styles) |
| Hair styles: elvs_reverse_french_braid_bun, elvs_50s_updo, elvs_adrienne_hair, elvs_ashley_may_hair, elvs_braided_rows, elvs_braid_bun, elvs_daisy_hair, elvs_grump_hair, elvs_hazel_hair, elvs_inverted_curly_bob, elvs_island_princess_hair, elvs_katherine_hair, elvs_keylth_hair, elvs_lady_hippy_hair, elvs_lara_hair, elvs_maxwell_hair, elvs_micky_afro, elvs_short_daisy_hair, elvs_short_side_do, elvs_that_80s_babe_hair, elvs_wavy_bob, elvs_witchy_lil_bob, elvs_scruffy_beard1 | Elvaerwyn | CC-BY 4.0 | The hair library (23 styles) |
| Hair styles: grinsegold_full_beard, grinsegold_moustache | grinsegold | CC-BY 4.0 | The hair library (2 styles) |
| Hair styles: o4saken_long01, o4saken_chinesebob01, o4saken_curly01, punkduck_alpha7_curly, punkduck_alpha7_curly2, punkduck_alpha7_long, punkduck_alpha7_long2 | punkduck | CC-BY 4.0 | The hair library (7 styles) |
| Hair styles: afro_hair_ponytail, afro_ponytail_slick_down, moustace_light, moustache_thick, goatee, goatee_long, beard, mutton_chops, two_briaded_cornrows_male, two_braided_cornrows_female, low_taper_fade, dreads_with_taper_fade, short_hair_b, low_taper_fade_v2 | WojackOWL | CC-BY 4.0 | The hair library (14 styles) |
<!-- phase7-hair:end -->

- Face bone points and skin weights (`faceoff/data/face_rig/`): MakeHuman / MPFB 2.0.18, `weights.mixamo_unity.json`, CC0.
