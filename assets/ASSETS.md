# Asset manifest

Every file in this repository that is not Face-Off's own source code or text has a row here, wherever it
lives (today in `faceoff/models/` and `faceoff/data/eyes/`). Add the row in the same commit that adds the file.
Allowed licences are listed in `plan/00_overview/conventions.md`, rule 2.

Last checked: 23 December 2026.

## Files in the repository

| Path | What it is | Source | Author | Licence | Date added | Changes made | SHA-256 |
|---|---|---|---|---|---|---|---|
| `faceoff/models/default_head_male.blend` | Default male head: head and neck mesh with UVs, 52 ARKit shape keys and the lid snap `FaceOff_EyeSeat`; eyebrows; Face-Off's own eyes (two eyeballs, two socket linings, two lid margins, lashes, two eye shadow shells); packed pictures (skin, eyebrow, the eye maps listed below, and the lash picture, which `faceoff/eye_details.py` draws itself) | Built by `tools/build_default_heads.py` from the MakeHuman parts listed below; the eyes by `faceoff/eyes.py` and `faceoff/eye_details.py` | MakeHuman project (see below); eyes and assembly by Face-Off | CC0 1.0 (every MakeHuman part); the eye meshes are Face-Off's own (GPL-3.0-or-later with the repository) | 1 December 2026; eyes replaced 2 December 2026 (P9-01, P9-05), then again that day with Face-Off's own lashes in place of MakeHuman's; eyes rebuilt 14 December 2026 (softer lashes, matte lid edges, lids that stop when shut) | Body cut 0.32 m below the top of the head; mouth and nose cavities removed; materials replaced; objects renamed `FaceOff_Head*`; MakeHuman's low-poly eyes left out; lids laid on the new eyeballs (a shape key, at most 2.8 mm) | `f338967f3fba2f92429ece0c013907b00c3612ed956e9a94ed3db1b0d53346d4` |
| `faceoff/models/default_head_female.blend` | Default female head, same contents | As above | As above | As above | As above | As above | `734aac358d387f4654e233f0421e3aa2fbc1e2e2346b0873f5b1dab30d54b38b` |
| `faceoff/models/default_body_male.blend` | Default male body: MakeHuman hm08 body, `game_engine` skeleton and skin weights, the default head's skin picture | Built by `tools/build_default_bodies.py` with MPFB | MakeHuman project | CC0 1.0 | 14 December 2026 | Helpers removed; at most 4 weights a vertex | `da194652b9d3b651c6cb822a1957919c588a865e8c3867230a24ddc327a7de3e` |
| `faceoff/models/body_male.npz` | Rest shape, bone ends and slider differences of the male body; head-to-body vertex map | As above, from MakeHuman targets | MakeHuman project | CC0 1.0 | 14 December 2026 | Stored as differences | `ced9a3595e0ebca90ed00941094c0b7096ea2b8e733fd4b83fa2c2c723c636ae` |
| `faceoff/models/default_body_female.blend` | Default female body: MakeHuman hm08 body, `game_engine` skeleton and skin weights, the default head's skin picture | Built by `tools/build_default_bodies.py` with MPFB | MakeHuman project | CC0 1.0 | 14 December 2026 | Helpers removed; at most 4 weights a vertex | `ac5140f34a7f31ec30d920732632157f7949ac3b55cd808db63e8e92848916c7` |
| `faceoff/models/body_female.npz` | Rest shape, bone ends and slider differences of the female body; head-to-body vertex map | As above, from MakeHuman targets | MakeHuman project | CC0 1.0 | 14 December 2026 | Stored as differences | `c709f75dfbfe7786c5ff0d480c7e845af0b7c27d941478d0e8606bae4a06c7e1` |
| `faceoff/models/start_targets_male.npz` | Starting-shape data of the default male head (P2-05): for each of 45 sliders the head vertices it moves and how far, 83 slider sides (numpy arrays, compressed) | Built by `tools/build_start_targets.py` from MakeHuman's modelling targets as shipped with MPFB 2.0.18 (`mpfb/data/targets/`: `head`, `chin`, `nose`, `mouth`, `eyes`, `eyebrows`, `cheek`, `forehead`, `ears`, and the `macrodetails` targets through MPFB for Age, Weight, Muscle and Proportions); the files each slider is made of are named in `start_targets.json` | MakeHuman project (Data Collection AB, Joel Palmius, Jonas Hauquier and the MakeHuman community); read at the head's vertices by Face-Off | CC0 1.0 (see "Starting-shape targets" below) | 2 December 2026 (P2-05) | Each target read at the 3,384 vertices the head keeps of MakeHuman's 19,158 (matched by position, furthest 0.00012 mm); left and right targets added into one slider; for the four body controls the head's mean move taken out; moves under 0.002 mm dropped; float32 | `a61b362c051e6dd834c4008e7808525a3226eea10ab23c239e3a4f1898cd2002` |
| `faceoff/models/start_targets_female.npz` | The same for the default female head (3,443 vertices) | As above | As above | CC0 1.0 | 2 December 2026 (P2-05) | As above | `133b4796fd963e628f5a207dd72501f52501a7edd6cf74f75344264384e20a54` |
| `faceoff/models/start_targets.json` | The starting-shape sliders: name, label, group, range, shown in the panel or reached only by Guess from photos, the MakeHuman target files of each side; per head the vertex count and the mapping error. Text | Written by `tools/build_start_targets.py` (the labels, groups and ranges are Face-Off's own; the target names are MakeHuman's) | Face-Off; target names by the MakeHuman project | CC0 1.0 for what comes from MakeHuman; the rest GPL-3.0-or-later with the repository | 2 December 2026 (P2-05) | None | `1c202b0eb136ab452c47a1c34e733b942616d98e61eee247aa8e0c88bea5ab5e` |
| `faceoff/data/eyes/sclera.png` | The white of the eye with its veins, 512 x 512, laid out for the eyeball's front-projection UVs | Made by `tools/make_eye_maps.py` from `eyes/materials/brownlight_eye.png` in the MPFB data (MakeHuman system assets) | MakeHuman project (Data Collection AB, Joel Palmius, Jonas Hauquier); derived by Face-Off | CC0 1.0 | 2 December 2026 (P9-02) | One painted eyeball cropped, the iris painted out (each direction filled from the ring just outside it), resampled, brightened so the median is about sRGB (200, 195, 188) | `7fbcacad96731871d4cbb2b7c4e4cc3095bbaf1a655d96c580639cd53aef4075` |
| `faceoff/data/eyes/iris_detail.png` | Iris fibres, grey, 512 x 128, unwrapped to polar (across: angle; up: pupil edge to limbus) | Made by `tools/make_eye_maps.py` from `eyes/materials/grey_eye.png` in the MPFB data | As above | CC0 1.0 | 2 December 2026 (P9-02) | Unwrapped; every ring's mean brought to mid grey so only the fibres remain; contrast raised | `f29c57a3869ddb0368991361c1d7b41a095b38ebb896cb3f8e6205c17f533761` |
| `faceoff/data/eyes/thumbs/*.png` | Nine 96 x 96 thumbnails of the eye colours (eight presets and Custom) | Rendered by `tools/make_eye_thumbs.py`: Face-Off's own eyeball and eye material | Face-Off | GPL-3.0-or-later with the repository (our own renders; they show the two maps above, which are CC0) | 2 December 2026 (P9-03) | None | |
| `faceoff/data/eyes/eye_presets.json`, `eye_limits.json` | The eye colour presets and the look limits. Text | Written for Face-Off (the numbers are our own; the limits were measured on the default heads) | Face-Off | GPL-3.0-or-later with the repository | 2 December 2026 (P9-03, P9-04) | None | eye_presets.json: `6aa8718633ce90c20bff76253f5175bf20f90d56e3d05c46c1c20e2d4f2f6815`; eye_limits.json: `b507788f23dd7fd946cfa1aa7c20a38c757ff08229d4945d3223183e9c183d1f` |
| `faceoff/data/hair/*/mesh.npz`, `faceoff/data/hair/*/bind_male.npz`, `faceoff/data/hair/*/bind_female.npz`, `faceoff/data/hair/*/textures/*.png` | The hair library (P7-02): for each of 114 styles (73 scalp, 15 facial hair, 26 eyebrows) the mesh, its binding to the male and the female default head, and the strand and colour pictures (at most 1024 px) | MakeHuman community assets (hair, facial hair and eyebrow packs, <https://static.makehumancommunity.org/assets.html>), fetched by `tools/fetch_hair_sources.py`; each style's licence is in its `hair.json` and in `incoming/hair_sources/licences.csv` | The authors named per style in the section "Phase 7 hair (P7-01)" below | CC0 1.0 or CC-BY, per style (61 CC0, 53 CC-BY; the stricter licence of a style's pages wins) | 2 December 2026 (P7-02) | Built by `tools/build_hair_library.py`: mesh re-bound to Face-Off's two heads, textures reduced to 1024 px, a greyscale strand picture split from the colour | |
| `faceoff/data/hair/*/thumb.png` | One thumbnail per hair style | Rendered by `tools/render_hair_thumbs.py` on the male default head | Face-Off | GPL-3.0-or-later with the repository (our own renders of the styles above) | 2 December 2026 (P7-02) | None | |
| `faceoff/data/hair/*/lods.npz`, `faceoff/data/hair/*/textures/ps2/*.png`, `faceoff/data/hair/shell.png` | Game-ready levels of every hair style (P7-06): the ranking of the style's pieces (LOD0 and LOD1 are cuts of it), the LOD2 shell with its bindings per quality preset, the 512 px pictures of the PS2 preset, and one flat 8 x 8 picture that every shell uses | Made by `tools/build_hair_lods.py` from the library's own meshes and pictures (above) | Face-Off, derived from the styles above | The licence of the style each was made from (CC0 or CC-BY); `shell.png` is GPL-3.0-or-later with the repository | 2 December 2026 (P7-06) | Pieces ranked by how much of the outline they cover; shell = outermost hair seen from the head centre on a coarse grid; pictures reduced with Lanczos, premultiplied | |
| `faceoff/data/hair/head_male.npz` | The male default head's positions and triangles, the reference that hair fitting lays on heads that are not MakeHuman meshes (P7-03) | Cut by `tools/build_hair_library.py` from Face-Off's own default male head | Face-Off, from MakeHuman's base mesh | CC0 1.0 (the base mesh, see "Base mesh" below) | 2 December 2026 (P7-03) | Positions and triangles only, float32 | `28934be05b2008b9aac4d3a1e1d4d111dae2c19f0c809f1006f77056c6bb1cbe` |
| `faceoff/data/hair/regions.npz` | Both default heads' positions, triangles, faces, UVs and MakeHuman indices, so Face-Off's own hair rules run without Blender (P7-07) | Cut by `tools/export_head_regions.py` from Face-Off's own default heads | Face-Off, from MakeHuman's base mesh | CC0 1.0 (the base mesh, see "Base mesh" below) | 2 December 2026 (P7-07) | float32 positions and UVs, int32 indices | `865d870640f77d05c771ca556cbc2aa4ffc718a90c6d015b7b12b5c258737784` |
| `faceoff/data/hair/fo_*/` (9 scalp styles: buzz cuts, fades, taper, receding and grey buzz, 360 waves) | Face-Off's own hair styles (P7-07): a shell of the head's own faces with a picture drawn by rule (hairline, fade, density, seed), their bindings, levels of detail and thumbnails | Made by `tools/build_hair_originals.py` with `faceoff/hair_scalp.py`; each manifest's `generator` block holds the rules | Face-Off | CC0 1.0 (proposal in the task file; the owner has not yet chosen between CC0 and GPL) | 2 December 2026 (P7-07), remade 14 December 2026 | No third-party picture or mesh is used: the pictures are computed, the mesh is cut from the default head | |
| `faceoff/data/hair/fo_big_afro/`, `fo_twists/`, `fo_locs/`, `fo_box_braids/`, `fo_cornrows/`, `fo_curly_medium/`, `fo_curly_bob/`, `fo_top_knot/`, `fo_low_bun/` (9 styles) | Face-Off's own hair styles for the common cuts the free sources lack: a round afro, twists, locs, box braids, cornrows, curls, a top knot and a low bun; an under-layer plus curls, ribbons or tubes, their pictures, bindings, levels of detail and thumbnails | Made by `tools/build_hair_originals.py` with `faceoff/hair_locks.py` (and `faceoff/hair_grow.py`, `faceoff/hair_scalp.py`); each manifest's `generator` block holds the rules | Face-Off | CC0 1.0 (proposal in the task file; the owner has not yet chosen between CC0 and GPL) | 14 December 2026 (P7-07) | No third-party picture, mesh or node group is used: shapes and pictures are computed from the rules and the seed | |
| `faceoff/data/hair/fo_crew_cut/`, `fo_side_part/`, `fo_slick_back/`, `fo_undercut/`, `fo_short_curly/`, `fo_short_coily/`, `fo_textured_crop/` (7 grown styles) | Face-Off's own grown hair styles (P7-07): an under-layer shell plus hair cards grown by rule, their 8 strand pictures (drawn by rule into the free part of the picture), bindings, levels of detail and thumbnails | Made by `tools/build_hair_originals.py` with `faceoff/hair_grow.py` (and `faceoff/hair_scalp.py` for the under-layer); each manifest's `generator` block holds the rules | Face-Off | CC0 1.0 (proposal in the task file; the owner has not yet chosen between CC0 and GPL) | 2 December 2026 (P7-07) | No third-party picture, mesh or node group is used: strands, cards and pictures are computed from the rules and the seed | |
| `faceoff/data/face_rig/*.npz`, `faceoff/data/face_skeleton.json`, `faceoff/data/arkit_bone_map.json` | Face bones (Phase 8): bone end points and skin weights of both default heads, the bone list and the jaw and lid angles | Built by `tools/build_face_rig_data.py` and `tools/measure_arkit_bones.py` from MakeHuman's base mesh and MPFB 2.0.18's `weights.mixamo_unity.json` (<https://extensions.blender.org/add-ons/mpfb/>) | MakeHuman project; derived by Face-Off | CC0 1.0 | 2 December 2026 (P8) | Weights mapped to the head vertices, jaw and lids given their share before the head | |
| `faceoff/models/face_landmarker.task` | MediaPipe Face Landmarker bundle (float16): `face_detector.tflite`, `face_landmarks_detector.tflite`, `face_blendshapes.tflite`, `geometry_pipeline_metadata_landmarks.binarypb` | Google MediaPipe Solutions. Listed on <https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker>, which links the bundle at <https://huggingface.co/litert-community/MediaPipe-FaceLandmarker> | Google (model card authors below) | Apache License 2.0 | 30 November 2026 | None (byte-identical: the SHA-256 equals the one shown for the published file) | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| `faceoff/models/Apache-2.0.txt` | Text of the Apache License 2.0, shipped beside the model as that licence requires | Copied from Blender 5.0.1's `license/spdx/Apache-2.0.txt` | Apache Software Foundation | Licence text | 1 December 2026 | None | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |
| `LICENSE` | Text of the GNU General Public License, version 3 | Copied from Blender 5.0.1's `license/spdx/GPL-3.0-or-later.txt` | Free Software Foundation | Licence text, verbatim copies allowed | 1 December 2026 | None | `8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903` |
| `licenses/*.txt` | Copies of the licence texts that travel in the zip: GPL-3.0-or-later, Apache-2.0, ExifRead's BSD-3-Clause (its own file). `CC0-1.0.txt` is the legal code from creativecommons.org, saved 30 December 2026 | Copies of `LICENSE`, `faceoff/models/Apache-2.0.txt` and `faceoff/vendor/exifread/LICENSE.txt` | Free Software Foundation, Apache Software Foundation, Gene Cash and Ianaré Sévi | Licence text | 2 December 2026 | None | |

## Head resolutions (P1-01)

No new files: low and high poly are modifiers on the mid mesh (Decimate 0.25 with X symmetry for low, one Subdivision Surface level for high), so every pin, shape key and the fit stay valid. Vertex counts measured on 2 December 2026:

| Head | Low | Mid (fitted) | High |
|---|---|---|---|
| Male | 891 | 3,384 | 13,350 |
| Female | 906 | 3,443 | 13,584 |

Not built: a hand-made low head cut from MPFB's `proxy741`. Held, see `docs/head.md`.

## Parts inside the default heads

All were read from the owner's MPFB 2.0.18 installation on 1 December 2026. "Header" means the comment at the
top of the named file.

| Part | File in the MPFB data | Author | Licence | How it was verified |
|---|---|---|---|---|
| Base mesh | `mpfb/data/3dobjs/base.obj` (shipped with MPFB, <https://github.com/makehumancommunity/mpfb2>) | Data Collection AB, Joel Palmius, Jonas Hauquier (MakeHuman) | CC0 1.0 | Header (quoted below) |
| Skin, male | `skins/young_caucasian_male/young_caucasian_male.mhmat` and its diffuse picture | same | CC0 1.0 | Header |
| Skin, female | `skins/young_caucasian_female/young_caucasian_female.mhmat` and its diffuse picture | same | CC0 1.0 | Header |
| Eye maps (not the eye mesh: the eyeballs are Face-Off's own since 2 December 2026) | `eyes/materials/brownlight_eye.png`, `grey_eye.png` (and `brownlight.mhmat`, `grey.mhmat` beside them) | same | CC0 1.0 | Headers of the `.mhmat` files; `packs/makehuman_system_assets.json` lists every eye item as CC0 |
| Eyebrows | `eyebrows/eyebrow001/eyebrow001.mhclo` (male), `eyebrows/eyebrow010/eyebrow010.mhclo` (female) and their pictures | same | CC0 1.0 | Headers |
| 52 ARKit face shapes | `targets/faceunits/*.target` (asset pack "Faceunits 01") | Mika Suominen | CC0 | `packs/faceunits01.json`: all 52 entries carry `"license": "CC0"` |

The skins, eyes and eyebrows come from the MakeHuman system assets pack and the face shapes from the Faceunits 01
pack, both installed through MPFB from the MakeHuman community's asset packs. The download pages were not
re-read for this manifest; the licences above come from the installed files themselves.

Header text shared by the MakeHuman files:

> This asset was explicitly released as CC0 in september 2020. [...] The copyright holders at the point of the
> release to CC0 were: Copyright (C) 2020 Data Collection AB, https://www.datacollection.se; Copyright (C) 2020
> Joel Palmius; Copyright (C) 2020 Jonas Hauquier

## Starting-shape targets (P2-05): licence evidence

Read on 2 December 2026 from the owner's MPFB 2.0.18 installation (`mpfb/data/targets/`, 1,258 `.target.gz` files
besides the Faceunits pack; nothing was downloaded and nothing in the installation was changed).

| Sliders | Target files | Licence | How it was verified |
|---|---|---|---|
| The 41 face sliders | `head/`, `chin/`, `nose/`, `mouth/`, `eyes/`, `eyebrows/`, `cheek/`, `forehead/`, `ears/` (`ear-scale` and `ear-trans` only): 91 files, listed per slider in `start_targets.json` | CC0 1.0 | See below |
| Age, Weight, Muscle, Proportions | `macrodetails/` (`universal-*`, the three `<race>-<gender>-<age>` sets, `proportions/`), mixed by MPFB exactly as for the default heads, with one control moved to each end | CC0 1.0 | See below |

The `.target.gz` files as MPFB ships them are bare number lists: **they carry no header of their own**, unlike the
base mesh, the skins and the `.mhclo` files. That they are CC0 rests on the MakeHuman project's own release: the
header of `mpfb/data/3dobjs/base.obj` in the same installation ("This asset was explicitly released as CC0 in
september 2020", quoted above), and MakeHuman's statement that the assets included with MakeHuman, its targets
among them, are CC0 from version 1.1 on. The MPFB add-on's manifest names GPL-3.0-or-later for the add-on itself
(its code); MPFB only runs at build time and none of its code is shipped. **Not re-read online for this
manifest** (nothing was fetched): before a public release, check the licence file of the MPFB repository
(<https://github.com/makehumancommunity/mpfb2>) once and note the date here.

## MediaPipe Face Landmarker: licence evidence

Read on 1 December 2026 from Google's three model cards for the models inside the bundle
(PDFs under `https://storage.googleapis.com/mediapipe-assets/`). Each card says, under "LICENSED UNDER":

> Apache License, Version 2.0

| Model in the bundle | Model card | Authors on the card | Card date |
|---|---|---|---|
| `face_detector.tflite` | MediaPipe BlazeFace Model Card (Short Range) | Valentin Bazarevsky; card by Yury Kartynnik and Artsiom Ablavatski (Google) | 9 June 2021 |
| `face_landmarks_detector.tflite` | Model Card MediaPipe Face Mesh V2 | Geng Yan, Ivan Grishchenko (Google) | 15 September 2022 |
| `face_blendshapes.tflite` | Model Card Blendshape V2 | Ivan Grishchenko, Geng Yan, Andrei Zanfir, Eduard Gabriel Bazavan (Google) | 11 November 2022 |

The MediaPipe source repository (<https://github.com/google-ai-edge/mediapipe>) is also under the Apache License,
Version 2.0. The Hugging Face page that Google's documentation links carries the tag `apache-2.0`.

## Never in this repository

Anyone's photos, or a working session folder made from them.

<!-- phase7-hair:start -->
## Phase 7 hair (P7-01)

Hair styles fetched on 2 December 2026 into `incoming/hair_sources/` (not in the repository and not in the zip yet:
P7-02 builds the library from them). Each is a MakeHuman `.mhclo` + `.obj` + `.mhmat` for the hm08 base mesh.
The licence is the stricter of the file's own line, the pack page and the repository index; the evidence is in
`incoming/hair_sources/licences.csv` and the tags are in `incoming/hair_sources/inventory.csv`. CC-BY styles need
credit in Face-Off and in each game (see `CREDITS.md`). The 10 MakeHuman system styles and 12 system eyebrows are
used in place from the MPFB install, not copied.

| Style | What it is | Source | Author | Licence | Date added | Changes made |
|---|---|---|---|---|---|---|
| afro01 | scalp: Afro, short, afro, 2192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| bob01 | scalp: Bob 01, short, bob, 8474 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| bob02 | scalp: Bob 02, short, bob, 2248 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| braid01 | scalp: Braid, long, braids, 5518 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| long01 | scalp: Long 01, long, straight, 4108 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| ponytail01 | scalp: Ponytail, long, ponytail, 5352 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| short01 | scalp: Short 01, short, wavy, 3678 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| short02 | scalp: Short 02, short, wavy, 3344 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| short03 | scalp: Short 03, short, straight, 1922 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| short04 | scalp: Short 04, short, straight, 1050 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| eyebrow001 | brows: Eyebrow 01, medium, straight, 192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| eyebrow002 | brows: Eyebrow 02, medium, straight, 192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| eyebrow003 | brows: Eyebrow 03, medium, straight, 192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| eyebrow004 | brows: Eyebrow 04, medium, straight, 192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| eyebrow005 | brows: Eyebrow 05, medium, straight, 192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| eyebrow006 | brows: Eyebrow 06, medium, straight, 192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| eyebrow007 | brows: Eyebrow 07, medium, straight, 192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| eyebrow008 | brows: Eyebrow 08, medium, straight, 192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| eyebrow009 | brows: Eyebrow 09, medium, straight, 192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| eyebrow010 | brows: Eyebrow 10, medium, straight, 192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| eyebrow011 | brows: Eyebrow 11, medium, straight, 192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| eyebrow012 | brows: Eyebrow 12, medium, straight, 192 triangles | <https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html> | MakeHuman project | CC0 | 2 December 2026 | None (original files) |
| cortu_shaggy_green_hair | scalp: Shaggy long, medium, straight, 1284 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | Cortu | CC0 | 2 December 2026 | None (original files) |
| cortu_short_messy_hair | scalp: Short messy, short, wavy, 1092 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | Cortu | CC0 | 2 December 2026 | None (original files) |
| cortu_straight_bangs | scalp: Straight with bangs, medium, straight, 1128 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | Cortu | CC0 | 2 December 2026 | None (original files) |
| cortu_strawberry_cloud_hair | scalp: Strawberry cloud, medium, wavy, 576 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | Cortu | CC0 | 2 December 2026 | None (original files) |
| culturalibre_hair_01 | scalp: Long straight (fhair01), long, straight, 4228 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | culturalibre | CC-BY | 2 December 2026 | None (original files) |
| culturalibre_hair_02 | scalp: Short fluffy (mhair02), short, wavy, 3460 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | culturalibre | CC-BY | 2 December 2026 | None (original files) |
| culturalibre_hair_05 | scalp: Short layered, short, wavy, 4948 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | culturalibre | CC0 | 2 December 2026 | None (original files) |
| culturalibre_hair_06 | scalp: Short layered pink, short, straight, 14688 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | culturalibre | CC0 | 2 December 2026 | None (original files) |
| elvs_double_mh_braid | scalp: Double braid, long, braids, 9866 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | Elvaerwyn | CC0 | 2 December 2026 | None (original files) |
| elvs_french_braid_variation | scalp: French braid, long, braids, 8152 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | Elvaerwyn | CC0 | 2 December 2026 | None (original files) |
| elvs_reverse_french_braid_bun | scalp: Reverse French braid bun, medium, bun, 7622 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_unkempt_french_braid | scalp: Unkempt French braid, long, braids, 8200 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | Elvaerwyn | CC0 | 2 December 2026 | None (original files) |
| faydaen_hair_1 | scalp: Messy long, long, wavy, 836 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | faydaen | CC0 | 2 December 2026 | None (original files) |
| littleright_bobcut_hair | scalp: Bob cut, short, bob, 2692 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | littleright | CC0 | 2 December 2026 | None (original files) |
| o4saken_long01 | scalp: Long loose, long, wavy, 13268 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | punkduck | CC-BY | 2 December 2026 | None (original files) |
| rehmanpolanski_hair_bun_brown | scalp: Bun, medium, bun, 4432 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | Rehman Polanski | CC0 | 2 December 2026 | None (original files) |
| sonntag78_blond_with_headband | scalp: Blonde with headband, medium, wavy, 2054 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | sonntag78 | CC0 | 2 December 2026 | None (original files) |
| sonntag78_junglebook_hair | scalp: Bowl cut, medium, straight, 8576 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | sonntag78 | CC0 | 2 December 2026 | None (original files) |
| toigo_blunt_bob | scalp: Blunt bob, short, bob, 2858 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | MargaretToigo | CC0 | 2 December 2026 | None (original files) |
| toigo_blunt_bob_with_bangs | scalp: Blunt bob with bangs, short, bob, 4976 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | MargaretToigo | CC0 | 2 December 2026 | None (original files) |
| toigo_curled_under_bob | scalp: Curled-under bob, short, bob, 2852 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | MargaretToigo | CC0 | 2 December 2026 | None (original files) |
| toigo_curled_under_bob_with_bangs | scalp: Curled-under bob with bangs, short, bob, 4976 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | MargaretToigo | CC0 | 2 December 2026 | None (original files) |
| toigo_inverted_bob | scalp: Inverted bob, short, bob, 2856 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | MargaretToigo | CC0 | 2 December 2026 | None (original files) |
| toigo_inverted_bob_with_bangs | scalp: Inverted bob with bangs, short, bob, 4996 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair01.html> | MargaretToigo | CC0 | 2 December 2026 | None (original files) |
| elvs_50s_updo | scalp: 50s updo, medium, updo, 2677 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_adrienne_hair | scalp: Adrienne, long, wavy, 9381 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_ashley_may_hair | scalp: Ashley May, medium, wavy, 8467 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_braided_rows | scalp: Braided rows with beads, medium, cornrows, 40928 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_braid_bun | scalp: Woven bun, medium, bun, 21016 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_daisy_hair | scalp: Daisy, long, straight, 6639 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_grump_hair | scalp: Swept back, short, straight, 12332 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_hazel_hair | scalp: Hazel, long, wavy, 4181 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_inverted_curly_bob | scalp: Inverted curly bob, short, bob, 2980 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_island_princess_hair | scalp: Island princess, long, straight, 8954 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_katherine_hair | scalp: Katherine, medium, straight, 5041 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_keylth_hair | scalp: Keylth, medium, straight, 4334 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_lady_hippy_hair | scalp: Hippy, long, straight, 5020 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_lara_hair | scalp: Long braid, long, braids, 27816 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_maxwell_hair | scalp: Maxwell, short, wavy, 1468 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_micky_afro | scalp: Afro puffs, short, afro, 1675 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_short_daisy_hair | scalp: Short Daisy, short, straight, 3571 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_short_side_do | scalp: Short side-swept, short, straight, 98660 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_that_80s_babe_hair | scalp: Long 80s, long, wavy, 6004 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_wavy_bob | scalp: Wavy bob, short, bob, 4288 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| elvs_witchy_lil_bob | scalp: Fringe bob, short, bob, 1513 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair02.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| culturalibre_hair_13 | scalp: Spiky ponytail, medium, ponytail, 34425 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair03.html> | culturalibre | CC-BY | 2 December 2026 | None (original files) |
| culturalibre_hair_14 | scalp: Short dark, short, wavy, 23491 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair03.html> | culturalibre | CC-BY | 2 December 2026 | None (original files) |
| culturalibre_hair_17 | scalp: Long wavy, long, wavy, 13392 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair03.html> | culturalibre | CC-BY | 2 December 2026 | None (original files) |
| culturalibre_hair_18 | scalp: Bob with fringe, medium, bob, 7992 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair03.html> | culturalibre | CC-BY | 2 December 2026 | None (original files) |
| o4saken_chinesebob01 | scalp: Chinese bob, short, bob, 10108 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair03.html> | punkduck | CC-BY | 2 December 2026 | None (original files) |
| o4saken_curly01 | scalp: Curly, medium, curly, 120022 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair03.html> | punkduck | CC-BY | 2 December 2026 | None (original files) |
| punkduck_alpha7_curly | scalp: Curly (alpha 7), medium, curly, 11304 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair03.html> | punkduck | CC-BY | 2 December 2026 | None (original files) |
| punkduck_alpha7_curly2 | scalp: Curly 2 (alpha 7), medium, curly, 6026 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair03.html> | punkduck | CC-BY | 2 December 2026 | None (original files) |
| punkduck_alpha7_long | scalp: Long (alpha 7), long, straight, 3888 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair03.html> | punkduck | CC-BY | 2 December 2026 | None (original files) |
| punkduck_alpha7_long2 | scalp: Long 2 (alpha 7), long, straight, 3596 triangles | <https://static.makehumancommunity.org/assets/assetpacks/hair03.html> | punkduck | CC-BY | 2 December 2026 | None (original files) |
| culturalibre_faun_beard | beard: Faun beard, medium, straight, 10432 triangles | <https://static.makehumancommunity.org/assets/assetpacks/bodyparts05.html> | culturalibre | CC0 | 2 December 2026 | None (original files) |
| grinsegold_beard_sigmund_wip | beard: Sigmund beard, medium, wavy, 878 triangles | <https://static.makehumancommunity.org/assets/assetpacks/bodyparts05.html> | grinsegold | CC0 | 2 December 2026 | None (original files) |
| rehmanpolanski_beard_viking | beard: Viking beard, long, straight, 5682 triangles | <https://static.makehumancommunity.org/assets/assetpacks/bodyparts05.html> | RehmanPolanski | CC0 | 2 December 2026 | None (original files) |
| rehmanpolanski_moustache_viking | moustache: Viking moustache, medium, straight, 1364 triangles | <https://static.makehumancommunity.org/assets/assetpacks/bodyparts05.html> | RehmanPolanski | CC0 | 2 December 2026 | None (original files) |
| wdg_scruffy_beard | beard: Scruffy beard, medium, wavy, 2760 triangles | <https://static.makehumancommunity.org/assets/assetpacks/bodyparts05.html> | WDG | CC0 | 2 December 2026 | None (original files) |
| culturalibre_dal_moustache | moustache: Dali moustache, medium, straight, 1672 triangles | <https://static.makehumancommunity.org/assets/assetpacks/bodyparts06.html> | culturalibre | CC-BY | 2 December 2026 | None (original files) |
| elvs_scruffy_beard1 | beard: Long scruffy beard, long, wavy, 792 triangles | <https://static.makehumancommunity.org/assets/assetpacks/bodyparts06.html> | Elvaerwyn | CC-BY | 2 December 2026 | None (original files) |
| grinsegold_full_beard | beard: Full beard, medium, straight, 748 triangles | <https://static.makehumancommunity.org/assets/assetpacks/bodyparts06.html> | grinsegold | CC-BY | 2 December 2026 | None (original files) |
| grinsegold_moustache | moustache: Moustache, short, straight, 120 triangles | <https://static.makehumancommunity.org/assets/assetpacks/bodyparts06.html> | grinsegold | CC-BY | 2 December 2026 | None (original files) |
| mindfront_eyebrows_01 | brows: Mindfront brows 01, medium, straight, 14202 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_02 | brows: Mindfront brows 02, medium, straight, 17622 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_03 | brows: Mindfront brows 03, medium, straight, 21816 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_04 | brows: Mindfront brows 04, medium, straight, 29628 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_05 | brows: Mindfront brows 05, medium, straight, 35334 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_06 | brows: Mindfront brows 06, medium, straight, 31968 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_07 | brows: Mindfront brows 07, medium, straight, 39600 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_08 | brows: Mindfront brows 08, medium, straight, 28716 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_09 | brows: Mindfront brows 09, medium, straight, 29652 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_10 | brows: Mindfront brows 10, medium, straight, 35028 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_11 | brows: Mindfront brows 11, medium, straight, 37134 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_12 | brows: Mindfront brows 12, medium, straight, 31308 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_13 | brows: Mindfront brows 13, medium, straight, 24480 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| mindfront_eyebrows_14 | brows: Mindfront brows 14, medium, straight, 42300 triangles | <https://static.makehumancommunity.org/assets/assetpacks/eyebrows01.html> | Mindfront | CC0 | 2 December 2026 | None (original files) |
| afro_hair_ponytail | scalp: Afro ponytail, medium, ponytail, 14200 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/1537051405/AfroPonytail.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| afro_ponytail_slick_down | scalp: Afro ponytail slicked down, medium, ponytail, 9738 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/1743833560/Afro_Ponytail_-_Slick_Down.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| moustace_light | moustache: Light moustache, short, straight, 368 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/134800428/Moustace_Light.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| moustache_thick | moustache: Thick moustache, medium, straight, 3472 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/496957812/Moustace_Thick.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| goatee | beard: Goatee, short, straight, 414 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/1093366682/Goatee.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| goatee_long | beard: Long goatee, medium, straight, 624 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/623698678/Goatee_Long.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| beard | beard: Short beard, short, straight, 8932 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/321516561/Beard_Short.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| mutton_chops | beard: Mutton chops, medium, straight, 10060 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/569627326/Mutton_Chops.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| two_briaded_cornrows_male | scalp: Two cornrows (male), medium, cornrows, 29056 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/1053223933/Two_Braided_Cornrows_Male.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| two_braided_cornrows_female | scalp: Two cornrows (female), long, cornrows, 28992 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/1262973959/Two_Braided_Cornrows_Female.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| low_taper_fade | scalp: Low taper fade, buzz, fade, 720 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/637327043/Low_Fade.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| dreads_with_taper_fade | scalp: Dreads with fade, short, dreads, 29744 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/1617957450/Dreads_with_Fade.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| short_hair_b | scalp: Short hair B, medium, straight, 10544 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/1357272832/Short_Hair_B.mhclo> | WojackOWL | CC-BY | 2 December 2026 | None (original files) |
| low_taper_fade_v2 | scalp: Low taper fade V2, buzz, fade, 3096 triangles | <http://files.makehumancommunity.org/sites/default/files/clothes/8124/2017155603/Low_Taper_Fade_V2.mhclo> | WojackOWL | CC-BY | 2 December 2026 | Changed 14 December 2026: the fit to the male default head was corrupt and was redone from the fit to the female head (`bind_male.npz`, `mesh.npz`, levels of detail, thumbnail) |
<!-- phase7-hair:end -->
