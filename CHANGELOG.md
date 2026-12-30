# Changelog

Versions are the Blender extension's version (`faceoff/blender_manifest.toml`). Newest first.

## 1.0.0 - 30 December 2026

The first public release.

- A second starting face for the male head (24 December 2026): **Male, broad face**, for a man with a big, wide face. Step 1
  changes between the two and keeps photos and pins; on the command line it is `--face broad`, in a batch
  `"head": "male_broad"`.
- The Body section has a help button. Loading an Export preset no longer changes the Output folder preference.
- Fixed in **Export character**: an expression the face was holding was lost from the file; a head turned by an animation was
  written turned; with several heads in the file, one head took another's eyes and brows; a head fitted again after its
  body was added left a gap at the neck. The body of a second head now stands under that head, and what was selected
  stays selected.
- Batch: a character stopped by the time limit no longer leaves a helper program running.
- Side views, animation from video, bodies and export (23 December 2026):
  - A photo from the side gets its camera from several starting angles. On made-up faces the worst one went from 35
    degrees off to 21, and side photos are placed faster.
  - Video to animation: brow raises come out at their real size on fitted heads (0.70 of a true 0.80; it was 0.04), and a
    turned head no longer reads as looking up.
  - A head that is not one of the built-in ones is no longer fitted in the near-front mode, which turned 10 hidden faces
    inside out on one character.
  - Bodies: age and feminine / masculine sliders. **Use my selected body** takes the eyes and brows along, removes a wide
    cartoon head completely, can be exported and can be taken off again.
  - **Export character** now takes the hair along, writes real eye, lash and hair colours (the eyes were grey), only the 52
    face shapes, and puts the eyes in the right place on a scaled skeleton (they were 40 cm too high).
    FBX files are in centimetres, so Unreal gets no scaled bones.
  - Export: eye details, iris picture size and Godot's scripts can be chosen in the panel and on the command line.

- Single photo (20 December 2026): the one-photo mode no longer guesses a starting shape. On 20 made-up heads of
  known shape that guess made the head slightly worse (2.03 mm from the truth against 1.98 mm without it; the plain
  fit gives 1.95 mm and the untouched default head 2.46 mm). Several near-front photos still use it. The
  body code removes shape keys through `shape_keys.py` again.

- Casual, near-frontal photos (14 December 2026): several photos that are all near the front no longer give a worse
  head than no fit. Depth is estimated for such a set as it is for one photo, and face points are looked up at more
  head turns (on a head added from now on).

- Body section (Phase 10, first version): default male and female rigged bodies under the default heads, height and
  shape sliders, use your own rigged body, and export of the whole character to GLB or FBX.

- Any face, not only the test subject (14 December 2026):
  - Added five made-up faces of known shape (`tools/universal_faces.py`) and a test that fits them.
  - Face points are bound for each head turn, so turned photos no longer bend the head.
  - Built-in heads are held stiffer (`head_stiffness`) and hand pins count more; session format 11.
  - Profile photos: cameras are placed using the neck and checked against skin markings.
  - One-photo mode corrects the face finder's depth error and keeps the points matched to the head's turn.
  - A photo of the back three-quarter of the head gets a much better camera from the skin's markings.
  - On the built-in heads a region's stiffness goes as far as you set it (10x was cut to 5x).
  - Making the texture and placing photos without a face no longer freeze Blender.
  - Texture: skin masks are learnt for each person; a photo without a face is used only if it lines up with the pinned
    photos; neck and shoulders take the face's colour on very dark and very fair people; painted black hair and lashes
    are no longer greyed; the edge where the photos end blends better; the normal map shows folds and skin lines and
    leaves moles flat; less grey-green shadow round the eyes and under the nose.
  - Texture: less of a colour step where one photo hands over to the next (the photos are matched again after cast
    shadows are taken out).
- Hair (14 December 2026):
  - 11 new own styles (360 waves, undercut, round afro, twists, locs, box braids, cornrows, medium curls, curly bob,
    top knot, low bun) and the other 14 remade (visible fades, side-part line, sideburns, grown crew cut).
  - Repaired the male fit of one style, added search names, and the redo panel no longer saves an extra style.
- Eyes (14 December 2026):
  - A full blink keeps the eye shut, with one clean line; no pale strip at half blink; no dark band looking up.
  - Lid edges and lashes follow the lid's outer edge: no pale faceted ring, thicker dark lashes.
  - Full-size irises, eye colour read from the photos, no photo eye-white painted beside the lids.
  - The default heads carry the new eyes; "Jaw and lids by bone" matches the new blink correction.
- Export (14 December 2026):
  - Fixed: in every Unreal FBX with hair, the hair lay on its back away from the head.
  - The export is checked (bones, clips, units, listed files) and `cli.py check` checks a finished export.
  - Face clips are in the "FBX for games" and Unreal FBX exports; export settings and own presets are in the panel.
  - Names in other alphabets get their own file names; a warning for an implausible head height and others.
  - Lid margins keep their dark colour, lower lashes are soft strands, Unreal eyelid and hair materials shine less.
  - The add-on zip may be up to 400 MB (owner's limit; to be made smaller at the very end).
- Tests (14 December 2026): a full run may take up to 15 minutes; the longest tests start first and the number run
  side by side follows the free memory.
- Finished open items (14 December 2026):
  - Hair: **Use my guides** grows hair along curves you comb on the head (panel button; `cli.py hair --make guides`).
  - Export: Godot and Unreal get `eye_l` and `eye_r` bones with eye clips, other formats get `eyeLook` shapes; lashes
    and lids go with the eyes; hair goes with the character, with levels of detail for Godot and Unreal FBX. Godot
    gets an import script, eye shaders and an eye script.
  - Batch: `--export PRESET` (window: "Export for"; `character.json`: `"export"`) also writes each head for a game.
  - Command line: `--region NAME=TIMES` sets how stiff a part of the head is when fitting.
  - Low head: its surface follows the mid head more closely (worst distance about 2.4 to 1.7 mm on the male head).
  - Expressions: the expression solver is about a fifth faster and leaves no triangle inside out on the test head.
  - Eyes: the closed eye used by Test turn is now really closed.
  - Panels: Export, Face bones and Weights have "?" help, and their long lines wrap.
  - Release tools: `run_acceptance.py --installed` installs the zip into a throw-away profile and tests it.
- Fixes to fitting and sessions (14 December 2026):
  - A copied or moved .blend no longer writes into the folder it came from; a .blend made by the command line opens
    with its head chosen; a renamed head keeps working, and Repair no longer deletes its photos and pins.
  - Unrelated meshes near the head are no longer taken as parts of it.
  - Stiffness and Symmetry show the session's values, and Fit again keeps them.
  - Fit again with one-photo mode gives the same head, keeps a starting shape you chose and keeps `--start` sliders.
  - Change file and turning a photo remake its outline, cut-out and skin mask; a photo placed from its outline counts
    as a face photo again once its face is aligned; hints no longer use an earlier fit's outlines.
  - A region's stiffness no longer changes the rest of the head at very low or very high Stiffness; the fallback
    solver uses photo outlines too; a photo with no pins shows no miss instead of 0 px.
  - Photos can be added when Preferences set a head scale; the Scale field follows the current head; two photos with
    the same name no longer overwrite each other; a missing or unreadable picture is named in a plain message.
  - Better fit shows again on a head with no photo when Show all tools is on.
  - The last step of adding photos is split, so Blender freezes for less time.
- Fixes to texture, expressions and eyes (14 December 2026):
  - No bright cream rim around painted hair lines; no pink patch at the inner eye corner.
  - The repaint outline, normal and roughness maps follow the UV layout in use; a packed picture shows the new bake;
    a skin material copy named "..._FaceOff.001" is recognised.
  - Masks of photos with no face can be edited before the first bake and are kept.
  - Animation import copes with damaged CSV files; live drive keeps a take when the video ends and stops cleanly
    after the head is deleted; the contact sheet works in folders with non-ASCII names.
- Fixes to export and face bones (14 December 2026):
  - Exported eyelids include Blender's lid corrections; brows and lashes keep their cut-outs; Edit-mode changes are
    included; a second export into the same folder lists and checks its files; names already used in your file no
    longer give ".001" names; the file check copes with a moved head and one with no texture.
  - The Unreal setup script runs in 5.8 and assigns materials; Unreal FBX has bones at scale 1 and no extra root.
  - Test clips and face bones no longer fail in Edit mode, with a hidden or moved head, or with no shape keys.
- Fixes to workflow, hair, settings and release (14 December 2026):
  - `batch --force` and `--resume` never delete your own files in a result folder; the default number of characters
    at once fits the free memory.
  - A damaged photo is reported by itself instead of stopping face finding for all photos.
  - Hair levels of detail follow style and colour changes and are removed with the style.
  - Folders with non-English letters and files saved with a byte-order mark are read.
  - Release tools run Blender without your own add-ons.
- Export fix (4 December 2026): GLB, FBX, OBJ, Unreal and Godot exports kept only the left eyeball. Both are exported
  now (`Eyes_L`, `Eyes_R`), as are other parts made of more than one object, and an object named Eyebrows counts as
  brows. Each eyeball also gets its iris as a picture, rendered from Blender's eye shader during the export.
- MetaHuman export (4 December 2026): a new export target makes a MetaHuman Creator character from the fitted head in
  Unreal Engine 5.8. MetaHuman's head layout is read from the user's own engine, wrapped onto the head and the photo
  texture repainted into it; a script fits the face vertex for vertex and applies the skin. `cli.py export --preset
  metahuman`. Fixed on the way: exporting without expressions left shape-key data behind in the file, and a skin
  picture whose file was missing stopped an export with an error.
- Easier start (3 December 2026): with no System Python set, Face-Off finds a Python that has numpy, Pillow and
  mediapipe by itself on the first job (plain `python` is often a different Python, such as the Windows Store one).
  The Face-Off tab is always in the sidebar, with a **Start Face-Off** button while it is off. The panel starts in a
  basic view: only step 1 before a head is chosen, then the six steps and the Photo, Camera, Appearance, Model,
  Texture settings, Export and Help sections; **Show all tools** shows the rest (Align also appears when a photo had
  no face found). Export now sits after the settings sections, the photo icons have tooltips, and step 3 shows the
  pin instructions only while pins are edited.
- Face bones (Phase 8): head, neck, jaw, two eyes and optional eyelid bones on any head, MPFB's CC0 weights,
  eyes turned by their bones, a "Jaw and lids by bone" mode, test clips exported to GLB and FBX with a Godot
  check (`cli.py rig`, `check-godot`, `check-fbx`, `check-perf`). Finished on 2 December 2026: a Weights sub-panel
  (Rebuild weights, Show weights), Check in Godot, Add/Remove test animations; the export carries the head's own
  animations too; bone corrections are companion shapes `FaceOff_BoneFix_<shape>`, so Update in the ARKit panel no
  longer moves the jaw twice; a character's own eyes are kept inside the skin when the bones turn them (test head: 0
  vertices through the lids at the far looks, against 6 to 41 with his own shapes); the two eyeballs are seated as
  exact mirror images (the female head was 0.51 mm off). The Godot check prints CHECK PASS for both default heads,
  a fitted head and the test head; 20 heads run at 9.0 ms a frame. See docs/face_skeleton.md and docs/mpfb_rig_survey.md.
- Grown hair styles (P7-07, 2 December 2026): Make a style... gains **Grow hair** (length, sides, fade, direction,
  part, curl, clump, volume, density, seed): cards grown along a direction field over a scalp shell, one mesh and one
  material. Five new own styles: fo_side_part, fo_slick_back, fo_short_curly, fo_short_coily, fo_textured_crop (14 in
  all; CC0 by proposal). `cli.py hair --make grow` and `--params file.json`. A Godot z-fighting check
  (`tools/godot_hair_check/`) and a contact sheet (`tools/render_hair_sheet.py`). No facial hair, on the owner's word.
- Batch game texture (P6-04, 2 December 2026): `cli.py batch --game-texture SIZE` (with `--game-shading`,
  `--game-sharpen`, `--game-palette`) makes each character's game texture as `cli.py game-texture` does; a
  character's `character.json` may set or turn off its own (`"game_texture"`); the report gains a Game texture column.
- Acceptance runner (P11-05): `tests/acceptance/run_acceptance.py` checks the release checklist's rows a script can
  decide and lists the rest as waiting on a person, a judge or the owner.

- Game-ready hair (plan Phase 7, P7-06, 2 December 2026): every hair style now has three levels of detail and three quality presets (PS2 about 800 / 300 / 120 triangles and 512 px, Game 3,000 / 1,200 / 300, High the style as it is). In the Hair step, Quality (PS2, Game, High) and Level (0, 1, 2) show the style at that quality with a line such as "Hair: 784 / 300 / 94 triangles, 512 px"; Make level copies for export adds hidden copies `_LOD0` to `_LOD2` with their switching distances. On the command line: `hair --quality ps2 --lod 1 --make-lods`. Levels 0 and 1 keep whole cards chosen for the outline they cover; level 2 is a plain opaque shell (not for eyebrows). At PS2 only a fifth of the styles keep 95% of their outline from 8 views (median 77%); at Game, 79%. The budgets and switching distances are the task file's proposals. Not done: the Godot and Unreal export of the levels (Phase 5), the Godot frame-time test.
- Cameras for photos without a face (plan Phase 2, P2-02, 2 December 2026): a photo where no face is found (the back of the head) now gets a camera from the head's outline after the fit, so it counts as fitted, shows in the list as "placed from outline, overlap 91 %" but is kept out of the texture for now (its picture is hair). When it is unsure the row asks which way the head faces: Align > Which way does the head face? (Front, Left, Back, Right) or `--hint 1=back`. With Outline strength above 0 it also shapes the head at half weight. On the test photos photo 1 comes out 140 degrees round from photo 4 (overlap 0.91) and the six face photos do not change. Such a photo is baked into the texture through a hair-free skin mask. Hand pins on such a photo still win over the outline. See docs/fit.md.
- Single-photo mode (plan Phase 2, P2-06, 2 December 2026): with one photo in the fit, the focal length is held, Guess from photos runs first, MediaPipe's depth against the nose tip is added as depth rows and offsets along the view cost three times as much. The Better fit section shows "Single photo: depth is estimated", **Depth from photo** (0 off to 2) and what one photo cannot tell. Against the seven-photo head, 6.jpeg alone is 3.5 mm off over the face (6.9 before) and 4.jpeg 3.9 mm (5.9); the side view through a profile photo still misses by 20 px (28 before). With two or more photos nothing changes. See docs/fit.md.
- Starting shape, follow-up (P2-05b, 2 December 2026): a snapshot now keeps the starting-shape sliders, so restoring one
  brings back the head it was saved with (it used to put the saved fit on whatever the sliders showed). The command line
  gains `--guess-start` and `--start slider=value` for `fit` and `solve`. The **Starting shape** box has its own help and
  is there before the first photo is added.
- Better fit, outlines (plan Phase 2, P2-01, 2 December 2026): Face-Off finds the head's outline in each photo and, with the new Outline strength above 0 (Better fit > Outline; off by default), a full fit pulls the head's ears, cheeks, jaw and profile onto it without moving the cameras; Hair thickness keeps the skull inside the hair line, a hood or hat is left out by itself, Show outline draws it over the photo. On the test photos the ears and cheeks of the front photos come 55% to 60% closer to their outline. See docs/fit.md.
- Phase 1 finished (2 December 2026): the head has twelve part switches (eyelids, nose, nostrils, mouth, chin and jaw, cheeks and
  forehead added, measured from the mesh's own openings); Create makes the ARKit expression shapes on a head mesh of your own by
  carrying them over from a default head fitted to it, and the "can't be created" warning is kept only where that fails; Stiffness
  takes 0.001 to 1000 (the slider still drags 0.05 to 5); a texture applied to the head automatically ends pin mode; the Head
  section keeps following File > Open and undo. See docs/head.md.
- Better fit, confidence (plan Phase 2, P2-03a, 2 December 2026): after every full fit Face-Off keeps how firmly the photos hold each part of the head (`session["confidence"]`), and a new switch in the Better fit section, **Colour the net by confidence**, draws the net green where the photos hold it, amber where weakly and red where only stiffness does (the back of the head without a photo of it), with a blue-to-orange pair as a second choice. Nothing in the fit changes (offsets and misses equal to the last bit); it adds about 0.15 s to a full fit and nothing to a quick re-fit. The levels were set from measurement on the test photos (docs/fit.md). Hints come with P2-03b.
- Better fit, hints (plan Phase 2, P2-03b, 2 December 2026): after every fit Face-Off names up to three pins that would help most (**Pin here next** in the Better fit section: a button for each, which opens its photo in pin mode, and a dashed circle on the photo where to drag the pin; the same on `hints_<photo>.jpg` and as `photo:x1,y1>x2,y2` lines from `cli.py hints`, the form `cli.py pin --pin` takes), and the photo list says how firmly the photos hold what each photo shows ("6 px, held well") with a bar in the box. A part no pin holds is named as such. The fit itself does not change (offsets and misses equal to the last bit); it adds about 0.2 s to a full fit.
- Better fit, regional stiffness (plan Phase 2, P2-04): the **Regions** box in Better fit has a slider for each part of the
  head (jaw, cheeks, mouth, nose, eyes, forehead, ears, skull, neck; 0.25x soft to 10x nearly locked), Paint stiffness
  (a vertex group `FaceOff_Stiffness` in Weight Paint) and Reset regions. A stiff region now also holds still against its neighbours (a painted nose keeps a quarter of its movement), "Show stiffness" colours the net blue to red, and at 1x
  everywhere the fit is exactly the plain fit.
- Starting shape (plan Phase 2, P2-05, 2 December 2026): the built-in heads can be shaped before the fit. The **Better
  fit** section gains **Starting shape**: Age, Weight, Muscle, Proportions and twenty face sliders (MakeHuman's own
  controls, CC0, kept as small data files beside the heads; the head files are unchanged), and **Guess from photos**,
  which sets them from the photos' pins and fits again. With every slider at 0 a fit gives the same head as before.
- Better fit, groundwork (plan Phase 2, P2-00, 2 December 2026; session format 10): nothing changes in a fit yet. The
  solver takes the optional extras the phase needs (sliding outline pins, a starting shape, depth from one photo, stiffness
  per region, confidence), `fit_extras.py` and the new **Better fit** section of the panel are where the phase's features
  plug in, and the session holds their settings. The command line gains `--set KEY=VALUE` for any setting,
  `--hint photo=front|left|back|right` and `hints`. With every option off a fit gives the same head as before, to the
  last digit.
- Release tooling (plan Phase 11, 3 December 2026; written, not yet run): `tools/build_release.py` builds and checks a release zip
  (`--dry-run` needs no Blender), `tools/licence_audit.py` checks licences, headers and the words the interface may not use,
  `tools/add_spdx_headers.py` adds the licence lines to every source file (run it once after all merges),
  `tools/publish_repo.py` makes a repository folder for Blender's own updater. The zip now holds `LICENSE`, `CREDITS.md`
  and `licenses/`, and leaves out the fourteen vendored files nothing imports. The manifest gains copyright, tags and
  platform (the copyright holder and maintainer contact wait for the owner). The manual starts in `docs/manual/`.
- Fixes after the independent check of phase 1 (2 December 2026; session format 9):
  a head standing beside another is fitted on its own middle (half of its control points used to land off the head),
  and going back to a head after undoing its deletion no longer raises an error; Fit again, Start over and the
  texture buttons refuse in plain words before there are photos; a photo with no face (the back of the head) and a
  photo after Reset view can be pinned by hand through a starting camera and join the fit from six pins; the
  texture settings are the session's from the start, so the panel shows the same before and after undo and reopen,
  the same inputs bake the same picture and a photo switched out leaves nothing behind; Allow expressions gives the
  marks back when switched off and marked photos are still used for the texture; a new picture with no face clears
  the photo's camera and miss; the low head is a mesh of its own with one topology and all its shape keys, and the
  high head stays within 2 mm of the mid head; Load animation refuses a file that is not text; Update fits the ARKit
  shapes to the fitted head and the panel says when they are behind; a full fit depends on the pins and settings
  only (Fit again pressed twice gives the same head); adding a head from a script with no undo step no longer
  crashes Blender on undo; a photo with two faces is pointed out. See docs/head.md, docs/views.md, docs/pins.md.
- A head that an animation turns is fitted and textured as it stands at rest (found by the check of phase 4): the
  first action after reopening a file with a take that turns the head no longer raises an error, and a fit or a
  texture made on a turned frame is the same as one made at rest.
- Expressions and animation after review (plan Phase 4): the head turns about the top of its neck (a turn pivot that the
  head, eyes and brows hang on), not about its origin on the floor: a nod no longer swings the face by 13 to 20 cm.
  Animation from video reads the head turn from the head own face points in both modes, cleans MediaPipe scores (blinks
  reach a closed eye, the look no longer follows the head turn, lesser shapes keep only what the main ones do not explain)
  and starts in Precise once the expressions are fitted. Live: Start works again after a file is opened, the status says
  "No face found in the camera picture", Stop keeps "Recorded N frames". Fitted expressions turn no triangle inside out.
  Learning from a smiling photo lowers its miss by 21.8% (the plan: 20), takes the cheeks with the smile, runs as a job
  and shows photo, before and after at the same size. An open jaw shows a dark mouth. Load animation names every ignored
  column and no longer lists the timecode. Session format unchanged (8).
- Eyes (plan Phase 9, tasks P9-01 to P9-05): every head now has two separate eyeballs, each a true 24 mm ball that
  turns about its own centre, in place of MakeHuman's one-mesh eye caps. After every fit they are seated under the
  lids again and the lids are laid on them (shape key `FaceOff_EyeSeat`); a socket lining closes the corners. New
  **Eyes** section: Eyeball size, Depth, Re-seat eyes, Test turn, Convert eyes; Eye quality (Game: 140 triangles,
  the iris gets its depth from the material; High: 792 triangles with the cornea bulge); eight eye colours with
  thumbnails, **From photos** and the colour's own numbers; Look at (ARKit values, Straight ahead, Camera, Target)
  with limits and **Lids follow eyes**; lashes (MakeHuman's four CC0 styles), eye shadow, tear line and inner
  corner. Both default heads were rebuilt with the new eyes. Session format 6 adds `eyes` (older sessions are
  brought forward; a default head's older eyes are replaced at its next fit). Godot shaders for the eye, the eye
  shadow, the tear line and the lashes are in `faceoff/engine_scripts/`. Not yet: eye bones, the engine look
  scripts, and the eyes in export (P9-06). See `docs/eyes.md` and `docs/eye_checklist.md`. A quality pass after
  the first blind judging: the iris is drawn to suit the lid opening, the white is shaded and veined, the inner
  corner is closed further, lashes are thinner, Test turn shows the points that touch in red, and the closed eye
  is checked at the blink value where the lids meet.
- Progress and a responsive Blender (plan task P0-05): adding photos and making the texture no longer freeze
  Blender. While they run the panel shows a progress bar with the step and the seconds ("Finding faces: photo 3
  of 7 (6 s)"), the status bar says the same, the viewport can still be turned, and **Cancel** (or Esc) stops the
  work and leaves the session, the scene and the files as they were. New file `faceoff/jobs.py` (a job is a list
  of steps; the long waits are processes that are only watched; Blender's data is touched only on the main
  thread); `detect.py` and `bake.py` print progress lines. Measured on the seven test photos: adding them takes
  9 s (about 19 s before), the texture 9 s (about 22 s before); the longest Blender goes without drawing is
  1.7 s (the render of the head and the last fit are on the main thread), it was the whole 19 s and 22 s. Fits
  (Fit again, Start over, a pin edit) are not jobs: they take under a second.
- Blender's own undo (plan task P0-06): Ctrl+Z and Ctrl+Shift+Z (Edit > Undo, Undo History) now undo and redo
  Face-Off's steps: a pin added, moved or deleted, a fit, a stiffness change, a photo switch, Start over, a head
  swap, adding photos, the texture. Each Face-Off operator is a named step ("Face-Off: fit again"); pin edits inside
  pin mode push their own ("Face-Off: add pin"). The session is stored in the .blend's text block after every
  change and read again after an undo, redo or opening a file. The private 30-step undo (memory only, lost when
  Blender closed) is gone, and so is the `faceoff.undo` operator; the panel's Undo and Redo buttons run Blender's.
  Fixed on the way: after Fit again, Undo restored the shape but not the stiffness slider; the two now go back
  together. Blender's undo memory limit applies (Preferences > System > Undo Steps, 32 by default).
- Code from other open projects (plan task P0-07): `faceoff/vendor/kt_gpl/` holds 15 files from the GPL-3.0-or-later
  Python layer of the KeenTools add-on for Blender 2026.4.0 (drawing shaders, viewport and local-view helpers, timers,
  f-curve helpers, camera and image-space maths, an EXIF reader), each with its original licence header and a note of
  what Face-Off changed; `faceoff/vendor/exifread/` holds ExifRead 2.1.2 (BSD) unchanged. Nothing uses them yet: the
  Phase 1 tasks (pins, net, EXIF, animation) will. Nothing from the add-on's compiled core is included. Credits are in
  `CREDITS.md`. New tests: `tests/test_vendor.py` and the windowed `tests/gpu_smoke.py` (all 13 shaders compile).
- Fast re-fit (plan task P0-04): after a pin edit the head re-fits in 0.35 s instead of 8 to 10 s on the test
  photos (six photos, about 2,000 pins); "Fit again" takes 0.4 s instead of 9 s. Three causes were removed: the
  session was stored in the .blend as one very long line, which Blender takes seconds to store (it is now
  written over many short lines); a new Python was started for every fit (the solver now stays running:
  `faceoff/solver_server.py`, `faceoff/solver_client.py`); and the solver built one very wide matrix per step
  (it now builds the same sums block by block). The fits themselves are unchanged.
- The kept-alive solver listens on 127.0.0.1 only, with a key made for each start, and ends with Blender, with
  the add-on, when Face-Off is turned off, and by itself if Blender dies. If it fails, the fit runs through the
  one-off solver process as before. `FACEOFF_SERVER=0` always uses the one-off process.
- `session.json` is now written over many lines. It is the same JSON; older single-line files read as before.
- Control points only on the visible surface (plan task P0-08): the solver no longer places control points on
  vertices hidden inside the head (mouth and nose cavities), on any mesh; nothing is deleted from the mesh. New
  file `faceoff/visibility.py`, new argument `host` of `solver.Basis`. On a copy of the test mesh: 8 faces bent
  past 60 degrees instead of 12, none inside out, the same miss to within 0.07 px. The default heads are
  unchanged (their cavity was already cut out).
- Sessions are now format 3 (setting `controls_visible_only`). A session that already has a fitted shape keeps
  its older control points and its exact shape until **Start over**; the panel says so.
- `tools/fold_experiment.py --session <copy of session.json>` compares both layouts on a saved session.
- Session format versions (plan task P0-09): sessions are now format 2. Older sessions (FaceFit, Face-Off
  0.3.0) are converted when opened; broken sessions and sessions from a newer Face-Off are refused with a clear
  message. New file `faceoff/session_format.py`; saved examples in `tests/sessions/`.
- Automatic test suite (plan task P0-03): `python -I tests/run_tests.py` runs twelve tests in about two minutes
  and holds their numbers against `tests/thresholds.json`; `--ui` adds a windowed smoke test.
- New `faceoff/metrics.py`: faces turned inside out, largest offset and each photo's miss. Every `report.json`
  now carries these as `metrics`, and the command line prints the folded-face count after a fit.
- `FACEOFF_OUT_DIR` chooses the session folder for a .blend that has not been saved.
- A session no longer stores the path of Face-Off's own MediaPipe model, so it still opens after that file moves.

## 0.3.0 - 1 December 2026

- Renamed from FaceFit to Face-Off Character Creator: package and extension id `faceoff`, panel tab
  "Face-Off", shape key `FaceOff`, camera collection `Face-Off Cameras`, environment variables `FACEOFF_*`.
- Files made under the old name still open and are given the new names when loaded or saved.
- The project became its own git repository, with `LICENSE` (GPL v3), `CREDITS.md`, this file and the asset
  manifest `assets/ASSETS.md`. Large binaries are kept in Git LFS.

## 0.2.0

The last version under the name FaceFit (extension id `facefit`).

- Fit of a head mesh to several photos: one camera per photo, about 260 control points, expressions, focal
  length.
- Automatic pins from MediaPipe and hand pins, in the panel and from the command line.
- Texture made from the photos.
- Default male and female heads (MakeHuman, CC0) with the mouth and nose cavities removed.
- Net drawn over the photo, with a bright outline.
- Blender extension turned on with Shift Q, then A.
