# Face-Off Character Creator: the manual

Face-Off fits a head mesh to photos of a real person with pins, bakes the head's texture from the same photos, gives it
the 52 ARKit face shapes and animates it from a recorded face. It works inside Blender 5.0 or newer.

Start with [Getting started](01_getting_started.md), then follow [the first tutorial](tutorials/01_first_head.md).

## Chapters

1. [Getting started](01_getting_started.md)
2. [The panel at a glance](02_panel.md)
3. [Heads](03_heads.md)
4. [Photos and the photo check](04_photos.md)
5. [Camera and align](05_camera_align.md)
6. [Fixing the fit with pins](06_pins.md)
7. [Appearance, model and fit](07_appearance_fit.md)
8. [Texture](08_texture.md)
9. [Expressions and animation](09_expressions_animation.md)
10. [Eyes](10_eyes.md)
11. [Hair](16_hair.md)
12. [Face bones](17_face_bones.md)
13. [Export](export_draft.md)
14. [Snapshots and batch fitting](11_snapshots_batch.md)
15. [Preferences and presets](preferences.md)
16. [The command line](12_command_line.md)
17. [Files and sessions](13_files_sessions.md)
18. [Troubleshooting](14_troubleshooting.md)
19. [Glossary](15_glossary.md)
20. [Installing and updating](install_and_update.md)
21. [Credits and licences](credits.md) and [what the licence covers](licences.md)
22. [Change log](changelog.md)

## Tutorials

1. [First head from photos](tutorials/01_first_head.md)
2. [Fixing the jaw and ears with pins](tutorials/02_pins.md)
3. [A clean game texture](tutorials/03_texture.md)
4. [Expressions and a recorded take](tutorials/04_expressions.md)
5. [Eyes](tutorials/05_eyes.md)
6. [Snapshots and comparing fits](tutorials/06_snapshots.md)
7. [Batch fitting](tutorials/07_batch.md)

## Reference (made from the code)

[Panels](reference/panels.md), [operators](reference/operators.md), [preferences](reference/preferences.md) and
[command line](reference/cli.md). These pages are written by `tools/docs_build.py`; do not edit them by hand.

## Not covered by the 1.0 acceptance

[Export](export_draft.md), hair and face bones are built but outside the 1.0 scope as planned today, as are the fit
improvements under **Better fit**. So are the
[bodies](18_body.md).
