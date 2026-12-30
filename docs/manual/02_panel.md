# The panel at a glance

The **Face-Off** panel is in the 3D view's sidebar. It is a short list of numbered steps, and each step opens its own
sub-panels:

| Step | Panel | Chapter |
|---|---|---|
| Choose a head | **Head**, **Heads**, **Head size and parts** | [Heads](03_heads.md) |
| Add photos | **Photos**, **Photo**, **Photo tools**, **Photo check**, **Missing views** | [Photos](04_photos.md) |
| Place the camera | **Camera**, **Align**, **Align this photo** | [Camera and align](05_camera_align.md) |
| Fix by hand | **Fix by hand**, **Look** | [Pins](06_pins.md) |
| Fit | **Fit**, **Model**, **Appearance** | [Appearance, model and fit](07_appearance_fit.md) |
| Texture | **Texture**, **Texture settings**, **Masks, game texture and maps** | [Texture](08_texture.md) |
| Expressions | **Expressions (ARKit)**, **Expression sliders**, **Fit to this head**, **Learn from photos**, **Load and save animation**, **Live**, **Animation from video** | [Expressions](09_expressions_animation.md) |
| Eyes | **Eyes** | [Eyes](10_eyes.md) |
| Keep and compare | **Snapshots** | [Snapshots](11_snapshots_batch.md) |
| Help | **Help and defaults** | below |

## Basic view and Show all tools

While Face-Off is off, its tab shows one button, **Start Face-Off** (the same as Shift Q, then A). Once it is on,
the panel starts in a basic view: before a head is chosen only step 1 is shown, and after that the six steps with the
**Photo**, **Camera**, **Appearance**, **Model**, **Texture settings**, Export and **Help and defaults** sections. Tick
**Show all tools** at the bottom of the panel to also see the advanced sections (Better fit, Head, Expressions, Eyes,
Hair, Face bones, Photo check, Snapshots, Missing views and Align). The setting is saved with the file. The photo icons
in step 2 explain themselves when you hover over them.

## Help and defaults

Each sub-panel has a question-mark button that opens a short help pop-up with one tip. **Help and defaults** lists the main parts and
opens **Preferences** ([Preferences and presets](preferences.md)).

## Progress and Cancel

Work that takes more than a moment (adding photos, fitting, the texture, a video) runs as a job with a progress bar, and the
window stays alive. **Cancel** stops it cleanly; the head and the file are left as they were.

## Undo

Every button that changes the file is one undo step, named after what it did. **Ctrl+Z** takes it back and Ctrl+Shift+Z
does it again. Undo and redo keep working after you save and reopen the file.
