# Appearance, model and fit

## Appearance

**Appearance** changes how the work looks and never changes the result.

- **Net**: the colours of the head's mesh drawn over the photo. The letters R, G, B, C, M, Y, K and W are eight ready-made colour
  pairs. **Opacity** makes the net fainter or stronger; **Adaptive opacity** fades it where the head turns away;
  **Backface culling** hides the far side.
- **Pins**: **Pin size** is how big a pin is drawn and **Sensitivity** is how close the mouse must be to take hold of a pin.
- **Pin mode**: the head can follow a pin as you drag it, and the view can stay on the photo.
- **Background**: Exposure and Gamma change how the photo looks while you work.
- Each group has a **Reset** button. The icons beside the title keep your look as a preset; see
  [Preferences and presets](preferences.md).

## Fit

**Fit** holds **Stiffness** (low lets the head bend more to reach the pins; high keeps it near the starting head; the
slider goes from 0.05 to 5, and a typed value may be anything from 0.001 to 1000) and
**Symmetry** (how strongly left and right are kept alike). **Fit again** fits from the current pins. **Start over** forgets
the fitted shape and fits again from the untouched head; pins are kept. If the face looks pulled or lumpy, raise Stiffness a
little and fit again.

## Model

**Model** controls what the fit may move besides the head's shape:

- **Allow expressions** lets a smile or an open mouth be fitted as an expression, so it is not built into the head's shape.
  Switch it on only when a photo shows a clear expression.
- **Lock eyelids** and **Lock neck** keep those parts as modelled. Each has its own stiffness.
- **Show expression from** puts one photo's fitted expression on the head. **Reset expression** forgets it.
- **Start over without pins** also removes the pins you placed by hand.

## Better fit

**Better fit** is a section under the six steps for what helps the automatic fit beyond the face points: the head's outline
in each photo, how stiff each part of the head is, the shape the fit starts from, and how sure the fit is of each part. Every
option starts switched off or at its middle value, and the fit is then the plain fit from the pins. A change is used by the
next fit, so press Fit again after it. The options are added to this section as they are built; the command line reaches the
same settings with `--set` (see [the command line](12_command_line.md)).

### Starting shape

**Starting shape** changes a built-in head before the fit, so the fit starts nearer the person and has less to bend. It
works on the Male and Female heads only; on your own mesh the box says "Only for the built-in heads".

- **Age**, **Weight**, **Muscle** and **Proportions** are the body's controls, as far as they reach the head. 0 is the head
  as it comes; Age goes from a child of about ten to ninety.
- **Face** unfolds twenty more sliders for the head, jaw and chin, nose, mouth, eyes, brows, cheeks and ears.
- **Guess from photos** sets the sliders from the pins of the photos you have added and fits again. The sliders move, and
  you can adjust them afterwards. The guess also uses some finer shapes that have no slider; the box says how many.
- A slider you move after a fit shows on the head at once. **Re-fit from the new starting shape** then starts the fit over
  from it. It asks first, and your pins are kept.
- **Plain head** puts every slider back to 0. That is the standard face.
- If you chose the **Broad face** under **Head**, the sliders show its values and Guess from photos goes on from there.

Snapshots keep the sliders with the fit. On the command line, `--face broad`, `--guess-start` and `--start age=0.5 jaw_wider=-0.3` do the
same for `fit` and `solve` (see [the command line](12_command_line.md)).
