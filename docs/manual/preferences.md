# Preferences and presets

Open them with **Edit > Preferences > Add-ons > Face-Off**. Everything you change is kept in a small file in Blender's
config folder, so it survives reinstalling and updating Face-Off. **Reset All** puts every default back after one
confirmation. Each section also has its own **Reset**.

## Defaults for new heads

| Setting | Starts at | What it does |
|---|---|---|
| **Start with** | Ask | Which head a new project starts from: Ask, Male, Male with the broad face, or Female |
| **Head resolution** | Mid | How many polygons a new head shows |
| **Head scale** | 1 | The size a new head starts at |
| **Pin size** | 7 | How big a pin is drawn, in pixels |
| **Active area** | 16 | How close the mouse must be to take hold of a pin, in pixels |
| **Colour scheme**, **Net colour**, **Features colour**, **Midline colour**, **Outline colour** | Black | The colours of the net over the photo |
| **Pin colour**, **Selected pin colour** | red, cyan | The colours of a pin |
| **Opacity** | 0.5 | How strong the net is drawn |
| **Adaptive opacity**, **Backface culling** | on | How the net treats the far side of the head |
| **Texture size** | 2048 | The width and height a new texture starts at |
| **Expressions stiffness** | 2 | How hard the expression amounts are held near zero in a new fit |
| **Default focal length** | 35 | For photos with no camera data (35 mm equivalent) |
| **Estimate focal length** | on | Let the fit work out the focal length of photos that have none |

## Behaviour

**Prevent accidental exit from pin mode**, **Use hotkeys**, **Confirm Start over**, **Live drag**, **Lock view**, **Grab size**.

## Performance

**Maths threads** (4), **Keep the solver running** (on), **System Python**, and the **Check requirements** button, which
says which of numpy, Pillow, mediapipe and scipy are missing from that Python.

## Files

**Output folder**: where check pictures and exports go when no other place is named. **Open** shows where your settings live.
**Export settings and presets** writes one `.faceoff-settings.zip`; **Import** reads one. A file from a newer Face-Off is
refused with a message and nothing is changed.

## Manual and credits

**Manual** opens this manual: a web address if you set one, otherwise the folder on this computer. **Credits and licences**
lists whose work Face-Off uses.

## Presets

A preset is a saved set of values with a name. There are four kinds: **Appearance** (the look of the net and pins, Blender's
own preset menu), **Fit**, **Texture** and **Export**. Ready-made ones come with Face-Off and cannot be changed or removed;
yours are kept as small text files and can be moved between computers inside the settings zip.

Where the menus are: the **Fit** menu is in the header of **Model**, Blender's preset menu is in the header of **Appearance**,
and all four kinds are listed under **Presets** on the Preferences page. A preset's **Save as preset...** keeps the current
values; **Remove** deletes one of yours.
