# Fixing the fit with pins

A pin says: this spot of the head belongs at that spot of the photo. Face-Off places many for you; **Fix by hand** is for the
places MediaPipe does not see well, such as the jaw line, the ears and the hairline.

## Pin mode

1. Press **Edit pins on this photo**.
2. Click the model to drop a pin, then drag it to the same place in the photo. The head follows as you drag (switch this off
   with **Head follows the pin** under **Appearance** if your computer is slow).
3. Right-click a pin to delete it. Drag beside the head to select several pins with a box; hold Shift to add to the selection.
4. Press Enter when you are done, or **Back to 3D**.

A pin placed by hand counts 25 times an automatic point and overrules the automatic points within 2 cm of it. Place a few pins
on the eyes, nose and mouth corners first; add more only where the head is still off. **Remove all pins** takes every pin off
this photo.

With **Prevent accidental exit from pin mode** on (the default), a click outside the photo does not leave pin mode.

## Look

**Look** helps you judge the fit: Model <-> Photo mixes the photo and the model, **Net** draws the head's mesh over the photo,
and **Auto points** shows the points Face-Off placed so you can move them. Turn the mix to the middle to see whether the outline
sits on the face.

## Grab

**Move the surface by hand** (step 3) works in any 3D view: press on the head and drag. The surface under the mouse goes with
it and fades out over **Grab size** (4 cm; change it with the mouse wheel or the [ and ] keys). On release the head is fitted
again round the place you moved, and every later fit keeps it there. **Start over** clears these hand edits; so does the X
beside the button, which fits again.
