# Expressions and animation

## Expressions

The help pop-up called **Expressions** belongs to this part.

**Expressions (ARKit)** gives the head the 52 ARKit face shapes: **Create**, **Update**, **Delete** and **Reset values** work on them. Create them once the
head's shape is fitted; **Update** fits them to the fitted head, and the panel says when they are behind. Reset the values
before you load a recording, so old values do not stay. On a head mesh of your own (not one of the two default heads)
**Create** carries the shapes over from the default head that is nearest to it in shape; this takes some seconds. The
mesh has to face forwards and look like a face in a plain render. When no face is found on it the panel says
"Blendshapes can't be created for this mesh" and why.

**Expression sliders** shows one slider for each shape on the head. Move one to see what it does. **Reset values** goes back to
the neutral face. **Example** puts a short test animation on the head and **Clear animation** removes it.

## Fit to this head

**Fit to this head** reshapes the 52 expressions to suit this face. **Restore original expressions** brings the first ones back.
**Keep expressions fitted** rebuilds them after every fit. **Preview** shows the result through the front photo's camera. Fit
the head's shape first, then fit the expressions.

## Learn from photos

**Learn from photos**: photos marked with the monkey switch show an expression. **Learn expressions from photos** teaches the
matching shapes how this person makes it, for example a smile. **Keep asymmetry** keeps a smile that is stronger on one side.
Use clear photos with one expression each.

## Load and save animation

**Load and save animation** reads a recorded face: a Live Link Face CSV, a Face Cap file or an Audio2Face file. **Load CSV**
puts the values on the head as keyframes in an action named after the file, starting at the current frame; shapes the file
lacks are keyed at zero and columns the head does not use are listed. **Save as CSV** writes the head's animation out, and
the file loads back to the same curves.

## Live

**Live** (webcam) copies your face onto the head as you move. **Start webcam** needs the camera and OpenCV in the system
Python; **Calibrate neutral** takes your resting face as zero; **Record** keeps what you did as keyframes; **Smoothing** steadies
shaky tracking. If the status says "No face found in the camera picture", move into view or add light.

## Animation from video

**Animation from video** follows the face in a video and animates the head. **Fast** is quicker; **Precise** follows this
head's own shapes and is chosen for you once the expressions have been fitted. The head turns about the top of its neck. To
save the result, use **Save as CSV** in **Load and save animation**. The first video of a head waits about twenty seconds
longer: Face-Off first measures how the tracker reads this head, so that an open jaw or a smile comes out at its true size.

## From photos

**From photos** under **Eyes** reads an eye colour from a photo; see [Eyes](10_eyes.md).
