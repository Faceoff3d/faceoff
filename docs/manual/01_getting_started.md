# Getting started

## What you need

Blender 5.0 or newer on Windows, and a separate Python with numpy, Pillow, scipy and mediapipe (see
[Installing and updating](install_and_update.md)). In the preferences, press **Check requirements**: it says which of these
four the system Python is missing.

## Turn Face-Off on

Open the 3D view's sidebar (press N) and click the **Face-Off** tab, then **Start Face-Off**. Or press **Shift Q**, then
**A** in the 3D view (or use the Edit menu); the same keys turn it off.

## Your first head in ten minutes

1. Under **Head**, choose **Male** or **Female**. The nearer kind to the person gives the better start.
2. Press **Add photos and fit** and pick three to seven photos of the same person: the front, both sides, a little above and
   below. A progress bar shows the work and **Cancel** stops it.
3. Read the **Photo check** line: it points at blurry, dark or small photos before you trust the fit.
4. Switch on the net in **Look** to see the head's mesh on each photo. Where it is off, fix it with pins
   ([Fixing the fit with pins](06_pins.md)).
5. Press **Make texture from photos** when the shape is right.

Every step can be undone with **Ctrl+Z**. Face-Off also keeps a snapshot by itself before **Fit again** and **Start over**.

For the same path with real pictures, follow [tutorial 1](tutorials/01_first_head.md).

## How it works

Face-Off finds 478 face points on each photo and on a render of the head. Each photo becomes a camera. The head carries about
260 control points that may move a little; the fit finds the cameras and the control points that put every pinned spot on its
pin, while keeping the head close to its starting shape. The result is a shape key named `FaceOff` on the head: set it to 0
to switch the fit off. Nothing else on the mesh changes.
