# Texture

Fix the shape before you make the texture: a texture made on a bad fit shows ghost features.

## Make the texture

**Texture** has **Make texture from photos**, which paints the head's skin from your photos and puts it on the head. Photos
with an expression are left out unless you switch their checker on. Your head's original texture and material are not
overwritten: the new picture goes on a copy of the material.

## Texture settings

**Texture settings** holds:

- **Size**: the width and height of the picture in pixels, 256 to 8192. 4096 or more takes longer.
- **Angle strictness**: 0 averages all photos; 100 uses only the photo that sees each spot best.
- **Expand edges (%)** grows the coloured area past the photos' edges. **Equalise brightness** and **Equalise colour** even out the photos.
- **Source photos**: choose which photos paint the texture. **Select all** and **Clear all** change every photo at once.

Leave the settings alone first; change one at a time if the texture shows seams.

## Masks, game texture and maps

Make the normal texture first; everything in **Masks, game texture and maps** starts from it.

- **Photo mask**: which parts of the active photo count as skin. Show it, paint over it with **Edit**, or go back to
  **Automatic**. Hair, a hood, clothes and the background are kept out of the skin.
- **Show where the texture came from** colours each spot by the photo that painted it.
- **Game texture**: a small picture with a limited number of colours, for older-looking games (256, 512 or 1024).
- **Prepare for repaint** writes files to paint over in another program; **Use repainted texture** puts the painted picture on a
  copy of the material.
- **Extra maps**: bumps and shine made from the texture. **With maps** and **Without** switch them on the head.

The clean texture needs scipy in the system Python. Without it the plain projection of the photos is made instead.
