# Files and sessions

A session is everything Face-Off knows about one head: the photos, the pins, the cameras, the fitted shape and the settings. It
is saved as `session.json` and inside the `.blend` file, so either can carry on from the other.

- The format has a version number. Face-Off converts older sessions when it opens them and refuses a broken one with a message
  that names the fault, never with a crash.
- Files made before the rename (named FaceFit) are read and renamed.
- Undo and redo keep working after you save and reopen the file.
- The head's fitted shape is the shape key `FaceOff`. Set it to 0 to see the head as it was before the fit.
- Check pictures, textures and exports are written beside the photos, or where **Output folder** in the preferences says.
