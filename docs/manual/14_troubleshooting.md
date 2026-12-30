# Troubleshooting

| What you see | What to do |
|---|---|
| "Needs set-up", or the fit is very slow | The system Python is missing or too old. Press **Check requirements** in the preferences; it names what is missing. Install it with pip in that Python. |
| The texture looks like the plain photos, no clean-up | scipy is missing from the system Python. The plain projection is made instead. |
| "No face found" for a photo | A photo of the back of the head, a hood or a very small face has no face to find. Place at least six pins by hand with **Edit pins on this photo**, or leave the photo out. |
| Hair or a hood in the texture | Switch the photo's checker off in **Source photos**, or paint the mask with **Edit** under **Photo mask**. |
| The face looks pulled or lumpy | Raise **Stiffness** a little and press **Fit again**. Check the photos with **Photo check** first. |
| The net fades into the photo | Pick another colour pair, or raise **Opacity** in **Appearance**. |
| A click outside the photo does nothing in pin mode | That is **Prevent accidental exit from pin mode**. Press Enter to leave. |
| Everything is wrong after I tried things | **Snapshots** and Ctrl+Z. **Reset All** in the preferences brings every default back. |
| The webcam does not start | Live needs a camera and OpenCV in the system Python, and Blender must be allowed to use the camera. |
| The add-on does not appear after installing | Restart Blender, then press Shift Q and A. In **Edit > Preferences > Get Extensions** check that Face-Off is switched on. |
| Antivirus blocks the helper | Allow the system Python and Blender; Face-Off starts its helper from them. |
