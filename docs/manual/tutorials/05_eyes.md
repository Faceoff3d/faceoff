# Tutorial 5: Eyes

Start from the fitted head of tutorial 1. The ready-made heads already have two separate eyeballs, and every fit seats them under
the lids again. About ten minutes.

1. Open **Eyes** (it starts closed). The line at the top says how the eyes sit, for example "Eyes seated: gap 0.3 mm, no
   contact". If it says the eyes are seated at the next fit, press **Re-seat eyes**. If it says the eyes look half closed in
   the photos, switch on **Allow expressions** in **Fit** or pin the lids, and fit again. If you see no eyes at all, check
   that the **Eyes** switch under **Head size and parts** is on.
2. Press **Test turn**. Face-Off turns both eyes 30 degrees left, right and down and 20 degrees up with the lids following.
   "Turn test passed" means no lid touches an eye. Otherwise the line says how many lid points go how far into an eye; they
   are shown in red and selected on the head.
3. Only if the test failed, or the eyes look too big or too deep: change **Eyeball size** (22 to 26 mm, a real eye is about
   24) or **Depth** (3 mm forwards or back), then press **Test turn** again.
4. Choose **Eye quality**: Game for games, High for close-ups (it adds the cornea bulge and more polygons).
5. Under **Colour**, pick a colour from the pictures or the list: Dark brown, Brown, Hazel, Amber, Green, Blue-green, Blue or
   Grey. Or press **From photos**: Face-Off reads the iris in a photo taken from the front, picks the nearest colour and says
   how sure it is; the photo it used is named under the colour.
6. Open **More** to change the colour's own numbers: **Inner colour**, **Outer colour**, **Ring darkness**, **Pupil size** and
   **Sclera** (the white of the eye). Switch off **Same for both eyes** to give each eye its own colour.
7. Under **Look**, set **Look at** to Target, then move the empty `FaceOff_LookTarget` in the 3D view: both eyes follow it.
   With Straight ahead the **Left-right** and **Up-down** sliders turn the eyes and **Straight ahead** puts them back; Camera
   makes them look at the scene camera; ARKit values lets the head's eyeLook shapes turn them, for animation.
8. Keep **Lids follow eyes** on so the lids move with the look, and press **Test look**: it checks every look limit and says
   whether a lid touches an eye.
9. Under **Details**, set **Lashes** with their style, length and density, and switch **Tear line** and **Inner corner** on or
   off. **Eye shadow** sets how dark the soft shadow under the lids is; 0 removes it.
10. Press **Ctrl+Z** to take back the last change; Ctrl+Shift+Z brings it back.

Result: eyes that sit under the lids, turn without touching them, and have the person's colour. Judge them by looking at a
close-up render from the front, from three-quarter, looking to one side and in a blink.

A head of your own that has one mesh for both eyes, or no eyes at all, shows **Convert eyes** or **Add eyeballs** in **Eyes**
instead: press it first. A head with no lid openings cannot have separate eyeballs, and the panel says so.
