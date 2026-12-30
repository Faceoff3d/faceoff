# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Face-Off contributors
"""Face-Off help texts (P1-14), one entry per section of the panel. Plain British English, short, with one tip each.
No Blender in this file: the pop-ups (ui_views.py) and the manual (P11-01) both read it.

    HELP[section] -> {"title": str, "lines": [str, ...], "tip": str, "manual": "<page>.md#<heading>"}
    MORE          the words of the link at the end of a pop-up; "manual" is the page of docs/manual (docs/manual/_sections.json)
    SECTIONS      the sections in panel order
"""

MORE = "More in the manual"

HELP = {
	"head": {
		"title": "Head",
		"lines": [
			"Choose Male or Female to start from a ready-made head, or pick your own head mesh.",
			"The male head has two starting faces: Standard face, and Broad face for a man with a big, wide face. Pick the nearer one. You can change it later; photos and pins are kept.",
			"The photos reshape the head. Switch to the other kind at any time; this clears the photos, pins and fit of that head.",
		],
		"tip": "Pick the kind that is nearer to the person. The fit does the rest.",
		"manual": "03_heads.md#choosing-the-head",
	},
	"appearance": {
		"title": "Appearance",
		"lines": [
			"Net: the colours of the head's mesh drawn over the photo. R G B C M Y K W are ready-made colour pairs. Opacity makes the net fainter or stronger.",
			"Pins: Size is how big a pin is drawn. Sensitivity is how close the mouse must be to take hold of a pin.",
			"Pin mode: the head can follow a pin as you drag it, and the view can stay on the photo.",
			"Background: Exposure and Gamma change how the photo looks while you work. They never change the texture or the face finder.",
			"Each group has a Reset button.",
			"The icons beside the title keep your look as a preset.",
		],
		"tip": "If the net fades into the photo, pick another colour pair or raise Opacity.",
		"manual": "07_appearance_fit.md#appearance",
	},
	"model": {
		"title": "Model",
		"lines": [
			"Allow expressions lets a smile or an open mouth be fitted as an expression, so it is not built into the head's shape.",
			"Lock eyelids and Lock neck keep those parts as modelled. Each has its own stiffness.",
			"Show expression from puts one photo's fitted expression on the head. Reset expression forgets it.",
			"Start over without pins also removes the pins you placed by hand.",
		],
		"tip": "Switch Allow expressions on only when a photo shows a clear expression.",
		"manual": "07_appearance_fit.md#model",
	},
	"better_fit": {
		"title": "Better fit",
		"lines": [
			"Better fit holds what helps the automatic fit beyond the face points: the head's outline in each photo, how stiff each part of the head is, the shape the fit starts from, and how sure the fit is of each part.",
			"Every option starts switched off or at its middle value, and the fit is then the plain fit from the pins.",
			"A change here is used by the next fit. Press Fit again.",
		],
		"tip": "Change one thing at a time and fit again, so you can see what it did.",
		"manual": "07_appearance_fit.md#better-fit",
	},
	"start_shape": {                     # P2-05b: the Starting shape box of Better fit
		"title": "Starting shape",
		"lines": [
			"Starting shape changes the built-in head before the fit, so the fit starts nearer the person and has less to bend.",
			"Age, Weight, Muscle and Proportions are the body's controls as far as they reach the head. Face holds twenty more sliders. 0 is the head as it comes.",
			"Guess from photos sets the sliders from the photos' pins and fits again. You can adjust them afterwards.",
			"A slider you move after a fit shows on the head at once. Re-fit from the new starting shape then fits again; your pins are kept.",
			"Plain head puts every slider back to 0. On your own mesh the box says: Only for the built-in heads.",
		],
		"tip": "Add the photos first and try Guess from photos before moving sliders by hand.",
		"manual": "07_appearance_fit.md#starting-shape",
	},
	"head_shape": {
		"title": "Head size and parts",
		"lines": [
			"Resolution is how many polygons the head shows. Your pins and the fit stay.",
			"Scale is the head's real size. Set by head height asks for the chin-to-crown height.",
			"Parts has twelve switches, from the neck to the forehead. A part switched off is hidden, not deleted.",
			"Pins on a hidden part are kept and not used. The hidden part still follows the fit.",
		],
		"tip": "Use Face only before you make a texture for a head that will have its own hair.",
		"manual": "03_heads.md#size-and-parts",
	},
	"texture_settings": {
		"title": "Texture settings",
		"lines": [
			"Size is the width and height of the picture in pixels, each from 256 to 8192. 4096 or more takes longer.",
			"UV layout: switching it shows the texture made for that layout, if there is one; else make the texture again.",
			"Angle strictness: 0 averages all photos; 100 uses only the photo that sees each spot best.",
			"Expand edges grows the coloured area past the photos' edges. Equalise brightness and colour even out the photos.",
			"Source photos: choose which photos paint the texture. Select all and Clear all change every photo at once.",
		],
		"tip": "Leave the settings alone first; change one at a time if the texture shows seams.",
		"manual": "08_texture.md#texture-settings",
	},
	"texture_clean": {
		"title": "Masks, game texture and maps",
		"lines": [
			"Photo mask: which parts of the active photo count as skin. Show it, paint over it with Edit, or go back to Automatic.",
			"Show where the texture came from colours each spot by the photo that painted it.",
			"Game texture: a small picture with a limited number of colours, for older-looking games.",
			"Prepare for repaint writes files to paint over elsewhere; Use repainted texture puts the painted picture on a copy of the material.",
			"Extra maps: bumps and shine made from the texture. With maps and Without switch them on the head.",
		],
		"tip": "Make the normal texture first; everything here starts from it.",
		"manual": "08_texture.md#masks-game-texture-and-maps",
	},
	"photo_check": {
		"title": "Photo check",
		"lines": [
			"Check photos looks for blur, small faces, dark or bright photos, strong side light, two faces and copies.",
			"A note says what is wrong and what to do about it.",
		],
		"tip": "This section shows once photos are in the list. Check them before you trust the fit: a bad photo costs more than it adds.",
		"manual": "04_photos.md#photo-check",
	},
	"snapshots": {
		"title": "Snapshots",
		"lines": [
			"A snapshot keeps the pins, the cameras and the fitted shape. Save one before you try something else.",
			"Restore brings it back exactly. Compare shows how far the head moved since, or between any two snapshots.",
		],
		"tip": "Face-Off also keeps a snapshot by itself before Fit again and Start over.",
		"manual": "11_snapshots_batch.md#snapshots",
	},
	"missing_views": {
		"title": "Missing views",
		"lines": [
			"Make missing views writes a folder that asks for the sides no photo shows. Face-Off does not contact any image service.",
			"Add generated views reads the pictures you got back. They count less than real photos.",
		],
		"tip": "Real photos always win. Use generated views only for a side you cannot photograph.",
		"manual": "04_photos.md#missing-views",
	},
	"sliders": {
		"title": "Expression sliders",
		"lines": [
			"One slider for each ARKit shape on the head. Move one to see what it does.",
		],
		"tip": "Press Reset values to go back to the neutral face.",
		"manual": "09_expressions_animation.md#expressions",
	},
	"personal": {
		"title": "Fit to this head",
		"lines": [
			"Fit expressions to this head reshapes the 52 expressions to suit this face. Restore original brings the first ones back.",
			"Keep expressions fitted rebuilds them after every Fit. Preview shows the result through the front photo's camera.",
		],
		"tip": "Fit the head's shape first, then fit the expressions.",
		"manual": "09_expressions_animation.md#fit-to-this-head",
	},
	"learnt": {
		"title": "Learn from photos",
		"lines": [
			"Photos marked with the monkey switch show an expression. Learn expressions from photos teaches the matching shapes how this person makes it.",
			"Keep asymmetry keeps a smile that is stronger on one side.",
		],
		"tip": "Use clear photos with one expression each.",
		"manual": "09_expressions_animation.md#learn-from-photos",
	},
	"animation": {
		"title": "Load and save animation",
		"lines": [
			"Load animation reads a recorded face: a Live Link Face CSV or another face file. Save as CSV writes the head's animation out.",
		],
		"tip": "Reset the values before loading, so old values do not stay.",
		"manual": "09_expressions_animation.md#load-and-save-animation",
	},
	"live": {
		"title": "Live",
		"lines": [
			"Start webcam copies your face onto the head as you move. Calibrate neutral takes your resting face as zero.",
			"Record keeps what you did as keyframes. Smoothing steadies shaky tracking.",
			"If the status says No face found in the camera picture, move into view or add light.",
		],
		"tip": "Face the camera with a relaxed face, then press Calibrate neutral.",
		"manual": "09_expressions_animation.md#live",
	},
	"video": {
		"title": "Animation from video",
		"lines": [
			"Make animation follows the face in a video and animates the head. Fast is quicker; Precise follows this head's own shapes.",
			"Precise is chosen for you once the expressions have been fitted to this head. The head turns about the top of its neck.",
			"To save the result, use Save as CSV in Load and save animation.",
			"The first video of a head waits about twenty seconds longer: the head is measured so that shapes come out at their true size.",
		],
		"tip": "Use a steady video where the face is clear and lit.",
		"manual": "09_expressions_animation.md#animation-from-video",
	},
	"photos": {
		"title": "Photos",
		"lines": [
			"Add photos of the same person from different sides. Face-Off finds the face in each one and places the head on it.",
			"The eye switch leaves a photo out of the fit. The monkey says the photo shows an expression. The checker uses it for the texture.",
			"Use the down arrow beside the photo's name under 'Photo' to delete the photo, change its file, turn it, or see its image information.",
		],
		"tip": "Three to seven photos from the front, the sides and a little above or below work best.",
		"manual": "04_photos.md#adding-photos",
	},
	"views": {
		"title": "Photo tools",
		"lines": [
			"The down arrow beside the photo's name opens its menu: change the file, rotate it in quarter turns, see its image information or delete it.",
			"Reset rotation puts a turned photo back. Its pins and camera turn with it.",
			"Back to 3D (step 3) leaves the photo. Exposure and Gamma are under Background in Appearance.",
		],
		"tip": "Brighten a dark photo with Exposure so you can see where to place a pin.",
		"manual": "04_photos.md#adding-photos",
	},
	"camera": {
		"title": "Camera",
		"lines": [
			"Focal length is in 35 mm terms. A label says where it came from: the photo file (EXIF), a default, your own number, or the fit.",
			"Estimate focal length lets the fit work out the lens from the pins. Switch it off to keep the number you typed.",
			"Reset camera places the camera again from the pins. Reset view removes the pins and the camera of this photo.",
		],
		"tip": "A photo that was cropped or has no EXIF gives a less sure estimate. Type the lens in if you know it.",
		"manual": "05_camera_align.md#camera",
	},
	"align": {
		"title": "Align this photo",
		"lines": [
			"Align this photo finds the face again and places the head on it. Pins you placed by hand stay.",
			"When a photo shows several faces, click the one you want. Esc cancels.",
			"Turn left and Turn right turn the head 45 degrees before aligning, which helps with photos taken from the side.",
		],
		"tip": "If the face is not found, place at least six pins by hand with Edit pins.",
		"manual": "05_camera_align.md#align",
	},
	"pins": {
		"title": "Fix by hand",
		"lines": [
			"Click the model to drop a pin, then drag it to the same place in the photo. The head follows.",
			"Right-click a pin to delete it. Press Enter when you are done.",
		],
		"tip": "Place a few pins on the eyes, nose and mouth corners first. Add more only where the head is still off.",
		"manual": "06_pins.md#pin-mode",
	},
	"look": {
		"title": "Look",
		"lines": [
			"Model <-> Photo mixes the photo and the model. Net draws the head's mesh over the photo.",
			"Auto points shows the points Face-Off placed for you, so you can move them.",
		],
		"tip": "Turn the mix to the middle to see whether the outline sits on the face.",
		"manual": "06_pins.md#look",
	},
	"fit": {
		"title": "Fit",
		"lines": [
			"Stiffness: low lets the head bend more to reach the pins; high keeps it near the starting head.",
			"Symmetry: how strongly left and right are kept alike.",
			"Start over forgets the fitted shape and fits again from the untouched head. Pins are kept.",
		],
		"tip": "If the face looks pulled or lumpy, raise Stiffness a little and fit again.",
		"manual": "07_appearance_fit.md#fit",
	},
	"texture": {
		"title": "Texture",
		"lines": [
			"Make texture from photos paints the head's skin from your photos and puts it on the head.",
			"Clean preset leaves hair out, removes the photos' lighting and fills the gaps. Classic preset is the plain projection.",
			"Each texture is a new file (the second ends in _2, and so on); no earlier one is written over.",
			"Photos with an expression are left out unless you switch their checker on.",
		],
		"tip": "Fix the shape before you make the texture; a texture made on a bad fit shows ghost features.",
		"manual": "08_texture.md#make-the-texture",
	},
	"blendshapes": {
		"title": "Expressions",
		"lines": [
			"The head has the 52 ARKit expression shapes. A recorded face file (CSV from Live Link Face) can move them.",
			"On a head mesh of your own, Create carries the shapes over from a default head. It takes some seconds.",
		],
		"tip": "Reset the values before loading a recording, so old values do not stay.",
		"manual": "09_expressions_animation.md#expressions",
	},
	"heads": {
		"title": "Heads",
		"lines": [
			"One file can hold several heads. Pick the one the panel works on from the list.",
			"Delete removes the head, its cameras and its photos from the file. It asks first.",
		],
		"tip": "Rename a head after the character it makes; the name is used for its cameras and files.",
		"manual": "03_heads.md#several-heads-in-one-file",
	},
	"rig": {
		"title": "Face bones",
		"lines": [
			"Add face bones puts neck, head, jaw and two eye bones on the head (and four eyelid bones if you choose them). They follow every fit.",
			"Face drive: the shapes move the face and the bones carry the eyes, or the jaw and lid bones bend the skin.",
			"Add test animations puts six short clips on the head. Export test clips writes them with the bones and shapes as GLB or FBX. Check in Godot tries the file in Godot 4.",
			"Weights shows how the skin hangs on the bones. Remove takes the bones off again.",
		],
		"tip": "You only need face bones for a game that turns the eyes and jaw with bones. Export in section 7 adds its own eye bones.",
		"manual": "17_face_bones.md",
	},
	"export": {
		"title": "Export",
		"lines": [
			"Export writes the head as files for a game engine: pick a target, give the character a name and a folder, tick what goes in, then press Export.",
			"Targets: MetaHuman (Unreal 5.8), Godot 4 (GLB), Unreal Engine 5 (FBX or glTF), FBX for games, GLB, or OBJ (neutral head).",
			"Check the files after opens them again in a separate Blender and compares the shape.",
			"For plain geometry only, Blender's own File > Export (OBJ or Alembic) works on the head too.",
		],
		"tip": "For Unreal Engine 5 run the setup script the FBX target writes beside the files; it imports them and makes the materials.",
		"manual": "export_draft.md",
	},
	"eyes": {
		"title": "Eyes",
		"lines": [
			"Each head has two separate eyeballs. After every fit they are seated under the lids again; the line at the top says how well they sit.",
			"Eyeball size and Depth are for the rare head that needs them. Test turn checks that no lid touches an eye when it turns.",
			"Pick a colour, or press From photos to read it from a photo taken from the front. More holds the colour's own numbers.",
			"Look at chooses what moves the eyes: the ARKit values (for animation), two sliders, the camera, or a target you can move.",
		],
		"tip": "Game quality is for games. High adds the cornea bulge, a tear line and more polygons for close-ups.",
		"manual": "10_eyes.md",
	},
	# P7 hair: the Hair panel (P7-04, P7-05)
	"body": {
		"title": "Body",
		"lines": [
			"Male body and Female body put a body with a skeleton under the head. The head itself does not move.",
			"Move the sliders, tick Set height for a height of your own, then press Update body. Press it again after a new fit, so the neck follows.",
			"Use my selected body puts the head on a body of your own that has a skeleton. Your originals are hidden, not changed.",
			"Export character saves head, body and hair as one rigged character with the face shapes. No body takes the body away.",
		],
		"tip": "Fit the head first, then add the body.",
		"manual": "18_body.md",
	},
	"hair": {
		"title": "Hair",
		"lines": [
			"Pick Hair, Beard, Moustache & stubble or Eyebrows, then a style from the pictures. It goes on the head at once and follows the fit.",
			"< and > step through the styles that match the filters. Who, the search box and More filters narrow the list.",
			"Lift moves the style away from the head (plus) or into it (minus). Volume makes it fuller or flatter. Remove takes it off.",
			"Pick one of the colours, or Custom for any colour. Root shade darkens the roots; Shine makes the hair glossier.",
			"Match hair gives a beard, moustache or eyebrows the colour of the hair on the head. Eyebrow hair hides the head's own eyebrows.",
			"Quality (PS2, Game, High) and Level (0 to 2) show the style at a game budget; Make level copies for export adds hidden copies of all three levels.",
			"Make a style... builds a buzz cut, a fade or grown hair by rule. Use my guides builds hair along curves you comb on the head (Add > Curve > Empty Hair, then Sculpt Mode).",
		],
		"tip": "If hair sinks into the head, raise Lift. For a fuller look, raise Volume.",
		"manual": "16_hair.md",
	},
	"preferences": {
		"title": "Preferences",
		"lines": [
			"Defaults for new heads live in Edit > Preferences > Add-ons > Face-Off: pin size, how close a click must be, opacity, texture size and focal length.",
			"They are saved in Blender's config folder, so they survive reinstalling Face-Off.",
			"Check requirements tells you whether the system Python has numpy, Pillow, mediapipe and scipy.",
		],
		"tip": "Reset all brings every default back to its first value.",
		"manual": "preferences.md",
	},
}

SECTIONS = ("head", "photos", "views", "camera", "align", "pins", "look", "fit", "texture", "appearance", "model",
            "better_fit", "start_shape", "head_shape", "texture_settings", "texture_clean", "blendshapes", "sliders", "personal", "learnt", "animation", "live", "video",
            "photo_check", "snapshots", "missing_views", "heads", "eyes", "hair", "body", "rig", "export", "preferences")
# the list in the "Help and defaults" section: the main parts, in panel order
MENU = ("head", "photos", "pins", "look", "fit", "texture", "views", "camera", "align", "appearance", "model",
        "better_fit", "head_shape", "texture_settings", "blendshapes", "heads", "eyes", "hair", "preferences")


def wrap(text, width=48):
	"""A paragraph cut into lines of at most `width` characters (panel labels do not wrap by themselves)."""
	out, line = [], ""
	for word in text.split():
		if line and len(line) + len(word) + 1 > width:
			out.append(line)
			line = word
		else:
			line = (line + " " + word).strip()
	if line:
		out.append(line)
	return out
