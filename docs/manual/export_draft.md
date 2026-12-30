# Export

## The 7  Export panel

**7  Export** (closed at first) writes the head as files for a game engine. Pick a target at the top (MetaHuman (Unreal 5.8), Godot 4 (GLB), Unreal
Engine 5 (FBX), Unreal Engine 5 (glTF), FBX for games, GLB, or OBJ (neutral head)), give the character a **Name** (the file
and part names start with it) and a **Folder** (empty: an export folder beside the session). Then choose what goes in:
**52 expressions**, **Face clips** (three short clips: blink, smile, talk), **Textures**, and **Check the files after**
(opens the files again in a separate Blender and compares shape, size, names, bones and clips; a few seconds). With it,
**Check in Godot too** also imports a GLB or FBX in Godot 4, when Godot is installed. Under **Textures** choose a size,
and **JPEG** for smaller colour pictures (pictures that need transparency stay PNG). **Eyes** and **Hair levels** are
normally left on **The target's way**. **Eye details** (lashes, lid edges and linings) can be switched off, and the box
beside it sets the size of the iris picture. For Godot, **Godot eye and import scripts** writes the scripts that move the
eyes and set up the materials. For OBJ, **One OBJ per expression** writes 52 more files. **Your settings** saves
these choices under a name and brings them back.

**Export** writes the files; the lines under the buttons say how it went and what to look at. **FBX for games...** writes
one FBX file chosen in a file browser; it is also under Blender's File > Export as "Face-Off character (.fbx)". Every
export also writes `export_report.json` and `CREDITS.txt` into the folder. The report gives the head's height from chin
to crown; a grown person's is about 20 to 25 cm.

File names use Latin letters, digits and `_`. A name in another script gets a code after "Character", and a warning, so
that one character never overwrites another; type a name in Latin letters to choose it yourself.

## What goes with the head

- Both eyeballs go out, their irises as one picture. For Godot and the two Unreal targets they turn on two
  bones, `eye_l` and `eye_r`; in the other formats each eyeball has its own `eyeLook` shapes that turn it. Lashes, lid
  edges and linings go with the head (not in OBJ); Godot also gets the eye shadow and the tear line.
- A hair style on the head goes out with it. Godot and Unreal FBX carry its levels of detail (see
  [Hair](16_hair.md)); the other formats carry the level shown in Blender.
- Teeth, tongue and other meshes that follow the head go out too.

## Godot

Beside the GLB go a script that sets the model up on import (`faceoff_import.gd`: eye shaders, hair distances), a script
for looking at things and blinking (`faceoff_eyes.gd`), the eye shaders and pictures, and `<name>_faceoff.json`. Put the
export folder inside your Godot project and Face-Off writes the GLB's `.import` file so that Godot runs the script; an
import script you have set there yourself is left alone. Without the script the model still loads, with plain materials
and only the nearest hair level.

## Unreal Engine 5 (FBX and glTF)

The FBX target writes a skeletal mesh in centimetres, the textures, one more FBX for each hair style (with its levels of
detail), a setup script `<name>_unreal_setup.py` (run it from **Tools** > **Execute Python Script...**; it imports the
files and makes the materials) and `IMPORT_IN_UNREAL.txt` for doing the same by hand. The glTF target writes one file
with everything joined into one mesh. With eyes on bones, `FaceOffEyesUnreal.md` says how to turn them in an Animation
Blueprint.

Both were tried in Unreal Engine 5.8 without opening a window: the files imported and the setup script ran. How the head
looks there was not checked, and the Animation Blueprint steps have not been built.

## MetaHuman

The target **MetaHuman (Unreal 5.8)** turns the fitted head into a MetaHuman Creator character. It needs Unreal Engine
5.8 with **MetaHuman Creator Core Data** installed on this computer (Epic Games Launcher, the engine's Options), and the
system Python with numpy, scipy, Pillow and mediapipe. Leave **Engine** empty to have it found.

1. Press **Export**. Face-Off reads MetaHuman's head layout from your engine, wraps it onto your head, repaints the
   skin texture into MetaHuman's layout and writes a folder `<name>_metahuman`.
2. In your Unreal project, once: enable the plugins **MetaHuman Creator** and **Python Editor Script Plugin** and restart.
3. **Tools** > **Execute Python Script...**, pick `make_metahuman.py` in that folder. It makes
   `/Game/FaceOff/<name>/MHC_<name>`, shapes the face vertex for vertex, applies the skin and saves.
4. Open the character in MetaHuman Creator and carry on as usual: eyes, hair, body, rig, textures, assemble.

Rigging and texture download need an Epic account and send the face shape to Epic; the script does neither. MetaHuman
sizes the head to its body, so your head's own size is not carried over. Eyelids, lips, nostrils and ears follow the
face points rather than the surface, so compare those with your photos. Teeth, hair and eye colour are not carried over.
Keep **Texture Position Offset** at 0 in the face settings: raising it changes the shape. Use a head at rest with the
mouth closed. The files follow MetaHuman's layout: use them in your own project and do not redistribute them.

In UE 5.8.2 the face made by the script matched the exported points within 0.002 mm before rigging (one test head).
Rigging and assembling have not been tested with this export.

## Other ways to take things out

For anything not listed here, use Blender's own File > Export on the head, or save the .blend.

## What exists

- **Texture**: **Export** saves the made texture as a PNG or JPEG file (see [Texture](08_texture.md)).
- **Masks, game texture and maps**: **Game texture** writes a small picture at a game's size, **Prepare for repaint** writes a
  folder with the texture, the head's UV outline (`uv_head.json`), a seam guide and the commands for a repaint, and
  **Extra maps** writes normal and roughness maps. Each is a new file; nothing of the head's own is overwritten.
- **Load and save animation**: **Save animation as CSV** writes the head's animation as a Live Link Face CSV, 60 rows a second,
  which other tools can read.
- **Face bones**: **Export test clips...** writes the head with its bones, the 52 expression shapes and six short test
  animations (`test_rom`, `test_eyes`, `test_jaw`, `face_idle`, `face_talk`, `face_smile`) as one GLB or FBX file. The
  file's ending chooses which; a name not ending in `.glb` or `.fbx` gets `.glb` added. Next to it go `arkit_bone_map.json` (the jaw and eye angles of each
  ARKit value), `faceoff_face_driver.gd` (a Godot script that drives the bones from ARKit values) and `FaceOffFaceDriver.md`
  (how to use them in Godot and Unreal Engine). It needs the face bones, and works only with **Shapes own the skin** chosen
  under **Face drive** (see [Face bones](17_face_bones.md)). The file is made for checking the bones and shapes in an engine; it
  is not a finished game character.
- **Hair**: **Make level copies for export** adds the three levels of detail of a hair style as hidden copies
  (`<name>_LOD0` to `_LOD2`), for use with Blender's own exporter. The Export panel does not need them.
- **Export** presets (see [Preferences and presets](preferences.md)) keep the Export panel's choices and the folder.

## From the command line

```
python -I faceoff/cli.py export --session out/session.json --preset godot4 --out export --name Sam --clips
python -I faceoff/cli.py export --session out/session.json --preset metahuman --out mh --name Sam
python -I faceoff/cli.py rig --session out/session.json --export head.glb
python -I faceoff/cli.py check-godot --glb head.glb
python -I faceoff/cli.py check-fbx --fbx head.fbx
```

The presets are `godot4`, `unreal5_fbx`, `unreal5_gltf`, `fbx_games`, `glb`, `obj`, `metahuman` and your own saved
ones. `python -I faceoff/cli.py check --file export/Sam.glb` checks a file exported earlier against its report (see
[Command line](12_command_line.md)). `rig --export` does what **Export test clips...** does (a name ending in `.fbx` writes an FBX). `check-godot` opens the GLB
in Godot without a window and lists the bones, shapes and animations it finds; it needs Godot on the path (or `GODOT_EXE`)
and the `tools/godot_check` folder, which comes with the source folder, not with the add-on. `check-fbx` brings an FBX back
into an empty Blender and reports the same.

## What does not exist

- A setting for the size of the eye picture.
- A Character Creator export.
- A check by hand of the Unreal notes in `FaceOffFaceDriver.md` and `FaceOffEyesUnreal.md`.
