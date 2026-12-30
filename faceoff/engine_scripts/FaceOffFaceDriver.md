# Driving a Face-Off head in an engine

Face-Off's export (Face bones > Export test clips, or `cli.py rig --export`) writes the head with its face bones
(`neck_01`, `head`, `jaw`, `eye_l`, `eye_r`, and `eyelid_upper_l/r`, `eyelid_lower_l/r` in the eyelid tier), the 52
ARKit shapes, the six test clips and the head's own animations, and puts this file, `faceoff_face_driver.gd` and
`arkit_bone_map.json` beside it. Each clip keys only face bones and shapes, so it can lie over a body clip.

## Godot 4

Import the GLB. Add `faceoff_face_driver.gd` as a child of the head scene, keep `arkit_bone_map.json` at the
path in `map_file`, set `head_kind`, and call `drive(values)` each frame with ARKit values: it sets the blend
shapes and turns `jaw`, `eye_l` and `eye_r` from the same numbers Blender's drivers use. The clips in the GLB
already hold both shape and bone tracks. An eye bone's forward axis for `LookAtModifier3D` is **+Y**. `faceoff_eyes.gd` (beside the file) added as a child of the
head scene aims the eyes at a node, blinks and makes small eye moves; use it or the driver's eye values, not both.

Checked automatically: `python -I faceoff/cli.py check-godot --glb <file>` loads the GLB in Godot 4.7.2 without
a window and prints `CHECK PASS` or every problem (tools/godot_check/check_face.gd).

## Unreal Engine 5

Checked in Unreal Engine 5.8 without its window (`tools/unreal_check/run_check.py`, 14 December 2026): the FBX of
a fitted male head imports as one Skeletal Mesh with the bones `neck_01` > `head` > `jaw`, `eye_l`, `eye_r`, every
bone at scale 1, the ARKit morph targets under their exact names (51: Unreal leaves out `tongueOut`, which moves
nothing on a head with no tongue), and the six takes `test_rom` (26 s), `test_eyes` (6 s), `test_jaw` (4 s),
`face_idle` (3 s), `face_talk` (1.5 s) and `face_smile` (2 s), each with its bone tracks and curves. Not checked:
how it looks (no window), and the Animation Blueprint of step 4.

1. Export the head as FBX (Face bones > Export test clips..., file name ending in `.fbx`). The file is in
   centimetres with no scale on any node; textures are in `textures/` beside it. The eye shadow and tear line are
   left out (they need shaders of their own).
2. In the Content Browser, Import. In the FBX dialog: **Skeletal Mesh** on, **Import Morph Targets** on,
   **Import Animations** on, **Skeleton** none (a new one), **Use T0 As Reference Pose** off, **Convert Scene** on,
   **Force Front XAxis** off, **Import Uniform Scale** 1.0.
3. A body made from MPFB's `game_engine` rig or the UE mannequin attaches at `head`, so these face bones do not
   disturb body animations; for retargeting to another skeleton, add the face bones to its IK Rig. Curves named as
   ARKit (Live Link Face, an ARKit CSV) drive the morph targets with no remapping.
4. For live values, in an Animation Blueprint add **Transform (Modify) Bone** nodes for `jaw`, `eye_l` and `eye_r`
   (Rotation Mode: Add to Existing, Rotation Space: Bone Space) and feed them from the ARKit curves with the angles
   in `arkit_bone_map.json`. In these bones' own spaces (read from the imported test clips):

   | Move | Rotator |
   |---|---|
   | jaw opens (`jawOpen`, about 24 degrees on the male head) | `jaw` Roll + |
   | eye looks to the character's left (`eyeLookOutLeft`, `eyeLookInRight`) | Yaw + |
   | eye looks to the character's right | Yaw - |
   | eye looks up | Roll - |
   | eye looks down | Roll + |

   Eyes that only need to watch a point: see `FaceOffEyesUnreal.md`.
