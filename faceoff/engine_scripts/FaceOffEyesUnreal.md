# Face-Off eyes in Unreal Engine: looking about

The export's skeleton has two bones for the eyeballs, `eye_l` and `eye_r`, under `head`, each at its eye's rotation
centre. The axes and signs below were read in Unreal Engine 5.8 from an imported Face-Off head
(tools/unreal_check): the turns are those of the `test_eyes` clip, the Rotator signs from Unreal's own Rotator.
The Animation Blueprint itself has not been built or run: check the result by eye.

## The bones in Unreal

In the eye bone's own space:

| Move (the character's own) | Rotator of the bone, Bone Space |
|---|---|
| look to its left | Yaw + |
| look to its right | Yaw - |
| look up | Roll - |
| look down | Roll + |

The pupil points along the bone's **-Y**.

## Watch a point (Animation Blueprint)

1. Add two **Look At** nodes (Skeletal Control), one for `eye_l`, one for `eye_r`, after the pose.
2. **Look At Axis**: (0, -1, 0), in bone space. **Look Up Axis**: (0, 0, 1) is not needed; leave Use Look Up Axis off.
3. **Look At Target**: a world position (a variable on the Blueprint), the same for both eyes, so that they turn in
   towards near things. Keep it at least 15 cm from the face.
4. **Look At Clamp**: 25 degrees (the eyes can go 30 in and out, 25 down, 20 up; the node has one number).

## Drive them from ARKit values (Live Link Face, a CSV)

The export's morph targets move the lids for `eyeLook*`; the eyeballs need the bones. Use two **Transform (Modify)
Bone** nodes (Rotation Mode: Add to Existing, Rotation Space: Bone Space) and, per eye, with the curves of that
eye (`Left` for `eye_l`, `Right` for `eye_r`):

    yaw  (degrees, + = character's left) = side * (eyeLookOut * 28.5 - eyeLookIn * 29.0)     side: +1 left eye, -1 right eye
    roll (degrees, + = down)             = eyeLookDown * 23.4 - eyeLookUp * 14.0

The four numbers are `key_out`, `key_in`, `key_up`, `key_down` of Face-Off's `eye_limits.json`.

If you would rather have nothing to set up, export with eye movement **Shapes**: the eyeballs then carry their own
`eyeLook*` morph targets and Live Link moves them directly.
