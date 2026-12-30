# Face bones

Game engines turn eyes and jaws with bones. The **Face bones** section adds a small skeleton to the head: neck,
head, jaw and two eyes, and four eyelid bones if you choose them.

- Choose **Bones**, then **Add face bones**. The bones follow every fit. **Rebuild**, **Update** and **Remove**
  appear once the head has them.
- **Face drive**: with **Shapes own the skin** (the usual choice) the 52 expression shapes move the face as
  before, and the bones turn the eyeballs and follow the jaw. With **Jaw and lids by bone** the jaw and lid bones
  bend the skin, and each jaw and blink shape gets a companion shape that takes the bone's part out again, so the
  face still looks as the shape did. Writing the shapes again later (Update in Expressions) is safe in both.
- **Add test animations** puts six clips on the head as tracks you can play in Blender (`test_rom` plays; solo
  another track to see it). The button beside it takes them off.
- **Export test clips...** writes the head with its bones, the 52 shapes, the six test clips and the head's own
  animations as GLB or FBX, for Godot or Unreal Engine, with a driver script and a recipe beside it.
- **Check in Godot** exports the head to a folder beside the session and opens it in Godot 4 without a window;
  the panel then shows CHECK PASS or what was wrong. It needs Godot 4 (found by itself, or set `GODOT_EXE`) and
  the Face-Off source folder, which holds the check.
- A character that already has its own skeleton keeps its bones and weights; only the missing face bones are
  added under its head bone. Its eyes, teeth and tongue move over to the new bones; **Remove** puts them back.

## Weights

The **Weights** sub-panel shows how the head is bound, for example "Weights: 3,384 vertices, max 2 per vertex,
symmetric".

- **Rebuild weights** binds the head and its parts to the bones again.
- Choose a bone and press **Show weights** to colour the head by that bone's weights (press it again to go
  back). With **Shapes own the skin** the skin hangs on head and neck only.

The default heads have no teeth or tongue, so an open jaw shows nothing inside the mouth.
