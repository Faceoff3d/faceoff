# Tutorial 4: Expressions and a recorded take

Start from the fitted head of tutorial 1.

1. In **Expressions (ARKit)** press **Create**. The head now has 52 shapes.
2. Open **Expression sliders** and move **jawOpen** and **mouthSmile** to see them. **Reset values** puts the face back.
3. Press **Example** to see a short test animation, then remove it with **Clear animation**.
4. In **Load and save animation** press **Load CSV** and pick `tests/data/sample_livelinkface.csv` (a short Live Link Face
   recording in the repository). An action named after the file appears and the head moves.
5. Press **Save animation as CSV** and load that file again: the curves are the same.

Result: a moving head, with its animation in an action you can edit in Blender's animation editors. To drive the head from your
webcam or a video instead, see **Live** and **Animation from video** in [Expressions and animation](../09_expressions_animation.md).
