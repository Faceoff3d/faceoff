# Tutorial 7: Batch fitting

1. Put each person's photos in their own folder inside one folder. A `character.json` beside the photos may name the
   head (`{"head": "female"}`) and other choices per person (see below).
2. Run `python -I faceoff/cli.py batch --in <the folder> --out <a result folder>`. The result folder must be new or
   empty.
3. Open `batch_report.html` in the result folder: one row per person with the miss figures. The same table is in
   `batch_report.csv`.
4. To carry on after a stop, run the same command with `--resume`: finished people are skipped. Without `--resume` or
   `--force` the command refuses a result folder that is not empty.

A broken folder is reported in the table with its reason; the others still finish, and the command ends with exit
code 1.

## The texture and the game texture

- `--texture` also bakes each person's head texture from the photos.
- `--game-texture 1024` also makes a game texture from that texture, the same way `cli.py game-texture` does. The size
  can be 256, 512, 1024 or 2048. It turns on `--texture` by itself. The other options of `cli.py game-texture` have
  `game-` in front: `--game-shading 0.3`, `--game-sharpen 0.3` and `--game-palette 256` (for a 256-colour look). They
  need `--game-texture`.
- The picture is saved as `<head>_game_<size>.png`, or `<head>_game_<size>_p256.png` with the palette, beside the
  texture in the person's result folder. The report's "Game texture" column names it, gives its size and links to it.

One person can ask for something different in their `character.json`:

```json
{"head": "female", "game_texture": 512}
{"game_texture": {"size": 256, "palette": 256}}
{"game_texture": false}
```

A size, or a set of `size`, `shading`, `sharpen` and `palette`, overrides the command's options for that person. Options
the person leaves out come from the command, or from the `cli.py game-texture` defaults. `false` means no game texture
for that person. A wrong value is reported in that person's row, and the others still finish.

`--resume` skips people who are already done, even if they were done without a game texture. To add one to finished
people, run them again with `--force`: the old folder is kept beside the new one.

## Export for a game engine

`--export godot4` also writes each person's head for a game engine, into an `export` folder inside their result folder,
with the same files as **7  Export** and `cli.py export`. The other targets are `unreal5_fbx`, `unreal5_gltf`,
`fbx_games`, `glb`, `obj` and `metahuman` (see [Export](../export_draft.md) for what each needs). The export reads its own
files back and checks them; a person whose export fails is reported as failed, with the reason. Add `--texture` so the
exported head carries the texture from the photos.

One person can ask for something else in their `character.json`: `{"export": "obj"}`, or `{"export": false}` for no
export. In the window, **Face-Off batch...** has **Export for**. The report's "Export" column says what was written.

To export people who are already done, run them again with `--force`: `--resume` skips them.
