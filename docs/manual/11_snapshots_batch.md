# Snapshots and batch fitting

## Snapshots

A snapshot keeps the pins, the cameras and the fitted shape. **Save snapshot** before you try something else; **Restore** brings
it back exactly. **Compare** shows how far the head moved since, or between any two snapshots, as a table, as a flip between the
two and as a difference map in millimetres. Snapshots can be renamed and deleted, and they survive saving and reopening the
file. Face-Off also keeps a snapshot by itself before **Fit again** and **Start over**.

The same from the command line: `cli.py snapshot` (see [The command line](12_command_line.md)).

## Batch fitting

`cli.py batch --in <folder> --out <folder>` fits every person folder it finds: one command, one summary table and a report page.
A broken entry is reported without stopping the others. Up to four people run at a time, fewer on a computer with little
memory free (each takes about 4 GB); `--jobs N` sets the number yourself. The result folder must be new or empty: run again with `--resume` to
skip the people already finished, or `--force` to fit everyone again (the old folders are moved aside, never overwritten).
`--texture` also makes each texture, `--game-texture 1024` a game texture and `--export godot4` (or another target) the
head's files for a game engine. The window's Edit menu has **Face-Off batch...** for the same job in the background. See
[Tutorial 7](tutorials/07_batch.md).
