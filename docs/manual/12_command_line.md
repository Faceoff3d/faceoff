# The command line

Everything the panel does on a head can also be done from a terminal, which is how scripts and AI assistants drive Face-Off. Both read
and write the same `session.json`, so either can carry on from the other.

```
python -I faceoff/cli.py --help
python -I faceoff/cli.py fit --blend head.blend --object Head --photos 2.jpeg 3.jpeg
```

The commands are listed with their help text in the [command reference](reference/cli.md). Every command takes `--help`.
A fit writes check pictures (`check_<photo>.jpg`): the photo with the head's net and the pins on it, and a line per photo with the
miss in pixels. Pins are written as `photo:x1,y1>x2,y2`.

The system Python is found as `python`; set `FACEOFF_PYTHON` to use another. `FACEOFF_OUT_DIR` sets where output goes.

Hair has its own command, which does what the Hair section of the panel does:

```
python -I faceoff/cli.py hair --list --kind scalp
python -I faceoff/cli.py hair --session out/session.json --slot scalp --style short02 --lift 2 --colour dark_brown
python -I faceoff/cli.py hair --session out/session.json --slot scalp --remove
python -I faceoff/cli.py hair --session out/session.json --make guides
```

The slots are `scalp`, `beard`, `moustache` and `brows`; a colour is a name from the panel or `#rrggbb`. See [Hair](16_hair.md).
