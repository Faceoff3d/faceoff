# Heads

## Choosing the head

Under **Head**, choose **Male** or **Female** to start from a ready-made head, or pick your own head mesh. The photos reshape
the head. You may switch to the other kind at any time; this clears the photos, pins and fit of that head, so switch before you
work.

The male head has two starting faces, and you begin from the one nearer the person:

- **Standard face**: a man of ordinary width at the cheekbones and jaw, with a fairly narrow skull.
- **Broad face**: a big, wide face with a square jaw, large around the eyes, nose and mouth. Choose **Male, broad face** to
  start with it.

Under **Head** you can change between the two at any time. Your photos and pins are kept, and a head that was already fitted
is fitted again from the new face. If you are not sure, try both and keep the one that looks nearer.

The ready-made heads have 52 ARKit face shapes, eyes, teeth and a mouth that opens without a hidden cavity. They are free of
any credit (see [Credits and licences](credits.md)).

## Several heads in one file

**Heads** lists every head in the file. Pick the one the panel works on, rename it after the character (the name is used for
its cameras and files), or delete it. Delete removes the head, its cameras and its photos from the file, and asks first.

## Size and parts

**Head size and parts** holds:

- **Resolution**: low, mid or high polygon count (for the male head about 891, 3,384 or 13,350 vertices). Your pins and the
  fit stay when you change it.
- **Scale**: the head's real size, from 0.01 to 100. **Set by head height** asks for the chin-to-crown height.
- **Parts**: twelve switches, two to a row: neck, back of head, ears, eyes, eyebrows, eyelids, nose, nostrils, mouth, chin
  and jaw, cheeks, forehead. A part switched off is hidden, not deleted; pins on it are kept and not used, and it still
  follows the fit. **All**, **Head only** and **Face only** set several at once. Use Face only before you make a texture for
  a head that will have its own hair. On a mesh of your own that is not open at the eyes, the mouth and the nostrils the
  last seven are greyed out; paint a vertex group named `part_nose` (or `part_eyelids`, `part_nostrils`, `part_mouth`,
  `part_chin`, `part_cheeks`, `part_forehead`) to set one yourself. There is no mouth socket switch: the default heads have
  no mouth cavity.

## Repair

If a file was changed outside Face-Off (a head removed by hand, its cameras left behind), the panel says the scene was damaged
and **Repair** removes what belonged to heads that are gone. **Show head** appears in red when the head is hidden.
