# Hair

The **Hair** section puts hair, a beard, a moustache or stubble, and eyebrows on the head. Every style is a ready-made
shape from the library; it is fitted to your head and follows the photo fit. Nothing in this section changes the fit or
the head mesh.

## Choosing a style

1. Choose what to look at: **Hair**, **Beard**, **Moustache** (which also holds stubble) or **Eyebrows**. Each has its own place on the head,
   so you can have all four at once.
2. Narrow the list if you like: **Who** (All, Men, Women), the search box, and **More filters** for length, texture and form.
   **Clear filters** shows everything again.
3. Click the big picture to open the grid of styles, and click one. It goes on the head at once. Choosing another one
   swaps it. **None** at the top of the grid takes the style off.
4. **<** and **>** put the previous or the next style of the list on the head, for quick trying.

Under the pictures, the Current box shows the style on the head, its name, and where it comes from and under what licence, for
example "short02, MakeHuman, CC0". A style under CC-BY needs its author named when you publish; the line says so.

## Adjusting

- **Lift** moves the style away from the head (plus) or into it (minus), from -5 to +10 mm. Use it if hair sinks into the
  scalp or floats.
- **Volume** makes it fuller or flatter, from 0.8 to 1.3.
- **Remove** takes the style off. Taking off eyebrow hair shows the head's own eyebrows again.

Each change is one step of Blender's undo (Ctrl+Z).

## Colour

Pick one of the twelve colours: Black, Dark brown, Brown, Light brown, Dark blonde, Blonde, Platinum, Auburn, Red, Grey,
White, or Original (the style's own colour). **Custom** takes any colour from the picker beside it.

- **Root shade** makes the hair darker at the roots, from 0 (even) to 1.
- **Shine** makes the hair glossier, from 0 (matt) to 1.
- **Match hair** (beard, moustache and eyebrows) gives them the colour of the hair on the head. Picking a colour for them
  yourself turns it off.

A colour changes only the material's colour, never the picture, so it shows at once. The material is made for game
engines: the hair is cut out with a hard edge (alpha clip) and drawn from both sides, so it exports as masked and
double-sided.

**Refresh library** reads the styles again, including any you have put in your own hair folder.

## Hair for a game

Every style comes in three levels of detail and three qualities. Quality PS2 keeps about 800 triangles and a 512 px picture
for the closest level, Game about 3,000 triangles and 1024 px, High the style as it is in the library. Level 0 is for the
camera close by, level 1 for a medium distance and level 2 is a plain one-colour shell for far away (eyebrows have no level
2). The panel shows the count for the quality you picked, for example "Hair: 784 / 300 / 94 triangles, 512 px". Make level
copies for export adds hidden copies named `_LOD0` to `_LOD2` that follow the head; each carries the distances (0 to 8 m,
8 to 20 m, beyond) at which a game should switch them. The copies follow later changes of style and colour. These numbers
are proposals, not yet agreed. The [Export](export_draft.md) panel carries the levels to Godot and Unreal FBX by itself,
without the copies. At PS2 quality a heavy
style loses cards, so its outline from some sides is thinner than the full style; Game quality keeps nearly all of it.

## Making a style

The button Make a style... (under the Current box) makes a hair style of your own and puts it on the head:

- **Buzz cut**: one length all over (0.3 to 12 mm), with the hairline raised or the temples receding if you like.
- **Fade or taper**: longer on top, short at the sides, fading to skin from low (0) to high (1).
- **Grow hair**: real locks of hair (cards) grown from the scalp over a short base layer. Set the length on top (8 to 80 mm)
  and at the sides, a fade under it, the **Direction** (Side part, Combed back, Combed forward, or Up and out for curls),
  where the **Part** is, **Curl** (0 straight to 1 tight coils), **Clump** (narrow or wide locks), **Volume** and
  **Density**. A grown style stays within about 3,000 triangles.

**Seed** gives another version of the same settings; the same settings and seed always give the same style. The style is
saved in your own hair folder and listed with the others (author "Made in Face-Off"). Beards, moustaches and stubble are
not offered.

You can change these values again in the panel Blender shows in the lower left of the 3D view right after the button
(or press F9): the same style is made again, not a second one.

Face-Off comes with 25 styles of its own (names starting with `fo_`): two buzz cuts, a grey buzz cut, a receding buzz,
a crew cut, a taper, low, mid and high fades, 360 waves, a side part, a slick back, an undercut, a textured crop, short
coily hair, a short curly top with a fade, medium curls, a curly bob, a round afro, twists, locs, box braids, cornrows,
a top knot and a low bun. They are free to use for anything (CC0). Many more of the common cuts, such as a quiff,
curtains, bobs, long hair, ponytails and braids, are among the other styles: type the word in the search field.

## Use my guides

When none of the ready-made shapes is the cut you want, comb it yourself and let Face-Off build the hair along your
strands.

1. Select the head and choose Add > Curve > Empty Hair. Blender adds an empty set of hair curves that sits on the head.
2. Switch to Sculpt Mode. Add strands with the Add brush and shape them with Comb, Snake Hook and the other hair
   brushes. A few dozen strands are enough: they show Face-Off which way the hair goes and how long it is.
3. Go back to Object Mode, open the Hair section and press **Use my guides**. Give the style a name and press OK.

The result is a hair style like any other: real locks of hair along your strands, more of them filled in between, and a
short layer underneath. It goes on the head, follows the fit, takes a colour and is kept in your own hair folder. Your
curves are hidden, not deleted: change them and press the button again for another version.

- **Fill between the guides** adds locks between your strands, shaped like the ones beside them. Turn it off to keep only
  your own strands. **Reach (mm)** says how far from a strand the scalp is filled; 0 works it out from how far apart your
  strands are.
- **Clump** makes narrow or wide locks, **Density** how thick the layer underneath is.
- Strands that do not start on the head, or are shorter than 4 mm, are left out, and the panel says how many.
- A style stays within about 3,000 triangles, however many strands you draw.

An ordinary curve drawn by hand works too. If the file holds more than one curve object, click the one with your strands
first.

## From the command line

`cli.py hair --list` lists the styles; `cli.py hair --session <dir>/session.json --slot scalp --style short02 --lift 2
--volume 1.1 --colour dark_brown` does what the panel does. `cli.py hair --make grow --length 40 --direction side --part 0.5` makes a style like the button Make a
style..., and `cli.py hair --params <file>.json` makes one from saved settings (the `generator` block of a style's
`hair.json`). `cli.py hair --session <dir>/session.json --make guides` does what **Use my guides** does, with the curves
saved in the session's .blend (`--guides <name>` when there are several). See [The command line](12_command_line.md).
