# Face-Off 3D

A free Blender add-on for Windows that fits a 3D head to pictures of one person, paints its skin from those
pictures, and exports it for games.

**[Download Face-Off 3D 1.0 for Windows](https://github.com/Faceoff3d/faceoff/releases/latest)** ·
[Website](https://faceoff3d.github.io) · [User manual](docs/manual/index.md)

## Install

1. Install [Blender](https://www.blender.org) 5.0 or newer (tested with 5.0.1) on 64-bit Windows.
2. Download the zip from the releases page and unzip all of it.
3. Close Blender and double-click `Install Face-Off.bat`. It looks for Python 3.12 and the packages it needs, asks
   before it downloads anything, installs the add-on and checks that it starts.
4. In Blender, with the mouse over the 3D view, press **Shift Q**, then **A**.

The installer is not signed, so Windows may show "Windows protected your PC". Choose **More info**, then
**Run anyway**, if you trust the file. The SHA-256 of each download is listed with the release.

## What it does

* Fits one of three built-in heads, or your own head mesh, to one or more pictures, with pins for correction by hand.
* Bakes the skin texture from the pictures.
* Adds eyes, hair from a library of free styles, ARKit face shapes, face bones and a simple body.
* Exports to Godot, Unreal, MetaHuman, FBX, glTF and OBJ.

## What to expect

A likeness is approximate. One front picture says nothing about depth, so the profile is guessed. In the project's
own test on 20 made-up faces, extra AI-generated views did not clearly beat one front picture. Real photos from
several angles and a few hand pins make the biggest difference. The Unreal export was last checked in Unreal
Engine 5.8; MetaHuman rigging and assembly after the export are untested.

## Privacy and consent

Face-Off runs on your computer and sends nothing over the internet. If you make missing views with an online
image service, those pictures go to that service. Use only pictures of yourself, or of people who agreed.

## Source

`faceoff/` is the add-on, `installer/` is the installer, `tools/` builds them.

```powershell
py -3.12 -I tools/build_release.py
```

builds the add-on zip into `dist/` (needs Blender 5.0). The command line is `py -3.12 -I faceoff/cli.py --help`;
set `FACEOFF_PYTHON` to your Python 3.12 first. The test suite needs private test photos and is not published.

## Licence and credits

Copyright © 2026 Gamal Sheridan. GPL-3.0-or-later (`LICENSE`). Hair, heads and other assets have their own
licences, listed in `CREDITS.md` and `assets/ASSETS.md`; CC-BY hair styles need their author named if you publish
something made with them.

Blender is a trademark of the Blender Foundation. This project is not affiliated with it.
