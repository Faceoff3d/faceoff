# Installing and updating Face-Off

## What you need

- Blender 5.0 or newer, on Windows (64-bit). Other systems are not tested and not promised.
- A separate Python on your computer with numpy, Pillow, scipy and mediapipe. Face-Off does its heavy sums there because
  Blender's own Python is far too slow for them. In Face-Off's preferences, press **Check requirements**: it says which
  of these are missing.

## Install

1. In Blender open **Edit > Preferences > Get Extensions**.
2. Open the menu at the top right and choose **Install from Disk**, then pick `faceoff-<version>.zip`.
3. Restart Blender.
4. Press **Shift Q**, then **A** in the 3D view to turn Face-Off on. The **Face-Off** tab appears in the sidebar.

To remove it: **Edit > Preferences > Get Extensions > Face-Off > Uninstall**. Your settings stay in Blender's config
folder (the **Open** button beside the defaults shows where), so a later install finds them again.

## Updates

Face-Off never looks for updates and never connects to the internet. Blender can do it for you from a repository, which is
a folder holding the zips and a list (`index.json`).

For the maker: put each new zip into the repository folder with

```
python -I tools/publish_repo.py dist/faceoff-<version>.zip --repo-dir <the folder>
```

The folder can be on your computer, on a network share or on a web host.

For the user, once: **Edit > Preferences > Get Extensions > Repositories > + > Add Remote Repository** (or **Add Local Repository** for a folder), then enter the address of the repository. After that Blender shows **Update available** beside
Face-Off, and the update keeps your settings and your sessions.

Blender's own **Allow Online Access** switch decides whether it may reach a web address. A repository on your own
computer needs no online access.

## Privacy

Face-Off talks only to its own helper program on your computer (a connection that never leaves it). It sends nothing
anywhere. Your photos stay where they are; the add-on reads them and writes its pictures and sessions beside your files.
