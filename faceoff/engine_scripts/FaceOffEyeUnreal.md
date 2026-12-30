# Face-Off eyes in Unreal Engine: material recipe

Written 2 December 2026 for P9-02 and P9-05. **Not tested**: no Unreal project was opened for it. It describes how
to rebuild the materials of `faceoff/eye_materials.py` and `faceoff/eye_details.py` with Unreal's material nodes;
the Godot shaders beside this file (`faceoff_eye.gdshader` and the others) are the worked reference for the maths.

## Axes and units

A Face-Off eyeball looks along -Y with +Z up in Blender, and its origin is its rotation centre. After FBX or glTF
import into Unreal, check which local axis points out of the pupil (place the mesh, look at its pivot) and use that
axis wherever this recipe says "forward". Lengths below are in centimetres, as Unreal's local space is: eye radius
1.2, iris radius 0.585, iris plane 1.0418 in front of the centre.

## Eyeball (Game level): Default Lit, opaque

1. Shading Model Default Lit, Blend Mode Opaque. No translucency.
2. Inputs: `LocalPosition` (Transform Position, absolute world to local), the camera vector into the surface in
   local space (Transform Vector, world to local, of `-CameraVector`), the vertex normal in local space.
3. `Refract(view, normal, 1 / 1.376)` (a Custom node with HLSL `refract` is the simplest).
4. `over = dot(LocalPosition, forward) - 1.0418`; `t = clamp(over / max(-dot(refracted, forward), 0.15), 0, 0.4)`;
   `hit = LocalPosition + refracted * t`; `r = length(hit without its forward part) / 0.585`.
5. Colour: pupil where `r < pupil_mm / 11.7`; iris `lerp(inner, outer, smoothstep(0.25, 0.9, r))` times the
   fibre map sampled at (angle / 2 pi, (r - pupil) / (1 - pupil)); dark ring `ring_darkness * smoothstep(1 - 2 *
   ring_width, 1, r)`; white from the sclera map on the mesh UVs, tinted, darkened towards the edge of the ball;
   blend iris to white over r = 0.93 to 1.07, and use the white wherever `over < 0`.
6. Roughness 0.06 inside the cornea circle, 0.30 on the white. Specular 0.5.

`BumpOffset` would give a similar iris shift with fewer nodes, but it works in tangent space and breaks at grazing
views; the ray above needs no tangents.

## Eyeball (High level)

The High mesh has the cornea bulge, so the same material works unchanged and the iris lies up to 0.27 cm behind
the surface. Add Clear Coat (1.0 on the cornea, 0.45 on the white; coat roughness 0.025 and 0.12). Unreal's own Eye
shading model can be used instead, but it expects Epic's eye mesh and UV layout, which Face-Off's eyeball does not
have; do not use MetaHuman eye assets (their licence does not allow it).

## Eye shadow shell

Unlit, Blend Mode Modulate, two-sided, no depth write. Emissive Colour = vertex colour (white means no change).

## Tear line

Translucent, Default Lit (Surface TranslucencyVolume or ForwardShading), opacity 0.2, roughness 0.02, specular 1,
no shadow casting.

## Eyelashes

Masked, two-sided, Opacity Mask from the lash picture's alpha (clip 0.5), base colour a near-black parameter,
roughness 0.55.

## Look controls

Not written yet: the Anim Blueprint recipe for aiming the eyes needs the eye bones of Phase 8 (P8-02) and the
export of P9-06. The limits to use are in `faceoff/data/eyes/eye_limits.json`.
