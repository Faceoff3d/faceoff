// Face-Off eye shadow shell (P9-05). GPL-3.0-or-later, part of Face-Off Character Creator.
// A thin cap over the lid opening that darkens what is behind it: the soft shadow where the lids meet the eye.
// Each vertex colour holds three numbers: red = how far in from the lid rim (0 on it, 1 in the middle), green =
// how much the point belongs to the upper lid, blue = the strength. Multiply blending, unlit, no depth write: no
// lighting cost and no sorting trouble on the Compatibility renderer. The same sums as Blender's FaceOff_EyeShadow.
shader_type spatial;
render_mode blend_mul, unshaded, cull_disabled, depth_draw_never, shadows_disabled;

uniform float strength : hint_range(0.0, 1.0) = 1.0;

void fragment() {
	float width = 0.5 + 0.35 * COLOR.g;
	float fall = 1.0 - smoothstep(0.0, width, COLOR.r);
	float deep = (0.50 + 0.28 * COLOR.g) * COLOR.b / 0.6;
	ALBEDO = vec3(1.0 - min(deep * fall, 0.92) * strength);
}
