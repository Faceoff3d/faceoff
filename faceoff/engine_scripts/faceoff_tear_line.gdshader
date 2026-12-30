// Face-Off tear line (P9-05). GPL-3.0-or-later, part of Face-Off Character Creator.
// The thin line of fluid along the lower lid: almost clear and very glossy, so it catches a bright edge.
shader_type spatial;
render_mode blend_mix, cull_disabled, depth_draw_never, specular_schlick_ggx, shadows_disabled;

uniform float alpha : hint_range(0.0, 1.0) = 0.2;
uniform float roughness : hint_range(0.0, 1.0) = 0.02;

void fragment() {
	ALBEDO = vec3(0.9);
	ALPHA = alpha;
	ROUGHNESS = roughness;
	SPECULAR = 1.0;
}
