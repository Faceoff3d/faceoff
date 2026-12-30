// Face-Off eyelashes (P9-05). GPL-3.0-or-later, part of Face-Off Character Creator.
// MakeHuman's lash cards: the colour is a number, the strands come from the picture's alpha, blended: a hard cut
// broke the fine lower lashes into dark dashes and lost them at a distance. Only the lash cards are blended, and
// they stand in front of the eye and the lids, so nothing needs sorting on the Compatibility renderer.
shader_type spatial;
render_mode cull_disabled, diffuse_burley, blend_mix, depth_draw_opaque, shadows_disabled;

uniform vec3 colour : source_color = vec3(0.012, 0.009, 0.008);
uniform sampler2D lashes : filter_linear_mipmap, repeat_disable;
uniform float density : hint_range(0.2, 2.0) = 1.0;

void fragment() {
	ALBEDO = colour;
	ROUGHNESS = 0.55;
	ALPHA = clamp(texture(lashes, UV).a * density, 0.0, 1.0);
}
