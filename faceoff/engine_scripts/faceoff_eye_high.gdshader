// Face-Off eye, High level (P9-02). GPL-3.0-or-later, part of Face-Off Character Creator.
// For the High eyeball, whose mesh carries the cornea bulge: the ray enters through the bulge, so the iris lies up
// to 2.7 mm behind the surface. Still one opaque surface with no screen texture (the Compatibility renderer has
// no refraction pass to rely on); it adds a clear coat for the tear film where the renderer has one.
// The same maths as the Blender node group FaceOff_EyeShader (faceoff/eye_materials.py).
shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;

// Axes: Face-Off's eyeballs look along -Y with +Z up in Blender. glTF export turns that into +Z forward and
// +Y up, which is what this shader expects in the mesh's own space. The mesh is in metres.
uniform vec3 iris_inner : source_color = vec3(0.16, 0.06, 0.02);
uniform vec3 iris_outer : source_color = vec3(0.06, 0.02, 0.01);
uniform float ring_darkness : hint_range(0.0, 1.0) = 0.5;
uniform float ring_width : hint_range(0.02, 0.4) = 0.12;
uniform float pupil_mm : hint_range(2.0, 8.0) = 4.0;
uniform vec3 sclera_tint : source_color = vec3(1.0, 1.0, 1.0);
uniform float veins : hint_range(0.0, 1.0) = 0.3;
uniform float wetness : hint_range(0.0, 1.0) = 1.0;
uniform float iris_depth : hint_range(0.0, 1.0) = 1.0;
uniform float iris_scale : hint_range(0.8, 1.0) = 1.0;      // eye_materials.iris_scale: smaller in a low lid opening
uniform float eye_radius = 0.012;
uniform float iris_plane = 0.010418;      // metres in front of the centre (eyes.shape(R)["iris_plane"])
uniform vec4 uv_rect = vec4(0.0, 0.0, 1.0, 1.0);   // where this eye's picture sits in the mesh's UVs (x, y, w, h)
uniform sampler2D sclera_map : source_color, filter_linear_mipmap, repeat_disable;
uniform sampler2D iris_detail : filter_linear_mipmap, repeat_enable;

const float IRIS_RADIUS = 0.00585;
const float CORNEA_IOR = 1.376;
const float TAU_ = 6.28318530718;

varying vec3 obj_pos;
varying vec3 obj_normal;
varying vec3 obj_cam;

void vertex() {
	obj_pos = VERTEX;
	obj_normal = NORMAL;
	obj_cam = (inverse(MODEL_MATRIX) * vec4(CAMERA_POSITION_WORLD, 1.0)).xyz;
}

void fragment() {
	vec3 p = obj_pos;
	vec3 n = normalize(obj_normal);
	vec3 v = normalize(p - obj_cam);                 // from the camera to the surface
	vec3 vr = refract(v, n, 1.0 / CORNEA_IOR);       // bent as it enters the eye
	float over = p.z - iris_plane;                   // how far the surface is in front of the iris plane
	float inside = step(0.0, over);
	float down = max(-vr.z, 0.15);                   // never divide by a grazing ray
	float t = clamp(over / down, 0.0, 0.004) * iris_depth * step(0.02, -vr.z);
	vec2 q = p.xy + vr.xy * t;                       // where the ray meets the iris plane
	float r = length(q) / (IRIS_RADIUS * iris_scale);
	float rp = pupil_mm / 11.7;

	// the iris: two colours, the fibre picture, a lighter collar, the dark outer ring, the pupil
	vec3 iris = mix(iris_inner, iris_outer, smoothstep(0.25, 0.9, r));
	float u = atan(q.y, q.x) / TAU_ + 0.5;
	float w = clamp((r - rp) / max(1.0 - rp, 0.05), 0.02, 0.98);
	iris *= -0.1 + 1.9 * texture(iris_detail, vec2(u, w)).r;
	iris += iris_inner * 0.2 * (1.0 - smoothstep(0.03, 0.22, r - rp));
	iris += iris * 0.9 * max(dot(normalize(q + vec2(0.00001)), vec2(0.5, -0.85)), 0.0) * smoothstep(0.3, 0.85, r);
	iris = mix(iris, vec3(0.004, 0.003, 0.003), ring_darkness * smoothstep(1.0 - 2.0 * ring_width, 1.0, r));
	iris = mix(iris, vec3(0.003), 1.0 - smoothstep(rp - 0.025, rp + 0.025, r));

	// the white: veins over an off-white, tinted, darker and pinker towards the corners, darker by the limbus
	vec3 flat_white = vec3(0.578, 0.546, 0.503);
	vec3 white = flat_white + (texture(sclera_map, (UV - uv_rect.xy) / uv_rect.zw).rgb - flat_white) * veins * 1.6;
	white *= sclera_tint;
	float rho = length(p.xy) / eye_radius;
	white *= vec3(0.84, 0.83, 0.83);
	white = mix(white, vec3(0.33, 0.16, 0.13), 0.7 * smoothstep(0.38, 0.95, rho));
	white = mix(white, vec3(0.05, 0.035, 0.03), 0.5 * ring_darkness * (1.0 - smoothstep(1.0, 1.28, r)));

	float sclera = max(smoothstep(0.93, 1.07, r), 1.0 - inside);
	float cornea = (1.0 - smoothstep(0.95, 1.15, length(p.xy) / IRIS_RADIUS)) * step(0.0, p.z);
	ALBEDO = mix(iris, white, sclera);
	ROUGHNESS = mix(0.32, 0.5, cornea);
	SPECULAR = 0.5;
	CLEARCOAT = wetness * mix(0.45, 1.0, cornea);
	CLEARCOAT_ROUGHNESS = mix(0.12, 0.025, cornea);
}
