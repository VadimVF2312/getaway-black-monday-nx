#ifdef VERTEX
out vec2 uv;
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
    uv = vec2(p.x, 1.0 - p.y);
}
#else
// width, height, current, previous | blend, out_width, out_height, options
layout(std140, binding = 0) uniform Blit { uvec4 a, b; };
layout(std430, binding = 4) readonly buffer B4 { uint pixels[]; };
in vec2 uv;
layout(location = 0) out vec4 color;

vec4 texel(uint base, int x, int y) {
    uint cx = uint(clamp(x, 0, int(a.x) - 1)), cy = uint(clamp(y, 0, int(a.y) - 1));
    return unpackUnorm4x8(pixels[base + cy * a.x + cx]);
}

// Sharp bilinear: whole source pixels stay flat and only their borders blend.
vec3 scaled(uint base) {
    vec2 size = vec2(a.xy);
    vec2 scale = max(floor(vec2(b.yz) / size), vec2(1.0));
    vec2 t = uv * size, d = fract(t) - 0.5, region = 0.5 - 0.5 / scale;
    vec2 p = floor(t) + (d - clamp(d, -region, region)) * scale;
    ivec2 o = ivec2(floor(p));
    vec2 f = fract(p);
    return mix(mix(texel(base, o.x, o.y), texel(base, o.x + 1, o.y), f.x), mix(texel(base, o.x, o.y + 1), texel(base, o.x + 1, o.y + 1), f.x), f.y).rgb;
}

void main() {
    vec3 c = scaled(a.z);
    if (b.x != 0u) c = (c + scaled(a.w)) * 0.5;
    color = vec4(c, 1.0);
}
#endif
