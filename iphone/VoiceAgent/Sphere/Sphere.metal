// The voice sphere: tens of thousands of beads on a sphere whose surface folds with 3D noise.
// The louder the agent's voice (energy), the deeper the folds and the brighter the beads. Highlights stay silver;
// mid-tones and rims take a cool cyan-to-magenta gradient that drifts with the folds.
#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    float4x4 viewProjection;
    float4x4 model;
    float time;
    float energy;     // smoothed voice level, 0 to 1
    float pointSize;  // bead diameter in pixels, times the camera distance
    float tint;       // strength of the color gradient, 0 = pure monochrome
};

struct Bead {
    float4 position [[position]];
    float size [[point_size]];
    float3 color;
};

// Simplex noise, Ashima Arts / Stefan Gustavson (MIT).
static float3 mod289(float3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
static float4 mod289(float4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
static float4 permute(float4 x) { return mod289(((x * 34.0) + 1.0) * x); }
static float4 taylorInvSqrt(float4 r) { return 1.79284291400159 - 0.85373472095314 * r; }

static float snoise(float3 v) {
    const float2 C = float2(1.0 / 6.0, 1.0 / 3.0);
    const float4 D = float4(0.0, 0.5, 1.0, 2.0);
    float3 i = floor(v + dot(v, C.yyy));
    float3 x0 = v - i + dot(i, C.xxx);
    float3 g = step(x0.yzx, x0.xyz);
    float3 l = 1.0 - g;
    float3 i1 = min(g.xyz, l.zxy);
    float3 i2 = max(g.xyz, l.zxy);
    float3 x1 = x0 - i1 + C.xxx;
    float3 x2 = x0 - i2 + C.yyy;
    float3 x3 = x0 - D.yyy;
    i = mod289(i);
    float4 p = permute(permute(permute(i.z + float4(0.0, i1.z, i2.z, 1.0))
                               + i.y + float4(0.0, i1.y, i2.y, 1.0))
                       + i.x + float4(0.0, i1.x, i2.x, 1.0));
    float3 ns = 0.142857142857 * D.wyz - D.xzx;
    float4 j = p - 49.0 * floor(p * ns.z * ns.z);
    float4 x_ = floor(j * ns.z);
    float4 y_ = floor(j - 7.0 * x_);
    float4 x = x_ * ns.x + ns.yyyy;
    float4 y = y_ * ns.x + ns.yyyy;
    float4 h = 1.0 - abs(x) - abs(y);
    float4 b0 = float4(x.xy, y.xy);
    float4 b1 = float4(x.zw, y.zw);
    float4 s0 = floor(b0) * 2.0 + 1.0;
    float4 s1 = floor(b1) * 2.0 + 1.0;
    float4 sh = -step(h, float4(0.0));
    float4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
    float4 a1 = b1.xzyw + s1.xzyw * sh.zzww;
    float3 p0 = float3(a0.xy, h.x);
    float3 p1 = float3(a0.zw, h.y);
    float3 p2 = float3(a1.xy, h.z);
    float3 p3 = float3(a1.zw, h.w);
    float4 norm = taylorInvSqrt(float4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
    p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
    float4 m = max(0.6 - float4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
    m = m * m;
    return 42.0 * dot(m * m, float4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

// Cyan, blue, violet, magenta, for s from 0 to 1.
static float3 palette(float s) {
    const float3 cyan = float3(0.15, 0.78, 1.0), blue = float3(0.22, 0.4, 1.0);
    const float3 violet = float3(0.58, 0.3, 1.0), magenta = float3(1.0, 0.3, 0.78);
    if (s < 0.35) return mix(cyan, blue, s / 0.35);
    if (s < 0.65) return mix(blue, violet, (s - 0.35) / 0.3);
    return mix(violet, magenta, (s - 0.65) / 0.35);
}

static float amplitude(float energy) { return 0.04 + 0.60 * energy; }

// The folded surface for the bead at direction d; h is its height above the unit sphere.
// Only part of the sphere folds at a time (mask), the rest stays round. Folds cave in more than they bulge,
// and slide sideways over the round part, as in the reference.
static float3 surface(float3 d, float t, float energy, thread float &h) {
    float3 q = d * 0.6 + float3(0.0, 0.0, t * 0.18);
    float3 w = float3(snoise(q + 11.3), snoise(q + 37.1), snoise(q + 71.7));
    float mask = smoothstep(-0.3, 0.35, snoise(d * 0.55 + float3(t * 0.06, -t * 0.04, 5.0)));
    float n = snoise(d * 0.7 + w * (0.5 + 0.4 * energy) + float3(t * 0.23, -t * 0.17, t * 0.11));
    n += 0.05 * snoise(d * 1.6 + w * 0.4 - t * 0.31);
    h = (n > 0.0 ? 0.6 * n : n) * amplitude(energy) * (0.2 + 0.8 * mask);
    float3 slide = (w - d * dot(w, d)) * (0.35 * energy * mask);
    return normalize(d + slide) * (1.0 + h);
}

vertex Bead sphere_vertex(uint vid [[vertex_id]],
                          const device float4 *beads [[buffer(0)]],
                          constant Uniforms &u [[buffer(1)]]) {
    float3 d = normalize(beads[vid].xyz);
    float seed = beads[vid].w;
    float t = u.time, e = u.energy;

    // Surface normal from two nearby points on the folded surface.
    float3 up = abs(d.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0);
    float3 t1 = normalize(cross(up, d));
    float3 t2 = cross(d, t1);
    float3 d1 = normalize(d + t1 * 0.03), d2 = normalize(d + t2 * 0.03);
    float h0, h1, h2;
    float3 p0 = surface(d, t, e, h0);
    float3 n = normalize(cross(surface(d1, t, e, h1) - p0, surface(d2, t, e, h2) - p0));
    if (dot(n, d) < 0.0) n = -n;

    // Where the surface bulges most, a few beads come loose and drift outward.
    float bulge = saturate(h0 / amplitude(e));
    float loose = step(0.95, fract(seed * 7.31)) * smoothstep(0.5, 1.0, bulge) * e;
    float3 pos = p0 + n * ((seed - 0.5) * 0.014 + loose * (0.03 + 0.15 * fract(seed * 13.7)));

    float4 world = u.model * float4(pos, 1.0);
    float3 wn = normalize((u.model * float4(n, 0.0)).xyz);
    Bead out;
    out.position = u.viewProjection * world;
    out.size = u.pointSize / out.position.w * mix(0.75, 1.2, fract(seed * 3.7)) * (1.0 - 0.4 * loose);

    out.size *= smoothstep(-0.1, 0.15, wn.z);  // beads facing away are hidden, softly, so the back never shows through

    // Monochrome light from the top left, dark creases, brighter as the voice gets louder.
    float3 L = normalize(float3(-0.55, 0.7, 0.55));
    float diffuse = pow(saturate(dot(wn, L) * 0.6 + 0.4), 1.2);
    float crease = smoothstep(-0.9, 0.5, h0 / amplitude(e));
    float rim = pow(1.0 - saturate(wn.z), 2.2) * (0.4 + 0.9 * saturate(wn.x + 0.3));  // brightest on the right edge
    float light = (0.3 + 0.95 * diffuse) * (0.5 + 0.5 * crease) + 0.08 * rim;
    light *= 0.8 + 0.7 * pow(fract(seed * 5.3), 4.0);  // a few beads catch more light: the sparkle
    light *= mix(0.45, 2.2, smoothstep(0.0, 0.7, e));

    // Color: cyan at the top left through blue and violet to magenta at the bottom right, moved by the folds.
    float s = saturate(0.5 + 0.3 * wn.x - 0.3 * wn.y + 0.3 * snoise(d * 0.9 + float3(0.0, t * 0.05, 3.0)));
    float colorful = u.tint * saturate(0.8 + 0.6 * rim + 0.3 * (1.0 - crease));
    // A soft roll-off instead of clipping, so loud highlights go silver without washing the color out.
    out.color = 1.0 - exp(-1.5 * light * mix(float3(0.9, 0.92, 0.95), palette(s), colorful));
    return out;
}

fragment float4 sphere_fragment(Bead in [[stage_in]], float2 pc [[point_coord]]) {
    float2 c = pc * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard_fragment();
    // Each bead is a tiny lit ball.
    float3 bn = float3(c.x, -c.y, sqrt(1.0 - r2));
    float facing = saturate(dot(bn, normalize(float3(-0.5, 0.6, 0.65))));
    float shade = 0.3 + 0.7 * facing * facing + 0.5 * pow(facing, 16.0);  // and a glint on top
    return float4(in.color * shade, 1.0);
}
