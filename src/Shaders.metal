#include <metal_stdlib>
using namespace metal;

// ------------------------------------------------------------------ shared types

struct Frame {
    float4x4 viewProj;
    float4x4 lightVP;
    float4x4 invViewProj;
    float4 camPos;      // xyz, time
    float4 lightDir;    // xyz = direction toward the light
    float4 lightColor;  // rgb, intensity
    float4 camRight;
    float4 camUp;
    float4 tank;        // halfW, waterY, halfD, frontZ
    float4 params;      // focus distance, exposure, 1/shadowSize, projY
    float4 screen;      // w, h, 1/w, 1/h
};

struct Vtx { packed_float3 p; packed_float3 n; float2 uv; float2 aux; };

struct FishInst  { float4 posScale; float4 dirPhase; float4 prm; };   // prm: turn, amp, roll, seed
struct Species   { float4 a; float4 b; };                            // a: id, eyeX, eyeY, eyeR   b: finAlpha, scaleDensity, waveK, ampK
struct PlantInst { float4 base; float4 p2; float4 p3; };              // base: xyz,len  p2: az,e0,curl,width  p3: phase,hue,type,fold

constant float3 kSigma   = float3(0.14, 0.050, 0.042);   // water extinction per unit (1 unit = 20 cm)
constant float3 kFog     = float3(0.003, 0.020, 0.026);
constant float3 kScatter = float3(0.008, 0.016, 0.018);

constexpr sampler sLin(filter::linear, address::clamp_to_edge);
constexpr sampler sShadow(filter::linear, address::clamp_to_edge, compare_func::less_equal);

// ------------------------------------------------------------------ noise

float hash12(float2 p) {
    float3 p3 = fract(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
float hash13(float3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}
constexpr sampler sRep(filter::linear, address::repeat);

// value noise from baked lattice textures; smoothstep remap gives C1 interpolation from one bilinear fetch
float vnoise(float2 p, texture2d<float> N2) {
    float2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return N2.sample(sRep, (i + f + 0.5) / 256.0, level(0)).r;
}
float vnoise3(float3 p, texture3d<float> N3) {
    float3 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return N3.sample(sRep, (i + f + 0.5) / 64.0, level(0)).r;
}
float vnoise3h(float3 p) {   // hash-based, non-repeating (for single high-frequency lookups)
    float3 i = floor(p), f = fract(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float a = hash13(i),                   b = hash13(i + float3(1, 0, 0));
    float c = hash13(i + float3(0, 1, 0)), d = hash13(i + float3(1, 1, 0));
    float e = hash13(i + float3(0, 0, 1)), g = hash13(i + float3(1, 0, 1));
    float h = hash13(i + float3(0, 1, 1)), k = hash13(i + float3(1, 1, 1));
    return mix(mix(mix(a, b, u.x), mix(c, d, u.x), u.y), mix(mix(e, g, u.x), mix(h, k, u.x), u.y), u.z);
}
float fbm(float2 p, int oct, texture2d<float> N2) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < oct; i++) { s += a * vnoise(p, N2); p = float2(p.x * 1.62 - p.y * 1.18, p.x * 1.18 + p.y * 1.62) + float2(3.1, 1.7); a *= 0.5; }
    return s;
}
float fbm3(float3 p, int oct, texture3d<float> N3) {
    float s = 0.0, a = 0.5;
    for (int i = 0; i < oct; i++) { s += a * vnoise3(p, N3); p = float3(p.x * 1.6 - p.z * 1.2, p.y * 2.0 + p.x * 0.2, p.x * 1.2 + p.z * 1.6) + float3(3.1, 1.7, 5.3); a *= 0.5; }
    return s;
}

// ------------------------------------------------------------------ light helpers

float causticPat(float2 p, float t) {
    float2 i = p;
    float c = 1.0;
    const float inten = 0.005;
    for (int n = 0; n < 4; n++) {
        float tt = t * (1.0 - (3.5 / float(n + 1)));
        i = p + float2(cos(tt - i.x) + sin(tt + i.y), sin(tt - i.y) + cos(tt + i.x));
        c += 1.0 / length(float2(p.x / (sin(i.x + tt) / inten), p.y / (cos(i.y + tt) / inten)));
    }
    c /= 4.0;
    c = 1.17 - pow(c, 1.4);
    return pow(abs(c), 8.0);
}

// returns a multiplier for direct light (average ~1)
float3 causticLight(float3 P, constant Frame& F) {
    float3 L = F.lightDir.xyz;
    float depth = max(F.tank.y - P.y, 0.0);
    float2 q = P.xz + L.xz / L.y * depth;
    float2 p = q * 2.4 + float2(-250.0, -250.0);
    float t = F.camPos.w * 0.42 + 17.0;
    float spread = 0.02 + 0.018 * depth;
    float cr = causticPat(p, t);
    float cb = causticPat(p + float2(spread, spread * 0.6) * 2.0, t);
    float3 c = float3(cr, (cr + cb) * 0.5, cb);
    c = mix(c, float3(0.2), saturate(depth * 0.18));
    return 0.30 + 3.2 * c;
}

float shaftPattern(float3 p, constant Frame& F, texture2d<float> N2) {
    float3 L = F.lightDir.xyz;
    float depth = max(F.tank.y - p.y, 0.0);
    float2 q = p.xz + L.xz / L.y * depth;
    float t = F.camPos.w;
    float n = vnoise(q * 2.6 + float2(t * 0.07, t * 0.05), N2) * 0.6 + vnoise(q * 6.1 - float2(t * 0.09, -t * 0.04), N2) * 0.4;
    return pow(saturate(n * 1.5 - 0.3), 3.0) * 4.0;
}

float shadowVis(float3 P, constant Frame& F, depth2d<float> sm) {
    float4 lp = F.lightVP * float4(P, 1.0);
    float2 uv = lp.xy * float2(0.5, -0.5) + 0.5;
    if (any(uv < 0.0) || any(uv > 1.0)) return 1.0;
    float z = lp.z - 0.0012;
    float ts = F.params.z * 1.6;
    float s = 0.0;
    s += sm.sample_compare(sShadow, uv + float2(-0.75, -0.75) * ts, z);
    s += sm.sample_compare(sShadow, uv + float2( 0.75, -0.75) * ts, z);
    s += sm.sample_compare(sShadow, uv + float2(-0.75,  0.75) * ts, z);
    s += sm.sample_compare(sShadow, uv + float2( 0.75,  0.75) * ts, z);
    return s * 0.25;
}

float3 lightAt(float3 P, constant Frame& F) {
    float d = max(F.tank.y - P.y, 0.0) / max(F.lightDir.y, 0.3);
    return F.lightColor.rgb * F.lightColor.w * exp(-kSigma * d);
}

float3 envLight(float3 dir, float y, constant Frame& F) {
    float up = dir.y * 0.5 + 0.5;
    float3 top  = float3(0.70, 0.88, 0.88);
    float3 side = float3(0.09, 0.17, 0.16);
    float3 bot  = float3(0.17, 0.14, 0.09);
    float3 c = mix(bot, side, smoothstep(0.1, 0.5, up));
    c = mix(c, top, smoothstep(0.55, 1.0, up));
    float depth = max(F.tank.y - y, 0.0);
    return c * exp(-kSigma * depth * 0.7) * F.lightColor.w * 0.14;
}

float3 applyWater(float3 col, float3 P, constant Frame& F) {
    float3 cam = F.camPos.xyz;
    float frac = saturate((F.tank.w - P.z) / max(cam.z - P.z, 1e-3));
    float d = length(P - cam) * frac;
    float3 T = exp(-kSigma * d);
    float h = saturate(P.y / F.tank.y);
    float3 fog = kFog * F.lightColor.w * mix(0.35, 1.25, h * h);
    return col * T + fog * (1.0 - T);
}

struct Surf { float3 albedo; float rough; float3 f0; float trans; float ao; float3 emis; };

Surf surfDefault() {
    Surf s; s.albedo = 0.5; s.rough = 0.8; s.f0 = 0.04; s.trans = 0.0; s.ao = 1.0; s.emis = 0.0; return s;
}

float3 shade(float3 P, float3 N, float3 V, Surf s, constant Frame& F, float vis, float3 caus) {
    float3 L = F.lightDir.xyz;
    float3 Li = lightAt(P, F) * vis * caus;
    float nl = saturate(dot(N, L));
    float nv = saturate(dot(N, V)) + 1e-4;
    float3 H = normalize(V + L);
    float nh = saturate(dot(N, H)), vh = saturate(dot(V, H));
    float a = max(s.rough * s.rough, 0.002);
    float a2 = a * a;
    float dd = nh * nh * (a2 - 1.0) + 1.0;
    float D = a2 / (M_PI_F * dd * dd);
    float k = a * 0.5;
    float G = (nv / (nv * (1.0 - k) + k)) * (nl / (nl * (1.0 - k) + k));
    float3 Fr = s.f0 + (1.0 - s.f0) * pow(1.0 - vh, 5.0);
    float3 spec = D * G * Fr / (4.0 * nv);
    float3 diff = s.albedo / M_PI_F * nl;
    float3 trans = s.albedo / M_PI_F * saturate(dot(-N, L)) * s.trans;
    float3 col = Li * (diff + spec + trans);
    float3 Fa = s.f0 + (1.0 - s.f0) * pow(1.0 - nv, 5.0) * (1.0 - s.rough);
    col += s.albedo * envLight(N, P.y, F) * s.ao * (1.0 - Fa);
    col += envLight(reflect(-V, N), P.y, F) * Fa * s.ao * 1.6;
    col += s.emis;
    return col;
}

float3 perturbNormal(float3 P, float3 N, float h) {
    float3 dpdx = dfdx(P), dpdy = dfdy(P);
    float dhdx = dfdx(h), dhdy = dfdy(h);
    float3 r1 = cross(dpdy, N), r2 = cross(N, dpdx);
    float det = dot(dpdx, r1);
    float3 grad = sign(det) * (dhdx * r1 + dhdy * r2);
    return normalize(abs(det) * N - grad);
}

// ------------------------------------------------------------------ static geometry (sand, rock, wood, backdrop, surface)

struct VOut { float4 pos [[position]]; float3 wpos; float3 n; float2 uv; float2 aux; };

vertex VOut vStatic(const device Vtx* vb [[buffer(0)]], constant Frame& F [[buffer(1)]],
                    constant float4x4& VP [[buffer(2)]], uint vid [[vertex_id]]) {
    Vtx v = vb[vid];
    VOut o;
    o.wpos = float3(v.p);
    o.n = float3(v.n);
    o.uv = v.uv;
    o.aux = v.aux;
    o.pos = VP * float4(o.wpos, 1.0);
    return o;
}

float3 waterSurface(float3 P, constant Frame& F, texture2d<float> N2) {
    float t = F.camPos.w;
    float2 q = P.xz;
    float2 g = 0.0;
    const float4 W[6] = { float4( 0.8,  0.6, 3.1, 0.020), float4(-0.5,  0.9, 4.7, 0.014),
                          float4( 0.2, -1.0, 7.3, 0.008), float4(-0.9, -0.4, 11.0, 0.006),
                          float4( 0.6, -0.8, 17.0, 0.0035), float4(-0.3,  0.95, 23.0, 0.0025) };
    for (int i = 0; i < 6; i++) {
        float2 d = normalize(W[i].xy);
        float k = W[i].z, a = W[i].w;
        float ph = dot(d, q) * k + t * sqrt(9.8 * k) * 0.22;
        g += d * (a * k * cos(ph));
    }
    float2 nq = q * 9.0 + float2(t * 0.35, t * 0.22);
    float e = 0.05;
    float n0 = fbm(nq, 3, N2);
    g += float2(fbm(nq + float2(e, 0), 3, N2) - n0, fbm(nq + float2(0, e), 3, N2) - n0) / e * 0.010 * 9.0;
    float3 Nw = normalize(float3(-g.x, 1.0, -g.y));
    float3 I = normalize(P - F.camPos.xyz);
    float3 Nd = -Nw;
    float3 T = refract(I, Nd, 1.333);
    float3 R = reflect(I, Nd);
    float cosi = saturate(-dot(I, Nd));
    float3 reflCol = envLight(R, P.y - 0.6, F) * 0.55 + float3(0.01, 0.04, 0.05) * F.lightColor.w * 0.3;
    // the mirror picks up the bright plants/lit water; modulate with a soft pattern
    reflCol *= 0.8 + 0.5 * fbm(q * 3.0 + R.xz * 2.0 + t * 0.05, 3, N2);
    float3 col;
    if (dot(T, T) < 0.5) {
        col = reflCol;
    } else {
        float f0 = 0.02;
        float fr = f0 + (1.0 - f0) * pow(1.0 - cosi, 5.0);
        float lamp = pow(saturate(dot(T, F.lightDir.xyz)), 12.0);
        float3 sky = F.lightColor.rgb * F.lightColor.w * (0.12 + 2.0 * lamp);
        col = mix(sky, reflCol, saturate(fr * 1.5));
    }
    float glint = pow(saturate(dot(R, -F.lightDir.xyz) * -1.0 + 0.0), 1.0);
    col += F.lightColor.rgb * F.lightColor.w * 0.10 * pow(saturate(1.0 - abs(Nw.x * 5.0 + Nw.z * 3.0)), 10.0) * 0.6 * (1.0 - glint * 0.0);
    return col;
}

fragment float4 fStatic(VOut in [[stage_in]], constant Frame& F [[buffer(1)]], depth2d<float> sm [[texture(0)]],
                        texture2d<float> N2 [[texture(6)]], texture3d<float> N3 [[texture(7)]]) {
    float3 P = in.wpos;
    float3 N = normalize(in.n);
    float3 V = normalize(F.camPos.xyz - P);
    int mat = int(in.aux.x + 0.5);

    if (mat == 3) {   // backdrop / side panels: frosted, back-lit
        float y = saturate(P.y / F.tank.y);
        float3 c = mix(float3(0.002, 0.008, 0.012), float3(0.020, 0.075, 0.095), smoothstep(0.1, 1.0, y));
        c *= 0.85 + 0.3 * fbm(P.xy * 0.8 + 3.0, 3, N2);
        c *= F.lightColor.w * 0.22;
        return float4(applyWater(c, P, F), 1.0);
    }
    if (mat == 4) {
        return float4(applyWater(waterSurface(P, F, N2), P, F), 1.0);
    }

    Surf s = surfDefault();
    float h = 0.0;
    if (mat == 0) {   // sand
        float2 g = floor(P.xz * 210.0);
        float g1 = hash12(g), g2 = hash12(g + 17.0);
        float large = fbm(P.xz * 2.3, 4, N2);
        float3 base = mix(float3(0.42, 0.33, 0.22), float3(0.68, 0.58, 0.43), large);
        base *= 0.85 + 0.3 * vnoise(P.xz * 23.0, N2);
        float fw = length(fwidth(P.xz)) * 210.0;
        float grainAmt = saturate(1.6 - fw);
        float3 gc = base * (0.72 + 0.56 * g1);
        gc = (g2 < 0.07) ? base * 0.30 : gc;
        gc = (g2 > 0.955) ? float3(0.95, 0.93, 0.88) : gc;
        s.albedo = mix(base, gc, grainAmt);
        // detritus speckles and darker patches near plants
        s.albedo *= 1.0 - 0.25 * smoothstep(0.55, 0.8, fbm(P.xz * 6.0 + 9.0, 4, N2));
        h = vnoise(P.xz * 210.0, N2) * 0.0014 * grainAmt + fbm(P.xz * 9.0, 3, N2) * 0.010
          + 0.003 * sin(P.x * 15.0 + fbm(P.xz * 2.0, 2, N2) * 7.0);
        s.rough = 0.92;
        if (g1 > 0.985 && grainAmt > 0.3) { s.f0 = 0.6; s.rough = 0.18; }
        s.ao = 0.9;
    } else if (mat == 1) {   // seiryu-style stone
        float n1 = fbm3(P * 2.2, 5, N3);
        float vein = 1.0 - smoothstep(0.0, 0.03, abs(fbm3(P * 1.6 + 7.0, 4, N3) - 0.5));
        float3 base = mix(float3(0.16, 0.17, 0.18), float3(0.46, 0.46, 0.44), n1);
        base = mix(base, float3(0.70, 0.70, 0.66), vein * 0.75);
        h = fbm3(P * 9.0, 4, N3) * 0.030 + fbm3(P * 37.0, 2, N3) * 0.005 - vein * 0.008;
        float moss = smoothstep(0.62, 0.9, N.y + (fbm3(P * 6.0, 3, N3) - 0.5) * 0.7);
        float mossN = vnoise3h(P * 90.0);
        float3 mossC = float3(0.07, 0.19, 0.04) * (0.6 + 0.8 * mossN);
        s.albedo = mix(base, mossC, moss * 0.9);
        s.rough = mix(0.6, 0.95, moss);
        s.ao = 0.55 + 0.45 * n1;
        h += moss * mossN * 0.003 * saturate(1.5 - length(fwidth(P)) * 90.0);
    } else if (mat == 2) {   // driftwood
        float2 w = in.uv;
        float grain = fbm(float2(w.x * 2.2, w.y * 9.0) + fbm(float2(w.x * 0.7, w.y * 3.0), 2, N2) * 2.0, 5, N2);
        float cracks = smoothstep(0.52, 0.58, fbm(float2(w.x * 1.3, w.y * 5.0) + 3.0, 4, N2));
        float3 base = mix(float3(0.07, 0.04, 0.022), float3(0.30, 0.19, 0.10), grain);
        base *= 1.0 - cracks * 0.65;
        base = mix(base, float3(0.09, 0.13, 0.05), smoothstep(0.55, 0.95, N.y) * 0.45);
        s.albedo = base;
        h = grain * 0.007 - cracks * 0.006;
        s.rough = 0.72;
        s.ao = 0.8;
    }
    N = perturbNormal(P, N, h);
    float vis = shadowVis(P + normalize(in.n) * 0.04, F, sm);
    float3 col = shade(P, N, V, s, F, vis, causticLight(P, F));
    return float4(applyWater(col, P, F), 1.0);
}

// ------------------------------------------------------------------ fish

struct FOut {
    float4 pos [[position]];
    float3 wpos;
    float3 n;
    float3 lpos;
    float2 uv;
    float2 aux;
    float seed [[flat]];
};

vertex FOut vFish(const device Vtx* vb [[buffer(0)]], constant Frame& F [[buffer(1)]],
                  constant float4x4& VP [[buffer(2)]], const device FishInst* inst [[buffer(3)]],
                  constant Species& S [[buffer(4)]], uint vid [[vertex_id]], uint iid [[instance_id]]) {
    Vtx v = vb[vid];
    FishInst I = inst[iid];
    float3 lp = float3(v.p);
    float3 ln = float3(v.n);
    float part = v.uv.y;
    float ph = I.dirPhase.w, turn = I.prm.x, amp = I.prm.y;
    float s = 0.5 - lp.x;
    float k = S.b.z;
    float A = amp * (0.05 + 1.1 * pow(s, 2.6));
    float dA = amp * 1.1 * 2.6 * pow(max(s, 1e-3), 1.6);
    float w = k * s - ph;
    float d = A * sin(w) + turn * 0.2 * s * s;
    float dd = dA * sin(w) + A * k * cos(w) + turn * 0.4 * s;

    if (part > 3.5 && part < 4.5) {   // pectoral fins flutter
        float u = v.aux.y;
        float flap = sin(ph * 0.7 + I.prm.w * 6.0 + lp.x * 9.0);
        lp.z += sign(lp.z) * u * 0.035 * (0.6 + 0.4 * flap);
        lp.y += u * 0.012 * flap;
    }
    if (part > 1.5 && part < 3.5) {   // dorsal / anal fins ripple
        lp.z += sin(ph * 0.9 - lp.x * 12.0) * 0.012 * v.aux.y;
    }
    if (part > 4.5) {                  // pelvic streamers trail
        lp.z += sin(ph * 0.5 - v.aux.y * 3.0) * 0.03 * v.aux.y;
    }
    lp.z += d;
    float inv = rsqrt(1.0 + dd * dd);
    float sn = dd * inv, cs = inv;
    ln = float3(ln.x * cs + ln.z * sn, ln.y, -ln.x * sn + ln.z * cs);

    float3 f = I.dirPhase.xyz;
    float3 zA = normalize(cross(f, float3(0, 1, 0)));
    float3 uA = cross(zA, f);
    float cr = cos(I.prm.z), sr = sin(I.prm.z);
    float3 u2 = uA * cr + zA * sr;
    float3 z2 = zA * cr - uA * sr;
    float sc = I.posScale.w;
    float3 wp = I.posScale.xyz + (f * lp.x + u2 * lp.y + z2 * lp.z) * sc;

    FOut o;
    o.wpos = wp;
    o.n = normalize(f * ln.x + u2 * ln.y + z2 * ln.z);
    o.lpos = float3(v.p);
    o.uv = v.uv;
    o.aux = v.aux;
    o.seed = I.prm.w;
    o.pos = VP * float4(wp, 1.0);
    return o;
}

float angelBars(float t, float yn) {
    float tt = t + 0.025 * yn * yn;
    float b = 0.0;
    b = max(b, smoothstep(0.040, 0.022, abs(tt - 0.13)));
    b = max(b, smoothstep(0.050, 0.030, abs(tt - 0.42)));
    b = max(b, smoothstep(0.040, 0.024, abs(tt - 0.70)));
    b = max(b, 0.35 * smoothstep(0.020, 0.010, abs(tt - 0.56)));
    b = max(b, 0.30 * smoothstep(0.020, 0.010, abs(tt - 0.28)));
    return b;
}

fragment float4 fFish(FOut in [[stage_in]], constant Frame& F [[buffer(1)]], constant Species& S [[buffer(4)]],
                      depth2d<float> sm [[texture(0)]]) {
    float3 P = in.wpos;
    float3 V = normalize(F.camPos.xyz - P);
    float3 N = normalize(in.n);
    int sp = int(S.a.x + 0.5);
    float part = in.uv.y;
    float3 lp = in.lpos;
    float t = 0.5 - lp.x;
    Surf s = surfDefault();
    float alpha = 1.0;

    if (part < 0.5) {
        float yn = in.aux.x;
        float3 a = 0.5;
        float3 f0 = 0.05;
        float rough = 0.32;
        float silver = 0.0;
        if (sp == 0) {          // neon tetra
            a = mix(float3(0.80, 0.80, 0.82), float3(0.30, 0.29, 0.17), smoothstep(-0.1, 0.7, yn));
            silver = 0.55 * (1.0 - smoothstep(-0.3, 0.3, yn));
            float stripe = smoothstep(0.16, 0.09, abs(yn - 0.24 + 0.12 * (t - 0.5)))
                         * smoothstep(0.10, 0.18, t) * (1.0 - smoothstep(0.76, 0.88, t));
            float red = smoothstep(0.14, 0.02, yn) * smoothstep(0.42, 0.52, t)
                      * (1.0 - smoothstep(0.90, 0.99, t)) * smoothstep(-0.97, -0.75, yn);
            a = mix(a, float3(0.72, 0.03, 0.025), red);
            silver *= 1.0 - red;
            float nv = saturate(dot(N, V));
            float3 iri = mix(float3(0.02, 0.62, 1.0), float3(0.30, 0.12, 0.95), pow(1.0 - nv, 1.6));
            iri = mix(iri, float3(0.05, 0.95, 0.80), smoothstep(0.85, 1.0, nv) * 0.45);
            a = mix(a, iri * 0.20, stripe);
            f0 = mix(f0, iri, stripe);
            rough = mix(rough, 0.22, stripe);
            s.emis = iri * stripe * 0.035 * F.lightColor.w;
        } else if (sp == 1) {   // harlequin rasbora
            a = mix(float3(0.90, 0.62, 0.50), float3(0.80, 0.33, 0.15), smoothstep(-0.7, 0.2, yn));
            a = mix(a, float3(0.42, 0.28, 0.16), smoothstep(0.55, 0.95, yn));
            silver = 0.35 * (1.0 - smoothstep(-0.4, 0.2, yn));
            float k = saturate((t - 0.42) / 0.46);
            float hw = 0.64 * (1.0 - k);
            float cy = 0.10 * (1.0 - k);
            float wedge = smoothstep(0.06, 0.0, abs(yn - cy) - hw) * smoothstep(0.40, 0.45, t) * (1.0 - smoothstep(0.85, 0.90, t));
            a = mix(a, float3(0.025, 0.018, 0.03), wedge);
            f0 = mix(f0, float3(0.07, 0.05, 0.10), wedge);
            rough = mix(rough, 0.45, wedge);
            silver *= 1.0 - wedge;
        } else if (sp == 2) {   // angelfish
            a = mix(float3(0.86, 0.86, 0.84), float3(0.66, 0.60, 0.46), smoothstep(0.35, 0.95, yn));
            silver = 0.55;
            float bars = angelBars(t, yn);
            a = mix(a, float3(0.06, 0.05, 0.045), bars);
            silver *= 1.0 - bars * 0.9;
        } else {                // dwarf gourami
            float sc = t * 11.0 + yn * 2.3 + 0.3;
            float rb = smoothstep(-0.3, 0.3, sin(sc * M_PI_F));
            a = mix(float3(0.10, 0.38, 0.85), float3(0.82, 0.22, 0.07), rb);
            float throat = smoothstep(-0.15, -0.6, yn) * (1.0 - smoothstep(0.25, 0.5, t));
            a = mix(a, float3(0.12, 0.45, 0.95), throat);
            f0 = mix(f0, float3(0.25, 0.45, 0.75), (1.0 - rb) * 0.6 + throat * 0.3);
            silver = 0.1;
        }
        // countershading, gill cover, lateral line
        a *= mix(1.0, 0.72, smoothstep(0.6, 1.0, yn));
        float gill = smoothstep(0.012, 0.0, abs(t - (0.19 + 0.05 * yn * yn))) * step(-0.75, yn) * step(yn, 0.8);
        a *= 1.0 - 0.35 * gill;
        // scales
        float2 sg = lp.xy * S.b.y;
        sg.y += 0.5 * floor(sg.x);
        float2 fr = fract(sg) - float2(0.0, 0.5);
        float scaleEdge = smoothstep(0.42, 0.56, length(fr));
        float sAmt = saturate(1.0 - fwidth(sg.x) * 2.0) * smoothstep(0.14, 0.3, t);
        f0 *= 1.0 + 0.7 * scaleEdge * sAmt;
        a *= 1.0 - 0.10 * scaleEdge * sAmt;
        // silver guanine layer behaves like metal
        f0 = mix(f0, a * 0.8 + 0.15, silver);
        a *= 1.0 - silver * 0.55;
        // eye
        float2 ed = lp.xy - S.a.yz;
        float er = length(ed) / S.a.w;
        if (er < 1.0) {
            float3 iris = (sp == 0) ? mix(float3(0.65, 0.60, 0.45), float3(0.15, 0.50, 0.95), step(0.1, ed.y / S.a.w))
                        : (sp == 2) ? float3(0.75, 0.20, 0.10) : float3(0.75, 0.58, 0.32);
            bool pupil = er < 0.55;
            a = pupil ? float3(0.008) : iris * 0.55;
            a *= mix(0.35, 1.0, smoothstep(1.0, 0.82, er));
            f0 = pupil ? float3(0.05) : float3(0.25);
            rough = pupil ? 0.05 : 0.3;
            silver = 0.0;
            s.emis = 0.0;
        }
        s.albedo = a * (0.92 + 0.16 * in.seed);
        s.f0 = f0;
        s.rough = rough;
        s.trans = 0.22;
    } else {
        if (dot(N, V) < 0.0) N = -N;
        float r = in.aux.x, d = in.aux.y;
        float nr = (part < 1.5) ? 18.0 : 11.0;
        float rays = smoothstep(0.55, 1.0, abs(sin(r * M_PI_F * nr)));
        float3 fc = float3(0.88, 0.88, 0.86);
        if (sp == 1) fc = float3(0.95, 0.42, 0.22);
        if (sp == 2) fc = mix(float3(0.86, 0.86, 0.82), float3(0.06), angelBars(t, 0.0) * 0.92);
        if (sp == 3) {
            fc = float3(0.22, 0.45, 0.90);
            float2 cell = floor(lp.xy * 38.0);
            float spot = step(0.55, hash12(cell)) * smoothstep(0.45, 0.2, length(fract(lp.xy * 38.0) - 0.5));
            fc = mix(fc, float3(0.85, 0.20, 0.08), spot * step(part, 2.5));
        }
        if (sp == 0 && part < 1.5) fc = mix(fc, float3(0.85, 0.25, 0.15), 0.25 * smoothstep(0.0, 0.3, d));
        alpha = S.b.x * (0.7 + 0.3 * rays) * (1.0 - 0.6 * smoothstep(0.7, 1.0, d));
        if (part > 4.5) alpha = min(1.0, S.b.x * 1.3);
        s.albedo = fc * (0.75 + 0.25 * rays);
        s.f0 = 0.035;
        s.rough = 0.45;
        s.trans = 0.9;
    }
    float vis = shadowVis(P + N * 0.006, F, sm);
    float3 col = shade(P, N, V, s, F, vis, mix(float3(1.0), causticLight(P, F), 0.6));
    return float4(applyWater(col, P, F) * alpha, alpha);
}

// ------------------------------------------------------------------ plants

struct POut {
    float4 pos [[position]];
    float3 wpos;
    float3 n;
    float2 aux;
    float type [[flat]];
    float hue [[flat]];
};

vertex POut vPlant(const device Vtx* vb [[buffer(0)]], constant Frame& F [[buffer(1)]],
                   constant float4x4& VP [[buffer(2)]], const device PlantInst* inst [[buffer(3)]],
                   uint vid [[vertex_id]], uint iid [[instance_id]]) {
    Vtx v = vb[vid];
    PlantInst I = inst[iid];
    float u = v.p[0];
    float s = v.p[1];
    float L = I.base.w;
    float t = F.camPos.w;
    float ph = I.p3.x;
    float flex = min(L, 1.6);
    float sway = sin(t * 0.55 + ph + I.base.x * 0.7) * 0.05 + sin(t * 1.3 + ph * 1.7) * 0.016;
    float e0 = I.p2.y + sway * flex * 0.6;
    float c = I.p2.z + sway * 0.35;
    c = (abs(c) < 0.002) ? 0.002 : c;
    float az = I.p2.x + 0.22 * sin(t * 0.35 + ph * 1.3) * s * min(flex, 1.0);
    float sl = s * L;
    float e = e0 - c * sl;
    float xh = (sin(e0) - sin(e)) / c;
    float yv = (cos(e) - cos(e0)) / c;
    float3 dirH = float3(cos(az), 0.0, sin(az));
    float3 side = float3(-sin(az), 0.0, cos(az));
    float3 T = dirH * cos(e) + float3(0, 1, 0) * sin(e);
    float3 Nn = normalize(cross(side, T));
    float type = I.p3.z;
    float tw = (type < 0.5) ? sin(ph * 3.0 + s * 2.5 + t * 0.3) * 0.7 * s : 0.0;
    float3 sideT = side * cos(tw) + Nn * sin(tw);
    float3 nT = Nn * cos(tw) - side * sin(tw);
    float W = I.p2.w;
    float fold = I.p3.w;
    float3 wp = I.base.xyz + dirH * xh + float3(0, yv, 0) + sideT * (u * W) + nT * (abs(u) * W * fold);
    wp += side * sin(t * 0.8 + ph * 2.3) * 0.03 * s * s * flex;
    wp.y = min(wp.y, F.tank.y - 0.03);

    POut o;
    o.wpos = wp;
    o.n = normalize(nT - sideT * sign(u) * fold);
    o.aux = v.aux;
    o.type = type;
    o.hue = I.p3.y;
    o.pos = VP * float4(wp, 1.0);
    return o;
}

fragment float4 fPlant(POut in [[stage_in]], constant Frame& F [[buffer(1)]], depth2d<float> sm [[texture(0)]],
                       texture2d<float> N2 [[texture(6)]]) {
    float3 P = in.wpos;
    float3 V = normalize(F.camPos.xyz - P);
    float3 N = normalize(in.n);
    if (dot(N, V) < 0.0) N = -N;
    float u = in.aux.x, s = in.aux.y;
    int type = int(in.type + 0.5);
    float hue = in.hue;
    Surf sf = surfDefault();
    float3 a;
    float ao = 1.0;
    if (type == 0) {        // vallisneria ribbons
        a = mix(float3(0.08, 0.24, 0.05), float3(0.30, 0.56, 0.14), smoothstep(0.0, 0.7, s));
        a *= 0.8 + 0.4 * hue;
        a = mix(a, a * float3(1.25, 1.0, 0.55), smoothstep(0.8, 1.0, s) * 0.6);
        a *= 0.88 + 0.12 * sin(u * 22.0);
        ao = mix(0.5, 1.0, smoothstep(0.0, 0.4, s));
    } else if (type == 1) { // amazon sword
        a = mix(float3(0.06, 0.25, 0.05), float3(0.16, 0.42, 0.09), hue);
        float mid = smoothstep(0.08, 0.0, abs(u));
        float veins = smoothstep(0.85, 1.0, sin((s * 26.0 - abs(u) * 5.0) * M_PI_F)) * smoothstep(0.3, 0.4, s);
        a = mix(a, float3(0.35, 0.55, 0.18), max(mid, veins * 0.35));
        a = mix(a, float3(0.30, 0.45, 0.20), 1.0 - smoothstep(0.25, 0.33, s));
        ao = mix(0.45, 1.0, smoothstep(0.0, 0.5, s));
    } else if (type == 2) { // red alternanthera
        a = mix(float3(0.32, 0.05, 0.10), float3(0.62, 0.16, 0.20), hue);
        a = mix(a, float3(0.20, 0.30, 0.08), (1.0 - smoothstep(0.0, 0.35, s)) * 0.5);
        a = mix(a, float3(0.55, 0.25, 0.25), smoothstep(0.06, 0.0, abs(u)) * 0.5);
        ao = mix(0.55, 1.0, s);
    } else if (type == 3) { // java fern
        a = float3(0.04, 0.15, 0.035) * (0.8 + 0.4 * hue);
        a *= 0.8 + 0.4 * vnoise(float2(u * 8.0, s * 40.0), N2);
        a = mix(a, float3(0.015, 0.06, 0.015), smoothstep(0.07, 0.0, abs(u)));
        ao = mix(0.5, 1.0, s);
    } else {                // dwarf hairgrass
        a = mix(float3(0.06, 0.20, 0.04), float3(0.26, 0.52, 0.12), s) * (0.8 + 0.4 * hue);
        ao = mix(0.2, 1.0, smoothstep(0.0, 0.8, s));
    }
    sf.albedo = a;
    sf.ao = ao;
    sf.rough = (type == 3) ? 0.45 : 0.55;
    sf.f0 = 0.045;
    sf.trans = 0.75;
    float vis = shadowVis(P + N * 0.006, F, sm);
    float3 col = shade(P, N, V, sf, F, vis * mix(0.6, 1.0, ao), causticLight(P, F));
    return float4(applyWater(col, P, F), 1.0);
}

// ------------------------------------------------------------------ bubbles & motes

struct BOut { float4 pos [[position]]; float2 q; float3 wpos; };

constant float2 kCorners[6] = { float2(-1, -1), float2(1, -1), float2(1, 1), float2(-1, -1), float2(1, 1), float2(-1, 1) };

vertex BOut vBubble(constant Frame& F [[buffer(1)]], constant float4x4& VP [[buffer(2)]],
                    const device float4* B [[buffer(3)]], uint vid [[vertex_id]], uint iid [[instance_id]]) {
    float4 b = B[iid];
    float2 q = kCorners[vid];
    float3 wp = b.xyz + (F.camRight.xyz * q.x + F.camUp.xyz * q.y) * b.w;
    BOut o;
    o.q = q;
    o.wpos = b.xyz;
    o.pos = VP * float4(wp, 1.0);
    return o;
}

fragment float4 fBubble(BOut in [[stage_in]], constant Frame& F [[buffer(1)]]) {
    float r2 = dot(in.q, in.q);
    if (r2 > 1.0) discard_fragment();
    float z = sqrt(1.0 - r2);
    float3 back = normalize(cross(F.camRight.xyz, F.camUp.xyz));
    float3 N = F.camRight.xyz * in.q.x + F.camUp.xyz * in.q.y + back * z;
    float fres = pow(1.0 - z, 2.2);
    float3 R = reflect(-back, N);
    float3 Li = lightAt(in.wpos, F);
    float spec = pow(saturate(dot(R, F.lightDir.xyz)), 120.0) * 5.0;
    float3 env = envLight(R, in.wpos.y, F) * 3.0;
    float inner = smoothstep(0.55, 0.0, length(in.q - float2(0.0, -0.45))) * 0.25;
    float3 col = env * fres + Li * (spec + inner * 0.3);
    float a = saturate(fres * 0.85 + 0.06);
    col = applyWater(col, in.wpos, F) - kFog * F.lightColor.w * 0.0;
    return float4(col * 0.9, a * 0.55);
}

struct MOut { float4 pos [[position]]; float2 q; float bright; float soft; };

vertex MOut vMote(constant Frame& F [[buffer(1)]], constant float4x4& VP [[buffer(2)]],
                  const device float4* M [[buffer(3)]], depth2d<float> sm [[texture(0)]], texture2d<float> N2 [[texture(6)]],
                  uint vid [[vertex_id]], uint iid [[instance_id]]) {
    float4 m = M[iid];
    float2 q = kCorners[vid];
    float4 lp = F.lightVP * float4(m.xyz, 1.0);
    float2 suv = lp.xy * float2(0.5, -0.5) + 0.5;
    float vis = sm.sample_compare(sShadow, suv, lp.z - 0.002, level(0));
    float pat = shaftPattern(m.xyz, F, N2);
    float dist = length(m.xyz - F.camPos.xyz);
    float pxPerUnit = F.params.w / dist * F.screen.y * 0.5;
    float rPx = m.w * pxPerUnit;
    float coc = abs(dist - F.params.x) * 0.010 * F.screen.y * 0.5 / dist;
    float target = max(rPx, 0.9) + coc;
    float energy = (rPx * rPx + 0.3) / (target * target);
    float r = target / pxPerUnit;
    float3 wp = m.xyz + (F.camRight.xyz * q.x + F.camUp.xyz * q.y) * r;
    MOut o;
    o.q = q;
    float3 T = exp(-kSigma * dist * 0.5);
    o.bright = (0.06 + vis * pat * 0.9) * min(energy, 1.0) * dot(T, float3(0.33));
    o.soft = saturate(coc / 4.0);
    o.pos = VP * float4(wp, 1.0);
    return o;
}

fragment float4 fMote(MOut in [[stage_in]], constant Frame& F [[buffer(1)]]) {
    float r = length(in.q);
    if (r > 1.0) discard_fragment();
    float disc = mix(exp(-r * r * 4.0), smoothstep(1.0, 0.75, r) * (0.7 + 0.3 * r), in.soft);
    float3 c = float3(0.80, 0.90, 0.85) * F.lightColor.w * 0.22 * in.bright * disc;
    return float4(c, 0.0);
}

// ------------------------------------------------------------------ post

struct QOut { float4 pos [[position]]; float2 uv; };

vertex QOut vQuad(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    QOut o;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = float2(p.x, 1.0 - p.y);
    return o;
}

fragment float4 fVol(QOut in [[stage_in]], constant Frame& F [[buffer(1)]],
                     depth2d<float> dep [[texture(0)]], depth2d<float> sm [[texture(1)]], texture2d<float> N2 [[texture(6)]]) {
    uint2 fp = min(uint2(in.uv * float2(dep.get_width(), dep.get_height())), uint2(dep.get_width() - 1, dep.get_height() - 1));
    float d = dep.read(fp);
    float2 ndc = float2(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    float4 wp = F.invViewProj * float4(ndc, d, 1.0);
    float3 P = wp.xyz / wp.w;
    float3 cam = F.camPos.xyz;
    float3 rd = P - cam;
    float tEnd = length(rd);
    rd /= tEnd;
    if (rd.z >= -1e-4) return float4(0.0);
    float tStart = (F.tank.w - cam.z) / rd.z;
    if (rd.y > 0.0) tEnd = min(tEnd, (F.tank.y - cam.y) / rd.y);
    tEnd = min(tEnd, tStart + 7.0);
    if (tEnd <= tStart) return float4(0.0);
    const int NS = 26;
    float dt = (tEnd - tStart) / float(NS);
    float j = fract(52.9829189 * fract(dot(in.pos.xy, float2(0.06711056, 0.00583715))));
    float3 acc = 0.0;
    for (int i = 0; i < NS; i++) {
        float tt = tStart + (float(i) + j) * dt;
        float3 p = cam + rd * tt;
        float4 lp = F.lightVP * float4(p, 1.0);
        float2 uv = lp.xy * float2(0.5, -0.5) + 0.5;
        float vis = sm.sample_compare(sShadow, uv, lp.z - 0.001);
        float pat = shaftPattern(p, F, N2);
        acc += vis * (0.03 + pat) * lightAt(p, F) * exp(-kSigma * (tt - tStart));
    }
    acc *= dt;
    float cosT = dot(rd, -F.lightDir.xyz);
    const float g = 0.6;
    float hg = (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * cosT, 1.5);
    return float4(acc * kScatter * (0.35 + hg), 1.0);
}

struct DOut { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };

float cocAt(depth2d<float> dep, float2 uv, constant Frame& F) {
    uint2 fp = min(uint2(uv * float2(dep.get_width(), dep.get_height())), uint2(dep.get_width() - 1, dep.get_height() - 1));
    float d = dep.read(fp);
    float4 wp = F.invViewProj * float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    float dist = length(wp.xyz / wp.w - F.camPos.xyz);
    return smoothstep(0.6, 2.4, dist - F.params.x) * 0.9;
}

fragment DOut fDown(QOut in [[stage_in]], constant Frame& F [[buffer(1)]], texture2d<float> hdr [[texture(0)]],
                    texture2d<float> vol [[texture(1)]], depth2d<float> dep [[texture(2)]]) {
    float3 c = hdr.sample(sLin, in.uv).rgb + vol.sample(sLin, in.uv).rgb;
    DOut o;
    float w = cocAt(dep, in.uv, F) + 0.002;   // only far pixels feed the background blur (no foreground halos)
    o.c0 = float4(c * w, w);
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    o.c1 = float4(min(c * max(l - 1.1, 0.0) / max(l, 1e-4), float3(40.0)), 1.0);
    return o;
}

float3 aces(float3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

fragment float4 fComp(QOut in [[stage_in]], constant Frame& F [[buffer(1)]],
                      texture2d<float> hdr [[texture(0)]], texture2d<float> vol [[texture(1)]],
                      texture2d<float> dof [[texture(2)]], texture2d<float> bloom [[texture(3)]],
                      depth2d<float> dep [[texture(4)]]) {
    float2 uv = in.uv;
    float2 cc = uv - 0.5;
    float2 off = cc * dot(cc, cc) * 0.006;
    float3 c;
    c.r = hdr.sample(sLin, uv - off).r;
    c.g = hdr.sample(sLin, uv).g;
    c.b = hdr.sample(sLin, uv + off).b;
    float2 hp = float2(1.0 / vol.get_width(), 1.0 / vol.get_height()) * 1.5;
    float3 v = vol.sample(sLin, uv).rgb * 0.4
             + (vol.sample(sLin, uv + hp).rgb + vol.sample(sLin, uv - hp).rgb
              + vol.sample(sLin, uv + float2(hp.x, -hp.y)).rgb + vol.sample(sLin, uv + float2(-hp.x, hp.y)).rgb) * 0.15;
    c += v;
    float coc = cocAt(dep, uv, F);
    float4 db = dof.sample(sLin, uv);
    c = mix(c, db.rgb / max(db.a, 1e-4), coc * saturate(db.a * 20.0));
    c += bloom.sample(sLin, uv).rgb * 0.07;
    c *= F.params.y;
    c = aces(c);
    float2 vg = cc * float2(1.0, 1.15);
    c *= 1.0 - dot(vg, vg) * 0.6;
    float n = hash12(in.pos.xy + fract(F.camPos.w * 7.13) * 311.0) - 0.5;
    c += n * (2.0 / 255.0);
    return float4(max(c, 0.0), 1.0);
}
