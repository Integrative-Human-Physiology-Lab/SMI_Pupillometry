// IrisStroma.hlsl -- Shader Graph Custom Function: procedural NIR iris stroma DETAIL (radial fibres, crypts, collarette, contraction
// furrows) multiplied onto the iris base colour, in the iris's own polar coordinates (r normalised pupil edge -> limbus, angle).
// For subjects without their own texture; for BN keep iris_BN.png (his own NIR stroma) and use this only at low strength.
// Crypts = cellular (Voronoi / Worley) cells elongated radially (the F1 distance of the nearest feature point in a stretched polar
// grid), the technique of iq's Voronoi articles, re-implemented. Fibres = 1D noise across the angle, stretched along r.
#ifndef IRIS_STROMA_HLSL
#define IRIS_STROMA_HLSL
float2 IS_Hash2(float2 p) { p = float2(dot(p, float2(127.1, 311.7)), dot(p, float2(269.5, 183.3))); return frac(sin(p) * 43758.5453); }
float IS_Hash1(float n) { return frac(sin(n) * 43758.5453); }
// F1 Worley distance in a grid stretched by (sx, sy)
float IS_Worley(float2 x) { float2 n = floor(x), f = frac(x); float m = 8; [unroll] for (int j = -1; j <= 1; j++) [unroll] for (int i = -1; i <= 1; i++) { float2 g = float2(i, j); float2 o = IS_Hash2(n + g); float2 r = g + o - f; m = min(m, dot(r, r)); } return sqrt(m); }
float IS_Noise1(float x) { float i = floor(x), f = frac(x); float u = f * f * (3 - 2 * f); return lerp(IS_Hash1(i), IS_Hash1(i + 1), u); }
// rN: 0 at the pupil margin, 1 at the iris root; ang: radians; Collarette at rN ~ 0.33 (anatomy: ~1/3 of the iris width)
void IrisStroma_float(float rN, float ang, float Strength, float CryptDensity, float FibreCount, out float Detail)
{
    float a = ang / 6.2831853;
    float fib = IS_Noise1(a * FibreCount + 3.0 * IS_Noise1(rN * 6.0)) * 0.6 + IS_Noise1(a * FibreCount * 2.3 + 11.0) * 0.4;   // radial fibres
    float2 g = float2(a * CryptDensity * 6.2831853 * (0.4 + rN), rN * CryptDensity * 0.8);                                   // crypt grid (radially elongated)
    float w = IS_Worley(g); float crypt = smoothstep(0.15, 0.55, w);                                                         // 0 in a crypt (dark hole), 1 outside
    float zone = smoothstep(0.20, 0.33, rN) * (1 - smoothstep(0.33, 0.75, rN));                                              // crypts mostly just outside the collarette
    float collarette = 1 - 0.25 * exp(-0.5 * pow((rN - 0.33) / 0.03, 2));
    float furrows = 1 - 0.15 * smoothstep(0.92, 1.0, abs(sin(rN * 3.14159 * 6.0))) * step(0.6, rN);                           // circular contraction furrows (outer)
    float d = lerp(1, (0.85 + 0.3 * fib) * lerp(1, crypt, 0.6 * zone + 0.2) * collarette * furrows, Strength);
    Detail = d;
}
#endif
