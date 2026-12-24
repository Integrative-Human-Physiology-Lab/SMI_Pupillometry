// SkinMicroSpeckle.hlsl -- Shader Graph Custom Function for the lid SKIN material: the sparse specular speckle the LEDs make on real
// lid skin (oily micro-ridges and pore rims), as a procedural micro-normal + a smoothness mask. Value noise with analytic derivatives
// (the technique of iq's 'gradient / value noise derivatives' articles, re-implemented), evaluated in eye-local mm so the pattern
// is fixed to the skin (pass PositionOS of the head proxy, mm).
// Scales (anatomy, Lid skin: the thinnest skin of the body, ~0.5 mm epidermis+dermis; pores / micro-relief):
//   pores / micro-relief  ~0.10-0.20 mm period  -> octave 1 (freq 1/0.15 mm), slope amplitude 0.25
//   furrows               ~0.5 mm               -> octave 2 (freq 1/0.5 mm),  slope amplitude 0.12
//   oily ridges           smoothness 0.80 on ~15 % of the area (mask threshold), 0.45 elsewhere (dual-lobe skin: Kelemen-Szirmay-Kalos values)
#ifndef SKIN_MICRO_SPECKLE_HLSL
#define SKIN_MICRO_SPECKLE_HLSL
float SMS_Hash(float3 p) { p = frac(p * 0.3183099 + 0.1); p *= 17.0; return frac(p.x * p.y * p.z * (p.x + p.y + p.z)); }
// value noise in [-1, 1] and its gradient (quintic interpolation, analytic derivative)
float4 SMS_Noised(float3 x)
{
    float3 i = floor(x), f = frac(x); float3 u = f * f * f * (f * (f * 6 - 15) + 10), du = 30 * f * f * (f * (f - 2) + 1);
    float a = SMS_Hash(i), b = SMS_Hash(i + float3(1, 0, 0)), c = SMS_Hash(i + float3(0, 1, 0)), d = SMS_Hash(i + float3(1, 1, 0));
    float e = SMS_Hash(i + float3(0, 0, 1)), f1 = SMS_Hash(i + float3(1, 0, 1)), g = SMS_Hash(i + float3(0, 1, 1)), h = SMS_Hash(i + float3(1, 1, 1));
    float k0 = a, k1 = b - a, k2 = c - a, k3 = e - a, k4 = a - b - c + d, k5 = a - c - e + g, k6 = a - b - e + f1, k7 = -a + b + c - d + e - f1 - g + h;
    float v = k0 + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
    float3 dv = du * float3(k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z, k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x, k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y);
    return float4(2 * v - 1, 2 * dv);
}
void SkinMicroSpeckle_float(float3 PositionMm, float3 NormalWS, float3 TangentWS, float PoreMm, float FurrowMm, float SlopePore, float SlopeFurrow,
                            float RidgeFraction, out float3 NormalOutWS, out float Smoothness)
{
    float4 n1 = SMS_Noised(PositionMm / PoreMm), n2 = SMS_Noised(PositionMm / FurrowMm + 17.3);
    float3 g = SlopePore * n1.yzw / 1.0 + SlopeFurrow * n2.yzw;      // height-gradient (dimensionless slope per octave)
    float3 gT = g - dot(g, NormalWS) * NormalWS;                     // tangential part perturbs the normal (bump mapping)
    NormalOutWS = normalize(NormalWS - gT);
    float ridge = smoothstep(1 - 2 * RidgeFraction, 1 - 2 * RidgeFraction + 0.15, n1.x * 0.5 + 0.5 + 0.5 * (n2.x * 0.5 + 0.5) - 0.25);
    Smoothness = lerp(0.45, 0.80, ridge);
}
#endif
