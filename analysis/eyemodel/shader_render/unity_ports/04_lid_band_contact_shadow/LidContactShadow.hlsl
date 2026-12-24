// LidContactShadow.hlsl -- Shader Graph Custom Function for the IRIS material: the dark band under the upper-lid border (checklist 13,
// 'lid band'), as LASH_MATCH/band_physics found it: the shadow of the lid's CONTACT LINE (posterior lid lip) on the iris, cast
// through the REFRACTING cornea. In the raster preview the cornea does not refract, so HDRP's shadow maps put the lid's shadow in
// the wrong place (or nowhere); this function computes the physical visibility per iris fragment and multiplies the base colour.
//
// Method (per iris point X, eye-local mm, +z into the eye):
//   for each light direction w (LED: toward its position; broad goggle field: K sampled directions) find the corneal ENTRY point E
//   of the refracted light path that reaches X, by fixed-point iteration on the inside direction u (forward refraction only):
//       u0 = w;  E_k = exit point of the inside ray X + t u_k through the anterior cornea (conic R, Q);
//       w'_k = refract(u_k, n(E_k), n_eye -> 1);   u_{k+1} = normalize(u_k + (w - w'_k) / n_eye)        (3-4 iterations)
//   the lid covers the cornea ABOVE its contact line y_c(x) = c0 + c1 x + c2 x^2 (eye-local, fitted to the LidMarginStrip's
//   posterior edge), so V = smoothstep over (y_c(E.x) - E.y) / soft.   soft = lip rounding + source size (default 0.04 mm).
//   Band = sum_j weight_j V_j / sum_j weight_j, LED weights = their irradiance at X (cd cos^n / r^2), the field's = _IS_FieldWeight.
// One refracting surface, n 1.3375 (reduced eye: band_physics uses the same; tear water = cornea medium, no gap, no TIR).
// Physics check (numpy mirror, sr_lidband_check.py): the LED shadow edge lies 0.24-0.33 mm below the contact on the iris plane for
// the BN gaps, as band_physics/derivation.json (s_LED50 0.24-0.32 mm).
#ifndef LID_CONTACT_SHADOW_HLSL
#define LID_CONTACT_SHADOW_HLSL
float4x4 _IS_EyeWorldToLocal;       // shared with LimbusBlend.hlsl
float4 _IS_LidContact;              // c0, c1, c2 (mm; y_c(x) eye-local), soft (mm)
float4 _IS_CorneaRQ;                // R, Q, apex z (eye-local, e.g. -13.85), n_eye (1.3375)
float4 _IS_LedT, _IS_LedN;          // xyz eye-local position, w weight (relative irradiance scale; 0 = off)
float4 _IS_LedT_axis, _IS_LedN_axis;// xyz emission axis (eye-local), w cos^n exponent n (7.0 for 25 deg half power)
float4 _IS_Field;                   // x polar min (deg), y polar max (deg) about the eye's -z (toward the camera), z weight, w upper half only (1/0)

float3 LCS_Refract(float3 d, float3 n, float eta) { float c = -dot(d, n); float k = 1 - eta * eta * (1 - c * c); return k < 0 ? float3(0, 0, 0) : normalize(eta * d + (eta * c - sqrt(k)) * n); }
// exit through the anterior conic from inside: ray X + t u; returns t (<0 miss) and the OUTWARD unit normal
float LCS_Exit(float3 X, float3 u, out float3 nOut)
{
    float R = _IS_CorneaRQ.x, Q = _IS_CorneaRQ.y; float3 p = X - float3(0, 0, _IS_CorneaRQ.z);
    float qa = dot(u, u) + Q * u.z * u.z, qb = 2 * (dot(p, u) + Q * p.z * u.z - R * u.z), qc = dot(p, p) + Q * p.z * p.z - 2 * R * p.z;
    float disc = qb * qb - 4 * qa * qc; nOut = float3(0, 0, -1); if (disc < 0) return -1;
    float t = (-qb + sqrt(disc)) / (2 * qa); if (t < 0) t = (-qb - sqrt(disc)) / (2 * qa); if (t < 0) return -1;
    float3 q = p + t * u; nOut = normalize(2 * q + float3(0, 0, 2 * Q * q.z - 2 * R)); if (nOut.z > 0) nOut = -nOut; return t;
}
// visibility of direction w (unit, eye -> light) from iris point X past the lid contact line
float LCS_Vis(float3 X, float3 w)
{
    float n = _IS_CorneaRQ.w; float3 u = w; float3 E = X; bool ok = false;
    [unroll] for (int k = 0; k < 4; k++)
    {
        float3 nO; float t = LCS_Exit(X, u, nO); if (t < 0) return 1;
        E = X + t * u; float3 wo = LCS_Refract(u, -nO, n);              // inside -> air: normal facing the incident (inside) side is -nO
        if (all(wo == 0)) return 0;                                       // TIR: no light from that direction reaches X
        if (length(E.xy) > 6.0) return 0;                                 // enters through the opaque sclera (beyond the limbus)
        u = normalize(u + (w - wo) / n); ok = true;
    }
    float yc = _IS_LidContact.x + _IS_LidContact.y * E.x + _IS_LidContact.z * E.x * E.x;
    return ok ? smoothstep(-_IS_LidContact.w, _IS_LidContact.w, yc - E.y) : 1;
}
float LCS_LedWeight(float3 X, float4 L, float4 ax)
{
    if (L.w <= 0) return 0; float3 d = L.xyz - X; float r2 = dot(d, d); float ct = saturate(dot(-normalize(d), ax.xyz));
    return L.w * pow(ct, ax.w) / r2;
}
void LidBand_float(float3 PositionAbsWS, float3 BaseColorIn, out float3 BaseColorOut, out float Visibility)
{
    float3 X = mul(_IS_EyeWorldToLocal, float4(PositionAbsWS, 1)).xyz;
    float wT = LCS_LedWeight(X, _IS_LedT, _IS_LedT_axis), wN = LCS_LedWeight(X, _IS_LedN, _IS_LedN_axis);
    float V = 0, W = 0;
    if (wT > 0) { V += wT * LCS_Vis(X, normalize(_IS_LedT.xyz - X)); W += wT; }
    if (wN > 0) { V += wN * LCS_Vis(X, normalize(_IS_LedN.xyz - X)); W += wN; }
    // broad goggle-fixed field: a ring of directions about -z (toward the camera), 8 azimuths x 2 polar angles, normalised to
    // weight _IS_Field.z relative to the sum of the LED weights
    if (_IS_Field.z > 0)
    {
        float Vf = 0, Wf = 0;
        [unroll] for (int i = 0; i < 16; i++)
        {
            float az = 6.2831853 * ((i & 7) + 0.5 * (i >> 3)) / 8.0; float pol = radians(lerp(_IS_Field.x, _IS_Field.y, (i >> 3) ? 0.75 : 0.25));
            float3 w = float3(sin(pol) * cos(az), sin(pol) * sin(az), -cos(pol));
            if (_IS_Field.w > 0.5 && w.y < 0) continue;
            Vf += LCS_Vis(X, w); Wf += 1;
        }
        float wf = _IS_Field.z * max(W, 1e-12); V += wf * (Wf > 0 ? Vf / Wf : 1); W += wf;
    }
    Visibility = W > 0 ? V / W : 1; BaseColorOut = BaseColorIn * Visibility;
}
#endif
