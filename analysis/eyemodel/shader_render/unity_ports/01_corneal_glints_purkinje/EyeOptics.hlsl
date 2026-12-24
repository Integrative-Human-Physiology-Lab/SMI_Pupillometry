// EyeOptics.hlsl -- analytic eye for HDRP custom passes (port of analysis/eyemodel/shader_render/eyeoptics.py; same maths).
// Re-implemented from the maths (ray vs conic of revolution in closed form, Snell, Fresnel; iq's 'intersectors' article
// https://iquilezles.org/articles/intersectors/ for the sphere/disk/capsule forms). No Shadertoy code copied.
//
// All in EYE-LOCAL millimetres (the Eye transform of SMI_Head_Rig; scale 1): +z INTO the eye, anterior corneal apex at
// _ApexLocal (BN: (0.021, -0.008, -13.85)). Surfaces are coaxial conics along +z, vertex depth h0 behind the apex:
//   F(p) = |p'|^2 + Q (p'.z)^2 - 2 R (p'.z) = 0,  p' = p - (apex + h0 z)
#ifndef EYE_OPTICS_HLSL
#define EYE_OPTICS_HLSL

struct Conic { float R; float Q; float h0; float ap; };   // radius (mm, <0 = concave toward the camera), asphericity, depth, aperture radius

// closest valid hit t > eps; returns -1 on miss. n = unit normal facing the camera side (-z) at the hit.
float IntersectConic(float3 ro, float3 rd, float3 apex, Conic c, out float3 n)
{
    float3 p = ro - (apex + float3(0, 0, c.h0));
    float da = rd.z, pa = p.z;
    float qa = dot(rd, rd) + c.Q * da * da;
    float qb = 2.0 * (dot(p, rd) + c.Q * pa * da - c.R * da);
    float qc = dot(p, p) + c.Q * pa * pa - 2.0 * c.R * pa;
    float disc = qb * qb - 4.0 * qa * qc;
    n = float3(0, 0, -1);
    if (disc < 0.0) return -1.0;
    float sq = sqrt(disc);
    float ts[2] = { (-qb - sq) / (2.0 * qa), (-qb + sq) / (2.0 * qa) };
    [unroll] for (int i = 0; i < 2; i++)
    {
        float t = ts[i]; if (t <= 1e-5) continue;
        float3 q = p + t * rd; float rho = length(q.xy);
        if (rho < c.ap && abs(q.z) < abs(c.R) * 0.95)
        {
            float3 g = 2.0 * q + float3(0, 0, 2.0 * c.Q * q.z - 2.0 * c.R);
            n = normalize(g); if (n.z > 0) n = -n;
            return t;
        }
    }
    return -1.0;
}

float3 FaceAgainst(float3 n, float3 d) { return dot(n, d) > 0 ? -n : n; }
// Snell; returns 0 vector on total internal reflection
float3 RefractSafe(float3 d, float3 n, float eta)
{
    float c = -dot(d, n); float k = 1.0 - eta * eta * (1.0 - c * c);
    return k < 0 ? float3(0, 0, 0) : normalize(eta * d + (eta * c - sqrt(k)) * n);
}
float Fresnel0(float n1, float n2) { float r = (n1 - n2) / (n1 + n2); return r * r; }
// Schlick (enough: glint angles 10-40 deg)
float FresnelSchlick(float f0, float cosi) { float m = 1.0 - saturate(cosi); return f0 + (1.0 - f0) * m * m * m * m * m; }

// indices at ~950 nm (ForwardIris.cs): air, cornea, aqueous, lens (Navarro, shifted to NIR), vitreous
#define N_AIR 1.0
#define N_COR 1.369
#define N_AQ  1.329
#define N_LENS 1.405
#define N_VIT 1.329
#define N_LENS_CORTEX 1.386   // the lens SURFACE index (GRIN lens: cortex ~1.386, nucleus ~1.406): sets the P4 reflectance

// The four BN surfaces (cornea front: RIG_REFIT/CORNEA_BN joint fit; cornea back: R from BN's own P2 images (SHADER_RENDER
// sr_p2_fit: 6.45 mm, both P2 within 3 px), Q / CCT Pentacam population; lens: Navarro 1985 unaccommodated)
static const Conic C_FRONT = { 7.80, -0.19, 0.00, 6.2 };
static const Conic C_BACK  = { 6.45, -0.31, 0.55, 6.0 };
static const Conic L_FRONT = { 10.2, -3.13, 3.60, 4.5 };
static const Conic L_BACK  = { -6.0, -1.00, 7.60, 4.5 };

// Result of one camera ray: up to three exit rays (P1, P2, P4) with their throughput (Fresnel products)
struct EyeExit { float3 o1, d1; float w1; float3 o2, d2; float w2; float3 o4, d4; float w4; float tFront; };

EyeExit TraceEye(float3 ro, float3 rd, float3 apex, float pupilR, float irisDepth)
{
    EyeExit E = (EyeExit)0; E.tFront = -1;
    float3 n0; float t0 = IntersectConic(ro, rd, apex, C_FRONT, n0);
    if (t0 < 0) return E;
    E.tFront = t0; float3 P0 = ro + t0 * rd; float ci = -dot(rd, n0);
    float R1 = FresnelSchlick(Fresnel0(N_AIR, N_COR), ci);
    E.o1 = P0; E.d1 = reflect(rd, n0); E.w1 = R1;                                    // P1
    float3 d = RefractSafe(rd, n0, N_AIR / N_COR); if (all(d == 0)) return E;
    float Tin = 1.0 - R1;
    // P2: reflect at the corneal back surface, refract out through the front
    float3 n1; float t1 = IntersectConic(P0, d, apex, C_BACK, n1);
    if (t1 > 0)
    {
        float3 P1 = P0 + t1 * d; float R2 = FresnelSchlick(Fresnel0(N_COR, N_AQ), -dot(d, n1));
        float3 dr = reflect(d, n1); float3 nn; float tf = IntersectConic(P1, dr, apex, C_FRONT, nn);
        if (tf > 0) { float3 Pf = P1 + tf * dr; float3 dout = RefractSafe(dr, FaceAgainst(nn, dr), N_COR / N_AIR);
            if (any(dout != 0)) { E.o2 = Pf; E.d2 = dout; E.w2 = Tin * R2 * Tin; } }
        // P4: on through the back cornea, the pupil, the lens; reflect at the lens back; out the same way
        float3 da = RefractSafe(d, FaceAgainst(n1, d), N_COR / N_AQ);
        float3 nl; float tl = (any(da != 0)) ? IntersectConic(P1, da, apex, L_FRONT, nl) : -1;
        if (tl > 0)
        {
            float3 Pl = P1 + tl * da; if (length((Pl - apex).xy) < pupilR)
            {
                float3 dl = RefractSafe(da, FaceAgainst(nl, da), N_AQ / N_LENS); float3 nb; float tb = IntersectConic(Pl, dl, apex, L_BACK, nb);
                if (tb > 0)
                {
                    float3 Pb = Pl + tb * dl; float R4 = FresnelSchlick(Fresnel0(N_LENS_CORTEX, N_VIT), -dot(dl, FaceAgainst(nb, dl)));
                    float3 r = reflect(dl, nb); float3 n2; float t2 = IntersectConic(Pb, r, apex, L_FRONT, n2);
                    if (t2 > 0)
                    {
                        float3 Q2 = Pb + t2 * r; if (length((Q2 - apex).xy) < pupilR)
                        {
                            float3 r2 = RefractSafe(r, FaceAgainst(n2, r), N_LENS / N_AQ); float3 n3; float t3 = IntersectConic(Q2, r2, apex, C_BACK, n3);
                            if (t3 > 0 && any(r2 != 0))
                            {
                                float3 Q3 = Q2 + t3 * r2; float3 r3 = RefractSafe(r2, FaceAgainst(n3, r2), N_AQ / N_COR); float3 n4; float t4 = IntersectConic(Q3, r3, apex, C_FRONT, n4);
                                if (t4 > 0 && any(r3 != 0)) { float3 Q4 = Q3 + t4 * r3; float3 r4 = RefractSafe(r3, FaceAgainst(n4, r3), N_COR / N_AIR);
                                    if (any(r4 != 0)) { E.o4 = Q4; E.d4 = r4; E.w4 = Tin * R4 * Tin; } }
                            }
                        }
                    }
                }
            }
        }
    }
    return E;
}

// ---------------------------------------------------------------- emitters (eye-local mm)
// LED face = an emitting ELLIPTICAL DISC (centre c, unit normal n toward the eye, in-plane axes u, v, semi-axes ab); radiance L.
// iq's disk intersector (plane hit + inside test); the edge is antialiased over 'soft' mm (pixel footprint at the source).
float HitEllipse(float3 ro, float3 rd, float3 c, float3 n, float3 u, float3 v, float2 ab, float soft)
{
    float dn = dot(rd, n); if (dn > -1e-6) return 0;                       // must travel toward the emitting face
    float t = dot(c - ro, n) / dn; if (t <= 0) return 0;
    float3 q = ro + t * rd - c; float2 e = float2(dot(q, u) / ab.x, dot(q, v) / ab.y);
    float r = length(e); float m = soft / min(ab.x, ab.y);
    return 1.0 - smoothstep(1.0 - m, 1.0 + m, r);
}
// Elongated weak source (S + its smear tail) = a capsule a-b of radius rad (iq's capsule: closest approach of the ray to the
// segment); soft-edged by a Gaussian of the miss distance (the source's own extent, sigma = rad).
float HitCapsuleSoft(float3 ro, float3 rd, float3 a, float3 b, float rad)
{
    float3 ba = b - a, oa = ro - a; float baba = dot(ba, ba), bard = dot(ba, rd), baoa = dot(ba, oa), rdoa = dot(rd, oa);
    // closest points between the ray and the segment (2x2 linear system)
    float den = baba - bard * bard; float s = den > 1e-8 ? saturate((baoa - bard * rdoa) / den) : 0.0;
    float3 pa = a + s * ba; float t = max(dot(pa - ro, rd), 0.0); float dmin = length(ro + t * rd - pa);
    return exp(-0.5 * (dmin / rad) * (dmin / rad));
}
#endif
