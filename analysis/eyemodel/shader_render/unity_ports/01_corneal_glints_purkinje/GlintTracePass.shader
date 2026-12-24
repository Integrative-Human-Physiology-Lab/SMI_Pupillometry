// GlintTracePass.shader -- HDRP 17 full-screen custom pass: every corneal glint of the real BN f531 frame, traced analytically.
//   P1 of the two refit LEDs as their measured ELLIPTICAL FACES (fixes checklist 1, 2: oval T h/w 1.46, small N);
//   P1 of the temporal LED's hot-mirror image (M, already right in Unity; kept so all glints share one PSF);
//   P2 of both LEDs (corneal back surface; checklist 4, 5); P4 of both LEDs through the pupil (lens back; checklist 6);
//   P1 of the weak goggle-fixed sources N2 (disc) and S + smear tail (capsule) (checklist 7, 8).
// The camera PSF is GATHERED (Shadertoy-style supersampling of an analytic signal): core Gaussian sigma (1.28, 1.92) px (the
// unsaturated M glint, GLINT_SHAPE 1) + a weak wide pillbox wing (diameter 12.5 px, GLINT_SHAPE gs_model 'c') that makes
// over-exposed cores spread the way the real T and N do. Radiance is added to the camera colour BEFORE post-processing,
// by additive blending into HDRP's pre-exposed colour buffer, so radiances are DISPLAY-LINEAR (1.0 = the sensor's clip).
// Occlusion: a glint is drawn only where the cornea is the first opaque-depth surface (lid, lashes, skin in front hide it).
Shader "FullScreen/IrisStudy/GlintTracePass"
{
    HLSLINCLUDE
    #pragma vertex Vert
    #pragma target 4.5
    #pragma only_renderers d3d11 vulkan metal
    #include "Packages/com.unity.render-pipelines.high-definition/Runtime/RenderPipeline/RenderPass/CustomPass/CustomPassCommon.hlsl"
    #include "EyeOptics.hlsl"

    float4x4 _WorldToEye;            // absolute world -> eye-local (mm)
    float4   _ApexLocal;             // xyz anterior apex (eye-local)
    float4   _Pupil;                 // x true pupil radius (mm), y iris-plane depth below the apex (mm)
    // LED faces (eye-local): centre, normal (toward the eye), u axis, semi-axes (xy, mm), radiance (w)
    float4   _LedT_c, _LedT_n, _LedT_u, _LedT_ab;   // _LedT_ab: x,y semi-axes; z radiance; w 1 = on
    float4   _LedN_c, _LedN_n, _LedN_u, _LedN_ab;
    float4   _LedM_c, _LedM_n, _LedM_u, _LedM_ab;   // the temporal LED's image in the hot mirror
    float4   _N2_c, _N2_ab;                          // N2: disc facing the eye; ab: x radius, z radiance, w on
    float4   _S_a, _S_b, _S_p;                       // S: capsule a (spot) -> b (tail end); p: x radius mm, y radiance at a, z at b, w on
    float4   _Psf;                                    // x sigma_h px, y sigma_v px, z wing diameter px, w wing weight
    float4   _Gains;                                  // x P1 gain, y P2 gain, z P4 gain, w global gain (calibration, default 1)
    float    _Quality;                                // 0: 3x3 core, 1: 5x5 core + 16 wing samples

    float SourcesP1(float3 o, float3 d, float soft)
    {
        float L = 0;
        float3 vT = cross(_LedT_n.xyz, _LedT_u.xyz), vN = cross(_LedN_n.xyz, _LedN_u.xyz), vM = cross(_LedM_n.xyz, _LedM_u.xyz);
        L += _LedT_ab.w * _LedT_ab.z * HitEllipse(o, d, _LedT_c.xyz, _LedT_n.xyz, _LedT_u.xyz, vT, _LedT_ab.xy, soft);
        L += _LedN_ab.w * _LedN_ab.z * HitEllipse(o, d, _LedN_c.xyz, _LedN_n.xyz, _LedN_u.xyz, vN, _LedN_ab.xy, soft);
        L += _LedM_ab.w * _LedM_ab.z * HitEllipse(o, d, _LedM_c.xyz, _LedM_n.xyz, _LedM_u.xyz, vM, _LedM_ab.xy, soft);
        if (_N2_ab.w > 0) { float3 n2 = normalize(-_N2_c.xyz); float3 u2 = normalize(cross(n2, float3(0, 1, 0))); L += _N2_ab.z * HitEllipse(o, d, _N2_c.xyz, n2, u2, cross(n2, u2), _N2_ab.xx, soft); }
        if (_S_p.w > 0)
        {   // radiance tapers linearly from the spot (a) to the tail end (b)
            float3 ba = _S_b.xyz - _S_a.xyz; float s = saturate(dot(o + d * max(dot(_S_a.xyz - o, d), 0) - _S_a.xyz, ba) / dot(ba, ba));
            L += lerp(_S_p.y, _S_p.z, s) * HitCapsuleSoft(o, d, _S_a.xyz, _S_b.xyz, _S_p.x);
        }
        return L;
    }
    float SourcesLED(float3 o, float3 d, float soft)        // P2 / P4: the two LEDs only (the weak sources are below detection there)
    {
        float3 vT = cross(_LedT_n.xyz, _LedT_u.xyz), vN = cross(_LedN_n.xyz, _LedN_u.xyz);
        return _LedT_ab.w * _LedT_ab.z * HitEllipse(o, d, _LedT_c.xyz, _LedT_n.xyz, _LedT_u.xyz, vT, _LedT_ab.xy, soft)
             + _LedN_ab.w * _LedN_ab.z * HitEllipse(o, d, _LedN_c.xyz, _LedN_n.xyz, _LedN_u.xyz, vN, _LedN_ab.xy, soft);
    }
    // radiance of the corneal reflections along one camera ray (eye-local); tFront for the depth test
    float GlintRadiance(float3 roE, float3 rdE, out float tFront)
    {
        EyeExit E = TraceEye(roE, rdE, _ApexLocal.xyz, _Pupil.x, _Pupil.y); tFront = E.tFront;
        if (E.tFront < 0) return 0;
        float soft = 0.05;                                   // mm at the source: sub-pixel edge AA (the PSF does the rest)
        float L = _Gains.x * E.w1 * SourcesP1(E.o1, E.d1, soft);
        if (E.w2 > 0) L += _Gains.y * E.w2 * SourcesLED(E.o2, E.d2, soft);
        if (E.w4 > 0) L += _Gains.z * E.w4 * SourcesLED(E.o4, E.d4, soft);
        return L * _Gains.w;
    }
    float3 EyeRay(float2 pixel, out float3 roE)
    {
        float2 ndc = pixel * _ScreenSize.zw;
        float3 pRWS = ComputeWorldSpacePosition(ndc, 0.5, UNITY_MATRIX_I_VP);           // a point on the pixel's ray (camera-relative)
        float3 camAbs = GetAbsolutePositionWS(GetCurrentViewPosition()); float3 pAbs = GetAbsolutePositionWS(pRWS);
        roE = mul(_WorldToEye, float4(camAbs, 1)).xyz;
        return normalize(mul((float3x3)_WorldToEye, pAbs - camAbs));
    }

    float4 FullScreenPass(Varyings varyings) : SV_Target
    {
        UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(varyings);
        float2 px = varyings.positionCS.xy;
        float3 roE; float3 rdE = EyeRay(px, roE);
        // cheap cull: the central ray must hit the anterior cornea
        float3 nn; if (IntersectConic(roE, rdE, _ApexLocal.xyz, C_FRONT, nn) < 0) return float4(0, 0, 0, 0);
        // depth test against the opaque scene (the cornea glaze is transparent and writes no depth)
        float depth = LoadCameraDepth(px); PositionInputs pi = GetPositionInput(px, _ScreenSize.zw, depth, UNITY_MATRIX_I_VP, UNITY_MATRIX_V);
        float3 sAbs = GetAbsolutePositionWS(pi.positionWS); float3 camAbs = GetAbsolutePositionWS(GetCurrentViewPosition());
        float sceneDist = (depth == UNITY_RAW_FAR_CLIP_VALUE) ? 1e9 : length(mul((float3x3)_WorldToEye, sAbs - camAbs));
        // PSF gather: core Gaussian on a grid out to 2 sigma, + the wide pillbox wing on two rings
        int K = _Quality > 0.5 ? 2 : 1; float sumW = 0, L = 0, tF;
        for (int j = -K; j <= K; j++) for (int i = -K; i <= K; i++)
        {
            float2 o = float2(i, j) * _Psf.xy;                       // samples at 0, +-1 sigma (and +-2 sigma for K = 2)
            float w = exp(-0.5 * dot(o / _Psf.xy, o / _Psf.xy));
            float3 r0; float3 rd = EyeRay(px + o, r0); float g = GlintRadiance(r0, rd, tF);
            if (tF > 0 && tF < sceneDist + 0.05) L += w * g; sumW += w;
        }
        L = L / sumW * (1.0 - _Psf.w);
        if (_Quality > 0.5 && _Psf.w > 0)
        {
            float Lw = 0; [unroll] for (int k = 0; k < 16; k++)
            {
                float a = 6.2831853 * ((k & 7) + (k < 8 ? 0.0 : 0.5)) / 8.0; float rr = (k < 8 ? 0.35 : 0.8) * _Psf.z * 0.5;   // pillbox: rings at 0.35 / 0.8 of its radius
                float2 o = rr * float2(cos(a), sin(a)); float3 r0; float3 rd = EyeRay(px + o, r0); float g = GlintRadiance(r0, rd, tF);
                if (tF > 0 && tF < sceneDist + 0.05) Lw += g;
            }
            L += _Psf.w * Lw / 16.0;
        }
        return float4(L, 0);          // ADDED to the PRE-EXPOSED camera colour (Blend One One): L is display-linear, 1.0 = sensor clip
    }
    ENDHLSL

    SubShader
    {
        Tags { "RenderPipeline" = "HDRenderPipeline" }
        Pass
        {
            Name "GlintTrace"
            ZWrite Off ZTest Always Blend One One Cull Off
            HLSLPROGRAM
            #pragma fragment FullScreenPass
            ENDHLSL
        }
    }
    Fallback Off
}
