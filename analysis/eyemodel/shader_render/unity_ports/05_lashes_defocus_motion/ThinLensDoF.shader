// ThinLensDoF.shader -- the goggle camera's thin-lens defocus for a MILLIMETRE-scale scene (HDRP's physical DoF assumes metres and
// clamps f-number >= 0.7: our camera needs N ~ 0.006 in its units, so it cannot be used). Scatter-as-gather on linear light:
// every pixel q spreads a Gaussian of sigma_q = c(z_q)/4 (blur-circle diameter c = A F |z - s| / (z s), the convention of the lash
// models v1/v2), and pixel p gathers sum_q G(|p - q|; sigma_q) L_q / sum_q G(...). Samples on a Vogel (golden-angle) spiral.
// Combined in quadrature with the camera PSF elsewhere (port 02). Re-implemented: thin lens = Potmesil & Chakravarty 1981; the
// gather-of-scattered-kernels idea is the standard single-pass real-time DoF.
Shader "Hidden/Shader/IrisStudy/ThinLensDoF"
{
    HLSLINCLUDE
    #pragma target 4.5
    #pragma only_renderers d3d11 vulkan metal
    #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Common.hlsl"
    #include "Packages/com.unity.render-pipelines.high-definition/Runtime/ShaderLibrary/ShaderVariables.hlsl"
    struct Attributes { uint vertexID : SV_VertexID; UNITY_VERTEX_INPUT_INSTANCE_ID };
    struct Varyings { float4 positionCS : SV_POSITION; float2 texcoord : TEXCOORD0; UNITY_VERTEX_OUTPUT_STEREO };
    Varyings Vert(Attributes input)
    {
        Varyings o; UNITY_SETUP_INSTANCE_ID(input); UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
        o.positionCS = GetFullScreenTriangleVertexPosition(input.vertexID); o.texcoord = GetFullScreenTriangleTexCoord(input.vertexID); return o;
    }
    TEXTURE2D_X(_MainTex);
    float4 _Lens;        // x focus distance s (scene units = mm, along the view axis), y aperture diameter A (mm), z max sigma (px), w samples
    float SigmaPx(float zEye)
    {
        float F = 0.5 * _ScreenSize.y * UNITY_MATRIX_P[1][1];                 // focal length in px
        float c = _Lens.y * F * abs(zEye - _Lens.x) / max(zEye * _Lens.x, 1e-3);
        return min(c * 0.25, _Lens.z);
    }
    float4 Frag(Varyings i) : SV_Target
    {
        UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
        float2 p = i.texcoord * _ScreenSize.xy; int2 mx = int2(_ScreenSize.xy) - 1;
        int N = (int)_Lens.w; float Rmax = 3.0 * _Lens.z;
        float3 acc = 0; float wsum = 0;
        for (int k = 0; k < N; k++)
        {
            float r = Rmax * sqrt((k + 0.5) / N); float a = k * 2.39996323;     // golden angle
            int2 q = clamp(int2(p + r * float2(cos(a), sin(a))), 0, mx);
            float z = LinearEyeDepth(LoadCameraDepth(q), _ZBufferParams); float s = max(SigmaPx(z), 0.35);
            float d2 = dot(float2(q) + 0.5 - p, float2(q) + 0.5 - p);
            float w = exp(-0.5 * d2 / (s * s)) * Rmax * Rmax / (2.0 * s * s * N);   // g(d; s) x (area per spiral sample pi Rmax^2 / N)
            acc += w * LOAD_TEXTURE2D_X(_MainTex, q).rgb; wsum += w;
        }
        // the centre pixel (area 1 px): keeps in-focus pixels their own value
        { float z = LinearEyeDepth(LoadCameraDepth(int2(p)), _ZBufferParams); float s = max(SigmaPx(z), 0.35); float w = 1.0 / (6.2831853 * s * s);
          acc += w * LOAD_TEXTURE2D_X(_MainTex, int2(p)).rgb; wsum += w; }
        return float4(acc / max(wsum, 1e-12), 1);
    }
    ENDHLSL
    SubShader
    {
        Tags { "RenderPipeline" = "HDRenderPipeline" }
        Pass
        {
            Name "ThinLensDoF"
            ZWrite Off ZTest Always Blend Off Cull Off
            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            ENDHLSL
        }
    }
    Fallback Off
}
