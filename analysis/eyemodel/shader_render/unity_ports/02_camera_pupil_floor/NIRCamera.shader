// NIRCamera.shader -- see NIRCamera.cs. Linear display radiance in, camera grey out.
// Order (physical): PSF on linear light -> + fixed defect pattern (grey, it is on the sensor) -> tone curve + clip -> noise.
// Noise: the PCG integer hash (Jarzynski & Olano, 'Hash Functions for GPU Rendering', JCGT 9(3) 2020; the hash family
// Shadertoy uses for stateless per-pixel noise), Box-Muller to a Gaussian.
Shader "Hidden/Shader/IrisStudy/NIRCamera"
{
    HLSLINCLUDE
    #pragma target 4.5
    #pragma only_renderers d3d11 vulkan metal
    #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Common.hlsl"
    #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Color.hlsl"
    #include "Packages/com.unity.render-pipelines.high-definition/Runtime/ShaderLibrary/ShaderVariables.hlsl"

    struct Attributes { uint vertexID : SV_VertexID; UNITY_VERTEX_INPUT_INSTANCE_ID };
    struct Varyings { float4 positionCS : SV_POSITION; float2 texcoord : TEXCOORD0; UNITY_VERTEX_OUTPUT_STEREO };
    Varyings Vert(Attributes input)
    {
        Varyings o; UNITY_SETUP_INSTANCE_ID(input); UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
        o.positionCS = GetFullScreenTriangleVertexPosition(input.vertexID); o.texcoord = GetFullScreenTriangleTexCoord(input.vertexID); return o;
    }
    TEXTURE2D_X(_MainTex);
    TEXTURE2D(_FixedPattern); SAMPLER(sampler_FixedPattern);
    float4 _Tone;      // black, span, gamma, clip radiance
    float4 _Cam;       // psf sigma (render px), noise sigma (grey), fixed-pattern gain, mirrorX
    float _OutSRGB, _Frame, _HasFP;

    uint Pcg(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
    float U01(uint v) { return (Pcg(v) >> 8) * (1.0 / 16777216.0); }
    float Lum(float3 c) { return dot(c, float3(0.3333, 0.3334, 0.3333)); }   // NIR camera is monochrome: the rig renders grey anyway

    float4 Frag(Varyings i) : SV_Target
    {
        UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
        int2 p = int2(i.texcoord * _ScreenSize.xy); int2 mx = int2(_ScreenSize.xy) - 1;
        // camera PSF: Gaussian gathered over +-3 sigma (separable weights, 2D loop; sigma ~1.1 px -> 7x7)
        float sg = max(_Cam.x, 0.3); int R = (int)ceil(3.0 * sg); float L = 0, W = 0;
        for (int y = -R; y <= R; y++) for (int x = -R; x <= R; x++)
        {
            float w = exp(-0.5 * (x * x + y * y) / (sg * sg)); int2 q = clamp(p + int2(x, y), 0, mx);
            L += w * Lum(LOAD_TEXTURE2D_X(_MainTex, q).xyz); W += w;
        }
        L = max(L / W, 0) / _Tone.w;
        float grey = _Tone.x + _Tone.y * pow(L, _Tone.z);
        if (_HasFP > 0.5)
        {   // the fixed pattern is in PICTURE coordinates (1451 x 1080, y down): mirror x for Unity's unflipped view
            float2 uv = i.texcoord; if (_Cam.w > 0.5) uv.x = 1.0 - uv.x; uv.y = 1.0 - uv.y;   // texture rows top-down vs UV bottom-up
            float dev = SAMPLE_TEXTURE2D_LOD(_FixedPattern, sampler_FixedPattern, uv, 0).r * 65535.0 / 256.0 - 128.0;
            grey += _Cam.z * dev;
        }
        grey = clamp(grey, 0, 255);
        if (_Cam.y > 0)
        {
            uint seed = (uint)p.x * 1973u + (uint)p.y * 9277u + (uint)_Frame * 26699u;
            float u1 = max(U01(seed), 1e-7), u2 = U01(seed ^ 0x9E3779B9u);
            grey = clamp(grey + _Cam.y * sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2), 0, 255);
        }
        grey = round(grey) / 255.0;
        float o = _OutSRGB > 0.5 ? SRGBToLinear(grey) : grey;          // stored 8 bit (after the target's sRGB encode) = camera grey
        return float4(o, o, o, 1);
    }
    ENDHLSL
    SubShader
    {
        Tags { "RenderPipeline" = "HDRenderPipeline" }
        Pass
        {
            Name "NIRCamera"
            ZWrite Off ZTest Always Blend Off Cull Off
            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            ENDHLSL
        }
    }
    Fallback Off
}
