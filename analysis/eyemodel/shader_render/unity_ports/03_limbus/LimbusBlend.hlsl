// LimbusBlend.hlsl -- Shader Graph Custom Function (File mode) for the IRIS (IrisMorph) and SCLERA (AnatomicalSclera) materials:
// the soft iris -> sclera transition and the darker outer iris band of the real BN f531 limbus (checklist 10).
// Globals set by LimbusGlobals.cs: _IS_EyeWorldToLocal (absolute world -> eye-local mm), _IS_Limbus (x iris radius R mm,
// y blend centre offset mm (beyond R), z blend 10-90 % width mm, w outer-band darkening (linear factor at the edge)),
// _IS_LimbusBand (x band start inside R (mm), y band full inside R (mm)), _IS_ScleraAlbedo (rgb), _IS_IrisEdgeAlbedo (rgb).
//
// Physics: the corneo-scleral junction is not an edge. The opaque sclera overlaps the clear cornea over the limbal zone and
// thins toward it (semi-opaque), so the iris image fades into the sclera over ~0.6 mm. The outer iris (ciliary zone + iris root)
// is seen and lit through the steep corneal periphery (higher Fresnel loss, longer path) and partly hidden by the scleral spur,
// so it is darker. Numbers: real f531 radial profile, nasal +-30 deg sector (UNITY_HELP/look_fixes_work/limbus_profiles.json),
// in LINEAR light (grey -> L = ((g - 14)/241)^(1/0.45)), 66.8 px/mm at the limbus:
//   mid iris (r 300 px) L 0.112;  outer band (358-376 px) L 0.068 -> factor 0.61;  sclera (> 440 px) L 0.237;
//   10 % / 50 % / 90 % of the iris->sclera step at 384 / 405 / 422 px -> 10-90 width 38 px = 0.57 mm;
//   real r50 lies ~20 px (0.3 mm) beyond the raster's iris edge (376.8 px): the +0.3 mm centre of the batch trace's '12-21' blend.
#ifndef LIMBUS_BLEND_HLSL
#define LIMBUS_BLEND_HLSL
float4x4 _IS_EyeWorldToLocal;
float4 _IS_Limbus;       // R, centre offset, 10-90 width, band factor
float4 _IS_LimbusBand;   // band start (mm inside R), band full (mm inside R)
float4 _IS_ScleraAlbedo, _IS_IrisEdgeAlbedo;

float LimbusRadiusMm(float3 positionAbsWS)
{
    float3 p = mul(_IS_EyeWorldToLocal, float4(positionAbsWS, 1)).xyz;
    return length(p.xy);          // radial distance from the eye axis (eye-local +z = the axis)
}
// logistic with a given 10-90 % width: s = w / (2 ln 9) = w / 4.394
float LimbusAlpha(float r) { float s = max(_IS_Limbus.z, 1e-3) / 4.394; return 1.0 / (1.0 + exp(-(r - (_IS_Limbus.x + _IS_Limbus.y)) / s)); }
float LimbusBand(float r)  { float R = _IS_Limbus.x; return lerp(1.0, _IS_Limbus.w, smoothstep(R - _IS_LimbusBand.x, R - _IS_LimbusBand.y, r)); }

// IRIS material: base colour in -> base colour out (darker outer band, then blended toward the sclera colour)
void LimbusIris_float(float3 PositionAbsWS, float3 BaseColorIn, out float3 BaseColorOut)
{
    float r = LimbusRadiusMm(PositionAbsWS);
    float3 c = BaseColorIn * LimbusBand(r);
    BaseColorOut = lerp(c, _IS_ScleraAlbedo.rgb, LimbusAlpha(r));
}
// SCLERA material: near the opening the sclera is still partly the iris-edge colour (scleral overlap of the clear cornea)
void LimbusSclera_float(float3 PositionAbsWS, float3 BaseColorIn, out float3 BaseColorOut)
{
    float r = LimbusRadiusMm(PositionAbsWS);
    BaseColorOut = lerp(_IS_IrisEdgeAlbedo.rgb, BaseColorIn, LimbusAlpha(r));
}
#endif
