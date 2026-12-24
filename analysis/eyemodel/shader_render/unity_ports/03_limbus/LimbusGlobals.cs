// LimbusGlobals.cs -- sets the globals LimbusBlend.hlsl reads (attach to any object in the scene, e.g. SMI_Head_Rig/Eye).
using UnityEngine;

[ExecuteAlways]
public class LimbusGlobals : MonoBehaviour
{
    public Transform eye;                                   // SMI_Head_Rig/Eye (eye-local mm, +z = axis)
    public float irisRadiusMm = 5.9f;                       // the scene's irisR (HeadRigState.irisR)
    public float blendCentreBeyondMm = 0.30f;               // real r50 is ~20 px (0.3 mm) beyond the raster iris edge
    public float blendWidth10to90Mm = 0.57f;                // real f531: 38 px at 66.8 px/mm
    public float outerBandFactor = 0.61f;                   // linear-light ratio outer band / mid iris (nasal sector)
    public float bandStartInsideMm = 1.40f, bandFullInsideMm = 0.50f;   // r 300 -> 358 px below the 395 px edge
    public Color scleraAlbedo = new Color(0.45f, 0.45f, 0.45f);         // = ScleraGeo's current base colour
    public Color irisEdgeAlbedo = new Color(0.20f, 0.20f, 0.20f);       // the outer-band iris colour (display albedo)
    void Update()
    {
        if (eye == null) return;
        Shader.SetGlobalMatrix("_IS_EyeWorldToLocal", eye.worldToLocalMatrix);
        Shader.SetGlobalVector("_IS_Limbus", new Vector4(irisRadiusMm, blendCentreBeyondMm, blendWidth10to90Mm, outerBandFactor));
        Shader.SetGlobalVector("_IS_LimbusBand", new Vector4(bandStartInsideMm, bandFullInsideMm, 0, 0));
        Shader.SetGlobalVector("_IS_ScleraAlbedo", scleraAlbedo);
        Shader.SetGlobalVector("_IS_IrisEdgeAlbedo", irisEdgeAlbedo);
    }
}
