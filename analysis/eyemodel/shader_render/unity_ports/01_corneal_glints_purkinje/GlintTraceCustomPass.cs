// GlintTraceCustomPass.cs -- HDRP 17 CustomPass driving GlintTracePass.shader (put both files + EyeOptics.hlsl in one folder under
// Assets/, e.g. Assets/IrisModel/Shaders/GlintTrace/). Add a global CustomPassVolume, injection point "Before Post Process", and
// this pass to it. Defaults are BN f531 (SHADER_RENDER/UNITY_PORTS/01_corneal_glints_purkinje/README.md: where each number comes from).
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

[System.Serializable]
public class GlintTraceCustomPass : CustomPass
{
    [Header("Frames")]
    public Transform eye;                 // SMI_Head_Rig/Eye (eye-local mm, +z into the eye)
    public Transform rig;                 // SMI_Head_Rig (the N2 / S source points below are rig-local)
    [Header("Eye")]
    public Vector3 apexLocal = new Vector3(0.021f, -0.008f, -13.85f);   // BN cornea fit to the exported cornea_front mesh (resid 0.1 um)
    public float pupilRadiusTrue = 2.5f / 1.09f;                         // scene pupilR / PupilMag
    public float irisDepthBelowApex = 3.6f;
    [Header("LED faces (P1, P2, P4)")]
    public Light ledTemporal, ledNasal, ledMirrorImage;                  // the [refit] lights and the '(mirror image)' light
    public Vector2 temporalSemiAxesMm = new Vector2(1.40f, 1.64f);      // GLINT_SHAPE 2a (2.8 x 3.3 mm full axes), checked by the f531 emulation
    public Vector2 nasalSemiAxesMm = new Vector2(3.00f, 2.60f);         // GLINT_SHAPE 2a 5.8 x 5.5 mm, v trimmed to the real N h/w 1.12 (f531 emulation)
    public float temporalRadiance = 170f, nasalRadiance = 340f;         // display-linear (1 = clip), from the UNSATURATED P2 contrasts (README 2)
    public float mirrorImageRadiance = 15f;                             // calibrate to M's measured peak (README 3)
    [Header("Weak goggle-fixed sources (rig-local mm)")]
    public bool n2On = true; public Vector3 n2Centre = new Vector3(-86.03f, 2.01f, -49.03f); public float n2RadiusMm = 0.9f, n2Radiance = 800f;
    public bool sOn = true; public Vector3 sSpot = new Vector3(-51.94f, -4.74f, -47.59f), sTailEnd = new Vector3(-53.86f, -8.27f, -44.31f);
    public float sRadiusMm = 0.65f, sRadianceSpot = 6.2f, sRadianceTail = 1.8f;
    [Header("Camera PSF (picture px) and gains")]
    public Vector2 psfSigmaPx = new Vector2(1.28f, 1.92f);              // M glint core, GLINT_SHAPE 1
    public float psfWingDiameterPx = 12.5f, psfWingWeight = 0.10f;     // GLINT_SHAPE gs_model 'c'; weight from the saturated areas (README 3)
    public float gainP1 = 1f, gainP2 = 1f, gainP4 = 0.7f, gainAll = 1f;   // P4 physical (cortex 1.386) x 0.7 on f531
    [Range(0, 1)] public int quality = 1;

    Material mat;
    protected override void Setup(ScriptableRenderContext renderContext, CommandBuffer cmd)
    {
        mat = CoreUtils.CreateEngineMaterial(Shader.Find("FullScreen/IrisStudy/GlintTracePass"));
    }
    void Face(string p, Light L, Vector2 ab, float rad)
    {
        if (L == null) { mat.SetVector(p + "_ab", Vector4.zero); return; }
        Vector3 c = eye.InverseTransformPoint(L.transform.position);
        Vector3 n = eye.InverseTransformDirection(L.transform.forward).normalized;      // emission axis (toward the eye)
        Vector3 u = Vector3.Cross(Vector3.up, n); u = u.sqrMagnitude < 1e-6f ? Vector3.right : u.normalized;   // horizontal in the face
        mat.SetVector(p + "_c", c); mat.SetVector(p + "_n", n); mat.SetVector(p + "_u", u);
        mat.SetVector(p + "_ab", new Vector4(ab.x, ab.y, rad, L.isActiveAndEnabled ? 1 : 0));
    }
    protected override void Execute(CustomPassContext ctx)
    {
        if (mat == null || eye == null) return;
        mat.SetMatrix("_WorldToEye", eye.worldToLocalMatrix);
        mat.SetVector("_ApexLocal", apexLocal);
        mat.SetVector("_Pupil", new Vector4(pupilRadiusTrue, irisDepthBelowApex, 0, 0));
        Face("_LedT", ledTemporal, temporalSemiAxesMm, temporalRadiance);
        Face("_LedN", ledNasal, nasalSemiAxesMm, nasalRadiance);
        Face("_LedM", ledMirrorImage, temporalSemiAxesMm, mirrorImageRadiance);       // a plane mirror keeps the face's size
        Transform R = rig != null ? rig : eye.parent;
        mat.SetVector("_N2_c", eye.InverseTransformPoint(R.TransformPoint(n2Centre)));
        mat.SetVector("_N2_ab", new Vector4(n2RadiusMm, 0, n2Radiance, n2On ? 1 : 0));
        mat.SetVector("_S_a", eye.InverseTransformPoint(R.TransformPoint(sSpot)));
        mat.SetVector("_S_b", eye.InverseTransformPoint(R.TransformPoint(sTailEnd)));
        mat.SetVector("_S_p", new Vector4(sRadiusMm, sRadianceSpot, sRadianceTail, sOn ? 1 : 0));
        mat.SetVector("_Psf", new Vector4(psfSigmaPx.x, psfSigmaPx.y, psfWingDiameterPx, psfWingWeight));
        mat.SetVector("_Gains", new Vector4(gainP1, gainP2, gainP4, gainAll));
        mat.SetFloat("_Quality", quality);
        CoreUtils.SetRenderTarget(ctx.cmd, ctx.cameraColorBuffer, ClearFlag.None);
        CoreUtils.DrawFullScreen(ctx.cmd, mat, ctx.propertyBlock, shaderPassId: 0);
    }
    protected override void Cleanup() { CoreUtils.Destroy(mat); }
}
