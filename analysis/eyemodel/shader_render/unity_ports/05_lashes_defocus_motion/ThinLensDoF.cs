// ThinLensDoF.cs -- HDRP 17 custom post-process (Before Post Process) driving ThinLensDoF.shader. Turn HDRP's own Depth Of Field
// OFF on the same volume. Register in HDRP Global Settings > Custom Post Process Orders > Before Post Process.
using System;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

[Serializable, VolumeComponentMenu("Post-processing/IrisStudy/Thin-lens DoF (goggle camera, mm scene)")]
public sealed class ThinLensDoF : CustomPostProcessVolumeComponent, IPostProcessComponent
{
    public BoolParameter enable = new BoolParameter(false);
    public FloatParameter focusMm = new FloatParameter(73.0f);        // GLINT_SHAPE 2c: the never-defocused M glint at 73.05 / 73.28 mm
    public FloatParameter apertureMm = new FloatParameter(3.2f);      // with the lash blur (blur_model: lashes ~65.7 mm, sigma 6.2 px)
    public FloatParameter maxSigmaPx = new FloatParameter(12f);       // cap (lashes at 60 mm: sigma 8.5 px)
    public ClampedIntParameter samples = new ClampedIntParameter(96, 16, 256);
    Material m;
    public bool IsActive() => m != null && enable.value;
    public override CustomPostProcessInjectionPoint injectionPoint => CustomPostProcessInjectionPoint.BeforePostProcess;
    public override void Setup() { var sh = Shader.Find("Hidden/Shader/IrisStudy/ThinLensDoF"); if (sh != null) m = new Material(sh); }
    public override void Render(CommandBuffer cmd, HDCamera camera, RTHandle source, RTHandle destination)
    {
        if (m == null) return;
        m.SetTexture("_MainTex", source);
        m.SetVector("_Lens", new Vector4(focusMm.value, apertureMm.value, maxSigmaPx.value * camera.actualHeight / 1080f, samples.value));
        HDUtils.DrawFullScreen(cmd, m, destination, shaderPassId: 0);
    }
    public override void Cleanup() => CoreUtils.Destroy(m);
}
