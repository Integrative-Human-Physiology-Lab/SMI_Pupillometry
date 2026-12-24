// NIRCamera.cs -- HDRP 17 custom post-process: the goggle camera's own image formation AFTER the optics (DoF / motion blur run
// first, in linear light): camera PSF, the sensor's fixed defect pattern, the tone curve grey = 14 + 241 L^0.45 with clipping,
// and sensor noise. Register it in HDRP Global Settings > Custom Post Process Orders > After Post Process, then add it to the
// VirtualCam's Volume. Requires Tonemapping = None, Bloom off (README).
using System;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

[Serializable, VolumeComponentMenu("Post-processing/IrisStudy/NIR Camera (BN goggle)")]
public sealed class NIRCamera : CustomPostProcessVolumeComponent, IPostProcessComponent
{
    public BoolParameter enable = new BoolParameter(false);
    [Tooltip("display-linear radiance that reaches the clip (1 = HDRP's pre-exposed 1.0); keep 1 and set the scene exposure instead")]
    public FloatParameter clipRadiance = new FloatParameter(1f);
    public FloatParameter black = new FloatParameter(14f);            // blur_model / light_model tone curve
    public FloatParameter span = new FloatParameter(241f);
    public FloatParameter gamma = new FloatParameter(0.45f);
    public FloatParameter psfSigmaPx = new FloatParameter(1.1f);      // GLINT_SHAPE: glint edge spread 1.0-1.2 px, depth-independent (picture px)
    public FloatParameter noiseSigmaGrey = new FloatParameter(3.3f);  // pupil floor p5-p95 8-19 grey on f531 -> sigma ~3.3 (after H.264)
    public TextureParameter fixedPattern = new TextureParameter(null); // SENSOR_FIXED_PATTERN_LEFT_grey_plus128_x256.png (R16, linear)
    public FloatParameter fixedPatternGain = new FloatParameter(1f);
    public BoolParameter mirrorX = new BoolParameter(true);           // Unity VirtualCam = picture mirrored (x_unity = 1450 - x_picture)
    public BoolParameter outputIsSRGB = new BoolParameter(true);      // the target RT/backbuffer encodes sRGB: write so the stored 8 bit = grey
    public FloatParameter pictureWidthPx = new FloatParameter(1451f); // PSF / noise are in picture px: scaled by render width / this

    Material m;
    public bool IsActive() => m != null && enable.value;
    public override CustomPostProcessInjectionPoint injectionPoint => CustomPostProcessInjectionPoint.AfterPostProcess;
    public override void Setup()
    {
        var sh = Shader.Find("Hidden/Shader/IrisStudy/NIRCamera"); if (sh != null) m = new Material(sh);
    }
    public override void Render(CommandBuffer cmd, HDCamera camera, RTHandle source, RTHandle destination)
    {
        if (m == null) return;
        float s = camera.actualWidth / Mathf.Max(1f, pictureWidthPx.value);
        m.SetTexture("_MainTex", source);
        m.SetVector("_Tone", new Vector4(black.value, span.value, gamma.value, clipRadiance.value));
        m.SetVector("_Cam", new Vector4(psfSigmaPx.value * s, noiseSigmaGrey.value, fixedPatternGain.value, mirrorX.value ? 1 : 0));
        m.SetFloat("_OutSRGB", outputIsSRGB.value ? 1 : 0);
        m.SetFloat("_Frame", Time.frameCount);
        if (fixedPattern.value != null) { m.SetTexture("_FixedPattern", fixedPattern.value); m.SetFloat("_HasFP", 1); } else m.SetFloat("_HasFP", 0);
        HDUtils.DrawFullScreen(cmd, m, destination, shaderPassId: 0);
    }
    public override void Cleanup() => CoreUtils.Destroy(m);
}
