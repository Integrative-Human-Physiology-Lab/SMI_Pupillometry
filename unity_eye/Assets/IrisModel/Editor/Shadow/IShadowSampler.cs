// IShadowSampler.cs -- the lid shadow factor at pupil-edge points for one model state (Plan 2, Tasks 8-9).
// The job calls Nolid(pose) once per (gaze, pupil) pose (the no-lid reference render, shared by every lid node of
// that pose), then Sample(lid) for each lid node. Real samplers path-trace in short slices and `yield` between them
// (GPU TDR protection). Angles are FRAME angles (deg, 0 = image right, 90 = down) about the apparent pupil centre;
// offsets are mm at the iris plane from the pupil edge (+ = into the iris).
using System;
using System.Collections;
using UnityEngine;

[Serializable]
public class ShadowPose { public float gazeX, gazeY, pupilR; }

public class ShadowSample
{
    public float[,] factor;              // [angle, offset]
    public float apparentPupilPx, noise;
    public float[] columnProfile = new float[0];
}

public interface IShadowSampler
{
    IEnumerator Nolid(RigParams p, ShadowPose pose);
    IEnumerator Sample(RigParams p, LidSpec lid, ShadowPose pose, float[] anglesDeg, float[] offsetsMm, ShadowSample result);
}

// test double (and the "fake" sampler of the build_lut job): factor = f(lid, pose, angle, offset); counts its calls
public class FakeShadowSampler : IShadowSampler
{
    public Func<LidSpec, ShadowPose, float, float, float> F;
    public int NolidCalls, SampleCalls;
    public Action<int> AfterSample;      // tests: e.g. request a cancel after n samples

    public FakeShadowSampler(Func<LidSpec, ShadowPose, float, float, float> f = null) { F = f ?? Linear; }

    // a linear function of every axis (multilinear interpolation reproduces it exactly)
    public static float Linear(LidSpec l, ShadowPose q, float ang, float off) =>
        0.5f + 0.1f * l.lidY0 + 1f * l.lidTilt + 2f * l.lidCurv + 0.01f * q.gazeX - 0.02f * q.gazeY + 0.05f * q.pupilR + 0.001f * ang + 0.3f * off;

    public IEnumerator Nolid(RigParams p, ShadowPose pose) { NolidCalls++; yield return null; }

    public IEnumerator Sample(RigParams p, LidSpec lid, ShadowPose pose, float[] a, float[] o, ShadowSample r)
    {
        r.factor = new float[a.Length, o.Length];
        for (int i = 0; i < a.Length; i++) for (int j = 0; j < o.Length; j++) r.factor[i, j] = F(lid, pose, a[i], o[j]);
        r.apparentPupilPx = 100f * pose.pupilR; r.noise = 0.01f;
        SampleCalls++;
        AfterSample?.Invoke(SampleCalls);
        yield return null;
    }
}
