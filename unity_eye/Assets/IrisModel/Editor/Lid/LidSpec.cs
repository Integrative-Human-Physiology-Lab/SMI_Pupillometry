// LidSpec.cs -- what every Plan 2 job and the LUT know about the upper lid (Plan 2, Task 2). The lid model behind it
// (ILidModel) is replaceable: "shell" today (LidBuilder), a head model with eyelashes later (Task 13). Units mm.
// Margin curve (head-fixed, model frame): y = lidY0 - lidCurv*x^2 - lidTilt*x, on the eye surface + lidGap.
using System;

[Serializable]
public class LashSpec
{
    public bool enabled = false;
    public float length = 8f, count = 80f, curl = 0.3f, thick = 0.08f;
}

[Serializable]
public class LidSpec
{
    public float lidY0 = 2.0f, lidCurv = 0.015f, lidTilt = 0f, lidThick = 1.5f;
    public LashSpec lash = new LashSpec();

    public static LidSpec From(RigParams p) => new LidSpec { lidY0 = p.lidY0, lidCurv = p.lidCurv, lidTilt = p.lidTilt, lidThick = p.lidThick, lash = p.lash ?? new LashSpec() };

    public void ApplyTo(RigParams p) { p.lidY0 = lidY0; p.lidCurv = lidCurv; p.lidTilt = lidTilt; p.lidThick = lidThick; p.lash = lash; }
}
