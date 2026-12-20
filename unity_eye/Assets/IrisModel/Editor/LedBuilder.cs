// LedBuilder.cs -- the goggle's infrared LEDs (Plan 1, Task 5). Each LED is a small spherical HDRP light of
// diameter `size` mm (a point light with a shape radius: an area light for soft shadows and penumbrae, in both
// ray-traced and shadow-map modes). Positions in mm in the scene frame. Any LED outside the eye-cup volume
// (outside the housing, behind the eye, inside the eyeball, behind the hot mirror) is rejected with an exception
// naming it.
using System;
using UnityEngine;

[Serializable]
public class Led
{
    public string name = "";
    public float x, y, z;
    public float size = 1f;          // mm (emitter diameter)
    public float intensity = 300f;   // candela
}

public static class LedBuilder
{
    public static Led[] Defaults() => new[]
    {
        // left eye: nasal = subject's right = -x; temporal = +x. On the eye-cup rim, 18 mm from the eye centre,
        // at pupil height.
        new Led { name = "LED_nasal", x = -15f, y = 0f, z = -10f },
        new Led { name = "LED_temporal", x = 15f, y = 0f, z = -10f },
    };

    public static GameObject Build(RigParams p, Transform root, bool rayTraced)
    {
        var leds = p.leds != null && p.leds.Length > 0 ? p.leds : Defaults();
        var g = new GameObject("LEDs");
        g.transform.SetParent(root, false);
        for (int i = 0; i < leds.Length; i++)
        {
            var L = leds[i];
            string nm = string.IsNullOrEmpty(L.name) ? "LED_" + i : L.name;
            var pos = new Vector3(L.x, L.y, L.z);
            string why = GoggleBuilder.CheckInCup(p, pos);
            if (why != null) throw new ArgumentException($"LED '{nm}' at ({L.x}, {L.y}, {L.z}) mm is outside the eye cup: {why}");
            HdrpUtil.PointLight(nm, pos, L.intensity, L.size / 2f, rayTraced, g.transform);
        }
        return g;
    }
}
