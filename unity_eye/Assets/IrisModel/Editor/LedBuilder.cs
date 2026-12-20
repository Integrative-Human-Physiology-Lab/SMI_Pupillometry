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
    public float intensity = 150f;   // candela
}

public static class LedBuilder
{
    // Rim LEDs at eye level, nasal and temporal, ON THE GOGGLE FRAME's inner edge (the cushion ring's front edge),
    // along the directions that give BN frame 531's glints (nasal ~0.85, temporal ~1.1 pupil radii, pupil ~3.7 mm ->
    // ~3.1 / 4.1 mm on a 7.85 mm cornea: ~46 deg / ~63 deg off axis from the cornea's centre of curvature (0, 0, -6)).
    // Approximations until Plan 2 fits them from the glints.
    public static Led[] Defaults() => new[]
    {
        new Led { name = "LED_nasal", x = -15f, y = 0f, z = -19.5f },       // left eye: nasal = subject's right = -x
        new Led { name = "LED_temporal", x = 20f, y = 0f, z = -16.5f },
    };

    // corneal glint size: HDRP shades a punctual light's specular with GGX at roughness >= (1 - maxSmoothness)^2.
    // At the default (0.99) a small LED on the smooth cornea gives a sub-pixel glint that vanishes. Set the minimum
    // roughness to half the LED's angular radius seen from the cornea (0.5 radius / distance): a glint of about the
    // LED's image size without a wide GGX haze over the pupil.
    static void GlintSize(Light light, Vector3 pos, float radius)
    {
        var hd = light.GetComponent<UnityEngine.Rendering.HighDefinition.HDAdditionalLightData>();
        float d = Mathf.Max(1f, (pos - new Vector3(0, 0, -13.85f)).magnitude);
        hd.maxSmoothness = Mathf.Clamp01(1f - Mathf.Sqrt(0.5f * radius / d));   // half the angular radius: GGX tails
    }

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
            var light = HdrpUtil.PointLight(nm, pos, L.intensity, L.size / 2f, rayTraced, g.transform);
            GlintSize(light, pos, L.size / 2f);
        }
        if (p.ledAtLens)
        {
            // an LED on a post beside the lens, in the temple box: its light reaches the eye via the hot mirror, which
            // reflects IR ~100 %: equivalent to the same LED at its mirror image (like the virtual camera)
            var side = GoggleBuilder.Reflect(p, new Vector3(0, p.camHeight, -p.camDist));
            var led = side + new Vector3(0, 0, p.lensLedOffset);
            var img = GoggleBuilder.Reflect(p, led);
            var ll = HdrpUtil.PointLight("LED_lens (mirror image)", img, leds.Length > 0 ? leds[0].intensity : 300f, 0.5f, rayTraced, g.transform);
            GlintSize(ll, img, 0.5f);
        }
        return g;
    }
}
