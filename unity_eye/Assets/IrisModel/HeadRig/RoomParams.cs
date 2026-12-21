// RoomParams.cs -- parameters of the room around the SMI head rig (RoomBuilder). mm, rig frame (eye centre at the
// origin, -z ahead to the door, +x = the subject's LEFT, +y up). Measured: door wall (Brock string) 1500 mm ahead
// (BN protocol sheet: chair 1.5 m from the string's wall), 10 lux at the forehead. The rest are placeholders.
using UnityEngine;

public class RoomParams : MonoBehaviour
{
    [Header("Room (mm)")]
    public float doorDistance = 1500f, backDistance = 2500f, roomWidth = 6000f, roomHeight = 2600f, eyeHeight = 1200f;   // Valentin on room_check: "triple the width" (2 -> 6 m)
    public float doorWidth = 900f, doorHeight = 2050f, doorOffsetX = 0f;
    public float wallAlbedo = 0.6f, floorAlbedo = 0.3f, doorAlbedo = 0.4f;   // NIR placeholders
    [Header("Experimenters behind the subject (laptops: LCD/LED screens, ~no 950 nm, and behind the head)")]
    public bool experimenters = true; public float deskDistance = 1100f, deskWidth = 1400f; public int laptops = 2;
    [Header("Brock string (mm)")]
    public float noseForward = 40f, noseOffsetX = -32f, noseOffsetY = -20f, stringDiameter = 1.5f;   // nose ~32 mm nasal of the left eye
    [Header("Lamp: fabric shade, corner left of the door")]
    public bool lampOn = true;
    public Vector3 lampPosition = new Vector3(2750f, -400f, -1250f);   // corner left of the door (x = roomWidth/2 - 250); y -400 = 0.8 m high (eye at 1.2 m); 300 = 1.5 m
    public float shadeDiameter = 300f, shadeHeight = 250f;
    public enum Bulb { Incandescent60W, LED }
    public Bulb bulb = Bulb.Incandescent60W;
    [Tooltip("NIR irradiance at the eye from the lamp / from one goggle LED (850-1050 nm band, no hot mirror): " +
             "10-lux bound for a 2700-3000 K incandescent = 6.6-9.5 uW/cm2 vs 255-398 uW/cm2 per LED -> 0.017-0.037")]
    public float incandescentEyeRatio = 0.024f;     // 9.5 uW/cm2 (10 lux, 2700 K, 850-1050 nm) / ~400 uW/cm2 (one LED, 1.35 mW, +-25 deg, 24 mm)
    [Tooltip("NIR transmission of the hot mirror for room light reaching the eye through the goggle's open front (placeholder)")]
    public float hotMirrorNIRTransmission = 0.1f;
    public float ledBulbFactor = 0.01f;            // white LED bulbs emit ~no 950 nm: ~1 % of the incandescent value
    [Tooltip("goggle LED distance to the eye (mm) used to convert the ratio into a point-light intensity")]
    public float ledDistance = 30f;

    public float EyeRatio() => incandescentEyeRatio * (bulb == Bulb.LED ? ledBulbFactor : 1f) * hotMirrorNIRTransmission;
    // forward-trace intensity (units of the temporal LED's on-axis intensity) so that the lamp's irradiance at the eye is
    // EyeRatio x that of one LED at 24 mm:  I = ratio * (d_lamp / 24)^2
    public float LampTraceIntensity(float dLampMm) => EyeRatio() * (dLampMm / 24f) * (dLampMm / 24f);
    // intensity in the rig's LED units so that E_lamp / E_LED(one) at the eye = EyeRatio
    public float LampIntensity(HeadRigState st)
    {
        float ledI = 150f;
        if (st != null && st.ledRoot != null) foreach (var l in st.ledRoot.GetComponentsInChildren<Light>(true)) { ledI = l.intensity; break; }
        float dl = lampPosition.magnitude;
        return ledI * EyeRatio() * (dl / ledDistance) * (dl / ledDistance);
    }
    public float ShadeEmission() => EyeRatio() * 0.5f;   // a faint glow so the shade is visible; the light is the point source
}
