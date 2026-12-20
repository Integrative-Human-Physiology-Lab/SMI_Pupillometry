// EyeOptics.cs -- the anatomical (Le Grand) eye used by Plan 2's optics and path-traced shadows (rig frame, mm).
// Why not the HDRP eye mesh: its cornea is a 10.19 mm sphere (EyeGeometryTests) and its limbus radius 5.24 mm; a human
// cornea is 7.8 mm (Le Grand) with a ~5.9 mm limbus (HVID 11.8 mm). Glint positions scale with the corneal radius and
// the shadow on the iris depends on corneal refraction, so the fit and the LUT use this eye:
//   sclera sphere R 12 at the origin; cornea sphere R 7.8 whose centre sits on the gaze axis at CorneaCentre, placed so
//   that it meets the sclera exactly at the limbus (radius 5.9): limbus plane LimbusZ = sqrt(144 - 5.9^2) = 10.45 mm,
//   CorneaCentre = 5.35 mm, apex 13.15 mm; iris plane 3.4 mm behind the apex (anterior chamber depth 3.6 mm minus the
//   lens bulge) = 9.75 mm, iris radius 5.9 mm. Index 1.376 (cornea and aqueous treated as one medium).
using System;
using UnityEngine;

[Serializable]
public class EyeOptics
{
    public float scleraR = 12f, corneaR = 7.8f, limbusR = 5.9f, ior = 1.376f, irisDepthBelowApex = 3.4f;

    public float LimbusZ => Mathf.Sqrt(scleraR * scleraR - limbusR * limbusR);
    public float CorneaCentre => LimbusZ - Mathf.Sqrt(corneaR * corneaR - limbusR * limbusR);
    public float ApexZ => CorneaCentre + corneaR;
    public float IrisZ => ApexZ - irisDepthBelowApex;

    public Vector3 CorneaCentrePos(Vector2 gaze) => EyeGeometry.GazeDir(gaze.x, gaze.y) * CorneaCentre;
    public Vector3 LimbusCentrePos(Vector2 gaze) => EyeGeometry.GazeDir(gaze.x, gaze.y) * LimbusZ;
    public Vector3 PupilCentrePos(Vector2 gaze) => EyeGeometry.GazeDir(gaze.x, gaze.y) * IrisZ;

    public static EyeOptics LeGrand() => new EyeOptics();
}
