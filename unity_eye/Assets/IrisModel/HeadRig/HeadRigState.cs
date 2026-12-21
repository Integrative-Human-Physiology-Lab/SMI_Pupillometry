// HeadRigState.cs -- live state of the SMI head rig scene (SMI_Head_Rig.unity): the Gawain head (cropped to the
// left orbit, lid blendshapes), our rig eye, goggles, LEDs, the reference overlay. HeadRigWindow edits these values
// and calls Apply(); everything is applied directly to the scene objects so the Scene/Game view updates live.
// Units: mm and degrees, in the rig frame (eye centre at the origin, gaze along -z, x = subject's LEFT).
using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

[ExecuteAlways]
public class HeadRigState : MonoBehaviour
{
    [Header("Lid (Gawain Snappers blendshapes, 0..100)")]
    public float blinkL = 0f;          // eye_blink_2 (left upper lid down)
    public float upperLidUpL = 5f;     // upr_lid_up_1 (left upper lid up)
    public float lowerLidDownL = 0f;   // lwr_lid_dn_1
    public float lowerLidUpL = 0f;     // lwr_lid_up_1
    public float squintL = 0f;         // eye_squint_3

    [Header("Head placement relative to the rig eye (mm)")]
    public Vector3 headOffset = Vector3.zero;

    [Header("Eye")]
    public float gazeX = 0f, gazeY = 0f;   // deg
    public float pupilR = 3.35f;            // mm (physical; the cornea magnifies ~1.13x)
    public float irisR = 6f;                // mm, set by the builder from the rig eye

    [Header("Camera (VirtualCam: thin lens; DOF in HDRP)")]
    public float fNumber = 2f;
    public float focusMm = 69f;             // focus distance from the virtual camera (pupil plane)
    public float lensFocalMm = 12f;         // M12 board lens (thin-lens f; magnification ~0.22 at ~65-70 mm)
    public bool dofOn = true;
    [HideInInspector] public string dofInfo = "";

    [Header("Reference overlay (BN_070622 L f531, mirrored for VirtualCam)")]
    public bool overlayOn = false;
    [Range(0, 1)] public float overlayAlpha = 0.5f;

    [Header("Scene references (set by HeadRigBuilder)")]
    public SkinnedMeshRenderer head;
    public MeshFilter lashes;
    public Transform headRoot, eye, ledRoot;
    public Camera virtualCam;
    public Renderer overlay;
    public Volume dofVolume;
    public Material eyeMaterial;
    public string pupilFracProperty = "Vector1_2D21A623", pupilRadiusProperty = "Vector1_DFF948F3", pupilApertureProperty = "Vector1_FEA38ABB";
    public float texPupilRadius = 0.31f;

    // lash follow: each lash vertex copies the blendshape offset of its nearest head vertex (Gawain used SkinAttachment)
    [HideInInspector] public Vector3[] lashRest;
    [HideInInspector] public int[] lashNearest;
    [HideInInspector] public string[] shapeNames = { "eye_blink_2", "upr_lid_up_1", "lwr_lid_dn_1", "lwr_lid_up_1", "eye_squint_3" };

    Mesh lashLive;

    float[] Weights() => new[] { blinkL, upperLidUpL, lowerLidDownL, lowerLidUpL, squintL };

    void OnEnable() { Apply(); }

    public void Apply()
    {
        if (head != null && head.sharedMesh != null)
        {
            var m = head.sharedMesh; var w = Weights();
            for (int i = 0; i < shapeNames.Length; i++)
            {
                int bi = m.GetBlendShapeIndex(shapeNames[i]);
                if (bi >= 0) head.SetBlendShapeWeight(bi, w[i]);
            }
            UpdateLashes(m, w);
            GlobeFix();
        }
        if (headRoot != null) headRoot.localPosition = HeadRootBase + headOffset;
        if (eye != null) eye.localRotation = Quaternion.Euler(gazeY, -gazeX, 0);
        if (eyeMaterial != null && irisR > 0)
        {
            eyeMaterial.SetFloat(pupilRadiusProperty, texPupilRadius);
            eyeMaterial.SetFloat(pupilFracProperty, pupilR / irisR);
            eyeMaterial.SetFloat(pupilApertureProperty, 0f);
        }
        if (virtualCam != null)
        {
            var hd = virtualCam.GetComponent<HDAdditionalCameraData>();
            if (hd != null) { hd.physicalParameters.aperture = fNumber; hd.physicalParameters.focusDistance = focusMm; }
        }
        if (dofVolume != null)
        {
            dofVolume.enabled = dofOn;
            if (dofVolume.sharedProfile != null && dofVolume.sharedProfile.TryGet<DepthOfField>(out var dof)) ThinLensToManualDof(dof);
        }
        if (overlay != null)
        {
            overlay.enabled = overlayOn;
            if (overlay.sharedMaterial != null)
            {
                var c = overlay.sharedMaterial.GetColor("_UnlitColor"); c.a = overlayAlpha;
                overlay.sharedMaterial.SetColor("_UnlitColor", c);
            }
        }
    }

    [HideInInspector] public Vector3 HeadRootBase;

    // ---- globe fix (2026-12-21): Gawain's draped upper lid has its back (conjunctival) surface INSIDE our globe /
    // cornea (seen in the sagittal sections). After every Apply the skinned head is baked and every vertex in front of
    // the eye centre that lies inside the globe/cornea surface is pushed out along the view axis to 0.05 mm in front
    // of it; that mesh is what renders (child "HeadGlobeFixed", skinned renderer off) and what jobs use as the collider.
    [Header("Globe fix: lid back surface pushed out of the globe")]
    public bool globeFix = true;
    [NonSerialized] public Mesh FixedHeadMesh; [NonSerialized] public int GlobeFixMoved;
    public const float GlobeR = 12f, CorneaR = 7.8f, CorneaQ = -0.25f, CorneaApex = 13.85f;
    // front surface z (Eye frame, mm; negative = toward the camera) of the globe/cornea at (x, y)
    public static bool FrontZ(float x, float y, out float z)
    {
        z = 0; float r2 = x * x + y * y; if (r2 >= GlobeR * GlobeR) return false;
        z = -Mathf.Sqrt(GlobeR * GlobeR - r2); float h = Mathf.Sqrt(r2), q1 = 1 + CorneaQ, disc = CorneaR * CorneaR - q1 * h * h;
        if (disc > 0 && h < 6f) { float zc = -CorneaApex + (CorneaR - Mathf.Sqrt(disc)) / q1; if (zc < z) z = zc; }
        return true;
    }
    public void SetHeadVisible(bool v)
    {
        var fx = head != null ? head.transform.Find("HeadGlobeFixed") : null;
        if (fx != null && globeFix) { head.enabled = false; fx.GetComponent<MeshRenderer>().enabled = v; } else if (head != null) head.enabled = v;
    }
    void GlobeFix()
    {
        if (head == null) return;
        var fx = head.transform.Find("HeadGlobeFixed");
        if (!globeFix || eye == null) { if (fx != null) DestroyImmediate(fx.gameObject); head.enabled = true; FixedHeadMesh = null; return; }
        if (FixedHeadMesh == null) FixedHeadMesh = new Mesh { name = "Head_globefix", indexFormat = IndexFormat.UInt32, hideFlags = HideFlags.DontSave };
        head.BakeMesh(FixedHeadMesh, false);
        var v = FixedHeadMesh.vertices; var ht = head.transform; int n = 0;
        for (int i = 0; i < v.Length; i++)
        {
            var p = eye.InverseTransformPoint(ht.TransformPoint(v[i]));
            if (p.z >= 0 || !FrontZ(p.x, p.y, out float zs) || p.z <= zs - 0.05f) continue;
            p.z = zs - 0.05f; v[i] = ht.InverseTransformPoint(eye.TransformPoint(p)); n++;
        }
        FixedHeadMesh.vertices = v; FixedHeadMesh.RecalculateBounds(); GlobeFixMoved = n;
        if (fx == null)
        {
            var go = new GameObject("HeadGlobeFixed") { hideFlags = HideFlags.DontSave }; go.transform.SetParent(ht, false);
            go.layer = head.gameObject.layer; go.AddComponent<MeshFilter>(); go.AddComponent<MeshRenderer>(); fx = go.transform;
        }
        fx.GetComponent<MeshFilter>().sharedMesh = FixedHeadMesh;
        var mr = fx.GetComponent<MeshRenderer>(); mr.sharedMaterials = head.sharedMaterials; mr.shadowCastingMode = head.shadowCastingMode;
        if (head.enabled) { head.enabled = false; mr.enabled = true; }
    }

    // HDRP's physical DOF assumes metres; the rig is in mm. Map the thin lens onto HDRP's manual ranges instead:
    // blur-circle diameter on the sensor c(z) = f^2/(N(s-f)) * |z-s|/z, in pixels of a 1080-row frame (3.6 mm sensor).
    void ThinLensToManualDof(DepthOfField dof)
    {
        float f = lensFocalMm, s = Mathf.Max(focusMm, f * 1.5f), N = Mathf.Max(0.5f, fNumber);
        float K = f * f / (N * (s - f)) * (1080f / 3.6f);           // px per unit |z-s|/z
        float zAt(float cpx, float sign) { float r = cpx / K; return sign < 0 ? s / (1 + r) : (r < 1 ? s / (1 - r) : s * 50); }
        float near1 = zAt(1f, -1), far1 = zAt(1f, +1);              // sharp (CoC < 1 px) between these
        float nearRef = s - 10f, farRef = s + 10f;                   // blur grows linearly to its value at +-10 mm
        float nearMax = 0.5f * K * (s - nearRef) / nearRef, farMax = 0.5f * K * (farRef - s) / farRef;
        dof.focusMode.Override(DepthOfFieldMode.Manual);
        dof.nearFocusStart.Override(nearRef); dof.nearFocusEnd.Override(near1);
        dof.farFocusStart.Override(far1); dof.farFocusEnd.Override(farRef);
        dof.nearMaxBlur = Mathf.Clamp(nearMax, 0, 64); dof.farMaxBlur = Mathf.Clamp(farMax, 0, 64);
        dofInfo = $"sharp {near1:F1}-{far1:F1} mm (DOF {far1 - near1:F2} mm); blur radius {nearMax:F0} px at -10 mm, {farMax:F0} px at +10 mm";
    }

    void UpdateLashes(Mesh headMesh, float[] w)
    {
        if (lashes == null || lashRest == null || lashNearest == null || lashRest.Length == 0) return;
        if (lashLive == null || lashes.sharedMesh != lashLive)
        {
            lashLive = Instantiate(lashes.sharedMesh); lashLive.name = "Lashes_live"; lashLive.hideFlags = HideFlags.DontSave;
            lashes.sharedMesh = lashLive;
        }
        int n = headMesh.vertexCount; var acc = new Vector3[n]; var dv = new Vector3[n];
        bool any = false;
        for (int i = 0; i < shapeNames.Length; i++)
        {
            if (Mathf.Abs(w[i]) < 1e-4f) continue;
            int bi = headMesh.GetBlendShapeIndex(shapeNames[i]); if (bi < 0) continue;
            headMesh.GetBlendShapeFrameVertices(bi, headMesh.GetBlendShapeFrameCount(bi) - 1, dv, null, null);
            float a = w[i] / 100f; for (int k = 0; k < n; k++) acc[k] += a * dv[k]; any = true;
        }
        var v = new Vector3[lashRest.Length];
        // lash mesh and head mesh share the head's local frame (both children of headRoot with identity transforms)
        for (int j = 0; j < v.Length; j++) v[j] = lashRest[j] + (any && lashNearest[j] >= 0 ? acc[lashNearest[j]] : Vector3.zero);
        lashLive.vertices = v; lashLive.RecalculateBounds();
    }
}
