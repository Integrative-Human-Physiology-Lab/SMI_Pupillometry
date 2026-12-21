// RoomBuilder.cs -- IrisStudy/Room: a parametric room the SMI head rig sits in (Valentin: subject in a chair facing the
// door with the Brock string, dim room, goggle cover off). Units mm, rig frame: eye centre at the origin, -z = straight
// ahead (toward the door), +x = the subject's LEFT, +y up. Measured (BN protocol sheet V5): Brock string on the door
// wall, chair 1.5 m from it, 10 lux on the forehead in the chair; lamp: an ordinary desk/floor lamp with a fabric
// shade in the corner LEFT of the door (Valentin). Everything else is a placeholder parameter.
// The lamp's NIR is set from the irradiance it gives at the eye relative to one goggle LED (eyeIrradianceRatio; see
// lid_spots_solution / the 10-lux bound: incandescent ~1-4 % of one LED in the 850-1050 nm band before the hot mirror,
// an LED bulb ~1 % of that). Menu: Build room (or rebuild), Remove room, Select room parameters.
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

public static class RoomBuilder
{
    const string RootName = "Room";
    public const string PrefabPath = "Assets/IrisModel/Room/Room.prefab";

    [MenuItem("IrisStudy/Room/Build room around the rig")] static void BuildMenu() => Build(true);
    public static void Build(bool savePrefab)
    {
        var st = Object.FindFirstObjectByType<HeadRigState>(); if (st == null) { Debug.LogError("Room: open SMI_Head_Rig first"); return; }
        var p = Object.FindFirstObjectByType<RoomParams>();
        string keep = p != null ? EditorJsonUtility.ToJson(p) : null;   // keep edited parameters across rebuilds
        Remove();
        var root = new GameObject(RootName); root.transform.SetParent(st.eye.parent != null ? st.eye.parent : st.transform, false);
        root.transform.position = st.eye.position; root.transform.rotation = st.transform.rotation;   // room frame = rig frame at the eye centre
        p = root.AddComponent<RoomParams>(); if (keep != null) EditorJsonUtility.FromJsonOverwrite(keep, p);
        Make(root.transform, p, st);
        if (savePrefab) { System.IO.Directory.CreateDirectory("Assets/IrisModel/Room"); PrefabUtility.SaveAsPrefabAsset(root, PrefabPath); }
        Selection.activeGameObject = root; SceneView.RepaintAll();
        Debug.Log($"Room: door wall at {p.doorDistance} mm, lamp at {p.lampPosition} ({p.bulb}), eye irradiance ratio {p.EyeRatio():G3} of one goggle LED");
    }
    [MenuItem("IrisStudy/Room/Remove room")] public static void Remove() { foreach (var r in Object.FindObjectsByType<RoomParams>(FindObjectsInactive.Include, FindObjectsSortMode.None)) Object.DestroyImmediate(r.gameObject); }
    [MenuItem("IrisStudy/Room/Select room parameters")] static void Sel() { var r = Object.FindFirstObjectByType<RoomParams>(); if (r != null) Selection.activeGameObject = r.gameObject; }

    static GameObject Box(string n, Transform parent, Vector3 centre, Vector3 size, Material m)
    {
        var g = GameObject.CreatePrimitive(PrimitiveType.Cube); g.name = n; g.transform.SetParent(parent, false);
        g.transform.localPosition = centre; g.transform.localScale = size; g.GetComponent<MeshRenderer>().sharedMaterial = m; Object.DestroyImmediate(g.GetComponent<Collider>()); return g;
    }
    static void Make(Transform root, RoomParams p, HeadRigState st)
    {
        float W = p.roomWidth, H = p.roomHeight, D = p.doorDistance, B = p.backDistance, floorY = -p.eyeHeight, t = 20f;
        var wall = HdrpUtil.Lit(Gray(p.wallAlbedo), 0.05f); var floor = HdrpUtil.Lit(Gray(p.floorAlbedo), 0.05f); var wood = HdrpUtil.Lit(Gray(p.doorAlbedo), 0.2f);
        var walls = new GameObject("Walls").transform; walls.SetParent(root, false);
        Box("Floor", walls, new Vector3(0, floorY - t / 2, (B - D) / 2), new Vector3(W, t, D + B), floor);
        Box("Ceiling", walls, new Vector3(0, floorY + H + t / 2, (B - D) / 2), new Vector3(W, t, D + B), wall);
        Box("DoorWall", walls, new Vector3(0, floorY + H / 2, -D - t / 2), new Vector3(W, H, t), wall);
        Box("BackWall", walls, new Vector3(0, floorY + H / 2, B + t / 2), new Vector3(W, H, t), wall);
        Box("LeftWall (subject's left)", walls, new Vector3(W / 2 + t / 2, floorY + H / 2, (B - D) / 2), new Vector3(t, H, D + B), wall);
        Box("RightWall", walls, new Vector3(-W / 2 - t / 2, floorY + H / 2, (B - D) / 2), new Vector3(t, H, D + B), wall);
        Box("Door", walls, new Vector3(p.doorOffsetX, floorY + p.doorHeight / 2, -D + 15), new Vector3(p.doorWidth, p.doorHeight, 30), wood);
        // Brock string: from the nose (just in front of the eyes, centred between them) to the door
        var nose = new Vector3(p.noseOffsetX, p.noseOffsetY, -p.noseForward); var end = new Vector3(p.doorOffsetX, 0, -D + 30);
        var s = GameObject.CreatePrimitive(PrimitiveType.Cylinder); s.name = "BrockString"; s.transform.SetParent(root, false); Object.DestroyImmediate(s.GetComponent<Collider>());
        s.transform.localPosition = (nose + end) / 2; s.transform.localRotation = Quaternion.FromToRotation(Vector3.up, (end - nose).normalized);
        s.transform.localScale = new Vector3(p.stringDiameter, (end - nose).magnitude / 2, p.stringDiameter); s.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Lit(Gray(0.8f), 0.1f);
        for (int i = 0; i < 3; i++)   // Brock beads at 1/4, 1/2, 3/4
        {
            var b = GameObject.CreatePrimitive(PrimitiveType.Sphere); b.name = $"Bead{i + 1}"; b.transform.SetParent(root, false); Object.DestroyImmediate(b.GetComponent<Collider>());
            b.transform.localPosition = Vector3.Lerp(nose, end, (i + 1) / 4f); b.transform.localScale = Vector3.one * 12; b.GetComponent<MeshRenderer>().sharedMaterial = HdrpUtil.Lit(Gray(0.5f), 0.3f);
        }
        // chair (seat, back) under / behind the subject
        var chair = new GameObject("Chair").transform; chair.SetParent(root, false); var cm = HdrpUtil.Lit(Gray(0.15f), 0.2f);
        Box("Seat", chair, new Vector3(0, floorY + 450, 150), new Vector3(450, 40, 450), cm);
        Box("Back", chair, new Vector3(0, floorY + 750, 380), new Vector3(450, 600, 40), cm);
        for (int i = 0; i < 4; i++) Box($"Leg{i}", chair, new Vector3((i % 2 == 0 ? -1 : 1) * 200, floorY + 215, 150 + (i < 2 ? -200 : 200)), new Vector3(30, 430, 30), cm);
        // experimenters' desk with laptops BEHIND the subject (screens give ~no 950 nm and cannot reach the eye through
        // the goggle's open front; geometry only, for completeness)
        if (p.experimenters)
        {
            var desk = new GameObject("ExperimentersDesk").transform; desk.SetParent(root, false); var dm = HdrpUtil.Lit(Gray(0.35f), 0.2f);
            Box("Desk", desk, new Vector3(0, floorY + 735, p.deskDistance), new Vector3(p.deskWidth, 30, 700), dm);
            for (int i = 0; i < p.laptops; i++)
            {
                float x = (i - (p.laptops - 1) / 2f) * 500f;
                Box($"Laptop{i + 1}_base", desk, new Vector3(x, floorY + 760, p.deskDistance - 50), new Vector3(330, 20, 230), cm);
                var scr = Box($"Laptop{i + 1}_screen (no NIR)", desk, new Vector3(x, floorY + 880, p.deskDistance + 60), new Vector3(330, 220, 8), HdrpUtil.Unlit(Gray(0.02f)));
                scr.transform.localRotation = Quaternion.Euler(-15, 0, 0);
            }
            var exp = new GameObject("Experimenters (placeholders)").transform; exp.SetParent(root, false);
            for (int i = 0; i < 2; i++) Box($"Person{i + 1}", exp, new Vector3((i - 0.5f) * 600f, floorY + 650, p.deskDistance + 650), new Vector3(400, 1300, 300), HdrpUtil.Lit(Gray(0.25f), 0.1f));
        }
        // lamp: fabric shade (open cylinder, translucent, glowing), stand, bulb light inside
        var lamp = new GameObject("Lamp").transform; lamp.SetParent(root, false); lamp.localPosition = p.lampPosition;
        var shade = GameObject.CreatePrimitive(PrimitiveType.Cylinder); shade.name = "Shade (fabric)"; shade.transform.SetParent(lamp, false); Object.DestroyImmediate(shade.GetComponent<Collider>());
        shade.transform.localScale = new Vector3(p.shadeDiameter, p.shadeHeight / 2, p.shadeDiameter);
        var sm = HdrpUtil.Lit(Gray(0.7f), 0.1f, 0f, true); sm.EnableKeyword("_EMISSIVE_COLOR_MAP"); sm.SetColor("_EmissiveColor", Color.white * p.ShadeEmission());
        HDMaterial.ValidateMaterial(sm); shade.GetComponent<MeshRenderer>().sharedMaterial = sm;
        Box("Stand", lamp, new Vector3(0, -(p.lampPosition.y - floorY) / 2, 0), new Vector3(25, p.lampPosition.y - floorY, 25), cm);
        var lg = new GameObject("Bulb (NIR placeholder)"); lg.transform.SetParent(lamp, false);
        var L = lg.AddComponent<Light>(); L.type = LightType.Point; lg.AddComponent<HDAdditionalLightData>();
        L.intensity = p.LampIntensity(st); L.range = 20000; L.shadows = LightShadows.Soft; L.shapeRadius = p.shadeDiameter / 2;
        L.enabled = p.lampOn;
    }
    static Color Gray(float v) => new Color(v, v, v, 1);
}

// job "room_check": rig set up for BN f531, room built, an overview snapshot from behind/above the subject
public class RoomCheckJob : IIrisJob
{
    public string Kind => "room_check";
    public System.Collections.IEnumerator Run(JobContext ctx)
    {
        var mj = SectionView.MatchIn("BN"); mj.variants = ""; mj.depth = false;
        var r = new JobRunner(new ShadowMatchJob().Run(new JobContext { Id = ctx.Id, InputJson = JsonUtility.ToJson(mj), JobsDir = ctx.JobsDir }));
        while (!r.Done) { r.Step(0.05); yield return null; }
        RoomBuilder.Build(true);
        var st = Object.FindFirstObjectByType<HeadRigState>(); var room = Object.FindFirstObjectByType<RoomParams>();
        var go = new GameObject("RoomSnap"); var cam = go.AddComponent<Camera>(); var hd = go.AddComponent<HDAdditionalCameraData>();
        cam.transform.position = room.transform.TransformPoint(new Vector3(-1100, 700, 1700)); cam.transform.LookAt(room.transform.TransformPoint(new Vector3(500, -350, -1500)), room.transform.up);
        cam.fieldOfView = 60; cam.nearClipPlane = 10; cam.farClipPlane = 20000;
        hd.clearColorMode = HDAdditionalCameraData.ClearColorMode.Color; hd.backgroundColorHDR = Color.black;
        // daylight-ish fill so the geometry is visible in the check (not part of the room)
        // DISPLAY-ONLY: glowing shade, all goggle parts shown (the rig hides the plate/housing for the eye renders)
        foreach (var mr in room.GetComponentsInChildren<MeshRenderer>()) if (mr.name.StartsWith("Shade"))
            { var m = new Material(mr.sharedMaterial); m.SetColor("_EmissiveColor", new Color(1f, 0.85f, 0.6f) * 4000f); HDMaterial.ValidateMaterial(m); mr.sharedMaterial = m; }
        var gogP = st.transform.Find("Goggles"); if (gogP != null) foreach (var gr in gogP.GetComponentsInChildren<Renderer>(true)) gr.enabled = true;
        // DISPLAY-ONLY fill so Valentin can see the room layout: a bright point light under the ceiling (removed after)
        var fill = new GameObject("CheckFill"); fill.transform.SetParent(room.transform, false); fill.transform.localPosition = new Vector3(0, -room.eyeHeight + room.roomHeight - 300, (room.backDistance - room.doorDistance) / 2);
        var fl = fill.AddComponent<Light>(); fill.AddComponent<HDAdditionalLightData>(); fl.type = LightType.Point; fl.range = 50000; fl.intensity = room.LampIntensity(st) * 40f; fl.shadows = LightShadows.Soft;
        var rt = new RenderTexture(1400, 900, 24, RenderTextureFormat.ARGBHalf); cam.targetTexture = rt;
        for (int i = 0; i < 4; i++) { cam.Render(); yield return null; }
        RenderTexture.active = rt; var ft = new Texture2D(1400, 900, TextureFormat.RGBAHalf, false); ft.ReadPixels(new Rect(0, 0, 1400, 900), 0, 0); ft.Apply(); RenderTexture.active = null;
        // DISPLAY exposure only (not the physics): scale so the 99th-percentile luminance maps to 0.9, then gamma 2.2
        var px = ft.GetPixels(); var lum = px.Select(c => c.grayscale).OrderBy(v => v).ToArray(); float k = 0.9f / Mathf.Max(1e-9f, lum[(int)(lum.Length * 0.99)]);
        var tex = new Texture2D(1400, 900, TextureFormat.RGB24, false);
        tex.SetPixels(px.Select(c => new Color(Mathf.Pow(Mathf.Clamp01(c.r * k), 1 / 2.2f), Mathf.Pow(Mathf.Clamp01(c.g * k), 1 / 2.2f), Mathf.Pow(Mathf.Clamp01(c.b * k), 1 / 2.2f))).ToArray()); tex.Apply();
        string f = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/room/room_check.png"; System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(f)); System.IO.File.WriteAllBytes(f, tex.EncodeToPNG());
        cam.targetTexture = null; rt.Release(); Object.DestroyImmediate(go); Object.DestroyImmediate(fill);
        ctx.Result("{\"file\":\"" + f + "\",\"lampIntensity\":" + room.LampIntensity(st).ToString(System.Globalization.CultureInfo.InvariantCulture) + "}");
    }
}
