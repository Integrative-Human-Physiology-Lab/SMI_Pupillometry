// SaveScene.cs -- hand-over scene for Valentin (Plan 1, Task 7).
// Menu IrisStudy/Build SMI rig scene, or headless:
//   Unity.exe -batchmode -projectPath unity_eye -executeMethod SaveScene.Build -quit -logFile <log>
// Builds the rig with the default RigParams (normal materials: the eye looks like an eye, pupil dark, lid opaque),
// saves every generated material / texture / mesh / volume profile under Assets/IrisModel/SceneAssets so the scene
// is self-contained, frames the Scene view on the eye (when a Scene view is open) and saves
// Assets/Scenes/SMI_Rig.unity. Units are millimetres: the eye is 24 mm across.
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

public static class SaveScene
{
    public const string ScenePath = "Assets/Scenes/SMI_Rig.unity";
    const string AssetDir = "Assets/IrisModel/SceneAssets";
    const int GogglesLayer = 8;

    [MenuItem("IrisStudy/Build SMI rig scene")]
    public static void Build()
    {
        var p = new RigParams();
        bool rt = HdrpUtil.RayTracingAvailable(out _);
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        int nUp = LidBuilder.nUp;
        LidBuilder.nUp = 40;                       // lighter lid mesh for the saved scene (renders keep 160)
        GameObject root;
        try { root = RigBuilder.Build(p, rt); } finally { LidBuilder.nUp = nUp; }
        var vol = HdrpUtil.MakeVolume(p, root.transform);
        var cam = root.transform.Find("VirtualCam").GetComponent<Camera>();
        HdrpUtil.SetCameraRayTracing(cam, rt);
        cam.tag = "MainCamera";
        // the virtual camera stands outside the goggles (it is the hot mirror's image of SideCam): goggles on their
        // own layer, which the virtual camera does not draw; the Scene view and SideCam show them
        foreach (var t in root.transform.Find("Goggles").GetComponentsInChildren<Transform>(true)) t.gameObject.layer = GogglesLayer;
        cam.cullingMask &= ~(1 << GogglesLayer);

        // viewing aid, not part of the rig model: the default rim LEDs (18 mm from the eye centre, pupil height) lie
        // behind the cornea apex plane and light the front of the eye only at grazing angles, so the iris would be
        // black. A frontal light (like IR room light through the visor) shows the eye; disable it to see the LEDs alone.
        HdrpUtil.PointLight("ViewLight_frontal (viewing aid)", new Vector3(0, -7, -19.5f), 120f, 0.5f, rt, root.transform);

        // the Eye is a prefab instance of the HDRP sample: unpack it so the scene stands on its own
        var eye = root.transform.Find("Eye").gameObject;
        if (PrefabUtility.IsPartOfPrefabInstance(eye))
            PrefabUtility.UnpackPrefabInstance(eye, PrefabUnpackMode.Completely, InteractionMode.AutomatedAction);

        if (Directory.Exists(AssetDir)) AssetDatabase.DeleteAsset(AssetDir);
        Directory.CreateDirectory(AssetDir);
        AssetDatabase.Refresh();
        Persist(root, vol);

        Directory.CreateDirectory("Assets/Scenes");
        var sv = SceneView.lastActiveSceneView;
        if (sv != null) { sv.pivot = Vector3.zero; sv.rotation = Quaternion.identity; sv.size = 20f; sv.Repaint(); }
        Selection.activeGameObject = eye;
        EditorSceneManager.SaveScene(scene, ScenePath);
        AssetDatabase.SaveAssets();
        Debug.Log("SaveScene: saved " + ScenePath);
    }

    // write every in-memory object the scene references as an asset
    static void Persist(GameObject root, Volume vol)
    {
        var done = new HashSet<Object>();
        int n = 0;
        foreach (var mf in root.GetComponentsInChildren<MeshFilter>(true))
            if (mf.sharedMesh != null && !AssetDatabase.Contains(mf.sharedMesh) && done.Add(mf.sharedMesh))
            {
                if (string.IsNullOrEmpty(mf.sharedMesh.name)) mf.sharedMesh.name = mf.name;
                AssetDatabase.CreateAsset(mf.sharedMesh, $"{AssetDir}/{Safe(mf.name)}_{n++}.asset");
            }
        foreach (var r in root.GetComponentsInChildren<Renderer>(true))
            foreach (var m in r.sharedMaterials)
            {
                if (m == null || AssetDatabase.Contains(m) || !done.Add(m)) continue;
                foreach (var prop in m.GetTexturePropertyNames())
                {
                    var t = m.GetTexture(prop);
                    if (t != null && !AssetDatabase.Contains(t) && done.Add(t))
                        AssetDatabase.CreateAsset(t, $"{AssetDir}/{Safe(r.name)}_{Safe(prop)}_{n++}.asset");
                }
                AssetDatabase.CreateAsset(m, $"{AssetDir}/{Safe(r.name)}_{n++}.mat");
            }
        var prof = vol.sharedProfile;
        if (prof != null && !AssetDatabase.Contains(prof))
        {
            AssetDatabase.CreateAsset(prof, $"{AssetDir}/IrisRigVolumeProfile.asset");
            foreach (var c in prof.components) AssetDatabase.AddObjectToAsset(c, prof);
        }
    }

    static string Safe(string s)
    {
        foreach (var c in Path.GetInvalidFileNameChars()) s = s.Replace(c, '_');
        return s.Replace(' ', '_');
    }
}
