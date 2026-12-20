// HeadScene.cs -- access to the full setup (Assets/Scenes/SMI_Head_Rig.unity: our eye in Gawain's left orbit with the
// SMI goggles) for the Plan 2 jobs. HeadRigBuilder / HeadRigState live in the predefined assemblies, which an asmdef
// cannot reference, so the state is driven by name + reflection (fields blinkL, upperLidUpL, gazeX, gazeY, pupilR,
// headOffset; method Apply()).
using System.Collections.Generic;
using System.Reflection;
using UnityEditor.SceneManagement;
using UnityEngine;

public class HeadScene
{
    public const string ScenePath = "Assets/Scenes/SMI_Head_Rig.unity";
    public GameObject root;
    public Component state;
    public Transform eye, headRoot, leds;
    public SkinnedMeshRenderer head;
    public Camera cam;

    public static HeadScene Open()
    {
        var sc = EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);
        var h = new HeadScene();
        foreach (var go in sc.GetRootGameObjects()) if (go.name == "SMI_Head_Rig") h.root = go;
        if (h.root == null) throw new System.Exception("SMI_Head_Rig root not found in " + ScenePath);
        h.state = h.root.GetComponent("HeadRigState");
        if (h.state == null) throw new System.Exception("HeadRigState missing (rebuild the head rig scene)");
        h.eye = h.root.transform.Find("Eye");
        h.leds = h.root.transform.Find("LEDs");
        h.headRoot = h.root.transform.Find("GawainHead (cropped, left orbit)");
        h.head = h.headRoot != null ? h.headRoot.GetComponentInChildren<SkinnedMeshRenderer>() : null;
        h.cam = h.root.transform.Find("VirtualCam").GetComponent<Camera>();
        if (h.head == null) throw new System.Exception("Gawain head missing (ThirdParty assets not imported?)");
        return h;
    }

    public void Set(string field, object v)
    {
        var f = state.GetType().GetField(field, BindingFlags.Public | BindingFlags.Instance);
        if (f == null) throw new System.Exception("HeadRigState has no field " + field);
        f.SetValue(state, v);
    }

    public T Get<T>(string field) => (T)state.GetType().GetField(field, BindingFlags.Public | BindingFlags.Instance).GetValue(state);

    public void Apply() => state.GetType().GetMethod("Apply").Invoke(state, null);

    // lid control: s < 0 opens (upr_lid_up_1 = -s), s > 0 closes (eye_blink_2 = s); 0..100 each
    public void SetLid(float s)
    {
        Set("blinkL", Mathf.Clamp(s, 0f, 100f));
        Set("upperLidUpL", Mathf.Clamp(-s, 0f, 100f));
        Apply();
    }

    // every head renderer (skin, lashes, brow, tearline, caruncle)
    public Renderer[] HeadRenderers => headRoot.GetComponentsInChildren<Renderer>(true);

    // occluder colliders for glint / lid ray tests: the head baked at its current blendshapes + the other head meshes.
    // Rebuild after changing the lid.
    readonly List<GameObject> tmp = new List<GameObject>();
    public List<Collider> Occluders()
    {
        foreach (var g in tmp) if (g != null) Object.DestroyImmediate(g);
        tmp.Clear();
        var cols = new List<Collider>();
        foreach (var r in HeadRenderers)
        {
            Mesh m;
            if (r is SkinnedMeshRenderer s) { m = new Mesh(); s.BakeMesh(m, true); }
            else { var mf = r.GetComponent<MeshFilter>(); if (mf == null || mf.sharedMesh == null) continue; m = mf.sharedMesh; }
            var go = new GameObject("occ_" + r.name); go.hideFlags = HideFlags.DontSave;
            go.transform.SetPositionAndRotation(r.transform.position, r.transform.rotation);
            go.transform.localScale = r is SkinnedMeshRenderer ? Vector3.one : r.transform.lossyScale;   // BakeMesh(useScale) bakes the scale in
            var mc = go.AddComponent<MeshCollider>(); mc.sharedMesh = m;
            cols.Add(mc); tmp.Add(go);
        }
        Physics.SyncTransforms();
        return cols;
    }
}
