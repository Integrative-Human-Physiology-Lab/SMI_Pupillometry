// HeadRigWindow.cs -- live controls for SMI_Head_Rig.unity (IrisStudy/Head rig/Live controls). Every change is
// applied at once to the scene (Scene and Game view update in real time, HDRP ray tracing). Path tracing is for
// final numbers only (RenderHarness / RenderServer).
using System.Linq;
using UnityEditor;
using UnityEngine;

public class HeadRigWindow : EditorWindow
{
    HeadRigState st; Vector2 scroll; int ledIndex;
    static double rebuildAt;
    const string MorphDir = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/models";
    static bool playing; static double playT0; static int selModel;
    static void PlayStep()
    {
        var m = UnityEngine.Object.FindFirstObjectByType<IrisMorph>(); if (m == null) { playing = false; EditorApplication.update -= PlayStep; return; }
        float ph = (float)((EditorApplication.timeSinceStartup - playT0) / 4.0);   // 4 s per dilate-constrict cycle
        m.pupilRadius = Mathf.Lerp(m.rpMin, m.rpMax, 0.5f - 0.5f * Mathf.Cos(2 * Mathf.PI * ph)); m.Rebuild(); SceneView.RepaintAll();
    }
    static void AddMorph(string model)
    {
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); if (st == null) return;
        var go = new GameObject("IrisMorph"); go.transform.SetParent(st.eye, false);
        var im = go.AddComponent<IrisMorph>(); im.modelPath = model.Replace('\\', '/'); im.irisRmm = st.irisR; im.pupilRadius = st.pupilR / 1.13f; im.refPupilRadius = im.pupilRadius;
        var ig = st.eye.GetComponentsInChildren<MeshRenderer>(true).FirstOrDefault(r => r.name == "IrisGeo");
        if (ig != null) { go.AddComponent<MeshRenderer>().sharedMaterial = ig.sharedMaterial; ig.enabled = false; }
        im.Rebuild(); Selection.activeGameObject = go;
    }
    // the plane slider rebuilds the section 0.4 s after the last change (a rebuild re-cuts the head mesh)
    static void Debounce() { if (EditorApplication.timeSinceStartup < rebuildAt) return; EditorApplication.update -= Debounce; SectionView.Build(); }

    [MenuItem("IrisStudy/Head rig/Live controls")]
    public static void Open() => GetWindow<HeadRigWindow>("SMI head rig");

    void OnGUI()
    {
        if (st == null) st = Object.FindFirstObjectByType<HeadRigState>();
        if (st == null)
        {
            EditorGUILayout.HelpBox("Open Assets/Scenes/SMI_Head_Rig.unity (or build it: IrisStudy/Head rig/Build SMI head rig scene).", MessageType.Info);
            if (GUILayout.Button("Open scene")) UnityEditor.SceneManagement.EditorSceneManager.OpenScene(HeadRigBuilder.ScenePath);
            return;
        }
        scroll = EditorGUILayout.BeginScrollView(scroll);
        Undo.RecordObject(st, "Head rig");
        EditorGUI.BeginChangeCheck();
        EditorGUILayout.LabelField("Lid (blendshape weights 0-100)", EditorStyles.boldLabel);
        st.blinkL = EditorGUILayout.Slider("upper lid down (eye_blink_2)", st.blinkL, 0, 100);
        st.upperLidUpL = EditorGUILayout.Slider("upper lid up (upr_lid_up_1)", st.upperLidUpL, 0, 100);
        st.lowerLidDownL = EditorGUILayout.Slider("lower lid down (lwr_lid_dn_1)", st.lowerLidDownL, 0, 100);
        st.lowerLidUpL = EditorGUILayout.Slider("lower lid up (lwr_lid_up_1)", st.lowerLidUpL, 0, 100);
        st.squintL = EditorGUILayout.Slider("squint (eye_squint_3)", st.squintL, 0, 100);
        EditorGUILayout.Space();
        EditorGUILayout.LabelField("Eye", EditorStyles.boldLabel);
        st.gazeX = EditorGUILayout.Slider("gaze x (deg, + = image right)", st.gazeX, -30, 30);
        st.gazeY = EditorGUILayout.Slider("gaze y (deg, + = up)", st.gazeY, -30, 30);
        st.pupilR = EditorGUILayout.Slider("pupil radius (mm)", st.pupilR, 1f, 4.5f);
        st.headOffset = EditorGUILayout.Vector3Field("head offset (mm)", st.headOffset);
        EditorGUILayout.Space();
        EditorGUILayout.LabelField("Camera (M12 board lens, thin lens)", EditorStyles.boldLabel);
        st.dofOn = EditorGUILayout.Toggle("depth of field", st.dofOn);
        st.fNumber = EditorGUILayout.Slider("f-number", st.fNumber, 1.4f, 16f);
        st.focusMm = EditorGUILayout.Slider("focus distance (mm)", st.focusMm, 40f, 100f);
        st.lensFocalMm = EditorGUILayout.Slider("lens focal length (mm)", st.lensFocalMm, 6f, 25f);
        if (!string.IsNullOrEmpty(st.dofInfo)) EditorGUILayout.HelpBox(st.dofInfo, MessageType.None);
        EditorGUILayout.Space();
        EditorGUILayout.LabelField("Reference overlay (VirtualCam / Game view)", EditorStyles.boldLabel);
        st.overlayOn = EditorGUILayout.Toggle("show BN f531", st.overlayOn);
        st.overlayAlpha = EditorGUILayout.Slider("opacity", st.overlayAlpha, 0, 1);
        bool changed = EditorGUI.EndChangeCheck();

        EditorGUILayout.Space();
        EditorGUILayout.LabelField("LEDs (mm, rig frame; aim = local rotation)", EditorStyles.boldLabel);
        if (st.ledRoot != null && st.ledRoot.childCount > 0)
        {
            var names = new string[st.ledRoot.childCount];
            for (int i = 0; i < names.Length; i++) names[i] = st.ledRoot.GetChild(i).name;
            ledIndex = Mathf.Clamp(EditorGUILayout.Popup("LED", ledIndex, names), 0, names.Length - 1);
            var t = st.ledRoot.GetChild(ledIndex); var L = t.GetComponent<Light>();
            Undo.RecordObject(t, "LED"); if (L) Undo.RecordObject(L, "LED");
            EditorGUI.BeginChangeCheck();
            t.localPosition = EditorGUILayout.Vector3Field("position", t.localPosition);
            t.localEulerAngles = EditorGUILayout.Vector3Field("aim (euler)", t.localEulerAngles);
            if (L)
            {
                L.intensity = EditorGUILayout.Slider("intensity (cd)", L.intensity, 0, 2000);
                L.shapeRadius = EditorGUILayout.Slider("emitter radius (mm)", L.shapeRadius, 0.1f, 3f);
                if (L.type == LightType.Spot) L.spotAngle = EditorGUILayout.Slider("beam full angle (deg)", L.spotAngle, 5, 179);
            }
            if (GUILayout.Button("Aim at the corneal apex")) t.rotation = Quaternion.LookRotation(st.eye.TransformPoint(new Vector3(0, 0, -13.8f)) - t.position);
            if (EditorGUI.EndChangeCheck()) SceneView.RepaintAll();
        }
        EditorGUILayout.Space();
        EditorGUILayout.LabelField("Section view (sagittal cut, IrisStudy/Section view)", EditorStyles.boldLabel);
        int si = SectionView.State == "ML" ? 1 : 0;
        int ns = EditorGUILayout.Popup("lid state", si, new[] { "BN f531", "ML f324" });
        float off = EditorGUILayout.Slider("plane x - pupil centre (mm, - = nasal)", SectionView.Offset, -6f, 6f);
        if (ns != si) { SectionView.State = ns == 1 ? "ML" : "BN"; if (ns == 1) SectionView.StateML(); else SectionView.StateBN(); }
        else if (Mathf.Abs(off - SectionView.Offset) > 1e-4f) { SectionView.Offset = off; if (SectionView.IsOn) { rebuildAt = EditorApplication.timeSinceStartup + 0.4; EditorApplication.update -= Debounce; EditorApplication.update += Debounce; } }
        EditorGUILayout.BeginHorizontal();
        if (GUILayout.Button(SectionView.IsOn ? "Rebuild" : "On")) SectionView.On();
        if (GUILayout.Button("Off")) SectionView.Off();
        if (GUILayout.Button("pupil centre")) SectionView.PlaneCentre();
        if (GUILayout.Button("nasal 2 mm")) SectionView.PlaneNasal2();
        if (GUILayout.Button("Frame section")) SectionView.Frame();
        EditorGUILayout.EndHorizontal();
        if (!string.IsNullOrEmpty(SectionView.Info)) EditorGUILayout.HelpBox(SectionView.Info, MessageType.None);
        EditorGUILayout.Space();
        EditorGUILayout.LabelField("Morphing iris (Meta OCT model)", EditorStyles.boldLabel);
        var models = System.IO.Directory.Exists(MorphDir) ? System.IO.Directory.GetFiles(MorphDir, "*.irm") : new string[0];
        var morph = st.eye != null ? st.eye.GetComponentInChildren<IrisMorph>() : null;
        if (models.Length > 0)
        {
            var names = models.Select(System.IO.Path.GetFileNameWithoutExtension).ToArray();
            if (morph != null) { int cur = System.Array.FindIndex(models, m => m.Replace('\\', '/') == morph.modelPath); if (cur >= 0) selModel = cur; }
            selModel = Mathf.Clamp(selModel, 0, models.Length - 1);
            int sel = selModel = EditorGUILayout.Popup("model (person / population)", selModel, names);
            if (morph == null) { if (GUILayout.Button("Add morphing iris to the rig")) AddMorph(models[sel]); }
            else
            {
                if (morph.modelPath != models[sel].Replace('\\', '/')) { morph.modelPath = models[sel].Replace('\\', '/'); morph.Rebuild(); }
                EditorGUI.BeginChangeCheck();
                morph.pupilRadius = EditorGUILayout.Slider("pupil radius (mm)", morph.pupilRadius, morph.rpMin, morph.rpMax);
                for (int k = 0; k < morph.K; k++) morph.modeWeights[k] = EditorGUILayout.Slider($"shape mode {k + 1} (SD)", morph.modeWeights[k], -3f, 3f);
                if (EditorGUI.EndChangeCheck()) { morph.Rebuild(); SceneView.RepaintAll(); }
                EditorGUILayout.BeginHorizontal();
                if (GUILayout.Button(playing ? "Stop" : "Play (dilate <-> constrict)")) { playing = !playing; EditorApplication.update -= PlayStep; if (playing) { playT0 = EditorApplication.timeSinceStartup; EditorApplication.update += PlayStep; } }
                if (GUILayout.Button("Remove")) { UnityEngine.Object.DestroyImmediate(morph.gameObject); var ig = st.eye.GetComponentsInChildren<MeshRenderer>(true).FirstOrDefault(r => r.name == "IrisGeo"); if (ig != null) ig.enabled = true; }
                EditorGUILayout.EndHorizontal();
            }
        }
        else EditorGUILayout.HelpBox("No .irm models in " + MorphDir, MessageType.Info);
        EditorGUILayout.EndScrollView();
        if (changed) { st.Apply(); EditorUtility.SetDirty(st); SceneView.RepaintAll(); UnityEditorInternal.InternalEditorUtility.RepaintAllViews(); }
    }
}
