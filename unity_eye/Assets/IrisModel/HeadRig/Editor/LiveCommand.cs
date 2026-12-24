// LiveCommand.cs -- a command channel ("backdoor") into the OPEN Unity Editor, like the Python inspector's _live/cmd.json.
// Polls <project>/../_live/cmd.json (UNITY_VIEW2/_live for Valentin's copy) ~4x/s from EditorApplication.update, runs each new
// command once (by "id"), writes _live/result.json (ok/error + message) and _live/state.json (scene, selection, Scene-view and
// VirtualCam pose, key settings). Editor-only, inactive in batch mode (render server). Never saves unless cmd = save_scene.
//
// cmd.json:  {"id": "42", "cmd": "set_exposure", "args": ["-5"]}
//    or a batch: {"id": "43", "list": [{"cmd": "select", "args": ["SMI_Head_Rig/GlobalVolume"]}, {"cmd": "frame", "args": []}]}
// Commands (args are strings):
//   ping | state | list [hierarchy path]
//   set_path_tracing on|off               set_exposure <EV100>            (all volumes; display only)
//   select <path|name>                    frame [path|name]               set_scene_view front|side|top|camera [size mm]
//   set_led <LED_nasal|LED_temporal> intensity <cd> | aim_apex
//   anatomical_eye on|off                 iris_pupil_radius <mm>          iris_model <population_mean|person_...>
//   play_morph on|off [period s]          section_view on|off [plane mm, - = nasal]
//   renderers_at [len mm = 25] [radius mm = 1.5]   (enabled renderers meeting the eye axis behind the corneal apex)
//   simulate_reload (runs the AnatomicalPreviewKeeper path)   show_iris_only on|off (hide all but the eye)   preview_look (display-only iris/cornea materials, anatomical sclera)   section_rays on|off
//   overlay_bn on|off [opacity]           screenshot scene|game [width height]  -> _live/scene.png | game.png
//   set_component_field <object> <Component> <field> <value>   (SerializedProperty: float/int/bool/string/enum/Vector3 "x,y,z"/Color "r,g,b,a")
//   open_scene <Assets/...unity> [discard]    save_scene
//   LASH LIGHT DEMO (LashLightDemo.cs; menu IrisStudy/Lash light demo):
//   lash_light_demo [frame = 531 | 95] [light fraction of the nasal LED = 0.05]  builds the frame's lash-job state into the open scene
//   lash_light_demo off                     removes it and restores camera, LEDs, lid pose, shadow settings
//   lash_light on|off    lash_light_intensity <fraction of the nasal LED>    lashes on|off    fill_lashes on|off (placeholders)    lash_tint on|off    led on|off    margin_strip on|off
//   refract_iris on|off  (raster virtual image of the iris through the cornea, VirtualCam-exact)
//   pt_cornea on|off     (refracting cornea in the path tracer; verified vs the ray trace 2026-12-23, UNITY_HELP/pt_cornea_fix.md)
//   pt_shot [spp = 64] [w h]  path-traced VirtualCam shot accumulated like the lash job (recording API) -> _live/pt_shot.png
//   TWO EYES (TwoEyesDemo.cs): two_eyes on|off|info|shot|crossshadow on|off (both eyes + both goggle units; shot = right VirtualCam -> game_right.png)
//   RIG REFIT DEMO (RigRefitDemo.cs; menu IrisStudy/Rig refit demo): rig_refit on|off|info (BN f531: refit LEDs, camera, eye pose, plate;
//   off restores the previous state)   mirror_leds on|off (the refit demo's mirror-image LEDs while it is on, else MirrorGlintDemo's)
//   cornea bn|scan|info  (BnCornea.cs; menu IrisStudy/Cornea): BN's own fitted anterior cornea vs the imported scan (080187a6d4be)
//   look_fix probe|info|glaze a|pupil rad|limbus on|off [c h inner]|glints face|sphere|reflections on|off [names]|all on|off (LookFixes.cs, UNITY_HELP/look_fixes.md)
using System;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.HighDefinition;

[InitializeOnLoad]
public static class LiveCommand
{
    [Serializable] class Cmd { public string id = ""; public string cmd = ""; public string[] args = new string[0]; public Cmd[] list; }
    public static readonly string Dir = Path.GetFullPath(Path.Combine(Application.dataPath, "../../_live"));
    static string CmdPath => Path.Combine(Dir, "cmd.json");
    static double next, nextState; static DateTime lastWrite; static string lastId = null;
    const string MorphDir = "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/iris_morph/models";

    static LiveCommand()
    {
        if (Application.isBatchMode) return;
        try { Directory.CreateDirectory(Dir); } catch { return; }
        lastId = SessionState.GetString("LiveCommand.lastId", null);
        // a fresh Editor start has no SessionState: never REPLAY the last cmd.json if result.json already answered it (2026-12-24: the
        // replayed 'cornea bn' rebuilt ray-traced geometry during the first repaints and the Editor crashed in D3D12, Crash_092505371)
        if (string.IsNullOrEmpty(lastId))
            try { var rp = Path.Combine(Dir, "result.json"); if (File.Exists(rp)) { var m = System.Text.RegularExpressions.Regex.Match(File.ReadAllText(rp), "\"id\"\\s*:\\s*\"([^\"]*)\""); if (m.Success) lastId = m.Groups[1].Value; } } catch { }
        EditorApplication.update += Tick;
    }

    static void Tick()
    {
        double now = EditorApplication.timeSinceStartup; if (now < next) return; next = now + 0.25;
        try
        {
            if (File.Exists(CmdPath))
            {
                var wt = File.GetLastWriteTimeUtc(CmdPath);
                if (wt != lastWrite)
                {
                    lastWrite = wt; string txt;
                    try { txt = File.ReadAllText(CmdPath); } catch (IOException) { lastWrite = default; return; }   // still being written: retry
                    var c = JsonUtility.FromJson<Cmd>(txt);
                    if (c != null && !string.IsNullOrEmpty(c.id) && c.id != lastId)
                    {
                        lastId = c.id; SessionState.SetString("LiveCommand.lastId", lastId);
                        var msgs = new StringBuilder(); bool ok = true;
                        foreach (var one in (c.list != null && c.list.Length > 0 ? c.list : new[] { c }))
                        {
                            try { msgs.Append(one.cmd).Append(": ").Append(Run(one.cmd, one.args ?? new string[0])).Append("\n"); }
                            catch (Exception e) { ok = false; msgs.Append(one.cmd).Append(": ERROR ").Append(e.Message).Append("\n"); }
                        }
                        WriteJson("result.json", $"{{\"id\":{Q(c.id)},\"ok\":{(ok ? "true" : "false")},\"message\":{Q(msgs.ToString().TrimEnd())},\"time\":{Q(DateTime.Now.ToString("s"))}}}");
                        WriteState(); nextState = now + 2;
                    }
                }
            }
            if (now > nextState) { nextState = now + 2; WriteState(); }
        }
        catch (Exception e) { Debug.LogWarning("LiveCommand: " + e.Message); }
    }

    static string Run(string cmd, string[] a)
    {
        string A(int i, string d = "") => i < a.Length ? a[i] : d;
        bool On(int i) => A(i).ToLowerInvariant() is "on" or "1" or "true" or "yes";
        float F(int i, float d) => float.TryParse(A(i), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var v) ? v : d;
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>();
        switch (cmd)
        {
            case "ping": return "pong";
            case "state": WriteState(); return "state.json written";
            case "list":
            {
                var roots = string.IsNullOrEmpty(A(0)) ? EditorSceneManager.GetActiveScene().GetRootGameObjects().Select(g => g.transform) : Find(A(0)).transform.Cast<Transform>();
                return string.Join(", ", roots.Select(t => t.name + (t.gameObject.activeInHierarchy ? "" : " (inactive)")));
            }
            case "set_path_tracing":
            {
                int n = 0; bool on = On(0);
                foreach (var vol in UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsSortMode.None))
                {
                    if (vol.profile == null) continue;
                    if (vol.profile.TryGet<PathTracing>(out var pt)) { pt.active = on; pt.enable.Override(on); n++; }
                    else if (on && vol.isGlobal) { pt = vol.profile.Add<PathTracing>(true); pt.enable.Override(true); n++; }
                }
                SceneView.RepaintAll(); return $"path tracing {(on ? "ON" : "OFF")} on {n} volume(s)";
            }
            case "set_exposure":
            {
                float ev = F(0, -3); int n = 0;
                foreach (var vol in UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsSortMode.None))
                    if (vol.profile != null && vol.profile.TryGet<Exposure>(out var ex)) { ex.mode.Override(ExposureMode.Fixed); ex.fixedExposure.Override(ev); n++; }
                SceneView.RepaintAll(); return $"fixed exposure EV {ev} on {n} volume(s)";
            }
            case "select": { var g = Find(A(0)); Selection.activeGameObject = g; EditorGUIUtility.PingObject(g); return "selected " + PathOf(g.transform); }
            case "frame":
            {
                if (a.Length > 0) Selection.activeGameObject = Find(A(0));
                var sv = SceneView.lastActiveSceneView ?? throw new Exception("no Scene view open");
                sv.FrameSelected(); return "framed " + (Selection.activeGameObject != null ? Selection.activeGameObject.name : "-");
            }
            case "set_scene_view":
            {
                var sv = SceneView.lastActiveSceneView ?? throw new Exception("no Scene view open");
                if (st == null || st.eye == null) throw new Exception("no HeadRigState / eye in the scene");
                var e = st.eye; float size = F(1, 30f);
                switch (A(0))
                {
                    case "front": sv.LookAt(e.position, Quaternion.LookRotation(e.forward, e.up), size); break;   // from the camera side (eye -z), looking +z
                    case "side": sv.LookAt(e.position, Quaternion.LookRotation(-e.right, e.up), size); break;
                    case "top": sv.LookAt(e.position, Quaternion.LookRotation(-e.up, e.forward), size); break;
                    case "camera": if (st.virtualCam == null) throw new Exception("no VirtualCam"); sv.AlignViewToObject(st.virtualCam.transform); break;
                    default: throw new Exception("front|side|top|camera");
                }
                sv.Repaint(); return "scene view " + A(0);
            }
            case "set_led":
            {
                var L = UnityEngine.Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None).FirstOrDefault(l => l.name == A(0)) ?? throw new Exception("no light " + A(0));
                Undo.RecordObject(L, "LiveCommand set_led"); Undo.RecordObject(L.transform, "LiveCommand set_led");
                if (A(1) == "intensity") { L.lightUnit = LightUnit.Candela; L.intensity = F(2, L.intensity); }
                else if (A(1) == "aim_apex") { if (st == null) throw new Exception("no HeadRigState"); L.transform.rotation = Quaternion.LookRotation(st.eye.TransformPoint(new Vector3(0, 0, -13.85f)) - L.transform.position); }
                else throw new Exception("intensity <cd> | aim_apex");
                SceneView.RepaintAll(); return $"{L.name}: {L.intensity:F0} cd, aim {L.transform.forward}";
            }
            case "renderers_at":
            {   // every ENABLED renderer whose world bounds meet the eye axis from the corneal apex back [arg0 = 25] mm
                // (within [arg1 = 1.5] mm of the axis): name, path, type, layer, material(s), bounds in the eye frame
                if (st == null || st.eye == null) throw new Exception("no HeadRigState / eye");
                float len = F(0, 25f), rad = F(1, 1.5f); var sb = new StringBuilder();
                foreach (var rd in UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsSortMode.None))
                {
                    if (!rd.enabled || !rd.gameObject.activeInHierarchy) continue; var b = rd.bounds; float best = float.MaxValue, at = 0;
                    for (float d = 0; d <= len; d += 0.25f) { var pw = st.eye.TransformPoint(new Vector3(0, 0, -13.85f + d)); float sd = Mathf.Sqrt(b.SqrDistance(pw)) / Mathf.Max(1e-6f, st.eye.lossyScale.x); if (sd < best) { best = sd; at = d; } }
                    if (best > rad) continue;
                    var c = st.eye.InverseTransformPoint(b.center); var e = st.eye.InverseTransformVector(b.extents);
                    sb.Append($"{PathOf(rd.transform)} [{rd.GetType().Name}, layer {rd.gameObject.layer}, mats {string.Join("/", rd.sharedMaterials.Select(m => m != null ? m.name + "(" + (m.shader != null ? m.shader.name : "?") + ")" : "null"))}] eye-frame centre ({c.x:F2},{c.y:F2},{c.z:F2}) half ({Mathf.Abs(e.x):F2},{Mathf.Abs(e.y):F2},{Mathf.Abs(e.z):F2}), meets the axis at {at:F2} mm behind the apex\n");
                }
                return sb.Length > 0 ? sb.ToString().TrimEnd() : "nothing on the axis";
            }
            case "show_iris_only":
            {   // hide everything except the eye itself (cornea, iris, sclera, pupil); "off" restores what this command hid
                if (On(0))
                {
                    if (st == null || st.eye == null) throw new Exception("no HeadRigState / eye");
                    foreach (var rd in UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsSortMode.None)) if (rd.enabled && !rd.transform.IsChildOf(st.eye)) { rd.enabled = false; hiddenByIrisOnly.Add(rd); }
                    SceneView.RepaintAll(); return $"iris-only view: {hiddenByIrisOnly.Count} renderers hidden (show_iris_only off restores)";
                }
                int n = 0; foreach (var rd in hiddenByIrisOnly) if (rd != null) { rd.enabled = true; n++; }
                hiddenByIrisOnly.Clear(); SceneView.RepaintAll(); return $"{n} renderers shown again";
            }
            case "simulate_reload": { AnatomicalPreviewKeeper.Schedule(); return "keeper scheduled (runs after 3 Editor ticks, as after a domain reload / scene open)"; }
            case "preview_look": { AnatomicalEye.PreviewLook(st); return "display-only iris/cornea materials + anatomical sclera shell applied"; }
            case "section_rays": { if (SectionView.ShowRays != On(0)) SectionView.ToggleRays(); return "section rays " + (SectionView.ShowRays ? "ON" : "OFF"); }
            case "anatomical_eye": { bool on = On(0); AnatomicalEye.On = on; AnatomicalEye.Apply(st, on); return "anatomical eye " + (on ? "ON" : "OFF"); }
            case "iris_pupil_radius": { var im = Morph(st); im.pupilRadius = Mathf.Clamp(F(0, im.pupilRadius), 0.5f, 5.5f); im.Rebuild(); SceneView.RepaintAll(); return $"pupil r {im.pupilRadius:F2} mm (model range {im.rpMin:F2}-{im.rpMax:F2})"; }
            case "iris_model":
            {
                var im = Morph(st); string nm = A(0).Replace("raw:", "raw_"); var p = Path.Combine(MorphDir, nm.EndsWith(".irm") ? nm : nm + ".irm").Replace('\\', '/');
                if (!File.Exists(p)) throw new Exception("no model " + p + "; have: " + string.Join(", ", Directory.GetFiles(MorphDir, "*.irm").Select(Path.GetFileNameWithoutExtension)));
                im.modelPath = p; im.Rebuild(); SceneView.RepaintAll(); return "iris model " + Path.GetFileNameWithoutExtension(p);
            }
            case "play_morph":
            {
                EditorApplication.update -= MorphStep;
                if (On(0)) { morphT0 = EditorApplication.timeSinceStartup; morphPeriod = Mathf.Max(0.5f, F(1, 4f)); EditorApplication.update += MorphStep; return $"morph playing ({morphPeriod:F1} s loop)"; }
                return "morph stopped";
            }
            case "section_view":
            {
                if (!On(0)) { SectionView.Off(); return "section view off"; }
                SectionView.Offset = F(1, 0f); SectionView.On(); return $"section view on, plane {SectionView.Offset:F1} mm (sets up the lid state once: may take ~1 min)";
            }
            case "overlay_bn":
            {
                if (st == null) throw new Exception("no HeadRigState"); Undo.RecordObject(st, "LiveCommand overlay");
                st.overlayOn = On(0); st.overlayAlpha = Mathf.Clamp01(F(1, st.overlayAlpha)); st.Apply(); SceneView.RepaintAll(); return $"overlay {(st.overlayOn ? "on" : "off")} alpha {st.overlayAlpha:F2}";
            }
            case "screenshot":
            {
                int w = (int)F(1, 1451), h = (int)F(2, 1080); Camera cam; string file;
                if (A(0) == "game") { cam = st != null && st.virtualCam != null ? st.virtualCam : Camera.main; file = "game.png"; }
                else { var sv = SceneView.lastActiveSceneView ?? throw new Exception("no Scene view open"); cam = sv.camera; file = "scene.png"; if (a.Length < 2) { w = Mathf.Max(64, (int)sv.position.width); h = Mathf.Max(64, (int)sv.position.height); } }
                if (cam == null) throw new Exception("no camera");
                var rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32); var old = cam.targetTexture; cam.targetTexture = rt;
                try { for (int i = 0; i < 2; i++) cam.Render(); RenderTexture.active = rt; var tex = new Texture2D(w, h, TextureFormat.RGB24, false); tex.ReadPixels(new Rect(0, 0, w, h), 0, 0); tex.Apply(); File.WriteAllBytes(Path.Combine(Dir, file), tex.EncodeToPNG()); UnityEngine.Object.DestroyImmediate(tex); }
                finally { RenderTexture.active = null; cam.targetTexture = old; rt.Release(); UnityEngine.Object.DestroyImmediate(rt); }
                return $"{file} {w}x{h} written";
            }
            case "set_component_field":
            {
                var g = Find(A(0)); var comp = g.GetComponents<Component>().FirstOrDefault(c => c != null && c.GetType().Name == A(1)) ?? throw new Exception($"no {A(1)} on {g.name}: have " + string.Join(", ", g.GetComponents<Component>().Where(c => c != null).Select(c => c.GetType().Name)));
                var so = new SerializedObject(comp); var sp = so.FindProperty(A(2)) ?? so.FindProperty("m_" + char.ToUpper(A(2)[0]) + A(2).Substring(1));
                if (sp != null)
                {
                    string v = A(3); var inv = System.Globalization.CultureInfo.InvariantCulture; float[] fs() => v.Split(',').Select(x => float.Parse(x, inv)).ToArray();
                    switch (sp.propertyType)
                    {
                        case SerializedPropertyType.Float: sp.floatValue = float.Parse(v, inv); break;
                        case SerializedPropertyType.Integer: sp.intValue = int.Parse(v); break;
                        case SerializedPropertyType.Boolean: sp.boolValue = On(3); break;
                        case SerializedPropertyType.String: sp.stringValue = v; break;
                        case SerializedPropertyType.Enum: { int idx = Array.FindIndex(sp.enumNames, n => string.Equals(n, v, StringComparison.OrdinalIgnoreCase)); sp.enumValueIndex = idx >= 0 ? idx : int.Parse(v); break; }
                        case SerializedPropertyType.Vector3: { var f = fs(); sp.vector3Value = new Vector3(f[0], f[1], f[2]); break; }
                        case SerializedPropertyType.Vector2: { var f = fs(); sp.vector2Value = new Vector2(f[0], f[1]); break; }
                        case SerializedPropertyType.Color: { var f = fs(); sp.colorValue = new Color(f[0], f[1], f[2], f.Length > 3 ? f[3] : 1); break; }
                        default: throw new Exception("unsupported property type " + sp.propertyType);
                    }
                    so.ApplyModifiedProperties();
                }
                else
                {   // public field / property by reflection (e.g. Light.intensity, IrisMorph.pupilRadius)
                    var t = comp.GetType(); var fi = t.GetField(A(2)); var pi = fi == null ? t.GetProperty(A(2)) : null;
                    var ty = fi != null ? fi.FieldType : pi != null ? pi.PropertyType : throw new Exception($"{A(1)} has no field {A(2)}");
                    object val = ty == typeof(bool) ? (object)On(3) : ty.IsEnum ? Enum.Parse(ty, A(3), true) : Convert.ChangeType(A(3), ty, System.Globalization.CultureInfo.InvariantCulture);
                    Undo.RecordObject(comp, "LiveCommand field"); if (fi != null) fi.SetValue(comp, val); else pi.SetValue(comp, val);
                }
                if (comp is IrisMorph im2) im2.Rebuild(); if (comp is HeadRigState hs) hs.Apply();
                EditorUtility.SetDirty(comp); SceneView.RepaintAll(); return $"{g.name}.{A(1)}.{A(2)} = {A(3)}";
            }
            case "open_scene":
            {
                var sc = EditorSceneManager.GetActiveScene();
                if (sc.isDirty && A(1) != "discard") throw new Exception("the open scene has unsaved changes: add \"discard\" to open anyway (nothing is saved)");
                EditorSceneManager.OpenScene(A(0), OpenSceneMode.Single); return "opened " + A(0);
            }
            case "lash_light_demo": return A(0).ToLowerInvariant() == "off" ? LashLightDemo.Remove() : LashLightDemo.Build((int)F(0, 531f), F(1, -1f));
            case "lash_light": return LashLightDemo.SetLight(On(0));
            case "lash_light_intensity": return LashLightDemo.SetIntensity(F(0, 0.05f));
            case "lashes": return LashLightDemo.SetLashes(On(0));
            case "led": return LashLightDemo.SetLeds(On(0));
            case "fill_lashes": return LashLightDemo.SetFill(On(0));
            case "lash_tint": return LashLightDemo.SetTint(On(0));
            case "margin_strip": return LashLightDemo.SetStrip(On(0));
            case "refract_iris": return LashLightDemo.SetRefractIris(On(0));
            case "pt_cornea": return LashLightDemo.SetPtCornea(On(0));
            case "refresh": { AssetDatabase.Refresh(ImportAssetOptions.ForceUpdate); UnityEditor.Compilation.CompilationPipeline.RequestScriptCompilation(); return "asset refresh + script compilation requested (no window focus needed)"; }
            case "mirror_glint_demo": return A(0).ToLowerInvariant() == "off" ? MirrorGlintDemo.Remove() : MirrorGlintDemo.Build(F(0, 55f));
            case "mirror_leds": return RigRefitDemo.IsOn() ? RigRefitDemo.SetImages(On(0)) : MirrorGlintDemo.SetImages(On(0));
            case "rig_refit": return RigRefitDemo.Command(A(0), a.Skip(1).ToArray());
            case "cornea": return BnCornea.Command(A(0));
            case "two_eyes": return TwoEyesDemo.Command(A(0), a.Skip(1).ToArray());   // TwoEyesDemo.cs: on|off|info|shot|crossshadow on|off
            case "look_fix": return LookFixes.Command(A(0), a.Skip(1).ToArray());
            case "pt_shot":
            {   // path-traced shot of the VirtualCam accumulated like LashMultiFrameJob.ShotPT (recording API, [arg0 = 64] samples)
                // -> _live/pt_shot.png [arg1 x arg2 = 1451 x 1080]; path tracing must already be on (set_path_tracing / pt_cornea)
                int spp = Mathf.Max(1, (int)F(0, 64)), w = (int)F(1, 1451), h = (int)F(2, 1080);
                var cam = st != null && st.virtualCam != null ? st.virtualCam : throw new Exception("no VirtualCam");
                var hdrp = RenderPipelineManager.currentPipeline as HDRenderPipeline ?? throw new Exception("no HDRP");
                var rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGBFloat); rt.Create(); var old = cam.targetTexture; cam.targetTexture = rt;
                try
                {
                    cam.Render(); hdrp.ResetPathTracing(); hdrp.BeginRecording(spp, 1f, 0f, 1f);
                    for (int i = 0; i < spp + 1; i++) { hdrp.PrepareNewSubFrame(); cam.Render(); }
                    hdrp.EndRecording();
                    RenderTexture.active = rt; var tc = new Texture2D(w, h, TextureFormat.RGBAFloat, false, true); tc.ReadPixels(new Rect(0, 0, w, h), 0, 0); tc.Apply(); RenderTexture.active = null;
                    var px = tc.GetPixels(); UnityEngine.Object.DestroyImmediate(tc); var o = new Texture2D(w, h, TextureFormat.RGB24, false); var op = new Color32[px.Length];
                    byte E(float v) => (byte)Mathf.Clamp(Mathf.RoundToInt(255f * Mathf.LinearToGammaSpace(Mathf.Max(0, v))), 0, 255);
                    for (int i = 0; i < op.Length; i++) op[i] = new Color32(E(px[i].r), E(px[i].g), E(px[i].b), 255);
                    o.SetPixels32(op); o.Apply(); File.WriteAllBytes(Path.Combine(Dir, "pt_shot.png"), o.EncodeToPNG()); UnityEngine.Object.DestroyImmediate(o);
                }
                finally { RenderTexture.active = null; cam.targetTexture = old; rt.Release(); UnityEngine.Object.DestroyImmediate(rt); }
                return $"pt_shot.png {w}x{h}, {spp} spp";
            }
            case "get_pos": return MirrorGlintDemo.GetPos(Find(A(0)));
            case "save_scene": { var sc = EditorSceneManager.GetActiveScene(); bool ok = EditorSceneManager.SaveScene(sc); return (ok ? "saved " : "save FAILED ") + sc.path; }
            default: throw new Exception("unknown command " + cmd);
        }
    }

    static readonly System.Collections.Generic.List<Renderer> hiddenByIrisOnly = new System.Collections.Generic.List<Renderer>();
    static double morphT0; static float morphPeriod = 4f;
    static void MorphStep()
    {
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>(); var im = st != null && st.eye != null ? st.eye.GetComponentInChildren<IrisMorph>(true) : null;
        if (im == null) { EditorApplication.update -= MorphStep; return; }
        float u = (float)((EditorApplication.timeSinceStartup - morphT0) / morphPeriod);
        im.pupilRadius = Mathf.Lerp(im.rpMin, im.rpMax, 0.5f - 0.5f * Mathf.Cos(2 * Mathf.PI * u)); im.Rebuild(); SceneView.RepaintAll();
    }
    static IrisMorph Morph(HeadRigState st)
    {
        var im = st != null && st.eye != null ? st.eye.GetComponentInChildren<IrisMorph>(true) : null;
        return im ?? throw new Exception("no IrisMorph in the scene (anatomical_eye on first)");
    }
    static GameObject Find(string p)
    {
        if (string.IsNullOrEmpty(p)) throw new Exception("object path/name needed");
        var g = GameObject.Find(p); if (g != null) return g;
        var all = UnityEngine.Object.FindObjectsByType<Transform>(FindObjectsInactive.Include, FindObjectsSortMode.None);
        var t = all.FirstOrDefault(x => PathOf(x) == p.TrimStart('/')) ?? all.FirstOrDefault(x => x.name == p) ?? throw new Exception("not found: " + p);
        return t.gameObject;
    }
    static string PathOf(Transform t) => t.parent == null ? t.name : PathOf(t.parent) + "/" + t.name;
    static string Q(string s) => "\"" + (s ?? "").Replace("\\", "\\\\").Replace("\"", "\\\"").Replace("\n", "\\n").Replace("\r", "") + "\"";
    static string V(Vector3 v) => $"[{v.x:F4},{v.y:F4},{v.z:F4}]".Replace(",", ",");
    static void WriteJson(string name, string json)
    {
        var p = Path.Combine(Dir, name); var tmp = p + ".tmp"; File.WriteAllText(tmp, json); if (File.Exists(p)) File.Delete(p); File.Move(tmp, p);
    }
    static void WriteState()
    {
        var inv = System.Globalization.CultureInfo.InvariantCulture; var sb = new StringBuilder("{");
        var sc = EditorSceneManager.GetActiveScene(); sb.Append($"\"scene\":{Q(sc.path)},\"dirty\":{(sc.isDirty ? "true" : "false")},\"time\":{Q(DateTime.Now.ToString("s"))},");
        sb.Append($"\"selection\":{Q(Selection.activeTransform != null ? PathOf(Selection.activeTransform) : "")},\"last_id\":{Q(lastId)},");
        var sv = SceneView.lastActiveSceneView;
        if (sv != null) sb.Append($"\"scene_view\":{{\"pivot\":{V(sv.pivot)},\"rotation_euler\":{V(sv.rotation.eulerAngles)},\"size\":{sv.size.ToString(inv)}}},");
        var st = UnityEngine.Object.FindFirstObjectByType<HeadRigState>();
        if (st != null)
        {
            if (st.virtualCam != null) sb.Append($"\"virtual_cam\":{{\"pos\":{V(st.virtualCam.transform.position)},\"rotation_euler\":{V(st.virtualCam.transform.eulerAngles)},\"fov\":{st.virtualCam.fieldOfView.ToString(inv)}}},");
            sb.Append($"\"iris_r_mm\":{st.irisR.ToString(inv)},\"overlay\":{(st.overlayOn ? "true" : "false")},\"overlay_alpha\":{st.overlayAlpha.ToString(inv)},\"anatomical_eye\":{(AnatomicalEye.On ? "true" : "false")},");
            var im = st.eye != null ? st.eye.GetComponentInChildren<IrisMorph>(true) : null;
            if (im != null) sb.Append($"\"iris_morph\":{{\"model\":{Q(Path.GetFileNameWithoutExtension(im.modelPath))},\"pupil_r_mm\":{im.pupilRadius.ToString(inv)},\"range\":[{im.rpMin.ToString(inv)},{im.rpMax.ToString(inv)}]}},");
        }
        var leds = UnityEngine.Object.FindObjectsByType<Light>(FindObjectsInactive.Include, FindObjectsSortMode.None).Where(l => l.name.StartsWith("LED_") || l.name.Contains("Fill") || l.name == "Lamp" || l.name.StartsWith(LashLightDemo.LightPrefix));
        sb.Append("\"lights\":[" + string.Join(",", leds.Select(l => $"{{\"name\":{Q(l.name)},\"enabled\":{(l.enabled && l.gameObject.activeInHierarchy ? "true" : "false")},\"intensity\":{l.intensity.ToString(inv)}}}")) + "],");
        bool pt = false; float? ev = null;
        foreach (var vol in UnityEngine.Object.FindObjectsByType<Volume>(FindObjectsSortMode.None))
        {
            if (vol.profile == null) continue;
            if (vol.profile.TryGet<PathTracing>(out var p) && p.active && p.enable.value) pt = true;
            if (vol.profile.TryGet<Exposure>(out var ex) && ex.mode.value == ExposureMode.Fixed) ev = ex.fixedExposure.value;
        }
        sb.Append($"\"path_tracing\":{(pt ? "true" : "false")},\"fixed_exposure\":{(ev.HasValue ? ev.Value.ToString(inv) : "null")},\"section_view\":{(SectionView.IsOn ? "true" : "false")}");
        { var dr = LashLightDemo.Root(); float fr = LashLightDemo.Frac(); sb.Append($",\"lash_light_demo\":{(dr != null ? Q(dr.name) : "null")},\"lash_light_frac\":{(float.IsNaN(fr) ? "null" : fr.ToString(inv))}"); }
        sb.Append("}"); WriteJson("state.json", sb.ToString());
    }
}
