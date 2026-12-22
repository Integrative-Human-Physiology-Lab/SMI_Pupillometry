// LidMarginStrip: an explicit upper-lid MARGIN built from the measured lid border (Valentin's first complaint about the
// model: the lid floats off the eye). The Gawain lid's lowest visible point is its anterior surface ~2.5-3 mm off the globe
// (edge diagnostic 2026-12-22), so no posterior border exists to match. Per column of the measured border (picture px):
//   P = camera ray through the border pixel, first entry into the globe (union of sclera sphere r 12 about the eye centre and
//       cornea sphere r 7.89 (rig Pentacam front R) about eye-local z = -5.96, apex at -13.85), inset 0.08 mm along the camera ray (projection unchanged) so the eye surface hides the seam
//       -> the posterior border TOUCHES the globe and projects exactly onto the measured border;
//   A = P + 1.36 mm along the globe's outward normal (margin thickness, measured 1.36 +- 0.25 mm) = anterior edge (lash line);
//   U = the head lid's own occluding-edge hit at this column (joins the strip to the head), skipped where the head edge is
//       not above the border.
// Rows P-A-U are triangulated into a strip (skin material, casts shadows, has a collider). Columns are restricted to the
// fissure (|x - pupil| <= fissureHalfPx). Used by LashMultiFrameJob and the scene builds.
using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

    public static class LidMarginStrip
    {
        public const float ScleraR = 12f, CorneaR = 7.89f, CorneaZ = -5.96f, ThickMm = 1.36f, InsetMm = 0.08f;

        public static Vector2 PicToScreen(Vector2 p, int w, int h, int W0 = 1451, int H0 = 1080) => new Vector2((W0 - 1 - p.x) * w / W0, (H0 - p.y) * h / H0);

        static bool SphereEntry(Ray r, Vector3 c, float rad, out float t)
        {
            var oc = r.origin - c; float b = Vector3.Dot(oc, r.direction), cc = oc.sqrMagnitude - rad * rad, disc = b * b - cc; t = 0;
            if (disc < 0) return false; t = -b - Mathf.Sqrt(disc); return t > 0;
        }

        /// <summary>First entry of the ray into the globe (sclera U cornea), with the outward normal there.</summary>
        public static bool GlobeHit(Ray r, Transform eye, out Vector3 p, out Vector3 n)
        {
            float s = eye.lossyScale.x; var cs = eye.position; var cc = eye.TransformPoint(new Vector3(0, 0, CorneaZ));
            bool hs = SphereEntry(r, cs, ScleraR * s, out var ts), hc = SphereEntry(r, cc, CorneaR * s, out var tc);
            p = default; n = default; if (!hs && !hc) return false;
            bool useC = hc && (!hs || tc < ts); float t = useC ? tc : ts; p = r.GetPoint(t); n = (p - (useC ? cc : cs)).normalized; return true;
        }

        public class Result { public GameObject go; public MeshCollider col; public List<float> xs = new List<float>(); public List<Vector3> P = new List<Vector3>(), A = new List<Vector3>(), U = new List<Vector3>(); public List<Vector2> uv = new List<Vector2>(); public int flipped; }

        /// <param name="headEdge">x (picture px) -> head occluding-edge hit (point + head-mesh texture coordinate) or null</param>
        /// The strip's UVs are the head skin's texture coordinate at the head edge of each column (the lid skin right at the
        /// lash line), so a copy of the skin material draws the margin with the ADJACENT LID TISSUE's own albedo (2026-12-22:
        /// the strip had no UVs, the skin material sampled texel (0,0) -> 'lit white slab'; the replacement flat 0.13 grey
        /// was a guess).
        public static Result Build(Camera cam, Transform eye, Transform parent, float[] bx, float[] by, float pupilX, float fissureHalfPx,
                                   int w, int h, Material mat, Func<float, RaycastHit?> headEdge, int cols = 60)
        {
            var R = new Result(); float s = eye.lossyScale.x;
            float x0 = Mathf.Max(Min(bx), pupilX - fissureHalfPx), x1 = Mathf.Min(Max(bx), pupilX + fissureHalfPx);
            for (int k = 0; k <= cols; k++)
            {
                float x = Mathf.Lerp(x0, x1, k / (float)cols), y = Interp(bx, by, x);
                var sc = PicToScreen(new Vector2(x, y), w, h); var ray = cam.ScreenPointToRay(new Vector3(sc.x, sc.y, 0));
                if (!GlobeHit(ray, eye, out var p, out var n)) continue;
                var a = p + n * ThickMm * s; p = p + ray.direction * InsetMm * s;   // inset ALONG THE RAY: projection stays on the border (normal inset put it 5 px low)
                var u = headEdge(x); Vector3 uu = a; Vector2 tc = new Vector2(float.NaN, 0);
                if (u.HasValue) { tc = u.Value.textureCoord; if (cam.WorldToScreenPoint(u.Value.point).y > cam.WorldToScreenPoint(a).y) uu = u.Value.point; }   // head edge above A on screen
                R.xs.Add(x); R.P.Add(p); R.A.Add(a); R.U.Add(uu); R.uv.Add(tc);
            }
            int m = R.xs.Count; if (m < 2) return R;
            // columns without a head hit take the nearest column's skin coordinate
            for (int k = 0; k < m; k++) if (float.IsNaN(R.uv[k].x)) { for (int d = 1; d < m; d++) { if (k - d >= 0 && !float.IsNaN(R.uv[k - d].x)) { R.uv[k] = R.uv[k - d]; break; } if (k + d < m && !float.IsNaN(R.uv[k + d].x)) { R.uv[k] = R.uv[k + d]; break; } } if (float.IsNaN(R.uv[k].x)) R.uv[k] = Vector2.zero; }
            var v = new List<Vector3>(); var uvs = new List<Vector2>(); var tri = new List<int>(); var pinv = parent.worldToLocalMatrix;
            for (int k = 0; k < m; k++) { v.Add(pinv.MultiplyPoint3x4(R.P[k])); v.Add(pinv.MultiplyPoint3x4(R.A[k])); v.Add(pinv.MultiplyPoint3x4(R.U[k])); uvs.Add(R.uv[k]); uvs.Add(R.uv[k]); uvs.Add(R.uv[k]); }
            for (int k = 0; k + 1 < m; k++)
            {
                int a0 = 3 * k, b0 = 3 * (k + 1);
                for (int r = 0; r < 2; r++) { tri.AddRange(new[] { a0 + r, b0 + r, a0 + r + 1 }); tri.AddRange(new[] { a0 + r + 1, b0 + r, b0 + r + 1 }); }
            }
            // RENDER mesh: ONE winding, front face toward the camera, drawn with a DOUBLE-SIDED material (2026-12-22). Until then
            // both windings were coincident copies: in the path tracer (and the ray-traced shadows) a ray leaving one copy could
            // hit its twin at distance ~0 -> the margin came out black in PT. Winding chosen per triangle from the camera side.
            var camW = cam.transform.position; int flipped = 0;
            for (int i = 0; i < tri.Count; i += 3)
            {
                Vector3 q0 = parent.TransformPoint(v[tri[i]]), q1 = parent.TransformPoint(v[tri[i + 1]]), q2 = parent.TransformPoint(v[tri[i + 2]]);
                var nn = Vector3.Cross(q1 - q0, q2 - q0); if (nn.sqrMagnitude < 1e-14f) continue;
                if (Vector3.Dot(nn, camW - q0) < 0) { int t = tri[i + 1]; tri[i + 1] = tri[i + 2]; tri[i + 2] = t; flipped++; }
            }
            R.flipped = flipped;
            var mesh = new Mesh { name = "LidMarginStrip" }; mesh.SetVertices(v); mesh.SetUVs(0, uvs); mesh.SetTriangles(tri, 0); mesh.RecalculateNormals(); mesh.RecalculateBounds();
            // COLLIDER mesh: both windings (PhysX queries do not hit back faces), separate from the render mesh
            var tc2 = new List<int>(tri); for (int i = 0; i < tri.Count; i += 3) tc2.AddRange(new[] { tri[i], tri[i + 2], tri[i + 1] });
            var cmesh = new Mesh { name = "LidMarginStrip_collider" }; cmesh.SetVertices(v); cmesh.SetTriangles(tc2, 0); cmesh.RecalculateBounds();
            R.go = new GameObject("LidMarginStrip"); R.go.transform.SetParent(parent, false);
            R.go.AddComponent<MeshFilter>().sharedMesh = mesh; var mr = R.go.AddComponent<MeshRenderer>(); mr.sharedMaterial = mat; mr.shadowCastingMode = ShadowCastingMode.TwoSided;
            R.col = R.go.AddComponent<MeshCollider>(); R.col.sharedMesh = cmesh; Physics.SyncTransforms();
            return R;
        }

        /// <summary>TEAR MENISCUS along the strip's posterior edge (2026-12-22): a concave water wedge (n = 1.336) filling the corner
        /// between the globe and the margin face. Cross-section per column in (n = margin-face direction A - P, d = down along the
        /// globe tangent): legs of length h on the margin face and on the globe, free surface a circular arc of radius rArc
        /// (centre in the air: concave), as LidMargin.cs. Closed volume (end caps) so the path tracer treats it as a refracting
        /// solid. h = tear-meniscus height (literature 0.2-0.3 mm).</summary>
        public static GameObject BuildMeniscus(Result R, Transform eye, Transform parent, float h, float rArc, Material water)
        {
            int m = R.xs.Count; if (m < 2) return null;
            float rm = Mathf.Max(rArc, h / Mathf.Sqrt(2) + 1e-3f), c = (h + Mathf.Sqrt(2 * rm * rm - h * h)) / 2;
            var C = new Vector2(c, -c); var prof = new List<Vector2> { new Vector2(0, 0), new Vector2(h, 0) };
            float a0 = Mathf.Atan2(0 - C.y, h - C.x), a1 = Mathf.Atan2(-h - C.y, 0 - C.x); if (a1 > a0) a1 -= 2 * Mathf.PI;
            for (int k = 1; k < 16; k++) { float a = Mathf.Lerp(a0, a1, k / 16f); prof.Add(C + rm * new Vector2(Mathf.Cos(a), Mathf.Sin(a))); }
            prof.Add(new Vector2(0, -h)); int np = prof.Count; float s = eye.lossyScale.x;
            var V = new List<Vector3>(); var T = new List<int>(); var pinv = parent.worldToLocalMatrix; var downW = eye.TransformDirection(Vector3.down);
            for (int k = 0; k < m; k++)
            {
                var n = (R.A[k] - R.P[k]).normalized; var d = Vector3.ProjectOnPlane(downW, n).normalized; var u = -d;
                foreach (var q in prof) V.Add(pinv.MultiplyPoint3x4(R.P[k] + (n * q.x + u * q.y) * s));
            }
            for (int i = 0; i < m - 1; i++) for (int k = 0; k < np; k++) { int a = i * np + k, b = i * np + (k + 1) % np, a2 = a + np, b2 = b + np; T.AddRange(new[] { a, a2, b, b, a2, b2 }); }
            for (int k = 1; k < np - 1; k++) { T.AddRange(new[] { 0, k + 1, k }); int o = (m - 1) * np; T.AddRange(new[] { o, o + k, o + k + 1 }); }
            var mesh = new Mesh { name = "TearMeniscusStrip" }; mesh.SetVertices(V); mesh.SetTriangles(T, 0); mesh.RecalculateNormals(); mesh.RecalculateBounds();
            // outward normals: the profile is traversed counter-clockwise in (n, u) -> make the winding face out of the volume
            var go = new GameObject("TearMeniscusStrip"); go.transform.SetParent(parent, false);
            go.AddComponent<MeshFilter>().sharedMesh = mesh; var mr = go.AddComponent<MeshRenderer>(); mr.sharedMaterial = water; mr.shadowCastingMode = ShadowCastingMode.Off;
            return go;
        }
        public static Material WaterMaterial(float ior)
        {
            var w = new Material(Shader.Find("HDRP/Lit")) { name = "TearWater" };
            w.SetColor("_BaseColor", new Color(1, 1, 1, 0)); w.SetFloat("_Smoothness", 0.98f); w.SetFloat("_Metallic", 0f);
            UnityEngine.Rendering.HighDefinition.HDMaterial.SetSurfaceType(w, true); w.SetFloat("_RefractionModel", 1f); w.SetFloat("_Ior", ior); w.SetFloat("_DoubleSidedEnable", 1f);
            UnityEngine.Rendering.HighDefinition.HDMaterial.ValidateMaterial(w); return w;
        }

        /// <summary>Margin material: the head skin material (same lid tissue, its own albedo map through the strip's UVs) wetted by the
        /// tear film: smoothness 0.9 (water surface), no normal map (the UVs are constant across the strip, so a skin normal map
        /// would be sampled at one texel with undefined tangents).</summary>
        public static Material WetMarginMaterial(Material skin)
        {
            var m = new Material(skin) { name = "LidMargin_wetSkin" };
            m.SetTexture("_NormalMap", null); m.SetFloat("_Smoothness", 0.9f);
            if (m.HasProperty("_SmoothnessRemapMin")) { m.SetFloat("_SmoothnessRemapMin", 0.9f); m.SetFloat("_SmoothnessRemapMax", 0.9f); }
            m.SetFloat("_DoubleSidedEnable", 1f); UnityEngine.Rendering.HighDefinition.HDMaterial.ValidateMaterial(m);
            return m;
        }

        /// <summary>Lash line (the strip's top row) at picture column x, with the strip's front-face normal (toward the camera).</summary>
        public static bool AnteriorAt(Result R, Camera cam, float x, out Vector3 a, out Vector3 n)
        {
            a = default; n = default; int m = R.xs.Count; if (m < 2 || x < R.xs[0] || x > R.xs[m - 1]) return false;
            int k = 0; while (k + 2 < m && R.xs[k + 1] < x) k++; float t = Mathf.InverseLerp(R.xs[k], R.xs[k + 1], x);
            var aa = Vector3.Lerp(R.A[k], R.A[k + 1], t); var pp = Vector3.Lerp(R.P[k], R.P[k + 1], t); var uu = Vector3.Lerp(R.U[k], R.U[k + 1], t);
            var along = (R.A[k + 1] - R.A[k]).normalized; var up = (uu - aa).sqrMagnitude > 1e-8f ? (uu - aa).normalized : (aa - pp).normalized;
            // the lash line is the strip's TOP row: U (the head lid's own edge) where the head is in front of A, else A - roots at A
            // sat behind the head skin on the temporal half (no visible lashes there)
            a = uu; n = Vector3.Cross(along, up).normalized; if (Vector3.Dot(n, cam.transform.position - a) < 0) n = -n; return true;
        }

        public static float Interp(float[] xs, float[] ys, float x)
        {
            if (x <= xs[0]) return ys[0]; for (int i = 1; i < xs.Length; i++) if (x <= xs[i]) return Mathf.Lerp(ys[i - 1], ys[i], (x - xs[i - 1]) / (xs[i] - xs[i - 1])); return ys[ys.Length - 1];
        }
        static float Min(float[] a) { float m = float.MaxValue; foreach (var v in a) m = Mathf.Min(m, v); return m; }
        static float Max(float[] a) { float m = float.MinValue; foreach (var v in a) m = Mathf.Max(m, v); return m; }
    }
