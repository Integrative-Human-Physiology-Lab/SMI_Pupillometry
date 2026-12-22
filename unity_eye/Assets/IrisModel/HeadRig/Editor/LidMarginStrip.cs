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

        public class Result { public GameObject go; public MeshCollider col; public List<float> xs = new List<float>(); public List<Vector3> P = new List<Vector3>(), A = new List<Vector3>(), U = new List<Vector3>(); }

        /// <param name="headEdge">x (picture px) -> head occluding-edge hit (point) or null</param>
        public static Result Build(Camera cam, Transform eye, Transform parent, float[] bx, float[] by, float pupilX, float fissureHalfPx,
                                   int w, int h, Material mat, Func<float, Vector3?> headEdge, int cols = 60)
        {
            var R = new Result(); float s = eye.lossyScale.x;
            float x0 = Mathf.Max(Min(bx), pupilX - fissureHalfPx), x1 = Mathf.Min(Max(bx), pupilX + fissureHalfPx);
            for (int k = 0; k <= cols; k++)
            {
                float x = Mathf.Lerp(x0, x1, k / (float)cols), y = Interp(bx, by, x);
                var sc = PicToScreen(new Vector2(x, y), w, h); var ray = cam.ScreenPointToRay(new Vector3(sc.x, sc.y, 0));
                if (!GlobeHit(ray, eye, out var p, out var n)) continue;
                var a = p + n * ThickMm * s; p = p + ray.direction * InsetMm * s;   // inset ALONG THE RAY: projection stays on the border (normal inset put it 5 px low)
                var u = headEdge(x); Vector3 uu = a;
                if (u.HasValue && cam.WorldToScreenPoint(u.Value).y > cam.WorldToScreenPoint(a).y) uu = u.Value;   // head edge above A on screen
                R.xs.Add(x); R.P.Add(p); R.A.Add(a); R.U.Add(uu);
            }
            int m = R.xs.Count; if (m < 2) return R;
            var v = new List<Vector3>(); var tri = new List<int>(); var pinv = parent.worldToLocalMatrix;
            for (int k = 0; k < m; k++) { v.Add(pinv.MultiplyPoint3x4(R.P[k])); v.Add(pinv.MultiplyPoint3x4(R.A[k])); v.Add(pinv.MultiplyPoint3x4(R.U[k])); }
            for (int k = 0; k + 1 < m; k++)
            {
                int a0 = 3 * k, b0 = 3 * (k + 1);
                for (int r = 0; r < 2; r++) { tri.AddRange(new[] { a0 + r, b0 + r, a0 + r + 1 }); tri.AddRange(new[] { a0 + r + 1, b0 + r, b0 + r + 1 }); }
            }
            // both windings on SEPARATE vertex copies (shared vertices made RecalculateNormals average opposite faces to ~0 ->
            // bright / black blotches along the margin)
            int nv = v.Count, nt = tri.Count; v.AddRange(v.GetRange(0, nv)); for (int i = 0; i < nt; i += 3) tri.AddRange(new[] { tri[i] + nv, tri[i + 2] + nv, tri[i + 1] + nv });
            var mesh = new Mesh { name = "LidMarginStrip" }; mesh.SetVertices(v); mesh.SetTriangles(tri, 0); mesh.RecalculateNormals(); mesh.RecalculateBounds();
            R.go = new GameObject("LidMarginStrip"); R.go.transform.SetParent(parent, false);
            R.go.AddComponent<MeshFilter>().sharedMesh = mesh; var mr = R.go.AddComponent<MeshRenderer>(); mr.sharedMaterial = mat; mr.shadowCastingMode = ShadowCastingMode.TwoSided;
            R.col = R.go.AddComponent<MeshCollider>(); R.col.sharedMesh = mesh; Physics.SyncTransforms();
            return R;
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
