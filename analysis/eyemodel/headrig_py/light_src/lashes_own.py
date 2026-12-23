"""Own-frame measured lashes for the light-source test (2026-12-22), BN_070622 LEFT, L Scratch, frames 93 95 98 305 531.
- f93/95/98 (blink-85 reopening, Valentin's clump frames): lashes detected and depth-reconstructed with the LASH_MATCH/depth
  pipeline unchanged (lash_detect.detect, blur.lash_profile, lash_depth stage C defocus forward-backward with the SAME
  calibration.json, lash_smooth.lash_v2), on the defect-filled clip frame. Border = the CoTracker borders (checked by eye on
  blink 85; the frames-dir f00093_lidBorder.npy is 128 px too high at the pupil column, in the lash band: _scratch/borders_93_95_98.png).
  Caveat: f93/95 have vertical motion blur (lid ~25 px/frame); it adds to the cross-section blur where a lash runs across x.
- f305: the 16 v2 lashes (BN_lashes_3d_for_job_v3.json frame 305); f531: the 36 v3 median-stack lashes (f531v3_*).
- WIDTH of every lash = opaque-equivalent w(1-T) from its own dip area in LINEAR light, (grey - 14)^(1/gamma), at gamma 0.30 and 0.45
  (blur.lash_profile area, root = median of the first third of good points, tip = last third) - as lash_individual.py.
- OWN FRAME ONLY and NEVER a lash crossing the visible eye: a lash is dropped if any projected point lies > 4 px below the
  measured border inside the fissure (border x range).
Writes ../lashes_own_g{0.30,0.45}.json (Lash3DFile, rig frame) and ../lashes_own_report.json.
usage: lashes_own.py   (repo .venv)"""
import sys, os, json, numpy as np, cv2
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/UNITY_HEAD_SPIKE/scripts/py")
import geom_bn as G, lash_detect as LD, blur as BL, lash_depth as LDp, lash_smooth as SM, v4_scan_streaks as S
import lid_two_lines as LT
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/light_src"; DEP = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth"
M = np.load(f"{DEP}/v4/_clip_LScratch_u8.npy", mmap_mode="r"); BRD = np.load("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/cotracker/borders.npz")
JOBIN = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/margin_fix/input_basis_own.json")); DEF = S.defects()
X = np.arange(1451.0)

def frame_img(f):
    if f == 531: return np.load(f"{DEP}/_scratch/f531_median_516_546.npy").astype(np.float32)   # the image the v3 lashes were traced on
    return S.fill(np.array(M[f]), DEF).astype(np.float32)

def border(f):
    """border y per picture column: CoTracker (93/95/98), the job's measured contour (305/531)"""
    if f in (93, 95, 98): return BRD[f"b85_f{f}"].astype(float), (0.0, 1450.0)
    fr = [q for q in JOBIN["frames"] if q["frame"] == f][0]; return np.interp(X, fr["lidX"], fr["lidY"]), (min(fr["lidX"]), max(fr["lidX"]))

def detect_depth(f):
    """lash_depth stages A + C on one frame (unchanged functions), smoothed polylines (lash_v2)"""
    g = frame_img(f); b = border(f)[0]; ok = np.isfinite(b); coef = np.polyfit(X[ok], b[ok], 4)
    p = LT.pupil(np.clip(g, 0, 255).astype(np.uint8)); lashes, yl, _, _ = LD.detect(g, coef, p); xs = np.arange(g.shape[1]).astype(float); _, A, _ = LD.lash_line(coef, xs)
    cal = json.load(open(f"{DEP}/calibration.json")); DR = LDp.draws(cal); out = []
    for li, P_ in enumerate(lashes):
        sm, _ = LD.resample(P_, LDp.STEP); pts = []
        for k in range(len(sm)):
            t = sm[min(k + 1, len(sm) - 1)] - sm[max(k - 1, 0)]; t = t / (np.hypot(*t) + 1e-9); pts.append(dict(q=sm[k].tolist(), prof=BL.lash_profile(g, sm[k], t)))
        x0 = int(np.clip(round(sm[0, 0]), 0, len(xs) - 1)); gap = float(abs(sm[0, 1] - yl[x0])); l = dict(points=pts, A=A[x0].tolist(), rooted=bool(gap <= LD.ROOT_TOL), root_gap_px=gap)
        if not l["rooted"]: continue   # the job draws roots on the lash line; unrooted chains have no anchor
        q, d, cosax, lb = LDp.lash_arrays(l); rl = LDp.root_lambda(l, d[0]); sd = 0.3 + 0.02 * gap; means = []
        for k_, cd in enumerate(DR):
            post = LDp.fb(LDp.emission_defocus(l, cosax, cd), q, lb, rl, sd); means.append(post @ LDp.LAM)
            if k_ == 0: post0 = post
        m0 = post0 @ LDp.LAM; sdr = np.sqrt(np.maximum(post0 @ LDp.LAM ** 2 - m0 ** 2, 0)); sds = np.array(means[1:]).std(0)
        st, P3, _ = SM.lash_v2(np.array(l["A"]), q, m0, sdr, sds)
        Pp = np.array(P3); cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pp, axis=0), axis=1))]
        if cum[-1] > SM.CAP_MM: k = int(np.searchsorted(cum, SM.CAP_MM)); Pp = Pp[:k]
        if len(Pp) >= 3: out.append(dict(frame=f, id=f"f{f}own_L{li:02d}", points=Pp.tolist(), length_mm=round(float(min(cum[-1], SM.CAP_MM)), 2)))
    print(f"f{f}: {len(lashes)} chains, {len(out)} rooted 3D lashes", flush=True); return out

def widths(f, L, gam):
    g = frame_img(f); Li = np.clip(g - 14.0, 0.5, None) ** (1 / gam); Li = Li / np.percentile(Li, 99.5) * 200
    for l in L:
        P = np.array(l["points"]); q, z = G.proj(P); w = []
        for k in range(1, len(q) - 1):
            t = q[k + 1] - q[k - 1]; n = np.linalg.norm(t)
            if n < 1e-6: continue
            pr = BL.lash_profile(Li, q[k], t / n)
            w.append(pr["area_px"] * np.linalg.norm(P[k] - G.C) / G.F if (pr and pr["snr"] > 3 and 0.3 < pr["area_px"] < 25) else np.nan)
        w = np.array(w); m = max(len(w) // 3, 1)
        l[f"w0_g{gam}"] = float(np.nanmedian(w[:m])) if np.isfinite(w[:m]).any() else np.nan; l[f"w1_g{gam}"] = float(np.nanmedian(w[-m:])) if np.isfinite(w[-m:]).any() else np.nan

def crosses_eye(f, l):
    b, (xa, xb) = border(f); q, _ = G.proj(np.array(l["points"])[1:]); inside = (q[:, 0] > xa) & (q[:, 0] < xb) & (q[:, 0] >= 0) & (q[:, 0] < 1451)
    return bool(np.any(q[inside, 1] > np.interp(q[inside, 0], X, b) + 4.0))

if __name__ == "__main__":
    V3 = json.load(open(f"{DEP}/BN_lashes_3d_for_job_v3.json"))["lashes"]; ALL = {}
    ALL[305] = [dict(frame=305, id=l["id"], points=l["points"]) for l in V3 if l["frame"] == 305]
    ALL[531] = [dict(frame=531, id=l["id"], points=l["points"]) for l in V3 if l["id"].startswith("f531v3")]
    for f in (93, 95, 98): ALL[f] = detect_depth(f)
    rep = {}
    for f, L in ALL.items():
        for gam in (0.30, 0.45): widths(f, L, gam)
        keep = [l for l in L if not crosses_eye(f, l)]; rep[f] = dict(n_all=len(L), n_kept=len(keep), dropped=[l["id"] for l in L if l not in keep]); ALL[f] = keep
    for gam in (0.30, 0.45):
        allw0 = np.array([l[f"w0_g{gam}"] for L in ALL.values() for l in L]); allw1 = np.array([l[f"w1_g{gam}"] for L in ALL.values() for l in L])
        fb0, fb1 = float(np.nanmedian(allw0)), float(np.nanmedian(allw1)); out = []
        for f, L in ALL.items():
            for l in L:
                P = np.array(l["points"]); w0 = l[f"w0_g{gam}"] if np.isfinite(l[f"w0_g{gam}"]) else fb0; w1 = l[f"w1_g{gam}"] if np.isfinite(l[f"w1_g{gam}"]) else fb1
                out.append(dict(frame=f, id=l["id"], x=P[:, 0].round(4).tolist(), y=P[:, 1].round(4).tolist(), z=P[:, 2].round(4).tolist(), width=float(w0), widthTip=float(w1), transmit=0.0))
        json.dump(dict(space="rig", source=f"light_src/code/lashes_own.py: own-frame measured lashes (93/95/98 new, 305 v2, 531 v3), widths = linear-light w(1-T) at gamma {gam}, none crossing the visible eye", lashes=out), open(f"{OUT}/lashes_own_g{gam:.2f}.json", "w"))
        rep[f"gamma_{gam}"] = dict(root_width_median_mm=fb0, tip_width_median_mm=fb1, n=len(out))
    json.dump(rep, open(f"{OUT}/lashes_own_report.json", "w"), indent=1); print(json.dumps(rep, indent=0)[:2000])
