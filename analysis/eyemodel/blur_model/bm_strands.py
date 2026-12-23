"""Strands in the recovered latent lash layer vs the detector, and repeatability across INDEPENDENTLY fitted reopenings (CPU).
Counting: the temporal lashes run ALONG the band (diagonal / near-horizontal; see _scratch/overlay_*), so the test lines are
VERTICAL lines across the band: x = 20, 40, ... < pupil x - 250 (temporal third), y from the steady border - 170 to + 5 px. On the
2x latent:
  - composite opacity C = 1 - prod_k (1 - alpha_k): peaks of C along the curve (height >= 0.2, prominence >= 0.12, >= 3 video px apart);
  - depth-resolved: peaks of each layer alpha_k; peaks in layers >= 2 apart (>= 4 mm) at the same place (<= 3 px) count as
    separate strands, adjacent layers within 3 px are merged (one strand at an intermediate depth);
  - detector: the f531 strands ('lash' detector_cls + 'lashes_defocused') mapped by fullrec's lashid affine (f531 -> steady
    picture px; only where the registration exists) and their polyline crossings of the same curve.
  reported per line (strands stacked across the band) and summed over lines; ratio latent / detector on the same lines.
Repeatability: the composites of two reopenings are registered (ECC affine on the lash band, initialised by the steady-border
offset), peaks matched within 3 px along the reference curve; F1 vs chance (one peak set circularly shifted by 10-60 px, 200 draws).
usage: bm_strands.py fold model rid [rid ...]"""
import sys, json, itertools, numpy as np, cv2
from scipy.signal import find_peaks
OUT = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model"; FR = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/fullrec"; DET = "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/detector"
OFF, PXMM, TOL = 235, 72.0, 3.0
fold, model, rids = sys.argv[1], sys.argv[2], sys.argv[3:]
MODE = "raw" if model.endswith("+raw") else "latent"; model = model.replace("+raw", "")
import os; REG = os.environ.get("BM_REG", "lat")      # +raw: the same analysis on the raw steady frames
def load(rid):
    z = np.load(f"{OUT}/runs/{rid}_{fold}_{model}_latent.npz", allow_pickle=False); c = np.load(f"{FR}/classified/{rid}.npz", allow_pickle=True)
    A = z["alpha"].astype(np.float32); comp = 1 - np.prod(1 - A, 0)
    # control: darkness of the RAW steady frame on the same 2x grid (1 - grey / lash-free background; background as bm_core's init)
    x0, x1, y0, y1 = z["lat_box"]; st = np.array(np.load(f"{FR}/windows/{rid}.npy", mmap_mode="r")[-1]).astype(np.float32)
    bgc = cv2.medianBlur(cv2.dilate(st.astype(np.uint8), np.ones((9, 9), np.uint8)), 21).astype(np.float32)
    dk = np.clip(1 - st / np.maximum(bgc, 1), 0, 1)[y0:y1, x0:x1]; dk = cv2.resize(dk, (A.shape[2], A.shape[1]), interpolation=cv2.INTER_CUBIC)
    comp_lat = comp
    if MODE == "raw": comp = dk / max(np.percentile(dk, 99), 1e-3)
    return dict(rid=rid, A=A, comp=comp, comp_lat=comp_lat, comp_raw=dk / max(np.percentile(dk, 99), 1e-3), box=z["lat_box"], depths=z["depths"], border=c["border_steady"].astype(np.float64), xmax=int(c["pupil_full"][0] - OFF - 250))
def to_lat(L, x, y):            # picture px -> 2x latent index (sample i at pic x0 - 0.25 + i/2)
    return (x - L["box"][0] + 0.25) * 2, (y - L["box"][2] + 0.25) * 2
def curve(L, xc, step=0.5):
    b = float(np.interp(xc, np.arange(1451), L["border"])); y = np.arange(b - 170, b + 5, step); return np.full(len(y), float(xc)), y
def sample(img, L, x, y):
    u, v = to_lat(L, x, y); return cv2.remap(img, u.astype(np.float32)[None], v.astype(np.float32)[None], cv2.INTER_LINEAR, borderValue=0)[0]
def arclen(x, y): return np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
def peaks(p, s):
    p = cv2.GaussianBlur(p.astype(np.float32)[None], (0, 0), 1.0)[0] if len(p) > 3 else p   # 0.5 px samples: sigma 0.5 px
    i, _ = find_peaks(p, height=0.2, prominence=0.12, distance=int(3 / 0.5)); return s[i]
def depth_resolved(L, x, y, s):
    pk = [(float(q), k) for k in range(len(L["A"])) for q in peaks(sample(L["A"][k], L, x, y), s)]; pk.sort(); used = [False] * len(pk); n = 0
    for i, (q, k) in enumerate(pk):
        if used[i]: continue
        used[i] = True; n += 1; grp = {k}
        for j in range(i + 1, len(pk)):
            if pk[j][0] - q > TOL: break
            if not used[j] and (pk[j][1] in grp or any(abs(pk[j][1] - g) == 1 for g in grp)): used[j] = True; grp.add(pk[j][1])
    return n
def det_strands(rid):
    p = f"{FR}/lashid/{rid}.npz"; z = np.load(p, allow_pickle=False); A = z["affine"].astype(np.float64)
    if float(z["ncc"]) < 0.4: return None, A, float(z["ncc"])
    d = json.load(open(f"{DET}/BN_f531_lashes.json")); S = []
    for l in d["lashes"] + d.get("lashes_defocused", []):
        if l.get("detector_cls", l["cls"]) not in ("lash", "lash_defocused") and l not in d.get("lashes_defocused", []): continue
        q = np.array(json.loads(l["points_picture_px"]) if isinstance(l["points_picture_px"], str) else l["points_picture_px"], float); S.append(q @ A[:, :2].T + A[:, 2])
    return S, A, float(z["ncc"])
def det_cross(S, L, xc, x, y, s):
    out = []
    for q in S:
        f = q[:, 0] - xc
        for i in np.where(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]:
            yc = q[i, 1] + (q[i + 1, 1] - q[i, 1]) * f[i] / (f[i] - f[i + 1])
            if y[0] <= yc <= y[-1]: out.append(float(np.interp(yc, y, s)))
    return np.sort(np.array(out))
def f1(a, b, tol=None):
    tol = TOL if tol is None else tol
    if not len(a) or not len(b): return 0.0
    m = 0; used = set()
    for q in a:
        j = np.argmin(np.abs(b - q))
        if abs(b[j] - q) <= tol and j not in used: used.add(j); m += 1
    return 2 * m / (len(a) + len(b))
RES = dict(fold=fold, model=model, method=__doc__, counts={}, repeat={})
Ls = {r: load(r) for r in rids}
for r, L in Ls.items():
    S, A, ncc = det_strands(r); RES["counts"][r] = {}
    tot = dict(lines=0, composite=0, depth_resolved=0, detector=0, det_hits=0, lat_hits=0)
    for o in range(20, L["xmax"] - 5, 20):
        x, y = curve(L, o); s = arclen(x, y)
        pc = peaks(sample(L["comp"], L, x, y), s); nd = depth_resolved(L, x, y, s)
        rec = dict(composite=len(pc), depth_resolved=nd)
        tot["lines"] += 1; tot["composite"] += len(pc); tot["depth_resolved"] += nd
        if S is not None:
            dc = det_cross(S, L, o, x, y, s); rec.update(detector=len(dc), detector_F1_vs_latent=f1(dc, pc)); tot["detector"] += len(dc)
            tot["det_hits"] += sum(1 for q in dc if len(pc) and np.min(np.abs(pc - q)) <= TOL); tot["lat_hits"] += sum(1 for q in pc if len(dc) and np.min(np.abs(dc - q)) <= TOL); tot["det_hits6"] = tot.get("det_hits6", 0) + sum(1 for q in dc if len(pc) and np.min(np.abs(pc - q)) <= 6)
        RES["counts"][r][int(o)] = rec
    tot["registration_ncc"] = ncc
    if S is not None: tot["detector_strands_found_by_latent"] = tot["det_hits"] / max(tot["detector"], 1); tot["detector_found_by_latent_6px"] = tot.get("det_hits6", 0) / max(tot["detector"], 1); tot["latent_peaks_on_detector"] = tot["lat_hits"] / max(tot["composite"], 1)
    RES["counts"][r]["total"] = tot; print(r, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in tot.items()}, flush=True)
# ---- repeatability between independently fitted reopenings
def reg(La, Lb):
    """affine (2x3, video px of a -> video px of b) by ECC on the composites at video resolution, band mask of a"""
    key = "comp_raw" if REG == "raw" else "comp_lat"          # registration on the latents (REG=lat) or on the raw steady frames (REG=raw)
    ca = cv2.resize(La[key], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA); cb = cv2.resize(Lb[key], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    ca = cv2.GaussianBlur(ca, (0, 0), 1.5); cb = cv2.GaussianBlur(cb, (0, 0), 1.5)
    H, W = 1080, 1451; Ia = np.zeros((H, W), np.float32); Ib = np.zeros((H, W), np.float32)
    xa0, _, ya0, _ = La["box"]; xb0, _, yb0, _ = Lb["box"]; Ia[ya0:ya0 + ca.shape[0], xa0:xa0 + ca.shape[1]] = ca; Ib[yb0:yb0 + cb.shape[0], xb0:xb0 + cb.shape[1]] = cb
    xm = (10 + min(La["xmax"], Lb["xmax"])) // 2; dy = float(Lb["border"][xm] - La["border"][xm])
    yy = np.arange(H)[:, None]; mask = ((yy > La["border"][None] - 110) & (yy < La["border"][None] + 5) & (np.arange(W)[None] < min(La["xmax"], Lb["xmax"]))).astype(np.uint8)
    Wm = np.array([[1, 0, 0], [0, 1, dy]], np.float32); best = (-1, Wm)
    # translation, then Euclidean, then affine; a candidate is accepted only if it stays near-rigid (scale 0.93-1.07, shear < 0.05,
    # rotation < 5 deg, translation within 40 px of the border offset): ECC on the dense latent texture can otherwise stretch wildly
    def sane(Wt):
        M2 = Wt[:, :2]; sv = np.linalg.svd(M2, compute_uv=False); rot = np.degrees(np.arctan2(M2[1, 0], M2[0, 0]))
        return sv.max() < 1.07 and sv.min() > 0.93 and abs(M2[0, 1] + M2[1, 0] - 0) < 0.12 and abs(rot) < 5 and abs(Wt[0, 2] - 0) < 60 and abs(Wt[1, 2] - dy) < 40
    for mode in (cv2.MOTION_TRANSLATION, cv2.MOTION_EUCLIDEAN, cv2.MOTION_AFFINE):
        try:
            init = np.array(Wm, np.float32)
            cc, Wt = cv2.findTransformECC(Ia, Ib, init, mode, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), mask, 5)
            if sane(Wt) and cc > best[0]: best = (cc, Wt); Wm = Wt
        except cv2.error: pass
    return best
for a, b in itertools.combinations(rids, 2):
    La, Lb = Ls[a], Ls[b]; cc, Wab = reg(La, Lb); rec = dict(ecc=float(cc), affine=Wab.tolist(), per_offset={})
    rng = np.random.default_rng(0)
    for o in range(20, min(La["xmax"], Lb["xmax"]) - 5, 20):
        x, y = curve(La, o); s = arclen(x, y); xb = Wab[0, 0] * x + Wab[0, 1] * y + Wab[0, 2]; yb = Wab[1, 0] * x + Wab[1, 1] * y + Wab[1, 2]
        ok = (xb >= 10) & (xb < Lb["xmax"]); x, y, s, xb, yb = x[ok], y[ok], s[ok], xb[ok], yb[ok]
        if len(x) < 100: continue
        ca_, cb_ = sample(La["comp"], La, x, y), sample(Lb["comp"], Lb, xb, yb)
        pa = peaks(ca_, s); pb = peaks(cb_, s); F = f1(pa, pb); span = s[-1] - s[0]
        sh_ = rng.integers(20, 120, 100) * rng.choice([-1, 1], 100)                      # profile correlation: real vs shifted (0.5 px samples)
        prof = dict(corr=float(np.corrcoef(ca_, cb_)[0, 1]), corr_shifted=float(np.mean([np.corrcoef(ca_, np.roll(cb_, k))[0, 1] for k in sh_])))
        sweep = {tl: (f1(pa, pb, tl), float(np.mean([f1(pa, np.sort((pb - s[0] + sh) % span + s[0]), tl) for sh in rng.uniform(10, 60, 100) * rng.choice([-1, 1], 100)]))) for tl in (2, 3, 4, 6)}
        ch = [f1(pa, np.sort((pb - s[0] + sh) % span + s[0])) for sh in rng.uniform(10, 60, 200) * rng.choice([-1, 1], 200)]
        # depth agreement of matched peaks: dominant layer at the peak
        def dom(L, xx, yy, ss, pk): return np.array([int(np.argmax([np.interp(q, ss, sample(L["A"][k], L, xx, yy)) for k in range(len(L["A"]))])) for q in pk])
        da, db = dom(La, x, y, s, pa), dom(Lb, xb, yb, s, pb); agree = []
        for i, q in enumerate(pa):
            j = np.argmin(np.abs(pb - q)) if len(pb) else None
            if j is not None and abs(pb[j] - q) <= TOL: agree.append(int(da[i] == db[j]))
        rec["per_offset"][o] = dict(prof=prof, sweep=sweep, n_a=len(pa), n_b=len(pb), F1=F, F1_chance_mean=float(np.mean(ch)), F1_chance_p95=float(np.percentile(ch, 95)), matched=len(agree), same_layer=float(np.mean(agree)) if agree else None,
                                    same_layer_chance=float(np.sum([np.mean(da == k) * np.mean(db == k) for k in range(4)])) if len(da) and len(db) else None)
    P = rec["per_offset"].values(); nm = sum(q["matched"] for q in P); na = sum(q["n_a"] for q in P); nb = sum(q["n_b"] for q in P)
    rec["total"] = dict(lines=len(rec["per_offset"]), n_a=na, n_b=nb, F1=2 * nm / max(na + nb, 1), F1_chance=float(np.mean([q["F1_chance_mean"] for q in P])) if P else None,
                        same_layer=float(np.nanmean([q["same_layer"] for q in P if q["same_layer"] is not None])) if nm else None,
                        same_layer_chance=float(np.nanmean([q["same_layer_chance"] for q in P if q["same_layer_chance"] is not None])) if P else None,
                        profile_corr=float(np.mean([q["prof"]["corr"] for q in P])), profile_corr_shifted=float(np.mean([q["prof"]["corr_shifted"] for q in P])),
                        F1_vs_tol={tl: [float(np.mean([q["sweep"][tl][0] for q in P])), float(np.mean([q["sweep"][tl][1] for q in P]))] for tl in (2, 3, 4, 6)})
    # registration consistency: my latent-latent ECC map vs fullrec's independent lashid affines (f531 -> each steady), where both exist
    Sa, Aa, na_ = det_strands(a); Sb, Ab, nb_ = det_strands(b)
    if Sa is not None and Sb is not None:
        H = lambda M_: np.r_[np.asarray(M_, float), [[0, 0, 1]]]; Ml = (H(Ab) @ np.linalg.inv(H(Aa)))[:2]
        xs_, ys_ = np.meshgrid(np.arange(20, min(La["xmax"], Lb["xmax"]), 20), [0.0]); ys_ = np.interp(xs_, np.arange(1451), La["border"]) - 80
        P0 = np.c_[xs_.ravel(), ys_.ravel()]; d_ = np.linalg.norm(P0 @ Wab[:, :2].T + Wab[:, 2] - (P0 @ Ml[:, :2].T + Ml[:, 2]), axis=1)
        rec["total"]["ecc_vs_lashid_px_median"] = float(np.median(d_))
    print(a, b, "ecc %.3f" % cc, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec["total"].items()}, flush=True)
    RES["repeat"][f"{a}-{b}"] = rec
json.dump(RES, open(f"{OUT}/strands_{fold}_{model}{'_RAWCONTROL' if MODE == 'raw' else ''}_reg{REG}.json", "w"), indent=1)
