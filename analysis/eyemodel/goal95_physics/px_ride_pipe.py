"""the study's own analyze() on the 498 scored samples of BN_070622 LEFT: what survives its rejection, and the error left.  modes: grab (single raw frames) | run | plant | report.  Run with the repo .venv (pupil_detectors, PyQt5)."""
from px_ride_fit import *
from mc2_grab import PARTS
OFFX = DA.OFF; PAR = dict(dark_off=25, glint_th=200, glare_pad=28, lid_mode="margin", flatten=False, boundary="gradient", spike_px=6.0, lid_band=6.0, min_conf=0.55, center="detector", limbus=False)
_G = {}
def gui():
    if not _G: f = AN + "/iris_inspect_qt.py"; _G.update({"__file__": f, "__name__": "x"}); sys.path.insert(0, AN); exec(compile(open(f, encoding="utf-8").read().split("if __name__")[0], f, "exec"), _G)
    return _G
def newdet(): from pupil_detectors import Detector2D; return Detector2D(properties={"pupil_size_min": 20, "pupil_size_max": 250})
def defects(g, off):
    z = np.load(DA.CAL[0 if g < DA.PART0_N else 1]); D = np.vstack([z["hot"].reshape(-1, 2), z["dead"].reshape(-1, 2)]).astype(int); return D - [0, off]
def grab():
    Z, st = load(); G = sorted(int(Z["g"][k]) for s in st for k in s); S = set(G); A = np.lib.format.open_memmap(DAT + f"ride_raw{TAG}.npy", "w+", np.uint8, (len(G), H, 1920)); n = 0; f = 0
    for p in PARTS:
        cap = cv2.VideoCapture(p); f = 0 if p == PARTS[0] else DA.PART0_N
        while f <= G[-1] and cap.grab():
            if f in S: im = cap.retrieve()[1]; A[n] = im[:, :, 1]; assert G[n] == f; n += 1
            f += 1
        cap.release()
    np.save(DAT + f"ride_raw_g{TAG}.npy", G); print("raw frames", n, len(G))
def prof(pts, miss, c): return gui()["radius_profile"](np.degrees(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])) % 360, np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]), miss)
class Run:
    """one stream of pictures through analyze(), detector state and last ellipse carried as in the batch"""
    def __init__(s): s.det, s.prev, s.n = newdet(), None, 0
    def __call__(s, u, D):
        for _ in range(8 if s.n == 0 else 1): o = gui()["analyze"](u, s.det, **PAR, compare=True, prev_el=s.prev, defects=D, defect_pad=6, lower="off")
        s.n += 1
        if o.get("ok") and o.get("ellipse") is not None: s.prev = o["ellipse"]
        return o
def pack(o, off, c):
    """-> per method: profile about c (picture px), nc and coverage as the pipeline gives them; None if rejected"""
    if not o.get("ok"): return None
    r = {}
    for m in (o, o.get("alt") or {}):
        if m.get("prof") is None: continue
        r[m["method"]] = dict(p=prof(m["pts"] - [off, 0], m["miss"], c), own=m["prof"], nc=float(m["nc"]), cov=float(m["cov"]))
    r["c"] = (o["cx"] - off, o["cy"]); return r
def strand(j):
    s, b = j; Z, st = load(); A = np.load(DAT + f"ride_raw{TAG}.npy", mmap_mode="r"); GG = {int(g): i for i, g in enumerate(np.load(DAT + f"ride_raw_g{TAG}.npy"))}; R = {n: Run() for n in ("avg", "avg_corr", "raw", "raw_corr")}; out = []
    for k in s:
        im = pic_of(Z, k); g = int(Z["g"][k]); S = smap(Z, k, b); fl = float(np.mean(Z["inner"][k])); w = np.asarray(A[GG[g]]).copy(); wf = w.astype(np.float32); wc = wf.copy(); x = wf[:, OFFX:OFFX + W]; wc[:, OFFX:OFFX + W] = correct(x, S, float(np.median(x[int(Z["c"][k][1]) - 60:int(Z["c"][k][1]) + 60, int(Z["c"][k][0]) - 60:int(Z["c"][k][0]) + 60]))); hot = wf > 195; wc[hot] = wf[hot]; ic = correct(im, S, fl); ic = np.where(im > 195, im, ic); d = dict(k=int(k), g=g, gap=float(Z["gap"][k])); c = None
        for n, P, off in (("avg", im, 0), ("avg_corr", ic, 0), ("raw", w, OFFX), ("raw_corr", wc, OFFX)):
            o = R[n](u8(np.round(P)), defects(g, 0 if off else OFFX)); c0 = (o["cx"] - off, o["cy"]) if o.get("ok") and n in ("avg", "raw") else c; c = c0 if c0 is not None else tuple(Z["c"][k]); d[n] = pack(o, off, c)
        out.append(d)
    return out
def run():
    Z, st = load(); F = np.load(DAT + f"ride_fit{TAG}.npz"); t0 = time.time(); R = pmap(strand, [((s, F["B"][F["fold"][t]]),) for t, s in enumerate(st)]); np.save(DAT + f"ride_pipe{TAG}.npy", np.array([d for r in R for d in r], object), allow_pickle=True); print("done %.0fs" % (time.time() - t0)); report()
def k2(p): h = harm(p, np.ones(360, bool), 4); return h[3:5]
def ddeg(a, b): d = (np.degrees(np.arctan2(a[1], a[0]) - np.arctan2(b[1], b[0])) / 2) % 180; return d if d < 90 else d - 180
BINS = ((15, 45), (45, 60), (60, 80), (80, 120), (120, 400), (0, 999))
def line_(T, keys): return {k: (round(float(np.nanmedian([t[k] for t in T])), 3) if len(T) else None) for k in keys}
def report():
    D = list(np.load(DAT + f"ride_pipe{TAG}.npy", allow_pickle=True)); out = {}
    for src in ("avg", "raw"):
        T = []; rej = 0
        for d in D:
            a, b = d[src], d[src + "_corr"]
            if a is None or b is None or "intensity" not in a or "gradient" not in a or "intensity" not in b: rej += 1; continue
            t = dict(gap=d["gap"], g=d["g"]); h = harm(a["gradient"]["p"], np.ones(360, bool), 4); x = TH + np.pi / 360; ref = np.stack([np.ones(360)] + [f(j * x) for j in range(1, 5) for f in (np.cos, np.sin)], 1) @ h; e = a["intensity"]["p"] - ref; e -= np.nanmedian(e); t["esc"] = int(np.nansum(e > 5)); q = (a["intensity"]["p"] - b["intensity"]["p"]).reshape(36, 10); v = np.isfinite(q).sum(1) >= 4; sb = np.where(v, np.nanmedian(q, 1), np.nan); t["shift_bins"] = int(np.nansum(np.abs(sb) > .5)); t["max_shift"] = float(np.nanmax(np.abs(sb))) if v.any() else np.nan; t["upper"] = float(np.nanmedian(sb[24:30])) if v[24:30].any() else np.nan
            for m in ("gradient", "intensity"):
                p, r = a[m], b[m]; ka, kb = k2(p["own"]), k2(r["own"]); t[m + "_dnc"] = p["nc"] - r["nc"]; t[m + "_nc"] = p["nc"]; t[m + "_dk2"] = float(np.hypot(*(ka - kb))); t[m + "_dc2"] = float(ka[0] - kb[0]); t[m + "_daxis"] = abs(ddeg(ka, kb)) if min(np.hypot(*ka), np.hypot(*kb)) > 1 else np.nan; t[m + "_cov"] = p["cov"]; t[m + "_dcov"] = p["cov"] - r["cov"]
            T.append(t)
        o = {}; keys = [k for k in T[0] if k not in ("gap", "g")]
        for lo, hi in BINS:
            U = [t for t in T if lo <= t["gap"] < hi]
            if U: o[f"{lo}-{hi}"] = dict(n=len(U), frames_escaped=int(sum(t["esc"] > 0 for t in U)), frames_shift_gt_half=int(sum(t["shift_bins"] > 0 for t in U)), frames_nc_err_gt_0p1=dict(gradient=int(sum(abs(t["gradient_dnc"]) > .1 for t in U)), intensity=int(sum(abs(t["intensity_dnc"]) > .1 for t in U))), **line_(U, keys))
        out[src] = dict(rejected=rej, bins=o); print("==", src, "pictures, rejected", rej); [print(k, json.dumps(v)) for k, v in o.items()]
    json.dump(out, open(OUT + f"ride_pipe{TAG}.json", "w"), indent=1)
def plant_pipe(j):
    """planted outline + the real lid, lashes and glints of the sample, through analyze()"""
    s, q, bs, seed = j; Z, st = load()
    V = plant_pics(Z, s, q, bs, seed); k = s[q]; im = pic_of(Z, k); y = np.arange(H)[:, None]; lid = np.interp(np.arange(W), np.arange(Z["lid"].shape[1]) * 4., Z["lid"][k])[None]; u = u8(np.round(im)); m = (y < lid + 6) | (cv2.dilate((u > 200).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0); m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.); D = defects(int(Z["g"][k]), OFFX)[:0]; r = dict(k=int(k), gap=float(Z["gap"][k])); c = tuple(Z["c"][k])
    e0 = (c, tuple(2 * np.array(Z["ab"][k])), float(np.degrees(Z["ang"][k])))
    for n in ("none", "real", "real_corr"): R_ = Run(); R_.prev = e0; r[n] = pack(R_(u8(np.round(V[n] * (1 - m) + im * m)), D), 0, c)
    r["truth"] = V["truth"]
    if seed == 0: r["pic"] = [u8(V[n] * (1 - m) + im * m) for n in ("none", "real", "real_corr")] + [u8(im)]
    return r
def plant():
    Z, st = load(); F = np.load(DAT + f"ride_fit{TAG}.npz"); J = []
    for t, s in enumerate(st):
        o = np.argsort(Z["gap"][s]); BH = F["BH"][F["fold"][t]]
        for q in np.unique(o[np.linspace(0, len(s) - 1, 5).round().astype(int)]): J.append(((s, int(q), (BH[len(J) % 2], BH[1 - len(J) % 2]), len(J)),))
    if DEV: J = J[:8]
    t0 = time.time(); R = pmap(plant_pipe, J); print("planted", len(R), "%.0fs" % (time.time() - t0)); T = []; rej = 0; cv2.imwrite(OUT + f"tmp/ride_plant_pipe{TAG}.png", np.hstack([a[::2, 100:1100:2] for a in R[0]["pic"]])); x = TH + np.pi / 360
    for r in R:
        if any(r[n] is None or "intensity" not in r[n] or "gradient" not in r[n] for n in ("none", "real", "real_corr")): rej += 1; continue
        t = dict(gap=r["gap"]); tr = r["truth"]; t["true_nc"] = 100 * tr.std() / tr.mean(); kt = harm(tr, np.ones(360, bool), 4)[3:5]
        for m in ("gradient", "intensity"):
            t[m + "_nc_unshaded_minus_true"] = r["none"][m]["nc"] - t["true_nc"]
            for n in ("real", "real_corr"):
                a, b = r[n][m], r["none"][m]; e = a["p"] - b["p"]; ka, kb = k2(a["own"]), k2(b["own"]); g = f"{m}_{n}"; t[g + "_dnc"] = a["nc"] - b["nc"]; t[g + "_dk2"] = float(np.hypot(*(ka - kb))); t[g + "_dc2"] = float(ka[0] - kb[0]); t[g + "_axis"] = abs(ddeg(ka, kb)) if min(np.hypot(*ka), np.hypot(*kb)) > 1 else np.nan; t[g + "_upper"] = float(np.nanmedian(e[240:300])) if np.isfinite(e[240:300]).sum() > 8 else np.nan; t[g + "_esc"] = float(np.nansum(e > 5)); t[g + "_dcov"] = a["cov"] - b["cov"]
        T.append(t)
    out = dict(rejected=rej)
    for lo, hi in BINS:
        U = [t for t in T if lo <= t["gap"] < hi]
        if U: out[f"{lo}-{hi}"] = dict(n=len(U), escaped=int(sum(t["intensity_real_esc"] > 0 for t in U)), **line_(U, [k for k in U[0] if k != "gap" and not k.endswith("_esc")])); print(lo, hi, json.dumps(out[f"{lo}-{hi}"]))
    print("rejected", rej); json.dump(out, open(OUT + f"ride_pipe_plant{TAG}.json", "w"), indent=1)
if __name__ == "__main__": {"grab": grab, "run": run, "plant": plant, "report": report}[sys.argv[1]]()
