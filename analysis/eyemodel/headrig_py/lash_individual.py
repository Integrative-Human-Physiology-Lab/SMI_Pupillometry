"""INDIVIDUAL measured lashes (2026-12-22, Valentin: 'everyone has different lashes ... not all lashes are equal even for the same
eye'). For every measured lash detection (LASH_MATCH/depth/BN_lashes_3d.json: picture px + rig xyz per point) the blur-invariant
dip area (blur.lash_profile) is measured on the REAL frame converted to LINEAR light ((grey - pupil black)^(1/gamma), normalised),
frames read sequentially from the full-width clip (picture = video columns 235..1686, sensor defects filled). Per point
opaque-equivalent width = area_px x distance / f_px (mm); per lash: root width = median of the first third of its points, tip
width = median of the last third. NOTE: the hair (2-4 px) is narrower than the blur (sigma 5-6 px), so one dip measures only
the PRODUCT width x opacity, w (1 - T): that product is what both the camera and the lash's shadow see, so it is used as the
width of an opaque lash (transmit 0); w and T separately are not measurable from these frames.
LINKING: detections of the same physical lash in different frames (moved rigidly with the lash line, strip A translation;
root within 0.4 mm) form ONE individual; its widths = the medians over its detections; its 3D shape stays per detection (the
lash pose in each frame). Writes the per-individual table and the job lash files for the requested target frames (own +
linked neighbours, measured only). usage: lash_individual.py strip_frames.json targets(comma) gamma out_prefix"""
import sys, json, numpy as np, cv2
sys.path.insert(0, "D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/code"); import blur
sf, tg, gam, outp = sys.argv[1], [int(v) for v in sys.argv[2].split(",")], float(sys.argv[3]), sys.argv[4]
A = json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/BN_lashes_3d.json")); C = np.array(A["meta"]["camera"]["C"]); F = A["meta"]["camera"]["f_px"]
JV2 = {l["id"]: l for l in json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/BN_lashes_3d_for_job.json"))["lashes"]}
CLIP = "D:/Komisaruk_Lab/Iris Study/TASK_CLIPS/BN_070622/BN_070622_LEFT_V0215_20780207_165810_06_L_Scratch.mp4"; X0, X1 = 235, 1686
CAL = "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/_cache/calib_LEFT_BN_070622V0215_20780207_165810_mp4_49380.npz"
zc = np.load(CAL, allow_pickle=False); dd = np.r_[zc["hot"], zc["dead"]].astype(int); dd = dd[(dd[:, 1] >= X0) & (dd[:, 1] < X1)]
DEF = np.zeros((1080, X1 - X0), np.uint8); DEF[dd[:, 0], dd[:, 1] - X0] = 1; DEF = cv2.dilate(DEF, np.ones((13, 13), np.uint8))
def fill(g):
    w = (1 - DEF).astype(np.float32); gf = g.astype(np.float32); num = cv2.GaussianBlur(gf * w, (0, 0), 4); den = cv2.GaussianBlur(w, (0, 0), 4); out = gf.copy(); m = DEF > 0; out[m] = num[m] / np.maximum(den[m], 1e-3); return out
want = sorted(int(k) for k in A["frames"]); Fr = {}; cap = cv2.VideoCapture(CLIP); i = 0
while i <= max(want):
    ok, im = cap.read()
    if not ok: break
    if i in want: Fr[i] = fill(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[:, X0:X1])
    i += 1
cap.release()
det = {}   # id -> dict(frame, root, w0, w1, n)
for fk, fd in A["frames"].items():
    f = int(fk); R = Fr[f]; cx, cy = fd["pupil_px"][:2]; blk = float(np.median(R[int(cy) - 40:int(cy) + 40, int(cx) - 40:int(cx) + 40]))
    E = np.clip(R - blk, 0.5, None); E = E / np.percentile(E, 99.5); Li = np.clip(E, 0, 1.2) ** (1 / gam) * 200
    for l in fd["lashes"]:
        if not l.get("rooted") or l["id"] not in JV2: continue
        q = np.array([p["px"] for p in l["points"]]); xyz = np.array([p["xyz_mm"] for p in l["points"]]); w = []
        for k in range(1, len(q) - 1):
            t = q[k + 1] - q[k - 1]; n = np.linalg.norm(t)
            if n < 1e-6: continue
            p = blur.lash_profile(Li, q[k], t / n)
            w.append(p["area_px"] * np.linalg.norm(xyz[k] - C) / F if (p and p["snr"] > 3 and 0.3 < p["area_px"] < 25) else np.nan)
        w = np.array(w); m = len(w) // 3 or 1; w0, w1 = np.nanmedian(w[:m]) if np.isfinite(w[:m]).any() else np.nan, np.nanmedian(w[-m:]) if np.isfinite(w[-m:]).any() else np.nan
        det[l["id"]] = dict(frame=f, root=np.array(l["root_xyz_mm"]), w0=float(w0), w1=float(w1), n=int(np.isfinite(w).sum()))
# link detections into individuals: per pair of frames with strips, translate by the lash-line shift; union-find on roots < 0.4 mm
ST = {f["frame"]: np.array(f["stripRig"]) for f in json.load(open(sf))}; ids = list(det); par = {i: i for i in ids}
def find(a):
    while par[a] != a: par[a] = par[par[a]]; a = par[a]
    return a
for s in ST:
    for t in ST:
        if s >= t: continue
        d = np.median(ST[t][:, 4:7] - ST[s][:, 4:7], axis=0)
        S_ = [i for i in ids if det[i]["frame"] == s]; T_ = [i for i in ids if det[i]["frame"] == t]
        for a in S_:
            dist = [np.linalg.norm(det[a]["root"] + d - det[b]["root"]) for b in T_]
            if dist and min(dist) < 0.4: par[find(a)] = find(T_[int(np.argmin(dist))])
groups = {}
for i in ids: groups.setdefault(find(i), []).append(i)
ind = {}
for g, mem in groups.items():
    w0 = np.nanmedian([det[i]["w0"] for i in mem]); w1 = np.nanmedian([det[i]["w1"] for i in mem]); ind[g] = dict(members=mem, w0=float(w0), w1=float(w1), n_det=len(mem))
allw = np.array([v["w0"] for v in ind.values()]); fallback0 = float(np.nanmedian(allw)); fallback1 = float(np.nanmedian([v["w1"] for v in ind.values()]))
print(f"gamma {gam}: {len(det)} detections -> {len(ind)} individuals ({sum(1 for v in ind.values() if v['n_det'] > 1)} seen in > 1 frame); root width median {fallback0:.3f} mm (q10 {np.nanpercentile(allw, 10):.3f}, q90 {np.nanpercentile(allw, 90):.3f}), tip median {fallback1:.3f}")
json.dump(dict(gamma=gam, note="width = opaque-equivalent w(1-T) in LINEAR light; one parameter set per physical lash", individuals={g: dict(v, members=v["members"]) for g, v in ind.items()}), open(outp + "_individuals.json", "w"), indent=1)
of = {i: find(i) for i in ids}; L = json.load(open("D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN/margin_fix/lashes70v2_job.json"))["lashes"]
def W_(i):
    v = ind[of[i]]; return (v["w0"] if np.isfinite(v["w0"]) else fallback0), (v["w1"] if np.isfinite(v["w1"]) else fallback1)
out = []
for t in tg:   # own detections + linked/unlinked neighbours moved with the lash line; ONE detection per individual
    have = set()
    for l in L:
        if l["frame"] == t and l["id"] in of: w0, w1 = W_(l["id"]); out.append(dict(l, width=w0, widthTip=w1, individual=of[l["id"]])); have.add(of[l["id"]])
    for s in sorted(ST):
        if s == t: continue
        d = np.median(ST[t][:, 4:7] - ST[s][:, 4:7], axis=0)
        for l in L:
            if l["frame"] != s or l["id"] not in of or of[l["id"]] in have: continue
            r = np.array([l["x"][0], l["y"][0], l["z"][0]]) + d
            if any(np.linalg.norm(r - np.array([o["x"][0], o["y"][0], o["z"][0]])) < 0.4 for o in out if o["frame"] == t): have.add(of[l["id"]]); continue
            w0, w1 = W_(l["id"]); have.add(of[l["id"]])
            out.append(dict(frame=t, id=f"{l['id']}_to{t}", individual=of[l["id"]], x=(np.array(l["x"]) + d[0]).tolist(), y=(np.array(l["y"]) + d[1]).tolist(), z=(np.array(l["z"]) + d[2]).tolist(), width=w0, widthTip=w1, transmit=0.0))
    print(f"  f{t}: {sum(1 for o in out if o['frame'] == t)} lashes (individuals)")
json.dump(dict(space="rig", source=f"lash_individual.py gamma {gam}: measured individuals, per-lash linear-light widths, linked across frames", lashes=out), open(outp + "_job.json", "w"))
