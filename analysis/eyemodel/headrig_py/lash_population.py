"""FULL upper-lash population per frame (2026-12-22) = the MEASURED 3D lashes (LASH_MATCH/depth, kept exactly as measured) +
SYNTHETIC lashes filling the gaps at real density, so the shadow test is not limited to the 16-26 detected lashes per frame.
Synthetic lash parameters are drawn as WHOLE per-lash vectors (length L, take-off sagittal angle th0, tip sagittal angle th1,
yaw psi, root / tip diameter) from the measured lashes of the same segment (temporal / central / nasal by root x, the depth
agent's rule s = (x_root - cx) / (1.3 x 391 px), thirds), computed with the depth agent's own definitions (stats_of in
lash_depth_report.py: sagittal angle 0 = straight up, 90 = toward the camera; yaw = nasal lean of the root->tip chord;
NASAL = -x for the LEFT eye) from the SAME lash file as the measured lashes (so focus 70 and 71 each use their own statistics).
Shape: the sagittal angle varies linearly with arc length from th0 to th1 (uniform curl), the direction is tilted toward nasal by
psi (the chord's lateral angle = psi). Roots on the strip's ANTERIOR edge A (the lash line; frames.json stripRig of a job with the
same borders and camera), placed in the gaps: count per job segment = density (5, 6, 6.5, 6, 5 lashes / mm, temporal -> nasal,
image left -> right) x lash-line length - measured roots there; each new root at least 0.5 / density mm from every root.
usage: lash_population.py measured_job.json strip_frames.json job_input.json out.json [seed] [curl mean,sd,lo,hi]"""
import sys, json, numpy as np
mj, sf, ij, outp = sys.argv[1:5]; rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 5)
CURL = [float(v) for v in sys.argv[6].split(",")] if len(sys.argv) > 6 else None   # mean,sd,lo,hi (deg, sagittal tip - takeoff; negative = UPWARD): anatomical upward-curl prior for SYNTHETIC lashes, used when the image cannot resolve curl (depth v2: +5 +- 13 deg)
UP, FWD, NASAL = np.array([0, 1.0, 0]), np.array([0, 0, -1.0]), np.array([-1.0, 0, 0]); R = 391.0; DENS = [5, 6, 6.5, 6, 5]
M = json.load(open(mj)); FR = {f["frame"]: f for f in json.load(open(sf))}
JI = json.load(open(ij)); LID = {}
for f in JI["frames"]:   # pupil-blob centre (segment rule) and the border / lower lid (image constraint) from the job input
    if f["frame"] in FR: FR[f["frame"]]["blobX"] = f.get("blobX", f["pupilX"]); LID[f["frame"]] = dict(lidX=f["lidX"], lidY=f["lidY"], lowerLidY=JI.get("lowerLidY", 900))
def sag(v): return float(np.degrees(np.arctan2(v @ FWD, v @ UP)))
def stats_of(P3):   # = lash_depth_report.stats_of
    seg = np.diff(P3, axis=0); L = float(np.linalg.norm(seg, axis=1).sum()); cum = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    if L < 0.3: return None
    def dir_at(a, b):
        i0 = np.searchsorted(cum, a); i1 = min(np.searchsorted(cum, b), len(P3) - 1); v = P3[i1] - P3[min(i0, i1 - 1)] if i1 > 0 else seg[0]; return v / (np.linalg.norm(v) + 1e-9)
    t0 = dir_at(0, min(1.0, L / 2)); t1 = dir_at(max(L - min(1.0, L / 2), 0), L); ch = P3[-1] - P3[0]
    return dict(L=L, th0=sag(t0), th1=sag(t1), psi=float(np.degrees(np.arctan2(ch @ NASAL, np.hypot(ch @ UP, ch @ FWD)))))
def cam_of(fr):
    c = fr["cam"]; F = 540.0 / np.tan(np.radians(c["vfov"]) / 2); return np.array(c["pos"]), np.array(c["fwd"]), np.array(c["up"]), np.array(c["right"]), F
def pic(P, cam):
    C, Fw, Up, Rt, F = cam; v = P - C; z = v @ Fw; sx = 1451 / 2 + F * (v @ Rt) / z; return 1451 - 1 - sx
def picxy(P, cam):
    C, Fw, Up, Rt, F = cam; v = np.atleast_2d(P) - C; z = v @ Fw; sx = 1451 / 2 + F * (v @ Rt) / z; sy = 540 + F * (v @ Up) / z; return 1451 - 1 - sx, 1080 - sy
LMAX = 14.0   # anatomical hard cap (upper lashes 8-12 mm); measured lengths > 18 mm are tip / depth errors (sent back to the depth agent)
def seg3(x, cx): s = (x - cx) / (1.3 * R); return 0 if s < -1 / 3 else (2 if s > 1 / 3 else 1)
# 1. per-lash parameter vectors pooled over ALL measured frames (one fixed camera for the clip: aimed once) per 3-segment
CAM0 = cam_of(next(iter(FR.values())))
PUP = {int(k): v["pupil_px"][0] for k, v in json.load(open("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/depth/BN_lashes_3d.json"))["frames"].items()}
pool = {0: [], 1: [], 2: []}; meas = {}
for l in M["lashes"]:
    f = l["frame"]; P = np.stack([l["x"], l["y"], l["z"]], 1); meas.setdefault(f, []).append(l)
    st = stats_of(P)
    if st is None or st["L"] > LMAX: continue   # synthetic draws only from anatomically plausible lashes (the measured lash itself is kept as measured)
    x = pic(P[0], CAM0); st.update(w0=l["width"], w1=l["widthTip"]); pool[seg3(x, PUP.get(f, 563.0))].append(st)
print("pool sizes", {k: len(v) for k, v in pool.items()}, "medians L/th0/th1/psi:", {k: [round(float(np.median([s[q] for s in v])), 1) for q in ("L", "th0", "th1", "psi")] for k, v in pool.items() if v})
def build(st, A0, n_steps=16):
    L, th0, th1, psi = st["L"], np.radians(st["th0"]), np.radians(st["th1"]), np.radians(st["psi"]); P = [A0.copy()]; p = A0.copy()
    for i in range(n_steps):
        th = th0 + (th1 - th0) * (i + 0.5) / n_steps; ds = np.cos(th) * UP + np.sin(th) * FWD; d = np.cos(psi) * ds + np.sin(psi) * NASAL; p = p + d * L / n_steps; P.append(p.copy())
    return np.array(P)
out = []; report = {}
for f, fr in FR.items():
    S = np.array(fr["stripRig"]); xs, A = S[:, 0], S[:, 4:7]; cx = fr.get("blobX", 563.0)
    # densified lash line, arc length
    t = np.linspace(0, len(A) - 1, 400); Ad = np.stack([np.interp(t, np.arange(len(A)), A[:, k]) for k in range(3)], 1); xd = np.interp(t, np.arange(len(A)), xs)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Ad, axis=0), axis=1))]
    roots = []   # arc positions of measured roots
    for l in meas.get(f, []):
        r0 = np.array([l["x"][0], l["y"][0], l["z"][0]]); roots.append(float(s[np.argmin(np.linalg.norm(Ad - r0, axis=1))])); out.append(dict(l, frame=f, id=l["id"]))
    lxs, lys = np.array(LID[f]["lidX"]), np.array(LID[f]["lidY"]); lx0, lx1 = lxs.min(), lxs.max(); low = LID[f].get("lowerLidY", 900); rejected = nofit = 0
    nm = len(roots); seg5 = np.clip(((xd - xd.min()) / (xd.max() - xd.min()) * 5).astype(int), 0, 4); added = 0
    for k in range(5):
        idx = np.where(seg5 == k)[0]; s0, s1 = s[idx[0]], s[idx[-1]]; want = int(round(DENS[k] * (s1 - s0))); have = sum(1 for r in roots if s0 <= r <= s1); dmin = 0.5 / DENS[k]
        for _ in range(max(0, want - have)):
            for _try in range(200):
                q = rng.uniform(s0, s1)
                if all(abs(q - r) >= dmin for r in roots): break
            else: continue
            roots.append(q); A0 = np.array([np.interp(q, s, Ad[:, j]) for j in range(3)]); x0 = float(np.interp(q, s, xd))
            pl = pool[seg3(x0, cx)] or pool[1]; P = None
            for _d in range(50):   # IMAGE constraint: the real frame shows no lash over the visible eye below the border -> redraw
                st = dict(pl[rng.integers(len(pl))])
                if CURL: st["th1"] = st["th0"] + float(np.clip(rng.normal(CURL[0], CURL[1]), CURL[2], CURL[3]))
                Pc = build(st, A0); px_, py_ = picxy(Pc[1:], CAM0)
                inside = (px_ > lx0) & (px_ < lx1) & (py_ > np.interp(px_, lxs, lys) + 3) & (py_ < low)
                if not inside.any(): P = Pc; break
                rejected += 1
            if P is None: nofit += 1; continue
            out.append(dict(frame=f, id=f"f{f}_syn{added:03d}", x=P[:, 0].tolist(), y=P[:, 1].tolist(), z=P[:, 2].tolist(), width=st["w0"], widthTip=st["w1"], transmit=0.0)); added += 1
    report[f] = dict(lash_line_mm=float(s[-1]), measured=nm, synthetic=added, total=nm + added, draws_rejected_over_eye=rejected, roots_without_fit=nofit)
    print(f"f{f}: lash line {s[-1]:.1f} mm, measured {nm}, synthetic {added}, total {nm + added} ({(nm + added) / s[-1]:.2f} / mm); draws rejected (over the eye) {rejected}, roots left empty {nofit}")
json.dump(dict(space="rig", source=f"lash_population.py: measured {mj} + synthetic (segment draws)", lashes=out, report=report), open(outp, "w"))
