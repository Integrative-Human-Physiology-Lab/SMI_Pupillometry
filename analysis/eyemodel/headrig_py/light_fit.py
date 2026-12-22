"""Inverse lighting by linear superposition (2026-12-22). Basis: one path-traced LINEAR image per candidate source (basis_input.py),
per frame. Target: the REAL frame converted to linear light, (grey - black)^(1/gamma) (black 14; camera gamma 0.30 and 0.45 =
the bracket from the photon-transfer test), area-averaged to the render size. Fit regions (Valentin 2026-12-22: shadows and
reflections ONLY, the glints are NOT used here):
  S  image-right sclera under the border: x > cx + 250 px, border + 3 .. border + 120 px, outside the limbus ring (r > 446 px):
     the smooth intensity AND its high-pass (minus a Gaussian blur, sigma 4 px at render size) = the lash-shadow streaks
  C  lash corneal-reflection zone: the upper half of the pupil disc (r < r_pupil - 8 px), where the cornea mirrors the lit lid and
     the lashes; specular pixels (real > 200 grey: glints, tear-film highlights) excluded
Each region's rows are normalised (pixel count, target scale). Weights w >= 0, L1 penalty (sparsity), solved by projected
coordinate descent; lambda chosen as the largest value whose fit is within 5 % of the NNLS residual. Reports the sources that
carry weight (label, rig-frame position), the per-region explained variance (smooth / streak high-pass / reflection), residual maps.
usage: light_fit.py basis_dir input.json sources.json frames(comma) gamma out_prefix"""
import sys, os, json, numpy as np, cv2
bd, ij, sj, frs, gam, outp = sys.argv[1], sys.argv[2], sys.argv[3], [int(v) for v in sys.argv[4].split(",")], float(sys.argv[5]), sys.argv[6]
J = json.load(open(ij)); S = json.load(open(sj)); lab = S["labels"]; pos = np.array(S["pos_rig_mm"]); W, H = J["width"], J["height"]; NB = len(lab)
FR = {f["frame"]: f for f in J["frames"]}; B = "D:/Komisaruk_Lab/Iris Study/UNITY_RENDERS/lash3d/BN"; sx, sy = W / 1451, H / 1080
def real(f):
    if os.environ.get("SHADOWQ") and os.path.exists(f"{os.environ['SHADOWQ']}/shadowq_f{f}_frame.npy"): return np.load(f"{os.environ['SHADOWQ']}/shadowq_f{f}_frame.npy")   # full-width video frame
    return real0(f)
def real0(f):
    if f == 531: return cv2.imread("D:/Komisaruk_Lab/Iris Study/LASH_MATCH/BN_f531_raw_frame.png", 0).astype(np.float32)
    z = np.load(f"{B}/frames/f{f:05d}.npz", allow_pickle=False); g = z["gray"].astype(np.float32); x0, y0 = z["crop"][:2]
    full = np.full((1080, 1451), np.nan, np.float32); full[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:1080 - y0, :1451 - x0]; return full
def basis(f, i): a = np.fromfile(f"{bd}/seed00/f{f:05d}_B{i:03d}.f32", np.float32).reshape(H, W); return a[::-1, ::-1].copy()
def hp(a): return a - cv2.GaussianBlur(a, (0, 0), 4)
rows_A, rows_b, meta = [], [], []
for f in frs:
    fr = FR[f]; R = real(f); valid = np.isfinite(R); g8 = np.nan_to_num(R, nan=128).astype(np.uint8)
    m = (cv2.GaussianBlur(g8, (9, 9), 0) < 45).astype(np.uint8); n, labm, st, cen = cv2.connectedComponentsWithStats(m); k = 1 + np.argmax(st[1:, 4]); (cx, cy), rp = cen[k], np.sqrt(st[k, 4] / np.pi)
    glint = np.nan_to_num(R, nan=0) > 200   # glints AND wet specular highlights (in linear light they would dominate the squared error)
    Y = np.clip(np.nan_to_num(R, nan=14) - 14.0, 0, None) ** (1 / gam); Y = cv2.resize(Y, (W, H), interpolation=cv2.INTER_AREA)
    yy, xx = np.mgrid[0:1080, 0:1451]; bord = np.interp(xx, fr["lidX"], fr["lidY"]); rr = np.hypot(xx - cx, yy - cy)
    mS = valid & (xx > cx + 250) & (xx < max(fr["lidX"]) - 10) & (yy > bord + 3) & (yy < bord + 120) & (rr > 446) & ~cv2.dilate(glint.astype(np.uint8), np.ones((9, 9))).astype(bool)
    mC = valid & (rr < rp - 8) & (yy < cy) & ~cv2.dilate(glint.astype(np.uint8), np.ones((9, 9))).astype(bool)
    mQ = None
    if os.environ.get("SHADOWQ"):   # streak term only on the qualified LID-BORNE streak pixels (shadow_qualify.py), dilated 4 px
        q = np.load(f"{os.environ['SHADOWQ']}/shadowq_f{f}_mask.npy"); mQ = cv2.dilate(q.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & mS
        mQ = cv2.resize(mQ.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    mS = cv2.resize(mS.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool); mC = cv2.resize(mC.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    Bs = [basis(f, i) for i in range(NB)]
    import os; WST = float(os.environ.get("WSTREAK", "3"))   # weight of the streak (high-pass) term; 0 = report only
    for name, msk, fn, wt in (("S_smooth", mS, lambda a: a, 1.0), ("S_streak", mQ if mQ is not None else mS, hp, max(WST, 1e-6)), ("C_reflection", mC, lambda a: a, 1.0)):
        if os.environ.get("REGIONS") and name not in os.environ["REGIONS"].split(","): continue
        y = fn(Y)[msk]; sc = np.sqrt(np.mean(y ** 2)) + 1e-12; A = np.stack([fn(b)[msk] for b in Bs], 1)
        nrm = wt / (sc * np.sqrt(msk.sum())); rows_A.append(A * nrm); rows_b.append(y * nrm); meta.append((f, name, int(msk.sum()), msk, fn))
A = np.vstack(rows_A); b = np.concatenate(rows_b); colsc = np.sqrt((A ** 2).sum(0)) + 1e-12; An = A / colsc
def solve(lam, iters=4000):
    w = np.zeros(NB); G = An.T @ An; c = An.T @ b; d = np.diag(G)
    for _ in range(iters):
        wo = w.copy()
        for j in range(NB):
            r = c[j] - G[j] @ w + d[j] * w[j]; w[j] = max(0.0, (r - lam) / d[j]) if d[j] > 0 else 0.0
        if np.abs(w - wo).max() < 1e-9: break
    return w
w0 = solve(0.0); r0 = np.sum((An @ w0 - b) ** 2); rz = np.sum(b ** 2); lam_used = 0.0; w = w0
print(f"NNLS: active {(w0 > 0).sum()}, explained {1 - r0 / rz:.3f} of the target sum of squares")
for lam in np.geomspace(1e-5, 1.0, 40) * np.abs(An.T @ b).max():   # keep >= 95 % of what NNLS explains
    wl = solve(lam)
    if (rz - np.sum((An @ wl - b) ** 2)) >= 0.95 * (rz - r0) and (wl > 0).any(): w, lam_used = wl, lam
    else: break
wt = w / colsc   # weights on the raw basis images (cd per candidate, up to the unknown global camera scale)
order = np.argsort(-wt); share = wt / max(wt.sum(), 1e-12)
res = dict(gamma=gam, frames=frs, lambda_=float(lam_used), nnls_active=int((w0 > 0).sum()), l1_active=int((w > 0).sum()),
           sources=[dict(label=lab[i], pos_rig_mm=[round(v, 2) for v in pos[i]], weight=float(wt[i]), share=float(share[i])) for i in order if wt[i] > 0])
# per-region explained variance + residual maps
ev = []; pred_all = {}
k0 = 0
for (f, name, npx, msk, fn), Ar, br in zip(meta, rows_A, rows_b):
    p = Ar @ (w / colsc * 1.0) if False else (Ar / colsc) @ w; ev.append(dict(frame=f, region=name, n_px=npx, R2=float(1 - np.sum((p - br) ** 2) / max(np.sum((br - br.mean()) ** 2), 1e-12)), corr=float(np.corrcoef(p, br)[0, 1]) if np.std(p) > 0 else 0.0))
res["regions"] = ev; json.dump(res, open(outp + ".json", "w"), indent=1)
print(f"gamma {gam}: lambda {lam_used:.3g}, active NNLS {res['nnls_active']} -> L1 {res['l1_active']}")
for s in res["sources"][:12]: print(f"  {s['label']:10s} {s['pos_rig_mm']}  share {s['share']:.3f}")
for e in ev: print(f"  f{e['frame']} {e['region']:13s} n {e['n_px']:6d}  R2 {e['R2']:+.3f}  corr {e['corr']:+.3f}")
# picture: real vs model (fitted superposition) on the image-right sclera, linear -> gamma-encoded for display, + residual
rows = []
for f in frs:
    fr = FR[f]; R = real(f); Y = np.clip(np.nan_to_num(R, nan=14) - 14.0, 0, None) ** (1 / gam); Y = cv2.resize(Y, (W, H), interpolation=cv2.INTER_AREA)
    M = sum((wt[i] * basis(f, i) for i in range(NB) if wt[i] > 0), np.zeros((H, W), np.float32)); cx = fr["blobX"] * sx; yb = np.interp(fr["blobX"] + 400, fr["lidX"], fr["lidY"]) * sy
    x0, x1, y0, y1 = int(cx + 100), min(W, int(cx + 330)), max(0, int(yb - 70)), min(H, int(yb + 90))
    def disp(a): a = a[y0:y1, x0:x1]; a = np.clip(a / np.percentile(a, 99), 0, 1) ** gam * 255; return cv2.resize(a.astype(np.uint8), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    sc = np.median(Y[y0:y1, x0:x1]) / max(np.median(M[y0:y1, x0:x1]), 1e-12); res_ = (Y - sc * M)[y0:y1, x0:x1]; res_ = cv2.resize(np.clip(128 + 128 * res_ / (np.abs(res_).max() + 1e-12), 0, 255).astype(np.uint8), None, fx=3, fy=3)
    p = [cv2.cvtColor(disp(Y), cv2.COLOR_GRAY2BGR), cv2.cvtColor(disp(M), cv2.COLOR_GRAY2BGR), cv2.applyColorMap(res_, cv2.COLORMAP_COOLWARM if hasattr(cv2, "COLORMAP_COOLWARM") else cv2.COLORMAP_JET)]
    for im, t in zip(p, (f"f{f} REAL (linear, gamma {gam} for display)", "MODEL: fitted sources", "residual real - model")): cv2.putText(im, t, (6, 18), 0, 0.5, (0, 255, 255), 1)
    rows.append(np.hstack(p))
cv2.imwrite(outp + ".png", np.vstack(rows))
