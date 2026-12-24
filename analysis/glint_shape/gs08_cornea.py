"""GLINT_SHAPE step 8: keratometry from glint SHAPE.
Measured: per fitted frame (gs03), the deconvolved source-image ellipse of T and N (semi-axes A, B px, angle phi), i.e. the
covariance C = R(phi) diag(A^2, B^2) R(phi)^T. Model: C = J S J^T, J = the exact local image Jacobian (gs_optics.jacobian,
px per mm of source displacement) of the glint on the corneal quadric (Rx, Ry, toric axis alpha, Q) at that frame's pose
(gs05), S = the source ellipse (a_s, b_s, phi_s) of each LED in the plane perpendicular to source -> glint.
Data are binned by gaze (0.5 deg) per 5-min block, the median C per bin, the pose = the bin's median pose.
Models (nested): M0 sphere (R0 fixed) + sources; M1 + Q; M2 + toricity (Rx - Ry, alpha) + Q. The overall scale R0 is
degenerate with the source sizes (C scales ~ R^2) and is held at R0 (7.89, the rig's; 7.404 = the position-based scan fit, as a
check). Validation: fit on the even 5-min blocks, predict the odd blocks' bins; baseline = the train-block mean C (no geometry).
Usage: python gs08_cornea.py <rid> [R0]"""
import sys, json, numpy as np
from scipy.optimize import least_squares
import gs_optics as o
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
import rrmodel as rr
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/crops/"

def cov(A, B, phi):
    c, s = np.cos(phi), np.sin(phi); Rm = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    return Rm @ (np.stack([A ** 2, B ** 2], -1)[..., None] * np.swapaxes(Rm, -1, -2))

def axes(C):
    ev, V = np.linalg.eigh(C); a, b = np.sqrt(np.clip(ev[..., 1], 0, None)), np.sqrt(np.clip(ev[..., 0], 0, None))
    ang = np.arctan2(V[..., 1, 1], V[..., 0, 1]); return a, b, np.degrees(ang) % 180

SOLID = 0.955   # clean (convex) saturated cores only: a lash / lid notch makes the core concave (gs16)
def load(rid, min_n=15, gbin=0.5):
    f = np.load(D + rid + "_fit.npz"); FI = list(f["fields"]); idx = f["idx"]
    import os
    SO = np.load(D + rid + "_solidity.npz")["S"] if os.path.exists(D + rid + "_solidity.npz") else None
    p = np.load(D + rid + "_pose.npz"); pidx = p["idx"]; pos = {int(i): k for k, i in enumerate(pidx)}
    z = np.load(D + rid + "_meta.npz"); fps = float(z["fps"]); g = z["meta"][:, 0]
    rows = []
    for k, i in enumerate(idx):
        j = pos.get(int(i))
        if j is None: continue
        T, N = f["T"][k], f["N"][k]
        if T[FI.index("ok")] != 1 or N[FI.index("ok")] != 1: continue
        if T[FI.index("rms")] > 12 or N[FI.index("rms")] > 12: continue
        if np.abs(p["res"][j]).max() > 6: continue
        if SO is not None and SOLID and not (SO[i, 0] >= SOLID and SO[i, 1] >= SOLID): continue
        rows.append([i, g[i] / fps, *p["gaze"][j], *p["T"][j], T[2], T[3], T[4], N[2], N[3], N[4], T[5], N[5]])
    R = np.array(rows); return R, fps

MIN_N = 10
def binned(R, t_from=None, gbin=0.5, min_n=None):
    min_n = MIN_N if min_n is None else min_n
    """bins: (5-min block, gaze x bin, gaze y bin) -> median pose and median covariance of T and N"""
    if t_from is not None: R = R[R[:, 1] >= t_from]
    blk = (R[:, 1] // 300).astype(int); bx = np.round(R[:, 2] / gbin).astype(int); by = np.round(R[:, 3] / gbin).astype(int)
    CT = cov(R[:, 7], R[:, 8], R[:, 9]); CN = cov(R[:, 10], R[:, 11], R[:, 12]); out = []
    for key in sorted(set(zip(blk, bx, by))):
        s = (blk == key[0]) & (bx == key[1]) & (by == key[2])
        if s.sum() < min_n: continue
        out.append(dict(block=key[0], n=int(s.sum()), gaze=np.median(R[s, 2:4], 0), T=np.median(R[s, 4:7], 0),
                        CT=np.median(CT[s], 0), CN=np.median(CN[s], 0), cT=np.median(R[s, 13]), cN=np.median(R[s, 14]),
                        sdT=np.std(CT[s], 0) / np.sqrt(s.sum()), sdN=np.std(CN[s], 0) / np.sqrt(s.sum())))
    return out

def predict(bins, cor, alpha, src, Lt, Ln):
    gz = np.array([b["gaze"] for b in bins]); T = np.array([b["T"] for b in bins])
    A, ex, ey, ez = o.frames(gz, T, alpha)
    out = []
    for L, (a, b, ph) in ((Lt, src[0:3]), (Ln, src[3:6])):
        J, px, S, xy = o.jacobian(L, cor, A, ex, ey, ez)
        J = J * rr.MAG
        if rr.ROLL:
            cr, sr = np.cos(np.radians(rr.ROLL)), np.sin(np.radians(rr.ROLL)); J = np.array([[cr, -sr], [sr, cr]])[None] @ J
        Sg = cov(np.array(a), np.array(b), np.array(ph))
        out.append(J @ Sg[None] @ np.swapaxes(J, -1, -2))
    return out[0], out[1]

def resid(bins, CTp, CNp):
    r = []
    for b, ct, cn in zip(bins, CTp, CNp):
        for Co, Cp in ((b["CT"], ct), (b["CN"], cn)):
            sc = np.sqrt(np.linalg.det(Co)); d = (Cp - Co) / sc; r += [d[0, 0], d[1, 1], np.sqrt(2) * d[0, 1]]
    return np.array(r)

def fit(bins, model, R0, Lt, Ln, x0=None):
    # params: src(6) [+ Q] [+ dR, alpha]
    def unpack(v):
        src = v[:6]; Q = v[6] if model >= 1 else 0.0; dR = v[7] if model >= 2 else 0.0; al = v[8] if model >= 2 else 0.0
        return (R0 + dR / 2, R0 - dR / 2, Q), al, src
    def f(v):
        cor, al, src = unpack(v); CTp, CNp = predict(bins, cor, al, src, Lt, Ln); return resid(bins, CTp, CNp)
    if x0 is None: x0 = np.r_[[1.5, 1.8, 0.0, 2.5, 2.8, 0.0], [-0.2] * (model >= 1), [0.1, 10.0] * (model >= 2)]
    lb = np.r_[[0.05, 0.05, -np.pi, 0.05, 0.05, -np.pi], [-3] * (model >= 1), [-2, -90] * (model >= 2)]
    ub = np.r_[[20, 20, np.pi, 20, 20, np.pi], [3] * (model >= 1), [2, 90] * (model >= 2)]
    sol = least_squares(f, np.clip(x0, lb + 1e-6, ub - 1e-6), bounds=(lb, ub), x_scale="jac", diff_step=1e-4)
    cor, al, src = unpack(sol.x)
    try:
        Jm = sol.jac; covp = np.linalg.inv(Jm.T @ Jm) * (2 * sol.cost / max(len(sol.fun) - len(sol.x), 1)); se = np.sqrt(np.diag(covp))
    except Exception:
        se = np.full(len(sol.x), np.nan)
    return dict(x=sol.x, se=se, cor=cor, alpha=al, src=src, cost=float(sol.cost), n=len(sol.fun), rms=float(np.sqrt(np.mean(sol.fun ** 2))))

def run(rid, R0=7.89, out=None):
    p = np.load(D + rid + "_pose.npz"); rr.MAG = float(p["m"]); rr.ROLL = float(p["roll"]); Lt, Ln = p["Lt"], p["Ln"]
    R, fps = load(rid); lens = 477.1 if rid == "BN_070622_L" else 0.0
    B = binned(R, t_from=lens); tr = [b for b in B if b["block"] % 2 == 0]; ho = [b for b in B if b["block"] % 2 == 1]
    res = dict(rid=rid, R0=R0, n_frames=int(len(R)), n_bins_train=len(tr), n_bins_held=len(ho))
    # baseline: train mean covariance per glint (no geometry)
    mT = np.mean([b["CT"] for b in tr], 0); mN = np.mean([b["CN"] for b in tr], 0)
    res["baseline_held_rms"] = float(np.sqrt(np.mean(resid(ho, [mT] * len(ho), [mN] * len(ho)) ** 2)))
    fits = {}
    for model in (0, 1, 2):
        f = fit(tr, model, R0, Lt, Ln, x0=None if model == 0 else np.r_[fits[model - 1]["x"], [-0.2] if model == 1 else [0.1, 10.0]])
        CTp, CNp = predict(ho, f["cor"], f["alpha"], f["src"], Lt, Ln); f["held_rms"] = float(np.sqrt(np.mean(resid(ho, CTp, CNp) ** 2)))
        # held-out per-glint axis errors (px)
        aT, bT, _ = axes(np.array([b["CT"] for b in ho])); aTp, bTp, _ = axes(CTp); aN, bN, _ = axes(np.array([b["CN"] for b in ho])); aNp, bNp, _ = axes(CNp)
        f["held_axis_err_px"] = dict(T_a=float(np.median(np.abs(aT - aTp))), T_b=float(np.median(np.abs(bT - bTp))), N_a=float(np.median(np.abs(aN - aNp))), N_b=float(np.median(np.abs(bN - bNp))))
        f["held_ratio_corr"] = dict(T=float(np.corrcoef(bT / aT, bTp / aTp)[0, 1]), N=float(np.corrcoef(bN / aN, bNp / aNp)[0, 1]))
        fits[model] = f
        print(rid, "model", model, "train rms %.4f held %.4f (baseline %.4f)" % (f["rms"], f["held_rms"], res["baseline_held_rms"]), "cor", np.round(f["cor"], 3), "alpha %.1f" % f["alpha"],
              "src", np.round(f["src"], 3), "se", np.round(f["se"], 3), flush=True)
    res["fits"] = {k: dict(x=v["x"].tolist(), se=v["se"].tolist(), cor=list(map(float, v["cor"])), alpha=float(v["alpha"]), src=v["src"].tolist(), train_rms=v["rms"],
                           held_rms=v["held_rms"], held_axis_err_px=v["held_axis_err_px"], held_ratio_corr=v["held_ratio_corr"]) for k, v in fits.items()}
    res["solidity_min"] = SOLID
    json.dump(res, open(out or "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/CORNEA_%s_R%.2f%s.json" % (rid, R0, "" if SOLID else "_nosolid"), "w"), indent=1)
    return res, B, fits

if __name__ == "__main__":
    run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 7.89)
