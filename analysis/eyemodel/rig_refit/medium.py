"""Third glint (HOT_MIRROR): the 'medium glint' = P1 glint of the image-left LED's image in the hot mirror (the TEMPORAL
LED in both units: in the anatomical frame - right eyes flipped - the medium glint sits next to the nasal glint in both cameras).
Plate = HOT_MIRROR hm_optics.mirror: yaw 45 deg, front surface D mm from the lens along the camera axis (c = C0 + D FW), eye-side
normal (sin 45, 0, cos 45), the same in the mirrored right frame.
Per frame the pose comes from the shared fit (m, dz(t)) + limbus + ONE main glint; the medium glint is never used in a pose.
Scan: D (lens-to-plate) x r (source-LED distance from the globe centre, along the shared-fit direction); for each cell the main
glint pair cross-prediction (train) and the medium glint (train) are scored; held-out medium glint error at the best cell.
Usage: python medium.py <L|R>; writes parts/<side>_medium.json"""
import sys, numpy as np, fit as F, rrmodel as M
from sessions import OUT
DS = (16, 20, 24, 28, 32, 36, 40, 48); RS = (16, 20, 24, 28, 33, 40, 50, 65, 90, 150)
def plate(side, D):
    a = np.radians(45.0); n = np.array([np.sin(a), 0.0, np.cos(a)]); return M.rig.C0 + D * F.FWU, n
def reflect(P, c, n): s = (P - c) @ n; return P - 2 * s * n
def med_data(rid):
    z = np.load(OUT + "glints/%s_med.npz" % rid)["rows"]; z = z[np.isfinite(z[:, 1])]
    A = F.data(rid)["all"]; idx = {g: i for i, g in enumerate(A["g"])}; keep = [i for i, g in enumerate(z[:, 0].astype(int)) if g in idx]
    z = z[keep]; ii = np.array([idx[int(g)] for g in z[:, 0]], int)
    D = {k: v[ii] for k, v in A.items()}; D["GM"] = np.c_[z[:, 1] - M.rig.OFF, z[:, 2]]; D["peak"] = z[:, 3]; return D
def predict(rid, pose, Lt, Ln, D, side, Dp):
    """medium glint predicted from the pose solved with limbus + temporal (a) and limbus + nasal (b); returns errors (n,2) x 2 and main-pair errors"""
    c, n = plate(side, Dp); src = Lt; V = reflect(src, c, n)
    M.MAG = pose["m"]; M.ROLL = pose.get("roll", 0.0)
    try:
        dz = F.dz_frames(rid, D, pose["dz"]); out = []
        en, et, Pa, Pb = M.cross(dz, Lt, Ln, D)
        M.BR.clear()   # the medium glint: branch from geometry (it is always on the cornea)
        for P in (Pa, Pb):
            gz = P[:, :2]; T = np.c_[P[:, 2:4], np.zeros(len(P))] + dz.reshape(-1, 1) * M.FW[None]; out.append(M.proj(M.glint_union(gz, T, V)) - D["GM"])
    finally: M.MAG = 1.0; M.ROLL = 0.0
    return out[0], out[1], en, et
def run(side):
    S, (Lt0, Ln0), P = F.full_state(side); rids = [r for r in S["rids"] if __import__("os").path.exists(OUT + "glints/%s_med.npz" % r)]
    src0 = Lt0; u = src0 / np.linalg.norm(src0)
    MD = {}
    for r in rids:
        D = med_data(r); tr = D["block"] % 2 == 0 if F.data(r)["block_s"] == 300 else (D["t"] // 30) % 2 == 0
        if len(D["g"]) >= 20: MD[r] = (D, tr)
    grid = []
    for Dp in DS:
        for rr in RS:
            Lt, Ln = rr * u, Ln0; cm, cp, per = 0.0, 0.0, {}
            for r, (D, tr) in MD.items():
                ea, eb, en, et = predict(r, P[r], Lt, Ln, {k: v[tr] for k, v in D.items()}, side, Dp)
                em = np.r_[np.linalg.norm(ea, axis=1), np.linalg.norm(eb, axis=1)]; ep = np.r_[np.linalg.norm(en, axis=1), np.linalg.norm(et, axis=1)]
                per[r] = (float(np.median(em)), float(np.median(ep))); cm += float(np.sum(M.soft(em / F.SIG) ** 2)); cp += float(np.sum(M.soft(ep / F.SIG) ** 2))
            grid.append(dict(D=Dp, r=rr, cost_medium=cm, cost_pair=cp, per_rec_median_medium_pair=per))
            print("D %d r %d  medium cost %.0f  pair cost %.0f  medium med %s" % (Dp, rr, cm, cp, {k: round(v[0], 1) for k, v in per.items()}), flush=True)
    best = min(grid, key=lambda d: d["cost_medium"] + d["cost_pair"]); Dp, rr = best["D"], best["r"]
    Lt, Ln = rr * u, Ln0; ho = {}
    for r, (D, tr) in MD.items():
        ea, eb, _, _ = predict(r, P[r], Lt, Ln, {k: v[~tr] for k, v in D.items()}, side, Dp)
        ho[r] = dict(n=int((~tr).sum()), median_px=round(float(np.median(np.r_[np.linalg.norm(ea, axis=1), np.linalg.norm(eb, axis=1)])), 2) if (~tr).sum() else None)
    F.save(side + "_medium", dict(source_led="temporal", direction_az_el=M.rig.azel(src0)[:2], grid=grid, best=dict(D=Dp, r=rr), heldout_medium_at_best=ho,
                                  n_frames={r: dict(train=int(tr.sum()), held=int((~tr).sum())) for r, (D, tr) in MD.items()}))
    print("best", Dp, rr, ho, flush=True)
if __name__ == "__main__": run(sys.argv[1])
