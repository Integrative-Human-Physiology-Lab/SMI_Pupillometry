"""GLINT_SHAPE step 5: per-frame eye pose for every frame with a limbus and both glints, PROPOSED RIG_REFIT rig (LEFT unit, or
RIGHT in the mirrored frame), its per-recording m / image roll, sphere cornea r 7.89 (the rig's model). Unknowns per frame:
gaze (2), globe centre T x / y and the depth dz along the camera axis (5); observations: limbus centre + both glints (6).
Warm start = RIG_REFIT's dz interpolated over its train blocks. Output: crops/<rid>_pose.npz (frame index, gaze, T, dz, residuals),
plus each glint's specular point in apex coordinates (x, y mm on the cornea, sphere) and its incidence angle.
Usage: python gs05_pose.py <rid>"""
import sys, json, numpy as np
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit")
import rrmodel as rr, rig
import gs_optics as o
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/crops/"
RIGJ = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/PROPOSED_RIG_ALL.json"

def rig_for(rid):
    J = json.load(open(RIGJ))["units"]; u = J["LEFT"] if rid.endswith("_L") else J["RIGHT"]
    pr = u["per_recording_pose"].get(rid)
    Lt, Ln = np.array(u["LED_temporal"]["pos_mm"]), np.array(u["LED_nasal"]["pos_mm"])
    return Lt, Ln, pr

def solve(P, LIM, GT, GN, Lt, Ln, it=25):
    n = len(P); lam = np.full(n, 1e-3); h = np.array([1e-3, 1e-3, 1e-4, 1e-4, 1e-4])
    def res(P):
        l, a, b = rr.model(P[:, :4], P[:, 4], Lt, Ln); return np.concatenate([l - LIM, a - GT, b - GN], 1)
    r0 = res(P)
    for _ in range(it):
        J = np.zeros(r0.shape + (5,))
        for k in range(5):
            Pk = P.copy(); Pk[:, k] += h[k]; J[..., k] = (res(Pk) - r0) / h[k]
        A = np.einsum("nri,nrj->nij", J, J) + lam[:, None, None] * np.eye(5)[None]; b = -np.einsum("nri,nr->ni", J, r0)
        st = np.linalg.solve(A, b[..., None])[..., 0]; Pn = P + st; rn = res(Pn)
        better = (rn ** 2).sum(1) < (r0 ** 2).sum(1); P[better] = Pn[better]; r0[better] = rn[better]; lam = np.where(better, lam * 0.3, lam * 10)
    return P, r0

def run(rid):
    z = np.load(D + rid + "_meta.npz"); M = z["meta"]; cols = list(z["cols"]); c = lambda k: M[:, cols.index(k)]
    Lt, Ln, pr = rig_for(rid); rr.MAG = pr["m"]; rr.ROLL = pr["image_roll_deg"]
    ok = np.isfinite(c("limbus_x")) & np.isfinite(c("t_x")) & np.isfinite(c("n_x")); idx = np.where(ok)[0]
    fps = float(z["fps"]); t = c("g")[idx] / fps
    blocks = sorted((int(k), v) for k, v in pr["dz_by_train_block_mm"].items()); bs = pr.get("block_s", 300)
    bt = np.array([(k + 0.5) * bs for k, _ in blocks]); bz = np.array([v for _, v in blocks]); dz0 = np.interp(t, bt, bz)
    LIM = np.c_[c("limbus_x")[idx] - rig.OFF, c("limbus_y")[idx]]; GT = np.c_[c("t_x")[idx] - rig.OFF, c("t_y")[idx]]; GN = np.c_[c("n_x")[idx] - rig.OFF, c("n_y")[idx]]
    P = np.zeros((len(idx), 5)); P[:, 4] = dz0; out = np.zeros_like(P); RES = np.zeros((len(idx), 6))
    for s in range(0, len(idx), 4000):
        sl = slice(s, s + 4000); D_ = dict(LIM=LIM[sl], GT=GT[sl], GN=GN[sl])
        P4 = rr.solve_pose(dz0[sl], Lt, Ln, D_, (1, 1, 1), np.zeros((len(LIM[sl]), 4)), it=25)
        P5 = np.c_[P4, dz0[sl]]; P5, r = solve(P5, LIM[sl], GT[sl], GN[sl], Lt, Ln); out[sl] = P5; RES[sl] = r
        print(rid, "pose", s, flush=True)
    # specular points on the sphere cornea, apex coordinates
    gz = out[:, :2]; T = np.c_[out[:, 2:4], np.zeros(len(out))] + out[:, 4:5] * rr.FW[None]
    A, ex, ey, ez = o.frames(gz, T); sph = (rig.COR_R, rig.COR_R, 0.0)
    ST, xyT = o.specular(Lt, sph, A, ex, ey, ez); SN, xyN = o.specular(Ln, sph, A, ex, ey, ez)
    _, _, thT, dT, dcT = o.coddington(Lt, ST, rig.COR_R); _, _, thN, dN, dcN = o.coddington(Ln, SN, rig.COR_R)
    np.savez(D + rid + "_pose.npz", idx=idx, gaze=gz, T=T, dz=out[:, 4], res=RES, xyT=xyT, xyN=xyN, thT=thT, thN=thN, dT=dT, dN=dN, dcT=dcT, dcN=dcN,
             Lt=Lt, Ln=Ln, m=pr["m"], roll=pr["image_roll_deg"])
    print(rid, "pose done", len(idx), "median |res| px", np.median(np.abs(RES), 0).round(2), "dz p5/50/95", np.percentile(out[:, 4], [5, 50, 95]).round(2), flush=True)

if __name__ == "__main__":
    run(sys.argv[1])
