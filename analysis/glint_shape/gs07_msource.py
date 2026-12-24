"""GLINT_SHAPE step 7: the medium glint's virtual source (mirror image of the temporal LED) from M positions over the hour.
Fits L_M (3D) so that the exact sphere glint (r 7.89, each frame's gs05 pose) reproduces M's centroid; held-out = odd 5-min blocks.
Then M's astigmatic virtual-image depths and its predicted defocus vs eye depth for (D, s) pairs, compared with the measured
linear second moments of M (still frames). Usage: python gs07_msource.py <rid>"""
import sys, json, numpy as np
from scipy.optimize import least_squares
import gs_optics as o
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit"); import rrmodel as rr, rig
D = "D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/crops/"
def run(rid):
    z = np.load(D + rid + "_meta.npz"); M = z["meta"]; cols = list(z["cols"]); c = lambda k: M[:, cols.index(k)]; fps = float(z["fps"])
    P = np.load(D + rid + "_profile.npz"); mn = list(P["mnames"]); PM = P["M"]
    p = np.load(D + rid + "_pose.npz"); idx = p["idx"]; rr.MAG = float(p["m"]); rr.ROLL = float(p["roll"])
    mx = c("m_x0") + PM[:, mn.index("m_cx")] - rig.OFF; my = c("m_y0") + PM[:, mn.index("m_cy")]
    ok = np.isfinite(mx[idx]) & (c("m_tophat")[idx] > 120) & (c("g")[idx] / fps > 480)
    sel = idx[ok]; k = np.where(ok)[0]; sub = np.arange(len(sel))[:: max(1, len(sel) // 3000)]
    sel, k = sel[sub], k[sub]; blk = ((c("g")[sel] / fps) // 300).astype(int); tr = blk % 2 == 0
    gz, T = p["gaze"][k], p["T"][k]; A, ex, ey, ez = o.frames(gz, T); sph = (rig.COR_R, rig.COR_R, 0.0)
    obs = np.c_[mx[sel], my[sel]]
    def pred(L, s=slice(None)):
        S, _ = o.specular(L, sph, A[s], ex[s], ey[s], ez[s]); return rr.proj(S)
    f = lambda L: (pred(L, tr) - obs[tr]).ravel()
    L0 = np.array([20.0, -2.0, -80.0]); sol = least_squares(f, L0, loss="soft_l1", f_scale=1.0)
    L = sol.x; e_tr = np.linalg.norm(pred(L, tr) - obs[tr], axis=1); e_ho = np.linalg.norm(pred(L, ~tr) - obs[~tr], axis=1)
    # constant-offset baseline (M = N glint + median offset): held-out error
    nx = c("n_x")[sel] - rig.OFF; ny = c("n_y")[sel]; off = np.median(obs[tr] - np.c_[nx, ny][tr], 0); e_base = np.linalg.norm(np.c_[nx, ny][~tr] + off - obs[~tr], axis=1)
    zz, S0 = o.image_depths(L, sph, A, ex, ey, ez)
    J, _, _, _ = o.jacobian(L, sph, A, ex, ey, ez)
    out = dict(L_M=L.tolist(), d_from_glint_mm=float(np.median(np.linalg.norm(L - S0, axis=1))), heldout_med_px=float(np.median(e_ho)),
               train_med_px=float(np.median(e_tr)), baseline_N_offset_heldout_px=float(np.median(e_base)),
               depth_h_v_mm=np.median(zz, 0).tolist(), J_sv_px_per_mm=np.median(np.linalg.svd(J, compute_uv=False), 0).tolist(), n=int(len(sel)))
    print(json.dumps(out, indent=1)); json.dump(out, open("D:/Komisaruk_Lab/Iris Study/GLINT_SHAPE/M_SOURCE_%s.json" % rid, "w"), indent=1)
if __name__ == "__main__":
    run(sys.argv[1])
