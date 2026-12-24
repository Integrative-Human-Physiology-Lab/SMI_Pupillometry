"""PUPIL_LASHAWARE: test of the LASH_SYNTH alpha (synthetic-trained lash net, LASH_SYNTH/HANDOFF.md) as an occluder channel.

Only 13 frames have alpha (BN raw 48683-48689 = BN_070622 LEFT L Scratch analysis row 70 is raw 48685; WT_L window frames 12,
60, 120, 180, 240 (lash crossing) and 264, 276, 288 (clear)), so it cannot be a channel for production; this asks whether it
WOULD move the edge. Per frame, the single-frame lash-aware edge (weak prior, no temporal model: the frame's own pixels only)
under four occluder choices:
  base        the lash-aware likelihood as run
  alpha       pi = max(pi, alpha)                            (LASH_SYNTH's suggested use)
  alpha_rim0  the same with alpha zeroed inside 0.85 R and on the rim band R -+ 6 px (HANDOFF: false lashes on the pupil floor;
              coordinator: false hits on the upper pupil rim)
  alpha_gated alpha only where it agrees with the local lid-moving strands (rendered coverage > 0.2)
Reported: the change of the edge vs base (median / max |dr| over angles), on the clear and the lash frames, and alpha at the
edge on the lash rays (does it see the lash at all)."""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import la_model as LM, la_strands as LS, la_render as LR, la_prod as P
import pp_data as D, pp_model as PM, pp_occluders as OC, pp_run as RN
SY = "D:/Komisaruk_Lab/Iris Study/LASH_SYNTH/real"; OUT = "D:/Komisaruk_Lab/Iris Study/PUPIL_LASHAWARE"

def edge_once(g, pi, S, cst, rho0, st, tau, rref):
    T = LM.frame_tables_la(g, pi.astype(np.float32), S, cst, rho0, st); T['L'] = LM.finalize(T, tau)
    mu0, P0inv = RN.weak_prior(rref); s0 = PM.robust_init(T, rho0, P0inv, mu0); s, _, _ = PM.frame_map(T, s0, P0inv, mu0)
    return PM.B @ s

def variants(g, pi, S, cst, rho0, st, tau, rref, alpha):
    H, W = g.shape; ys, xs = np.mgrid[0:H, 0:W]; rr = np.hypot(xs - cst[0], ys - cst[1]); R0 = LS.r0_at(cst, rho0, xs, ys)
    a0 = np.where((rr < 0.85 * R0) | (np.abs(rr - R0) < 6), 0, alpha)
    cov = LR.render_map(st, H, W)[1] if st else np.zeros_like(alpha)
    out = {}
    for name, a in (("base", None), ("alpha", alpha), ("alpha_rim0", a0), ("alpha_gated", np.where(cov > 0.2, alpha, 0))):
        out[name] = edge_once(g, pi if a is None else np.maximum(pi, a), S, cst, rho0, st, tau, rref)
    return out

def main():
    res = []
    # WT window frames (alpha in the PUPIL_POSTERIOR crop px = our crop)
    w = D.window_info("WT_L"); F = D.frames(w, "orig"); rec = D.record(w); bpf = D.border_per_frame(w, rec); x0, y0, _, _ = D.roi(w)
    pref = json.load(open("%s/runs/WT_L/ref.json" % D.OUT)); cst = np.array(pref['cstar']); rho = np.load("%s/runs/WT_L/ref_rho0.npy" % D.OUT)
    ref = json.load(open("%s/runs/WT_L/la/ref.json" % OUT)); tau = ref['tau_ray'] * ref['tau_theta']
    for k in (12, 60, 120, 180, 240, 264, 276, 288):
        z = np.load("%s/WT_051822_L/w%03d_lash.npz" % (SY, k)); alpha = z['alpha'].astype(np.float32); g = np.asarray(F[k])
        pi, S, parts = OC.occlusion(g, x0, y0, bpf[k], cst, pref['rref'], "LEFT"); pst = np.maximum.reduce([parts['lid'], parts['glint'], parts['family']])
        st = LS.detect(g, cst, rho[k], pst, speck=parts['speck'])
        nb = [np.asarray(F[j]) for j in (k - 6, k + 6) if 0 <= j < w['n']]
        for s_ in st: s_['p'], _ = LS.presence(s_, g, nb, cst, rho[k], bpf[k], x0, y0)
        spk = np.where(LR.render_map(st, *g.shape)[1] > 0.3, 0, parts['speck']) if st else parts['speck']; pi2 = np.maximum.reduce([pst, spk])
        V = variants(g, pi2, S, cst, rho[k], st, tau, pref['rref'], alpha)
        X, Y = LM.ray_xy(cst, V['base']); import cv2
        a_edge = cv2.remap(alpha, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR)[:, np.argmin(np.abs(PM.U))]
        lr = np.zeros(360, bool)
        for s_ in st: lr |= LR.coverage(s_, X, Y).max(1) > 0.05
        res.append(dict(eye="WT_L", frame=k, clear=k >= 264, n_strands=len(st), lash_rays=int(lr.sum()),
                        alpha_at_edge_lash_rays=float(np.median(a_edge[lr])) if lr.any() else None, alpha_at_edge_upper=float(np.median(a_edge[180:360])),
                        **{"%s_med" % n: float(np.median(np.abs(V[n] - V['base']))) for n in V if n != "base"},
                        **{"%s_max" % n: float(np.max(np.abs(V[n] - V['base']))) for n in V if n != "base"},
                        **{"%s_upper_med" % n: float(np.median((V[n] - V['base'])[200:340])) for n in V if n != "base"}))
        print(res[-1], flush=True)
    # BN raw 48685 = L Scratch analysis row 70 (production placement)
    Zb = np.load("%s/prod/BN_070622_LEFT/L_Scratch.npz" % OUT); cal = json.load(open("%s/prod/BN_070622_LEFT/calibration.json" % OUT))
    G_, BL, x, info = P.decode_block("BN_070622", "LEFT", "L Scratch"); k = 70; g_full = G_[k]
    W_ = np.load("%s/gradient_gated/BN_070622_windows.npy" % P.REC["LEFT"], allow_pickle=True).item()['L Scratch']
    C = W_['C']; cx, cy = np.nanmedian(C[:, 0]), np.nanmedian(C[:, 1]); cfull = Zb['cstar_full']
    x0 = int(cfull[0] - 420) // 16 * 16; y0 = int(cfull[1] - 420) // 16 * 16; g = np.ascontiguousarray(g_full[y0:y0 + 840, x0:x0 + 840]); cst = cfull - [x0, y0]
    za = np.load("%s/BN_070622_L/g48685_lash.npz" % SY); A = za['alpha'].astype(np.float32)          # picture px: full x - 235
    alpha = np.zeros(g.shape, np.float32); xs0 = x0 - 235; alpha[:, :] = A[y0:y0 + 840, xs0:xs0 + 840]
    Lb = np.load("%s/BN_070622_LEFT.npy" % D.LIDB, allow_pickle=True).item()['L Scratch']; cols = Lb['cols']; bd = Lb['M'][k, [cols.index('ba'), cols.index('bb'), cols.index('bc')]]
    rho0 = Zb['rmean'][k].astype(float); rref = float(np.median(rho0)); tau = cal['tau_ray'] * cal['tau_theta']
    pi, S, parts = OC.occlusion(g, x0, y0, bd, cst, rref, "LEFT"); pst = np.maximum.reduce([parts['lid'], parts['glint'], parts['family']])
    st = LS.detect(g, cst, rho0, pst, speck=parts['speck']); pi2 = np.maximum.reduce([pst, parts['speck']])
    V = variants(g, pi2, S, cst, rho0, st, tau, rref, alpha)
    X, Y = LM.ray_xy(cst, V['base']); import cv2
    a_edge = cv2.remap(alpha, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR)[:, np.argmin(np.abs(PM.U))]
    res.append(dict(eye="BN_L", frame="raw 48685 (row 70)", clear=True, n_strands=len(st), alpha_at_edge_upper=float(np.median(a_edge[180:360])),
                    alpha_at_edge_upper_p90=float(np.percentile(a_edge[180:360], 90)),
                    **{"%s_med" % n: float(np.median(np.abs(V[n] - V['base']))) for n in V if n != "base"},
                    **{"%s_max" % n: float(np.max(np.abs(V[n] - V['base']))) for n in V if n != "base"},
                    **{"%s_upper_med" % n: float(np.median((V[n] - V['base'])[200:340])) for n in V if n != "base"}))
    print(res[-1], flush=True)
    json.dump(res, open("%s/validation/lash_synth_test.json" % OUT, "w"), indent=1)

if __name__ == "__main__":
    main()
