"""Puzzle 5: BN_071622's 'eye depth drift' (RIG_REFIT: glint separation 438 -> 425 px while the limbus stays the same size).
Hypotheses and what each predicts for the ratio rho = d ln(glint separation) / d ln(limbus radius):
  H1 eye moves along the camera axis (goggle slip / eye retraction): both shrink, rho = k_dz from the rig model (computed here)
  H2 corneal curvature change (contact lens / tear film): separation changes, limbus does not: rho -> infinity
  H3 focus / magnification drift: both scale equally: rho = 1
Data (read-only): RIG_REFIT glints/<rec>_pairs.npz (whole hour; the limbus R there is the v6 CACHE value - checked here whether it
is constant per calibration segment), PUZZLES/p7 chan files (the 9 FINALFIX rest windows spread over the session: limbus R from the
template-registered edge on the lateral arcs, my glint pairs), both eyes. Writes PUZZLES/p5/depth.json, fig/P5_depth.png"""
import sys, os, json, glob, numpy as np
sys.path.insert(0, "C:/Users/sider/Documents/GitHub/SMI_Pupillometry/analysis/eyemodel/rig_refit"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rrmodel as M
from pz07_limbreg import register
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
RR = "D:/Komisaruk_Lab/Iris Study/RIG_REFIT/"; OUT = "D:/Komisaruk_Lab/Iris Study/PUZZLES/"; os.makedirs(OUT + "p5", exist_ok=True)
MAN = "C:/Komisaruk_Lab/Studies/Iris Study/iris/WORKING/manifests/"
TH = np.radians(np.arange(360) + 0.5); DEG = (np.arange(360) + 0.5) % 360; LAT = (np.minimum(DEG, 360 - DEG) <= 60) | (np.abs(DEG - 180) <= 60)
H = np.column_stack([np.ones(360)] + [f(k * TH) for k in (1, 2) for f in (np.cos, np.sin)])
S = json.load(open(RR + "parts/L_shared.json")); Lt, Ln = np.array(S["LED_temporal"]), np.array(S["LED_nasal"])
def model_k(m=1.0):
    """rig model: fractional change of glint separation and limbus radius for dz = +1 mm (gaze 0, T 0)"""
    out = []
    for dz in (0.0, 1.0):
        P = np.zeros((1, 4)); M.MAG = m; l, a, b = M.model(P, dz, Lt, Ln)
        ax = M.rig.rot(np.zeros((1, 2)))[0] @ np.array([0, 0, -1.0]); c = M.rig.axis_point(np.zeros((1, 2)), np.zeros((1, 3)) + dz * M.FW, M.rig.D_LIM)[0]
        e1 = np.cross(ax, [0, 1, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        ring = c + 5.85 * (np.cos(TH)[:, None] * e1 + np.sin(TH)[:, None] * e2); pr = M.proj(ring); rl = np.mean(np.linalg.norm(pr - M.proj(c[None])[0], axis=1))
        out.append((np.linalg.norm(b - a), rl)); M.MAG = 1.0
    (s0, r0), (s1, r1) = out; return dict(sep_pct_per_mm=100 * (s1 / s0 - 1), limbusR_pct_per_mm=100 * (r1 / r0 - 1), k_dz=np.log(s1 / s0) / np.log(r1 / r0), sep0=s0, limbR0=r0)
K = model_k(); print("model, eye 1 mm further from the camera:", {k: round(v, 3) for k, v in K.items()}, flush=True)
res = dict(model=K)
fig, axs = plt.subplots(2, 2, figsize=(13, 8));
for col, (rid, sub, eye) in enumerate((("BN_071622_L", "BN_071622", "LEFT"), ("BN_071622_R", "BN_071622", "RIGHT"))):
    z = np.load(RR + "glints/%s_pairs.npz" % rid); R = z["rows"]; ok = np.isfinite(R[:, 5]); R = R[ok]; t = R[:, 1] / 60
    sep = np.hypot(R[:, 7] - R[:, 5], R[:, 8] - R[:, 6]); limc = R[:, 4]
    nuniq = len(np.unique(np.round(limc, 3))); bins = np.arange(0, t.max() + 2, 2)
    bm = lambda v: np.array([np.median(v[(t >= a) & (t < a + 2)]) if ((t >= a) & (t < a + 2)).sum() >= 10 else np.nan for a in bins])
    # own limbus radius (registered edge, lateral arcs) and own glint separation in the FINALFIX rest windows
    CH = np.load(OUT + "p7/chan_%s_%s.npy" % (sub, eye), allow_pickle=True).item(); Mn = json.load(open(MAN + sub + ".json"))
    Rr = [r for r in Mn['recordings'] if r['eye'] == eye][0]; fps = Rr['fps']; tw, rw, sw = [], [], []
    for cond, ch in CH.items():
        b = ch['block']; L, _ = register(ch['sect'], ch['R0']); rr = []
        for i in range(len(L)):
            m = np.isfinite(L[i]) & LAT
            if m.sum() >= 60: c, *_ = np.linalg.lstsq(H[m], L[i][m], rcond=None); rr.append(c[0])
        g = ch['glint']; s_ = np.hypot(g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]); s_ = s_[np.isfinite(s_)]
        if len(rr) >= 20 and len(s_) >= 20:
            tw.append((b['label_frame'] / fps) / 60); rw.append(np.median(rr)); sw.append(np.median(s_))
    tw, rw, sw = map(np.array, (tw, rw, sw)); o = np.argsort(tw); tw, rw, sw = tw[o], rw[o], sw[o]
    A = np.c_[np.ones(len(tw)), tw]; cs = np.linalg.lstsq(A, np.log(sw), rcond=None)[0]; cr = np.linalg.lstsq(A, np.log(rw), rcond=None)[0]
    rs = np.linalg.lstsq(np.c_[np.ones(len(rw)), np.log(rw)], np.log(sw), rcond=None)[0]
    # bootstrap over trials for the trend ratio
    rng = np.random.default_rng(3); bs = []
    for _ in range(2000):
        j = rng.integers(0, len(tw), len(tw)); Aj = A[j]
        if np.ptp(tw[j]) < 5: continue
        a1 = np.linalg.lstsq(Aj, np.log(sw[j]), rcond=None)[0][1]; a2 = np.linalg.lstsq(Aj, np.log(rw[j]), rcond=None)[0][1]; bs.append((a1, a2))
    bs = np.array(bs) * 100 * 60
    res[rid] = dict(cache_limbus_R_unique_values=int(nuniq), sep_first_last_2min_px=[float(np.nanmedian(bm(sep)[:3])), float(np.nanmedian(bm(sep)[-3:]))],
                    trials=dict(t_min=tw.round(1).tolist(), limbus_R_px=rw.round(2).tolist(), glint_sep_px=sw.round(2).tolist()),
                    trend_pct_per_hour=dict(glint_sep=100 * 60 * cs[1], limbus_R=100 * 60 * cr[1], glint_sep_ci95=np.percentile(bs[:, 0], [2.5, 97.5]).round(2).tolist(),
                                            limbus_R_ci95=np.percentile(bs[:, 1], [2.5, 97.5]).round(2).tolist()),
                    rho_across_trials=float(rs[1]))
    print(rid, json.dumps(res[rid]), flush=True)
    ax = axs[0, col]; ax.plot(t, sep, ',', color='0.7'); ax.plot(bins + 1, bm(sep), 'k-', label='glint separation (RIG_REFIT pairs, 2-min median)')
    ax.plot(tw, sw, 'ro', label='glint separation, rest windows (own pairs)'); ax.set_ylabel('px'); ax.set_title(rid + ': glint separation'); ax.legend(fontsize=7)
    ax = axs[1, col]; ax.plot(t, limc, ',', color='0.7', label='v6 cache limbus R (%d distinct values)' % nuniq); ax.plot(tw, rw, 'bo', label='registered limbus R, lateral arcs')
    ax2 = ax.twinx(); ax2.plot(tw, 100 * (sw / sw[0] - 1), 'r^', label='glint sep % change'); ax2.plot(tw, 100 * (rw / rw[0] - 1), 'bs', mfc='none', label='limbus R % change'); ax2.set_ylabel('% change from first trial')
    ax.set_xlabel('video time (min)'); ax.set_ylabel('px'); ax.legend(fontsize=7, loc='lower left'); ax2.legend(fontsize=7, loc='lower right')
fig.tight_layout(); fig.savefig(OUT + "fig/P5_depth.png", dpi=110)
json.dump(res, open(OUT + "p5/depth.json", "w"), indent=1, default=float)
