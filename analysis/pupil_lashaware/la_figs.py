"""PUPIL_LASHAWARE pictures (raw pixels, nearest-neighbour zoom only, no smoothing).

usage: python la_figs.py edge <window>     EDGE_<w>.png: raw edge crops where a strand crosses: raw | raw + lash layer + both posteriors
       python la_figs.py inj               INJ_LASH_WT.png: recovery of the narrow pull under WT's lash (both operators, both methods)
Colours: magenta = the rendered lash layer (1 - T >= 0.1 contour, measured darkness); green = lash-aware posterior mean,
yellow = its +-2 SD band; blue = plain posterior mean; cyan dots = the record's gradient edge (analysis frames only); red = truth."""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import os, sys, json, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import la_render as LR, la_data as LD, pp_data as D, pp_model as PM
OUT = "D:/Komisaruk_Lab/Iris Study/PUPIL_LASHAWARE"; PIC = OUT + "/pictures"; os.makedirs(PIC, exist_ok=True)
TH = np.radians(np.arange(360) + 0.5)

def _pts(c, r, x0, y0, z):
    return np.c_[(c[0] + r * np.cos(TH) - x0) * z, (c[1] + r * np.sin(TH) - y0) * z]

def tile(g, c, Zl, Zp, k, st, rec_pts, cx, cy, half=48, z=6):
    x0, y0 = int(cx - half), int(cy - half); crop = g[max(0, y0):y0 + 2 * half, max(0, x0):x0 + 2 * half]
    if crop.shape != (2 * half, 2 * half): return None
    raw = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR), None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST); ov = raw.copy()
    if st:
        strands = [dict(P=np.asarray(s_P), w=None, s=np.full(len(s_P), sg), Tc=tc, kind='data') for s_P, sg, tc in st]
        H, W = g.shape; M, u = LR.render_map(strands, H, W); T = M ** (1 / 0.45); a = ((1 - T) >= 0.1) | (u >= 0.5)
        a = cv2.resize(a[y0:y0 + 2 * half, x0:x0 + 2 * half].astype(np.uint8), None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(ov, cs, -1, (255, 0, 255), 1)
    for (r, col, th_) in ((Zl['rmean'][k] + 2 * Zl['rsd'][k], (0, 255, 255), 1), (Zl['rmean'][k] - 2 * Zl['rsd'][k], (0, 255, 255), 1),
                          (Zp['rmean'][k], (255, 128, 0), 1), (Zl['rmean'][k], (0, 255, 0), 1)):
        P = (_pts(c, r, x0, y0, z) + z / 2).astype(np.int32); cv2.polylines(ov, [P], True, col, th_)
    if rec_pts is not None:
        for p in rec_pts:
            q = ((p[0] - x0) * z + z / 2, (p[1] - y0) * z + z / 2)
            if 0 <= q[0] < ov.shape[1] and 0 <= q[1] < ov.shape[0]: cv2.circle(ov, (int(q[0]), int(q[1])), 2, (255, 255, 0), -1)
    return np.hstack([raw, np.full((raw.shape[0], 4, 3), 255, np.uint8), ov])

def edge(key, nmax=6):
    w = D.window_info(key); F = LD.frames(w, "orig"); rec = D.record(w); x0, y0, _, _ = D.roi(w)
    Zl = dict(np.load("%s/runs/%s/la/orig.npz" % (OUT, key))); Zp = dict(np.load("%s/runs/%s/orig.npz" % (D.OUT, key)))
    meta = json.load(open("%s/runs/%s/la/orig_strands.json" % (OUT, key))); c = Zl['cstar']
    rows = []; ks = [k for k in range(w['n']) if meta[k]['n_data'] > 0]
    ka = [k for k in ks if k in set(w['rec_wf'].tolist())]       # prefer analysis frames (record points)
    pick = (ka + [k for k in ks if k not in ka])[:: max(1, len(ka + ks) // (2 * nmax))][:nmax]
    for k in sorted(pick):
        m = meta[k]; st = [(m['P'][i], m['sig'][i], m['Tc'][i]) for i in range(m['n_str']) if m['kind'][i] == 'data']
        rays = np.array(m['rays']); jc = int(rays[len(rays) // 2]); r_ = Zl['rmean'][k][jc]
        cx, cy = c[0] + r_ * np.cos(TH[jc]), c[1] + r_ * np.sin(TH[jc])
        rp = None
        if k in set(w['rec_wf'].tolist()):
            i = int(np.where(w['rec_wf'] == k)[0][0]); Rr = rec['gradient']['R'][i]; C = rec['gradient']['C'][i][:2] - [x0, y0]
            if np.all(np.isfinite(C)): rp = np.c_[C[0] + Rr * np.cos(TH), C[1] + Rr * np.sin(TH)][np.isfinite(Rr)]
        t = tile(np.asarray(F[k]), c, Zl, Zp, k, st, rp, cx, cy)
        if t is None: continue
        lab = "%s frame %d  strand p %.2f  Tc %.2f  kappa0 %+.0f  lash rays %d-%d deg" % (key, k, m['p'][0], m['Tc'][0], m['kappa0'][0], rays.min(), rays.max())
        hdr = np.full((26, t.shape[1], 3), 0, np.uint8); cv2.putText(hdr, lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        rows.append(np.vstack([hdr, t]))
    if not rows: print("no strand frames"); return
    img = np.vstack([np.vstack([r, np.full((6, r.shape[1], 3), 255, np.uint8)]) for r in rows]); cv2.imwrite("%s/EDGE_%s.png" % (PIC, key), img); print("wrote", key, len(rows))

def inj():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    V = json.load(open("%s/validation/inj_WT_L.json" % OUT)); S = V['series']
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for a, cfg in zip(ax, ("sec295_1", "sec295w15_1", "sec295w15_1k")):
        for meth, col in (("la", "tab:green"), ("plain", "tab:blue")):
            s = S.get("%s_%s" % (meth, cfg))
            if s is None: continue
            f = np.array(s['frames']) / 30.0; r = np.array(s['rec']); sd = np.array(s['sd'])
            a.plot(f, r, color=col, lw=1, label="%s (mean over 285-305 deg)" % ("lash-aware" if meth == "la" else "plain"))
            a.fill_between(f, r - 2 * sd, r + 2 * sd, color=col, alpha=0.15, lw=0)
            if meth == "la": a.plot(f, s['truth'], color="red", lw=1.5, label="truth"); a2 = a.twinx(); a2.fill_between(f, 0, s['lash_frac'], color="m", alpha=0.12, lw=0); a2.set_ylim(0, 4); a2.set_yticks([])
        a.set_title({"sec295_1": "1 px, 45-deg sector at 295 (INJECTION operator)", "sec295w15_1": "1 px, 15-deg sector at 295 (INJECTION operator)",
                     "sec295w15_1k": "1 px, 15-deg at 295, LASH PRESERVED"}[cfg], fontsize=10)
        a.set_xlabel("time in window (s)  [magenta: share of the core rays a strand touches]"); a.set_ylabel("recovered move (px)"); a.set_ylim(-0.5, 2.0); a.axhline(0, color="k", lw=0.5)
    ax[0].legend(fontsize=8, loc="upper left"); fig.suptitle("WT_05182022 LEFT: injected pull under the real lash (injected - re-encoded null, about the warp centre)")
    fig.tight_layout(); fig.savefig("%s/INJ_LASH_WT.png" % PIC, dpi=110); print("wrote INJ_LASH_WT.png")

if __name__ == "__main__":
    if sys.argv[1] == "edge": edge(sys.argv[2])
    else: inj()
