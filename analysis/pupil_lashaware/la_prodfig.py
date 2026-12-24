"""PUPIL_LASHAWARE production eye-check sheets: per subject-eye, raw edge tiles of frames where a data strand was rendered
(raw | raw + lash layer + lash-aware posterior band + record points). usage: python la_prodfig.py <subject> <eye> [n]"""
import os as _os; _os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import os, sys, json, glob, numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import la_prod as P, la_figs as FG
sub, eye = sys.argv[1], sys.argv[2]; nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 8
d = "%s/%s_%s" % (P.OUT, sub, eye); rng = np.random.default_rng(1); cand = []
for f in sorted(glob.glob(d + "/*_strands.json")):
    b = os.path.basename(f)[:-len("_strands.json")]; M = json.load(open(f))['strands']; Z = np.load(d + "/%s.npz" % b)
    cand += [(b, k) for k, m in enumerate(M) if m['n_str'] > 0 and not Z['blink'][k]]
if not cand: print("no strand frames", sub, eye); sys.exit()
pick = [cand[i] for i in sorted(rng.choice(len(cand), min(nmax, len(cand)), replace=False))]
W = np.load("%s/gradient_gated/%s_windows.npy" % (P.REC[eye], sub), allow_pickle=True).item(); names = {P.san(k): k for k in W}
rows = []
for b in sorted(set(p[0] for p in pick)):
    G_, BL, x, info = P.decode_block(sub, eye, names[b]); Z = dict(np.load(d + "/%s.npz" % b)); M = json.load(open(d + "/%s_strands.json" % b))['strands']
    c = Z['cstar_full']
    for (bb, k) in pick:
        if bb != b: continue
        m = M[k]; st = [(np.asarray(Pp), 2.0, tc) for Pp, tc in zip(m['P'], m['Tc'])]
        rays = np.array(m['rays']) if m['rays'] else np.array([270]); jc = int(rays[len(rays) // 2]); r_ = Z['rmean'][k][jc]
        cx, cy = c[0] + r_ * np.cos(FG.TH[jc]), c[1] + r_ * np.sin(FG.TH[jc])
        Rr = Z['rec_R'][k]; C = Z['rec_C'][k]; rp = np.c_[C[0] + Rr * np.cos(FG.TH), C[1] + Rr * np.sin(FG.TH)][np.isfinite(Rr)] if np.isfinite(C[0]) else None
        t = FG.tile(G_[k], c, Z, Z, k, st, rp, cx, cy)
        if t is None: continue
        lab = "%s %s %s row %d  p %s  Tc %s  rays %d-%d" % (sub, eye, b, k, np.round(m['p'], 2).tolist(), np.round(m['Tc'], 2).tolist(), rays.min(), rays.max())
        hdr = np.zeros((26, t.shape[1], 3), np.uint8); cv2.putText(hdr, lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1); rows.append(np.vstack([hdr, t]))
    del G_
img = np.vstack([np.vstack([r, np.full((6, r.shape[1], 3), 255, np.uint8)]) for r in rows])
cv2.imwrite("%s/pictures/PROD_%s_%s.png" % (os.path.dirname(P.OUT), sub, eye), img); print("wrote", sub, eye, len(rows))
